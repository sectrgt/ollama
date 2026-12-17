package server

import (
	"context"
	"encoding/json"
	"fmt"
	"slices"

	"github.com/ollama/ollama/internal/cloud"
	"github.com/ollama/ollama/model/renderers"
	"github.com/ollama/ollama/types/model"
)

func (s *Server) thinkingInputError(ctx context.Context, name string, inputErr error) error {
	ref, err := parseAndValidateModelRef(name)
	if err != nil {
		return inputErr
	}
	var thinking *model.Thinking
	if ref.Source == modelSourceCloud {
		if disabled, _ := cloud.Status(); disabled {
			return inputErr
		}
		cache := newModelShowCache()
		if s.modelCaches != nil && s.modelCaches.show != nil {
			cache = s.modelCaches.show
		}
		key := modelShowCloudKeyForModel(ref.Base, false)
		info, ok := cache.getCloud(key)
		if !ok {
			info, err = cache.fetchCloudShow(ctx, ref.Base, false)
			if err != nil {
				return inputErr
			}
			cache.setCloud(key, info)
		}
		thinking = info.Thinking
	} else if name, err := getExistingName(ref.Name); err == nil {
		if m, err := GetModel(name.String()); err == nil {
			thinking = m.Thinking()
		}
	}
	if !thinking.Valid() {
		return inputErr
	}
	values, _ := json.Marshal(thinking.Values)
	return fmt.Errorf("%w; supported values: %s", inputErr, values)
}

// Exact template identities keep legacy metadata from leaking to custom templates.
// These entries describe the existing local endpoint behavior, without migrations.
var legacyThinking = map[string]model.Thinking{
	// Qwen3 template with explicit /think and /no_think controls.
	"sha256:ae370d884f108d16e7cc8fd5259ebc5773a0afa6e078b11f4ed7e39a27e0dfc4": {Values: []any{false, true}, Default: true},
	// Older Qwen3 template always opens a thinking block.
	"sha256:2d54db2b9bb29ce7db54fea63a891f5859603813c555b1f88b5e0994652897f9": {Values: []any{true}, Default: true},
	// Llama3.2 tool-use template.
	"sha256:966de95ca8a62200913e3f8bfbf84c8494536f1b94b49166851e76644e966396": {Values: []any{false}, Default: false},
}

// archThinkingDescriptors provides thinking descriptors for architectures that
// lack an explicit renderer but have thinking in their capabilities. The values
// are derived from each architecture's GGUF chat template parameters and
// verified at runtime. This allows /api/show to advertise the correct thinking
// levels so downstream consumers (e.g. OpenClaw) can build a thinkingLevelMap.
var archThinkingDescriptors = map[string]model.Thinking{
	// Qwen3.5 MoE: binary on/off (enable_thinking in template, no effort levels)
	"qwen35moe": {Values: []any{false, true}, Default: true},
	// Qwen3.5 dense (Qwen3.8 27B): enable_thinking + reasoning_effort in (xhigh, medium, low)
	"qwen35": {Values: []any{false, "low", "medium", "xhigh"}, Default: "xhigh"},
	// Qwen4 exp: off, low, high, xhigh (from template's reasoning_effort validation)
	"qwen4exp": {Values: []any{false, "low", "high", "xhigh"}, Default: "high"},
	// GLM-5 DSA (GLM-5.2/5.3): false, high, max (template maps reasoning_effort to high or max)
	"glm-dsa": {Values: []any{false, "high", "max"}, Default: "max"},
	// GLM-5 Next (GLM-5.3 Flash): false, low, high, max (template accepts low/high, defaults to max)
	"glm5next":  {Values: []any{false, "low", "high", "max"}, Default: "max"},
	"glm5-next": {Values: []any{false, "low", "high", "max"}, Default: "max"},
	// DeepSeek-R1: always-on thinking (no enable_thinking in template)
	"deepseek2": {Values: []any{true}, Default: true},
	// DeepSeek-R1 distill on llama: always-on thinking (no thinking controls in template)
	"llama": {Values: []any{true}, Default: true},
	// DeepSeek-R1 distill on qwen2: always-on thinking (no thinking controls in template)
	"qwen2": {Values: []any{true}, Default: true},
	// DeepSeek-V4 Flash: enable_thinking + reasoning_effort with max support
	"deepseek4": {Values: []any{false, "low", "medium", "high", "max"}, Default: "max"},
	// DeepSeek-V4.1 Flash: thinking_mode chat/thinking + reasoning_effort low/medium/high/max
	"deepseek41": {Values: []any{false, "low", "medium", "high", "max"}, Default: "high"},
	// GPT-OSS: reasoning_effort defaults to medium, no validation
	"gpt-oss": {Values: []any{false, "low", "medium", "high"}, Default: "medium"},
}

// Thinking returns the effective local serving contract. Remote models obtain
// their current contract from the remote show response.
func (m *Model) Thinking() *model.Thinking {
	if m == nil || m.Config.RemoteHost != "" {
		return nil
	}
	if shouldUseHarmony(m) {
		return renderers.ThinkingForRenderer("harmony")
	}
	if name := resolveRendererName(m); name != "" {
		thinking := renderers.ThinkingForRenderer(name)
		if thinking == nil {
			return nil
		}
		// Discovery must match the controls accepted by the serving boundary.
		if !slices.Contains(m.Capabilities(), model.CapabilityThinking) {
			return &model.Thinking{Values: []any{false}, Default: false}
		}
		// Preserve the local endpoint's historical default-on behavior.
		if thinking.Default == false && thinking.Supports(true) {
			thinking.Default = true
		}
		// true currently reaches Qwen3.8 as medium via ThinkValue.String().
		if name == "qwen3.8" {
			thinking.Default = "medium"
		}
		return thinking
	}
	if shouldUseGoTemplate(m) {
		if thinking, ok := legacyThinking[m.templateDigest]; ok {
			return thinking.Clone()
		}
	}
	// Architecture-based fallback: when no renderer or legacy template applies,
	// check if the model's GGUF architecture has a known thinking descriptor.
	// This makes /api/show advertise the correct thinking levels for models
	// that lack an explicit RENDERER instruction but do have thinking capability.
	if slices.Contains(m.Capabilities(), model.CapabilityThinking) {
		if desc, ok := archThinkingDescriptors[m.Config.ModelFamily]; ok {
			return &desc
		}
	}
	return nil
}

// genericThinking excludes Harmony and template-only paths from new fallback rules.
func (m *Model) genericThinking() *model.Thinking {
	if m == nil || m.Config.Renderer == "" || shouldUseHarmony(m) {
		return nil
	}
	return m.Thinking()
}

// lookupThinking lets compatibility middleware preserve named efforts only for
// local generic renderers. Other models keep the existing protocol conversions.
func lookupThinking(name string) *model.Thinking {
	ref, err := parseAndValidateModelRef(name)
	if err != nil || ref.Source == modelSourceCloud {
		return nil
	}
	canonical, err := getExistingName(ref.Name)
	if err != nil {
		return nil
	}
	m, err := GetModel(canonical.String())
	if err != nil {
		return nil
	}
	return m.genericThinking()
}
