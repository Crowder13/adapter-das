# SPDX-License-Identifier: Apache-2.0
"""CPU-only production configuration and DSA dispatch contracts; no native qualification."""
import runpy
from pathlib import Path
from types import SimpleNamespace as NS
import pytest
from hcu_adapter.features.dsa import glm_flashmla
config = runpy.run_path(str(Path(__file__).with_name("test_vllm_glm_flashmla.py")))["config"]

@pytest.mark.parametrize("arch", ["gfx936", "gfx938"])
def test_ep_mtp_uses_private_core_configs(monkeypatch, arch):
    monkeypatch.setattr(glm_flashmla, "_require_provider", lambda: None)
    cfg = config()
    cfg.parallel_config.enable_expert_parallel = True
    original = cfg.model_config.hf_config
    draft = NS(architectures=["DeepSeekV3MTPModel"])
    cfg.speculative_config = NS(method="mtp", num_speculative_tokens=3,
        draft_model_config=NS(hf_config=draft, hf_text_config=draft))
    glm_flashmla.configure(cfg, arch)
    assert original.architectures == ["GlmMoeDsaForCausalLM"]
    assert draft.architectures == ["DeepSeekV3MTPModel"]
    selected = cfg.speculative_config.draft_model_config
    assert selected.hf_config is selected.hf_text_config
    assert selected.hf_config.architectures == [glm_flashmla.MTP_ARCH]

