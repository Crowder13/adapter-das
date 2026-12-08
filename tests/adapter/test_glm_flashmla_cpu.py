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
    draft = NS(architectures=["DeepseekV32MTPModel"])
    cfg.speculative_config = NS(method="mtp", num_speculative_tokens=3,
        draft_model_config=NS(hf_config=draft, hf_text_config=draft))
    glm_flashmla.configure(cfg, arch)
    assert original.architectures == ["GlmMoeDsaForCausalLM"]
    assert draft.architectures == ["DeepseekV32MTPModel"]
    selected = cfg.speculative_config.draft_model_config
    assert selected.hf_config is selected.hf_text_config
    assert selected.hf_config is not draft
    assert selected.hf_config.architectures == ["DeepSeekMTPModel"]
    assert draft.architectures == ["DeepseekV32MTPModel"]


def test_mtp_decode_calls_real_adapter_closure_with_shuffle():
    import ast
    from pathlib import Path
    from hcu_adapter.features.dsa import glm_sparse_indexer
    source = Path(glm_sparse_indexer.__file__).read_text()
    fn = next(n for n in ast.walk(ast.parse(source))
              if isinstance(n, ast.FunctionDef) and n.name == "decode_logits")
    calls = []
    namespace = {"core": NS(rocm_fp8_paged_mqa_logits_triton=
        lambda *args, **kwargs: calls.append((args, kwargs)) or "mtp"),
        "paged_logits": lambda *args: calls.append(args) or "single"}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "<production-decode>", "exec"), namespace)
    decode = namespace["decode_logits"]
    q = NS(shape=(2, 4, 32, 128))
    lengths = object()
    assert decode(q, "cache", "weights", lengths, "tables", None, 32768) == "mtp"
    assert calls[0][0] == (q, "cache", "weights", lengths, "tables", 32768)
    assert calls[0][1] == {"cache_layout": "SHUFFLE"}
    with pytest.raises(RuntimeError, match="compress_ratio"):
        decode(q, None, None, None, None, None, 32768, compress_ratio=2)

def test_preserved_draft_matches_real_core_mrv1_tuple_contract(monkeypatch):
    import ast
    import os
    if not os.environ.get("VLLM_TARGET_ROOT"):
        pytest.skip("requires explicit Core checkout for real MRV1 contract")
    core = Path(os.environ["VLLM_TARGET_ROOT"])
    path = core / "vllm/v1/spec_decode/llm_base_proposer.py"
    tree = ast.parse(path.read_text())
    fn = next(n for n in ast.walk(tree)
              if isinstance(n, ast.FunctionDef) and n.name == "model_returns_tuple")
    fn.decorator_list = []
    namespace = {}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec"), namespace)
    monkeypatch.setattr(glm_flashmla, "_require_provider", lambda: None)
    cfg = config()
    draft = NS(architectures=["DeepseekV32MTPModel"])
    cfg.speculative_config = NS(method="mtp", num_speculative_tokens=3,
        draft_model_config=NS(hf_config=draft, hf_text_config=draft))
    glm_flashmla.configure(cfg, "gfx936")
    proposer = NS(method="mtp",
        draft_model_config=cfg.speculative_config.draft_model_config)
    assert namespace["model_returns_tuple"](proposer) is True
    assert proposer.draft_model_config.hf_config is not draft
    assert proposer.draft_model_config.hf_config.architectures == ["DeepSeekMTPModel"]


def test_generic_mtp_registry_and_decoder_are_cli_aware():
    import os
    if not os.environ.get("VLLM_TARGET_ROOT"):
        pytest.skip("requires explicit Core checkout")
    root = Path(os.environ["VLLM_TARGET_ROOT"])
    registry = (root/"vllm/model_executor/models/registry.py").read_text()
    assert '"DeepSeekMTPModel": ("deepseek_mtp", "DeepSeekMTP")' in registry
    mtp = (root/"vllm/model_executor/models/deepseek_mtp.py").read_text()
    assert "from .deepseek_v2 import (" in mtp
    assert "self.mtp_block = DeepseekV2DecoderLayer(" in mtp
