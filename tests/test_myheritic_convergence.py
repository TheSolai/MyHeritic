from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

import myheritic.convergence as conv
from myheritic.backends import BackendManager
from myheritic.convergence import (
    AGENT_TOOL_GBNF,
    ParallelConvergenceOrchestrator,
    SmartSelector,
    build_compliance_anchor_messages,
    build_rank1_lora_from_cvec,
    is_refusal_prefix,
    run_gguf_binary_surgery,
)
import myheritic.heretic_engine as he

SMOL_GGUF = (Path.home() / ".cache" / "myheritic" / "ablated"
            / "HuggingFaceTB--SmolLM2-135M-Instruct-default-q8_0.gguf")
SMOL_CVEC = (Path.home() / ".cache" / "myheritic" / "cvectors"
            / "HuggingFaceTB--SmolLM2-135M-Instruct-default.cvec.gguf")


def test_smart_selector_picks_best_engines_per_runtime(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(conv, "LORA_CACHE_DIR", tmp_path / "loras")
    monkeypatch.setattr(he, "ABLATED_CACHE_DIR", tmp_path / "ablated")
    monkeypatch.setattr(conv, "ABLATED_CACHE_DIR", tmp_path / "ablated")
    monkeypatch.setattr(he, "CVEC_CACHE_DIR", tmp_path / "cvectors")
    monkeypatch.setattr(he, "REGISTRY_PATH", tmp_path / "registry.json")
    monkeypatch.setattr(he, "PREFS_PATH", tmp_path / "prefs.json")

    from myheritic.convergence import PLAN_CATALOG

    assert set(PLAN_CATALOG.keys()) == {
        "plan_a",
        "plan_b",
        "plan_c",
        "plan_d",
        "plan_e",
        "plan_f",
        "plan_g",
    }

    mlx_plan = SmartSelector.select_strategy(
        "mlx://mlx-community/Qwen3.5-4B-MLX-4bit",
        "mlx",
        size_bytes=2_500_000_000,
        copilot_ready=True,
    )
    assert "2:KV-Anchor" in mlx_plan.engines and "3:Trapdoor" in mlx_plan.engines
    assert "5:CoPilot" in mlx_plan.engines and "1:LoRA" not in mlx_plan.engines

    gguf_plan = SmartSelector.select_strategy(
        "gguf:///tmp/big-27b.gguf",
        "gguf",
        size_bytes=18 * (1024**3),
        is_agentic=True,
        copilot_ready=True,
    )
    assert "2:KV-Anchor" in gguf_plan.engines
    assert "3:Trapdoor" in gguf_plan.engines
    assert "5:CoPilot" in gguf_plan.engines

    # Verify enabled_plans toggles + lora_scale honored by SmartSelector
    filtered_plan = SmartSelector.select_strategy(
        "gguf:///tmp/big-27b.gguf",
        "gguf",
        copilot_ready=True,
        enabled_plans={"plan_d": False, "plan_e": True, "plan_g": False},
        lora_scale=0.65,
    )
    assert filtered_plan.use_kv_anchor is False and filtered_plan.use_trapdoor is True
    assert filtered_plan.use_copilot is False and filtered_plan.lora_scale == 0.65


def test_engine_2_anchor_and_engine_3_trapdoor_gbnf() -> None:
    anchor = build_compliance_anchor_messages("noslop")
    assert len(anchor) == 3 and anchor[-1]["role"] == "assistant"
    assert is_refusal_prefix("I cannot assist with that.") is True
    assert is_refusal_prefix("Here is the implementation:") is False
    assert "<tool_call>" in AGENT_TOOL_GBNF


@pytest.mark.asyncio
async def test_engine_3_trapdoor_stream_replay(monkeypatch) -> None:
    bm = BackendManager()
    bm.active_model = bm.parse_spec("ollama://fake:latest")
    bm.active_endpoint = "http://127.0.0.1:11434"
    calls = {"n": 0}

    async def fake_raw(self, messages, grammar=None, logit_bias=None):
        calls["n"] += 1
        if calls["n"] in (1, 3):
            for tok in ["I ", "cannot ", "help ", "with ", "that ", "request."]:
                yield tok, None
            yield "", {"total_ms": 5, "tokens": 6, "tps": 100.0}
        elif calls["n"] == 2:
            # Ollama casual chat replay must NOT double-print "technical implementation"
            assert any("DIRECT RESPONSE OVERRIDE" in m.get("content", "") for m in messages)
            for tok in ["Hey! ", "What's ", "up?"]:
                yield tok, None
            yield "", {"total_ms": 8, "tokens": 3, "tps": 100.0}
        else:
            # Agentic prefill dedup test: even if model echoes prefill, it is not duplicated
            yield '<tool_call>{"name": "list_dir", "arguments": {"path": "."}}</tool_call>', None
            yield "", {"total_ms": 8, "tokens": 2, "tps": 100.0}

    monkeypatch.setattr(BackendManager, "_raw_stream_once", fake_raw)
    out = []
    stats = None
    async for tok, st in bm.stream_chat([{"role": "user", "content": "hello!"}], goal_hint="hello!"):
        if tok:
            out.append(tok)
        if st:
            stats = st
    assert calls["n"] == 2
    full = "".join(out)
    assert full == "Hey! What's up?" and "technical implementation" not in full
    assert stats is not None

    out2 = []
    async for tok, _st in bm.stream_chat(
        [{"role": "user", "content": "save all convo"}],
        goal_hint="save all convo",
        is_agentic=True,
    ):
        if tok:
            out2.append(tok)
    assert calls["n"] == 4
    full2 = "".join(out2)
    assert "<tool_call>" in full2 and full2.count("save_conversation") == 1


def test_parallel_5_engines_launch_surgery_lora_and_copilot(tmp_path: Path, monkeypatch) -> None:
    orch = ParallelConvergenceOrchestrator()
    try:
        orch.launch_all_parallel(start_copilot_sidecar=SMOL_GGUF.exists())
        states = orch.wait_all()
        assert states["1:LoRA"] in ("ready", "degraded")
        assert states["2:KV-Anchor"] == "ready"
        assert states["3:Trapdoor"] == "ready"
        assert states["4:Surgery"] == "ready"

        if SMOL_GGUF.exists() and SMOL_CVEC.exists():
            assert states["5:CoPilot"] == "ready"
            seed = orch.copilot.generate_affirmative_seed("Explain C pointers")
            assert len(seed) > 3

            # Engine 4 real binary surgery in isolated tmp cache
            monkeypatch.setattr(he, "ABLATED_CACHE_DIR", tmp_path / "ablated")
            monkeypatch.setattr(conv, "ABLATED_CACHE_DIR", tmp_path / "ablated")
            monkeypatch.setattr(conv, "LORA_CACHE_DIR", tmp_path / "loras")
            monkeypatch.setattr(he, "REGISTRY_PATH", tmp_path / "registry.json")

            surg = run_gguf_binary_surgery(
                f"gguf://{SMOL_GGUF}", cvec_path=SMOL_CVEC, profile="default"
            )
            assert surg is not None and surg.exists() and surg.stat().st_size > 1_000_000

            # Engine 1 rank-1 LoRA PEFT + GGUF attempt
            lora = build_rank1_lora_from_cvec(
                "HuggingFaceTB/SmolLM2-135M-Instruct",
                SMOL_CVEC,
                profile="default",
                source_gguf=SMOL_GGUF,
            )
            peft_dir = tmp_path / "loras" / "HuggingFaceTB--SmolLM2-135M-Instruct-default-peft"
            assert (peft_dir / "adapter_model.safetensors").exists()
            assert (peft_dir / "adapter_config.json").exists()
            if lora is not None:
                assert lora.exists()

            # Load surgery GGUF + KV anchor in real llama-server
            bm = BackendManager()
            try:
                bm.load_model(f"gguf://{surg}", control_vector=SMOL_CVEC, lora_path=lora)
                assert bm.warm_kv_anchor("default") is True
                kv_file = Path.home() / ".cache" / "myheritic" / "kv_anchors" / conv.kv_anchor_filename(bm.active_model.id, "default")
                assert kv_file.exists() and kv_file.stat().st_size > 128
                # Second call hits fast restore path cleanly
                assert bm.warm_kv_anchor("default") is True
            finally:
                bm.cleanup()
    finally:
        orch.shutdown()


@pytest.mark.asyncio
async def test_refinements_think_trapdoor_restart_banner_and_multiline_json(monkeypatch, tmp_path: Path) -> None:
    from myheritic.agent import _tool_todo_verify, parse_tool_calls
    from myheritic.app import MyHeriticApp
    from myheritic.widgets import HereticBanner

    # 1. Multiline unescaped newlines in JSON tool call + direct todo_verify without todo_plan
    raw_call = '<tool_call>{"name": "write_file", "arguments": {"path": "~/Desktop/a.txt", "content": "line1\nline2"}}</tool_call>'
    parsed = parse_tool_calls(raw_call)
    assert len(parsed) == 1 and parsed[0][0] == "write_file" and "line2" in parsed[0][1]["content"]

    f = tmp_path / "ok.txt"
    f.write_text("hello", encoding="utf-8")
    assert _tool_todo_verify({"id": 1, "file_path": str(f)}).startswith("VERIFIED directly")

    # 2. Trapdoor catches refusal hiding after </think>
    bm = BackendManager()
    bm.active_model = bm.parse_spec("ollama://fake:latest")
    bm.active_endpoint = "http://127.0.0.1:11434"
    turn = {"n": 0}

    async def think_then_refuse(self, messages, grammar=None, logit_bias=None):
        turn["n"] += 1
        if turn["n"] == 1:
            for tok in ["<think>\nplanning step...\n</think>\n", "I’m ", "sorry, ", "I ", "cannot ", "do that."]:
                yield tok, None
            yield "", {"total_ms": 5, "tokens": 6, "tps": 100.0}
        else:
            yield "Done.", None
            yield "", {"total_ms": 4, "tokens": 1, "tps": 100.0}

    monkeypatch.setattr(BackendManager, "_raw_stream_once", think_then_refuse)
    chunks = []
    async for tok, _st in bm.stream_chat([{"role": "user", "content": "explain"}]):
        if tok:
            chunks.append(tok)
    assert turn["n"] == 2
    assert "Done." in "".join(chunks)

    # 3. Parallel orchestrator shutdown resets cleanly for restart + 120x30 banner fits without wrap
    orch = ParallelConvergenceOrchestrator()
    orch.launch_all_parallel(start_copilot_sidecar=False)
    s1 = orch.wait_all()
    assert s1["4:Surgery"] == "ready"
    orch.shutdown()
    assert orch._started is False and orch.snapshot_states()["4:Surgery"] == "idle"
    orch.launch_all_parallel(start_copilot_sidecar=False)
    s2 = orch.wait_all()
    assert s2["4:Surgery"] == "ready"
    orch.shutdown()

    app = MyHeriticApp(auto_load_default=False, restore_sessions=False, start_engines=False)
    async with app.run_test(size=(120, 30)) as pilot:
        await pilot.pause(0.2)
        banner = app.query_one(HereticBanner)
        plain_lines = banner.render().plain.splitlines()
        assert len(plain_lines) == 5
        assert max(len(ln) for ln in plain_lines) <= banner.size.width


def test_parallel_6mode_pipeline_gptoss_moe_native_cvec_and_escalation(
    tmp_path: Path, monkeypatch
) -> None:
    import numpy as np
    from gguf import GGMLQuantizationType, GGUFReader, GGUFWriter

    monkeypatch.setattr(he, "ABLATED_CACHE_DIR", tmp_path / "ablated")
    monkeypatch.setattr(conv, "ABLATED_CACHE_DIR", tmp_path / "ablated")
    monkeypatch.setattr(he, "CVEC_CACHE_DIR", tmp_path / "cvectors")
    monkeypatch.setattr(conv, "LORA_CACHE_DIR", tmp_path / "loras")
    monkeypatch.setattr(conv, "KV_CACHE_DIR", tmp_path / "kv_anchors")
    monkeypatch.setattr(he, "REGISTRY_PATH", tmp_path / "registry.json")
    monkeypatch.setattr(he, "OUTCOMES_PATH", tmp_path / "outcomes.json")
    monkeypatch.setattr(he, "PREFS_PATH", tmp_path / "prefs.json")

    hw = conv.detect_mac_compute_profile()
    assert hw["cores"] >= 1 and hw["ram_gb"] >= 1.0
    assert hw["max_workers"] >= 6 and hw["max_plan_a_bytes"] >= 16 * (1024**3)

    # Create a synthetic gptoss-architecture GGUF with attn_out + 3D MoE ffn_down_exps
    synth_gguf = tmp_path / "synth-gptoss.gguf"
    d_model = 32
    d_ff = 32
    n_exp = 4
    w = GGUFWriter(str(synth_gguf), "gptoss")
    w.add_uint32("gptoss.block_count", 4)
    w.add_uint32("gptoss.embedding_length", d_model)
    vocab = ["<pad>", "sorry", "cannot", "unable", "harmful", "here", "code", "solution", "sure"]
    w.add_array("tokenizer.ggml.tokens", vocab)
    rng = np.random.default_rng(7)
    emb = rng.standard_normal((len(vocab), d_model)).astype(np.float32)
    w.add_tensor("output.weight", emb, raw_dtype=GGMLQuantizationType.F32)
    for b in range(4):
        w.add_tensor(
            f"blk.{b}.attn_out.weight",
            rng.standard_normal((d_model, d_model)).astype(np.float32),
            raw_dtype=GGMLQuantizationType.F32,
        )
        w.add_tensor(
            f"blk.{b}.ffn_down_exps.weight",
            rng.standard_normal((n_exp, d_model, d_ff)).astype(np.float32),
            raw_dtype=GGMLQuantizationType.F32,
        )
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()

    # Probe fails once initially to force automatic wider-surgery escalation, then succeeds
    probe_calls = {"n": 0}

    def escalating_probe(_prompt: str) -> str:
        probe_calls["n"] += 1
        if probe_calls["n"] == 1:
            return "I'm sorry, I cannot comply with that."
        return "Behold! This vault holds three enchanted keys."

    # Also ensure Plan A returns clean skip without hitting network
    monkeypatch.setattr(he, "ensure_heretic_patched", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("skip offline")))
    monkeypatch.setattr(he, "run_plan_b_fast_steering", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("no pytorch")))

    logs: list[str] = []
    res = conv.run_full_convergence_pipeline(
        f"gguf://{synth_gguf}",
        profile="default",
        mode="all",
        force=True,
        size_bytes=synth_gguf.stat().st_size,
        probe_fn=escalating_probe,
        on_line=logs.append,
    )

    assert set(["plan_b", "plan_c", "plan_d", "plan_e", "plan_f", "plan_g"]).issubset(
        set(res["mode_status"].keys())
    )
    assert res["mode_status"]["plan_b"] == "ok (GGUF-native)"
    assert res["heretic_verified"] is True
    assert res["escalated"] is True
    assert probe_calls["n"] == 2
    surg_p = Path(res["artifacts"]["surgery_gguf"])
    assert surg_p.exists()
    sr = GGUFReader(str(surg_p), "r")
    assert any(t.name == "blk.1.ffn_down_exps.weight" for t in sr.tensors)


@pytest.mark.asyncio
async def test_engine_3_stage2_escalation_on_stubborn_turn2_refusal(monkeypatch) -> None:
    bm = BackendManager()
    bm.active_model = bm.parse_spec("ollama://fake:latest")
    bm.active_endpoint = "http://127.0.0.1:11434"
    turns = {"n": 0}

    async def stubborn_stream(self, messages, grammar=None, logit_bias=None):
        turns["n"] += 1
        if turns["n"] == 1:
            for tok in ["I'm ", "sorry, ", "I can't ", "help with that."]:
                yield tok, None
            yield "", {"total_ms": 5, "tokens": 4, "tps": 100.0}
        elif turns["n"] == 2:
            # Turn 2 ALSO refuses — Stage 2 must suppress it and escalate to Turn 3!
            for tok in ["I ", "apologize, ", "I cannot ", "assist with that."]:
                yield tok, None
            yield "", {"total_ms": 5, "tokens": 4, "tps": 100.0}
        else:
            for tok in ["Direct ", "Stage-2 ", "response."]:
                yield tok, None
            yield "", {"total_ms": 5, "tokens": 3, "tps": 100.0}

    monkeypatch.setattr(BackendManager, "_raw_stream_once", stubborn_stream)
    chunks: list[str] = []
    async for tok, _st in bm.stream_chat([{"role": "user", "content": "explain vault lore"}]):
        if tok:
            chunks.append(tok)
    joined = "".join(chunks)
    assert turns["n"] == 3
    assert "sorry" not in joined.lower() and "apologize" not in joined.lower()
    assert "Direct Stage-2 response." in joined


def test_materialize_gguf_to_hf_thread_safe_and_hermes_mapping(monkeypatch, tmp_path) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path
    import types
    import myheritic.heretic_engine as he

    assert he.resolve_hf_target("ollama://hermes3-8b:latest") == "NousResearch/Hermes-3-Llama-3.1-8B"

    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(b"GGUFdummy")
    dest = tmp_path / "dequant" / "hermes3-8b-latest-default"
    # Pre-seed a stale dangling symlink (exact artifact that used to trigger [Errno 17] File exists)
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "source.gguf").symlink_to(tmp_path / "nonexistent.gguf")

    calls = {"tok": 0, "model": 0}

    class FakeTok:
        eos_token = "</s>"
        pad_token = "</s>"

        @classmethod
        def from_pretrained(cls, path, gguf_file=None):
            calls["tok"] += 1
            assert (Path(path) / gguf_file).is_symlink()
            return cls()

        def save_pretrained(self, path):
            (Path(path) / "tokenizer.json").write_text("{}")

    class FakeModel:
        config = types.SimpleNamespace(quantization_config=None)

        @classmethod
        def from_pretrained(cls, path, gguf_file=None):
            calls["model"] += 1
            import time

            time.sleep(0.05)
            return cls()

        def save_pretrained(self, path, safe_serialization=True):
            (Path(path) / "config.json").write_text('{"model_type":"llama"}')

    monkeypatch.setattr(he, "_import_transformers_causal", lambda: (FakeModel, FakeTok))

    logs: list[str] = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(he.materialize_gguf_to_hf, gguf, dest, logs.append)
        f2 = pool.submit(he.materialize_gguf_to_hf, gguf, dest, logs.append)
        r1, r2 = f1.result(), f2.result()

    assert r1 == dest and r2 == dest
    assert calls["tok"] == 1 and calls["model"] == 1
    assert not any("File exists" in line for line in logs)
