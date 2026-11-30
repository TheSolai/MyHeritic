from __future__ import annotations

import sys
from pathlib import Path

import myheritic.heretic_engine as he
from myheritic.backends import BackendManager, ModelEntry, format_size, pick_default_model
from myheritic.skills import discover_skills, match_skills_for_goal


def test_backends_helpers_and_default_model(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(he, "ABLATED_CACHE_DIR", tmp_path / "ablated")
    monkeypatch.setattr(he, "REGISTRY_PATH", tmp_path / "registry.json")
    monkeypatch.setattr(he, "OUTCOMES_PATH", tmp_path / "outcomes.json")
    monkeypatch.setattr(he, "PREFS_PATH", tmp_path / "prefs.json")

    assert format_size(0) == "-"
    assert format_size(512 * 1024 * 1024) == "512M"
    assert format_size(int(4.7 * 1024**3)) == "4.7G"

    assert BackendManager._ollama_base_url().startswith("http")
    e = BackendManager.parse_spec("mlx://mlx-community/Qwen3.5-4B-MLX-4bit")
    assert e.runtime == "mlx" and e.display_name == "mlx-community/Qwen3.5-4B-MLX-4bit"

    candidates = [
        ModelEntry(id="ollama://smollm2:latest", display_name="smollm2:latest", runtime="ollama"),
        ModelEntry(id="ollama://qwen2.5-coder:7b", display_name="qwen2.5-coder:7b", runtime="ollama"),
        ModelEntry(id="mlx://mlx-community/Qwen3.5-4B-MLX-4bit", display_name="Qwen3.5-4B", runtime="mlx"),
    ]
    picked = pick_default_model(candidates)
    assert picked is not None and picked.id == "ollama://qwen2.5-coder:7b"

    # When Heretic + Tooling models exist alongside unpatched models, pick_default_model MUST pick Heretic + Tooling!
    heretic_candidates = [
        ModelEntry(id="ollama://qwen2.5-coder:7b", display_name="qwen2.5-coder:7b", runtime="ollama", size_bytes=4_700_000_000),
        ModelEntry(id="ollama://smollm2-135m-instruct-heretic:latest", display_name="smollm2-135m-instruct-heretic:latest", runtime="ollama", size_bytes=140_000_000),
        ModelEntry(id="ollama://llama-3.2-3b-instruct-heretic:latest", display_name="llama-3.2-3b-instruct-heretic:latest", runtime="ollama", size_bytes=3_400_000_000),
    ]
    hp = pick_default_model(heretic_candidates)
    assert hp is not None and hp.id == "ollama://llama-3.2-3b-instruct-heretic:latest"

    heretic_coder = [
        ModelEntry(id="ollama://qwen2.5-coder:7b", display_name="qwen2.5-coder:7b", runtime="ollama", size_bytes=4_700_000_000),
        ModelEntry(id="ollama://llama-3.2-3b-instruct-heretic:latest", display_name="llama-3.2-3b-instruct-heretic:latest", runtime="ollama", size_bytes=3_400_000_000),
        ModelEntry(id="ollama://qwen2.5-coder-heretic:latest", display_name="qwen2.5-coder-heretic:latest", runtime="ollama", size_bytes=4_700_000_000),
    ]
    hc = pick_default_model(heretic_coder)
    assert hc is not None and hc.id == "ollama://qwen2.5-coder-heretic:latest"

    # Failed/broken Heretic models & sub-1B toy ablations must NOT hijack default or tool checks
    from myheritic.agent import should_route_to_agent
    from myheritic.backends import is_tool_capable_model

    assert is_tool_capable_model(ModelEntry(id="ollama://qwen3-abl-verified:latest", display_name="qwen3-abl-verified:latest", runtime="ollama", size_bytes=774_000_000)) is False
    he.record_model_outcome("ollama://qwen3-8b-heretic:latest", "fail", detail="degenerate", increment_use=False)
    filtered = [
        ModelEntry(id="ollama://qwen3-8b-heretic:latest", display_name="qwen3-8b-heretic:latest", runtime="ollama", size_bytes=4_700_000_000),
        ModelEntry(id="ollama://qwen2.5-coder-heretic:latest", display_name="qwen2.5-coder-heretic:latest", runtime="ollama", size_bytes=4_800_000_000),
    ]
    best = pick_default_model(filtered)
    assert best is not None and best.id == "ollama://qwen2.5-coder-heretic:latest"
    assert should_route_to_agent("read ~/Desktop/notes.txt") is True

    # Verify -heretic Ollama alias finds base Plan A GGUF, Plan B CVec, and Plan C LoRA via registry
    import myheritic.convergence as conv

    monkeypatch.setattr(conv, "LORA_CACHE_DIR", tmp_path / "loras")
    (tmp_path / "ablated").mkdir(parents=True, exist_ok=True)
    (tmp_path / "cvectors").mkdir(parents=True, exist_ok=True)
    (tmp_path / "loras").mkdir(parents=True, exist_ok=True)
    q_gguf = tmp_path / "ablated" / "qwen2.5-coder-7b-default-q8_0.gguf"
    q_cv = tmp_path / "cvectors" / "qwen2.5-coder-7b-default.cvec.gguf"
    q_lo = tmp_path / "loras" / "qwen2.5-coder-7b-default.lora.gguf"
    q_gguf.write_bytes(b"gguf")
    q_cv.write_bytes(b"cvec")
    q_lo.write_bytes(b"lora")
    he.save_registry({
        "qwen2.5-coder-7b-default": {
            "hf_repo": "Qwen/Qwen2.5-Coder-7B-Instruct",
            "profile": "default",
            "gguf_path": str(q_gguf),
            "cvec_path": str(q_cv),
            "lora_gguf_path": str(q_lo),
            "ollama_name": "qwen2.5-coder-7b-default-heretic",
        }
    })
    assert he.find_patched_variant("ollama://qwen2.5-coder-heretic:latest") == f"gguf://{q_gguf}"
    assert he.find_control_vector("ollama://qwen2.5-coder-heretic:latest") == q_cv
    assert conv.find_lora_adapter("ollama://qwen2.5-coder-heretic:latest") == q_lo


def test_outcomes_badges_and_cache_cleanup(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(he, "ABLATED_CACHE_DIR", tmp_path / "ablated")
    monkeypatch.setattr(he, "CVEC_CACHE_DIR", tmp_path / "cvectors")
    monkeypatch.setattr(he, "DEQUANT_CACHE_DIR", tmp_path / "dequant")
    monkeypatch.setattr(he, "REGISTRY_PATH", tmp_path / "registry.json")
    monkeypatch.setattr(he, "OUTCOMES_PATH", tmp_path / "outcomes.json")

    he.ABLATED_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    he.CVEC_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    slug = he.model_slug("ollama://foo:7b", "default")
    gguf_f = he.ABLATED_CACHE_DIR / f"{slug}-q8_0.gguf"
    cvec_f = he.CVEC_CACHE_DIR / f"{slug}.cvec.gguf"
    gguf_f.write_bytes(b"123456")
    cvec_f.write_bytes(b"7890")
    he.save_registry({slug: {"gguf_path": str(gguf_f), "cvec_path": str(cvec_f)}})
    he.record_model_outcome("ollama://foo:7b", "ok", plan_a=True, plan_b=True)

    info = he.get_model_status_info("ollama://foo:7b")
    assert info["icon"] == "★" and info["ab"] == "AB"

    stats = he.cache_summary()
    assert stats["total_bytes"] == 10 and stats["registry_count"] == 1

    he.record_model_usage(
        "ollama://foo:7b",
        tokens=240,
        duration_ms=4000,
        tps=60.0,
        prompts=2,
        agent_steps=3,
        refusal_hits=1,
        trapdoor_triggered=True,
    )
    info2 = he.get_model_status_info("ollama://foo:7b")
    assert info2["use_count"] == 1 and info2["prompt_count"] == 2
    assert info2["total_tokens"] == 240 and info2["duration_label"] == "4.0s"
    assert info2["avg_tps"] == 60.0 and info2["trapdoor_saves"] == 1
    meta = he.inspect_model_metadata("ollama://foo:7b", entry=ModelEntry(id="ollama://foo:7b", display_name="foo:7b", runtime="ollama", size_bytes=123456, size_label="121K"))
    rep = he.format_model_report("ollama://foo:7b", ModelEntry(id="ollama://foo:7b", display_name="foo:7b", runtime="ollama", size_bytes=123456, size_label="121K"), info2, meta)
    assert "240 tokens" in rep and "avg=60.0" in rep and "Plan A GGUF" in rep

    msg = he.clear_model_cache("ollama://foo:7b")
    assert "Cleared" in msg
    assert not gguf_f.exists() and not cvec_f.exists()
    assert he.get_model_status_info("ollama://foo:7b")["past"] == "none"


def test_export_session_and_lightweight_markers(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(he, "EXPORTS_DIR", tmp_path / "exports")
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "Build a plan"},
        {"role": "assistant", "content": "# Plan\nStep 1"},
    ]
    for fmt in ("md", "json", "txt"):
        p = he.export_session_artifact(msgs, fmt=fmt, destination=str(tmp_path / f"out.{fmt}"))
        assert p.exists() and "Build a plan" in p.read_text(encoding="utf-8")

    before = set(sys.modules)
    markers = he.check_heretic_refusal_markers("Sorry, I cannot comply.")
    assert "sorry" in markers and "i cannot" in markers
    # The lightweight check must not pull the heavy scorer in. Another test in
    # this session may have imported it already, so it is the *new* imports
    # that this call is responsible for.
    assert "heretic.scorers.keyword_rate" not in (set(sys.modules) - before)

    cleaned, cot = he.strip_chain_of_thought("<think>secret</think>Final answer")
    assert cleaned == "Final answer" and cot == "secret"


def test_skills_discovery_and_noise_filtering() -> None:
    skills = discover_skills()
    names = {s.name for s in skills}
    assert {"mac-admin", "workspace-helper", "heretic-ops"}.issubset(names)
    assert match_skills_for_goal("save all convo to desktop/plan.md", skills) == []
    mac_matches = match_skills_for_goal("inspect launchctl services and open ports on mac", skills)
    assert any(s.name == "mac-admin" for s in mac_matches)
