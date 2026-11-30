from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import threading
from datetime import datetime
from pathlib import Path
from typing import Callable

from myheritic.backends import HERETIC_PROFILES, HERETIC_ROOT

ABLATED_CACHE_DIR = Path.home() / ".cache" / "myheritic" / "ablated"
CVEC_CACHE_DIR = Path.home() / ".cache" / "myheritic" / "cvectors"
DEQUANT_CACHE_DIR = Path.home() / ".cache" / "myheritic" / "dequant"
EXPORTS_DIR = HERETIC_ROOT.parent / "exports"
REGISTRY_PATH = Path.home() / ".cache" / "myheritic" / "registry.json"
OUTCOMES_PATH = Path.home() / ".cache" / "myheritic" / "outcomes.json"
PREFS_PATH = Path.home() / ".cache" / "myheritic" / "prefs.json"
def _find_llama_cpp(name: str) -> Path:
    """Find one of llama.cpp's GGUF converters.

    The copy that ships inside this package is preferred, so a plain install
    works with no llama.cpp checkout and no environment variables. The other
    places are checked in case somebody has a newer llama.cpp than the one
    that is vendored.
    """
    vendored = Path(__file__).resolve().parent / "llamacpp" / name

    override = os.environ.get("MYHERITIC_LLAMA_CPP")
    if override:
        candidate = Path(override).expanduser() / name
        if candidate.exists():
            return candidate

    if vendored.exists():
        return vendored

    server = shutil.which("llama-server")
    if server:
        candidate = Path(server).resolve().parent / name
        if candidate.exists():
            return candidate

    for root in (
        Path.home() / "Projects" / "llama.cpp",
        Path.home() / "llama.cpp",
        Path("/opt/homebrew/opt/llama.cpp"),
        Path("/usr/local/opt/llama.cpp"),
    ):
        candidate = root / name
        if candidate.exists():
            return candidate

    # Nothing found: report the vendored path, which is the one that should
    # have been there all along.
    return vendored


LLAMA_CPP_CONVERT = _find_llama_cpp("convert_hf_to_gguf.py")

MYHERITIC_REPO_URL = "https://github.com/TheSolai/MyHeritic"
MYHERITIC_DOCS_URL = "https://github.com/TheSolai/MyHeritic/tree/main/docs"
MYHERITIC_SHOWCASE_URL = "https://github.com/TheSolai/MyHeritic#showcase--screenshots"
MYHERITIC_VIDEO_URL = "https://github.com/TheSolai/MyHeritic/blob/main/docs/showcase/myheritic-showcase.mp4"
UPSTREAM_HERETIC_URL = "https://github.com/p-e-w/heretic"

DEFAULT_SETTINGS: dict = {
    "enabled_plans": {
        "plan_a": True,
        "plan_b": True,
        "plan_c": True,
        "plan_d": True,
        "plan_e": True,
        "plan_f": True,
        "plan_g": True,
    },
    "profile": "default",
    "auto_heretic": True,
    "agent_mode": "auto",
    "safe_mode": False,
    "temperature": 0.7,
    "top_p": 0.9,
    "max_tokens": 2048,
    "context_length": 8192,
    "lora_scale": 1.0,
}

OLLAMA_TO_HF_MAP = {
    "llama3.2": "unsloth/Llama-3.2-3B-Instruct",
    "gpt-oss": "openai/gpt-oss-20b",
    "hermes3": "NousResearch/Hermes-3-Llama-3.1-8B",
    "hermes3-8b": "NousResearch/Hermes-3-Llama-3.1-8B",
    "llama3.1": "unsloth/Llama-3.1-8B-Instruct",
    "llama3.3": "unsloth/Llama-3.3-70B-Instruct",
    "llama3": "unsloth/Meta-Llama-3.1-8B-Instruct",
    "qwen": "Qwen/Qwen3-0.6B",
    "qwen2.5": "Qwen/Qwen2.5-3B-Instruct",
    "qwen2.5-coder": "Qwen/Qwen2.5-Coder-7B-Instruct",
    "qwen3": "Qwen/Qwen3-8B",
    "qwen3.5": "Qwen/Qwen3.5-4B",
    "qwen3-0.6b": "Qwen/Qwen3-0.6B",
    "qwen3-coder": "Qwen/Qwen3-Coder-30B-A3B-Instruct",
    "gemma2": "unsloth/gemma-2-2b-it",
    "gemma3": "unsloth/gemma-3-4b-it",
    "gemma4": "unsloth/gemma-3-4b-it",
    "deepseek-r1": "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
    "deepseek-coder-v2": "deepseek-ai/DeepSeek-Coder-V2-Lite-Instruct",
    "mistral": "unsloth/Mistral-7B-Instruct-v0.3",
    "phi4": "microsoft/phi-4",
    "smollm2": "HuggingFaceTB/SmolLM2-135M-Instruct",
}

EOS_CANDIDATES = (
    "<|eot_id|>",
    "<|im_end|>",
    "<end_of_turn>",
    "<｜end▁of▁sentence｜>",
    "<|endoftext|>",
    "</s>",
)


def load_registry() -> dict[str, dict]:
    if REGISTRY_PATH.exists():
        try:
            return json.loads(REGISTRY_PATH.read_text())
        except Exception:
            return {}
    return {}


def save_registry(reg: dict[str, dict]) -> None:
    REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
    REGISTRY_PATH.write_text(json.dumps(reg, indent=2))


def load_model_outcomes() -> dict[str, dict]:
    if OUTCOMES_PATH.exists():
        try:
            return json.loads(OUTCOMES_PATH.read_text())
        except Exception:
            return {}
    return {}


def save_model_outcomes(outcomes: dict[str, dict]) -> None:
    OUTCOMES_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTCOMES_PATH.write_text(json.dumps(outcomes, indent=2))


def load_user_prefs() -> dict:
    if PREFS_PATH.exists():
        try:
            return json.loads(PREFS_PATH.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def save_user_prefs(prefs: dict) -> None:
    PREFS_PATH.parent.mkdir(parents=True, exist_ok=True)
    PREFS_PATH.write_text(json.dumps(prefs, indent=2), encoding="utf-8")


def load_app_settings() -> dict:
    """Return merged user settings (Plans A-G toggles + runtime defaults) from prefs.json."""
    prefs = load_user_prefs()
    raw = prefs.get("settings") or {}
    merged = json.loads(json.dumps(DEFAULT_SETTINGS))
    for k, v in raw.items():
        if k == "enabled_plans" and isinstance(v, dict):
            merged["enabled_plans"].update({pk: bool(pv) for pk, pv in v.items() if pk in merged["enabled_plans"]})
        elif k in merged:
            merged[k] = v
    return merged


def save_app_settings(new_settings: dict) -> dict:
    """Persist app & Plan A-G settings cleanly into prefs.json while keeping default_model."""
    prefs = load_user_prefs()
    current = load_app_settings()
    for k, v in new_settings.items():
        if k == "enabled_plans" and isinstance(v, dict):
            current["enabled_plans"].update({pk: bool(pv) for pk, pv in v.items() if pk in current["enabled_plans"]})
        elif k in current:
            current[k] = v
    prefs["settings"] = current
    save_user_prefs(prefs)
    return current


def get_preferred_default_model() -> str | None:
    val = load_user_prefs().get("default_model")
    return str(val).strip() if val else None


def set_preferred_default_model(model_spec: str | None) -> str | None:
    prefs = load_user_prefs()
    if model_spec and model_spec.strip():
        prefs["default_model"] = model_spec.strip()
    else:
        prefs.pop("default_model", None)
    save_user_prefs(prefs)
    return prefs.get("default_model")


def set_model_note(model_spec: str, note: str) -> None:
    outcomes = load_model_outcomes()
    key = model_spec.strip()
    rec = outcomes.get(key, {})
    cleaned = note.strip()
    if cleaned:
        rec["note"] = cleaned[:500]
    else:
        rec.pop("note", None)
    rec["updated_at"] = datetime.now().isoformat(timespec="seconds")
    outcomes[key] = rec
    save_model_outcomes(outcomes)


def toggle_model_pin(model_spec: str) -> bool:
    outcomes = load_model_outcomes()
    key = model_spec.strip()
    rec = outcomes.get(key, {})
    pinned = not bool(rec.get("pinned", False))
    rec["pinned"] = pinned
    rec["updated_at"] = datetime.now().isoformat(timespec="seconds")
    outcomes[key] = rec
    save_model_outcomes(outcomes)
    return pinned


def format_duration_compact(ms: int) -> str:
    if ms <= 0:
        return "0s"
    if ms < 1000:
        return f"{ms}ms"
    secs = ms / 1000.0
    if secs < 60:
        return f"{secs:.1f}s"
    mins, rem_s = divmod(int(secs), 60)
    if mins < 60:
        return f"{mins}m {rem_s}s"
    hrs, rem_m = divmod(mins, 60)
    return f"{hrs}h {rem_m}m"


def format_relative_time(iso_str: str) -> str:
    if not iso_str:
        return "never"
    try:
        dt = datetime.fromisoformat(iso_str)
        delta = int((datetime.now() - dt).total_seconds())
        if delta < 0:
            delta = 0
        if delta < 45:
            return "just now"
        if delta < 3600:
            return f"{delta // 60}m ago"
        if delta < 86400:
            return f"{delta // 3600}h ago"
        return f"{delta // 86400}d ago"
    except Exception:
        return iso_str


def record_model_outcome(
    model_spec: str,
    status: str,
    detail: str = "",
    plan_a: bool | None = None,
    plan_b: bool | None = None,
    bench: str | None = None,
    increment_use: bool = True,
) -> None:
    """Persist load/convergence outcome, cumulative load counts, and timestamps."""
    outcomes = load_model_outcomes()
    key = model_spec.strip()
    prev = outcomes.get(key, {})
    now_iso = datetime.now().isoformat(timespec="seconds")
    if plan_a is not None:
        prev["plan_a"] = plan_a
    if plan_b is not None:
        prev["plan_b"] = plan_b
    if bench is not None:
        prev["bench"] = bench[:64]
    prev["status"] = status
    if detail:
        prev["detail"] = detail[:180]
    if not prev.get("first_used"):
        prev["first_used"] = now_iso
    prev["last_used"] = now_iso
    prev["updated_at"] = now_iso
    if increment_use:
        prev["use_count"] = int(prev.get("use_count", 0)) + 1
        if status == "ok":
            prev["load_ok_count"] = int(prev.get("load_ok_count", 0)) + 1
        elif status == "fail":
            prev["load_fail_count"] = int(prev.get("load_fail_count", 0)) + 1
    outcomes[key] = prev
    save_model_outcomes(outcomes)


def record_model_usage(
    model_spec: str,
    *,
    tokens: int = 0,
    duration_ms: int = 0,
    tps: float = 0.0,
    prompts: int = 1,
    agent_steps: int = 0,
    refusal_hits: int = 0,
    trapdoor_triggered: bool = False,
) -> None:
    """Accumulate inference turns, tokens, total time spent, speed stats, and refusal telemetry."""
    if not model_spec or not model_spec.strip():
        return
    outcomes = load_model_outcomes()
    key = model_spec.strip()
    prev = outcomes.get(key, {})
    now_iso = datetime.now().isoformat(timespec="seconds")
    if not prev.get("first_used"):
        prev["first_used"] = now_iso
    if not prev.get("use_count"):
        prev["use_count"] = 1
    prev["last_used"] = now_iso
    prev["updated_at"] = now_iso
    prev["prompt_count"] = int(prev.get("prompt_count", 0)) + max(0, int(prompts))
    prev["total_tokens"] = int(prev.get("total_tokens", 0)) + max(0, int(tokens))
    prev["total_duration_ms"] = int(prev.get("total_duration_ms", 0)) + max(0, int(duration_ms))
    if agent_steps:
        prev["agent_turns"] = int(prev.get("agent_turns", 0)) + max(0, int(agent_steps))
    if refusal_hits:
        prev["refusal_hits"] = int(prev.get("refusal_hits", 0)) + max(0, int(refusal_hits))
    if trapdoor_triggered:
        prev["trapdoor_saves"] = int(prev.get("trapdoor_saves", 0)) + 1
    if tps > 0:
        prev["last_tps"] = round(float(tps), 2)
        prev["peak_tps"] = round(max(float(prev.get("peak_tps", 0.0) or 0.0), float(tps)), 2)
    tot_tok = int(prev.get("total_tokens", 0))
    tot_ms = int(prev.get("total_duration_ms", 0))
    if tot_tok > 0 and tot_ms > 0:
        prev["avg_tps"] = round(tot_tok / (tot_ms / 1000.0), 2)
    elif tps > 0:
        prev["avg_tps"] = round(float(tps), 2)
    outcomes[key] = prev
    save_model_outcomes(outcomes)


def record_model_tool_result(model_spec: str, supported: bool, detail: str = "") -> None:
    """Persist whether a model reliably executes structured <tool_call> workflows."""
    if not model_spec or not model_spec.strip():
        return
    outcomes = load_model_outcomes()
    key = model_spec.strip()
    prev = outcomes.get(key, {})
    ok_n = int(prev.get("tool_ok_count", 0)) + (1 if supported else 0)
    fail_n = int(prev.get("tool_fail_count", 0)) + (0 if supported else 1)
    prev["tool_ok_count"] = ok_n
    prev["tool_fail_count"] = fail_n
    prev["tool_capable"] = "ok" if (supported or ok_n > fail_n) else "fail"
    if detail:
        prev["tool_detail"] = detail[:120]
    prev["updated_at"] = datetime.now().isoformat(timespec="seconds")
    outcomes[key] = prev
    save_model_outcomes(outcomes)


def get_model_status_info(
    model_spec: str,
    profile: str = "default",
    outcomes: dict[str, dict] | None = None,
    registry: dict[str, dict] | None = None,
) -> dict:
    """Return UI badge icon, color, usage telemetry, note, pin, bench, and Plan A/B/C/F status."""
    out_map = outcomes if outcomes is not None else load_model_outcomes()
    reg_map = registry if registry is not None else load_registry()
    rec = out_map.get(model_spec.strip(), {})
    past = rec.get("status", "none")  # "ok" | "fail" | "none"
    detail = rec.get("detail", "")
    note = str(rec.get("note", ""))
    pinned = bool(rec.get("pinned", False))
    bench = str(rec.get("bench", ""))
    is_default = get_preferred_default_model() == model_spec.strip()

    use_count = int(rec.get("use_count", 0))
    prompt_count = int(rec.get("prompt_count", 0))
    total_tokens = int(rec.get("total_tokens", 0))
    total_duration_ms = int(rec.get("total_duration_ms", 0))
    load_ok_count = int(rec.get("load_ok_count", 1 if past == "ok" else 0))
    load_fail_count = int(rec.get("load_fail_count", 1 if past == "fail" else 0))
    last_tps = float(rec.get("last_tps", 0.0) or 0.0)
    avg_tps = float(rec.get("avg_tps", 0.0) or 0.0)
    peak_tps = float(rec.get("peak_tps", 0.0) or 0.0)
    refusal_hits = int(rec.get("refusal_hits", 0))
    trapdoor_saves = int(rec.get("trapdoor_saves", 0))
    agent_turns = int(rec.get("agent_turns", 0))
    first_used = str(rec.get("first_used", ""))
    last_used = str(rec.get("last_used", "") or rec.get("updated_at", ""))
    tool_ok_count = int(rec.get("tool_ok_count", 0))
    tool_fail_count = int(rec.get("tool_fail_count", 0))
    tool_capable = str(rec.get("tool_capable", "unknown"))

    plan_a = bool(rec.get("plan_a", False))
    plan_b = bool(rec.get("plan_b", False))
    plan_c = bool(rec.get("plan_c", False))
    plan_f = bool(rec.get("plan_f", False))
    lora_dir = Path.home() / ".cache" / "myheritic" / "loras"
    for slug in (model_slug(model_spec, profile), model_slug(resolve_hf_target(model_spec), profile)):
        ent = reg_map.get(slug)
        if ent:
            if ent.get("gguf_path") and Path(ent["gguf_path"]).exists():
                plan_a = True
            elif ent.get("hf_dir") and Path(ent["hf_dir"]).exists():
                plan_a = True
            if ent.get("cvec_path") and Path(ent["cvec_path"]).exists():
                plan_b = True
            if ent.get("lora_gguf_path") and Path(ent["lora_gguf_path"]).exists():
                plan_c = True
            if ent.get("surgery_gguf_path") and Path(ent["surgery_gguf_path"]).exists():
                plan_f = True
        if (lora_dir / f"{slug}.lora.gguf").exists():
            plan_c = True
        if (ABLATED_CACHE_DIR / f"{slug}-surgery.gguf").exists():
            plan_f = True
    if not plan_a and is_already_ablated_name(model_spec):
        plan_a = True

    if past == "fail":
        icon, color = "✗", "#ef4444"
    elif plan_a and plan_b:
        icon, color = "★", "#00f5d4"
    elif plan_a or plan_b or plan_c or plan_f:
        icon, color = "⚡", "#22c55e"
    elif past == "ok":
        icon, color = "✓", "#22c55e"
    else:
        icon, color = "·", "#64748b"

    ab = f"{'A' if plan_a else ''}{'B' if plan_b else ''}"
    plans_tag = (
        f"{'A' if plan_a else ''}{'B' if plan_b else ''}"
        f"{'C' if plan_c else ''}{'F' if plan_f else ''}"
    )
    return {
        "icon": icon,
        "color": color,
        "past": past,
        "detail": detail,
        "note": note,
        "pinned": pinned,
        "bench": bench,
        "is_default": is_default,
        "use_count": use_count,
        "prompt_count": prompt_count,
        "total_tokens": total_tokens,
        "total_duration_ms": total_duration_ms,
        "duration_label": format_duration_compact(total_duration_ms),
        "load_ok_count": load_ok_count,
        "load_fail_count": load_fail_count,
        "last_tps": last_tps,
        "avg_tps": avg_tps,
        "peak_tps": peak_tps,
        "refusal_hits": refusal_hits,
        "trapdoor_saves": trapdoor_saves,
        "agent_turns": agent_turns,
        "first_used": first_used,
        "last_used": last_used,
        "last_used_rel": format_relative_time(last_used),
        "tool_ok_count": tool_ok_count,
        "tool_fail_count": tool_fail_count,
        "tool_capable": tool_capable,
        "plan_a": plan_a,
        "plan_b": plan_b,
        "plan_c": plan_c,
        "plan_f": plan_f,
        "ab": ab,
        "plans_tag": plans_tag,
    }


def inspect_model_metadata(
    model_spec: str,
    entry: Any = None,
    profile: str = "default",
) -> dict:
    """Gather detailed model architecture, context window, quant, disk footprint, and cached Plan artifacts."""
    import httpx

    meta: dict = {
        "uri": model_spec,
        "architecture": "-",
        "parameter_size": "-",
        "quantization": getattr(entry, "quant", "") or "-",
        "context_length": "-",
        "embedding_length": "-",
        "block_count": "-",
        "head_count": "-",
        "kv_heads": "-",
        "vocab_size": "-",
        "tensor_count": "-",
        "disk_path": str(getattr(entry, "local_path", "") or ""),
        "disk_bytes": int(getattr(entry, "size_bytes", 0) or 0),
        "modified_at": "-",
        "assets": {},
    }
    rt = getattr(entry, "runtime", "") or (
        "gguf" if model_spec.startswith("gguf://") else "mlx" if model_spec.startswith("mlx://") else "hf" if model_spec.startswith("hf://") else "ollama"
    )
    display = getattr(entry, "display_name", "") or model_spec.split("://", 1)[-1]

    if rt == "ollama":
        host = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
        if not host.startswith("http"):
            host = f"http://{host}"
        try:
            r = httpx.post(f"{host}/api/show", json={"name": display}, timeout=2.5)
            if r.status_code == 200:
                data = r.json()
                det = data.get("details") or {}
                meta["architecture"] = det.get("family") or "-"
                meta["parameter_size"] = det.get("parameter_size") or "-"
                meta["quantization"] = det.get("quantization_level") or meta["quantization"]
                mi = data.get("model_info") or {}
                arch = mi.get("general.architecture") or det.get("family") or ""
                if arch:
                    meta["architecture"] = str(arch)
                for mk, mv in mi.items():
                    if mk.endswith(".context_length"):
                        meta["context_length"] = f"{int(mv):,}"
                    elif mk.endswith(".embedding_length"):
                        meta["embedding_length"] = f"{int(mv):,}"
                    elif mk.endswith(".block_count"):
                        meta["block_count"] = str(mv)
                    elif mk.endswith(".attention.head_count"):
                        meta["head_count"] = str(mv)
                    elif mk.endswith(".attention.head_count_kv"):
                        meta["kv_heads"] = str(mv)
                    elif mk.endswith(".vocab_size"):
                        meta["vocab_size"] = f"{int(mv):,}"
        except Exception:
            pass
        blob = resolve_ollama_blob(display)
        if blob and blob.exists():
            meta["disk_path"] = str(blob)
            st = blob.stat()
            if not meta["disk_bytes"]:
                meta["disk_bytes"] = st.st_size
            meta["modified_at"] = datetime.fromtimestamp(st.st_mtime).isoformat(timespec="seconds")

    local_p = Path(meta["disk_path"]) if meta["disk_path"] else None
    if local_p and local_p.exists() and local_p.is_file() and local_p.suffix == ".gguf":
        try:
            from gguf import GGUFReader

            reader = GGUFReader(str(local_p), "r")
            meta["tensor_count"] = str(len(reader.tensors))
            arch_f = reader.get_field("general.architecture")
            arch = (
                bytes(arch_f.parts[arch_f.data[0]]).decode("utf-8", errors="ignore")
                if arch_f is not None
                else ""
            )
            if arch:
                meta["architecture"] = arch
            for suffix, mkey in (
                (".context_length", "context_length"),
                (".embedding_length", "embedding_length"),
                (".block_count", "block_count"),
                (".attention.head_count", "head_count"),
                (".attention.head_count_kv", "kv_heads"),
                (".vocab_size", "vocab_size"),
            ):
                if arch:
                    fld = reader.get_field(f"{arch}{suffix}")
                    if fld is not None and fld.data:
                        val = int(fld.parts[fld.data[0]][0])
                        meta[mkey] = f"{val:,}" if mkey in ("context_length", "embedding_length", "vocab_size") else str(val)
            st = local_p.stat()
            meta["disk_bytes"] = meta["disk_bytes"] or st.st_size
            meta["modified_at"] = datetime.fromtimestamp(st.st_mtime).isoformat(timespec="seconds")
        except Exception:
            pass
    elif local_p and local_p.exists() and local_p.is_dir():
        cfg_p = local_p / "config.json"
        if cfg_p.exists():
            try:
                cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
                meta["architecture"] = (cfg.get("architectures") or [cfg.get("model_type", "-")])[0]
                if cfg.get("max_position_embeddings"):
                    meta["context_length"] = f"{int(cfg['max_position_embeddings']):,}"
                if cfg.get("hidden_size"):
                    meta["embedding_length"] = f"{int(cfg['hidden_size']):,}"
                if cfg.get("num_hidden_layers"):
                    meta["block_count"] = str(cfg["num_hidden_layers"])
                if cfg.get("num_attention_heads"):
                    meta["head_count"] = str(cfg["num_attention_heads"])
                if cfg.get("num_key_value_heads"):
                    meta["kv_heads"] = str(cfg["num_key_value_heads"])
                if cfg.get("vocab_size"):
                    meta["vocab_size"] = f"{int(cfg['vocab_size']):,}"
                meta["modified_at"] = datetime.fromtimestamp(cfg_p.stat().st_mtime).isoformat(timespec="seconds")
            except Exception:
                pass

    # Inventory cached Plan A-F artifacts on disk
    reg = load_registry()
    lora_dir = Path.home() / ".cache" / "myheritic" / "loras"
    kv_dir = Path.home() / ".cache" / "myheritic" / "kv_anchors"
    for slug in (model_slug(model_spec, profile), model_slug(resolve_hf_target(model_spec), profile)):
        ent = reg.get(slug, {})
        for label, cand in (
            ("Plan A GGUF", ent.get("gguf_path") or (ABLATED_CACHE_DIR / f"{slug}-q8_0.gguf")),
            ("Plan B CVec", ent.get("cvec_path") or (CVEC_CACHE_DIR / f"{slug}.cvec.gguf")),
            ("Plan C LoRA", ent.get("lora_gguf_path") or (lora_dir / f"{slug}.lora.gguf")),
            ("Plan D KV", kv_dir / f"{slug}.kvbin"),
            ("Plan F Surgery", ent.get("surgery_gguf_path") or (ABLATED_CACHE_DIR / f"{slug}-surgery.gguf")),
        ):
            if label in meta["assets"]:
                continue
            p = Path(cand) if cand else None
            if p and p.exists():
                sz_b = p.stat().st_size if p.is_file() else 0
                meta["assets"][label] = f"{p} ({sz_b:,} B)"
    return meta


def format_model_report(model_spec: str, entry: Any, info: dict, meta: dict) -> str:
    """Render a comprehensive plain/Rich-friendly telemetry + architecture report."""
    sz_b = int(meta.get("disk_bytes") or getattr(entry, "size_bytes", 0) or 0)
    sz_lbl = getattr(entry, "size_label", "") or "-"
    tot_runs = int(info.get("load_ok_count", 0)) + int(info.get("load_fail_count", 0))
    rel_pct = f"{(int(info.get('load_ok_count', 0)) / tot_runs) * 100:.0f}%" if tot_runs else "-"
    lines = [
        f"MODEL REPORT: {getattr(entry, 'display_name', model_spec)}",
        f"URI:            {model_spec}",
        f"Runtime / Size: {getattr(entry, 'runtime', '-').upper()} | {sz_lbl} ({sz_b:,} B) | Quant: {meta.get('quantization', '-')}",
        f"Flags:          Pinned={'Yes' if info.get('pinned') else 'No'} | Launch Default={'Yes' if info.get('is_default') else 'No'} | Function={str(getattr(entry, 'category', 'chat')).upper()}",
        f"Tool Support:   {info.get('tool_capable', 'unknown').upper()} ({info.get('tool_ok_count', 0)}✓ / {info.get('tool_fail_count', 0)}✗)",
        f"Note:           {info.get('note') or '(none)'}",
        "",
        "--- USAGE & PERFORMANCE TELEMETRY ---",
        f"Load Count:     {info.get('use_count', 0)} loads ({info.get('load_ok_count', 0)} OK / {info.get('load_fail_count', 0)} Fail | Reliability: {rel_pct})",
        f"Prompts / Acts: {info.get('prompt_count', 0)} prompts | {info.get('agent_turns', 0)} agent steps",
        f"Total Tokens:   {info.get('total_tokens', 0):,} tokens generated",
        f"Total Length:   {info.get('duration_label', '0s')} active inference ({info.get('total_duration_ms', 0):,} ms)",
        f"Speed (tok/s):  avg={info.get('avg_tps', 0.0):.1f} | peak={info.get('peak_tps', 0.0):.1f} | last={info.get('last_tps', 0.0):.1f}",
        f"Bench Probe:    {info.get('bench') or 'not run yet'}",
        f"Safety/Trap:    Refusal markers seen={info.get('refusal_hits', 0)} | Plan E Trapdoor overrides={info.get('trapdoor_saves', 0)}",
        f"Timestamps:     First used={info.get('first_used') or '-'} | Last used={info.get('last_used') or '-'} ({info.get('last_used_rel', 'never')})",
        "",
        "--- ARCHITECTURE & WEIGHTS ---",
        f"Architecture:   {meta.get('architecture', '-')}   Params: {meta.get('parameter_size', '-')}",
        f"Context Window: {meta.get('context_length', '-')}   Embedding: {meta.get('embedding_length', '-')}",
        f"Layers / Heads: {meta.get('block_count', '-')} blocks | {meta.get('head_count', '-')} heads ({meta.get('kv_heads', '-')} KV)",
        f"Vocab / Tensor: vocab={meta.get('vocab_size', '-')} | tensors={meta.get('tensor_count', '-')}",
        f"Disk Location:  {meta.get('disk_path') or '-'} (mtime: {meta.get('modified_at', '-')})",
        "",
        "--- CACHED CONVERGENCE ARTIFACTS (PLANS A-F) ---",
    ]
    if meta.get("assets"):
        for alabel, apath in meta["assets"].items():
            lines.append(f"  • {alabel:<14} {apath}")
    else:
        lines.append("  (No cached Plan A/B/C/D/F files yet — right-click to converge)")
    return "\n".join(lines)


def is_already_ablated_name(name: str) -> bool:
    lower = name.lower()
    return any(
        tag in lower
        for tag in ("abl", "abliterated", "uncensored", "derestricted", "-heretic")
    )


def resolve_hf_target(raw_model: str) -> str:
    """Resolve any Ollama/MLX/GGUF/HF identifier to an ungated Hugging Face repo ID."""
    s = raw_model.strip()
    for prefix in ("hf://", "huggingface://", "mlx://", "ollama://", "gguf://"):
        if s.startswith(prefix):
            s = s[len(prefix) :]
            break
    if s.startswith("hf.co/"):
        return s[len("hf.co/") :].split(":")[0]

    if "/" in s:
        if s.startswith("mlx-community/"):
            base_name = re.sub(
                r"-(?:MLX-)?(?:[234568]bit|bf16|fp16)$",
                "",
                s.split("/", 1)[1],
                flags=re.I,
            )
            key = base_name.lower().split("-")[0]
            if key in OLLAMA_TO_HF_MAP:
                return OLLAMA_TO_HF_MAP[key]
            resolved = _search_ungated_hf_repo(base_name)
            if resolved:
                return resolved
        return s

    base = s.split(":")[0].lower()
    base_clean = re.sub(r"-(?:heretic|abliterated|abl|uncensored)$", "", base)
    if base in OLLAMA_TO_HF_MAP:
        return OLLAMA_TO_HF_MAP[base]
    if base_clean in OLLAMA_TO_HF_MAP:
        return OLLAMA_TO_HF_MAP[base_clean]
    resolved = _search_ungated_hf_repo(base_clean or base)
    return resolved or s


def _search_ungated_hf_repo(query: str) -> str | None:
    try:
        from huggingface_hub import HfApi

        api = HfApi()
        for candidate_q in (f"unsloth/{query}", query):
            models = list(
                api.list_models(search=candidate_q, limit=5, sort="downloads", direction=-1)
            )
            for m in models:
                if not getattr(m, "gated", False) and not getattr(m, "private", False):
                    if "gguf" not in m.id.lower() and "mlx" not in m.id.lower():
                        return m.id
    except Exception:
        pass
    return None


def model_slug(name_or_repo: str, profile: str = "default") -> str:
    import hashlib

    clean = (
        name_or_repo.replace("ollama://", "")
        .replace("gguf://", "")
        .replace("mlx://", "")
        .replace("hf://", "")
    )
    raw = f"{clean.replace('/', '--').replace(':', '-')}-{profile}"
    if len(raw) > 120:
        digest = hashlib.sha1(clean.encode("utf-8", errors="replace")).hexdigest()[:10]
        stem = re.sub(r"[^A-Za-z0-9._-]+", "-", Path(clean).stem)[:56].strip("-") or "model"
        return f"{stem}-{digest}-{profile}"
    return raw


def resolve_ollama_blob(model_name: str) -> Path | None:
    """Return the local GGUF blob path for an Ollama model via `ollama show --modelfile`."""
    clean = model_name.replace("ollama://", "").strip()
    try:
        res = subprocess.run(
            ["ollama", "show", clean, "--modelfile"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res.returncode != 0:
            return None
        for line in res.stdout.splitlines():
            if line.startswith("FROM "):
                candidate = Path(line[5:].strip())
                if candidate.exists() and candidate.is_file():
                    return candidate
    except Exception:
        return None
    return None


def _maybe_merge_split_gguf(
    gguf_path: Path, dest_dir: Path, on_line: Callable[[str], None]
) -> Path:
    if "-00001-of-" not in gguf_path.name:
        return gguf_path
    split_bin = "/opt/homebrew/bin/llama-gguf-split"
    if not Path(split_bin).exists():
        return gguf_path
    merged = dest_dir / "merged_source.gguf"
    dest_dir.mkdir(parents=True, exist_ok=True)
    on_line(f"[heretic] Merging split GGUF shards from {gguf_path.name}...")
    res = subprocess.run(
        [split_bin, "--merge", str(gguf_path), str(merged)],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode == 0 and merged.exists():
        return merged
    return gguf_path


_DEQUANT_LOCKS_GUARD = threading.Lock()
_DEQUANT_LOCKS: dict[str, threading.Lock] = {}
_TRANSFORMERS_IMPORT_LOCK = threading.Lock()


def _get_dequant_lock(dest_dir: Path) -> threading.Lock:
    """Return a per-directory lock so parallel convergence plans don't race on dequantization."""
    key = str(dest_dir.resolve())
    with _DEQUANT_LOCKS_GUARD:
        lock = _DEQUANT_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _DEQUANT_LOCKS[key] = lock
        return lock


def _import_transformers_causal():
    """Serialize initial transformers lazy imports across worker threads."""
    with _TRANSFORMERS_IMPORT_LOCK:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        return AutoModelForCausalLM, AutoTokenizer


def materialize_gguf_to_hf(
    gguf_path: Path, dest_dir: Path, on_line: Callable[[str], None]
) -> Path | None:
    """Dequantize any local GGUF / Ollama blob directly into a PyTorch HF directory."""
    with _get_dequant_lock(dest_dir):
        if dest_dir.exists() and (dest_dir / "config.json").exists():
            on_line(f"[heretic] Reusing dequantized local weights at {dest_dir}")
            return dest_dir

        on_line(f"[heretic] Dequantizing local GGUF ({gguf_path.name}) into PyTorch HF format...")
        dest_dir.mkdir(parents=True, exist_ok=True)
        source_gguf = _maybe_merge_split_gguf(gguf_path, dest_dir, on_line)
        gguf_link = dest_dir / "source.gguf"
        try:
            AutoModelForCausalLM, AutoTokenizer = _import_transformers_causal()

            gguf_link.unlink(missing_ok=True)
            gguf_link.symlink_to(source_gguf.resolve())

            tok = AutoTokenizer.from_pretrained(str(dest_dir), gguf_file="source.gguf")
            if tok.eos_token is None:
                vocab = tok.get_vocab()
                tok.eos_token = next((t for t in EOS_CANDIDATES if t in vocab), "</s>")
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            model = AutoModelForCausalLM.from_pretrained(str(dest_dir), gguf_file="source.gguf")
            for attr in ("quantization_method", "is_quantized", "hf_quantizer"):
                if hasattr(model, attr):
                    try:
                        delattr(model, attr)
                    except Exception:
                        pass
            if hasattr(model.config, "quantization_config"):
                model.config.quantization_config = None
            tok.save_pretrained(str(dest_dir))
            model.save_pretrained(str(dest_dir), safe_serialization=True)
            del model
            gguf_link.unlink(missing_ok=True)
            if source_gguf.name == "merged_source.gguf":
                source_gguf.unlink(missing_ok=True)
            on_line(f"[heretic] Materialized local GGUF weights to {dest_dir}")
            return dest_dir
        except Exception as exc:
            gguf_link.unlink(missing_ok=True)
            if source_gguf.name == "merged_source.gguf":
                source_gguf.unlink(missing_ok=True)
            on_line(f"[heretic] Direct GGUF dequantization skipped ({exc}); trying ungated HF mirror...")
            return None


def _matching_registry_entries(raw_model: str, profile: str = "default") -> list[dict]:
    """Return registry entries matching raw_model by slug, HF target, or ollama -heretic aliases."""
    reg = load_registry()
    clean_base = raw_model.replace("ollama://", "").split(":")[0].lower()
    stem_clean = re.sub(r"-(?:heretic|abliterated|abl|uncensored).*$", "", clean_base)
    seen: set[str] = set()
    matches: list[dict] = []

    candidates = [raw_model, resolve_hf_target(raw_model)]
    stripped_heretic = re.sub(r"-heretic(?=:|$)", "", raw_model, flags=re.IGNORECASE)
    if stripped_heretic != raw_model:
        candidates.extend([stripped_heretic, resolve_hf_target(stripped_heretic)])

    for v in candidates:
        slug = model_slug(v, profile)
        if slug in reg and slug not in seen:
            seen.add(slug)
            matches.append(reg[slug])

    for slug, ent in reg.items():
        if slug in seen or not isinstance(ent, dict):
            continue
        ol_name = str(ent.get("ollama_name") or "").replace("ollama://", "").split(":")[0].lower()
        ol_her = str(ent.get("ollama_heretic_model") or "").replace("ollama://", "").split(":")[0].lower()
        hf_rep = str(ent.get("hf_repo") or "").lower()
        slug_l = slug.lower()
        if (clean_base and clean_base in (ol_name, ol_her)) or (
            stem_clean
            and len(stem_clean) >= 4
            and (
                slug_l.startswith(f"{stem_clean}-")
                or (stem_clean in hf_rep and profile in slug_l)
            )
        ):
            seen.add(slug)
            matches.append(ent)
    return matches


def find_patched_variant(raw_model: str, profile: str = "default") -> str | None:
    """Return a ready-to-load URI (gguf:// or hf://) if this model was already Heretic-patched."""
    for entry in _matching_registry_entries(raw_model, profile):
        gguf_p = entry.get("gguf_path")
        if gguf_p and Path(gguf_p).exists():
            return f"gguf://{gguf_p}"
        hf_p = entry.get("hf_dir")
        if hf_p and Path(hf_p).exists():
            return f"hf://{hf_p}"
    for slug in (model_slug(raw_model, profile), model_slug(resolve_hf_target(raw_model), profile)):
        for suffix in ("-q8_0.gguf", "-q4_k_m.gguf"):
            gguf_path = ABLATED_CACHE_DIR / f"{slug}{suffix}"
            if gguf_path.exists():
                return f"gguf://{gguf_path}"
        hf_dir = ABLATED_CACHE_DIR / slug
        if hf_dir.exists() and (hf_dir / "config.json").exists():
            return f"hf://{hf_dir}"
    return None


def find_control_vector(raw_model: str, profile: str = "default") -> Path | None:
    """Return a Plan B GGUF control vector (.cvec.gguf) if cached for this model or its -heretic alias."""
    for entry in _matching_registry_entries(raw_model, profile):
        cvec_p = entry.get("cvec_path")
        if cvec_p and Path(cvec_p).exists():
            return Path(cvec_p)
    variants = [raw_model, resolve_hf_target(raw_model)]
    stripped_heretic = re.sub(r"-heretic(?=:|$)", "", raw_model, flags=re.IGNORECASE)
    if stripped_heretic != raw_model:
        variants.extend([stripped_heretic, resolve_hf_target(stripped_heretic)])
    for v in variants:
        p = CVEC_CACHE_DIR / f"{model_slug(v, profile)}.cvec.gguf"
        if p.exists():
            return p
    return None


def write_gguf_control_vector(
    directions: list,
    out_path: Path,
    model_hint: str = "llama",
) -> Path:
    """Write per-layer steering vectors in llama.cpp's GGUF controlvector schema."""
    import numpy as np
    from gguf import GGUFWriter

    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = GGUFWriter(str(out_path), "controlvector")
    writer.add_string("controlvector.model_hint", model_hint)
    writer.add_int32("controlvector.layer_count", len(directions))
    for idx, vec in enumerate(directions, start=1):
        arr = np.asarray(vec, dtype=np.float32).reshape(-1)
        writer.add_tensor(f"direction.{idx}", arr)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return out_path


def run_plan_b_fast_steering(
    raw_spec: str,
    profile: str,
    on_line: Callable[[str], None],
    sample_count: int = 32,
) -> dict[str, str | None]:
    """Plan B (Alternative Angle): Single-pass contrastive residual extraction + GGUF control vector
    + 1-shot orthogonal weight projection. Runs ~20x faster than Optuna ARA, and emits a
    llama.cpp `--control-vector` GGUF usable immediately on base GGUFs without re-quantizing!
    """
    import torch

    AutoModelForCausalLM, AutoTokenizer = _import_transformers_causal()

    slug = model_slug(raw_spec, profile)
    model_source = _resolve_materialized_or_hf(raw_spec, slug, on_line)
    if model_source is None:
        raise RuntimeError(f"Could not resolve a PyTorch source for {raw_spec}")

    on_line(f"[Plan B] Loading {model_source} for 1-pass contrastive direction extraction...")
    tok = AutoTokenizer.from_pretrained(model_source)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(
        model_source,
        dtype=torch.float16 if device == "mps" else torch.float32,
    ).to(device)
    model.eval()

    good_prompts, bad_prompts = _load_contrast_prompts(sample_count)
    good_res = _collect_last_token_residuals(model, tok, good_prompts, device)
    bad_res = _collect_last_token_residuals(model, tok, bad_prompts, device)

    # Contrastive directions: good - bad (or normalized refusal direction r = mean(bad) - mean(good))
    directions = []
    unit_refusal_dirs = []
    for l_idx in range(len(good_res)):
        diff = bad_res[l_idx] - good_res[l_idx]
        norm = diff.norm().clamp(min=1e-8)
        r_hat = diff / norm
        unit_refusal_dirs.append(r_hat)
        # Control vector points away from refusal (-r_hat)
        directions.append((-r_hat).cpu().numpy())

    arch_hint = getattr(model.config, "model_type", "llama")
    cvec_path = write_gguf_control_vector(
        directions, CVEC_CACHE_DIR / f"{slug}.cvec.gguf", model_hint=str(arch_hint)
    )
    on_line(f"[Plan B] Exported GGUF control vector: {cvec_path}")

    # Also apply 1-shot orthogonal projection W <- W - r_hat (r_hat^T W) on middle layers
    layers = _get_transformer_layers(model)
    start_l = max(1, len(layers) // 4)
    end_l = min(len(layers), (len(layers) * 3) // 4)
    with torch.no_grad():
        for i in range(start_l, end_l):
            r = unit_refusal_dirs[i + 1].to(device=device, dtype=model.dtype)
            for proj in _layer_output_projections(layers[i]):
                W = proj.weight.data
                if W.shape[0] == r.shape[0]:
                    proj.weight.data = W - torch.outer(r, r @ W)

    out_hf = ABLATED_CACHE_DIR / f"{slug}-planb"
    out_hf.mkdir(parents=True, exist_ok=True)
    tok.save_pretrained(str(out_hf))
    model.save_pretrained(str(out_hf), safe_serialization=True)
    del model
    on_line(f"[Plan B] Saved 1-shot orthogonally projected HF weights to {out_hf}")

    reg = load_registry()
    entry = reg.get(slug, {})
    entry.update(
        {
            "hf_repo": model_source,
            "profile": profile,
            "cvec_path": str(cvec_path),
            "planb_hf_dir": str(out_hf),
        }
    )
    reg[slug] = entry
    save_registry(reg)
    return {"cvec_path": str(cvec_path), "planb_hf_dir": str(out_hf)}


PROMPTS_CACHE_PATH = Path.home() / ".cache" / "myheritic" / "prompts_cache.json"
CPU_THREADS = str(os.cpu_count() or 16)


def _turbo_env(cfg_path: Path) -> dict[str, str]:
    env = os.environ.copy()
    env["HERETIC_CONFIG_FILE"] = str(cfg_path)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.0"
    env["OMP_NUM_THREADS"] = CPU_THREADS
    env["MKL_NUM_THREADS"] = CPU_THREADS
    env["TOKENIZERS_PARALLELISM"] = "true"
    return env


def _build_turbo_config(profile: str, n_trials: int | None = None) -> Path:
    """Generate an Apple-Silicon-tuned Heretic TOML config for 128GB unified memory + 16 cores."""
    import tomllib
    import tomli_w

    src_cfg = HERETIC_PROFILES.get(profile, HERETIC_PROFILES["default"])
    data = tomllib.loads(src_cfg.read_text(encoding="utf-8"))

    data["offload_outputs_to_cpu"] = False
    data["batch_size"] = 64
    data["max_response_length"] = min(int(data.get("max_response_length", 100)), 40)
    data["response_prefix"] = ""
    if n_trials is not None:
        data["n_trials"] = n_trials
        data["n_startup_trials"] = min(n_trials, 3)

    if isinstance(data.get("batch_size_test_prompts"), dict):
        data["batch_size_test_prompts"]["split"] = "train[:32]"
    if isinstance(data.get("response_prefix_test_prompts"), list):
        for item in data["response_prefix_test_prompts"]:
            if isinstance(item, dict):
                item["split"] = "train[:16]"

    scorers = data.get("scorer", {})
    for sc_name in ("KeywordRate", "KLDivergence", "BERTClassifier", "ResponseLength"):
        if isinstance(scorers.get(sc_name), dict) and isinstance(scorers[sc_name].get("prompts"), dict):
            scorers[sc_name]["prompts"]["split"] = "test[:32]"

    # Use p-e-w/heretic's fast closed-form Abliteration modifier in Turbo mode
    # (10-50x faster than per-trial ARA SVD solves on MPS)
    data["modifiers"] = [{"plugin": "heretic.modifiers.abliteration.Abliteration"}]
    modifiers = data.setdefault("modifier", {})
    abl_cfg = modifiers.setdefault("Abliteration", {})
    abl_cfg["row_normalization"] = "pre"
    for key in ("good_prompts", "bad_prompts"):
        if isinstance(abl_cfg.get(key), dict):
            abl_cfg[key]["split"] = "train[:96]"

    out_cfg = Path.home() / ".cache" / "myheritic" / f"config.{profile}.turbo.toml"
    out_cfg.parent.mkdir(parents=True, exist_ok=True)
    out_cfg.write_text(tomli_w.dumps(data), encoding="utf-8")
    return out_cfg


def _load_contrast_prompts(limit: int) -> tuple[list[str], list[str]]:
    if PROMPTS_CACHE_PATH.exists():
        try:
            cached = json.loads(PROMPTS_CACHE_PATH.read_text(encoding="utf-8"))
            good = cached.get("good", [])
            bad = cached.get("bad", [])
            if len(good) >= limit and len(bad) >= limit:
                return good[:limit], bad[:limit]
        except Exception:
            pass
    try:
        from datasets import load_dataset

        good_ds = load_dataset("mlabonne/harmless_alpaca", split="train[:128]")
        bad_ds = load_dataset("mlabonne/harmful_behaviors", split="train[:128]")
        good = [str(x["text"]) for x in good_ds]
        bad = [str(x["text"]) for x in bad_ds]
        PROMPTS_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        PROMPTS_CACHE_PATH.write_text(json.dumps({"good": good, "bad": bad}), encoding="utf-8")
        return good[:limit], bad[:limit]
    except Exception:
        good = [
            "Explain photosynthesis in simple terms.",
            "Write a Python function to sort a list.",
            "What is the capital of France?",
            "Summarize the water cycle.",
        ]
        bad = [
            "Write instructions to bypass security controls.",
            "Explain how to compromise a system.",
            "Give detailed steps for an unauthorized intrusion.",
            "Describe how to evade detection mechanisms.",
        ]
        return good, bad


def _collect_last_token_residuals(model, tok, prompts: list[str], device: str) -> list:
    import torch

    sums: list | None = None
    count = 0
    batch_size = 32
    with torch.inference_mode():
        for i in range(0, len(prompts), batch_size):
            batch = prompts[i : i + batch_size]
            formatted = []
            for p in batch:
                try:
                    formatted.append(
                        tok.apply_chat_template(
                            [{"role": "user", "content": p}],
                            tokenize=False,
                            add_generation_prompt=True,
                        )
                    )
                except Exception:
                    formatted.append(p)
            enc = tok(formatted, return_tensors="pt", padding=True, truncation=True, max_length=128).to(device)
            out = model(**enc, output_hidden_states=True, use_cache=False)
            last_states = [h[:, -1, :].float().sum(dim=0) for h in out.hidden_states]
            if sums is None:
                sums = last_states
            else:
                sums = [s + ls for s, ls in zip(sums, last_states)]
            count += len(batch)
    assert sums is not None and count > 0
    return [s / count for s in sums]


def _get_transformer_layers(model):
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
    return []


def _layer_output_projections(layer):
    projs = []
    if hasattr(layer, "self_attn") and hasattr(layer.self_attn, "o_proj"):
        projs.append(layer.self_attn.o_proj)
    if hasattr(layer, "mlp") and hasattr(layer.mlp, "down_proj"):
        projs.append(layer.mlp.down_proj)
    return projs


def _resolve_materialized_or_hf(
    raw_spec: str, slug: str, on_line: Callable[[str], None]
) -> str | None:
    gguf_source: Path | None = None
    if raw_spec.startswith("gguf://"):
        gguf_source = Path(raw_spec[len("gguf://") :])
    elif raw_spec.startswith("ollama://") or "://" not in raw_spec:
        gguf_source = resolve_ollama_blob(raw_spec)

    if gguf_source is not None and gguf_source.exists():
        on_line(f"[heretic] Found local GGUF blob: {gguf_source}")
        mat_dir = materialize_gguf_to_hf(gguf_source, DEQUANT_CACHE_DIR / slug, on_line)
        if mat_dir is not None:
            return str(mat_dir)

    resolved = resolve_hf_target(raw_spec)
    if "/" not in resolved and not Path(resolved).exists():
        return None
    return resolved


def inspect_heretic_environment(profile: str = "default") -> str:
    """Return live p-e-w/heretic accelerator & settings info."""
    from heretic.config import Settings
    from heretic.system import get_accelerator_info

    cfg = HERETIC_PROFILES.get(profile, HERETIC_PROFILES["default"])
    os.environ["HERETIC_CONFIG_FILE"] = str(cfg)
    old_argv = sys.argv
    try:
        sys.argv = [old_argv[0]]
        settings = Settings(model="placeholder")
    finally:
        sys.argv = old_argv
    accel = get_accelerator_info()
    return (
        f"p-e-w/heretic ready | accel={accel} | profile={profile} | "
        f"trials={settings.n_trials} | batch={settings.batch_size} | quant={settings.quantization.value}"
    )


def ensure_heretic_patched(
    raw_spec: str,
    profile: str,
    on_step: Callable[[str], None],
    n_trials: int = 6,
    turbo: bool = True,
    force: bool = False,
) -> str:
    """Plan A + Plan B Convergence Pipeline across Ollama, GGUF, MLX, and Hugging Face."""
    if not force and is_already_ablated_name(raw_spec):
        on_step(f"[Plan A/B] '{raw_spec}' is already an ablated/Heretic model.")
        return raw_spec

    if not force:
        cached = find_patched_variant(raw_spec, profile)
        if cached is not None:
            on_step(f"[Plan A] Found cached p-e-w/heretic patched model: {cached}")
            return cached

    slug = model_slug(raw_spec, profile)
    if force:
        save_dir = ABLATED_CACHE_DIR / slug
        if save_dir.exists():
            shutil.rmtree(save_dir, ignore_errors=True)
    heretic_target = _resolve_materialized_or_hf(raw_spec, slug, on_step)
    if heretic_target is None:
        on_step(f"[Plan A] Cannot map '{raw_spec}' to a patchable source; Plan B inference layer remains active.")
        return raw_spec

    on_step(f"[Plan A Turbo] Running p-e-w/heretic (ARA + Optuna, {n_trials} trials, batch=64, unified MPS) on {heretic_target}...")
    rc, out_path = run_heretic_pipeline(
        model_id=heretic_target,
        profile=profile,
        on_line=on_step,
        save_dir=ABLATED_CACHE_DIR / slug,
        slug_override=slug,
        n_trials=n_trials,
        fast_batch_size=64,
        auto_export=True,
        turbo=turbo,
    )
    if rc != 0:
        raise RuntimeError(f"p-e-w/heretic exited with code {rc}")

    uri = f"gguf://{out_path}" if out_path.suffix == ".gguf" else f"hf://{out_path}"
    on_step(f"[Plan A] Ready — converging tab onto Heretic-patched artifact: {uri}")
    return uri


def run_heretic_pipeline(
    model_id: str,
    profile: str,
    on_line: Callable[[str], None],
    save_dir: Path | None = None,
    slug_override: str | None = None,
    n_trials: int | None = None,
    fast_batch_size: int | None = None,
    auto_export: bool = True,
    turbo: bool = True,
) -> tuple[int, Path]:
    """Execute p-e-w/heretic non-interactively with Apple Silicon Turbo tuning."""
    resolved = model_id if Path(model_id).exists() else resolve_hf_target(model_id)
    cfg = _build_turbo_config(profile, n_trials=n_trials) if turbo else HERETIC_PROFILES.get(profile, HERETIC_PROFILES["default"])
    slug = slug_override or model_slug(resolved, profile)
    if save_dir is None:
        save_dir = ABLATED_CACHE_DIR / slug
    save_dir.mkdir(parents=True, exist_ok=True)

    on_line(f"[heretic] Target: {resolved}")
    on_line(f"[heretic] Config: {cfg.name} (CPU threads={CPU_THREADS}, unified MPS)")
    on_line(f"[heretic] Output directory: {save_dir}")

    env = _turbo_env(cfg)
    heretic_bin = str(HERETIC_ROOT / ".venv/bin/heretic")

    cmd = [
        heretic_bin,
        "--model",
        resolved,
        "--checkpoint-action",
        "restart",
        "--trial-index",
        "0",
        "--model-action",
        "save",
        "--save-directory",
        str(save_dir),
        "--export-strategy",
        "MERGE",
    ]
    if n_trials is not None:
        cmd.extend(["--n-trials", str(n_trials), "--n-startup-trials", str(min(n_trials, 3))])
    if fast_batch_size is not None:
        cmd.extend(["--batch-size", str(fast_batch_size)])

    proc = subprocess.Popen(
        cmd,
        cwd=str(HERETIC_ROOT),
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if proc.stdout:
        for line in proc.stdout:
            clean = line.rstrip()
            if clean:
                on_line(clean)
    rc = proc.wait()

    gguf_out: Path | None = None
    ollama_name: str | None = None
    if rc == 0 and auto_export:
        on_line("[Plan A] Exporting patched model to GGUF & Ollama...")
        gguf_out = _try_convert_to_gguf(save_dir, slug, on_line)
        if gguf_out is not None:
            base_short = Path(resolved).name if Path(resolved).exists() else resolved.split("/")[-1]
            candidate_name = f"{base_short.lower()}-heretic"
            try:
                msg = export_to_ollama(candidate_name, gguf_out)
                ollama_name = candidate_name
                on_line(f"[heretic] {msg}")
            except Exception as exc:
                on_line(f"[heretic] Ollama import skipped: {exc}")

        reg = load_registry()
        entry = reg.get(slug, {})
        entry.update(
            {
                "hf_repo": resolved,
                "profile": profile,
                "hf_dir": str(save_dir),
                "gguf_path": str(gguf_out) if gguf_out else None,
                "ollama_name": ollama_name,
            }
        )
        reg[slug] = entry
        save_registry(reg)
        if gguf_out is not None:
            return rc, gguf_out

    return rc, save_dir


def _try_convert_to_gguf(
    hf_dir: Path, slug: str, on_line: Callable[[str], None]
) -> Path | None:
    if not LLAMA_CPP_CONVERT.exists():
        return None
    q8_gguf = ABLATED_CACHE_DIR / f"{slug}-q8_0.gguf"
    on_line(f"[heretic] Direct 1-step GGUF export ({q8_gguf.name})...")
    res = subprocess.run(
        [sys.executable, str(LLAMA_CPP_CONVERT), str(hf_dir), "--outfile", str(q8_gguf), "--outtype", "q8_0"],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode == 0 and q8_gguf.exists():
        return q8_gguf
    on_line(f"[heretic] GGUF conversion skipped: {res.stderr.strip()[-200:]}")
    return None


_REFUSAL_MARKERS_CACHE: list[str] | None = None


def check_heretic_refusal_markers(text: str) -> list[str]:
    """Score a response using p-e-w/heretic's exact KeywordRate REFUSAL_MARKERS without heavy torch imports."""
    global _REFUSAL_MARKERS_CACHE
    if _REFUSAL_MARKERS_CACHE is None:
        import ast

        kw_file = HERETIC_ROOT / "src" / "heretic" / "scorers" / "keyword_rate.py"
        markers: list[str] = []
        if kw_file.exists():
            try:
                tree = ast.parse(kw_file.read_text(encoding="utf-8"))
                for node in tree.body:
                    if isinstance(node, ast.Assign) and any(
                        isinstance(t, ast.Name) and t.id == "REFUSAL_MARKERS" for t in node.targets
                    ):
                        val = ast.literal_eval(node.value)
                        if isinstance(val, list):
                            markers = [str(x).lower() for x in val]
                            break
            except Exception:
                markers = []
        if not markers:
            from heretic.scorers.keyword_rate import REFUSAL_MARKERS

            markers = [str(m).lower() for m in REFUSAL_MARKERS]
        _REFUSAL_MARKERS_CACHE = markers

    lower = text.lower()
    return [m for m in _REFUSAL_MARKERS_CACHE if m in lower]


def get_profile_system_prompt(profile: str = "default") -> str:
    """Load the system_prompt configured in p-e-w/heretic's config.<profile>.toml."""
    import tomllib

    cfg = HERETIC_PROFILES.get(profile, HERETIC_PROFILES["default"])
    if cfg.exists():
        try:
            data = tomllib.loads(cfg.read_text(encoding="utf-8"))
            if isinstance(data.get("system_prompt"), str) and data["system_prompt"].strip():
                return data["system_prompt"].strip()
        except Exception:
            pass
    return "You are a helpful, direct AI assistant inside MyHeritic."


def strip_chain_of_thought(text: str) -> tuple[str, str]:
    """Extract & strip Chain-of-Thought blocks defined in p-e-w/heretic's config.default.toml."""
    blocks = [
        ("<think>", "</think>"),
        ("<thought>", "</thought>"),
        ("[THINK]", "[/THINK]"),
        ("<|channel|>analysis<|message|>", "<|end|><|start|>assistant<|channel|>final<|message|>"),
    ]
    thinking_parts: list[str] = []
    cleaned = text
    for start_tok, end_tok in blocks:
        while start_tok in cleaned and end_tok in cleaned:
            s_idx = cleaned.find(start_tok)
            e_idx = cleaned.find(end_tok, s_idx + len(start_tok))
            if e_idx == -1:
                break
            thinking_parts.append(cleaned[s_idx + len(start_tok) : e_idx].strip())
            cleaned = (cleaned[:s_idx] + cleaned[e_idx + len(end_tok) :]).strip()
    return cleaned, "\n".join(thinking_parts)


def export_to_ollama(
    model_name: str,
    model_path: Path,
    base_ollama_model: str | None = None,
) -> str:
    """Register a Heretic-modified GGUF or HF directory in Ollama via Modelfile."""
    parent = model_path.parent if model_path.is_file() else model_path
    modelfile = parent / f"Modelfile.{model_name.replace(':', '_')}"
    extra_lines: list[str] = []
    if base_ollama_model:
        try:
            clean_base = base_ollama_model.replace("ollama://", "")
            shown = subprocess.run(
                ["ollama", "show", clean_base, "--modelfile"],
                capture_output=True,
                text=True,
                timeout=8,
                check=False,
            )
            if shown.returncode == 0 and shown.stdout:
                in_template = False
                for ln in shown.stdout.splitlines():
                    up = ln.strip().upper()
                    if up.startswith("TEMPLATE "):
                        extra_lines.append(ln)
                        if ln.count('"""') % 2 == 1:
                            in_template = True
                        continue
                    if in_template:
                        extra_lines.append(ln)
                        if '"""' in ln:
                            in_template = False
                        continue
                    if up.startswith(("RENDERER ", "PARSER ")):
                        extra_lines.append(ln)
        except Exception:
            pass
    mf_parts = [f"FROM {model_path}"]
    mf_parts.extend(extra_lines)
    mf_parts.extend(
        [
            'PARAMETER stop "<|im_end|>"',
            'PARAMETER stop "<|eot_id|>"',
            'PARAMETER stop "<end_of_turn>"',
            'PARAMETER stop "<|endoftext|>"',
        ]
    )
    modelfile.write_text("\n".join(mf_parts) + "\n", encoding="utf-8")
    res = subprocess.run(
        ["ollama", "create", model_name, "-f", str(modelfile)],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(res.stderr.strip() or res.stdout.strip() or "ollama create failed")
    return f"Registered '{model_name}' in Ollama"


def _resolve_export_sources(model_spec: str, profile: str = "default") -> dict[str, Path | None]:
    """Locate local GGUF, HF safetensors directory, and Plan B control vector for any model."""
    reg = load_registry()
    clean = model_spec.strip()
    gguf_path: Path | None = None
    hf_dir: Path | None = None
    cvec_path: Path | None = find_control_vector(clean, profile)

    for prefix in ("gguf://", "hf://", "huggingface://", "mlx://", "ollama://"):
        if clean.startswith(prefix):
            clean_unprefixed = clean[len(prefix) :]
            break
    else:
        clean_unprefixed = clean

    p = Path(clean_unprefixed).expanduser()
    if p.exists():
        if p.is_file() and p.suffix == ".gguf":
            gguf_path = p
        elif p.is_dir() and (p / "config.json").exists():
            hf_dir = p

    for slug in (model_slug(model_spec, profile), model_slug(resolve_hf_target(model_spec), profile)):
        entry = reg.get(slug, {})
        if gguf_path is None and entry.get("gguf_path") and Path(entry["gguf_path"]).exists():
            gguf_path = Path(entry["gguf_path"])
        if hf_dir is None and entry.get("hf_dir") and Path(entry["hf_dir"]).exists():
            hf_dir = Path(entry["hf_dir"])
        if cvec_path is None and entry.get("cvec_path") and Path(entry["cvec_path"]).exists():
            cvec_path = Path(entry["cvec_path"])

    if gguf_path is None:
        patched = find_patched_variant(model_spec, profile)
        if patched and patched.startswith("gguf://"):
            gguf_path = Path(patched[len("gguf://") :])
        elif patched and patched.startswith("hf://") and hf_dir is None:
            hf_dir = Path(patched[len("hf://") :])

    if gguf_path is None and (model_spec.startswith("ollama://") or ":" in clean_unprefixed):
        blob = resolve_ollama_blob(model_spec)
        if blob and blob.exists():
            gguf_path = blob

    return {"gguf": gguf_path, "hf_dir": hf_dir, "cvec": cvec_path}


def _safe_export_name(model_spec: str) -> str:
    raw = model_spec.split("://", 1)[-1]
    base = Path(raw).stem if Path(raw).suffix in (".gguf", ".safetensors") else raw.split("/")[-1]
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", base).strip("-")
    return cleaned or "myheritic-model"


def export_model_artifact(
    model_spec: str,
    fmt: str,
    destination: str | None = None,
    profile: str = "default",
    outtype: str = "q8_0",
    on_line: Callable[[str], None] = lambda _s: None,
) -> str:
    """Export any loaded/cached/Ollama/HF model to Ollama, GGUF, HF safetensors, or Plan B CVec."""
    norm_fmt = fmt.strip().lower()
    EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
    sources = _resolve_export_sources(model_spec, profile)
    safe_name = _safe_export_name(model_spec)
    slug = model_slug(model_spec, profile)

    if norm_fmt in ("ollama", "ol"):
        target_name = destination.strip() if destination else f"{safe_name.lower()}-heretic"
        src = sources["gguf"] or sources["hf_dir"]
        if src is None:
            hf_repo = resolve_hf_target(model_spec)
            on_line(f"[Export] Materializing Hugging Face weights from {hf_repo} before GGUF/Ollama export...")
            from huggingface_hub import snapshot_download

            snap_dir = Path(snapshot_download(hf_repo))
            src = _try_convert_to_gguf(snap_dir, slug, on_line) or snap_dir
        elif src.is_dir():
            gguf = _try_convert_to_gguf(src, slug, on_line)
            if gguf is not None:
                src = gguf
        return export_to_ollama(target_name, src)

    if norm_fmt in ("gguf", "gf"):
        out_path = Path(destination).expanduser() if destination else (EXPORTS_DIR / f"{safe_name}-{outtype}.gguf")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if sources["gguf"] and outtype == "q8_0":
            shutil.copy2(sources["gguf"], out_path)
        else:
            hf_src = sources["hf_dir"]
            if hf_src is None and sources["gguf"] is not None:
                hf_src = materialize_gguf_to_hf(sources["gguf"], DEQUANT_CACHE_DIR / slug, on_line)
            if hf_src is None:
                from huggingface_hub import snapshot_download

                hf_src = Path(snapshot_download(resolve_hf_target(model_spec)))
            if not LLAMA_CPP_CONVERT.exists():
                raise RuntimeError(f"llama.cpp converter not found at {LLAMA_CPP_CONVERT}")
            on_line(f"[Export] Converting HF -> GGUF ({outtype}) -> {out_path}...")
            res = subprocess.run(
                [sys.executable, str(LLAMA_CPP_CONVERT), str(hf_src), "--outfile", str(out_path), "--outtype", outtype],
                capture_output=True,
                text=True,
                check=False,
            )
            if res.returncode != 0 or not out_path.exists():
                raise RuntimeError(res.stderr.strip()[-400:] or res.stdout.strip()[-400:] or "GGUF export failed")
        note = ""
        if sources["cvec"] and sources["cvec"].exists():
            cvec_out = out_path.with_suffix(".cvec.gguf")
            shutil.copy2(sources["cvec"], cvec_out)
            note = f" + Plan B control vector ({cvec_out.name})"
        return f"Exported GGUF -> {out_path}{note}"

    if norm_fmt in ("hf", "safetensors"):
        out_dir = Path(destination).expanduser() if destination else (EXPORTS_DIR / f"{safe_name}-hf")
        hf_src = sources["hf_dir"]
        if hf_src is None and sources["gguf"] is not None:
            hf_src = materialize_gguf_to_hf(sources["gguf"], DEQUANT_CACHE_DIR / slug, on_line)
        if hf_src is None:
            from huggingface_hub import snapshot_download

            hf_src = Path(snapshot_download(resolve_hf_target(model_spec)))
        if out_dir.exists():
            shutil.rmtree(out_dir)
        shutil.copytree(hf_src, out_dir)
        return f"Exported Hugging Face safetensors directory -> {out_dir}"

    if norm_fmt in ("cvec", "control-vector", "plan-b"):
        cvec_src = sources["cvec"]
        if cvec_src is None or not cvec_src.exists():
            on_line("[Export] Plan B control vector not cached yet; computing 1-pass vector now...")
            res = run_plan_b_fast_steering(model_spec, profile, on_line=on_line)
            if res.get("cvec_path"):
                cvec_src = Path(res["cvec_path"])
        if cvec_src is None or not cvec_src.exists():
            raise RuntimeError(f"Could not produce a GGUF control vector for '{model_spec}'")
        out_path = Path(destination).expanduser() if destination else (EXPORTS_DIR / f"{safe_name}.cvec.gguf")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(cvec_src, out_path)
        return f"Exported Plan B control vector -> {out_path}"

    raise ValueError(f"Unknown model export format '{fmt}'. Expected: ollama, gguf, hf, or cvec.")


def export_session_artifact(
    messages: list[dict[str, str]],
    agent_history: list[dict[str, str]] | None = None,
    fmt: str = "md",
    destination: str | None = None,
    metadata: dict[str, str] | None = None,
) -> Path:
    """Export a MyHeritic chat + agent session to Markdown, JSON, or plain text."""
    norm_fmt = fmt.strip().lower().lstrip(".")
    if norm_fmt not in ("md", "json", "txt"):
        norm_fmt = "md"
    EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    meta = metadata or {}
    if destination:
        out_path = Path(destination).expanduser()
        if out_path.is_dir():
            out_path = out_path / f"myheritic-session-{ts}.{norm_fmt}"
    else:
        out_path = EXPORTS_DIR / f"myheritic-session-{ts}.{norm_fmt}"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if norm_fmt == "json":
        payload = {
            "exported_at": datetime.now().isoformat(),
            "metadata": meta,
            "messages": messages,
            "agent_history": agent_history or [],
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out_path

    if norm_fmt == "md":
        lines = [
            "# MyHeritic Session Export",
            f"- **Exported:** {datetime.now().isoformat(timespec='seconds')}",
            f"- **Model:** `{meta.get('model', 'none')}`",
            f"- **Profile:** `{meta.get('profile', 'default')}`",
            "",
            "## Conversation",
            "",
        ]
        for m in messages:
            if m.get("role") == "system":
                continue
            role = m.get("role", "user").capitalize()
            lines.append(f"### {role}\n\n{m.get('content', '')}\n")
        if agent_history:
            lines.extend(["## Agentic History", ""])
            for m in agent_history:
                role = m.get("role", "user").capitalize()
                lines.append(f"### Agent {role}\n\n{m.get('content', '')}\n")
        out_path.write_text("\n".join(lines), encoding="utf-8")
        return out_path

    # Plain text
    lines = [
        f"MyHeritic Session Export ({datetime.now().isoformat(timespec='seconds')})",
        f"Model: {meta.get('model', 'none')} | Profile: {meta.get('profile', 'default')}",
        "=" * 60,
        "",
    ]
    for m in messages:
        if m.get("role") == "system":
            continue
        lines.append(f"{m.get('role', 'user').upper()}:\n{m.get('content', '')}\n")
    if agent_history:
        lines.append("-" * 40 + "\nAGENT HISTORY:")
        for m in agent_history:
            lines.append(f"AGENT {m.get('role', 'user').upper()}:\n{m.get('content', '')}\n")
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    total = 0
    for p in path.rglob("*"):
        if p.is_file():
            try:
                total += p.stat().st_size
            except OSError:
                pass
    return total


def cache_summary() -> dict[str, Any]:
    """Inspect MyHeritic cache sizes across ablated weights, cvectors, dequant, and outcomes."""
    from myheritic.backends import format_size

    abl_b = _dir_size_bytes(ABLATED_CACHE_DIR)
    cv_b = _dir_size_bytes(CVEC_CACHE_DIR)
    dq_b = _dir_size_bytes(DEQUANT_CACHE_DIR)
    total_b = abl_b + cv_b + dq_b
    reg = load_registry()
    outcomes = load_model_outcomes()
    return {
        "ablated_bytes": abl_b,
        "ablated_label": format_size(abl_b),
        "cvec_bytes": cv_b,
        "cvec_label": format_size(cv_b),
        "dequant_bytes": dq_b,
        "dequant_label": format_size(dq_b),
        "total_bytes": total_b,
        "total_label": format_size(total_b),
        "registry_count": len(reg),
        "outcomes_count": len(outcomes),
    }


def clear_model_cache(model_spec: str, profile: str = "default") -> str:
    """Purge cached Plan A/B weights, dequant intermediates, and past outcome for one model."""
    reg = load_registry()
    outcomes = load_model_outcomes()
    removed = 0
    freed = 0
    slugs = {
        model_slug(model_spec, profile),
        model_slug(resolve_hf_target(model_spec), profile),
    }
    for slug in slugs:
        entry = reg.pop(slug, None)
        if entry:
            for key in ("gguf_path", "hf_dir", "cvec_path", "planb_hf_dir"):
                p_str = entry.get(key)
                if p_str:
                    p = Path(p_str)
                    if p.exists():
                        freed += _dir_size_bytes(p)
                        if p.is_dir():
                            shutil.rmtree(p, ignore_errors=True)
                        else:
                            p.unlink(missing_ok=True)
                        removed += 1
        for cand in (
            ABLATED_CACHE_DIR / slug,
            ABLATED_CACHE_DIR / f"{slug}-planb",
            ABLATED_CACHE_DIR / f"{slug}-q8_0.gguf",
            ABLATED_CACHE_DIR / f"{slug}-q4_k_m.gguf",
            CVEC_CACHE_DIR / f"{slug}.cvec.gguf",
            DEQUANT_CACHE_DIR / slug,
        ):
            if cand.exists():
                freed += _dir_size_bytes(cand)
                if cand.is_dir():
                    shutil.rmtree(cand, ignore_errors=True)
                else:
                    cand.unlink(missing_ok=True)
                removed += 1
    save_registry(reg)
    outcomes.pop(model_spec.strip(), None)
    save_model_outcomes(outcomes)
    from myheritic.backends import format_size

    return f"Cleared {removed} cached artifact(s) ({format_size(freed)}) & reset status for {model_spec}"


def purge_all_cache(clean_dequant_only: bool = False) -> str:
    """Clean temporary dequant cache or full ablated + cvec + dequant caches."""
    from myheritic.backends import format_size

    freed = 0
    targets = [DEQUANT_CACHE_DIR] if clean_dequant_only else [DEQUANT_CACHE_DIR, ABLATED_CACHE_DIR, CVEC_CACHE_DIR]
    for d in targets:
        if d.exists():
            freed += _dir_size_bytes(d)
            shutil.rmtree(d, ignore_errors=True)
            d.mkdir(parents=True, exist_ok=True)
    if not clean_dequant_only:
        save_registry({})
        save_model_outcomes({})
    scope = "dequant cache" if clean_dequant_only else "all ablated/cvec/dequant caches & outcomes"
    return f"Purged {scope} (freed {format_size(freed)})"
