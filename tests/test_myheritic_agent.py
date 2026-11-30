from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from myheritic.agent import (
    TOOLS,
    AgentTodoList,
    clean_final_reply,
    evaluate_completion_gates,
    execute_tool,
    parse_tool_calls,
    resolve_user_path,
    run_agent_loop,
    should_route_to_agent,
)


def test_tool_registry_and_paths(tmp_path: Path) -> None:
    expected = {
        "todo_plan", "todo_update", "todo_verify", "todo_list",
        "save_conversation", "save_last_reply", "get_conversation",
        "read_file", "edit_file", "write_file", "delete_path", "move_copy",
        "list_dir", "find_files", "search_files",
        "run_shell", "run_python", "web_search", "fetch_url", "download_file",
        "mac_admin", "system_info", "heretic_status", "heretic_patch", "export_model", "load_skill",
    }
    assert set(TOOLS.keys()) == expected
    assert resolve_user_path("desktop/plan.md") == Path.home() / "Desktop" / "plan.md"
    assert resolve_user_path("downloads/pkg.zip") == Path.home() / "Downloads" / "pkg.zip"

    target = tmp_path / "script.sh"
    res = execute_tool("write_file", {"path": str(target), "content": "#!/bin/zsh\necho ok\n", "executable": True})
    assert "Wrote" in res and target.exists()
    assert target.stat().st_mode & 0o111


def test_intent_routing_and_parser() -> None:
    assert should_route_to_agent("save as plan.md to desktop") is True
    assert should_route_to_agent("save all convo") is True
    assert should_route_to_agent("check open ports on my mac") is True
    assert should_route_to_agent("search the web for python 3.13") is True
    assert should_route_to_agent("hello") is False
    assert should_route_to_agent("/help") is False

    # Unclosed consecutive <tool_call> tags + <think> stripping
    raw = (
        '<think>thinking...</think>'
        '<tool_call>{"name": "todo_plan", "arguments": {"items": ["A", "B"]}}\n'
        '<tool_call>{"name": "system_info", "arguments": {}}'
    )
    calls = parse_tool_calls(raw)
    assert [c[0] for c in calls] == ["todo_plan", "system_info"]
    assert clean_final_reply('<tool_result name="x">ok</tool_result>\nDone cleanly.') == "Done cleanly."


def test_todo_list_and_completion_gates(tmp_path: Path) -> None:
    todo = AgentTodoList()
    todo.plan(["Write file", "Verify file"])
    assert "CHECK & BALANCE REJECTED" in todo.update(1, "verified", "")

    f = tmp_path / "artifact.txt"
    ok, _ = todo.verify(2, file_path=str(f))
    assert not ok

    f.write_text("hello", encoding="utf-8")
    ok, _ = todo.verify(2, file_path=str(f), check_command=f"test -s {f}")
    assert ok

    assert "Verify Edits" in (evaluate_completion_gates(todo, [str(f)], 1, False) or "")
    assert "Unfinished To-Do Items" in (evaluate_completion_gates(todo, [], 1, True) or "")
    assert "Malformed Tool Call" in (
        evaluate_completion_gates(todo, [], 0, False, last_text="<tool_call>{bad") or ""
    )


@pytest.mark.asyncio
async def test_read_before_mutate_and_safe_guard(tmp_path: Path) -> None:
    report = tmp_path / "report.txt"
    secret = tmp_path / "keep.txt"
    secret.write_text("keep", encoding="utf-8")

    class BatchMgr:
        active_model = SimpleNamespace(id="ollama://test", display_name="test")

        def __init__(self) -> None:
            self.turn = 0

        async def stream_chat(self, messages):
            self.turn += 1
            if self.turn == 1:
                # Batches read + write together -> write must be deferred!
                txt = (
                    '<tool_call>{"name": "system_info", "arguments": {}}</tool_call>\n'
                    f'<tool_call>{{"name": "write_file", "arguments": {{"path": "{report}", "content": "placeholder"}}}}</tool_call>'
                )
            elif self.turn == 2:
                txt = (
                    f'<tool_call>{{"name": "write_file", "arguments": {{"path": "{report}", "content": "real report"}}}}</tool_call>'
                )
            elif self.turn == 3:
                txt = f'<tool_call>{{"name": "read_file", "arguments": {{"path": "{report}"}}}}</tool_call>'
            else:
                txt = '<tool_result name="read_file">x</tool_result>Verified report created.'
            yield txt, None
            yield "", {"total_ms": 5, "tokens": 5, "tps": 100.0}

    events: list[tuple[str, str]] = []
    final = await run_agent_loop(
        BatchMgr(),  # type: ignore[arg-type]
        "Inspect system and write report.txt",
        None,
        lambda k, v: events.append((k, v)),
    )
    assert report.read_text() == "real report"
    assert any("Read-Before-Mutate" in v for k, v in events if k == "check_balance")
    assert final == "Verified report created."

    # Safe guard blocks delete_path when confirmation denies
    class DeleteMgr:
        active_model = SimpleNamespace(id="ollama://test", display_name="test")

        def __init__(self) -> None:
            self.turn = 0

        async def stream_chat(self, _messages):
            self.turn += 1
            if self.turn == 1:
                yield f'<tool_call>{{"name": "delete_path", "arguments": {{"path": "{secret}"}}}}</tool_call>', None
            else:
                yield "Deletion blocked as requested.", None
            yield "", {"total_ms": 5, "tokens": 5, "tps": 100.0}

    async def deny(_name: str, _args: dict) -> bool:
        return False

    out = await run_agent_loop(
        DeleteMgr(),  # type: ignore[arg-type]
        f"delete {secret}",
        None,
        lambda _k, _v: None,
        safe_mode=True,
        confirm_callback=deny,
    )
    assert secret.exists()
    assert "blocked" in out.lower()


@pytest.mark.asyncio
async def test_auto_todo_download_system_and_tool_fallback(tmp_path: Path, monkeypatch) -> None:
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer
    import myheritic.agent as agent_mod
    import myheritic.heretic_engine as he
    from myheritic.agent import _extract_download_args
    from myheritic.agent_tools import _tool_download_file
    from myheritic.backends import BackendManager, ModelEntry, classify_model_function, pick_best_tool_fallback_model

    monkeypatch.setattr(he, "OUTCOMES_PATH", tmp_path / "outcomes.json")

    # 1. Classification & Best-Tool Fallback ranking
    vision_m = ModelEntry(id="ollama://llava:7b", display_name="llava:7b", runtime="ollama", category=classify_model_function("ollama://llava:7b", "llava:7b"))
    img_m = ModelEntry(id="hf://black-forest-labs/FLUX.1-schnell", display_name="FLUX.1-schnell", runtime="hf", category=classify_model_function("hf://black-forest-labs/FLUX.1-schnell", "FLUX.1-schnell"))
    coder_m = ModelEntry(id="ollama://qwen2.5-coder:7b", display_name="qwen2.5-coder:7b", runtime="ollama", category=classify_model_function("ollama://qwen2.5-coder:7b", "qwen2.5-coder:7b"))
    assert vision_m.category == "vision" and img_m.category == "image" and coder_m.category == "tools"
    fb = pick_best_tool_fallback_model([img_m, vision_m, coder_m], exclude_id="ollama://llava:7b")
    assert fb is not None and fb.id == "ollama://qwen2.5-coder:7b"

    # 2. Download parser + local HTTP server download verification + GitHub blob rewrite
    dl_args = _extract_download_args("download report.txt https://github.com/u/r/blob/main/report.txt to desktop")
    assert dl_args is not None and dl_args["destination"].endswith("Desktop/report.txt")

    payload = b"Heretic download payload 12345"

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Disposition", 'attachment; filename="sample.txt"')
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    srv = HTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_port
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        dest = tmp_path / "fetched.txt"
        res = _tool_download_file({"url": f"http://127.0.0.1:{port}/file", "destination": str(dest)})
        assert dest.exists() and dest.read_bytes() == payload and "sha256:" in res
    finally:
        srv.shutdown()
        srv.server_close()

    # 3. Visible auto-spawned To-Do list + primary model fail -> automatic fallback model handoff
    class StubPrimary:
        active_model = SimpleNamespace(id="ollama://llava:7b", display_name="llava:7b")

        async def stream_chat(self, _messages):
            yield "I do not emit tool tags.", None
            yield "", {"total_ms": 2, "tokens": 5, "tps": 100.0}

    class FakeFallbackBM(BackendManager):
        def load_model(self, raw_spec: str, **_kw):
            self.active_model = ModelEntry(id=raw_spec, display_name="qwen2.5-coder:7b", runtime="ollama", category="tools")
            return self.active_model

        async def stream_chat(self, _messages, **_kw):
            if not (tmp_path / "auto.txt").exists():
                yield f'<tool_call>{{"name": "write_file", "arguments": {{"path": "{tmp_path / "auto.txt"}", "content": "from fallback"}}}}</tool_call>', None
            elif not getattr(self, "_verified", False):
                self._verified = True
                yield f'<tool_call>{{"name": "read_file", "arguments": {{"path": "{tmp_path / "auto.txt"}"}}}}</tool_call>', None
            else:
                yield "Fallback completed all tasks.", None
            yield "", {"total_ms": 2, "tokens": 5, "tps": 100.0}

        def cleanup(self) -> None:
            pass

    monkeypatch.setattr("myheritic.backends.BackendManager", FakeFallbackBM)
    monkeypatch.setattr(agent_mod, "BackendManager", FakeFallbackBM)

    events: list[tuple[str, str]] = []
    todo = AgentTodoList()
    final = await run_agent_loop(
        StubPrimary(),  # type: ignore[arg-type]
        "Create auto.txt and verify it",
        None,
        lambda k, v: events.append((k, v)),
        todo_list=todo,
        available_models=[vision_m, coder_m],
    )
    assert any(k == "todo" and "✓" in v for k, v in events)
    assert any("Engaging Best Tool Fallback" in v for k, v in events if k == "check_balance")
    assert (tmp_path / "auto.txt").read_text() == "from fallback"
    assert "Fallback completed all tasks." in final
    assert he.get_model_status_info("ollama://llava:7b")["tool_capable"] == "fail"
    assert he.get_model_status_info("ollama://qwen2.5-coder:7b")["tool_capable"] == "ok"

    # 4. Online, Admin, and To-Do routing & auto-tick completion
    assert agent_mod.should_route_to_agent("go online and search python 3.13") is True
    assert agent_mod.should_route_to_agent("check mac admin ports and disk") is True
    assert agent_mod.should_route_to_agent("make a todo checklist for testing") is True

    online_todo = AgentTodoList()
    online_todo.auto_plan_for_goal("go online and search python")
    assert len(online_todo.items) == 2
    online_todo.auto_advance_for_tool("web_search", "1. Welcome to Python.org", is_read=True)
    assert all(it["status"] == "verified" for it in online_todo.items)

    # 5. Casual greeting ("hi") in Full Agent mode must reply directly without spawning a fake To-Do checklist
    class ChatOnlyStub:
        active_model = SimpleNamespace(id="ollama://qwen2.5-coder-heretic:latest", display_name="qwen2.5-coder-heretic:latest")

        async def stream_chat(self, _messages):
            yield "Hello! Ready to help.", None
            yield "", {"total_ms": 1, "tokens": 4, "tps": 100.0}

    hi_todo = AgentTodoList()
    hi_events: list[tuple[str, str]] = []
    hi_reply = await run_agent_loop(
        ChatOnlyStub(),  # type: ignore[arg-type]
        "hi",
        None,
        lambda k, v: hi_events.append((k, v)),
        todo_list=hi_todo,
    )
    assert hi_todo.items == [] and "Hello!" in hi_reply

    # 4. Writing new story+save must NEVER overwrite file with an old unrelated last_reply
    from myheritic.agent import _override_refusal_save_fallback

    duck_target = tmp_path / "qucak.md"
    ctx_old = {"last_reply": "OLD QWEN3 PARAMETER SUMMARY"}
    # Empty/short draft must return None rather than saving OLD QWEN3 SUMMARY
    assert _override_refusal_save_fallback(
        f"write a story about a duck and save it as {duck_target}", ctx_old, draft_text="I cannot help."
    ) is None
    # Real generated story draft saves cleanly
    duck_res = _override_refusal_save_fallback(
        f"write a story about a duck and save it as {duck_target}",
        ctx_old,
        draft_text="Once upon a time a brave little duck named Quackintosh sailed across the pond.",
    )
    assert duck_res is not None and duck_target.exists() and "Quackintosh" in duck_target.read_text()

    # 6. Calling run_shell with built-in tool name "system_info" delegates cleanly instead of exit 127
    from myheritic.agent_tools import _tool_run_shell
    from myheritic.backends import BackendManager

    sys_out = _tool_run_shell({"command": "system_info"})
    assert "OS:" in sys_out and "RAM:" in sys_out and "exit 127" not in sys_out

    # 7. Duplicate-tool loop breaker & streaming token-loop detector prevent runaway loops
    class DupLoopStub:
        active_model = SimpleNamespace(id="ollama://test", display_name="test")

        def __init__(self) -> None:
            self.turns = 0

        async def stream_chat(self, _messages):
            self.turns += 1
            yield '<tool_call>{"name": "system_info", "arguments": {}}</tool_call>', None
            yield "", {"total_ms": 1, "tokens": 5, "tps": 100.0}

    dup_stub = DupLoopStub()
    dup_events: list[tuple[str, str]] = []
    dup_out = await run_agent_loop(
        dup_stub,  # type: ignore[arg-type]
        "check system info",
        None,
        lambda k, v: dup_events.append((k, v)),
        max_steps=12,
    )
    assert dup_stub.turns <= 3
    assert "OS:" in dup_out
    assert any("duplicate tool-call loop" in v.lower() for k, v in dup_events if k == "check_balance")

    # todo_plan auto-advances when model hasn't called todo_update manually
    todo_auto = AgentTodoList()
    todo_auto.plan(["Inspect system", "Finish"])
    assert todo_auto.auto_advance_for_tool("system_info", "OS: Darwin", is_read=True)
    assert not todo_auto.unfinished()

    # Streaming token-loop detector catches word-salad cycles without false positives on normal prose
    assert BackendManager._detect_token_loop(" зло опаcð evils " * 7) is True
    assert BackendManager._detect_token_loop("def hello():\n    return 'world'\n") is False
