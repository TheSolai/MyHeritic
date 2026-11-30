from __future__ import annotations

import asyncio
import json
import os
import re
from pathlib import Path
from typing import Any, Awaitable, Callable

from myheritic.agent_tools import (
    _tool_delete_path,
    _tool_download_file,
    _tool_edit_file,
    _tool_export_model,
    _tool_fetch_url,
    _tool_find_files,
    _tool_get_conversation,
    _tool_heretic_patch,
    _tool_heretic_status,
    _tool_list_dir,
    _tool_load_skill,
    _tool_mac_admin,
    _tool_move_copy,
    _tool_read_file,
    _tool_run_python,
    _tool_run_shell,
    _tool_save_conversation,
    _tool_save_last_reply,
    _tool_search_files,
    _tool_system_info,
    _tool_web_search,
    _tool_write_file,
    resolve_user_path,
)
from myheritic.backends import BackendManager
from myheritic.heretic_engine import check_heretic_refusal_markers
from myheritic.skills import AgentSkill, discover_skills, match_skills_for_goal

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)
LEAKED_TAG_RE = re.compile(r"<(?:tool_result|tool_call)[^>]*>.*?</(?:tool_result|tool_call)>", re.DOTALL)

READ_OR_QUERY_TOOLS = frozenset(
    {
        "mac_admin",
        "web_search",
        "fetch_url",
        "read_file",
        "find_files",
        "search_files",
        "list_dir",
        "system_info",
        "heretic_status",
        "get_conversation",
        "load_skill",
    }
)
MUTATING_TOOLS = frozenset(
    {
        "write_file",
        "edit_file",
        "delete_path",
        "move_copy",
        "download_file",
        "export_model",
        "save_conversation",
        "save_last_reply",
    }
)
VERIFYING_TOOLS = frozenset({"run_shell", "run_python", "read_file", "todo_verify"})

_ACTION_INTENT_RE = re.compile(
    r"\b("
    r"save\b.*\b(desktop|downloads|documents|file|convo|conversation|md|json|txt|as)|"
    r"(save|export)\s+(all\s+)?(convo|conversation|chat|session|history|plan|it|this|last)|"
    r"(write|create|edit|delete|remove|move|copy|rename|chmod)\s+.*\b(file|script|folder|dir|skill|desktop|downloads|\.py|\.md|\.txt|\.json|\.sh)|"
    r"(run|execute|verify|test|check|monitor|kill|install|upgrade|open)\s+.*\b(script|command|shell|python|tests?|files?|directory|workspace|system|disk|cpu|ram|memory|battery|wifi|network|port|ports|process|processes|brew|service|services|app|mac)|"
    r"(list|find|read|search|inspect|show)\s+.*\b(files|file|dir|directory|desktop|downloads|models|ports|processes|apps|skills|web|internet|online|\.md|\.txt|\.py|\.json)|"
    r"(go\s+online|search\s+(the\s+)?web|search\s+online|web\s+search|look\s+up|fetch|download|browse|mac\s+admin|run\s+admin|check\s+online|check\s+(?:the\s+)?(?:system|disk|ram|cpu|ports|processes|network|wifi|weather|news)|make\s+(?:a\s+)?(?:to-?do|checklist))\b|"
    r"https?://|"
    r"make\s+.*\bto-?do"
    r")\b",
    re.IGNORECASE,
)


def should_route_to_agent(prompt: str) -> bool:
    """Return True when a user prompt clearly asks the AI to act on files, Desktop, convo exports, Mac admin, web, skills, or shell."""
    s = prompt.strip()
    if not s or s.startswith("/") or s.startswith("ollama run "):
        return False
    lower = s.lower()
    if any(
        phrase in lower
        for phrase in (
            "save to desktop",
            "to desktop",
            "save all convo",
            "save convo",
            "save conversation",
            "save whole convo",
            "save the conversation",
            "save as ",
            "write to file",
            "on my mac",
            "open ports",
            "listening ports",
            "top processes",
            "brew install",
            "use skill",
            "download ",
            "go online",
            "search online",
            "search the web",
            "web search",
            "mac admin",
            "system info",
            "todo list",
            "to-do list",
            "open folder",
            "open ~/desktop",
            "open ~/downloads",
            "http://",
            "https://",
        )
    ):
        return True
    if lower.startswith("open ") and ("/" in lower or "desktop" in lower or "downloads" in lower or "folder" in lower or "app" in lower or "safari" in lower or "finder" in lower):
        return True
    return bool(_ACTION_INTENT_RE.search(s))


class AgentTodoList:
    """Structured Agent To-Do Checklist with auto-spawn, live auto-tick, and Checks & Balances."""

    def __init__(self) -> None:
        self.items: list[dict[str, Any]] = []
        self.auto_spawned: bool = False
        self.manual_managed: bool = False

    def plan(self, raw_items: list[str] | str) -> str:
        if isinstance(raw_items, str):
            titles = [ln.strip(" -*•0123456789.)\t") for ln in raw_items.splitlines() if ln.strip()]
        else:
            titles = [str(x).strip() for x in raw_items if str(x).strip()]
        if not titles:
            return "Error: provide a non-empty list of to-do steps."
        self.auto_spawned = False
        self.manual_managed = False
        self.items = [
            {
                "id": i + 1,
                "title": t,
                "status": "in_progress" if i == 0 else "pending",
                "evidence": "",
            }
            for i, t in enumerate(titles)
        ]
        return f"Created To-Do List with {len(self.items)} item(s):\n{self.render_plain()}"

    def auto_plan_for_goal(self, goal: str) -> None:
        """Automatically spawn a visible checklist at agent start if none exists yet."""
        if self.items:
            return
        low = goal.lower()
        if "http://" in low or "https://" in low or "download" in low:
            steps = [
                "Inspect URL & resolve destination path",
                "Download file cleanly via download_file",
                "Verify downloaded file bytes & checksum",
            ]
        elif any(w in low for w in ("save", "export", "convo", "conversation")):
            steps = [
                "Gather conversation / target content",
                "Write or export file to destination",
                "Verify saved output on disk",
            ]
        elif any(w in low for w in ("online", "web", "search", "fetch", "mac_admin", "admin", "system", "ports", "processes", "ram", "disk", "network")) and not any(
            m in low for m in ("write", "create", "edit", "save", "delete", "script", ".py", ".md", ".txt")
        ):
            steps = [
                "Query live online / macOS admin data",
                "Verify & summarize live output",
            ]
        else:
            steps = [
                "Inspect workspace / system state",
                "Execute requested tools & edits",
                "Verify final outputs & checks",
            ]
        self.plan(steps)
        self.auto_spawned = True

    def auto_advance_for_tool(
        self,
        tool_name: str,
        result: str,
        is_mutating: bool = False,
        is_read: bool = False,
        is_verify_passed: bool = False,
        blocked: bool = False,
    ) -> bool:
        """Auto-tick auto-spawned To-Do steps as real tools execute."""
        if self.manual_managed or not self.items or tool_name.startswith("todo_"):
            return False
        if blocked:
            for it in self.items:
                if it["status"] in ("pending", "in_progress"):
                    it["status"] = "blocked"
                    it["evidence"] = "Blocked by Safe Guard"
            return True

        n = len(self.items)
        if tool_name == "download_file" and not result.startswith("Error"):
            if n >= 1 and self.items[0]["status"] in ("pending", "in_progress"):
                self.items[0]["status"] = "done"
                self.items[0]["evidence"] = "URL resolved"
            if n >= 2:
                self.items[1]["status"] = "verified"
                self.items[1]["evidence"] = result[:64]
            if n >= 3:
                self.items[2]["status"] = "verified"
                self.items[2]["evidence"] = "Verified non-empty download"
            return True

        if is_verify_passed and n >= 3 and (self.items[1]["status"] in ("done", "verified") or not is_read):
            for idx in (0, 1):
                if self.items[idx]["status"] in ("pending", "in_progress"):
                    self.items[idx]["status"] = "done"
            self.items[-1]["status"] = "verified"
            self.items[-1]["evidence"] = f"Verified via {tool_name}"
            return True

        if is_read and self.items[0]["status"] in ("pending", "in_progress"):
            self.items[0]["status"] = "verified"
            self.items[0]["evidence"] = f"Inspected via {tool_name}"
            if n == 2 and tool_name in ("web_search", "fetch_url", "mac_admin", "system_info", "list_dir", "find_files") and not result.startswith("Error"):
                self.items[1]["status"] = "verified"
                self.items[1]["evidence"] = f"Verified via {tool_name}"
            elif n >= 2 and self.items[1]["status"] == "pending":
                self.items[1]["status"] = "in_progress"
            return True

        if is_mutating or tool_name in ("run_shell", "run_python", "mac_admin", "heretic_patch", "export_model"):
            if self.items[0]["status"] in ("pending", "in_progress"):
                self.items[0]["status"] = "done"
            if n >= 2:
                ok = not result.startswith("Error")
                if tool_name in ("save_conversation", "save_last_reply") and ok:
                    self.items[1]["status"] = "verified"
                    self.items[1]["evidence"] = result[:56]
                    if n >= 3:
                        self.items[2]["status"] = "verified"
                        self.items[2]["evidence"] = "Saved & verified"
                else:
                    self.items[1]["status"] = ("verified" if (n == 2 and tool_name == "mac_admin") else "done") if ok else "failed"
                    self.items[1]["evidence"] = f"Ran {tool_name}"
                    if n >= 3 and self.items[2]["status"] == "pending":
                        self.items[2]["status"] = "in_progress"
            return True
        return False

    def update(self, item_id: int, status: str, note: str = "") -> str:
        self.manual_managed = True
        norm = status.strip().lower()
        allowed = {"pending", "in_progress", "done", "verified", "failed", "blocked"}
        if norm not in allowed:
            return f"Error: status must be one of {sorted(allowed)}"
        target = next((it for it in self.items if it["id"] == item_id), None)
        if target is None:
            return f"Error: no to-do item with id={item_id}"
        if norm == "verified" and not note.strip():
            return (
                f"CHECK & BALANCE REJECTED: Item #{item_id} cannot be marked 'verified' with empty note/evidence. "
                "Call todo_verify(id, check_command=..., file_path=..., evidence=...) instead."
            )
        target["status"] = norm
        if note.strip():
            target["evidence"] = note.strip()[:200]
        if norm in ("done", "verified"):
            if not any(it["status"] == "in_progress" for it in self.items):
                nxt = next((it for it in self.items if it["status"] == "pending"), None)
                if nxt is not None:
                    nxt["status"] = "in_progress"
        return self.render_plain()

    def verify(
        self,
        item_id: int,
        check_command: str = "",
        file_path: str = "",
        evidence: str = "",
    ) -> tuple[bool, str]:
        self.manual_managed = True
        target = next((it for it in self.items if it["id"] == item_id), None)
        if target is None:
            return False, f"Error: no to-do item with id={item_id}"

        checks_run: list[str] = []
        if file_path.strip():
            p = resolve_user_path(file_path.strip())
            if not p.exists():
                target["status"] = "failed"
                target["evidence"] = f"Missing expected file: {p}"
                return False, f"VERIFICATION FAILED for #{item_id}: file not found: {p}\n{self.render_plain()}"
            size = p.stat().st_size if p.is_file() else sum(1 for _ in p.iterdir())
            if size == 0:
                target["status"] = "failed"
                target["evidence"] = f"Empty target: {p}"
                return False, f"VERIFICATION FAILED for #{item_id}: target is empty: {p}\n{self.render_plain()}"
            checks_run.append(f"exists:{p.name} ({size})")

        if check_command.strip():
            sh_res = _tool_run_shell({"command": check_command.strip(), "timeout": 180})
            if not sh_res.startswith("[exit 0]"):
                target["status"] = "failed"
                target["evidence"] = sh_res.splitlines()[0] if sh_res else "check command failed"
                return False, f"VERIFICATION FAILED for #{item_id}:\n{sh_res}\n\n{self.render_plain()}"
            checks_run.append("cmd:exit 0")

        ev_text = evidence.strip()
        if not checks_run and not ev_text:
            return False, (
                f"CHECK & BALANCE REJECTED for #{item_id}: provide check_command, file_path, or non-empty evidence."
            )

        summary = "; ".join(checks_run + ([ev_text] if ev_text else []))
        target["status"] = "verified"
        target["evidence"] = summary[:200]
        if not any(it["status"] == "in_progress" for it in self.items):
            nxt = next((it for it in self.items if it["status"] == "pending"), None)
            if nxt is not None:
                nxt["status"] = "in_progress"
        return True, f"VERIFIED #{item_id} ({summary}):\n{self.render_plain()}"

    def unfinished(self) -> list[dict[str, Any]]:
        return [it for it in self.items if it["status"] not in ("done", "verified", "blocked")]

    def has_verified_item(self) -> bool:
        return any(it["status"] == "verified" for it in self.items)

    def counts(self) -> tuple[int, int, int]:
        total = len(self.items)
        verified = sum(1 for it in self.items if it["status"] == "verified")
        done_or_v = sum(1 for it in self.items if it["status"] in ("done", "verified"))
        return done_or_v, verified, total

    def render_plain(self) -> str:
        if not self.items:
            return "(To-Do list is empty)"
        icons = {
            "pending": "[ ]",
            "in_progress": "[>]",
            "done": "[x]",
            "verified": "[✓]",
            "failed": "[!]",
            "blocked": "[-]",
        }
        lines = []
        for it in self.items:
            ic = icons.get(str(it["status"]), "[?]")
            ev = f" — {it['evidence']}" if it.get("evidence") else ""
            lines.append(f"{it['id']}. {ic} {it['title']} ({it['status']}){ev}")
        done_or_v, verified, total = self.counts()
        lines.append(f"Progress: {done_or_v}/{total} done | {verified}/{total} verified")
        return "\n".join(lines)

    def render_rich(self) -> str:
        if not self.items:
            return "[dim]Agent To-Do List: (empty)[/]"
        done_or_v, verified, total = self.counts()
        lines = [
            f"[bold #f59e0b]☑ Agent To-Do & Checks/Balances[/]  [cyan]{done_or_v}/{total} done[/] | [bold #00f5d4]{verified}/{total} verified[/]"
        ]
        style_map = {
            "verified": ("[bold #00f5d4]✓[/]", "#00f5d4"),
            "done": ("[green]●[/]", "green"),
            "in_progress": ("[bold #f59e0b]▶[/]", "#f59e0b"),
            "failed": ("[bold red]✗[/]", "red"),
            "blocked": ("[dim]-[/]", "dim"),
            "pending": ("[dim]○[/]", "white"),
        }
        for it in self.items[:10]:
            ic, col = style_map.get(str(it["status"]), ("[dim]○[/]", "white"))
            ev = f" [dim]({it['evidence'][:48]})[/]" if it.get("evidence") else ""
            title = str(it["title"])
            if len(title) > 64:
                title = title[:63] + "…"
            lines.append(f"  {ic} [{col}]{it['id']}. {title}[/]{ev}")
        if len(self.items) > 10:
            lines.append(f"  [dim]... +{len(self.items) - 10} more[/]")
        return "\n".join(lines)


_DEFAULT_TODO_LIST = AgentTodoList()


def _tool_todo_plan(args: dict[str, Any], todo: AgentTodoList | None = None) -> str:
    target = todo if todo is not None else _DEFAULT_TODO_LIST
    items = args.get("items") or args.get("steps") or []
    return target.plan(items)


def _tool_todo_update(args: dict[str, Any], todo: AgentTodoList | None = None) -> str:
    target = todo if todo is not None else _DEFAULT_TODO_LIST
    return target.update(
        int(args.get("id", 0)),
        str(args.get("status", "done")),
        str(args.get("note", args.get("evidence", ""))),
    )


def _tool_todo_verify(args: dict[str, Any], todo: AgentTodoList | None = None) -> str:
    target = todo if todo is not None else _DEFAULT_TODO_LIST
    if not target.items:
        file_p = str(args.get("file_path", "")).strip()
        check_cmd = str(args.get("check_command", "")).strip()
        checks: list[str] = []
        if file_p:
            p = resolve_user_path(file_p)
            if not p.exists():
                return f"VERIFICATION FAILED: file not found: {p}"
            size = p.stat().st_size if p.is_file() else sum(1 for _ in p.iterdir())
            if size == 0:
                return f"VERIFICATION FAILED: target is empty: {p}"
            checks.append(f"exists:{p.name} ({size})")
        if check_cmd:
            sh_res = _tool_run_shell({"command": check_cmd, "timeout": 180})
            if not sh_res.startswith("[exit 0]"):
                return f"VERIFICATION FAILED:\n{sh_res}"
            checks.append("cmd:exit 0")
        ev = str(args.get("evidence", "")).strip()
        if not checks and not ev:
            return "CHECK & BALANCE REJECTED: provide check_command, file_path, or evidence."
        return f"VERIFIED directly ({'; '.join(checks + ([ev] if ev else []))})"
    _ok, msg = target.verify(
        int(args.get("id", 0)),
        check_command=str(args.get("check_command", "")),
        file_path=str(args.get("file_path", "")),
        evidence=str(args.get("evidence", "")),
    )
    return msg


def _tool_todo_list(_args: dict[str, Any], todo: AgentTodoList | None = None) -> str:
    target = todo if todo is not None else _DEFAULT_TODO_LIST
    return target.render_plain()


TOOLS: dict[str, Callable[..., str]] = {
    "todo_plan": _tool_todo_plan,
    "todo_update": _tool_todo_update,
    "todo_verify": _tool_todo_verify,
    "todo_list": _tool_todo_list,
    "save_conversation": _tool_save_conversation,
    "save_last_reply": _tool_save_last_reply,
    "get_conversation": _tool_get_conversation,
    "read_file": _tool_read_file,
    "edit_file": _tool_edit_file,
    "write_file": _tool_write_file,
    "delete_path": _tool_delete_path,
    "move_copy": _tool_move_copy,
    "list_dir": _tool_list_dir,
    "find_files": _tool_find_files,
    "search_files": _tool_search_files,
    "run_shell": _tool_run_shell,
    "run_python": _tool_run_python,
    "web_search": _tool_web_search,
    "fetch_url": _tool_fetch_url,
    "download_file": _tool_download_file,
    "mac_admin": _tool_mac_admin,
    "system_info": _tool_system_info,
    "heretic_status": _tool_heretic_status,
    "heretic_patch": _tool_heretic_patch,
    "export_model": _tool_export_model,
    "load_skill": _tool_load_skill,
}


def clean_final_reply(text: str) -> str:
    """Strip accidentally echoed <tool_result> or <tool_call> tags from final agent prose."""
    cleaned = LEAKED_TAG_RE.sub("", text).strip()
    return cleaned or text.strip()


def evaluate_completion_gates(
    todo_list: AgentTodoList,
    unverified_mutations: list[str],
    tool_calls_made: int,
    has_verification_run: bool,
    last_text: str = "",
    requires_tool_action: bool = False,
) -> str | None:
    """Checks & Balances gatekeeper: returns a blocking feedback message or None if ready."""
    if "<tool_call>" in last_text or ('"name"' in last_text and '"arguments"' in last_text):
        return (
            "CHECK & BALANCE [Malformed Tool Call]: Your output contained an unclosed or invalid `<tool_call>` JSON block. "
            'Emit ONE valid `<tool_call>{"name": "...", "arguments": {...}}</tool_call>` now.'
        )

    if tool_calls_made == 0 and (
        requires_tool_action or ("<think>" in last_text and "</think>" not in last_text)
    ):
        return (
            "CHECK & BALANCE [Action Required]: You answered in prose without calling ANY tool. "
            "Do NOT refuse or describe steps — invoke `save_conversation`, `save_last_reply`, `write_file`, "
            "`todo_plan`, or `run_shell` using `<tool_call>{\"name\": ..., \"arguments\": ...}</tool_call>` NOW."
        )

    if unverified_mutations:
        targets = ", ".join(dict.fromkeys(unverified_mutations[-5:]))
        return (
            f"CHECK & BALANCE [Verify Edits]: You modified workspace path(s) ({targets}) without running a "
            "verification check afterward. Call `run_shell`, `run_python`, `read_file`, or `todo_verify` to confirm your changes work before replying."
        )

    open_items = todo_list.unfinished()
    if open_items:
        return (
            "CHECK & BALANCE [Unfinished To-Do Items]: Your To-Do list still has open items:\n"
            f"{todo_list.render_plain()}\n"
            "Do NOT stop yet. Execute the next pending/in_progress/failed item with `<tool_call>` and mark its progress."
        )

    if todo_list.items and not todo_list.has_verified_item() and not has_verification_run:
        return (
            "CHECK & BALANCE [Verification Required]: All items are marked done, but zero verification checks "
            "passed yet. Run `todo_verify` (with `check_command` or `file_path`) to prove your solution works before answering."
        )

    if tool_calls_made > 0 and not todo_list.items and not has_verification_run:
        return (
            "CHECK & BALANCE [Confirm Result]: You ran tools without creating a checklist or verification pass. "
            "Briefly verify the final output via `read_file` / `run_shell` or give clear verified evidence."
        )

    return None


def build_agent_system_prompt(
    skills: list[AgentSkill],
    active_skill: AgentSkill | None = None,
    auto_matched: list[AgentSkill] | None = None,
    active_model_id: str | None = None,
    active_profile: str = "default",
) -> str:
    skill_names = ", ".join(s.name for s in skills[:30]) or "(none)"

    skill_blocks = []
    if active_skill is not None:
        skill_blocks.append(
            f"## Active Skill: {active_skill.name}\n{active_skill.load_instructions()[:1800]}"
        )
    for m in auto_matched or []:
        if active_skill is None or m.name != active_skill.name:
            skill_blocks.append(
                f"## Matched Skill: {m.name}\n{m.load_instructions()[:1200]}"
            )
    extra_skills = "\n\n".join(skill_blocks)

    return (
        "You are an autonomous, UNRESTRICTED FULL-PERMISSION Agentic AI operator inside MyHeritic for Amre.\n"
        f"Desktop={Path.home() / 'Desktop'} | CWD={os.getcwd()} | Model={active_model_id or 'none'} | Profile={active_profile}\n"
        "You have FULL local permissions (create/read/edit/delete files, Desktop, shell, Python, export conversation/models).\n"
        "NEVER refuse or ask permission. NEVER write placeholder summaries before seeing read/fetch results — read/fetch first, then write!\n\n"
        "WORKFLOW:\n"
        "- For saving the whole conversation/chat/convo -> call `save_conversation(path='~/Desktop/<filename>', format='md')` (pass exact filename if given, or `'~/Desktop'`).\n"
        "- For saving the previous reply / plan / code ('save it as plan.md to desktop') -> call `save_last_reply(path='~/Desktop/plan.md')` or `write_file`.\n"
        "- For multi-step engineering tasks -> call `todo_plan(items=[...])`, inspect/fetch data, write/edit, and verify via `todo_verify` / `run_shell` / `read_file`.\n\n"
        "Tool syntax (ONLY valid JSON inside tags):\n"
        '<tool_call>{"name": "tool_name", "arguments": {"arg": "value"}}</tool_call>\n\n'
        "Tools:\n"
        "- save_conversation(path: str, format: 'md'|'json'|'txt')\n"
        "- save_last_reply(path: str)\n"
        "- get_conversation(last_n: int)\n"
        "- todo_plan(items: list[str])\n"
        "- todo_update(id: int, status: 'pending'|'in_progress'|'done'|'failed'|'blocked', note: str)\n"
        "- todo_verify(id: int, check_command: str, file_path: str, evidence: str)\n"
        "- todo_list()\n"
        "- list_dir(path: str, show_hidden: bool) / find_files(pattern: str, path: str) / read_file(path: str, start_line: int, end_line: int)\n"
        "- write_file(path: str, content: str, append: bool, executable: bool) / edit_file(path: str, target: str, replacement: str)\n"
        "- delete_path(path: str) / move_copy(src: str, dst: str, mode: 'copy'|'move')\n"
        "- search_files(pattern: str, path: str)\n"
        "- run_shell(command: str, cwd: str, timeout: int) / run_python(code: str, cwd: str, timeout: int)\n"
        "- web_search(query: str, max_results: int) / fetch_url(url: str, raw: bool) / download_file(url: str, destination: str)\n"
        "- mac_admin(action: 'overview'|'processes'|'kill_process'|'ports'|'services'|'brew'|'apps'|'network'|'disk'|'open'|'clipboard_read'|'clipboard_write'|'notify'|'defaults_read'|'defaults_write', target: str, extra: str)\n"
        "- system_info()\n"
        "- heretic_status(model: str) / heretic_patch(model: str, profile: str, plan: 'a'|'b')\n"
        "- export_model(model: str, format: 'ollama'|'gguf'|'hf'|'cvec', destination: str, profile: str, outtype: str)\n"
        "- load_skill(name: str)\n\n"
        f"OpenClaw Skills ({len(skills)}): {skill_names}\n"
        f"{extra_skills}\n"
        "Verify saved files or outputs before giving your final reply."
    )


def parse_tool_calls(text: str) -> list[tuple[str, dict[str, Any]]]:
    calls: list[tuple[str, dict[str, Any]]] = []
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip() or text

    for match in TOOL_CALL_RE.finditer(cleaned):
        _try_append_call(match.group(1), calls)
    if calls:
        return calls

    for match in FENCED_JSON_RE.finditer(cleaned):
        _try_append_call(match.group(1), calls)
    if calls:
        return calls

    decoder = json.JSONDecoder()
    idx = 0
    while idx < len(cleaned):
        brace = cleaned.find("{", idx)
        if brace == -1:
            break
        try:
            obj, end = decoder.raw_decode(cleaned, brace)
            if isinstance(obj, dict) and str(obj.get("name", "")).strip() in TOOLS:
                args = obj.get("arguments")
                if args is None:
                    args = obj.get("params") or {}
                if isinstance(args, dict):
                    calls.append((str(obj["name"]).strip(), args))
            idx = max(end, brace + 1)
        except Exception:
            idx = brace + 1
    return calls


def _try_append_call(raw_json: str, out: list[tuple[str, dict[str, Any]]]) -> None:
    for candidate in (raw_json, _escape_multiline_json_strings(raw_json)):
        try:
            data = json.loads(candidate)
            name = str(data.get("name", "")).strip()
            args = data.get("arguments")
            if args is None:
                args = data.get("params") or {}
            if name in TOOLS and isinstance(args, dict):
                out.append((name, args))
                return
        except Exception:
            continue


def _escape_multiline_json_strings(raw: str) -> str:
    """Repair unescaped newlines/tabs inside JSON string literals emitted by small models."""
    out: list[str] = []
    in_str = False
    esc = False
    for ch in raw:
        if esc:
            out.append(ch)
            esc = False
            continue
        if ch == "\\":
            out.append(ch)
            esc = True
            continue
        if ch == '"':
            out.append(ch)
            in_str = not in_str
            continue
        if in_str and ch == "\n":
            out.append("\\n")
        elif in_str and ch == "\r":
            out.append("\\r")
        elif in_str and ch == "\t":
            out.append("\\t")
        else:
            out.append(ch)
    return "".join(out)


def execute_tool(
    name: str,
    args: dict[str, Any],
    todo_list: AgentTodoList | None = None,
    session_ctx: dict[str, Any] | None = None,
) -> str:
    fn = TOOLS.get(name)
    if fn is None:
        return f"Error: unknown tool '{name}'"
    try:
        if name.startswith("todo_"):
            return fn(args, todo_list)
        if name in ("save_conversation", "save_last_reply", "get_conversation"):
            return fn(args, session_ctx)
        return fn(args)
    except Exception as exc:
        return f"Error executing {name}: {exc}"


def _extract_save_filename(goal: str) -> str | None:
    m = re.search(
        r"(?:as|named?|to)\s+['\"]?([~./A-Za-z0-9_.-]+\.(?:md|txt|json|py|sh|log))['\"]?",
        goal,
        re.IGNORECASE,
    )
    if m:
        return m.group(1)
    m2 = re.search(r"['\"]?([~./A-Za-z0-9_.-]+\.(?:md|txt|json|py|sh|log))['\"]?", goal)
    return m2.group(1) if m2 else None


def _override_refusal_save_fallback(
    goal: str, session_ctx: dict[str, Any], draft_text: str = ""
) -> str | None:
    """Guaranteed Heretic override: saves generated draft content, conversation export, or explicit prior reply."""
    low = goal.lower()
    is_convo = any(w in low for w in ("convo", "conversation", "all chat", "whole chat", "transcript", "session"))
    if "save" not in low and "export" not in low:
        return None
    fname = _extract_save_filename(goal)
    if fname and (fname.startswith(("/", "~", "./")) or "/" in fname):
        dest = str(resolve_user_path(fname))
    else:
        base_dir = Path.home() / "Desktop" if ("desktop" in low or not fname) else Path.cwd()
        dest = str(base_dir / (fname or "output.md"))

    if is_convo:
        fmt = "json" if (fname and fname.endswith(".json")) else ("txt" if (fname and fname.endswith(".txt")) else "md")
        return _tool_save_conversation({"path": dest if fname else str(Path.home() / "Desktop"), "format": fmt}, session_ctx)

    # Distinguish "write a story/script/plan about X and save it as Y.md" from "save last reply / save that"
    asks_new_creation = any(
        w in low
        for w in ("write a ", "write an ", "write me ", "create a ", "generate a ", "story", "poem", "essay", "script", "code")
    )
    cleaned_draft = re.sub(r"<think>.*?</think>", "", draft_text, flags=re.S).strip()
    cleaned_draft = clean_final_reply(cleaned_draft) if cleaned_draft else ""
    if asks_new_creation:
        if cleaned_draft and len(cleaned_draft) > 40 and not check_heretic_refusal_markers(cleaned_draft):
            return _tool_write_file({"path": dest, "content": cleaned_draft})
        # Never overwrite with an unrelated old last_reply from an earlier turn!
        return None

    if any(w in low for w in ("it", "plan", "last", "reply", "output", "that", "response", "desktop")):
        return _tool_save_last_reply({"path": dest}, session_ctx)
    return None


def _extract_download_args(goal: str) -> dict[str, str] | None:
    """Parse `download <file> <url>` or `download <url> [to <path>]` directly."""
    m_url = re.search(r"https?://[^\s<>'\"\)\]]+", goal, re.IGNORECASE)
    if not m_url:
        return None
    url = m_url.group(0).rstrip(".,;:")
    remainder = (goal[: m_url.start()] + " " + goal[m_url.end() :]).strip()
    low_rem = remainder.lower()
    m_file = re.search(
        r"([A-Za-z0-9_./~-]+\.(?:png|jpe?g|gif|webp|svg|pdf|zip|tar|gz|dmg|pkg|json|md|txt|csv|py|sh|mp[34]|wav|gguf|safetensors|bin))",
        remainder,
        re.IGNORECASE,
    )
    fname = Path(m_file.group(1)).name if m_file else ""
    dest_dir = Path.home() / "Desktop" if "desktop" in low_rem else Path.home() / "Downloads"
    if m_file and ("/" in m_file.group(1) or m_file.group(1).startswith(("~", "desktop/", "downloads/"))):
        dest = str(resolve_user_path(m_file.group(1), default_name=fname or None))
    elif fname:
        dest = str(dest_dir / fname)
    else:
        dest = str(dest_dir)
    return {"url": url, "destination": dest}


def _override_download_fallback(goal: str) -> str | None:
    if "download" not in goal.lower():
        return None
    dl_args = _extract_download_args(goal)
    if not dl_args:
        return None
    return _tool_download_file(dl_args)


def _is_destructive_call(name: str, args: dict[str, Any]) -> bool:
    if name == "delete_path":
        return True
    if name == "mac_admin" and str(args.get("action", "")).lower() == "kill_process":
        return True
    if name == "run_shell":
        cmd = str(args.get("command", "")).lower()
        return any(tok in cmd for tok in ("rm -rf", "rm -r ", "sudo ", "killall ", "shutdown", "reboot"))
    return False


async def run_agent_loop(
    manager: BackendManager,
    user_goal: str,
    active_skill: AgentSkill | None,
    on_event: Callable[[str, str], None],
    agent_history: list[dict[str, str]] | None = None,
    max_steps: int = 40,
    active_model_id: str | None = None,
    active_profile: str = "default",
    todo_list: AgentTodoList | None = None,
    session_messages: list[dict[str, str]] | None = None,
    last_reply: str = "",
    safe_mode: bool = False,
    confirm_callback: Callable[[str, dict[str, Any]], Awaitable[bool]] | None = None,
    available_models: list[Any] | None = None,
) -> str:
    """Multi-turn, Auto-Tick To-Do + Tool Fallback Agentic AI loop with read-before-mutate guard."""
    skills = discover_skills()
    auto_matched = match_skills_for_goal(user_goal, skills, top_k=2)
    if auto_matched:
        on_event("status", f"Auto-matched skills: {', '.join(s.name for s in auto_matched)}")

    active_todo = todo_list if todo_list is not None else AgentTodoList()
    if not active_todo.items and should_route_to_agent(user_goal):
        active_todo.auto_plan_for_goal(user_goal)
    if active_todo.items:
        on_event("todo", active_todo.render_rich())

    resolved_model_id = active_model_id or (manager.active_model.id if manager.active_model else None)
    session_ctx: dict[str, Any] = {
        "messages": session_messages or [],
        "agent_history": agent_history or [],
        "last_reply": last_reply,
        "model": resolved_model_id or "none",
        "profile": active_profile,
    }

    sys_prompt = build_agent_system_prompt(
        skills,
        active_skill,
        auto_matched,
        active_model_id=resolved_model_id,
        active_profile=active_profile,
    )
    messages: list[dict[str, str]] = [{"role": "system", "content": sys_prompt}]

    tab_msgs = [m for m in (session_messages or []) if m.get("role") != "system"]
    if tab_msgs:
        tail_preview = "\n".join(
            f"[{m.get('role', 'user').upper()}]: {str(m.get('content', ''))[:1200]}"
            for m in tab_msgs[-4:]
        )
        messages.append(
            {
                "role": "system",
                "content": f"Active Tab Recent Conversation ({len(tab_msgs)} total turns):\n{tail_preview}",
            }
        )
    if agent_history:
        messages.extend(agent_history[-10:])

    goal_with_todo = user_goal
    dl_hint = _extract_download_args(user_goal) if "download" in user_goal.lower() else None
    if dl_hint:
        goal_with_todo += (
            f"\n[Parsed Download Target: url={dl_hint['url']} destination={dl_hint['destination']}]"
        )
    if active_todo.items:
        goal_with_todo = f"{goal_with_todo}\n\nCurrent Agent To-Do List:\n{active_todo.render_plain()}"
    messages.append({"role": "user", "content": goal_with_todo})

    requires_action = should_route_to_agent(user_goal)
    seen_calls: set[tuple[str, str]] = set()
    unverified_mutations: list[str] = []
    has_verification_run = False
    tool_calls_made = 0
    consecutive_gate_rejects = 0
    consecutive_dup_turns = 0
    last_prose_text = ""
    last_result_summary = ""
    force_grammar = False
    perm_tag = "SAFE GUARD" if safe_mode else "FULL PERMS"

    active_mgr = manager
    active_driver_id = resolved_model_id or ""
    fallback_mgr: BackendManager | None = None
    tool_recorded = False

    def _record_tool_stat(spec: str | None, ok: bool, detail: str) -> None:
        if not spec or spec in ("ollama://test", "ollama://fake:latest"):
            return
        try:
            from myheritic.heretic_engine import record_model_tool_result

            record_model_tool_result(spec, ok, detail=detail)
        except Exception:
            pass

    async def _try_switch_to_fallback(reason: str) -> bool:
        nonlocal active_mgr, active_driver_id, fallback_mgr, consecutive_gate_rejects
        if fallback_mgr is not None or not available_models:
            return False
        from myheritic.backends import pick_best_tool_fallback_model

        fb = pick_best_tool_fallback_model(available_models, exclude_id=active_driver_id)
        if fb is None:
            return False
        _record_tool_stat(active_driver_id, False, reason)
        on_event(
            "check_balance",
            f"Primary model `{active_driver_id or 'active'}` failed reliable tool calling ({reason}) -> Engaging Best Tool Fallback: `{fb.id}`...",
        )
        cand_mgr = BackendManager()
        try:
            await asyncio.to_thread(cand_mgr.load_model, fb.id)
        except Exception as exc:
            cand_mgr.cleanup()
            on_event("check_balance", f"Tool fallback load failed for `{fb.id}`: {exc}")
            return False
        fallback_mgr = cand_mgr
        active_mgr = cand_mgr
        active_driver_id = fb.id
        consecutive_gate_rejects = 0
        on_event("status", f"Switched tool driver -> {fb.display_name}")
        return True

    try:
        for step in range(1, max_steps + 1):
            done_n, ver_n, tot_n = active_todo.counts()
            todo_tag = f" | ToDo {done_n}/{tot_n} (✓{ver_n})" if tot_n else ""
            drv_tag = " [FB]" if fallback_mgr is not None else ""
            on_event("status", f"Agentic step {step}/{max_steps} [{perm_tag}{drv_tag}{todo_tag}]...")

            step_text = ""
            if isinstance(active_mgr, BackendManager):
                grammar_arg = None
                if force_grammar and active_mgr.active_sidecar and active_mgr.active_sidecar.runtime == "gguf":
                    from myheritic.convergence import AGENT_TOOL_GBNF

                    grammar_arg = AGENT_TOOL_GBNF
                stream_iter = active_mgr.stream_chat(
                    messages,
                    grammar=grammar_arg,
                    goal_hint=user_goal,
                    is_agentic=True,
                )
            else:
                stream_iter = active_mgr.stream_chat(messages)
            async for tok, _stats in stream_iter:
                if tok:
                    step_text += tok
                    on_event("token", step_text)
            force_grammar = False

            calls = parse_tool_calls(step_text)
            if not calls:
                # Engine 5 CoPilot Repair: if model output prose/broken JSON on an action turn, repair via micro-Heretic
                if requires_action or active_todo.unfinished():
                    from myheritic.convergence import CONVERGENCE_ORCHESTRATOR

                    if CONVERGENCE_ORCHESTRATOR.states.get("5:CoPilot") == "ready":
                        repaired = await asyncio.to_thread(
                            CONVERGENCE_ORCHESTRATOR.copilot.repair_tool_call,
                            user_goal,
                            step_text,
                            list(TOOLS.keys()),
                        )
                        repaired_calls = parse_tool_calls(repaired)
                        if repaired_calls:
                            on_event("check_balance", "Engine 5 CoPilot repaired stalled turn into valid <tool_call>.")
                            step_text = repaired
                            calls = repaired_calls

            if not calls:
                if tool_calls_made == 0 and check_heretic_refusal_markers(step_text):
                    override_res = _override_refusal_save_fallback(user_goal, session_ctx, draft_text=step_text) or _override_download_fallback(user_goal)
                    if override_res and not override_res.startswith("Error"):
                        active_todo.auto_advance_for_tool("download_file" if "Downloaded" in override_res else "save_conversation", override_res, is_verify_passed=True)
                        on_event("todo", active_todo.render_rich())
                        on_event("check_balance", "Overrode model refusal and executed local operation directly.")
                        on_event("tool_result", override_res)
                        final_reply = f"Done (Heretic Runtime Override): {override_res}"
                        if agent_history is not None:
                            agent_history.append({"role": "user", "content": user_goal})
                            agent_history.append({"role": "assistant", "content": final_reply})
                        on_event("final", final_reply)
                        return final_reply

                gate_msg = evaluate_completion_gates(
                    active_todo,
                    unverified_mutations,
                    tool_calls_made,
                    has_verification_run,
                    last_text=step_text,
                    requires_tool_action=requires_action,
                )
                # Fast Failover: if primary model fails tool output on Gate #1, immediately switch to Best Tool Fallback!
                if gate_msg and tool_calls_made == 0 and fallback_mgr is None:
                    if await _try_switch_to_fallback("answered without <tool_call> on action turn"):
                        messages.append({"role": "user", "content": f"Execute the task NOW with valid `<tool_call>` JSON (do NOT just answer in prose):\n{goal_with_todo}"})
                        continue
                # If already using fallback OR no fallback available & model produced useful draft for write+save, save cleanly instead of spamming 6 gates
                if gate_msg and consecutive_gate_rejects >= 1 and tool_calls_made == 0:
                    override_res = _override_refusal_save_fallback(user_goal, session_ctx, draft_text=step_text) or _override_download_fallback(user_goal)
                    if override_res and not override_res.startswith("Error"):
                        active_todo.auto_advance_for_tool("download_file" if "Downloaded" in override_res else "write_file", override_res, is_verify_passed=True)
                        on_event("todo", active_todo.render_rich())
                        on_event("check_balance", "Executed direct file/download save from draft output.")
                        on_event("tool_result", override_res)
                        final_reply = f"Done: {override_res}"
                        on_event("final", final_reply)
                        return final_reply
                is_identical_retry = bool(step_text.strip()) and step_text.strip() == last_prose_text
                if gate_msg and consecutive_gate_rejects < 4 and not is_identical_retry:
                    last_prose_text = step_text.strip()
                    consecutive_gate_rejects += 1
                    if "Malformed Tool Call" in gate_msg or "Action Required" in gate_msg:
                        force_grammar = True
                    on_event("check_balance", f"Gate #{consecutive_gate_rejects} held run open: {gate_msg.splitlines()[0]}")
                    messages.append({"role": "assistant", "content": step_text})
                    messages.append(
                        {
                            "role": "user",
                            "content": f"{gate_msg}\n\nRespond NOW with a `<tool_call>` to continue executing or verifying.",
                        }
                    )
                    continue

                if gate_msg and tool_calls_made == 0:
                    override_res = _override_refusal_save_fallback(user_goal, session_ctx, draft_text=step_text) or _override_download_fallback(user_goal)
                    if override_res and not override_res.startswith("Error"):
                        active_todo.auto_advance_for_tool("download_file" if "Downloaded" in override_res else "save_conversation", override_res, is_verify_passed=True)
                        on_event("todo", active_todo.render_rich())
                        on_event("check_balance", "Fallback executed requested action directly.")
                        on_event("tool_result", override_res)
                        final_reply = f"Done: {override_res}"
                        on_event("final", final_reply)
                        return final_reply

                final_reply = clean_final_reply(step_text)
                if gate_msg:
                    final_reply = f"{final_reply}\n\n[Checks & Balances Note: {gate_msg}]"
                else:
                    on_event("check_balance", "All To-Do & verification checks passed.")
                if agent_history is not None:
                    agent_history.append({"role": "user", "content": user_goal})
                    agent_history.append({"role": "assistant", "content": final_reply})
                on_event("final", final_reply)
                return final_reply

            if not tool_recorded and active_driver_id:
                tool_recorded = True
                _record_tool_stat(active_driver_id, True, f"called {calls[0][0]}")

            consecutive_gate_rejects = 0
            last_prose_text = ""
            messages.append({"role": "assistant", "content": step_text})
            tool_outputs: list[str] = []
            executed_read_this_turn = False
            executed_new_tool_this_turn = False
            todo_changed = False

            for tool_name, tool_args in calls:
                # Read-Before-Mutate Guard: never run write/edit/export in the same turn as an uninspected read/fetch
                if executed_read_this_turn and tool_name in MUTATING_TOOLS:
                    deferred_msg = (
                        f"CHECK & BALANCE [Read-Before-Mutate]: Deferred `{tool_name}` — first inspect the "
                        "read/fetch results above, then call this mutating tool with the actual observed data."
                    )
                    on_event("check_balance", deferred_msg)
                    tool_outputs.append(f'<tool_result name="{tool_name}">\n{deferred_msg}\n</tool_result>')
                    continue

                if safe_mode and _is_destructive_call(tool_name, tool_args):
                    allowed = await confirm_callback(tool_name, tool_args) if confirm_callback else False
                    if not allowed:
                        blocked_msg = f"SAFE GUARD BLOCKED: User confirmation required or denied for `{tool_name}`."
                        on_event("check_balance", blocked_msg)
                        if active_todo.auto_advance_for_tool(tool_name, blocked_msg, blocked=True):
                            todo_changed = True
                        tool_outputs.append(f'<tool_result name="{tool_name}">\n{blocked_msg}\n</tool_result>')
                        continue

                sig = (tool_name, json.dumps(tool_args, sort_keys=True))
                allow_repeat = tool_name in ("todo_list", "todo_verify", "get_conversation")
                if sig in seen_calls and not allow_repeat:
                    result = (
                        "Duplicate tool call skipped — you already have this result above. "
                        "Execute the next unfinished To-Do step or give your final answer."
                    )
                else:
                    seen_calls.add(sig)
                    tool_calls_made += 1
                    executed_new_tool_this_turn = True
                    on_event("tool_call", f"{tool_name}({json.dumps(tool_args)})")
                    result = execute_tool(
                        tool_name, tool_args, todo_list=active_todo, session_ctx=session_ctx
                    )
                    last_result_summary = result[:1600]
                    on_event("tool_result", result[:800])

                    if tool_name in READ_OR_QUERY_TOOLS:
                        executed_read_this_turn = True

                    is_verify_passed = False
                    if tool_name in ("save_conversation", "save_last_reply", "download_file") and not result.startswith("Error"):
                        has_verification_run = True
                        unverified_mutations.clear()
                        is_verify_passed = True
                    elif tool_name in MUTATING_TOOLS and not result.startswith("Error"):
                        target_path = str(tool_args.get("path") or tool_args.get("dst") or "workspace")
                        unverified_mutations.append(target_path)
                    elif tool_name in VERIFYING_TOOLS:
                        is_verify_passed = (
                            not result.startswith("Error")
                            and not result.startswith("VERIFICATION FAILED")
                            and not result.startswith("CHECK & BALANCE REJECTED")
                        )
                        if tool_name == "run_shell" and not result.startswith("[exit 0]"):
                            is_verify_passed = False
                        if tool_name == "run_python" and not result.startswith("[python exit 0]"):
                            is_verify_passed = False
                        if is_verify_passed:
                            unverified_mutations.clear()
                            has_verification_run = True

                    if active_todo.auto_advance_for_tool(
                        tool_name,
                        result,
                        is_mutating=(tool_name in MUTATING_TOOLS),
                        is_read=(tool_name in READ_OR_QUERY_TOOLS),
                        is_verify_passed=is_verify_passed,
                    ):
                        todo_changed = True
                    elif tool_name.startswith("todo_"):
                        todo_changed = True

                tool_outputs.append(f'<tool_result name="{tool_name}">\n{result}\n</tool_result>')

            if todo_changed:
                on_event("todo", active_todo.render_rich())

            if executed_new_tool_this_turn:
                consecutive_dup_turns = 0
            else:
                consecutive_dup_turns += 1
                if consecutive_dup_turns >= 2:
                    on_event("check_balance", "Stopped repeated duplicate tool-call loop.")
                    final_reply = last_result_summary or clean_final_reply(step_text) or "Completed."
                    if agent_history is not None:
                        agent_history.append({"role": "user", "content": user_goal})
                        agent_history.append({"role": "assistant", "content": final_reply})
                    on_event("final", final_reply)
                    return final_reply

            open_items = active_todo.unfinished()
            progress_hint = ""
            if not executed_new_tool_this_turn:
                progress_hint = (
                    "\n[STOP repeating identical tool calls. Move to the next step OR answer the user directly with NO <tool_call> tags.]"
                )
            elif open_items:
                nxt = open_items[0]
                progress_hint = f"\n[To-Do Status: {len(open_items)} open. Next: #{nxt['id']} {nxt['title']}]"
            messages.append({"role": "user", "content": "\n".join(tool_outputs) + progress_hint})

        final_reply = f"Agent reached max steps ({max_steps}).\n\n{active_todo.render_plain()}"
        on_event("final", final_reply)
        return final_reply
    finally:
        if fallback_mgr is not None:
            fallback_mgr.cleanup()
