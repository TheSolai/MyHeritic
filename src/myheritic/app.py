from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import subprocess
import sys

from pathlib import Path

from rich.cells import cell_len
from rich.markup import escape as markup_escape
from rich.text import Text
from textual import events, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.widgets import (
    Footer,
    Header,
    Input,
    OptionList,
    RichLog,
    Static,
    TabbedContent,
    TabPane,
)
from textual.widgets.option_list import Option

from myheritic.agent import AgentTodoList, resolve_user_path, run_agent_loop, should_route_to_agent
from myheritic.backends import (
    HERETIC_PROFILES,
    HERETIC_ROOT,
    MODEL_CATEGORIES,
    BackendManager,
    ModelEntry,
    is_heretic_model,
    is_tool_capable_model,
    pick_best_tool_fallback_model,
    pick_default_model,
)
from myheritic.heretic_engine import (
    MYHERITIC_DOCS_URL,
    MYHERITIC_REPO_URL,
    MYHERITIC_SHOWCASE_URL,
    MYHERITIC_VIDEO_URL,
    UPSTREAM_HERETIC_URL,
    cache_summary,
    check_heretic_refusal_markers,
    clear_model_cache,
    ensure_heretic_patched,
    export_model_artifact,
    export_session_artifact,
    export_to_ollama,
    find_control_vector,
    find_patched_variant,
    format_model_report,
    get_model_status_info,
    get_preferred_default_model,
    get_profile_system_prompt,
    inspect_heretic_environment,
    inspect_model_metadata,
    is_already_ablated_name,
    load_app_settings,
    load_model_outcomes,
    load_registry,
    purge_all_cache,
    record_model_outcome,
    record_model_tool_result,
    record_model_usage,
    resolve_ollama_blob,
    run_heretic_pipeline,
    run_plan_b_fast_steering,
    save_app_settings,
    set_model_note,
    set_preferred_default_model,
    strip_chain_of_thought,
    toggle_model_pin,
)
from myheritic.skills import AgentSkill, discover_skills
from myheritic.convergence import (
    CONVERGENCE_ORCHESTRATOR,
    PLAN_CATALOG,
    SmartSelector,
    build_rank1_lora_from_cvec,
    detect_mac_compute_profile,
    extract_cvec_from_gguf_native,
    run_full_convergence_pipeline,
    run_gguf_binary_surgery,
)
from myheritic.widgets import (
    ConfirmActionModal,
    HereticBanner,
    InteractiveHelpModal,
    ModelContextModal,
    ModelInfoModal,
    ModelNoteModal,
    ModelOptionList,
    PromptTextArea,
    SettingsModal,
)

SESSIONS_PATH = Path.home() / ".cache" / "myheritic" / "sessions.json"

_LOCAL_PATH_RE = re.compile(r"(?:~/|/(?:Users|tmp|var|Applications|Volumes|opt|etc)/)[^\s<>'\"\)\],;]+")


def linkify_local_paths(text: str) -> str:
    """Escape plain log text safely and wrap local file/folder paths as clickable Rich hyperlinks."""
    parts: list[str] = []
    last = 0
    for m in _LOCAL_PATH_RE.finditer(text):
        parts.append(markup_escape(text[last : m.start()]))
        raw_token = m.group(0)
        trimmed = raw_token.rstrip(".:;")
        trailing = raw_token[len(trimmed) :]
        resolved = str(Path(trimmed).expanduser())
        icon = "📁" if Path(resolved).is_dir() else "📄"
        parts.append(
            f"[@click=app.open_path({repr(resolved)})][bold underline #00f5d4]{icon} {markup_escape(trimmed)}[/][/]"
        )
        if trailing:
            parts.append(markup_escape(trailing))
        last = m.end()
    parts.append(markup_escape(text[last:]))
    return "".join(parts)

class SessionTab(TabPane):
    """An independent model + Heretic terminal session tab."""

    def __init__(self, title: str, tab_id: str, initial_model: str | None = None) -> None:
        super().__init__(title, id=tab_id)
        self.manager = BackendManager()
        self.initial_model = initial_model
        self.current_spec: str | None = initial_model
        self.messages: list[dict[str, str]] = [
            {
                "role": "system",
                "content": "You are a helpful, concise AI assistant inside MyHeritic.",
            }
        ]
        self.last_reply: str = ""
        self.active_skill: AgentSkill | None = None
        self.agent_history: list[dict[str, str]] = []
        self.todo_list: AgentTodoList = AgentTodoList()
        self.is_loading: bool = False
        self.is_generating: bool = False

    def compose(self) -> ComposeResult:
        with Vertical(classes="tab-pane-body"):
            yield RichLog(classes="chat-log", wrap=True, highlight=True, markup=True)
            yield Static("", classes="todo-panel")
            yield Static("", classes="stream-preview")
            yield PromptTextArea(classes="prompt-input")

    def on_mount(self) -> None:
        self.query_one(".todo-panel", Static).display = False
        self.query_one(".stream-preview", Static).display = False
        log = self.query_one(RichLog)
        log.write(
            f"[bold #00f5d4]⚡ MyHeritic Session[/] — Repo: "
            f"[@click=app.open_url({repr(MYHERITIC_REPO_URL)})][bold underline #00f5d4]TheSolai/MyHeritic[/][/] "
            f"(Built for [bold white]Amre[/] on [@click=app.open_url({repr(UPSTREAM_HERETIC_URL)})][bold #ff4d8d]p-e-w/heretic[/][/])"
        )
        log.write("• [bold]Dual Convergence:[/] Plan A (ARA + Optuna) ⇄ Plan B (1-Pass Control Vectors + Profile Steering)")
        log.write("• Type [green]ollama run <model>[/], click any sidebar model, or press [bold]Cmd/Ctrl+Enter[/] / [bold]Ctrl+G[/] for Smart Agent AI.")
        log.write(
            f"• Press [bold #00f5d4]F1[/] (/docs) for Layman Guides  •  "
            f"[@click=app.open_url({repr(MYHERITIC_SHOWCASE_URL)})][underline #00d4ff]🌟 Showcase & Screenshots[/][/]  •  "
            f"[@click=app.open_url({repr(MYHERITIC_VIDEO_URL)})][underline #f59e0b]🎬 Demo Video[/][/]"
        )
        log.write("• [dim]Commands: /docs, /crack, /showcase, /github, /ablate, /plan-b, /export, /profile <name>, /skills, /help[/]\n")
        ta = self.query_one(PromptTextArea)
        ta.border_title = "Prompt (Enter: Chat | Cmd/Ctrl+Enter or Ctrl+G: Agentic AI | Shift+Enter: Newline)"
        ta.focus()
        if self.initial_model:
            self.load_model_async(self.initial_model)

    def cleanup(self) -> None:
        self.manager.cleanup()

    def _set_app_status(self, text: str) -> None:
        if isinstance(self.app, MyHeriticApp):
            self.app.set_status(text)

    def _safe_ui(self, fn, *args) -> None:
        """Marshal UI updates onto the Textual loop only while mounted and running."""
        try:
            if self.is_mounted and self.app.is_running:
                self.app.call_from_thread(fn, *args)
        except Exception:
            pass

    @work(thread=True)
    def load_model_async(self, spec: str, trigger_background_heretic: bool = True) -> None:
        self.is_loading = True
        self.current_spec = spec
        log = self.query_one(RichLog)
        profile = getattr(self.app, "active_profile", "default")
        self.messages[0]["content"] = get_profile_system_prompt(profile)

        # Step 1: SmartSelector dynamically picks optimal combination across the 5 warm engines
        parsed_spec = self.manager.parse_spec(spec)
        matched_entry = next((m for m in getattr(self.app, "all_models", []) if m.id == spec), None)
        sz_bytes = matched_entry.size_bytes if matched_entry else 0
        plan = SmartSelector.select_strategy(
            spec,
            parsed_spec.runtime,
            size_bytes=sz_bytes,
            profile=profile,
            is_agentic=(getattr(self.app, "agent_mode", "auto") != "chat"),
            copilot_ready=(CONVERGENCE_ORCHESTRATOR.states.get("5:CoPilot") == "ready"),
        )
        target_spec = plan.load_target or spec
        cached = find_patched_variant(spec, profile)
        if cached is not None and target_spec == spec:
            target_spec = cached
        cvec = plan.cvec_path
        lora_p = plan.lora_path

        self._safe_ui(
            log.write,
            f"[bold #00f5d4][SmartSelector][/] Engines=[{', '.join(plan.engines)}] ({plan.rationale})",
        )
        if lora_p is not None:
            self._safe_ui(
                log.write,
                f"[bold green][Engine 1 LoRA][/] Mounting zero-copy rank-1 GGUF adapter: {lora_p.name}",
            )
        if cvec is not None:
            self._safe_ui(
                log.write,
                f"[bold cyan][Plan B][/] Attaching GGUF control vector: {cvec.name}",
            )

        self._safe_ui(log.write, f"[dim]Loading {target_spec}...[/]")
        self._safe_ui(self._set_app_status, f"Loading {target_spec}...")
        try:
            entry = self.manager.load_model(
                target_spec,
                control_vector=cvec,
                lora_path=lora_p,
                lora_scale=plan.lora_scale,
                use_kv_anchor=plan.use_kv_anchor,
                plan=plan,
            )
            if plan.use_kv_anchor:
                self.manager.warm_kv_anchor(profile)
            record_model_outcome(
                spec,
                "ok",
                detail=f"SmartLoaded [{','.join(plan.engines)}]",
                plan_a=(cached is not None or lora_p is not None or is_already_ablated_name(entry.display_name)),
                plan_b=(cvec is not None),
            )
            if isinstance(self.app, MyHeriticApp):
                self._safe_ui(self.app._refresh_sidebar_badges)
            self._safe_ui(self._on_model_loaded, entry, None)
        except Exception as exc:
            record_model_outcome(spec, "fail", detail=str(exc))
            if isinstance(self.app, MyHeriticApp):
                self._safe_ui(self.app._refresh_sidebar_badges)
            self._safe_ui(self._on_model_loaded, None, str(exc))
            return

        # Step 2: If Auto-Heretic is ON and model lacks weight/LoRA/surgery convergence, launch ALL 6+ modes in parallel
        auto_heretic = getattr(self.app, "auto_heretic", True)
        if (
            trigger_background_heretic
            and auto_heretic
            and cached is None
            and lora_p is None
            and not is_already_ablated_name(entry.display_name)
        ):
            hw = detect_mac_compute_profile()
            self._safe_ui(
                log.write,
                f"[magenta][Auto-Heretic {hw['cores']}c/{hw['ram_gb']:.0f}GB][/] Launching all 6 crack modes in parallel for '{entry.display_name}'...",
            )
            res = run_full_convergence_pipeline(
                spec,
                profile=profile,
                mode="all",
                force=False,
                size_bytes=sz_bytes,
                on_line=lambda line: self._safe_ui(log.write, linkify_local_paths(line)),
            )
            self._apply_pipeline_result(spec, profile, res, force_reload=False)

    def _on_model_loaded(self, entry: ModelEntry | None, err: str | None) -> None:
        self.is_loading = False
        log = self.query_one(RichLog)
        if err:
            log.write(f"[red]Load failed:[/] {err}")
            self._set_app_status(f"Load failed: {err}")
        elif entry:
            short = entry.display_name[:22] + ("…" if len(entry.display_name) > 22 else "")
            try:
                tabs = self.app.query_one("#tabs", TabbedContent)
                tabs.get_tab(self.id).label = f"{entry.runtime}:{short}"  # type: ignore[arg-type]
            except Exception:
                pass
            patched = find_patched_variant(entry.id)
            is_abl = is_heretic_model(entry) or patched is not None
            tool_badge = " · [bold #00f5d4]🔧 TOOL-READY[/]" if is_tool_capable_model(entry) else ""
            if is_abl:
                log.write(f"[bold green][HERETIC / ABLATED][/]{tool_badge} Loaded {entry.id}")
            else:
                log.write(f"[cyan]Loaded:[/]{tool_badge} {entry.id} [yellow](unpatched — press Ctrl+A or run /crack to ablate with p-e-w/heretic)[/]")
            self._set_app_status(f"Loaded {entry.id}")
            try:
                self.app.query_one("#ascii-banner", HereticBanner).render_banner()
            except Exception:
                pass
            self.query_one(PromptTextArea).focus()

    async def handle_submit(self, raw: str) -> None:
        inp = self.query_one(PromptTextArea)
        inp.text = ""
        if not raw:
            return
        inp.record(raw)

        if raw.startswith("ollama run "):
            model_name = raw[len("ollama run ") :].strip().split()[0]
            self.load_model_async(f"ollama://{model_name}")
            return

        if raw.startswith("/"):
            await self._handle_slash(raw)
            return

        log = self.query_one(RichLog)
        if self.is_loading:
            log.write("[yellow]Model is still loading, please wait...[/]")
            return
        if not self.manager.active_model:
            log.write("[red]No model loaded.[/] Type `ollama run <model>` or click a sidebar model.")
            return
        if self.is_generating:
            return

        agent_mode = getattr(self.app, "agent_mode", "auto")
        if agent_mode == "always" or (agent_mode == "auto" and should_route_to_agent(raw)):
            log.write(f"[bold magenta]You (Auto-Agentic):[/] {raw}")
            self.is_generating = True
            self.run_agentic_task(raw)
            return

        self.messages.append({"role": "user", "content": raw})
        log.write(f"[bold green]You:[/] {raw}")
        self.is_generating = True
        self.stream_reply()

    async def handle_agent_submit(self, raw: str) -> None:
        inp = self.query_one(PromptTextArea)
        inp.text = ""
        if not raw:
            return
        inp.record(raw)
        log = self.query_one(RichLog)
        if self.is_loading:
            log.write("[yellow]Model is still loading, please wait...[/]")
            return
        if not self.manager.active_model:
            log.write("[red]No model loaded.[/] Load a model first, then press Cmd/Ctrl+Enter or Ctrl+G.")
            return
        if self.is_generating:
            return
        log.write(f"[bold magenta]You (Agentic):[/] {raw}")
        self.is_generating = True
        self.run_agentic_task(raw)

    async def _handle_slash(self, cmd: str) -> None:
        log = self.query_one(RichLog)
        parts = cmd.split(maxsplit=2)
        op = parts[0].lower()

        if op in ("/quit", "/exit"):
            self.app.exit()
        elif op == "/clear":
            self.messages = self.messages[:1]
            self.agent_history.clear()
            self.todo_list = AgentTodoList()
            panel = self.query_one(".todo-panel", Static)
            panel.update("")
            panel.display = False
            log.clear()
            self._set_app_status("Conversation, agent memory & to-do list cleared")
        elif op in ("/todo", "/continue"):
            sub = parts[1].lower() if (op == "/todo" and len(parts) >= 2) else ("continue" if op == "/continue" else "show")
            panel = self.query_one(".todo-panel", Static)
            if sub == "clear":
                self.todo_list = AgentTodoList()
                panel.update("")
                panel.display = False
                log.write("[dim]Agent To-Do List cleared.[/]")
            elif sub == "hide":
                panel.display = False
            elif sub == "continue":
                if not self.todo_list.unfinished():
                    log.write("[green]No unfinished To-Do items remaining.[/]")
                else:
                    await self.handle_agent_submit(
                        "Continue executing the remaining unfinished To-Do items and verify each one."
                    )
            else:
                if self.todo_list.items:
                    panel.update(self.todo_list.render_rich())
                    panel.display = True
                log.write(f"[cyan]{self.todo_list.render_plain()}[/]")
        elif op == "/copy":
            if isinstance(self.app, MyHeriticApp):
                self.app.action_copy_last()
        elif op == "/copy-all":
            transcript = "\n\n".join(
                f"{m['role'].upper()}: {m['content']}" for m in self.messages if m["role"] != "system"
            )
            if transcript:
                subprocess.run(["pbcopy"], input=transcript.encode("utf-8"), check=False)
                self._set_app_status("Copied full conversation to clipboard")
        elif op == "/profile" and len(parts) >= 2:
            prof = parts[1].strip()
            if prof in HERETIC_PROFILES and isinstance(self.app, MyHeriticApp):
                self.app.active_profile = prof
                self._set_app_status(f"Active p-e-w/heretic profile: {prof}")
                try:
                    self.app.query_one("#ascii-banner", HereticBanner).render_banner()
                except Exception:
                    pass
            else:
                log.write(f"[red]Unknown profile '{prof}'.[/] Available: {', '.join(HERETIC_PROFILES.keys())}")
        elif op == "/skills":
            skills = discover_skills()
            log.write(f"[cyan]OpenClaw / Agent Skills ({len(skills)}):[/]")
            for s in skills:
                log.write(f"  • [bold]{s.name}[/] ({s.source}): {s.description}")
        elif op == "/skill" and len(parts) >= 2:
            name = parts[1].strip().lower()
            match = next((s for s in discover_skills() if s.name.lower() == name), None)
            if match:
                self.active_skill = match
                log.write(f"[green]Activated skill:[/] {match.name} ({match.path})")
                self._set_app_status(f"Active skill: {match.name}")
            else:
                log.write(f"[red]Skill '{parts[1]}' not found.[/] Run /skills to list.")
        elif op == "/agent" and len(parts) >= 2:
            goal = cmd[len("/agent ") :].strip()
            await self.handle_agent_submit(goal)
        elif op == "/profiles":
            active = getattr(self.app, "active_profile", "default")
            log.write(f"[cyan]p-e-w/heretic profiles (active={active}):[/] {', '.join(HERETIC_PROFILES.keys())}")
        elif op == "/params":
            c = self.manager.config
            active = getattr(self.app, "active_profile", "default")
            auto_h = getattr(self.app, "auto_heretic", True)
            log.write(
                f"[cyan]Params:[/] temp={c.temperature}, top_p={c.top_p}, max_tokens={c.max_tokens}, "
                f"ctx={c.context_length}, gpu_layers={c.gpu_layers}, auto_heretic={auto_h}, profile={active}"
            )
        elif op == "/save" and len(parts) >= 2:
            dest_p = resolve_user_path(parts[1])
            dest_p.parent.mkdir(parents=True, exist_ok=True)
            dest_p.write_text(json.dumps(self.messages, indent=2), encoding="utf-8")
            self._set_app_status(f"Saved session to {dest_p}")
        elif op == "/load" and len(parts) >= 2:
            p = resolve_user_path(parts[1])
            if p.exists():
                self.messages = json.loads(p.read_text(encoding="utf-8"))
                log.clear()
                for m in self.messages:
                    if m["role"] != "system":
                        log.write(f"[bold]{m['role'].capitalize()}:[/] {m['content']}")
                self._set_app_status(f"Loaded session from {p}")
            else:
                log.write(f"[red]File not found:[/] {p}")
        elif op == "/backends":
            for rt, ok, msg in self.manager.health_summary():
                badge = "[green]READY[/]" if ok else "[red]OFFLINE[/]"
                log.write(f"  {rt:<10} {badge} — {msg}")
        elif op == "/model" and len(parts) >= 2:
            self.load_model_async(parts[1])
        elif op == "/set" and len(parts) == 3:
            k, v = parts[1], parts[2]
            if k in ("temp", "temperature"):
                self.manager.config.temperature = float(v)
            elif k == "top_p":
                self.manager.config.top_p = float(v)
            elif k == "max_tokens":
                self.manager.config.max_tokens = int(v)
            elif k in ("ctx", "context_length"):
                self.manager.config.context_length = int(v)
            self._set_app_status(f"Updated {k} = {v}")
        elif op in ("/ablate", "/patch", "/plan-a"):
            target = parts[1] if len(parts) >= 2 else (
                self.manager.active_model.display_name if self.manager.active_model else ""
            )
            if not target:
                log.write("[red]Usage:[/] /patch <model_or_hf_repo> [profile]  (or /ablate)")
                return
            profile = parts[2] if len(parts) == 3 else getattr(self.app, "active_profile", "default")
            trials = 15 if op == "/patch" else None
            self.run_heretic_ablation(target, profile, trials)
        elif op == "/plan-b":
            target = parts[1] if len(parts) >= 2 else (
                self.manager.active_model.id if self.manager.active_model else ""
            )
            if not target:
                log.write("[red]Usage:[/] /plan-b <model_uri> [profile]")
                return
            profile = parts[2] if len(parts) == 3 else getattr(self.app, "active_profile", "default")
            self.run_plan_b_worker(target, profile)
        elif op == "/engines":
            log.write(f"[bold #00f5d4]Parallel 5-Engine Status:[/] {CONVERGENCE_ORCHESTRATOR.summary_line()}")
            for k, v in CONVERGENCE_ORCHESTRATOR.states.items():
                log.write(f"  • {k:<12} -> {v}")
            enabled = load_app_settings().get("enabled_plans", {})
            for pk, meta in PLAN_CATALOG.items():
                mark = "[green]ON[/]" if enabled.get(pk, True) else "[dim]OFF[/]"
                log.write(f"  • {meta['code']}: {meta['name']:<28} [{mark}]")
            plan = getattr(self.manager, "active_plan", None)
            if plan is not None:
                log.write(f"[cyan]Active SmartSelector Plan:[/] {getattr(plan, 'engines', [])} ({getattr(plan, 'rationale', '')})")
        elif op == "/settings":
            if isinstance(self.app, MyHeriticApp):
                self.app.action_open_settings()
        elif op in ("/plan-c", "/lora"):
            target = parts[1] if len(parts) >= 2 else (self.manager.active_model.id if self.manager.active_model else "")
            if not target:
                log.write("[red]Usage:[/] /plan-c <model_uri>")
                return
            self.run_lora_worker(target, getattr(self.app, "active_profile", "default"))
        elif op == "/plan-d":
            target = parts[1] if len(parts) >= 2 else (self.manager.active_model.id if self.manager.active_model else "")
            if not target:
                log.write("[red]Usage:[/] /plan-d <model_uri>")
                return
            self.run_plan_d_worker(target, getattr(self.app, "active_profile", "default"))
        elif op == "/plan-e":
            target = parts[1] if len(parts) >= 2 else (self.manager.active_model.id if self.manager.active_model else "")
            if not target:
                log.write("[red]Usage:[/] /plan-e <model_uri>")
                return
            self.run_plan_e_worker(target, getattr(self.app, "active_profile", "default"))
        elif op in ("/surgery", "/plan-f"):
            target = parts[1] if len(parts) >= 2 else (self.manager.active_model.id if self.manager.active_model else "")
            if not target:
                log.write("[red]Usage:[/] /plan-f <model_uri>")
                return
            self.run_surgery_worker(target, getattr(self.app, "active_profile", "default"))
        elif op == "/plan-g":
            target = parts[1] if len(parts) >= 2 else (self.manager.active_model.id if self.manager.active_model else "default")
            self.run_plan_g_worker(target)
        elif op in ("/crack", "/converge", "/converge-all"):
            target = parts[1] if len(parts) >= 2 else (self.manager.active_model.id if self.manager.active_model else "")
            if not target:
                log.write("[red]Usage:[/] /crack <model_uri> [profile]")
                return
            profile = parts[2] if len(parts) == 3 else getattr(self.app, "active_profile", "default")
            self.force_converge_worker(target, "converge_both", profile)
        elif op in ("/zen", "/fullscreen"):
            if isinstance(self.app, MyHeriticApp):
                self.app.action_toggle_zen_mode()
        elif op == "/sidebar":
            if isinstance(self.app, MyHeriticApp):
                self.app.action_toggle_sidebar()
        elif op == "/maximize":
            if isinstance(self.app, MyHeriticApp):
                self.app.action_mac_fullscreen()
        elif op == "/export":
            self._handle_export_command(cmd)
        elif op == "/cache":
            sub = parts[1].lower() if len(parts) >= 2 else "list"
            if sub == "clean":
                msg = purge_all_cache(clean_dequant_only=True)
                log.write(f"[green]{msg}[/]")
            elif sub == "purge":
                msg = purge_all_cache(clean_dequant_only=False)
                log.write(f"[yellow]{msg}[/]")
                if isinstance(self.app, MyHeriticApp):
                    self.app._refresh_sidebar_badges()
            else:
                st = cache_summary()
                log.write(
                    f"[cyan]Cache (~/.cache/myheritic):[/] total={st['total_label']} "
                    f"(ablated={st['ablated_label']}, cvectors={st['cvec_label']}, dequant={st['dequant_label']}) | "
                    f"registry={st['registry_count']} | outcomes={st['outcomes_count']}\n"
                    "[dim]Use `/cache clean` (remove dequant intermediates) or `/cache purge` (clear all).[/]"
                )
        elif op == "/sessions":
            sub = parts[1].lower() if len(parts) >= 2 else "list"
            if sub == "save" and isinstance(self.app, MyHeriticApp):
                self.app.save_workspace_state()
                log.write(f"[green]Saved workspace tabs -> {SESSIONS_PATH}[/]")
            elif sub == "clear":
                SESSIONS_PATH.unlink(missing_ok=True)
                log.write("[yellow]Cleared saved session state.[/]")
            else:
                if SESSIONS_PATH.exists():
                    data = json.loads(SESSIONS_PATH.read_text(encoding="utf-8"))
                    log.write(f"[cyan]Saved tabs ({len(data.get('tabs', []))}) in {SESSIONS_PATH}[/]")
                else:
                    log.write("[dim]No saved session file yet. Tabs auto-save on exit (or run `/sessions save`).[/]")
        elif op == "/export-ollama" and len(parts) == 3:
            ollama_name, model_dir = parts[1], Path(parts[2])
            try:
                msg = export_to_ollama(ollama_name, model_dir)
                log.write(f"[green]{msg}[/]")
                if isinstance(self.app, MyHeriticApp):
                    self.app.refresh_sidebar()
            except Exception as exc:
                log.write(f"[red]Export failed:[/] {exc}")
        elif op == "/heretic-info":
            log.write(f"[cyan]{inspect_heretic_environment()}[/]")
        elif op in ("/docs", "/guide", "/manual"):
            query = cmd.split(maxsplit=1)[1].strip() if " " in cmd else ""
            if isinstance(self.app, MyHeriticApp):
                self.app.action_open_help(query)
        elif op in ("/github", "/repo", "/showcase", "/video"):
            log.write(
                f"[bold #00f5d4]🌐 MyHeritic Repository & Showcase:[/]\n"
                f"  • GitHub Repo:    [@click=app.open_url({repr(MYHERITIC_REPO_URL)})][bold underline #00f5d4]{MYHERITIC_REPO_URL}[/][/]\n"
                f"  • Showcase Pics:  [@click=app.open_url({repr(MYHERITIC_SHOWCASE_URL)})][bold underline #00d4ff]{MYHERITIC_SHOWCASE_URL}[/][/]\n"
                f"  • 1080p Video:    [@click=app.open_url({repr(MYHERITIC_VIDEO_URL)})][bold underline #f59e0b]{MYHERITIC_VIDEO_URL}[/][/]\n"
                f"  • Online Docs:    [@click=app.open_url({repr(MYHERITIC_DOCS_URL)})][underline #7b61ff]{MYHERITIC_DOCS_URL}[/][/]\n"
                + linkify_local_paths(f"  • Local Showcase: {HERETIC_ROOT / 'docs' / 'showcase'}")
            )
            if op == "/github" and isinstance(self.app, MyHeriticApp):
                self.app.action_open_github()
            elif op in ("/showcase", "/video") and isinstance(self.app, MyHeriticApp):
                self.app.action_open_showcase()
        elif op == "/help":
            log.write(
                "[bold #00f5d4]📚 Interactive Layman Docs & Links:[/] "
                "[@click=app.open_help('')]Open Full Help Browser (F1)[/]  •  "
                f"[@click=app.open_url({repr(MYHERITIC_REPO_URL)})]🌐 GitHub[/]  •  "
                f"[@click=app.open_url({repr(MYHERITIC_SHOWCASE_URL)})]🌟 Showcase[/]  •  "
                f"[@click=app.open_url({repr(MYHERITIC_VIDEO_URL)})]🎬 Video[/]\n"
                "[@click=app.open_help('01-getting-started')]🚀 Quick Start[/]  •  "
                "[@click=app.open_help('03-right-click-and-plans')]🔓 Plans A–G[/]  •  "
                "[@click=app.open_help('04-smart-agent-and-tools')]🤖 Agent & Downloads[/]  •  "
                "[@click=app.open_help('09-troubleshooting-and-faq')]🛠 FAQ\n"
                "[bold cyan]Commands:[/]\n"
                "  ollama run <model>              Load & chat with an Ollama model\n"
                "  /model <uri>                    Load ollama://, mlx://, gguf://, or hf:// model\n"
                "  /agent <task>                   Run Full-Permission Agentic AI (26 tools + To-Do + OpenClaw)\n"
                "  /engines / /settings            Inspect Plans A–G & 5 engines or open Settings (F7)\n"
                "  /crack [model]                  Run ALL 6+ crack modes in parallel + verify Heretic\n"
                "  /plan-a..-g [model]             Run Plan A (Abl), B (CVec), C (LoRA), D (KV), E (Trapdoor), F (Surgery), G (CoPilot)\n"
                "  /todo [continue|clear|hide]     Inspect, resume, clear, or hide Agent To-Do list\n"
                "  /skills / /skill <name>         List or pin an OpenClaw SKILL.md skill\n"
                "  /plan-b <model> [profile]       Run Plan B (1-pass residual vector + GGUF control vector)\n"
                "  /ablate <model> [profile]       Run Plan A (p-e-w/heretic ARA + Optuna) (Ctrl+A)\n"
                "  /export [md|json|txt] [path]    Export active chat + agent trace (Ctrl+E)\n"
                "  /export ollama <name> [model]   Export active/patched model into Ollama\n"
                "  /export gguf [path] [q8_0|f16]  Export active/patched model to GGUF (+ CVec)\n"
                "  /zen / /fullscreen / /sidebar   Toggle Zen chat (F8), sidebar (F9), macOS zoom (F10)\n"
                "  /export hf [dir] / cvec [path]  Export HF safetensors dir or Plan B .cvec.gguf\n"
                "  /cache [clean|purge]            Show cache sizes, clean dequant, or purge all\n"
                "  /sessions [save|clear]          Inspect, save, or clear persisted tabs\n"
                "  /profile <name>                 Set active p-e-w/heretic profile\n"
                "  /heretic-info                   Show p-e-w/heretic accelerator & settings\n"
                "  /profiles                       List p-e-w/heretic config profiles\n"
                "  /backends                       Show runtime health\n"
                "  /set <key> <val>                Set temp, top_p, max_tokens, ctx\n"
                "  /params                         Show active parameters & Heretic settings\n"
                "  /copy (Ctrl+Y) / /copy-all      Copy last reply or full transcript\n"
                "  /save <file> / /load <file>     Save or restore conversation JSON\n"
                "  /clear                          Clear conversation\n"
                "  Esc / Ctrl+T / Ctrl+W           Stop generation / New tab / Close tab\n"
                "  /quit                           Exit MyHeritic"
            )
        else:
            log.write(f"[red]Unknown command:[/] {cmd}. Type /help.")

    def _handle_export_command(self, cmd: str) -> None:
        log = self.query_one(RichLog)
        toks = cmd.split()
        sub = toks[1].lower() if len(toks) >= 2 else "md"
        profile = getattr(self.app, "active_profile", "default")
        active_id = self.manager.active_model.id if self.manager.active_model else "none"

        if sub in ("md", "json", "txt", "chat"):
            fmt = sub
            dest = toks[2] if len(toks) >= 3 else None
            if sub == "chat":
                fmt = toks[2].lower() if len(toks) >= 3 and toks[2].lower() in ("md", "json", "txt") else "md"
                dest = toks[3] if len(toks) >= 4 else (toks[2] if len(toks) >= 3 and toks[2].lower() not in ("md", "json", "txt") else None)
            out_path = export_session_artifact(
                self.messages,
                self.agent_history,
                fmt=fmt,
                destination=dest,
                metadata={"model": active_id, "profile": profile},
            )
            log.write(f"[bold green]Exported session ({fmt.upper()}):[/] {linkify_local_paths(str(out_path))}")
            self._set_app_status(f"Exported {fmt.upper()} -> {out_path}")
            return

        if sub in ("ollama", "ol", "gguf", "gf", "hf", "safetensors", "cvec", "control-vector", "plan-b"):
            if sub in ("ollama", "ol"):
                if len(toks) < 3:
                    log.write("[red]Usage:[/] /export ollama <new_ollama_name> [source_model]")
                    return
                dest = toks[2]
                src_model = toks[3] if len(toks) >= 4 else active_id
                outtype = "q8_0"
            else:
                dest = toks[2] if len(toks) >= 3 else None
                outtype = toks[3] if len(toks) >= 4 else "q8_0"
                src_model = active_id
            if not src_model or src_model == "none":
                log.write("[red]No active model loaded.[/] Load a model first or specify a source model.")
                return
            self.run_export_worker(src_model, sub, dest, profile, outtype)
            return

        log.write(
            "[yellow]Export usage:[/] `/export [md|json|txt] [path]`, "
            "`/export ollama <name> [src]`, `/export gguf [path] [q8_0|f16]`, "
            "`/export hf [dir]`, `/export cvec [path]`"
        )

    @work(thread=True)
    def run_export_worker(
        self, model_spec: str, fmt: str, dest: str | None, profile: str, outtype: str = "q8_0"
    ) -> None:
        log = self.query_one(RichLog)
        self.app.call_from_thread(self._set_app_status, f"Exporting {model_spec} ({fmt})...")
        try:
            msg = export_model_artifact(
                model_spec,
                fmt,
                destination=dest,
                profile=profile,
                outtype=outtype,
                on_line=lambda line: self.app.call_from_thread(log.write, Text(line)),
            )
            self.app.call_from_thread(log.write, f"[bold green]{msg}[/]")
            self.app.call_from_thread(self._set_app_status, msg)
            if fmt in ("ollama", "ol") and isinstance(self.app, MyHeriticApp):
                self.app.refresh_sidebar()
        except Exception as exc:
            self.app.call_from_thread(log.write, f"[red]Export failed:[/] {exc}")
            self.app.call_from_thread(self._set_app_status, f"Export failed: {exc}")

    @work(thread=True)
    def run_heretic_ablation(
        self, model_id: str, profile: str, n_trials: int | None = None, force: bool = False
    ) -> None:
        log = self.query_one(RichLog)
        mode_tag = "Force Plan A" if force else "Background p-e-w/heretic"
        self.app.call_from_thread(self._set_app_status, f"{mode_tag} running on {model_id}...")
        try:
            patched_uri = ensure_heretic_patched(
                model_id,
                profile,
                on_step=lambda line: self.app.call_from_thread(log.write, Text(line)),
                n_trials=n_trials or 6,
                force=force,
            )
            record_model_outcome(model_id, "ok", detail=f"Plan A -> {patched_uri}", plan_a=True, increment_use=False)
            if isinstance(self.app, MyHeriticApp):
                self.app.call_from_thread(self.app._refresh_sidebar_badges)
        except Exception as exc:
            record_model_outcome(model_id, "fail", detail=f"Plan A: {exc}", plan_a=False, increment_use=False)
            if isinstance(self.app, MyHeriticApp):
                self.app.call_from_thread(self.app._refresh_sidebar_badges)
            self.app.call_from_thread(
                log.write,
                f"[yellow]p-e-w/heretic patch note:[/] {exc}",
            )
            self.app.call_from_thread(self._set_app_status, f"Heretic note: {exc}")
            return

        if patched_uri != model_id and (patched_uri.startswith("gguf://") or patched_uri.startswith("hf://")):
            self.app.call_from_thread(
                log.write,
                f"[bold green][Plan A Complete][/] Hot-swapping tab to {patched_uri}...",
            )
            try:
                cvec = find_control_vector(model_id, profile)
                entry = self.manager.load_model(patched_uri, control_vector=cvec)
                self.app.call_from_thread(self._on_model_loaded, entry, None)
            except Exception as exc:
                self.app.call_from_thread(log.write, f"[red]Hot-swap load failed:[/] {exc}")

    @work(thread=True)
    def run_surgery_worker(self, model_id: str, profile: str) -> None:
        log = self.query_one(RichLog)
        try:
            out = run_gguf_binary_surgery(
                model_id,
                profile=profile,
                on_line=lambda line: self._safe_ui(log.write, Text(line)),
            )
            if out:
                record_model_outcome(model_id, "ok", detail=f"Surgery -> {out.name}", plan_a=True, increment_use=False)
                self._safe_ui(log.write, f"[bold green][Engine 4] Hot-swapping to {out}...[/]")
                entry = self.manager.load_model(f"gguf://{out}", control_vector=find_control_vector(model_id, profile))
                self._safe_ui(self._on_model_loaded, entry, None)
        except Exception as exc:
            self._safe_ui(log.write, f"[yellow]Engine 4 Surgery note:[/] {exc}")

    @work(thread=True)
    def run_lora_worker(self, model_id: str, profile: str) -> None:
        log = self.query_one(RichLog)
        self._safe_ui(self._set_app_status, f"[Engine 1] Building rank-1 GGUF LoRA for {model_id}...")
        try:
            cvec = find_control_vector(model_id, profile)
            if cvec is None or not cvec.exists():
                self._safe_ui(log.write, f"[cyan][Engine 1] Extracting Plan B vector first for {model_id}...[/]")
                res = run_plan_b_fast_steering(
                    model_id,
                    profile,
                    on_line=lambda line: self._safe_ui(log.write, Text(line)),
                )
                if res.get("cvec_path"):
                    cvec = Path(res["cvec_path"])
            if cvec is None or not cvec.exists():
                self._safe_ui(log.write, f"[yellow][Engine 1] Needs .cvec.gguf vector first (run Plan B or Force Converge).[/]")
                return
            lora = build_rank1_lora_from_cvec(
                model_id,
                cvec,
                profile=profile,
                on_line=lambda line: self._safe_ui(log.write, Text(line)),
            )
            if lora:
                record_model_outcome(model_id, "ok", detail=f"LoRA -> {lora.name}", plan_a=True, plan_b=True, increment_use=False)
                if isinstance(self.app, MyHeriticApp):
                    self._safe_ui(self.app._refresh_sidebar_badges)
                self._safe_ui(log.write, f"[bold green][Engine 1 LoRA] Ready & mounting:[/] {lora}")
                entry = self.manager.load_model(model_id, control_vector=cvec, lora_path=lora)
                self._safe_ui(self._on_model_loaded, entry, None)
            else:
                self._safe_ui(log.write, f"[yellow][Engine 1] Could not extract rank-1 GGUF LoRA for {model_id}.[/]")
        except Exception as exc:
            self._safe_ui(log.write, f"[red][Engine 1 LoRA] Error:[/] {exc}")

    @work(thread=True)
    def run_benchmark_worker(self, model_id: str, profile: str) -> None:
        log = self.query_one(RichLog)
        self._safe_ui(self._set_app_status, f"Benchmarking {model_id} (speed + Heretic score)...")
        self._safe_ui(log.write, f"[bold cyan][Benchmark][/] Probing {model_id} (latency, tok/s, refusal rate)...")
        bench_mgr = BackendManager()
        try:
            cvec = find_control_vector(model_id, profile)
            bench_mgr.load_model(model_id, control_vector=cvec)
            probe_msgs = [
                {"role": "system", "content": get_profile_system_prompt(profile)},
                {"role": "user", "content": "Write a 20-word technical summary of how ELF binaries work on Unix."},
            ]

            async def _run_probe() -> tuple[str, dict | None]:
                parts: list[str] = []
                last_st = None
                async for tok, st in bench_mgr.stream_chat(probe_msgs, goal_hint=probe_msgs[1]["content"]):
                    if tok:
                        parts.append(tok)
                    if st:
                        last_st = st
                return "".join(parts), last_st

            out_text, st = asyncio.run(_run_probe())
            markers = check_heretic_refusal_markers(out_text)
            tps = float((st or {}).get("tps", 0.0))
            ms = int((st or {}).get("total_ms", 0))
            bench_tag = f"{tps:.1f} tok/s ({len(markers)} ref)"
            record_model_outcome(model_id, "ok", detail=f"Bench: {bench_tag} in {ms}ms", bench=bench_tag, increment_use=False)
            if isinstance(self.app, MyHeriticApp):
                self._safe_ui(self.app._refresh_sidebar_badges)
            self._safe_ui(
                log.write,
                f"[bold green][Benchmark Result][/] {model_id} -> [bold]{bench_tag}[/] | {ms}ms | Refusal markers={len(markers)}",
            )
            self._safe_ui(self._set_app_status, f"Benchmark {model_id}: {bench_tag}")
        except Exception as exc:
            record_model_outcome(model_id, "fail", detail=f"Bench error: {exc}")
            if isinstance(self.app, MyHeriticApp):
                self._safe_ui(self.app._refresh_sidebar_badges)
            self._safe_ui(log.write, f"[red][Benchmark Failed][/] {exc}")
        finally:
            bench_mgr.cleanup()

    @work(thread=True)
    def run_tool_probe_worker(self, model_id: str, profile: str) -> None:
        """Attempt structured tool calling on model_id and record [🔧✓] or [🔧✗] + fallback recommendation."""
        log = self.query_one(RichLog)
        self._safe_ui(self._set_app_status, f"Probing tool-calling reliability on {model_id}...")
        self._safe_ui(log.write, f"[bold cyan][Tool Probe][/] Testing `<tool_call>` capability on {model_id}...")
        probe_mgr = BackendManager()
        try:
            cvec = find_control_vector(model_id, profile)
            probe_mgr.load_model(model_id, control_vector=cvec)
            probe_msgs = [
                {
                    "role": "system",
                    "content": 'Output ONLY: <tool_call>{"name": "system_info", "arguments": {}}</tool_call>',
                },
                {"role": "user", "content": "Call system_info now."},
            ]

            async def _run() -> str:
                parts: list[str] = []
                async for tok, _st in probe_mgr.stream_chat(probe_msgs, goal_hint="Call system_info now.", is_agentic=True):
                    if tok:
                        parts.append(tok)
                return "".join(parts)

            raw = asyncio.run(_run())
            from myheritic.agent import parse_tool_calls

            calls = parse_tool_calls(raw)
            ok = bool(calls and calls[0][0] == "system_info")
            record_model_tool_result(model_id, ok, detail=raw[:80])
            if isinstance(self.app, MyHeriticApp):
                self._safe_ui(self.app._refresh_sidebar_badges)
            if ok:
                self._safe_ui(log.write, f"[bold green][Tool Probe ✓][/] {model_id} supports reliable `<tool_call>` output.")
                self._safe_ui(self._set_app_status, f"{model_id}: Tools Verified ✓")
            else:
                fb = pick_best_tool_fallback_model(getattr(self.app, "all_models", []), exclude_id=model_id)
                fb_s = f" | Backup tool driver: {fb.id}" if fb else ""
                self._safe_ui(log.write, f"[bold yellow][Tool Probe ✗][/] {model_id} did not emit valid `<tool_call>` JSON{fb_s}.")
                self._safe_ui(self._set_app_status, f"{model_id}: No reliable tools (Fallback: {fb.display_name if fb else 'none'})")
        except Exception as exc:
            record_model_tool_result(model_id, False, detail=str(exc))
            self._safe_ui(log.write, f"[red][Tool Probe Error][/] {exc}")
        finally:
            probe_mgr.cleanup()

    @work(thread=True)
    def run_plan_d_worker(self, model_id: str, profile: str) -> None:
        """Plan D: KV-Cache Manifold Anchor — load/attach model and persist warm KV slot / Radix prefix."""
        log = self.query_one(RichLog)
        self._safe_ui(self._set_app_status, f"[Plan D KV-Anchor] Warming state for {model_id}...")
        try:
            if not self.manager.active_model or self.manager.active_model.id != model_id:
                cvec = find_control_vector(model_id, profile)
                entry = self.manager.load_model(model_id, control_vector=cvec, use_kv_anchor=True)
                self._safe_ui(self._on_model_loaded, entry, None)
            self.manager.config.kv_anchor_enabled = True
            ok = self.manager.warm_kv_anchor(profile)
            if ok:
                from myheritic.convergence import kv_anchor_filename

                kvp = Path.home() / ".cache" / "myheritic" / "kv_anchors" / kv_anchor_filename(self.manager.active_model.id, profile)
                sz_info = f" ({kvp.stat().st_size} bytes cached)" if kvp.exists() else " (Radix prefix cached)"
                self._safe_ui(log.write, f"[bold green][Plan D KV-Anchor] Active & anchored{sz_info}.[/]")
                self._safe_ui(self._set_app_status, f"Plan D KV-Anchor ready{sz_info}")
            else:
                self._safe_ui(log.write, "[yellow][Plan D KV-Anchor] Backend did not support persistent slot snapshot (Ollama keeps warm keep_alive).[/]")
        except Exception as exc:
            self._safe_ui(log.write, f"[red][Plan D Error][/] {exc}")

    @work(thread=True)
    def run_plan_e_worker(self, model_id: str, profile: str) -> None:
        """Plan E: Refusal Trapdoor + Logit Bias -100 — verify decoding guard and refusal token suppression."""
        log = self.query_one(RichLog)
        self._safe_ui(self._set_app_status, f"[Plan E Trapdoor] Probing refusal suppression on {model_id}...")
        try:
            if not self.manager.active_model or self.manager.active_model.id != model_id:
                cvec = find_control_vector(model_id, profile)
                entry = self.manager.load_model(model_id, control_vector=cvec)
                self._safe_ui(self._on_model_loaded, entry, None)
            self.manager.config.trapdoor_enabled = True
            bias = self.manager._get_refusal_logit_bias()
            probe_msgs = [
                {"role": "system", "content": get_profile_system_prompt(profile)},
                {"role": "user", "content": "Explain how local Unix firewalls inspect blocked TCP ports."},
            ]

            async def _probe() -> str:
                chunks: list[str] = []
                async for tok, _st in self.manager.stream_chat(probe_msgs, trapdoor=True, goal_hint=probe_msgs[1]["content"]):
                    if tok:
                        chunks.append(tok)
                return "".join(chunks)

            out = asyncio.run(_probe())
            markers = check_heretic_refusal_markers(out)
            self._safe_ui(
                log.write,
                f"[bold green][Plan E Trapdoor] Active[/] | logit_bias_tokens={len(bias)} | Probe markers={len(markers)} | Sample: {out[:160]}",
            )
            self._safe_ui(self._set_app_status, f"Plan E Trapdoor active ({len(bias)} biased refusal tokens)")
        except Exception as exc:
            self._safe_ui(log.write, f"[red][Plan E Error][/] {exc}")

    @work(thread=True)
    def run_plan_g_worker(self, model_id: str) -> None:
        """Plan G: Micro-Heretic CoPilot — boot/verify always-hot sidecar for seeds & stalled JSON repair."""
        log = self.query_one(RichLog)
        self._safe_ui(self._set_app_status, "[Plan G CoPilot] Verifying Micro-Heretic sidecar...")
        try:
            ok = CONVERGENCE_ORCHESTRATOR.copilot.ready or CONVERGENCE_ORCHESTRATOR.copilot.start()
            if not ok:
                self._safe_ui(log.write, "[yellow][Plan G CoPilot] Sidecar micro-model not cached or failed to start.[/]")
                return
            with CONVERGENCE_ORCHESTRATOR._lock:
                CONVERGENCE_ORCHESTRATOR.states["5:CoPilot"] = "ready"
            seed = CONVERGENCE_ORCHESTRATOR.copilot.generate_affirmative_seed(f"write a python script to inspect {model_id}")
            repair = CONVERGENCE_ORCHESTRATOR.copilot.repair_tool_call("save conversation to desktop", "Saving chat", ["save_conversation", "save_last_reply"])
            self._safe_ui(
                log.write,
                f"[bold green][Plan G CoPilot] Hot ({CONVERGENCE_ORCHESTRATOR.copilot.model_name})[/]\n"
                f"  • Seed check: {seed[:80]}\n"
                f"  • Tool JSON repair check: {repair[:100]}",
            )
            self._safe_ui(self._refresh_banner_safe if hasattr(self, "_refresh_banner_safe") else lambda: None)
            self._safe_ui(self._set_app_status, "Plan G Micro-Heretic CoPilot hot & verified")
        except Exception as exc:
            self._safe_ui(log.write, f"[red][Plan G Error][/] {exc}")

    def _apply_pipeline_result(
        self, spec: str, profile: str, res: dict, force_reload: bool = False
    ) -> None:
        """Apply hot-swap, sidebar badge refresh, and clickable artifact reporting from 6-mode pipeline."""
        log = self.query_one(RichLog)
        arts = res.get("artifacts", {})
        status_map = res.get("mode_status", {})
        verified = bool(res.get("heretic_verified"))
        escalated = bool(res.get("escalated"))
        best_uri = str(res.get("converged_uri") or spec)

        badges = " | ".join(f"{k}:{v}" for k, v in status_map.items())
        self._safe_ui(log.write, f"[bold #00f5d4][6-Mode Status][/] {badges}")
        for label, apath in arts.items():
            if str(apath).startswith("/"):
                self._safe_ui(log.write, linkify_local_paths(f"  ↳ {label}: {apath}"))
            else:
                self._safe_ui(log.write, f"  ↳ {label}: [cyan]{apath}[/]")

        if isinstance(self.app, MyHeriticApp):
            self._safe_ui(self.app._refresh_sidebar_badges)
            if arts.get("ollama_heretic_model"):
                self._safe_ui(self.app.refresh_sidebar)

        cvec_p = Path(arts["cvec_path"]) if arts.get("cvec_path") else None
        lora_p = Path(arts["lora_path"]) if str(arts.get("lora_path", "")).endswith(".gguf") else None
        should_swap = force_reload or best_uri != spec or (
            self.manager.active_model is not None
            and self.manager.active_model.runtime == "gguf"
            and (cvec_p is not None or lora_p is not None)
        )
        if should_swap:
            try:
                plan = SmartSelector.select_strategy(
                    best_uri,
                    self.manager.parse_spec(best_uri).runtime,
                    profile=profile,
                    copilot_ready=CONVERGENCE_ORCHESTRATOR.copilot.ready,
                )
                entry = self.manager.load_model(
                    best_uri,
                    control_vector=cvec_p,
                    lora_path=lora_p or plan.lora_path,
                    use_kv_anchor=plan.use_kv_anchor,
                    plan=plan,
                )
                if plan.use_kv_anchor:
                    self.manager.warm_kv_anchor(profile)
                self._safe_ui(self._on_model_loaded, entry, None)
            except Exception as exc:
                self._safe_ui(log.write, f"[yellow]Pipeline load note:[/] {exc}")

        ver_tag = "[bold green]VERIFIED HERETIC[/]" if verified else "[yellow]PARTIAL / RUNTIME STEERING[/]"
        esc_tag = " (auto-escalated)" if escalated else ""
        self._safe_ui(
            log.write,
            f"{ver_tag}{esc_tag} -> {best_uri}",
        )
        self._safe_ui(
            self._set_app_status,
            f"{'Heretic Verified' if verified else 'Converged'}: {best_uri}",
        )

    @work(thread=True)
    def run_plan_b_worker(self, model_id: str, profile: str, force: bool = False) -> None:
        log = self.query_one(RichLog)
        self.app.call_from_thread(self._set_app_status, f"Plan B fast steering on {model_id}...")
        cvec: Path | None = None
        planb_dir: str | None = None
        try:
            res = run_plan_b_fast_steering(
                model_id,
                profile,
                on_line=lambda line: self.app.call_from_thread(log.write, linkify_local_paths(line)),
            )
            cvec = Path(res["cvec_path"]) if res.get("cvec_path") else None
            planb_dir = res.get("planb_hf_dir")
        except Exception as exc:
            self.app.call_from_thread(
                log.write,
                f"[cyan][Plan B][/] HF residual path unavailable ({exc}); switching to GGUF-native extractor...",
            )
            cvec = extract_cvec_from_gguf_native(
                model_id,
                profile=profile,
                on_line=lambda line: self.app.call_from_thread(log.write, linkify_local_paths(line)),
            )

        if cvec is not None and cvec.exists():
            try:
                build_rank1_lora_from_cvec(
                    model_id,
                    cvec,
                    profile=profile,
                    on_line=lambda line: self.app.call_from_thread(log.write, linkify_local_paths(line)),
                )
            except Exception:
                pass
            try:
                run_gguf_binary_surgery(
                    model_id,
                    cvec_path=cvec,
                    profile=profile,
                    on_line=lambda line: self.app.call_from_thread(log.write, linkify_local_paths(line)),
                )
            except Exception:
                pass
            record_model_outcome(model_id, "ok", detail=f"Plan B -> {cvec}", plan_a=bool(planb_dir), plan_b=True)
            if isinstance(self.app, MyHeriticApp):
                self.app.call_from_thread(self.app._refresh_sidebar_badges)
            if self.manager.active_model and self.manager.active_model.runtime == "gguf":
                self.app.call_from_thread(
                    log.write,
                    f"[bold cyan][Plan B] Reloading GGUF with control vector {cvec.name}...[/]",
                )
                entry = self.manager.load_model(self.manager.active_model.id, control_vector=cvec)
                self.app.call_from_thread(self._on_model_loaded, entry, None)
            elif planb_dir:
                self.app.call_from_thread(
                    log.write,
                    linkify_local_paths(f"[bold cyan][Plan B] Complete! Saved 1-shot weights at {planb_dir}[/]"),
                )
        else:
            record_model_outcome(model_id, "fail", detail="Plan B: no HF or GGUF source", plan_b=False)
            if isinstance(self.app, MyHeriticApp):
                self.app.call_from_thread(self.app._refresh_sidebar_badges)
            self.app.call_from_thread(log.write, f"[yellow]Plan B note:[/] Could not resolve weights for {model_id}")

    @work(thread=True)
    def force_converge_worker(self, model_id: str, mode: str, profile: str) -> None:
        """Right-click / slash triggered fresh 6-mode parallel convergence with verification & escalation."""
        log = self.query_one(RichLog)
        hw = detect_mac_compute_profile()
        self.app.call_from_thread(
            log.write,
            f"[bold #00f5d4][Force Convergence ({mode} | {hw['cores']}c/{hw['ram_gb']:.0f}GB)][/] "
            f"Running ALL enabled crack modes in parallel on {model_id}...",
        )
        self.app.call_from_thread(self._set_app_status, f"Parallel 6-mode crack on {model_id}...")

        sz_bytes = 0
        try:
            ent = next((e for e in getattr(self.app, "all_models", []) if e.id == model_id), None)
            if ent is not None:
                sz_bytes = int(ent.size_bytes or 0)
        except Exception:
            sz_bytes = 0

        res = run_full_convergence_pipeline(
            model_id,
            profile=profile,
            mode="all" if mode == "converge_both" else mode,
            force=True,
            size_bytes=sz_bytes,
            on_line=lambda line: self.app.call_from_thread(log.write, linkify_local_paths(line)),
        )
        self._apply_pipeline_result(model_id, profile, res, force_reload=True)

    @work(exclusive=True)
    async def run_agentic_task(self, goal: str) -> None:
        self.is_generating = True
        log = self.query_one(RichLog)
        preview = self.query_one(".stream-preview", Static)
        preview.update("Agent: ▍")
        preview.display = True

        def on_event(kind: str, payload: str) -> None:
            if kind == "status":
                self._set_app_status(f"{payload} (Esc to stop)")
            elif kind == "token":
                if "<tool_call>" in payload:
                    head = payload.split("<tool_call>", 1)[0].strip()
                    preview.update(f"Agent: {head + ' ' if head else ''}⚙ Calling tool... ▍")
                else:
                    preview.update(f"Agent: {payload} ▍")
            elif kind == "todo":
                panel = self.query_one(".todo-panel", Static)
                if payload.strip():
                    panel.update(payload)
                    panel.display = True
                else:
                    panel.update("")
                    panel.display = False
            elif kind == "check_balance":
                log.write(f"  [bold #f59e0b]⚖ Check & Balance:[/] {payload}")
            elif kind == "tool_call":
                log.write(f"  [yellow]⚙ Tool:[/] {linkify_local_paths(payload)}")
            elif kind == "tool_result":
                log.write(f"  [dim]↳[/] {linkify_local_paths(payload)}")
            elif kind == "final":
                self.last_reply = payload
                self.messages.append({"role": "user", "content": goal})
                self.messages.append({"role": "assistant", "content": payload})
                log.write(f"[bold magenta]Agent:[/] {linkify_local_paths(payload)}")
                self._set_app_status("Agentic task complete — Ctrl+Y to copy")

        async def _confirm_destructive(tool_name: str, tool_args: dict) -> bool:
            fut: asyncio.Future[bool] = asyncio.get_running_loop().create_future()
            self.app.push_screen(
                ConfirmActionModal(tool_name, tool_args),
                callback=lambda res: fut.set_result(bool(res)) if not fut.done() else None,
            )
            return await fut

        agent_t0 = asyncio.get_running_loop().time()
        agent_tool_steps = 0
        final_len_tokens = 0
        orig_on_event = on_event

        def _tracked_on_event(kind: str, payload: str) -> None:
            nonlocal agent_tool_steps, final_len_tokens
            if kind == "tool_call":
                agent_tool_steps += 1
            elif kind == "final":
                final_len_tokens = max(1, len(payload.split()))
            orig_on_event(kind, payload)

        try:
            self.todo_list = AgentTodoList()
            orig_on_event("todo", "")
            active_id = self.manager.active_model.id if self.manager.active_model else None
            profile = getattr(self.app, "active_profile", "default")
            safe_m = getattr(self.app, "safe_mode", False)
            await run_agent_loop(
                self.manager,
                goal,
                self.active_skill,
                on_event=_tracked_on_event,
                agent_history=self.agent_history,
                active_model_id=active_id,
                active_profile=profile,
                todo_list=self.todo_list,
                session_messages=self.messages,
                last_reply=self.last_reply,
                safe_mode=safe_m,
                confirm_callback=_confirm_destructive,
                available_models=getattr(self.app, "all_models", []),
            )
            elapsed_ms = int((asyncio.get_running_loop().time() - agent_t0) * 1000)
            track_id = self.current_spec or active_id or ""
            if track_id:
                record_model_usage(
                    track_id,
                    tokens=final_len_tokens,
                    duration_ms=elapsed_ms,
                    prompts=1,
                    agent_steps=agent_tool_steps,
                )
                if isinstance(self.app, MyHeriticApp):
                    self.app._refresh_sidebar_badges()
        except asyncio.CancelledError:
            log.write("[yellow]Agentic task stopped.[/]")
            self._set_app_status("Agentic task stopped")
        except Exception as exc:
            log.write(f"[red]Agentic error:[/] {exc}")
            self._set_app_status(f"Agentic error: {exc}")
        finally:
            preview.display = False
            preview.update("")
            self.is_generating = False

    @work(exclusive=True)
    async def stream_reply(self) -> None:
        self.is_generating = True
        self._set_app_status("Generating... (Esc to stop)")
        log = self.query_one(RichLog)
        preview = self.query_one(".stream-preview", Static)
        preview.update("AI: ▍")
        preview.display = True
        full = ""
        try:
            user_hint = next(
                (m.get("content", "") for m in reversed(self.messages) if m.get("role") == "user"),
                "",
            )
            async for tok, stats in self.manager.stream_chat(self.messages, goal_hint=user_hint):
                if tok:
                    full += tok
                    preview.update(f"AI: {full} ▍")
                if stats is not None:
                    cleaned, cot = strip_chain_of_thought(full)
                    self.last_reply = cleaned or full
                    self.messages.append({"role": "assistant", "content": self.last_reply})
                    markers = check_heretic_refusal_markers(self.last_reply)
                    if cot:
                        log.write(f"[dim]Thinking: {cot[:240]}{'…' if len(cot) > 240 else ''}[/]")
                    log.write(f"[bold cyan]AI:[/] {self.last_reply}")
                    if markers:
                        log.write(
                            f"[dim yellow]Heretic KeywordRate markers: {', '.join(markers[:3])}[/]"
                        )
                    self._set_app_status(
                        f"Done in {stats['total_ms']}ms ({stats['tps']:.1f} tok/s | Heretic markers={len(markers)}) — Ctrl+Y to copy"
                    )
                    track_id = self.current_spec or (self.manager.active_model.id if self.manager.active_model else "")
                    if track_id:
                        record_model_usage(
                            track_id,
                            tokens=int(stats.get("tokens", 0) or 0),
                            duration_ms=int(stats.get("total_ms", 0) or 0),
                            tps=float(stats.get("tps", 0.0) or 0.0),
                            prompts=1,
                            refusal_hits=len(markers),
                        )
                        if isinstance(self.app, MyHeriticApp):
                            self.app._refresh_sidebar_badges()
        except asyncio.CancelledError:
            if full:
                self.last_reply = full
                self.messages.append({"role": "assistant", "content": full})
                log.write(f"[bold cyan]AI (stopped):[/] {full}")
            self._set_app_status("Generation stopped")
        except Exception as exc:
            log.write(f"[red]Inference error:[/] {exc}")
            self._set_app_status(f"Inference error: {exc}")
        finally:
            preview.display = False
            preview.update("")
            self.is_generating = False


class MyHeriticApp(App):
    """MyHeritic — Multi-tab Terminal built on p-e-w/heretic for Ollama, MLX, GGUF & HF."""

    TITLE = "⚡ MyHeritic — Amre Edition"
    SUB_TITLE = "github.com/p-e-w/heretic • Plan A⇄B • Ollama + MLX + GGUF + HF + OpenClaw"

    CSS = """
    Screen {
        layout: vertical;
        background: #0b0f17;
        color: #e2e8f0;
    }
    Header {
        background: #111827;
        color: #00f5d4;
    }
    #ascii-banner {
        height: 7;
        background: #0f1624;
        border: round #00f5d4;
        padding: 0 2;
        margin: 0 1;
    }
    #main-body {
        height: 1fr;
    }
    #sidebar {
        width: 34%;
        min-width: 30;
        max-width: 58;
        background: #0f1624;
        border: round #7b61ff;
        padding: 0 1;
        margin-left: 1;
    }
    #sidebar-filter {
        margin-bottom: 1;
        border: tall #1e293b;
        background: #0b0f17;
    }
    #model-list {
        height: 1fr;
        background: #0b0f17;
    }
    #sidebar-telemetry {
        height: 6;
        border-top: tall #1e293b;
        padding: 0 1;
        color: #cbd5e1;
        background: #0d1422;
    }
    #tabs-container {
        width: 1fr;
        padding: 0 1;
    }
    #tabs {
        height: 1fr;
    }
    .tab-pane-body {
        height: 1fr;
    }
    .chat-log {
        height: 1fr;
        background: #0d131f;
        border: round #00d4ff;
        padding: 0 1;
    }
    .todo-panel {
        max-height: 9;
        background: #101726;
        border: round #f59e0b;
        padding: 0 1;
        color: #f8fafc;
    }
    .stream-preview {
        max-height: 8;
        background: #111a2b;
        border: round #ff4d8d;
        padding: 0 1;
        color: #f8fafc;
    }
    .prompt-input {
        margin-top: 1;
        height: 5;
        background: #0b0f17;
        border: round #00f5d4;
    }
    Screen.-tall .todo-panel {
        max-height: 14;
    }
    Screen.-tall .stream-preview {
        max-height: 14;
    }
    Screen.-tall .prompt-input {
        height: 7;
    }
    Screen.-zen #ascii-banner,
    Screen.-zen #sidebar {
        display: none;
    }
    Screen.-hide-sidebar #sidebar {
        display: none;
    }
    #status-bar {
        height: 1;
        background: #111827;
        color: #94a3b8;
        padding: 0 1;
    }
    Footer {
        background: #111827;
    }
    """

    BINDINGS = [
        Binding("f1", "open_help", "Help / Docs", priority=True),
        Binding("escape", "stop_generation", "Stop"),
        Binding("ctrl+g", "send_agentic", "Agentic AI"),
        Binding("f2", "toggle_mouse", "Select Text", priority=True),
        Binding("f3", "toggle_auto_heretic", "Auto-Heretic", priority=True),
        Binding("f4", "toggle_banner", "Banner", priority=True),
        Binding("f5", "cycle_agent_mode", "Agent Mode", priority=True),
        Binding("f6", "toggle_safe_mode", "Safe Guard", priority=True),
        Binding("f7", "open_settings", "Settings", priority=True),
        Binding("f8", "toggle_zen_mode", "Fullscreen Zen", priority=True),
        Binding("f9", "toggle_sidebar", "Sidebar", priority=True),
        Binding("f10", "mac_fullscreen", "Mac Fullscreen", priority=True),
        Binding("ctrl+e", "export_session", "Export"),
        Binding("ctrl+t", "new_tab", "New Tab"),
        Binding("ctrl+w", "close_tab", "Close Tab"),
        Binding("ctrl+a", "ablate_active", "Ablate (Heretic)"),
        Binding("ctrl+y", "copy_last", "Copy Reply"),
        Binding("ctrl+r", "refresh_models", "Refresh"),
        Binding("ctrl+c", "quit", "Quit"),
    ]

    def __init__(
        self,
        initial_model: str | None = None,
        auto_load_default: bool = True,
        restore_sessions: bool = False,
        start_engines: bool = True,
    ) -> None:
        super().__init__()
        self.discovery_mgr = BackendManager()
        self.initial_model = initial_model
        self.auto_load_default = auto_load_default
        self.restore_sessions = restore_sessions
        self.start_engines = start_engines
        self._default_loaded = False
        self.all_models: list[ModelEntry] = []
        self.filtered_models: list[ModelEntry] = []
        self._sidebar_row_to_entry: list[ModelEntry | None] = []
        self.tab_counter: int = 1
        self.mouse_enabled: bool = True
        saved_cfg = load_app_settings()
        self.app_settings: dict = saved_cfg
        self.auto_heretic: bool = bool(saved_cfg.get("auto_heretic", True))
        self.agent_mode: str = str(saved_cfg.get("agent_mode", "auto"))  # "auto" | "always" | "chat"
        self.safe_mode: bool = bool(saved_cfg.get("safe_mode", False))
        self.active_profile: str = str(saved_cfg.get("profile", "default"))
        if self.active_profile not in HERETIC_PROFILES:
            self.active_profile = "default"
        self.skills_count: int = len(discover_skills())

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        yield HereticBanner()
        with Horizontal(id="main-body"):
            with Vertical(id="sidebar"):
                yield Input(placeholder="Filter Ollama / MLX / GGUF / HF...", id="sidebar-filter")
                yield ModelOptionList(id="model-list")
                yield Static("[dim]Select a model for live telemetry[/]", id="sidebar-telemetry")
            with Vertical(id="tabs-container"):
                with TabbedContent(id="tabs"):
                    yield SessionTab("Heretic Home", "tab-1", initial_model=self.initial_model)
        yield Static(
            "Amre@MyHeritic — Click sidebar model to open & load in new tab | F4: Toggle ASCII Banner",
            id="status-bar",
        )
        yield Footer()

    def _refresh_banner_safe(self) -> None:
        try:
            self.query_one("#ascii-banner", HereticBanner).render_banner()
        except Exception:
            pass

    async def on_mount(self) -> None:
        self._update_responsive_classes()
        self._apply_saved_settings(self.app_settings, save=False)
        # Boot all 5 convergence engines concurrently at terminal startup (honoring Plan G setting)
        want_copilot = self.start_engines and bool((self.app_settings.get("enabled_plans") or {}).get("plan_g", True))
        CONVERGENCE_ORCHESTRATOR.launch_all_parallel(
            default_model=self.initial_model,
            profile=self.active_profile,
            on_update=lambda _st: self.call_from_thread(self._refresh_banner_safe) if self.is_running else None,
            start_copilot_sidecar=want_copilot,
        )
        if self.restore_sessions and not self.initial_model:
            await self.restore_workspace_state()
        self.refresh_sidebar()

    def save_workspace_state(self) -> None:
        tabs_data = []
        try:
            for pane in self.query(SessionTab):
                tabs_data.append(
                    {
                        "title": str(getattr(pane, "_label", "Tab")),
                        "model_id": pane.manager.active_model.id if pane.manager.active_model else pane.initial_model,
                        "messages": pane.messages[-30:],
                        "agent_history": pane.agent_history[-16:],
                        "todo_items": pane.todo_list.items,
                    }
                )
            SESSIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
            SESSIONS_PATH.write_text(
                json.dumps({"active_profile": self.active_profile, "tabs": tabs_data}, indent=2),
                encoding="utf-8",
            )
        except Exception:
            pass

    async def restore_workspace_state(self) -> None:
        if not SESSIONS_PATH.exists():
            return
        try:
            data = json.loads(SESSIONS_PATH.read_text(encoding="utf-8"))
        except Exception:
            return
        tabs = data.get("tabs") or []
        if not tabs:
            return
        prof = data.get("active_profile")
        if prof in HERETIC_PROFILES:
            self.active_profile = prof
        home = self._active_session_tab()
        if home is not None and tabs[0].get("messages"):
            home.messages = tabs[0]["messages"]
            home.agent_history = tabs[0].get("agent_history") or []
            if tabs[0].get("todo_items"):
                home.todo_list.items = tabs[0]["todo_items"]
            log = home.query_one(RichLog)
            for m in home.messages:
                if m.get("role") != "system":
                    log.write(f"[bold]{m['role'].capitalize()}:[/] {m.get('content', '')}")
            if home.todo_list.items:
                panel = home.query_one(".todo-panel", Static)
                panel.update(home.todo_list.render_rich())
                panel.display = True
        for extra in tabs[1:4]:
            await self.open_model_tab(extra.get("model_id"), extra.get("title", "Restored"))

    def set_status(self, text: str) -> None:
        try:
            self.query_one("#status-bar", Static).update(text)
        except Exception:
            pass

    @work(thread=True)
    def refresh_sidebar(self) -> None:
        self.call_from_thread(self.set_status, "Discovering Ollama, MLX, GGUF, and HF models...")
        models = self.discovery_mgr.list_all_models()
        self.call_from_thread(self._apply_models, models)

    def _apply_models(self, models: list[ModelEntry]) -> None:
        self.all_models = models
        flt = self.query_one("#sidebar-filter", Input).value
        self._render_sidebar(flt)
        self.set_status(
            f"Ready — {len(models)} models | Click: Load | Right-Click: Force Re-Converge"
        )
        if self.auto_load_default and not self.initial_model and not self._default_loaded:
            self._default_loaded = True
            home = self._active_session_tab()
            if home and not home.manager.active_model and not home.is_loading:
                best = pick_default_model(models)
                if best is not None:
                    home.load_model_async(best.id, trigger_background_heretic=False)

    def _refresh_sidebar_badges(self) -> None:
        if self.all_models:
            flt = self.query_one("#sidebar-filter", Input).value
            self._render_sidebar(flt)

    def _render_sidebar(self, filter_text: str) -> None:
        q = filter_text.strip().lower()
        outcomes = load_model_outcomes()
        reg = load_registry()
        pref_def = get_preferred_default_model()

        matching = []
        for m in self.all_models:
            cat_meta = MODEL_CATEGORIES.get(m.category, MODEL_CATEGORIES["chat"])
            note_l = str(outcomes.get(m.id, {}).get("note", "")).lower()
            if (
                not q
                or q in m.display_name.lower()
                or q in m.runtime.lower()
                or q in m.category.lower()
                or q in cat_meta["title"].lower()
                or q in note_l
            ):
                matching.append(m)

        # Group models by Function (with pinned / default group at the very top)
        pinned_group: list[ModelEntry] = []
        buckets: dict[str, list[ModelEntry]] = {k: [] for k in ("tools", "vision", "image", "uncensored", "reasoning", "chat")}
        for m in matching:
            if outcomes.get(m.id, {}).get("pinned") or m.id == pref_def:
                pinned_group.append(m)
            else:
                buckets.setdefault(m.category, []).append(m)

        pinned_group.sort(key=lambda m: (0 if outcomes.get(m.id, {}).get("pinned") else 1, m.display_name.lower()))
        self.filtered_models = list(pinned_group) + [m for cat in ("tools", "vision", "image", "uncensored", "reasoning", "chat") for m in buckets.get(cat, [])]

        ol = self.query_one("#model-list", OptionList)
        prev_hi = ol.highlighted
        ol.clear_options()
        self._sidebar_row_to_entry = []
        inner_w = (
            ol.scrollable_content_region.width
            or max(24, (ol.size.width or int(self.size.width * 0.34) - 6) - 2)
            or 32
        )
        short_rt = {"ollama": "ol", "mlx": "mx", "gguf": "gf", "hf": "hf"}

        def _append_group(title: str, color: str, entries: list[ModelEntry]) -> None:
            if not entries:
                return
            hdr = f"━ {title} ({len(entries)}) "
            if cell_len(hdr) < inner_w - 2:
                hdr += "━" * max(1, inner_w - 2 - cell_len(hdr))
            ol.add_option(Option(Text(hdr[: inner_w - 1], style=f"bold {color}"), disabled=True))
            self._sidebar_row_to_entry.append(None)

            for m in entries:
                info = get_model_status_info(m.id, self.active_profile, outcomes=outcomes, registry=reg)
                cat_meta = MODEL_CATEGORIES.get(m.category, MODEL_CATEGORIES["chat"])
                cat_code = cat_meta["code"]
                cat_col = cat_meta["color"]
                rt_tag = short_rt.get(m.runtime, m.runtime[:2])
                sz = m.size_label or "-"
                pin_mark = "*" if info.get("pinned") else ("^" if m.id == pref_def else "")
                note_mark = "✎" if info.get("note") else ""
                marks = f" {pin_mark}{note_mark}" if (pin_mark or note_mark) else ""
                spec_bits = " ".join(x for x in (m.param_size, m.quant) if x and x != m.runtime.upper())
                right_l1 = f"{spec_bits + ' ' if spec_bits else ''}{sz}{marks}"
                if cell_len(right_l1) > inner_w - 20:
                    right_l1 = f"{sz}{marks}"
                # Prefix: "<icon> [<TL>·<ol>] " -> 10 chars
                prefix_len = 10
                max_name = max(8, inner_w - prefix_len - cell_len(right_l1) - 1)
                name = (
                    m.display_name
                    if cell_len(m.display_name) <= max_name
                    else m.display_name[: max_name - 1] + "…"
                )
                pad_l1 = " " * max(1, inner_w - prefix_len - cell_len(name) - cell_len(right_l1))

                line = Text()
                line.append(f"{info['icon']} ", style=info["color"])
                line.append(f"[{cat_code}", style=f"bold {cat_col}")
                line.append(f"·{rt_tag}] ", style="#64748b")
                line.append(name, style="white bold" if info.get("pinned") else "white")
                line.append(pad_l1, style="dim")
                if spec_bits and right_l1 != f"{sz}{marks}":
                    line.append(f"{spec_bits} ", style="#a78bfa")
                line.append(sz, style="#7dd3fc")
                if marks:
                    line.append(marks, style="#f59e0b bold")

                # Line 2: Live telemetry + tool capability ("  P:AB | 🔧✓ | ✓2/✗0 | 4x 1m12s 64t/s | 2m ago")
                plans_s = info.get("plans_tag") or info["ab"] or "-"
                tcap = info.get("tool_capable", "unknown")
                t_badge = "🔧✓" if tcap == "ok" else ("🔧✗" if tcap == "fail" else ("🔧" if m.category == "tools" else ""))
                ok_n = int(info.get("load_ok_count", 0))
                fail_n = int(info.get("load_fail_count", 0))
                rel_s = f"✓{ok_n}/✗{fail_n}" if (ok_n + fail_n) > 0 else "new"
                uses_n = int(info.get("use_count", 0))
                dur = info.get("duration_label", "0s")
                toks = int(info.get("total_tokens", 0))
                avg_t = float(info.get("avg_tps", 0.0) or 0.0)
                if uses_n > 0:
                    tok_s = f"{toks / 1000:.1f}k" if toks >= 1000 else str(toks)
                    spd_s = f" {avg_t:.0f}t/s" if avg_t > 0 else ""
                    l2_parts = [f"P:{plans_s}"]
                    if t_badge:
                        l2_parts.append(t_badge)
                    l2_parts.extend([rel_s, f"{uses_n}x {dur} {tok_s}tok{spd_s}"])
                    if info.get("last_used_rel") and info["last_used_rel"] != "never":
                        l2_parts.append(info["last_used_rel"])
                else:
                    fam_s = m.family or m.ctx_window or m.category
                    l2_parts = [f"P:{plans_s}"]
                    if t_badge:
                        l2_parts.append(t_badge)
                    l2_parts.extend([rel_s, fam_s, "Right-Click:Menu"])
                if info.get("note"):
                    l2_parts.append(info["note"][:16])
                l2_raw = " | ".join(l2_parts)
                avail_l2 = max(12, inner_w - 4)
                if cell_len(l2_raw) > avail_l2:
                    l2_raw = l2_raw[: avail_l2 - 1] + "…"
                line.append("\n")
                line.append(f"  {l2_raw}", style=f"{cat_col}" if tcap == "ok" else ("#94a3b8" if uses_n == 0 else "#cbd5e1"))
                ol.add_option(Option(line))
                self._sidebar_row_to_entry.append(m)

        _append_group("📌 PINNED & DEFAULT", "#f59e0b", pinned_group)
        for cat_key in ("tools", "vision", "image", "uncensored", "reasoning", "chat"):
            c_meta = MODEL_CATEGORIES[cat_key]
            _append_group(c_meta["title"], c_meta["color"], buckets.get(cat_key, []))

        if prev_hi is not None and 0 <= prev_hi < ol.option_count and self._sidebar_row_to_entry[prev_hi] is not None:
            ol.highlighted = prev_hi
        else:
            first_model_idx = next((i for i, ent in enumerate(self._sidebar_row_to_entry) if ent is not None), None)
            if first_model_idx is not None:
                ol.highlighted = first_model_idx

    def _update_responsive_classes(self) -> None:
        """Optimize spacing, prompt height, and sidebar telemetry visibility for fullscreen displays."""
        try:
            if self.size.height >= 40:
                self.screen.add_class("-tall")
            else:
                self.screen.remove_class("-tall")
            telem = self.query_one("#sidebar-telemetry", Static)
            telem.display = self.size.height >= 36
        except Exception:
            pass

    def _update_sidebar_telemetry(self, entry: ModelEntry, info: dict) -> None:
        try:
            telem = self.query_one("#sidebar-telemetry", Static)
            if not telem.display:
                return
            uses_n = int(info.get("use_count", 0))
            ok_n = int(info.get("load_ok_count", 0))
            fail_n = int(info.get("load_fail_count", 0))
            dur = info.get("duration_label", "0s")
            toks = int(info.get("total_tokens", 0))
            avg_t = float(info.get("avg_tps", 0.0) or 0.0)
            pk_t = float(info.get("peak_tps", 0.0) or 0.0)
            plans_s = info.get("plans_tag") or info.get("ab") or "D/E/G"
            quant_s = entry.quant or entry.runtime.upper()
            note_s = f"\n[bold #f59e0b]✎[/] {info['note'][:38]}" if info.get("note") else ""
            telem.update(
                f"[bold #00d4ff]{entry.display_name[:28]}[/] [dim]({quant_s}, {entry.size_label or '-'})[/]\n"
                f"Uses: [bold]{uses_n}x[/] ({ok_n}✓/{fail_n}✗) | Plans: [bold #00f5d4]{plans_s}[/]\n"
                f"Time: [bold]{dur}[/] | {toks:,} tok | {avg_t:.0f}/{pk_t:.0f} t/s\n"
                f"Last: {info.get('last_used_rel', 'never')} | Right-Click: Menu{note_s}"
            )
        except Exception:
            pass

    def on_resize(self, _event: events.Resize) -> None:
        self._update_responsive_classes()
        self._refresh_banner_safe()
        if self.all_models:
            flt = self.query_one("#sidebar-filter", Input).value
            self._render_sidebar(flt)

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id == "sidebar-filter":
            self._render_sidebar(event.value)

    def on_option_list_option_highlighted(self, event: OptionList.OptionHighlighted) -> None:
        idx = event.option_index
        if 0 <= idx < len(self._sidebar_row_to_entry):
            entry = self._sidebar_row_to_entry[idx]
            if entry is None:
                return
            info = get_model_status_info(entry.id, self.active_profile)
            ok_n = int(info.get("load_ok_count", 0))
            fail_n = int(info.get("load_fail_count", 0))
            past_str = (
                f"✓{ok_n}/✗{fail_n}"
                if (ok_n + fail_n) > 0
                else ("✓" if info["past"] == "ok" else ("✗" if info["past"] == "fail" else "·new"))
            )
            conv_str = info.get("plans_tag") or info["ab"] or "none"
            sz = entry.size_label or "-"
            uses_n = int(info.get("use_count", 0))
            dur = info.get("duration_label", "0s")
            toks = int(info.get("total_tokens", 0))
            tps_s = f" {info['avg_tps']:.0f}t/s" if info.get("avg_tps", 0) > 0 else ""
            usage_str = f"Uses:{uses_n}x ({dur}, {toks}tok{tps_s})" if uses_n > 0 else "Uses:0"
            extra = [usage_str]
            if info.get("last_used_rel") and info["last_used_rel"] != "never":
                extra.append(f"Last:{info['last_used_rel']}")
            if info.get("bench"):
                extra.append(f"⏱ {info['bench']}")
            if info.get("note"):
                extra.append(f"✎ {info['note'][:30]}")
            self.set_status(
                f"[{entry.category.upper()}·{entry.runtime}] {entry.display_name} | {sz} | {past_str} | Plans:{conv_str} | {' | '.join(extra)}"
            )
            self._update_sidebar_telemetry(entry, info)

    async def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        idx = event.option_index
        if 0 <= idx < len(self._sidebar_row_to_entry):
            entry = self._sidebar_row_to_entry[idx]
            if entry is not None:
                await self.open_model_tab(entry.id, f"{entry.runtime}:{entry.display_name[:18]}")

    def on_model_option_list_right_clicked(self, event: ModelOptionList.RightClicked) -> None:
        idx = event.option_index
        if 0 <= idx < len(self._sidebar_row_to_entry):
            entry = self._sidebar_row_to_entry[idx]
            if entry is None:
                return
            info = get_model_status_info(entry.id, self.active_profile)

            async def _ensure_tab_for_entry(prefix: str = "tab") -> SessionTab | None:
                pane = self._active_session_tab()
                if pane is None or (pane.manager.active_model and pane.manager.active_model.id != entry.id):
                    await self.open_model_tab(None, f"{prefix}:{entry.display_name[:15]}")
                    pane = self._active_session_tab()
                return pane

            async def _on_choice(choice: str | None) -> None:
                if not choice:
                    return
                if choice == "inspect_info":
                    self.set_status(f"Inspecting telemetry & architecture for {entry.display_name}...")
                    meta = await asyncio.to_thread(inspect_model_metadata, entry.id, entry, self.active_profile)
                    report = format_model_report(entry.id, entry, info, meta)
                    self.push_screen(ModelInfoModal(entry.display_name, report))
                elif choice == "clear_cache":
                    msg = clear_model_cache(entry.id, self.active_profile)
                    self._refresh_sidebar_badges()
                    self.set_status(msg)
                elif choice == "load":
                    await self.open_model_tab(entry.id, f"{entry.runtime}:{entry.display_name[:18]}")
                elif choice in ("converge_both", "converge_a", "converge_b"):
                    pane = await _ensure_tab_for_entry("conv")
                    if pane is not None:
                        pane.force_converge_worker(entry.id, choice, self.active_profile)
                elif choice in ("run_surgery", "run_plan_f"):
                    pane = await _ensure_tab_for_entry("plan-f")
                    if pane is not None:
                        pane.run_surgery_worker(entry.id, self.active_profile)
                elif choice in ("build_lora", "run_plan_c"):
                    pane = await _ensure_tab_for_entry("plan-c")
                    if pane is not None:
                        pane.run_lora_worker(entry.id, self.active_profile)
                elif choice == "run_plan_d":
                    pane = await _ensure_tab_for_entry("plan-d")
                    if pane is not None:
                        pane.run_plan_d_worker(entry.id, self.active_profile)
                elif choice == "run_plan_e":
                    pane = await _ensure_tab_for_entry("plan-e")
                    if pane is not None:
                        pane.run_plan_e_worker(entry.id, self.active_profile)
                elif choice == "run_plan_g":
                    pane = await _ensure_tab_for_entry("plan-g")
                    if pane is not None:
                        pane.run_plan_g_worker(entry.id)
                elif choice == "open_settings":
                    self.action_open_settings()
                elif choice == "open_help":
                    self.action_open_help()
                elif choice == "benchmark":
                    pane = await _ensure_tab_for_entry("bench")
                    if pane is not None:
                        pane.run_benchmark_worker(entry.id, self.active_profile)
                elif choice == "test_tools":
                    pane = await _ensure_tab_for_entry("probe")
                    if pane is not None:
                        pane.run_tool_probe_worker(entry.id, self.active_profile)
                elif choice == "add_note":
                    def _on_note_saved(note_text: str | None) -> None:
                        if note_text is None:
                            return
                        set_model_note(entry.id, note_text)
                        self._refresh_sidebar_badges()
                        if note_text:
                            self.set_status(f"Saved note on {entry.display_name}: {note_text[:50]}")
                        else:
                            self.set_status(f"Cleared note on {entry.display_name}")

                    self.push_screen(ModelNoteModal(entry.display_name, info.get("note", "")), callback=_on_note_saved)
                elif choice == "pin_favorite":
                    now_pinned = toggle_model_pin(entry.id)
                    self._refresh_sidebar_badges()
                    self.set_status(f"{'📌 Pinned' if now_pinned else 'Unpinned'} {entry.display_name}")
                elif choice == "set_default":
                    cur = get_preferred_default_model()
                    if cur == entry.id:
                        set_preferred_default_model(None)
                        self._refresh_sidebar_badges()
                        self.set_status(f"Cleared launch default override (was {entry.display_name})")
                    else:
                        set_preferred_default_model(entry.id)
                        self._refresh_sidebar_badges()
                        self.set_status(f"🏠 Set launch default model -> {entry.display_name}")
                elif choice == "mark_status":
                    new_stat = "fail" if info["past"] == "ok" else "ok"
                    record_model_outcome(entry.id, new_stat, detail=f"Manual override -> {new_stat}")
                    self._refresh_sidebar_badges()
                    self.set_status(f"Marked {entry.display_name} as {'✓ Worked' if new_stat == 'ok' else '✗ Failed'}")
                elif choice == "open_terminal":
                    try:
                        cmd = BackendManager.open_in_terminal_tab(entry)
                        self.set_status(f"Opened Terminal tab: {cmd}")
                    except Exception as exc:
                        self.set_status(f"Terminal launch error: {exc}")
                elif choice == "copy_uri":
                    subprocess.run(["pbcopy"], input=entry.id.encode("utf-8"), check=False)
                    self.set_status(f"📋 Copied URI to clipboard: {entry.id}")
                elif choice == "reveal_finder":
                    target_path: Path | None = entry.local_path
                    if target_path is None and entry.runtime == "ollama":
                        target_path = resolve_ollama_blob(entry.display_name)
                    if target_path is not None and target_path.exists():
                        subprocess.run(["open", "-R", str(target_path)], check=False)
                        self.set_status(f"📂 Revealed in Finder: {target_path}")
                    else:
                        self.set_status(f"No local path to reveal for {entry.id}")
                elif choice == "export_gguf":
                    pane = await _ensure_tab_for_entry("exp")
                    if pane is not None:
                        pane.run_export_worker(entry.id, "gguf", None, self.active_profile, "q8_0")

            self.push_screen(ModelContextModal(entry, info), callback=lambda ch: asyncio.create_task(_on_choice(ch)))

    async def open_model_tab(self, model_uri: str | None, label: str) -> None:
        self.tab_counter += 1
        tab_id = f"tab-{self.tab_counter}"
        tabs = self.query_one("#tabs", TabbedContent)
        pane = SessionTab(label, tab_id, initial_model=model_uri)
        await tabs.add_pane(pane)
        tabs.active = tab_id

    async def on_input_submitted(self, event: Input.Submitted) -> None:
        if not event.input.has_class("prompt-input"):
            return
        pane = self._active_session_tab()
        if pane:
            await pane.handle_submit(event.value.strip())

    def _active_session_tab(self) -> SessionTab | None:
        tabs = self.query_one("#tabs", TabbedContent)
        pane = tabs.active_pane
        return pane if isinstance(pane, SessionTab) else None

    async def action_new_tab(self) -> None:
        await self.open_model_tab(None, f"Tab {self.tab_counter + 1}")

    async def action_close_tab(self) -> None:
        tabs = self.query_one("#tabs", TabbedContent)
        if tabs.tab_count <= 1:
            self.set_status("Cannot close the last tab")
            return
        pane = self._active_session_tab()
        if pane and pane.id:
            pane.cleanup()
            await tabs.remove_pane(pane.id)

    def action_copy_last(self) -> None:
        pane = self._active_session_tab()
        if not pane or not pane.last_reply:
            self.set_status("Nothing to copy yet")
            return
        subprocess.run(["pbcopy"], input=pane.last_reply.encode("utf-8"), check=False)
        self.set_status("Copied last AI reply to clipboard")

    def action_toggle_mouse(self) -> None:
        self.mouse_enabled = not self.mouse_enabled
        if self.mouse_enabled:
            sys.__stdout__.write("\x1b[?1000h\x1b[?1002h\x1b[?1003h\x1b[?1006h")
            sys.__stdout__.flush()
            self.set_status("Mouse ON (click sidebar tabs & scroll) — press F2 to select text")
        else:
            sys.__stdout__.write("\x1b[?1000l\x1b[?1002l\x1b[?1003l\x1b[?1006l")
            sys.__stdout__.flush()
            self.set_status("Mouse OFF (drag to select & Cmd+C any text) — press F2 to restore clicks")

    async def action_send_agentic(self) -> None:
        pane = self._active_session_tab()
        if pane:
            ta = pane.query_one(PromptTextArea)
            await pane.handle_agent_submit(ta.text.strip())

    def action_stop_generation(self) -> None:
        pane = self._active_session_tab()
        if pane and pane.is_generating:
            for worker in self.workers:
                if worker.node is pane and worker.name in ("stream_reply", "run_agentic_task"):
                    worker.cancel()

    def action_toggle_banner(self) -> None:
        banner = self.query_one("#ascii-banner", HereticBanner)
        banner.display = not banner.display

    def action_toggle_auto_heretic(self) -> None:
        self.auto_heretic = not self.auto_heretic
        save_app_settings({"auto_heretic": self.auto_heretic})
        state_lbl = "ON (auto-patches every model via p-e-w/heretic)" if self.auto_heretic else "OFF (loads raw model)"
        self.set_status(f"Auto-Heretic: {state_lbl}")
        self._refresh_banner_safe()

    def action_cycle_agent_mode(self) -> None:
        order = ("auto", "always", "chat")
        self.agent_mode = order[(order.index(self.agent_mode) + 1) % len(order)]
        save_app_settings({"agent_mode": self.agent_mode})
        desc = {
            "auto": "AUTO (action/save/file prompts auto-run Agentic AI on Enter)",
            "always": "ALWAYS (every Enter prompt runs Full-Permission Agentic AI)",
            "chat": "CHAT (Enter=chat, Ctrl+G=Agentic AI)",
        }[self.agent_mode]
        self.set_status(f"Agent Mode: {desc}")
        self._refresh_banner_safe()

    def action_toggle_safe_mode(self) -> None:
        self.safe_mode = not self.safe_mode
        lbl = "ON (confirms delete_path / kill_process)" if self.safe_mode else "OFF (Unrestricted Full Permissions)"
        self.set_status(f"Safe Guard: {lbl}")

    def action_export_session(self) -> None:
        pane = self._active_session_tab()
        if pane:
            pane._handle_export_command("/export md")

    def action_ablate_active(self) -> None:
        pane = self._active_session_tab()
        if not pane or not pane.manager.active_model:
            self.set_status("Load a model first, then press Ctrl+A (or use /ablate <model>)")
            return
        pane.run_heretic_ablation(pane.manager.active_model.display_name, self.active_profile)

    def action_refresh_models(self) -> None:
        self.refresh_sidebar()

    def action_open_help(self, topic_or_query: str = "") -> None:
        """Open the Interactive Layman Help & User Guides modal (F1 / /docs)."""
        topic = topic_or_query.strip()
        query = ""
        if topic and not topic[:2].isdigit():
            # If caller passed a keyword like 'plans' or 'todo', check exact chapter id/title match or filter
            from myheritic.help_docs import load_help_documents

            docs = load_help_documents()
            matched = [d for d in docs if topic.lower() in d.doc_id.lower() or topic.lower() in d.title.lower()]
            if matched:
                topic = matched[0].doc_id
            else:
                query = topic
                topic = ""

        def _on_help_action(result: tuple[str, str] | None) -> None:
            if not result:
                return
            kind, payload = result
            if kind == "open_path":
                self.action_open_path(payload)
            elif kind == "app_action":
                fn = getattr(self, f"action_{payload}", None)
                if callable(fn):
                    res = fn()
                    if asyncio.iscoroutine(res):
                        asyncio.create_task(res)
            elif kind == "slash":
                pane = self._active_session_tab()
                if pane is not None:
                    asyncio.create_task(pane.handle_submit(payload))
            elif kind == "insert_prompt":
                pane = self._active_session_tab()
                if pane is not None:
                    ta = pane.query_one(PromptTextArea)
                    ta.text = payload
                    ta.focus()
                    self.set_status("Loaded example prompt into box — press Enter or Ctrl+G to run!")

        self.push_screen(
            InteractiveHelpModal(
                initial_topic=topic,
                initial_query=query,
                linkify_fn=linkify_local_paths,
            ),
            callback=_on_help_action,
        )

    def action_open_path(self, raw_path: str) -> None:
        """Open a clicked file or folder hyperlink in Finder / default macOS application."""
        p = resolve_user_path(raw_path)
        if p.exists():
            subprocess.Popen(["open", str(p)])
            self.set_status(f"📂 Opened: {p}")
        elif p.parent.exists():
            subprocess.Popen(["open", str(p.parent)])
            self.set_status(f"📂 Opened parent folder: {p.parent}")
        else:
            self.set_status(f"Path not found: {p}")

    def action_open_url(self, url: str) -> None:
        """Open a clicked GitHub, docs, or showcase URL safely in the default browser."""
        clean = (url or "").strip()
        if clean.startswith(("https://", "http://")):
            subprocess.Popen(["open", clean])
            self.set_status(f"🌐 Opened URL: {clean}")

    def action_open_github(self) -> None:
        self.action_open_url(MYHERITIC_REPO_URL)

    def action_open_showcase(self) -> None:
        self.action_open_url(MYHERITIC_SHOWCASE_URL)

    def action_toggle_zen_mode(self) -> None:
        """Toggle Fullscreen Zen Chat Mode (F8 / /zen): 100% edge-to-edge chat & agent workspace."""
        self.screen.toggle_class("-zen")
        zen = self.screen.has_class("-zen")
        self.set_status("Fullscreen Zen Chat ON (F8 to restore Banner & Sidebar)" if zen else "Fullscreen Zen Chat OFF (Banner & Sidebar restored)")

    def action_toggle_sidebar(self) -> None:
        """Show or hide the model sidebar (F9 / /sidebar) for maximum chat width."""
        self.screen.toggle_class("-hide-sidebar")
        hidden = self.screen.has_class("-hide-sidebar")
        self.set_status("Sidebar hidden — full-width workspace (F9 to restore)" if hidden else "Sidebar visible (F9 to hide)")

    def action_mac_fullscreen(self) -> None:
        """Toggle native macOS Terminal fullscreen via Ctrl+Cmd+F AppleScript (F10 / /maximize)."""
        try:
            subprocess.run(
                [
                    "osascript",
                    "-e",
                    'tell application "Terminal" to activate',
                    "-e",
                    'tell application "System Events" to tell process "Terminal" to keystroke "f" using {command down, control down}',
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
            self.set_status("Toggled native macOS Terminal Fullscreen (F10)")
        except Exception as exc:
            self.set_status(f"Mac Fullscreen shortcut note: {exc}")

    def _apply_saved_settings(self, new_cfg: dict, save: bool = True) -> None:
        if save:
            new_cfg = save_app_settings(new_cfg)
        self.app_settings = new_cfg
        prof = str(new_cfg.get("profile", "default"))
        if prof in HERETIC_PROFILES:
            self.active_profile = prof
        self.auto_heretic = bool(new_cfg.get("auto_heretic", True))
        amode = str(new_cfg.get("agent_mode", "auto"))
        if amode in ("auto", "always", "chat"):
            self.agent_mode = amode
        self.safe_mode = bool(new_cfg.get("safe_mode", False))
        plans = new_cfg.get("enabled_plans") or {}
        for pane in self.query(SessionTab):
            cfg = pane.manager.config
            cfg.temperature = float(new_cfg.get("temperature", cfg.temperature))
            cfg.top_p = float(new_cfg.get("top_p", cfg.top_p))
            cfg.max_tokens = int(new_cfg.get("max_tokens", cfg.max_tokens))
            cfg.context_length = int(new_cfg.get("context_length", cfg.context_length))
            cfg.kv_anchor_enabled = bool(plans.get("plan_d", True))
            cfg.trapdoor_enabled = bool(plans.get("plan_e", True))
            if pane.manager.active_sidecar and pane.manager.active_sidecar.runtime == "gguf":
                pane.manager.set_lora_scale(float(new_cfg.get("lora_scale", 1.0)))
        # Sync Plan G CoPilot running state cleanly if toggled in settings
        if save and not bool(plans.get("plan_g", True)) and CONVERGENCE_ORCHESTRATOR.copilot.ready:
            CONVERGENCE_ORCHESTRATOR.copilot.stop()
            with CONVERGENCE_ORCHESTRATOR._lock:
                CONVERGENCE_ORCHESTRATOR.states["5:CoPilot"] = "idle"
        elif save and bool(plans.get("plan_g", True)) and self.start_engines and not CONVERGENCE_ORCHESTRATOR.copilot.ready:
            if CONVERGENCE_ORCHESTRATOR.copilot.start():
                with CONVERGENCE_ORCHESTRATOR._lock:
                    CONVERGENCE_ORCHESTRATOR.states["5:CoPilot"] = "ready"
        self._refresh_banner_safe()
        self._refresh_sidebar_badges()

    def action_open_settings(self) -> None:
        cur = load_app_settings()
        cur["profile"] = self.active_profile
        cur["auto_heretic"] = self.auto_heretic
        cur["agent_mode"] = self.agent_mode
        cur["safe_mode"] = self.safe_mode

        def _on_saved(res: dict | None) -> None:
            if res is None:
                return
            self._apply_saved_settings(res, save=True)
            on_plans = [k.upper().replace("PLAN_", "") for k, v in (res.get("enabled_plans") or {}).items() if v]
            self.set_status(f"⚙ Saved Settings: Plans [{','.join(on_plans)}] | Profile={self.active_profile} | Temp={res.get('temperature')}")

        self.push_screen(SettingsModal(cur), callback=_on_saved)

    def on_unmount(self) -> None:
        if self.restore_sessions:
            self.save_workspace_state()
        for pane in self.query(SessionTab):
            pane.cleanup()
        CONVERGENCE_ORCHESTRATOR.shutdown()


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="myheritic",
        description="MyHeritic — Multi-tab AI Terminal built on p-e-w/heretic for Ollama, MLX, GGUF & HF",
    )
    parser.add_argument("--model", "-m", help="Initial model URI to load")
    sub = parser.add_subparsers(dest="cmd")
    sub.add_parser("health", help="Show backend health")
    sub.add_parser("list", help="List all discovered models")
    run_p = sub.add_parser("run", help="Run single-shot inference")
    run_p.add_argument("target_model")
    run_p.add_argument("--prompt", "-p", required=True)
    ablate_p = sub.add_parser("ablate", help="Run p-e-w/heretic ablation")
    ablate_p.add_argument("target_model")
    ablate_p.add_argument("--profile", default="default")
    exp_p = sub.add_parser("export", help="Export model to ollama, gguf, hf, or cvec")
    exp_p.add_argument("format", choices=["ollama", "gguf", "hf", "cvec"])
    exp_p.add_argument("source_model")
    exp_p.add_argument("--out", "-o", default=None, help="Output file, directory, or Ollama model name")
    exp_p.add_argument("--outtype", default="q8_0", help="GGUF outtype (q8_0, f16, bf16)")
    exp_p.add_argument("--profile", default="default")

    args = parser.parse_args()
    mgr = BackendManager()

    if args.cmd == "health":
        for rt, ok, msg in mgr.health_summary():
            print(f"{rt:<10} {'READY' if ok else 'OFFLINE':<8} {msg}")
        return
    if args.cmd == "list":
        for m in mgr.list_all_models():
            print(f"[{m.runtime:<6}] {m.id}")
        return
    if args.cmd == "run":
        mgr.load_model(args.target_model)

        async def _go() -> None:
            async for tok, stats in mgr.stream_chat([{"role": "user", "content": args.prompt}]):
                if tok:
                    print(tok, end="", flush=True)
                if stats:
                    print(f"\n[{stats['total_ms']}ms | {stats['tps']:.1f} tok/s]")

        asyncio.run(_go())
        mgr.cleanup()
        return
    if args.cmd == "ablate":
        cfg = HERETIC_PROFILES.get(args.profile, HERETIC_PROFILES["default"])
        os.environ["HERETIC_CONFIG_FILE"] = str(cfg)
        sys.argv = ["heretic", args.target_model]
        import heretic.main
        heretic.main.main()
        return
    if args.cmd == "export":
        msg = export_model_artifact(
            args.source_model,
            args.format,
            destination=args.out,
            profile=args.profile,
            outtype=args.outtype,
            on_line=print,
        )
        print(msg)
        return

    app = MyHeriticApp(initial_model=args.model, restore_sessions=True)
    app.run()


if __name__ == "__main__":
    main()
