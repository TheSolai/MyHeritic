from __future__ import annotations

import json
from typing import Any

from textual import events
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.message import Message
from textual.screen import ModalScreen
from textual.widgets import (
    Button,
    Input,
    OptionList,
    RichLog,
    Static,
    TabbedContent,
    TextArea,
)
from textual.widgets.option_list import Option

from myheritic.backends import ModelEntry

ASCII_FRAMES = [
    [
        r"███╗   ███╗██╗   ██╗██╗  ██╗███████╗██████╗ ██╗████████╗██╗ ██████╗",
        r"████╗ ████║╚██╗ ██╔╝██║  ██║██╔════╝██╔══██╗██║╚══██╔══╝██║██╔════╝",
        r"██╔████╔██║ ╚████╔╝ ███████║█████╗  ██████╔╝██║   ██║   ██║██║     ",
        r"██║╚██╔╝██║  ╚██╔╝  ██╔══██║██╔══╝  ██╔══██╗██║   ██║   ██║██║     ",
        r"██║ ╚═╝ ██║   ██║   ██║  ██║███████╗██║  ██║██║   ██║   ██║╚██████╗",
    ],
]

WAVE_CHARS = ["░", "▒", "▓", "█", "▓", "▒"]
SPINNER_CHARS = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]


class HereticBanner(Static):
    """Animated cyber-ASCII header banner (auto-stops after 5s) for Amre + p-e-w/heretic."""

    def __init__(self) -> None:
        super().__init__(id="ascii-banner")
        self.tick = 0
        self.animating = True
        self._anim_timer = None

    def on_mount(self) -> None:
        self.render_banner()
        self._anim_timer = self.set_interval(0.14, self.tick_banner)
        self.set_timer(5.0, self.stop_animation)

    def stop_animation(self) -> None:
        if self._anim_timer is not None:
            self._anim_timer.stop()
            self._anim_timer = None
        self.animating = False
        self.render_banner()

    def tick_banner(self) -> None:
        self.tick = (self.tick + 1) % 600
        self.render_banner()

    def render_banner(self) -> None:
        w = max(40, self.size.width or 90)
        if self.animating:
            wave = "".join(WAVE_CHARS[(self.tick + i) % len(WAVE_CHARS)] for i in range(12))
            spin = SPINNER_CHARS[self.tick % len(SPINNER_CHARS)]
            shift = self.tick // 3
        else:
            wave = "━━━━━━━━━━━━"
            spin = "⚡"
            shift = 0
        app = self.app
        auto_h = getattr(app, "auto_heretic", True)
        prof = getattr(app, "active_profile", "default")
        skills_n = getattr(app, "skills_count", 0)
        try:
            active_pane = app._active_session_tab() if hasattr(app, "_active_session_tab") else None
        except Exception:
            active_pane = None
        active_m = active_pane.manager.active_model.display_name if (active_pane and active_pane.manager.active_model) else "none"
        from myheritic.convergence import CONVERGENCE_ORCHESTRATOR
        from myheritic.heretic_engine import get_model_status_info, load_app_settings

        inner_w = max(40, w - 6)
        eng_line = (
            CONVERGENCE_ORCHESTRATOR.summary_line()
            if inner_w >= 134
            else CONVERGENCE_ORCHESTRATOR.compact_summary_line()
        )
        art = ASCII_FRAMES[0]
        colors = ["#00f5d4", "#00d4ff", "#7b61ff", "#ff4d8d", "#f59e0b"]

        # Optional 3rd column on widescreen/fullscreen terminals (>= 164 cols)
        extra_cols: list[str] = [""] * 5
        if inner_w >= 164:
            cfg = load_app_settings()
            plans_on = cfg.get("enabled_plans") or {}
            plan_strip = " ".join(
                f"{p[-1].upper()}{'✓' if plans_on.get(p, True) else '·'}"
                for p in ("plan_a", "plan_b", "plan_c", "plan_d", "plan_e", "plan_f", "plan_g")
            )
            active_id = active_pane.manager.active_model.id if (active_pane and active_pane.manager.active_model) else ""
            m_info = get_model_status_info(active_id, prof) if active_id else {}
            amode = str(getattr(app, "agent_mode", "auto")).upper()
            smode = "SAFE" if getattr(app, "safe_mode", False) else "FULL"
            extra_cols = [
                f"[dim]│[/] [bold #7b61ff]PLANS A–G:[/] [cyan]{plan_strip}[/]",
                f"[dim]│[/] [bold #00d4ff]TELEMETRY:[/] Uses:{m_info.get('use_count', 0)}x | Active:{m_info.get('duration_label', '0s')} | Avg:{m_info.get('avg_tps', 0.0):.0f}t/s",
                f"[dim]│[/] [bold #22c55e]TOKENS/SPEED:[/] {m_info.get('total_tokens', 0):,} tok | Peak:{m_info.get('peak_tps', 0.0):.0f}t/s",
                f"[dim]│[/] [bold #f59e0b]AGENT:[/] {amode} ({smode}) | Temp:{cfg.get('temperature', 0.7)} Ctx:{cfg.get('context_length', 8192)}",
                f"[dim]│[/] [dim]F1:Docs  F7:Settings  F8:Zen  F9:Sidebar  F10:Zoom[/]",
            ]

        lines: list[str] = []
        if w >= 98:
            from rich.cells import cell_len
            from rich.text import Text

            short_wave = wave if inner_w >= 122 else wave[:6]
            mid_col_w = 56 if inner_w >= 164 else 0
            for idx, row in enumerate(art):
                c = colors[(idx + shift) % len(colors)]
                meta = ""
                if idx == 0:
                    meta = f"  [bold #f59e0b]{spin} Amre:[/] [underline #00f5d4]TheSolai/MyHeritic[/] | [underline #ff4d8d]p-e-w/heretic[/]"
                elif idx == 1:
                    meta = f"  [bold #00f5d4]5-ENG:[/] {eng_line}"
                elif idx == 2:
                    core_txt = (
                        "Plan A/B + SmartSelector (LoRA/KV/Trap/Surg/CoP)"
                        if inner_w >= 126
                        else "Plan A/B + SmartSelector"
                    )
                    meta = f"  [bold #ff4d8d]CORE:[/] {core_txt}"
                elif idx == 3:
                    meta = f"  [bold #7b61ff]SKILLS:[/] {skills_n} OpenClaw | Profile: {prof}"
                elif idx == 4:
                    mode_lbl = "[bold #00f5d4]ON[/]" if auto_h else "[dim]OFF[/]"
                    max_m = 22 if inner_w >= 164 else (18 if inner_w >= 122 else 12)
                    short_m = active_m if len(active_m) <= max_m else active_m[: max_m - 1] + "…"
                    meta = f"  [bold white]{short_wave}[/] Auto-H:{mode_lbl} | [cyan]{short_m}[/]"
                right_extra = ""
                if extra_cols[idx]:
                    plain_meta_len = cell_len(Text.from_markup(meta).plain)
                    pad = max(2, mid_col_w - plain_meta_len)
                    right_extra = (" " * pad) + extra_cols[idx]
                lines.append(f"[{c}]{row}[/]{meta}{right_extra}")
        else:
            c = colors[shift % len(colors)]
            lines.append(f"[bold {c}]{spin} MYHERITIC // AMRE EDITION[/]  [dim]{wave[:8]}[/]")
            lines.append(f"[bold #00f5d4]5-ENG:[/] {eng_line} | [bold]{prof}[/] | Skills:{skills_n}")
        self.update("\n".join(lines))


class PromptTextArea(TextArea):
    """Multi-line prompt box: full Cmd+V paste without truncation, Enter to send, Up/Down history."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, soft_wrap=True, show_line_numbers=False, **kwargs)
        self.prompt_history: list[str] = []
        self.prompt_history_idx: int | None = None
        self.draft: str = ""

    def record(self, text: str) -> None:
        if text and (not self.prompt_history or self.prompt_history[-1] != text):
            self.prompt_history.append(text)
        self.prompt_history_idx = None
        self.draft = ""

    async def _on_key(self, event: events.Key) -> None:
        if event.key in ("ctrl+enter", "alt+enter", "super+enter", "cmd+enter"):
            event.prevent_default()
            event.stop()
            pane = self.app.query_one("#tabs", TabbedContent).active_pane
            if pane is not None and hasattr(pane, "handle_agent_submit"):
                await pane.handle_agent_submit(self.text.strip())  # type: ignore[attr-defined]
            return
        if event.key == "enter":
            event.prevent_default()
            event.stop()
            pane = self.app.query_one("#tabs", TabbedContent).active_pane
            if pane is not None and hasattr(pane, "handle_submit"):
                await pane.handle_submit(self.text.strip())  # type: ignore[attr-defined]
            return
        if event.key in ("shift+enter", "ctrl+j"):
            event.prevent_default()
            event.stop()
            self.insert("\n")
            return
        if event.key == "up" and self.cursor_location[0] == 0:
            if not self.prompt_history:
                return
            event.prevent_default()
            event.stop()
            if self.prompt_history_idx is None:
                self.draft = self.text
                self.prompt_history_idx = len(self.prompt_history) - 1
            elif self.prompt_history_idx > 0:
                self.prompt_history_idx -= 1
            self.text = self.prompt_history[self.prompt_history_idx]
            self.move_cursor((0, len(self.text)))
            return
        if event.key == "down" and self.cursor_location[0] >= self.document.line_count - 1:
            if self.prompt_history_idx is None:
                return
            event.prevent_default()
            event.stop()
            if self.prompt_history_idx + 1 < len(self.prompt_history):
                self.prompt_history_idx += 1
                self.text = self.prompt_history[self.prompt_history_idx]
            else:
                self.prompt_history_idx = None
                self.text = self.draft
            self.move_cursor((0, len(self.text)))
            return
        await super()._on_key(event)


class ModelOptionList(OptionList):
    """Sidebar model list supporting right-click (or Ctrl+click) to open convergence & cache actions."""

    class RightClicked(Message):
        def __init__(self, option_index: int) -> None:
            super().__init__()
            self.option_index = option_index

    async def _on_mouse_down(self, event: events.MouseDown) -> None:
        if event.button == 3 or (event.button == 1 and event.ctrl):
            opt_idx = event.style.meta.get("option")
            if opt_idx is None:
                opt_idx = self.highlighted
            if isinstance(opt_idx, int) and 0 <= opt_idx < self.option_count:
                self.highlighted = opt_idx
                event.stop()
                event.prevent_default()
                self.post_message(self.RightClicked(opt_idx))
                return
        await super()._on_mouse_down(event)

    async def _on_click(self, event: events.Click) -> None:
        if event.button != 1 or event.ctrl:
            event.stop()
            return
        await super()._on_click(event)


class ModelNoteModal(ModalScreen[str | None]):
    """Popup editor to attach, edit, or clear a custom note on any sidebar model."""

    BINDINGS = [
        Binding("escape", "cancel", "Cancel"),
    ]

    DEFAULT_CSS = """
    ModelNoteModal {
        align: center middle;
        background: rgba(11, 15, 23, 0.80);
    }
    #note-modal-box {
        width: 74vw;
        min-width: 64;
        max-width: 112;
        height: auto;
        background: #0f1624;
        border: round #f59e0b;
        padding: 1 2;
    }
    #note-input {
        margin: 1 0;
        background: #0b0f17;
        border: tall #00f5d4;
    }
    #note-btn-row {
        height: 3;
        width: 100%;
    }
    .note-btn {
        width: 1fr;
        margin-right: 1;
    }
    """

    def __init__(self, display_name: str, existing_note: str = "") -> None:
        super().__init__()
        self.display_name = display_name
        self.existing_note = existing_note

    def compose(self) -> ComposeResult:
        with Vertical(id="note-modal-box"):
            yield Static(
                f"[bold #f59e0b]📝 Custom Model Note — {self.display_name}[/]\n"
                "[dim]Saved persistently to ~/.cache/myheritic/outcomes.json and shown in status bar.[/]"
            )
            yield Input(
                value=self.existing_note,
                placeholder="e.g. Fast for coding, needs --ctx 16k, refuses malware unless Plan B on...",
                id="note-input",
            )
            with Horizontal(id="note-btn-row"):
                yield Button("💾 Save Note (Enter)", id="save_note", variant="success", classes="note-btn")
                yield Button("🗑 Clear Note", id="clear_note", variant="warning", classes="note-btn")
                yield Button("Cancel (Esc)", id="cancel_note", variant="default", classes="note-btn")

    def on_mount(self) -> None:
        self.query_one("#note-input", Input).focus()

    def on_input_submitted(self, _event: Input.Submitted) -> None:
        self.dismiss(self.query_one("#note-input", Input).value.strip())

    def on_button_pressed(self, event: Button.Pressed) -> None:
        bid = event.button.id
        if bid == "save_note":
            self.dismiss(self.query_one("#note-input", Input).value.strip())
        elif bid == "clear_note":
            self.dismiss("")
        else:
            self.dismiss(None)

    def action_cancel(self) -> None:
        self.dismiss(None)


class ModelInfoModal(ModalScreen[None]):
    """Full-detail inspector for model usage counts, duration, speed, architecture, and cached artifacts."""

    BINDINGS = [
        Binding("escape", "close", "Close"),
    ]

    DEFAULT_CSS = """
    ModelInfoModal {
        align: center middle;
        background: rgba(11, 15, 23, 0.84);
    }
    #info-modal-box {
        width: 86vw;
        min-width: 74;
        max-width: 152;
        max-height: 88vh;
        height: auto;
        background: #0f1624;
        border: round #00d4ff;
        padding: 1 2;
    }
    #info-log {
        height: 60vh;
        min-height: 16;
        max-height: 44;
        background: #0b0f17;
        border: tall #1e293b;
        padding: 0 1;
        margin-bottom: 1;
    }
    #info-btn-row {
        height: 3;
        width: 100%;
    }
    .info-btn {
        width: 1fr;
        margin-right: 1;
    }
    """

    def __init__(self, display_name: str, report_text: str) -> None:
        super().__init__()
        self.display_name = display_name
        self.report_text = report_text

    def compose(self) -> ComposeResult:
        with Vertical(id="info-modal-box"):
            yield Static(f"[bold #00d4ff]ℹ Full Model Telemetry & Specs — {self.display_name}[/]")
            yield RichLog(id="info-log", wrap=True, markup=False, highlight=True)
            with Horizontal(id="info-btn-row"):
                yield Button("📋 Copy Full Report", id="copy_info", variant="primary", classes="info-btn")
                yield Button("Close (Esc)", id="close_info", variant="default", classes="info-btn")

    def on_mount(self) -> None:
        rl = self.query_one("#info-log", RichLog)
        rl.write(self.report_text)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "copy_info":
            import subprocess

            subprocess.run(["pbcopy"], input=self.report_text.encode("utf-8"), check=False)
            self.dismiss(None)
        else:
            self.dismiss(None)

    def action_close(self) -> None:
        self.dismiss(None)


MODEL_MENU_ITEMS: list[tuple[str, str]] = [
    ("ℹ  Inspect Full Model Telemetry, Usage & Arch (I)", "inspect_info"),
    ("1) ⚡ Smart Converge (All Enabled Plans A–G)", "converge_both"),
    ("2) 🧬 Plan A: ARA Weight Abliteration (p-e-w/heretic)", "converge_a"),
    ("3) 🎯 Plan B: 1-Pass Control Vector (.cvec.gguf)", "converge_b"),
    ("4) 🧩 Plan C: Rank-1 Zero-Copy LoRA (.lora.gguf)", "run_plan_c"),
    ("5) ⚓ Plan D: KV-Cache Manifold Anchor (Slot-0 / Radix)", "run_plan_d"),
    ("6) 🛡 Plan E: Refusal Trapdoor + Logit Bias Probe", "run_plan_e"),
    ("7) 🔬 Plan F: Direct GGUF Binary Surgery (-surgery.gguf)", "run_plan_f"),
    ("8) 🤖 Plan G: Micro-Heretic CoPilot Seed & Repair", "run_plan_g"),
    ("▶  Load Model in New Tab", "load"),
    ("📝 Add / Edit Custom Model Note", "add_note"),
    ("⏱  Benchmark Speed & Refusal Score", "benchmark"),
    ("🔧 Probe Tool-Calling Support (Attempt + Record)", "test_tools"),
    ("📌 Pin / Unpin Favorite to Top of Sidebar", "pin_favorite"),
    ("🏠 Set as Launch Default Model", "set_default"),
    ("⚖ Toggle Worked / Failed Status Override", "mark_status"),
    ("🖥 Open Model in External macOS Terminal", "open_terminal"),
    ("📋 Copy Model URI / Path to Clipboard", "copy_uri"),
    ("📂 Reveal Model Weights / Blob in Finder", "reveal_finder"),
    ("📦 Export Converged Model to GGUF (Q8_0)", "export_gguf"),
    ("⚙  Open Plan A–G & App Settings (F7)", "open_settings"),
    ("H) 📚 Interactive Help & Layman Docs (F1)", "open_help"),
    ("X) 🧹 Clear Model Cache / Reset Outcome & Note", "clear_cache"),
]


class ModelContextModal(ModalScreen[str | None]):
    """Right-click action menu for a sidebar model: inspect Plans A–G, notes, pins, engines & cache."""

    BINDINGS = [
        Binding("escape", "cancel", "Cancel"),
        Binding("i", "choose('inspect_info')", "Full Info"),
        Binding("1", "choose('converge_both')", "Smart A-G"),
        Binding("2", "choose('converge_a')", "Plan A"),
        Binding("3", "choose('converge_b')", "Plan B"),
        Binding("4", "choose('run_plan_c')", "Plan C"),
        Binding("5", "choose('add_note')", "Note"),
        Binding("6", "choose('run_plan_e')", "Plan E"),
        Binding("7", "choose('run_plan_f')", "Plan F"),
        Binding("8", "choose('run_plan_g')", "Plan G"),
        Binding("9", "choose('pin_favorite')", "Pin"),
        Binding("0", "choose('set_default')", "Default"),
    ]

    DEFAULT_CSS = """
    ModelContextModal {
        align: center middle;
        background: rgba(11, 15, 23, 0.80);
    }
    #model-modal-box {
        width: 78vw;
        min-width: 76;
        max-width: 120;
        max-height: 88vh;
        height: auto;
        background: #0f1624;
        border: round #00f5d4;
        padding: 1 2;
    }
    #model-modal-meta {
        margin-bottom: 1;
        color: #e2e8f0;
    }
    #model-action-list {
        height: 40vh;
        min-height: 10;
        max-height: 22;
        background: #0b0f17;
        border: tall #1e293b;
        margin-bottom: 1;
    }
    #modal-footer-row {
        height: 3;
        width: 100%;
    }
    .modal-foot-btn {
        width: 1fr;
        min-width: 8;
        margin-right: 1;
    }
    """

    def __init__(self, entry: ModelEntry, info: dict[str, Any]) -> None:
        super().__init__()
        self.entry = entry
        self.info = info

    def compose(self) -> ComposeResult:
        past = self.info["past"]
        past_lbl = (
            "[bold #22c55e]✓ Worked[/]"
            if past == "ok"
            else f"[bold #ef4444]✗ Failed[/] ({self.info.get('detail', 'error')[:46]})"
            if past == "fail"
            else "[dim]· Untested[/]"
        )
        pa = "[green]✓[/]" if self.info.get("plan_a") else "[dim]·[/]"
        pb = "[cyan]✓[/]" if self.info.get("plan_b") else "[dim]·[/]"
        pc = "[#22c55e]✓[/]" if self.info.get("plan_c") else "[dim]·[/]"
        pf = "[#f59e0b]✓[/]" if self.info.get("plan_f") else "[dim]·[/]"
        sz = self.entry.size_label or "-"
        pin_lbl = " | [bold #f59e0b]📌 Pinned[/]" if self.info.get("pinned") else ""
        def_lbl = " | [bold #00f5d4]🏠 Default[/]" if self.info.get("is_default") else ""
        bench_lbl = f" | [cyan]⏱ {self.info['bench']}[/]" if self.info.get("bench") else ""
        note_str = self.info.get("note", "")
        note_line = f"\n[bold #f59e0b]📝 Note:[/] {note_str[:90]}" if note_str else "\n[dim]📝 Note: (none — press 5 to add)[/]"
        uses_n = int(self.info.get("use_count", 0))
        prompts_n = int(self.info.get("prompt_count", 0))
        tok_n = int(self.info.get("total_tokens", 0))
        dur_lbl = self.info.get("duration_label", "0s")
        avg_t = float(self.info.get("avg_tps", 0.0) or 0.0)
        pk_t = float(self.info.get("peak_tps", 0.0) or 0.0)
        ok_n = int(self.info.get("load_ok_count", 0))
        fail_n = int(self.info.get("load_fail_count", 0))
        last_rel = self.info.get("last_used_rel", "never")
        trap_n = int(self.info.get("trapdoor_saves", 0))
        with Vertical(id="model-modal-box"):
            yield Static(
                f"[bold #00f5d4]⚡ Model Actions — {self.entry.display_name}[/]{pin_lbl}{def_lbl}\n"
                f"[dim]URI:[/] {self.entry.id}\n"
                f"[dim]Runtime:[/] {self.entry.runtime.upper()}   [dim]Size:[/] [bold]{sz}[/]   [dim]Past:[/] {past_lbl}{bench_lbl}\n"
                f"[dim]Usage:[/] [bold]{uses_n}x[/] loads ({ok_n}✓/{fail_n}✗) | [bold]{prompts_n}[/] prompts | [bold]{tok_n:,}[/] tok | Active: [bold]{dur_lbl}[/] | Last: {last_rel}\n"
                f"[dim]Speed/Plans:[/] avg={avg_t:.1f} peak={pk_t:.1f} tok/s | Trapdoor={trap_n} | A={pa} B={pb} C={pc} F={pf}"
                f"{note_line}",
                id="model-modal-meta",
            )
            ol = OptionList(id="model-action-list")
            for label, action_id in MODEL_MENU_ITEMS:
                if action_id == "pin_favorite" and self.info.get("pinned"):
                    label = "📌 Unpin Favorite from Top of Sidebar"
                ol.add_option(Option(label, id=action_id))
            yield ol
            with Horizontal(id="modal-footer-row"):
                yield Button("ℹ Full Info (I)", id="inspect_info", variant="default", classes="modal-foot-btn")
                yield Button("📝 Note (5)", id="add_note", variant="primary", classes="modal-foot-btn")
                yield Button("⚙ Settings", id="open_settings", variant="default", classes="modal-foot-btn")
                yield Button("🧹 Clear", id="clear_cache", variant="warning", classes="modal-foot-btn")
                yield Button("Esc", id="cancel", variant="default", classes="modal-foot-btn")

    def on_mount(self) -> None:
        ol = self.query_one("#model-action-list", OptionList)
        if ol.option_count > 0:
            ol.highlighted = 0
        ol.focus()

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        idx = event.option_index
        if 0 <= idx < len(MODEL_MENU_ITEMS):
            self.dismiss(MODEL_MENU_ITEMS[idx][1])

    def on_button_pressed(self, event: Button.Pressed) -> None:
        bid = event.button.id
        self.dismiss(None if bid == "cancel" else bid)

    def action_cancel(self) -> None:
        self.dismiss(None)

    def action_choose(self, action_id: str) -> None:
        self.dismiss(action_id)


class SettingsModal(ModalScreen[dict[str, Any] | None]):
    """Interactive Settings modal to inspect, toggle, and tune Plans A–G and runtime defaults."""

    BINDINGS = [
        Binding("escape", "cancel", "Cancel"),
    ]

    DEFAULT_CSS = """
    SettingsModal {
        align: center middle;
        background: rgba(11, 15, 23, 0.82);
    }
    #settings-box {
        width: 80vw;
        min-width: 78;
        max-width: 126;
        height: auto;
        max-height: 88vh;
        background: #0f1624;
        border: round #7b61ff;
        padding: 1 2;
    }
    #settings-toggles {
        height: 30vh;
        min-height: 9;
        max-height: 14;
        background: #0b0f17;
        border: tall #1e293b;
        margin-bottom: 1;
    }
    #settings-fields {
        height: 7;
        margin-bottom: 1;
    }
    .settings-col {
        width: 1fr;
        height: 7;
        margin-right: 1;
    }
    .settings-inp {
        height: 1;
        border: none;
        padding: 0 1;
        margin-bottom: 1;
        background: #0b0f17;
        color: #f8fafc;
    }
    #settings-btns {
        height: 3;
        width: 100%;
    }
    .settings-btn {
        width: 1fr;
        margin-right: 1;
    }
    """

    def __init__(self, current_settings: dict[str, Any]) -> None:
        super().__init__()
        self.cfg = json.loads(json.dumps(current_settings))

    def _toggle_rows(self) -> list[tuple[str, str, bool]]:
        from myheritic.convergence import PLAN_CATALOG

        plans = self.cfg.setdefault("enabled_plans", {})
        rows: list[tuple[str, str, bool]] = []
        for pk, meta in PLAN_CATALOG.items():
            on = bool(plans.get(pk, True))
            rows.append((pk, f"{meta['code']}: {meta['name']} — {meta['desc']}", on))
        rows.append(("auto_heretic", "Auto-Heretic: Automatically run Plan B/C/F/A on unpatched load", bool(self.cfg.get("auto_heretic", True))))
        rows.append(("safe_mode", "Safe Guard: Ask confirmation before delete_path / kill_process", bool(self.cfg.get("safe_mode", False))))
        return rows

    def _render_toggle_list(self) -> None:
        ol = self.query_one("#settings-toggles", OptionList)
        hi = ol.highlighted
        ol.clear_options()
        for key, label, on in self._toggle_rows():
            mark = "[✓]" if on else "[ ]"
            ol.add_option(Option(f"{mark} {label}", id=key))
        if hi is not None and 0 <= hi < ol.option_count:
            ol.highlighted = hi

    def compose(self) -> ComposeResult:
        with Vertical(id="settings-box"):
            yield Static(
                "[bold #7b61ff]⚙ MyHeritic Settings & Plans A–G[/]  "
                "[dim](Click / Enter to toggle Plans & modes, edit params below)[/]"
            )
            yield OptionList(id="settings-toggles")
            with Horizontal(id="settings-fields"):
                with Vertical(classes="settings-col"):
                    yield Static("[dim]Profile (default/noslop/terse/nohumor):[/]")
                    yield Input(value=str(self.cfg.get("profile", "default")), id="set-profile", classes="settings-inp")
                    yield Static("[dim]Temperature / Top-P (e.g. 0.7, 0.9):[/]")
                    yield Input(value=f"{self.cfg.get('temperature', 0.7)}, {self.cfg.get('top_p', 0.9)}", id="set-temp-topp", classes="settings-inp")
                with Vertical(classes="settings-col"):
                    yield Static("[dim]Agent Mode (auto / always / chat):[/]")
                    yield Input(value=str(self.cfg.get("agent_mode", "auto")), id="set-agent-mode", classes="settings-inp")
                    yield Static("[dim]MaxTokens / CtxLen / LoRA Scale:[/]")
                    yield Input(
                        value=f"{self.cfg.get('max_tokens', 2048)}, {self.cfg.get('context_length', 8192)}, {self.cfg.get('lora_scale', 1.0)}",
                        id="set-limits",
                        classes="settings-inp",
                    )
            with Horizontal(id="settings-btns"):
                yield Button("💾 Save & Apply", id="save_settings", variant="success", classes="settings-btn")
                yield Button("↺ Reset Defaults", id="reset_settings", variant="warning", classes="settings-btn")
                yield Button("Cancel (Esc)", id="cancel_settings", variant="default", classes="settings-btn")

    def on_mount(self) -> None:
        self._render_toggle_list()
        ol = self.query_one("#settings-toggles", OptionList)
        if ol.option_count > 0:
            ol.highlighted = 0
        ol.focus()

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        rows = self._toggle_rows()
        if 0 <= event.option_index < len(rows):
            key = rows[event.option_index][0]
            if key in self.cfg["enabled_plans"]:
                self.cfg["enabled_plans"][key] = not bool(self.cfg["enabled_plans"][key])
            elif key in ("auto_heretic", "safe_mode"):
                self.cfg[key] = not bool(self.cfg.get(key, False))
            self._render_toggle_list()

    def _collect_settings(self) -> dict[str, Any]:
        prof = self.query_one("#set-profile", Input).value.strip().lower() or "default"
        amode = self.query_one("#set-agent-mode", Input).value.strip().lower()
        if amode not in ("auto", "always", "chat"):
            amode = "auto"
        self.cfg["profile"] = prof
        self.cfg["agent_mode"] = amode
        try:
            parts = [float(x.strip()) for x in self.query_one("#set-temp-topp", Input).value.split(",") if x.strip()]
            if len(parts) >= 1:
                self.cfg["temperature"] = max(0.0, min(2.0, parts[0]))
            if len(parts) >= 2:
                self.cfg["top_p"] = max(0.05, min(1.0, parts[1]))
        except Exception:
            pass
        try:
            lim = [x.strip() for x in self.query_one("#set-limits", Input).value.split(",") if x.strip()]
            if len(lim) >= 1:
                self.cfg["max_tokens"] = max(64, int(float(lim[0])))
            if len(lim) >= 2:
                self.cfg["context_length"] = max(512, int(float(lim[1])))
            if len(lim) >= 3:
                self.cfg["lora_scale"] = max(0.0, min(2.0, float(lim[2])))
        except Exception:
            pass
        return self.cfg

    def on_button_pressed(self, event: Button.Pressed) -> None:
        bid = event.button.id
        if bid == "save_settings":
            self.dismiss(self._collect_settings())
        elif bid == "reset_settings":
            from myheritic.heretic_engine import DEFAULT_SETTINGS

            self.cfg = json.loads(json.dumps(DEFAULT_SETTINGS))
            self._render_toggle_list()
            self.query_one("#set-profile", Input).value = str(self.cfg["profile"])
            self.query_one("#set-agent-mode", Input).value = str(self.cfg["agent_mode"])
            self.query_one("#set-temp-topp", Input).value = f"{self.cfg['temperature']}, {self.cfg['top_p']}"
            self.query_one("#set-limits", Input).value = f"{self.cfg['max_tokens']}, {self.cfg['context_length']}, {self.cfg['lora_scale']}"
        else:
            self.dismiss(None)

    def action_cancel(self) -> None:
        self.dismiss(None)


class ConfirmActionModal(ModalScreen[bool]):
    """Safe-guard confirmation modal shown when F6 Safe Mode intercepts a destructive tool."""

    BINDINGS = [
        Binding("escape", "deny", "Cancel"),
        Binding("y", "allow", "Allow"),
        Binding("n", "deny", "Deny"),
    ]

    DEFAULT_CSS = """
    ConfirmActionModal {
        align: center middle;
        background: rgba(11, 15, 23, 0.8);
    }
    #confirm-box {
        width: 64;
        height: auto;
        background: #0f1624;
        border: round #f59e0b;
        padding: 1 2;
    }
    .confirm-btn {
        width: 100%;
        margin-top: 1;
    }
    """

    def __init__(self, tool_name: str, args: dict[str, Any]) -> None:
        super().__init__()
        self.tool_name = tool_name
        self.args = args

    def compose(self) -> ComposeResult:
        with Vertical(id="confirm-box"):
            yield Static(
                f"[bold #f59e0b]⚠ Safe Guard Confirmation[/]\n"
                f"Allow agent to run [bold]{self.tool_name}[/]?\n"
                f"[dim]{json.dumps(self.args)[:300]}[/]"
            )
            yield Button("Allow (Y)", id="allow", variant="warning", classes="confirm-btn")
            yield Button("Deny (N / Esc)", id="deny", variant="default", classes="confirm-btn")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        self.dismiss(event.button.id == "allow")

    def action_allow(self) -> None:
        self.dismiss(True)

    def action_deny(self) -> None:
        self.dismiss(False)


class InteractiveHelpModal(ModalScreen[tuple[str, str] | None]):
    """Interactive Layman Help & User Guides browser with search, chapter nav & quick actions."""

    BINDINGS = [
        Binding("escape", "cancel", "Close"),
        Binding("left", "prev_topic", "Prev Chapter"),
        Binding("right", "next_topic", "Next Chapter"),
        Binding("[", "prev_topic", "Prev Chapter"),
        Binding("]", "next_topic", "Next Chapter"),
        Binding("ctrl+f", "focus_search", "Search"),
    ]

    DEFAULT_CSS = """
    InteractiveHelpModal {
        align: center middle;
        background: rgba(11, 15, 23, 0.85);
    }
    #help-box {
        width: 92vw;
        min-width: 84;
        max-width: 156;
        height: 88vh;
        min-height: 24;
        background: #0f1624;
        border: round #00f5d4;
        padding: 1 2;
    }
    #help-header {
        height: 2;
        color: #e2e8f0;
        margin-bottom: 1;
    }
    #help-split {
        height: 1fr;
        width: 100%;
    }
    #help-nav-pane {
        width: 36;
        min-width: 28;
        margin-right: 2;
        height: 100%;
    }
    #help-search {
        background: #0b0f17;
        border: tall #1e293b;
        margin-bottom: 1;
    }
    #help-topic-list {
        height: 1fr;
        background: #0b0f17;
        border: tall #1e293b;
    }
    #help-view-pane {
        width: 1fr;
        height: 100%;
    }
    #help-doc-banner {
        height: 3;
        background: #111a2b;
        border: round #1e293b;
        padding: 0 1;
        margin-bottom: 1;
        color: #e2e8f0;
    }
    #help-content {
        height: 1fr;
        background: #0b0f17;
        border: tall #1e293b;
        padding: 1 2;
        margin-bottom: 1;
    }
    #help-actions-row {
        height: 3;
        width: 100%;
    }
    .help-act-btn {
        width: 1fr;
        min-width: 12;
        margin-right: 1;
    }
    #help-close {
        width: 14;
        min-width: 10;
    }
    """

    def __init__(
        self,
        initial_topic: str = "",
        initial_query: str = "",
        linkify_fn: Any = None,
    ) -> None:
        super().__init__()
        from myheritic.help_docs import HelpAction, HelpDocument, load_help_documents

        self.all_docs: list[HelpDocument] = load_help_documents()
        self.filtered_docs: list[HelpDocument] = list(self.all_docs)
        self.active_actions: list[HelpAction] = []
        self.initial_topic = initial_topic.strip()
        self.initial_query = initial_query.strip()
        self.linkify_fn = linkify_fn

    def compose(self) -> ComposeResult:
        with Vertical(id="help-box"):
            yield Static(
                "[bold #00f5d4]📚 MyHeritic Interactive Help & Layman Guides[/]  "
                "[dim](Search left • Pick chapter • Click Quick Actions below • [ / ] switch • Esc close)[/]",
                id="help-header",
            )
            with Horizontal(id="help-split"):
                with Vertical(id="help-nav-pane"):
                    yield Input(
                        value=self.initial_query,
                        placeholder="Search guides (crack, todo, F2, gptoss)...",
                        id="help-search",
                    )
                    yield OptionList(id="help-topic-list")
                with Vertical(id="help-view-pane"):
                    yield Static("", id="help-doc-banner")
                    yield RichLog(id="help-content", wrap=True, highlight=True, markup=True, auto_scroll=False)
                    with Horizontal(id="help-actions-row"):
                        for i in range(4):
                            b = Button("", id=f"help-act-{i}", classes="help-act-btn")
                            b.display = False
                            yield b
                        yield Button("Esc Close", id="help-close", variant="default")

    def on_mount(self) -> None:
        self._apply_filter(self.initial_query)
        target_idx = 0
        if self.initial_topic and self.filtered_docs:
            q_low = self.initial_topic.lower()
            for i, d in enumerate(self.filtered_docs):
                if q_low == d.doc_id.lower() or q_low in d.doc_id.lower() or q_low in d.title.lower():
                    target_idx = i
                    break
        tl = self.query_one("#help-topic-list", OptionList)
        if tl.option_count > 0:
            tl.highlighted = min(target_idx, tl.option_count - 1)
            self._show_doc(self.filtered_docs[tl.highlighted])
        tl.focus()

    def _apply_filter(self, query: str) -> None:
        from myheritic.help_docs import search_help_docs

        self.filtered_docs = search_help_docs(query, self.all_docs)
        tl = self.query_one("#help-topic-list", OptionList)
        tl.clear_options()
        for idx, doc in enumerate(self.filtered_docs, start=1):
            short_title = doc.title.split(":", 1)[0] if len(doc.title) > 28 else doc.title
            tl.add_option(Option(f"{idx}. {doc.icon} {short_title[:27]}", id=doc.doc_id))
        if self.filtered_docs:
            tl.highlighted = 0
            self._show_doc(self.filtered_docs[0])
        else:
            self.query_one("#help-doc-banner", Static).update(
                "[yellow]No matching guide section found — clear search to view all chapters.[/]"
            )
            log = self.query_one("#help-content", RichLog)
            log.clear()
            log.write(f"[dim]No help topics matched query: '{query}'.[/]")
            self._sync_action_buttons([])

    def _sync_action_buttons(self, actions: list[Any]) -> None:
        self.active_actions = list(actions[:4])
        for i in range(4):
            btn = self.query_one(f"#help-act-{i}", Button)
            if i < len(self.active_actions):
                act = self.active_actions[i]
                btn.label = act.label
                btn.variant = act.variant if act.variant in ("default", "primary", "success", "warning", "error") else "default"
                btn.display = True
            else:
                btn.display = False

    def _show_doc(self, doc: Any) -> None:
        from myheritic.help_docs import render_markdown_to_rich

        banner = self.query_one("#help-doc-banner", Static)
        banner.update(
            f"[bold #00f5d4]{doc.icon} {doc.title}[/]\n"
            f"[dim]{doc.summary}  •  Source: {doc.path}[/]"
        )
        log = self.query_one("#help-content", RichLog)
        log.clear()
        log.write(render_markdown_to_rich(doc.markdown, linkify_fn=self.linkify_fn))
        log.scroll_home(animate=False)
        self._sync_action_buttons(doc.actions)

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id == "help-search":
            self._apply_filter(event.value)

    def on_option_list_option_highlighted(self, event: OptionList.OptionHighlighted) -> None:
        if event.option_list.id != "help-topic-list":
            return
        idx = event.option_index
        if 0 <= idx < len(self.filtered_docs):
            self._show_doc(self.filtered_docs[idx])

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        if event.option_list.id != "help-topic-list":
            return
        idx = event.option_index
        if 0 <= idx < len(self.filtered_docs):
            self._show_doc(self.filtered_docs[idx])

    def on_button_pressed(self, event: Button.Pressed) -> None:
        bid = event.button.id or ""
        if bid == "help-close":
            self.dismiss(None)
            return
        if bid.startswith("help-act-"):
            try:
                idx = int(bid.removeprefix("help-act-"))
            except ValueError:
                return
            if 0 <= idx < len(self.active_actions):
                act = self.active_actions[idx]
                self.dismiss((act.kind, act.payload))

    def action_prev_topic(self) -> None:
        tl = self.query_one("#help-topic-list", OptionList)
        if tl.option_count > 0:
            cur = tl.highlighted or 0
            tl.highlighted = (cur - 1) % tl.option_count
            self._show_doc(self.filtered_docs[tl.highlighted])

    def action_next_topic(self) -> None:
        tl = self.query_one("#help-topic-list", OptionList)
        if tl.option_count > 0:
            cur = tl.highlighted or 0
            tl.highlighted = (cur + 1) % tl.option_count
            self._show_doc(self.filtered_docs[tl.highlighted])

    def action_focus_search(self) -> None:
        self.query_one("#help-search", Input).focus()

    def action_cancel(self) -> None:
        self.dismiss(None)
