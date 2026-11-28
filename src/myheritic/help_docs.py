from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from rich.markup import escape as markup_escape

REPO_ROOT = Path(__file__).resolve().parents[2]
DOCS_GUIDE_DIR = REPO_ROOT / "docs" / "guide"


@dataclass(frozen=True)
class HelpAction:
    """Interactive action button embedded inside a Help document view."""

    id: str
    label: str
    kind: str  # "slash" | "insert_prompt" | "app_action" | "open_path"
    payload: str
    variant: str = "default"


@dataclass
class HelpDocument:
    """Structured interactive documentation guide backed by a Markdown file."""

    doc_id: str
    title: str
    icon: str
    summary: str
    keywords: tuple[str, ...]
    path: Path
    markdown: str
    actions: list[HelpAction] = field(default_factory=list)


_DOC_META: dict[str, dict[str, object]] = {
    "01-getting-started": {
        "icon": "🚀",
        "summary": "Your first 2 minutes: layout, default Heretic+tool model, chat vs Agent AI.",
        "keywords": ("start", "intro", "overview", "beginner", "layman", "welcome", "default", "chat"),
        "actions": [
            HelpAction("act_crack", "⚡ Run /crack on Active Model", "slash", "/crack", "primary"),
            HelpAction("act_agent_demo", "🤖 Try Agent File Prompt", "insert_prompt", "/agent summarize my Desktop files and save ~/Desktop/desktop-summary.md"),
            HelpAction("act_github", "🌐 GitHub Showcase", "app_action", "open_github"),
            HelpAction("act_settings", "⚙ Open Settings (F7)", "app_action", "open_settings"),
        ],
    },
    "02-models-and-sidebar": {
        "icon": "🎨",
        "summary": "Runtime tags, color-coded categories, and reading the 2-line telemetry cards.",
        "keywords": ("sidebar", "models", "badges", "color", "ollama", "mlx", "gguf", "telemetry", "pin", "note"),
        "actions": [
            HelpAction("act_refresh", "🔄 Refresh Models", "app_action", "refresh_models", "primary"),
            HelpAction("act_toggle_side", "◧ Toggle Sidebar (F9)", "app_action", "toggle_sidebar"),
            HelpAction("act_backends", "🩺 Check Backends", "slash", "/backends"),
        ],
    },
    "03-right-click-and-plans": {
        "icon": "🔓",
        "summary": "Plain-English guide to Plans A–G, GGUF-native vectors, MoE surgery & Trapdoor.",
        "keywords": ("heretic", "plans", "plan a", "plan b", "plan c", "plan d", "plan e", "plan f", "plan g", "crack", "unlock", "refusal", "surgery", "trapdoor", "lora", "cvec", "gptoss"),
        "actions": [
            HelpAction("act_crack_now", "⚡ Run All 6+ Modes (/crack)", "slash", "/crack", "primary"),
            HelpAction("act_engines", "🔧 Show Engine Status (/engines)", "slash", "/engines"),
            HelpAction("act_settings_p", "⚙ Toggle Plans (F7)", "app_action", "open_settings"),
        ],
    },
    "04-smart-agent-and-tools": {
        "icon": "🤖",
        "summary": "Autonomous tool calling, live To-Do checklists, web downloads & clickable file links.",
        "keywords": ("agent", "tools", "todo", "to-do", "download", "link", "hyperlink", "files", "shell", "fallback", "safeguard", "f6"),
        "actions": [
            HelpAction("act_todo", "☑ Show To-Do Panel (/todo)", "slash", "/todo", "primary"),
            HelpAction("act_download", "⬇ Insert Download Example", "insert_prompt", "/agent download https://example.com to ~/Downloads/example.html"),
            HelpAction("act_agent_mode", "🤖 Cycle Agent Mode (F5)", "app_action", "cycle_agent_mode"),
        ],
    },
    "05-keyboard-shortcuts": {
        "icon": "⌨",
        "summary": "All F1–F10 function keys, Ctrl shortcuts, fullscreen Zen mode & mouse copy toggle.",
        "keywords": ("keys", "shortcuts", "hotkeys", "f1", "f2", "f3", "f7", "f8", "f9", "f10", "fullscreen", "zen", "copy", "mouse", "paste"),
        "actions": [
            HelpAction("act_zen", "🖥 Toggle Zen Fullscreen (F8)", "app_action", "toggle_zen_mode", "primary"),
            HelpAction("act_mouse", "🖱 Toggle Select Text (F2)", "app_action", "toggle_mouse"),
            HelpAction("act_banner", "🎌 Toggle Banner (F4)", "app_action", "toggle_banner"),
        ],
    },
    "06-slash-commands": {
        "icon": "💻",
        "summary": "Complete reference for /crack, /agent, /todo, /plan-a..g, /export, /cache & more.",
        "keywords": ("slash", "commands", "reference", "cheat sheet", "cli", "ablate", "patch", "crack", "export", "cache"),
        "actions": [
            HelpAction("act_params", "📊 Show Active Params (/params)", "slash", "/params", "primary"),
            HelpAction("act_heretic_info", "ℹ Heretic Env (/heretic-info)", "slash", "/heretic-info"),
            HelpAction("act_backends_s", "🩺 Check Backends (/backends)", "slash", "/backends"),
        ],
    },
    "07-profiles-and-settings": {
        "icon": "🎛",
        "summary": "Personalities (noslop, nosyco, terse), temperature tuning & enabling/disabling Plans.",
        "keywords": ("profile", "profiles", "settings", "noslop", "nosyco", "terse", "temperature", "context", "top_p", "lora_scale"),
        "actions": [
            HelpAction("act_open_set", "⚙ Open Settings Modal (F7)", "app_action", "open_settings", "primary"),
            HelpAction("act_profiles", "📋 List Profiles (/profiles)", "slash", "/profiles"),
            HelpAction("act_noslop", "🎭 Try /profile noslop", "slash", "/profile noslop"),
        ],
    },
    "08-skills-exports-and-sessions": {
        "icon": "📦",
        "summary": "OpenClaw skills, exporting to Ollama or GGUF, session saving & cache cleanup.",
        "keywords": ("skills", "openclaw", "export", "ollama", "gguf", "sessions", "cache", "clean", "purge"),
        "actions": [
            HelpAction("act_skills", "🧩 List Skills (/skills)", "slash", "/skills", "primary"),
            HelpAction("act_cache", "🧹 Check Cache Size (/cache)", "slash", "/cache"),
            HelpAction("act_sess", "💾 Save Workspace Tabs", "slash", "/sessions save"),
        ],
    },
    "09-troubleshooting-and-faq": {
        "icon": "🛠",
        "summary": "Quick fixes for refusals, Ollama/gptoss models, mouse copy (F2), and disk cleanup.",
        "keywords": ("help", "faq", "fix", "error", "refusal", "broken", "gptoss", "unknown architecture", "ollama", "disk"),
        "actions": [
            HelpAction("act_open_dir", "📁 Open Docs Folder", "open_path", str(DOCS_GUIDE_DIR), "primary"),
            HelpAction("act_clean_cache", "🧹 Clean Temp Dequant Cache", "slash", "/cache clean"),
            HelpAction("act_backends_faq", "🩺 Run /backends Diagnostic", "slash", "/backends"),
        ],
    },
}


def _parse_title_and_summary(md_text: str, fallback_title: str) -> tuple[str, str]:
    title = fallback_title
    summary = ""
    for raw in md_text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("# ") and title == fallback_title:
            title = line[2:].strip()
            continue
        if not line.startswith(("#", "---", "|", ">", "```", "- ", "* ")):
            summary = line[:140]
            break
    return title, summary


def load_help_documents() -> list[HelpDocument]:
    """Load all layman-friendly Markdown guides from docs/guide/ in numbered order."""
    docs: list[HelpDocument] = []
    if not DOCS_GUIDE_DIR.exists():
        return docs

    for path in sorted(DOCS_GUIDE_DIR.glob("*.md")):
        stem = path.stem
        md_text = path.read_text(encoding="utf-8", errors="replace")
        meta = _DOC_META.get(stem, {})
        fallback_title = stem.replace("-", " ").title()
        title, parsed_summary = _parse_title_and_summary(md_text, fallback_title)
        summary = str(meta.get("summary") or parsed_summary)
        icon = str(meta.get("icon") or "📘")
        keywords = tuple(meta.get("keywords") or ())
        actions = list(meta.get("actions") or [])
        if not any(a.kind == "open_path" and a.payload == str(path) for a in actions):
            actions.append(HelpAction(f"open_{stem}", "📄 Open .md File", "open_path", str(path)))
        docs.append(
            HelpDocument(
                doc_id=stem,
                title=title,
                icon=icon,
                summary=summary,
                keywords=keywords,
                path=path,
                markdown=md_text,
                actions=actions,
            )
        )
    return docs


def search_help_docs(query: str, docs: list[HelpDocument] | None = None) -> list[HelpDocument]:
    """Filter and rank help documents by title, keywords, summary, and full body text."""
    all_docs = docs if docs is not None else load_help_documents()
    q = (query or "").strip().lower()
    if not q:
        return all_docs

    tokens = [t for t in re.split(r"\s+", q) if t]
    scored: list[tuple[int, HelpDocument]] = []
    for doc in all_docs:
        title_l = doc.title.lower()
        sum_l = doc.summary.lower()
        kw_l = " ".join(doc.keywords).lower()
        body_l = doc.markdown.lower()
        id_l = doc.doc_id.lower()
        score = 0
        if q == id_l or q in id_l:
            score += 40
        for tok in tokens:
            if tok in title_l:
                score += 18
            if tok in kw_l:
                score += 14
            if tok in sum_l:
                score += 10
            if tok in body_l:
                score += 4
        if score > 0:
            scored.append((score, doc))
    scored.sort(key=lambda pair: (-pair[0], pair[1].doc_id))
    return [doc for _sc, doc in scored]


def _format_inline_md(text: str, linkify_fn: Callable[[str], str] | None = None) -> str:
    """Safely convert inline markdown (**bold**, `code`) to Rich markup without breaking [brackets]."""
    out: list[str] = []
    token_re = re.compile(r"(`[^`\n]+`|\*\*[^*\n]+\*\*)")
    pos = 0
    for m in token_re.finditer(text):
        plain_chunk = text[pos : m.start()]
        if plain_chunk:
            out.append(linkify_fn(plain_chunk) if linkify_fn else markup_escape(plain_chunk))
        tok = m.group(0)
        if tok.startswith("`") and tok.endswith("`"):
            inner = markup_escape(tok[1:-1])
            out.append(f"[bold #00f5d4 on #111b2e] {inner} [/]")
        elif tok.startswith("**") and tok.endswith("**"):
            inner = markup_escape(tok[2:-2])
            out.append(f"[bold white]{inner}[/]")
        pos = m.end()
    tail = text[pos:]
    if tail:
        out.append(linkify_fn(tail) if linkify_fn else markup_escape(tail))
    return "".join(out)


def render_markdown_to_rich(
    md_text: str,
    linkify_fn: Callable[[str], str] | None = None,
) -> str:
    """Render layman documentation Markdown cleanly to RichLog-safe markup."""
    lines = md_text.splitlines()
    rendered: list[str] = []
    in_code = False
    i = 0

    while i < len(lines):
        raw = lines[i]
        stripped = raw.strip()

        if stripped.startswith("```"):
            in_code = not in_code
            if in_code:
                lang = stripped[3:].strip()
                header = f" ── {markup_escape(lang)} " if lang else " ──"
                rendered.append(f"[dim #7b61ff]{header}[/]")
            else:
                rendered.append("[dim #7b61ff] ──[/]")
            i += 1
            continue

        if in_code:
            rendered.append(f"  [#22c55e]{markup_escape(raw)}[/]")
            i += 1
            continue

        # Markdown pipe table detection
        if "|" in stripped and i + 1 < len(lines) and re.match(r"^\|?[\s:\-|]+\|$", lines[i + 1].strip()):
            table_rows: list[list[str]] = []
            while i < len(lines) and "|" in lines[i].strip():
                row_s = lines[i].strip()
                if re.match(r"^\|?[\s:\-|]+\|$", row_s):
                    i += 1
                    continue
                cells = [c.strip() for c in row_s.strip("|").split("|")]
                table_rows.append(cells)
                i += 1
            if table_rows:
                n_cols = max(len(r) for r in table_rows)
                col_w = [
                    max(len(r[c]) if c < len(r) else 0 for r in table_rows)
                    for c in range(n_cols)
                ]
                for r_idx, r_cells in enumerate(table_rows):
                    fmt_cells = []
                    for c in range(n_cols):
                        val = r_cells[c] if c < len(r_cells) else ""
                        pad = " " * max(1, col_w[c] - len(val) + 2)
                        cell_rich = _format_inline_md(val, linkify_fn)
                        if r_idx == 0:
                            fmt_cells.append(f"[bold #00d4ff]{markup_escape(val)}[/]{pad}")
                        else:
                            fmt_cells.append(f"{cell_rich}{pad}")
                    rendered.append("  " + "".join(fmt_cells))
                rendered.append("")
            continue

        if stripped in ("---", "***", "___"):
            rendered.append("[dim #334155]────────────────────────────────────────────────────────────[/]")
        elif stripped.startswith("# "):
            rendered.append(f"\n[bold #00f5d4]{markup_escape(stripped[2:].strip())}[/]")
        elif stripped.startswith("## "):
            rendered.append(f"\n[bold #f59e0b]{markup_escape(stripped[3:].strip())}[/]")
        elif stripped.startswith("### "):
            rendered.append(f"\n[bold #00d4ff]{markup_escape(stripped[4:].strip())}[/]")
        elif stripped.startswith("> "):
            body = _format_inline_md(stripped[2:].strip(), linkify_fn)
            rendered.append(f"  [bold #7b61ff]┃[/] [italic]{body}[/]")
        elif stripped.startswith(("- ", "* ")):
            indent = " " * (len(raw) - len(raw.lstrip()))
            body = _format_inline_md(stripped[2:].strip(), linkify_fn)
            rendered.append(f"{indent}  [bold #00f5d4]•[/] {body}")
        elif re.match(r"^\d+\.\s+", stripped):
            num, rest = stripped.split(".", 1)
            rendered.append(f"  [bold #f59e0b]{markup_escape(num)}.[/] {_format_inline_md(rest.strip(), linkify_fn)}")
        elif not stripped:
            rendered.append("")
        else:
            rendered.append(_format_inline_md(raw, linkify_fn))
        i += 1

    return "\n".join(rendered).strip()
