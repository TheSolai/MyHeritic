from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from myheritic.backends import HERETIC_ROOT


@dataclass
class AgentSkill:
    name: str
    description: str
    path: Path
    source: str

    def load_instructions(self) -> str:
        text = self.path.read_text(encoding="utf-8", errors="replace")
        if text.startswith("---"):
            parts = text.split("---", 2)
            if len(parts) == 3:
                return parts[2].strip()
        return text.strip()


SKILL_SEARCH_ROOTS: list[tuple[str, Path]] = [
    ("myheritic", HERETIC_ROOT / "skills"),
    ("openclaw", Path.home() / ".openclaw" / "skills"),
    ("openclaw-ws", Path.home() / ".openclaw" / "workspace" / "skills"),
    ("agents", Path.home() / ".agents" / "skills"),
    ("gemini", Path.home() / ".gemini" / "config" / "skills"),
]

_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---", re.DOTALL)


def _parse_frontmatter(text: str, fallback_name: str) -> tuple[str, str]:
    m = _FRONTMATTER_RE.match(text)
    if not m:
        return fallback_name, ""
    block = m.group(1)
    name = fallback_name
    desc = ""
    for line in block.splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        k = k.strip().lower()
        v = v.strip().strip('"').strip("'")
        if k == "name" and v:
            name = v
        elif k == "description" and v:
            desc = v
    return name, desc


def discover_skills() -> list[AgentSkill]:
    """Discover OpenClaw-compatible SKILL.md bundles across standard directories."""
    found: dict[str, AgentSkill] = {}
    for source, root in SKILL_SEARCH_ROOTS:
        if not root.exists() or not root.is_dir():
            continue
        for skill_md in root.glob("*/SKILL.md"):
            try:
                raw = skill_md.read_text(encoding="utf-8", errors="replace")
                name, desc = _parse_frontmatter(raw, skill_md.parent.name)
                if name not in found:
                    found[name] = AgentSkill(
                        name=name,
                        description=desc,
                        path=skill_md,
                        source=source,
                    )
            except Exception:
                continue
    return sorted(found.values(), key=lambda s: s.name.lower())


_MATCH_STOPWORDS = frozenset(
    {
        "save", "file", "files", "write", "create", "make", "edit", "update",
        "read", "list", "plan", "desktop", "convo", "conversation", "chat",
        "code", "script", "test", "tests", "help", "with", "from", "this",
        "that", "into", "your", "please", "want", "need", "should", "could",
    }
)


def match_skills_for_goal(
    goal: str, skills: list[AgentSkill], top_k: int = 2
) -> list[AgentSkill]:
    """Rank and return genuinely relevant OpenClaw skills for a user goal."""
    tokens = {
        w
        for w in re.findall(r"[a-z0-9_-]{3,}", goal.lower())
        if w not in _MATCH_STOPWORDS
    }
    if not tokens:
        return []
    scored: list[tuple[int, AgentSkill]] = []
    for s in skills:
        name_l = s.name.lower()
        haystack = f"{name_l} {s.description.lower()}"
        score = sum(3 if t in name_l else 1 for t in tokens if t in haystack)
        if score >= 5:
            scored.append((score, s))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [s for _, s in scored[:top_k]]
