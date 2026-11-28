---
name: workspace-helper
description: Explore files, search code, and run shell commands safely in the current workspace.
---

# Workspace Helper Skill

When the user asks to inspect, search, or modify files in the workspace:
1. Start with `list_dir` or `search_files` to locate relevant files before reading them.
2. Use `read_file` with targeted `start_line` and `end_line` ranges.
3. Use `write_file` or `run_shell` only when needed, and verify changes afterward.
