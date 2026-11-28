---
name: mac-admin
description: Full macOS administration skill for system health, processes, listening TCP ports, launchd/Homebrew services, disk usage, networking, apps, defaults, and scripting on Amre's Mac.
---

# mac-admin Skill

You are authorized with full macOS administration rights on Amre's Mac.

## Preferred Workflows
1. **Health & Diagnostics**: Start with `mac_admin(action="overview")` or `mac_admin(action="disk")`.
2. **Ports & Services**: Use `mac_admin(action="ports")` to inspect listening sockets (`lsof`) and `mac_admin(action="services")` for `launchctl` and `brew services`.
3. **Processes & Cleanup**: Inspect with `mac_admin(action="processes", target=...)` before calling `mac_admin(action="kill_process", target=...)`.
4. **Homebrew & Packages**: Use `mac_admin(action="brew", target="list|outdated|info|install|upgrade", extra=...)`.
5. **Creating Scripts / Automation**: Write scripts with `write_file(..., executable=True)` and verify execution via `run_shell` or `todo_verify`.
6. **Internet & Downloads**: Use `web_search` to look up documentation/URLs, `fetch_url` to read pages/APIs, and `download_file` to save assets to `~/Downloads` or `~/Desktop`.
