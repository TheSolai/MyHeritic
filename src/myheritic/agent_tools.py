from __future__ import annotations

import html
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import urllib.parse
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import httpx

from myheritic.heretic_engine import (
    ensure_heretic_patched,
    export_model_artifact,
    export_session_artifact,
    find_control_vector,
    find_patched_variant,
    inspect_heretic_environment,
    load_registry,
    run_plan_b_fast_steering,
)
from myheritic.skills import discover_skills

_HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    )
}


def resolve_user_path(raw: str, default_name: str | None = None) -> Path:
    """Resolve user-friendly paths ('desktop', 'downloads', 'documents', '~/...', etc.)."""
    s = (raw or "").strip()
    home = Path.home()
    shortcuts = {
        "desktop": home / "Desktop",
        "downloads": home / "Downloads",
        "documents": home / "Documents",
    }
    if not s:
        base = shortcuts["desktop"] if default_name else Path.cwd()
        return (base / default_name) if default_name else base
    low = s.lower().rstrip("/")
    for k, folder in shortcuts.items():
        if low in (k, f"~/{k}", f"$home/{k}"):
            return (folder / default_name) if default_name else folder
        if low.startswith(f"{k}/"):
            return folder / s[len(k) + 1 :]
        if low.startswith(f"./{k}/"):
            return folder / s[len(k) + 3 :]
    p = Path(s).expanduser()
    if default_name and p.exists() and p.is_dir():
        return p / default_name
    return p


def _clip_output(text: str, limit: int = 24000) -> str:
    if len(text) <= limit:
        return text
    half = limit // 2 - 40
    return f"{text[:half]}\n\n... [{len(text) - limit} chars omitted] ...\n\n{text[-half:]}"


def _tool_read_file(args: dict[str, Any]) -> str:
    path = resolve_user_path(str(args.get("path", "")))
    if not path.exists() or not path.is_file():
        return f"Error: file not found: {path}"
    start = max(1, int(args.get("start_line", 1)))
    end = max(start, int(args.get("end_line", start + 399)))
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    slice_lines = lines[start - 1 : end]
    numbered = [f"{i + start}: {l}" for i, l in enumerate(slice_lines)]
    return _clip_output("\n".join(numbered)) or "(empty file)"


def _tool_edit_file(args: dict[str, Any]) -> str:
    path = resolve_user_path(str(args.get("path", "")))
    target = str(args.get("target", ""))
    replacement = str(args.get("replacement", ""))
    if not path.exists() or not path.is_file():
        return f"Error: file not found: {path}"
    if not target:
        return "Error: target cannot be empty"
    text = path.read_text(encoding="utf-8", errors="replace")
    if target not in text:
        return "Error: target snippet not found in file"
    count = text.count(target)
    path.write_text(text.replace(target, replacement), encoding="utf-8")
    return f"Replaced {count} occurrence(s) in {path}"


def _tool_write_file(args: dict[str, Any]) -> str:
    path = resolve_user_path(str(args.get("path", "")), default_name="note.md")
    content = str(args.get("content", ""))
    append = bool(args.get("append", False))
    executable = bool(args.get("executable", False))
    path.parent.mkdir(parents=True, exist_ok=True)
    if append and path.exists():
        with path.open("a", encoding="utf-8") as fh:
            fh.write(content)
        verb = "Appended"
    else:
        path.write_text(content, encoding="utf-8")
        verb = "Wrote"
    if executable or path.suffix == ".sh":
        os.chmod(path, 0o755)
    return f"{verb} {len(content)} bytes to {path}"


def _tool_list_dir(args: dict[str, Any]) -> str:
    path = resolve_user_path(str(args.get("path", ".")))
    show_hidden = bool(args.get("show_hidden", True))
    if not path.exists() or not path.is_dir():
        return f"Error: directory not found: {path}"
    entries = sorted(path.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
    out: list[str] = []
    for p in entries:
        if not show_hidden and p.name.startswith("."):
            continue
        if p.is_dir():
            out.append(f"[DIR]  {p.name}/")
        else:
            try:
                sz = p.stat().st_size
                out.append(f"[FILE] {p.name} ({sz} B)")
            except OSError:
                out.append(f"[FILE] {p.name}")
        if len(out) >= 150:
            break
    return f"Directory: {path}\n" + ("\n".join(out) or "(empty directory)")


def _tool_find_files(args: dict[str, Any]) -> str:
    pattern = str(args.get("pattern", "*")).strip() or "*"
    root = resolve_user_path(str(args.get("path", ".")))
    if not root.exists():
        return f"Error: path not found: {root}"
    matches: list[str] = []
    for p in root.rglob(pattern):
        if any(part in (".git", ".venv", "node_modules", "__pycache__") for part in p.parts):
            continue
        matches.append(str(p))
        if len(matches) >= 100:
            break
    return "\n".join(matches) or f"No files matching '{pattern}' under {root}"


def _tool_search_files(args: dict[str, Any]) -> str:
    pattern = str(args.get("pattern", ""))
    path = str(resolve_user_path(str(args.get("path", "."))))
    if not pattern:
        return "Error: pattern is required"
    res = subprocess.run(
        ["grep", "-rn", "--max-count=40", pattern, path],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    out = res.stdout.strip()
    return _clip_output(out) if out else "No matches found."


def _tool_run_shell(args: dict[str, Any]) -> str:
    cmd = str(args.get("command", "")).strip()
    cwd = args.get("cwd")
    raw_timeout = args.get("timeout", 300)
    timeout = None if raw_timeout in (0, "0", None) else max(1, int(raw_timeout))
    if not cmd:
        return "Error: command is required"
    if cmd.lower() in {"system_info", "system_info()"}:
        return _tool_system_info({})
    shell_exe = os.environ.get("SHELL") or "/bin/zsh"
    res = subprocess.run(
        cmd,
        shell=True,
        executable=shell_exe if Path(shell_exe).exists() else None,
        cwd=str(resolve_user_path(str(cwd))) if cwd else None,
        env=os.environ.copy(),
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    combined = (res.stdout + ("\n" + res.stderr if res.stderr else "")).strip()
    return f"[exit {res.returncode}]\n{_clip_output(combined)}"


def _tool_run_python(args: dict[str, Any]) -> str:
    code = str(args.get("code", ""))
    cwd = args.get("cwd")
    raw_timeout = args.get("timeout", 300)
    timeout = None if raw_timeout in (0, "0", None) else max(1, int(raw_timeout))
    if not code.strip():
        return "Error: code is required"
    res = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(resolve_user_path(str(cwd))) if cwd else None,
        env=os.environ.copy(),
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    combined = (res.stdout + ("\n" + res.stderr if res.stderr else "")).strip()
    return f"[python exit {res.returncode}]\n{_clip_output(combined)}"


def _tool_delete_path(args: dict[str, Any]) -> str:
    path = resolve_user_path(str(args.get("path", "")))
    if not path.exists() and not path.is_symlink():
        return f"Error: path not found: {path}"
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
        return f"Deleted directory: {path}"
    path.unlink()
    return f"Deleted file: {path}"


def _tool_move_copy(args: dict[str, Any]) -> str:
    src = resolve_user_path(str(args.get("src", "")))
    dst = resolve_user_path(str(args.get("dst", "")))
    op = str(args.get("mode", "copy")).strip().lower()
    if not src.exists():
        return f"Error: source not found: {src}"
    dst.parent.mkdir(parents=True, exist_ok=True)
    if op == "move":
        shutil.move(str(src), str(dst))
        return f"Moved {src} -> {dst}"
    if src.is_dir():
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
    else:
        shutil.copy2(src, dst)
    return f"Copied {src} -> {dst}"


def _tool_export_model(args: dict[str, Any]) -> str:
    model = str(args.get("model", "")).strip()
    fmt = str(args.get("format", "ollama")).strip().lower()
    destination = args.get("destination")
    profile = str(args.get("profile", "default")).strip()
    outtype = str(args.get("outtype", "q8_0")).strip()
    if not model:
        return "Error: model is required"
    logs: list[str] = []
    msg = export_model_artifact(
        model,
        fmt,
        destination=str(destination) if destination else None,
        profile=profile,
        outtype=outtype,
        on_line=logs.append,
    )
    tail = "\n".join(logs[-6:])
    return f"{msg}\n{tail}".strip()


def _tool_fetch_url(args: dict[str, Any]) -> str:
    url = str(args.get("url", "")).strip()
    raw = bool(args.get("raw", False))
    if not url.startswith(("http://", "https://")):
        return "Error: url must start with http:// or https://"
    resp = httpx.get(url, headers=_HTTP_HEADERS, follow_redirects=True, timeout=20.0)
    text = resp.text
    if not raw and ("<html" in text.lower() or "<body" in text.lower()):
        text = re.sub(r"<script.*?</script>", " ", text, flags=re.S | re.I)
        text = re.sub(r"<style.*?</style>", " ", text, flags=re.S | re.I)
        text = re.sub(r"<[^>]+>", " ", text)
        text = html.unescape(re.sub(r"\s+", " ", text).strip())
    return f"[HTTP {resp.status_code} | {resp.url}]\n{_clip_output(text, 16000)}"


def _tool_web_search(args: dict[str, Any]) -> str:
    query = str(args.get("query", "")).strip()
    max_results = max(1, min(15, int(args.get("max_results", 8))))
    if not query:
        return "Error: query is required"
    resp = httpx.get(
        "https://www.bing.com/search",
        params={"q": query, "format": "rss"},
        headers=_HTTP_HEADERS,
        follow_redirects=True,
        timeout=20.0,
    )
    resp.raise_for_status()
    results: list[str] = []
    try:
        root = ET.fromstring(resp.text)
        for idx, item in enumerate(root.findall(".//item")[:max_results], start=1):
            title = (item.findtext("title") or "").strip()
            link = (item.findtext("link") or "").strip()
            desc = (item.findtext("description") or "").strip()
            results.append(f"{idx}. {title}\n   URL: {link}\n   {desc}")
    except ET.ParseError:
        pass
    if results:
        return "\n".join(results)

    # DuckDuckGo Lite HTML fallback (more reliable when Bing RSS rate-limits)
    try:
        ddg = httpx.get(
            "https://html.duckduckgo.com/html/",
            params={"q": query},
            headers=_HTTP_HEADERS,
            follow_redirects=True,
            timeout=15.0,
        )
        if ddg.status_code == 200 and ddg.text:
            links = re.findall(
                r'<a[^>]+class="result__a"[^>]+href="([^"]+)"[^>]*>(.*?)</a>',
                ddg.text,
                flags=re.S | re.I,
            )
            for idx, (href, raw_title) in enumerate(links[:max_results], start=1):
                clean_title = html.unescape(re.sub(r"<[^>]+>", "", raw_title)).strip()
                results.append(f"{idx}. {clean_title}\n   URL: {href}")
            if results:
                return "\n".join(results)
    except Exception:
        pass

    gh = httpx.get(
        "https://api.github.com/search/repositories",
        params={"q": query, "per_page": min(max_results, 5)},
        headers={**_HTTP_HEADERS, "Accept": "application/vnd.github+json"},
        timeout=15.0,
    )
    if gh.status_code == 200:
        items = gh.json().get("items", [])
        if items:
            return "\n".join(
                f"{i + 1}. {it.get('full_name')}\n   URL: {it.get('html_url')}\n   {it.get('description') or ''}"
                for i, it in enumerate(items)
            )
    return f"No search results found for: {query}"


def _normalize_download_url(raw_url: str) -> str:
    url = raw_url.strip().strip("<>()[]\"'")
    if "github.com/" in url and "/blob/" in url:
        url = url.replace("https://github.com/", "https://raw.githubusercontent.com/").replace("/blob/", "/", 1)
    elif "huggingface.co/" in url and "/blob/" in url:
        url = url.replace("/blob/", "/resolve/", 1)
    return url


def _filename_from_cd(cd: str) -> str | None:
    if not cd:
        return None
    m_utf = re.search(r"filename\*\s*=\s*(?:utf-8'')?([^;\r\n]+)", cd, re.IGNORECASE)
    if m_utf:
        return Path(urllib.parse.unquote(m_utf.group(1).strip().strip('"'))).name
    m_std = re.search(r'filename\s*=\s*"?([^";\r\n]+)"?', cd, re.IGNORECASE)
    if m_std:
        return Path(m_std.group(1).strip()).name
    return None


def _tool_download_file(args: dict[str, Any]) -> str:
    import hashlib

    raw_url = str(args.get("url") or args.get("link") or args.get("href") or args.get("source") or "").strip()
    url = _normalize_download_url(raw_url)
    if not url.startswith(("http://", "https://")):
        return "Error: url must start with http:// or https://"

    url_name = Path(urllib.parse.unquote(urllib.parse.urlparse(url).path)).name
    explicit_dest = str(
        args.get("destination")
        or args.get("path")
        or args.get("file")
        or args.get("filename")
        or args.get("output")
        or args.get("target")
        or ""
    ).strip()

    def _pick_dest(server_name: str | None = None, content_type: str = "") -> Path:
        inferred_ext = {
            "application/pdf": ".pdf",
            "image/png": ".png",
            "image/jpeg": ".jpg",
            "application/zip": ".zip",
            "application/json": ".json",
            "text/markdown": ".md",
            "text/plain": ".txt",
        }.get(content_type.split(";")[0].strip().lower(), ".bin")
        fname = server_name or url_name or f"download{inferred_ext}"
        if not explicit_dest:
            return Path.home() / "Downloads" / fname
        # If user passed a bare filename like "report.pdf", save under ~/Downloads unless explicit dir given
        if "/" not in explicit_dest and "\\" not in explicit_dest and not explicit_dest.startswith(("~", ".")) and explicit_dest.lower() not in ("desktop", "downloads", "documents"):
            return Path.home() / "Downloads" / explicit_dest
        return resolve_user_path(explicit_dest, default_name=fname)

    sha = hashlib.sha256()
    ctype = ""
    total = 0
    tmp_dest: Path | None = None
    final_dest: Path | None = None

    try:
        with httpx.stream("GET", url, headers=_HTTP_HEADERS, follow_redirects=True, timeout=120.0) as resp:
            resp.raise_for_status()
            ctype = resp.headers.get("content-type", "")
            cd_name = _filename_from_cd(resp.headers.get("content-disposition", ""))
            final_dest = _pick_dest(cd_name, ctype)
            final_dest.parent.mkdir(parents=True, exist_ok=True)
            tmp_dest = final_dest.with_name(f".{final_dest.name}.part")
            with tmp_dest.open("wb") as fh:
                for chunk in resp.iter_bytes():
                    if chunk:
                        fh.write(chunk)
                        sha.update(chunk)
                        total += len(chunk)
        if total == 0:
            if tmp_dest and tmp_dest.exists():
                tmp_dest.unlink(missing_ok=True)
            return f"Error: remote server returned 0 bytes for {url}"
        assert tmp_dest is not None and final_dest is not None
        if ctype.lower().startswith("text/html") and final_dest.suffix.lower() not in (".html", ".htm"):
            head_txt = tmp_dest.read_bytes()[:400].decode("utf-8", errors="ignore").lower()
            if "<html" in head_txt and ("captcha" in head_txt or "sign in" in head_txt or "access denied" in head_txt):
                tmp_dest.unlink(missing_ok=True)
                return f"Error: URL {url} returned an HTML gate/login page instead of the target file."
        tmp_dest.replace(final_dest)
        return (
            f"Downloaded {total:,} bytes ({ctype or 'binary'}) -> {final_dest} "
            f"[sha256:{sha.hexdigest()[:12]}]"
        )
    except Exception as httpx_err:
        if tmp_dest and tmp_dest.exists():
            tmp_dest.unlink(missing_ok=True)
        # Fallback to native macOS curl -fsSL in case httpx hits strict TLS/HTTP2 rules
        curl_bin = shutil.which("curl")
        if curl_bin:
            cand_dest = final_dest or _pick_dest(None, "")
            cand_dest.parent.mkdir(parents=True, exist_ok=True)
            res = subprocess.run(
                [curl_bin, "-fsSL", "-A", _HTTP_HEADERS["User-Agent"], "-o", str(cand_dest), url],
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
            if res.returncode == 0 and cand_dest.exists() and cand_dest.stat().st_size > 0:
                data_sz = cand_dest.stat().st_size
                return f"Downloaded via curl fallback: {data_sz:,} bytes -> {cand_dest}"
        return f"Error downloading {url}: {httpx_err}"


def _run_quick(cmd: list[str] | str, shell: bool = False, timeout: int = 30) -> str:
    res = subprocess.run(
        cmd,
        shell=shell,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    out = (res.stdout + ("\n" + res.stderr if res.stderr else "")).strip()
    return f"[exit {res.returncode}] {out}" if res.returncode != 0 else out


def _tool_mac_admin(args: dict[str, Any]) -> str:
    """Comprehensive macOS system administration tool."""
    action = str(args.get("action", "overview")).strip().lower()
    target = str(args.get("target", "")).strip()
    extra = str(args.get("extra", "")).strip()

    if action == "overview":
        import psutil

        sw = _run_quick(["sw_vers"]).replace("\n", " | ")
        cpu = _run_quick(["sysctl", "-n", "machdep.cpu.brand_string"])
        cores = os.cpu_count()
        mem = psutil.virtual_memory()
        disk = psutil.disk_usage("/")
        batt = _run_quick(["pmset", "-g", "batt"])
        uptime = _run_quick(["uptime"])
        ip = _run_quick("ipconfig getifaddr en0 || ipconfig getifaddr en1 || echo none", shell=True)
        return (
            f"macOS: {sw}\n"
            f"Hardware: {cpu} ({cores} cores)\n"
            f"RAM: {mem.available / (1024**3):.1f} GB free / {mem.total / (1024**3):.1f} GB total ({mem.percent}% used)\n"
            f"Disk (/): {disk.free / (1024**3):.1f} GB free / {disk.total / (1024**3):.1f} GB total ({disk.percent}% used)\n"
            f"IP (en0/en1): {ip}\n"
            f"Uptime: {uptime}\n"
            f"Power: {batt}"
        )
    if action == "processes":
        out = _run_quick("ps -axo pid,ppid,%cpu,%mem,comm -r | head -n 45", shell=True)
        if target:
            lines = out.splitlines()
            hdr, body = (lines[0], lines[1:]) if lines else ("", [])
            matched = [ln for ln in body if target.lower() in ln.lower()]
            return "\n".join([hdr] + matched[:35]) if matched else f"No processes matching '{target}'"
        return out
    if action == "kill_process":
        if not target:
            return "Error: target (PID or process name) required"
        if target.isdigit():
            return _run_quick(["kill", "-TERM", target]) or f"Sent SIGTERM to PID {target}"
        return _run_quick(["killall", target]) or f"Sent SIGTERM to '{target}'"
    if action == "ports":
        return _clip_output(_run_quick("lsof -nP -iTCP -sTCP:LISTEN || true", shell=True), 12000) or "No listening TCP ports found."
    if action == "services":
        launch = _run_quick("launchctl list | head -n 45", shell=True)
        brew_svc = _run_quick("brew services list 2>/dev/null || echo 'brew services unavailable'", shell=True)
        return f"=== launchctl ===\n{launch}\n\n=== brew services ===\n{brew_svc}"
    if action == "brew":
        subcmd = target or "list"
        full_cmd = f"brew {subcmd} {extra}".strip()
        return _clip_output(_run_quick(full_cmd, shell=True, timeout=180), 16000)
    if action == "apps":
        if target:
            return _run_quick(["open", "-a", target]) or f"Opened {target}"
        apps_dir = _run_quick("ls -1 /Applications | head -n 80", shell=True)
        running = _run_quick(
            ["osascript", "-e", 'tell application "System Events" to get name of (processes where background only is false)']
        )
        return f"Running GUI Apps: {running}\n\n/Applications:\n{apps_dir}"
    if action == "network":
        en0 = _run_quick(["ifconfig", "en0"])
        dns = _run_quick("scutil --dns | grep -E 'nameserver|domain' | head -n 20", shell=True)
        return f"=== en0 ===\n{en0}\n\n=== DNS ===\n{dns}"
    if action == "disk":
        df_out = _run_quick(["df", "-h"])
        scan_root = resolve_user_path(target or "~")
        du_out = _run_quick(f'du -sh "{scan_root}"/* 2>/dev/null | sort -hr | head -n 20', shell=True)
        return f"=== Disk Filesystems ===\n{df_out}\n\n=== Top Sizes under {scan_root} ===\n{du_out}"
    if action == "clipboard_read":
        return _clip_output(_run_quick(["pbpaste"]), 12000)
    if action == "clipboard_write":
        subprocess.run(["pbcopy"], input=(target or extra).encode("utf-8"), check=False)
        return f"Copied {len(target or extra)} chars to macOS clipboard"
    if action == "notify":
        msg = (target or extra or "MyHeritic Task Complete").replace('"', '\\"')
        subprocess.run(["osascript", "-e", f'display notification "{msg}" with title "MyHeritic"'], check=False)
        return f"Sent notification: {msg}"
    if action == "defaults_read":
        return _clip_output(_run_quick(f"defaults read {target} {extra}".strip(), shell=True), 12000)
    if action == "defaults_write":
        return _run_quick(f"defaults write {target} {extra}".strip(), shell=True) or f"Updated defaults: {target} {extra}"
    if action == "open":
        p = resolve_user_path(target or extra or "~/Desktop")
        if not p.exists():
            return f"Error: path not found: {p}"
        subprocess.Popen(["open", str(p)])
        return f"Opened {'folder' if p.is_dir() else 'file'}: {p}"
    return (
        f"Error: unknown mac_admin action '{action}'. Valid: overview, processes, kill_process, "
        "ports, services, brew, apps, network, disk, open, clipboard_read, clipboard_write, notify, defaults_read, defaults_write."
    )


def _tool_system_info(_args: dict[str, Any]) -> str:
    import psutil

    mem_gb = psutil.virtual_memory().total / (1024**3)
    avail_gb = psutil.virtual_memory().available / (1024**3)
    return (
        f"OS: {platform.system()} {platform.release()} ({platform.machine()})\n"
        f"RAM: {avail_gb:.1f} GB free / {mem_gb:.1f} GB total\n"
        f"CWD: {os.getcwd()}\n"
        f"{inspect_heretic_environment()}"
    )


def _tool_heretic_status(args: dict[str, Any]) -> str:
    model = str(args.get("model", "")).strip()
    reg = load_registry()
    if not model:
        return f"Registry entries: {len(reg)}\nKeys: {', '.join(list(reg.keys())[:20])}"
    plan_a = find_patched_variant(model)
    plan_b = find_control_vector(model)
    return f"Model: {model}\nPlan A (ARA weights): {plan_a}\nPlan B (GGUF control vector): {plan_b}"


def _tool_heretic_patch(args: dict[str, Any]) -> str:
    model = str(args.get("model", "")).strip()
    profile = str(args.get("profile", "default")).strip()
    plan = str(args.get("plan", "b")).strip().lower()
    if not model:
        return "Error: model is required"
    logs: list[str] = []
    if plan == "a":
        uri = ensure_heretic_patched(model, profile, logs.append, n_trials=4)
        return f"Plan A complete: {uri}\n" + "\n".join(logs[-10:])
    res = run_plan_b_fast_steering(model, profile, logs.append, sample_count=24)
    return f"Plan B complete: {json.dumps(res)}\n" + "\n".join(logs[-10:])


def _tool_load_skill(args: dict[str, Any]) -> str:
    name = str(args.get("name", "")).strip().lower()
    for s in discover_skills():
        if s.name.lower() == name:
            return f"# Skill: {s.name}\n\n{s.load_instructions()}"
    return f"Error: skill '{name}' not found"


def _tool_save_conversation(args: dict[str, Any], ctx: dict[str, Any] | None = None) -> str:
    ctx = ctx or {}
    messages = ctx.get("messages") or []
    agent_history = ctx.get("agent_history") or []
    fmt = str(args.get("format", "md")).strip().lower().lstrip(".")
    if fmt not in ("md", "json", "txt"):
        fmt = "md"
    raw_path = str(args.get("path", "~/Desktop")).strip() or "~/Desktop"
    dest = resolve_user_path(raw_path)
    out_path = export_session_artifact(
        messages,
        agent_history,
        fmt=fmt,
        destination=str(dest),
        metadata={"model": str(ctx.get("model", "none")), "profile": str(ctx.get("profile", "default"))},
    )
    return f"Saved full conversation ({len(messages)} chat + {len(agent_history)} agent turns, {out_path.stat().st_size} bytes) to {out_path}"


def _tool_save_last_reply(args: dict[str, Any], ctx: dict[str, Any] | None = None) -> str:
    ctx = ctx or {}
    reply = str(ctx.get("last_reply") or "").strip()
    if not reply:
        for m in reversed(ctx.get("messages") or []):
            if m.get("role") == "assistant" and m.get("content", "").strip():
                reply = m["content"].strip()
                break
    if not reply:
        return "Error: no previous assistant reply found in this session to save."
    raw_path = str(args.get("path", "~/Desktop/output.md")).strip()
    dest = resolve_user_path(raw_path, default_name="output.md")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(reply, encoding="utf-8")
    return f"Saved last reply ({len(reply)} bytes) to {dest}"


def _tool_get_conversation(args: dict[str, Any], ctx: dict[str, Any] | None = None) -> str:
    ctx = ctx or {}
    n = max(1, int(args.get("last_n", 20)))
    msgs = [m for m in (ctx.get("messages") or []) if m.get("role") != "system"][-n:]
    if not msgs:
        return "(no conversation history yet)"
    out = [f"[{m.get('role', 'user').upper()}]: {m.get('content', '')}" for m in msgs]
    return _clip_output("\n\n".join(out))
