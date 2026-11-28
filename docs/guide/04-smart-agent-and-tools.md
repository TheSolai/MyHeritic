# Using the Smart Agent, To-Do Lists & File Downloads

Unlike a normal chatbot, **MyHeritic's Agent** can inspect folders, read/write/edit files, download URLs, verify downloads on disk, and execute macOS shell commands on your behalf.

---

## 1. How to Launch an Agent Task

Pick whichever feels easiest:
- Type your request and press **`Ctrl + G`** (or **`Cmd/Ctrl + Enter`**).
- Or start your message with **`/agent <your goal>`**.
- Or turn **Agent Mode (`F5`)** to `ON` so even regular `Enter` always runs the full tool-using Agent!

> **Plain English Tip:** Leave **Agent Mode (`F5`)** on `AUTO` (default): normal questions chat fast, while action requests (*"download..."*, *"create a file..."*, *"check port..."*) automatically route to the Agent!

---

## 2. Automatic Live To-Do Checklists

Whenever you give the Agent a multi-step job (like *"download X, extract info, and write report.md"*), it spawns a visible **Agent To-Do List** right above the input box:

- `☐` **Pending:** Planned step waiting to run.
- `☑` **Verified:** Step completed *and* verified (e.g., file confirmed non-empty on disk via `todo_verify`).

### Useful To-Do Commands:
- `/todo` — Show or refresh the checklist panel.
- `/continue` — Tell the Agent to finish any remaining unchecked `☐` items.
- `/todo clear` — Clear old tasks cleanly.

MyHeritic also includes **Check & Balance Verification Gates**: if a model tries to reply *"Done!"* in prose without actually creating the requested file or running the download, MyHeritic catches it and forces the tool call (with a deterministic safety fallback if needed).

---

## 3. Tooling & Automatic Best-Tool Fallback

- Every active model gets a chance to run the 26+ built-in tools (`read_file`, `write_file`, `edit_file`, `download_url`, `fetch_url`, `run_shell`, `list_dir`, `find_files`, `search_text`, `todo_plan`, `todo_verify`, and more).
- If a creative/chat model fails to emit valid `<tool_call>` syntax (even after **Engine 5 CoPilot** repair), MyHeritic automatically records `[TL ✗]` on that model and hands the step seamlessly to your **best tool-capable Heretic backup model** (`pick_best_tool_fallback_model`)!

---

## 4. Downloading Files & Clickable Hyperlinks

Try saying in Agent mode:
- `download https://example.com/file.json to ~/Downloads/file.json`
- `write a Python script that sorts CSVs and save it to ~/Desktop/sort_csv.py`
- `open ~/Downloads`

Whenever the Agent (or Convergence pipeline) writes a file or touches a folder, the path turns into a **bright teal clickable link**:
- `📄 ~/Desktop/sort_csv.py` -> Click to open the file right on your Mac!
- `📁 ~/Downloads` -> Click to reveal the folder in Finder!

---

## 5. Safe Guard (`F6`)

- **`F6` OFF (Full Mode — default):** Agent tools execute smoothly for maximum productivity (destructive actions like deleting system directories are still blocked by internal safety rules).
- **`F6` ON (Safe Guard):** Pops up a **Y / N confirmation modal** before running shell commands, editing files, writing files, or downloading from the web.
