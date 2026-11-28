from __future__ import annotations

from pathlib import Path

import pytest

import myheritic.app as app_mod
import myheritic.heretic_engine as he
from myheritic.app import (
    HereticBanner,
    ModelContextModal,
    ModelOptionList,
    MyHeriticApp,
)
from myheritic.backends import ModelEntry, pick_default_model
from myheritic.widgets import MODEL_MENU_ITEMS, ModelInfoModal, ModelNoteModal, SettingsModal


@pytest.mark.asyncio
async def test_tui_banner_autostop_right_click_cache_and_sessions(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(app_mod, "SESSIONS_PATH", tmp_path / "sessions.json")
    monkeypatch.setattr(he, "OUTCOMES_PATH", tmp_path / "outcomes.json")
    monkeypatch.setattr(he, "PREFS_PATH", tmp_path / "prefs.json")
    sample_models = [
        ModelEntry(
            id="ollama://qwen2.5-coder:7b",
            display_name="qwen2.5-coder:7b",
            runtime="ollama",
            size_bytes=5_000_000_000,
            size_label="4.7G",
        ),
        ModelEntry(
            id="gguf:///tmp/fake-model.gguf",
            display_name="fake-model.gguf",
            runtime="gguf",
            size_bytes=120_000_000,
            size_label="114M",
        ),
    ]

    app = MyHeriticApp(auto_load_default=False, restore_sessions=False, start_engines=False)
    monkeypatch.setattr(app.discovery_mgr, "list_all_models", lambda: sample_models)

    async with app.run_test(size=(150, 44)) as pilot:
        await pilot.pause(0.2)
        banner = app.query_one("#ascii-banner", HereticBanner)
        rendered_anim = str(banner.render())
        assert "Amre" in rendered_anim and "p-e-w/heretic" in rendered_anim

        # Exercise 5s auto-stop cleanup directly and confirm frozen static frame
        banner.stop_animation()
        assert banner.animating is False and banner._anim_timer is None
        rendered_static = str(banner.render())
        assert "⚡" in rendered_static and "━━━━━━━━━━━━" in rendered_static

        # Sidebar grouped by Function headers + 2-line color-coded telemetry cards
        ol = app.query_one("#model-list", ModelOptionList)
        first_m_idx = next(i for i, e in enumerate(app._sidebar_row_to_entry) if e is not None)
        assert ol.option_count >= 4  # 2 category headers + 2 model cards
        assert "TOOLS & CODING" in str(ol.get_option_at_index(0).prompt)
        row0 = str(ol.get_option_at_index(first_m_idx).prompt)
        row0_lines = row0.splitlines()
        assert len(row0_lines) == 2 and "4.7G" in row0_lines[0] and "[TL" in row0_lines[0] and "P:" in row0_lines[1]

        # Right-click modal lists Plans A-G & opens cleanly; Clear Cache works
        ol.post_message(ModelOptionList.RightClicked(first_m_idx))
        await pilot.pause(0.35)
        assert isinstance(app.screen, ModelContextModal)
        labels_joined = "\n".join(lbl for lbl, _aid in MODEL_MENU_ITEMS)
        for pcode in ("Plan A:", "Plan B:", "Plan C:", "Plan D:", "Plan E:", "Plan F:", "Plan G:"):
            assert pcode in labels_joined
        assert app.screen.query_one("#model-action-list").option_count == len(MODEL_MENU_ITEMS)
        await pilot.click("#clear_cache")
        await pilot.pause(0.35)
        assert not isinstance(app.screen, ModelContextModal)

        # Open SettingsModal via F7 -> toggle Plan D off, edit temp=0.45 -> Save & verify persistence
        await pilot.press("f7")
        await pilot.pause(0.15)
        assert isinstance(app.screen, SettingsModal)
        toggles = app.screen.query_one("#settings-toggles")
        toggles.highlighted = 3  # plan_d
        await pilot.press("enter")
        await pilot.pause(0.1)
        app.screen.query_one("#set-temp-topp").value = "0.45, 0.88"
        await pilot.click("#save_settings")
        await pilot.pause(0.15)
        assert not isinstance(app.screen, SettingsModal)
        saved = he.load_app_settings()
        assert saved["enabled_plans"]["plan_d"] is False
        assert saved["temperature"] == 0.45
        tab0 = app._active_session_tab()
        assert tab0 is not None and tab0.manager.config.kv_anchor_enabled is False
        assert tab0.manager.config.temperature == 0.45

        # Right-click gguf model -> Add Note ("5") -> saves note cleanly
        gguf_idx = next(i for i, e in enumerate(app._sidebar_row_to_entry) if e is not None and e.runtime == "gguf")
        ol.post_message(ModelOptionList.RightClicked(gguf_idx))
        await pilot.pause(0.15)
        assert isinstance(app.screen, ModelContextModal)
        await pilot.press("5")
        await pilot.pause(0.15)
        assert isinstance(app.screen, ModelNoteModal)
        app.screen.query_one("#note-input").value = "Fast test model"
        await pilot.click("#save_note")
        await pilot.pause(0.15)
        assert he.get_model_status_info("gguf:///tmp/fake-model.gguf")["note"] == "Fast test model"

        # Pin gguf model -> moves to PINNED group at top; Set Default ("0") -> overrides pick_default_model
        gguf_idx = next(i for i, e in enumerate(app._sidebar_row_to_entry) if e is not None and e.runtime == "gguf")
        ol.post_message(ModelOptionList.RightClicked(gguf_idx))
        await pilot.pause(0.15)
        await pilot.press("9")
        await pilot.pause(0.15)
        assert app.filtered_models[0].id == "gguf:///tmp/fake-model.gguf"

        first_after_pin = next(i for i, e in enumerate(app._sidebar_row_to_entry) if e is not None)
        ol.post_message(ModelOptionList.RightClicked(first_after_pin))
        await pilot.pause(0.15)
        await pilot.press("0")
        await pilot.pause(0.15)
        picked = pick_default_model(sample_models)
        assert picked is not None and picked.id == "gguf:///tmp/fake-model.gguf"

        # Verify sidebar 2-line telemetry card stays strictly bounded without accidental 3rd-line wrap
        he.record_model_outcome("gguf:///tmp/fake-model.gguf", "ok", plan_a=True, plan_b=True)
        he.record_model_usage("gguf:///tmp/fake-model.gguf", tokens=350, duration_ms=5200, tps=67.3)
        app._refresh_sidebar_badges()
        await pilot.pause(0.1)
        from rich.cells import cell_len
        row_top_idx = next(i for i, e in enumerate(app._sidebar_row_to_entry) if e is not None)
        row_top = str(ol.get_option_at_index(row_top_idx).prompt)
        row_lines = row_top.splitlines()
        assert len(row_lines) == 2 and "350tok" in row_lines[1] and "5.2s" in row_lines[1]
        avail_w = ol.scrollable_content_region.width or ol.size.width
        assert all(cell_len(ln) <= avail_w for ln in row_lines)

        # Open ModelInfoModal via right-click -> 'i' hotkey and confirm full telemetry
        ol.post_message(ModelOptionList.RightClicked(row_top_idx))
        await pilot.pause(0.15)
        assert isinstance(app.screen, ModelContextModal)
        await pilot.press("i")
        await pilot.pause(0.25)
        assert isinstance(app.screen, ModelInfoModal)
        await pilot.click("#close_info")
        await pilot.pause(0.1)
        assert not isinstance(app.screen, ModelInfoModal)


@pytest.mark.asyncio
async def test_fullscreen_widescreen_layout_zen_and_sidebar_toggles(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(app_mod, "SESSIONS_PATH", tmp_path / "sessions.json")
    monkeypatch.setattr(he, "OUTCOMES_PATH", tmp_path / "outcomes.json")
    monkeypatch.setattr(he, "PREFS_PATH", tmp_path / "prefs.json")
    models = [
        ModelEntry(
            id="ollama://qwen2.5-coder:7b",
            display_name="qwen2.5-coder:7b",
            runtime="ollama",
            quant="Q4_K_M",
            size_bytes=5_000_000_000,
            size_label="4.7G",
        )
    ]
    app = MyHeriticApp(auto_load_default=False, restore_sessions=False, start_engines=False)
    monkeypatch.setattr(app.discovery_mgr, "list_all_models", lambda: models)

    async with app.run_test(size=(190, 56)) as pilot:
        await pilot.pause(0.2)
        assert app.screen.has_class("-tall")
        banner = app.query_one("#ascii-banner", HereticBanner)
        banner_txt = banner.render().plain
        # Widescreen 3rd HUD column appears automatically at >= 170 cols
        assert "PLANS A–G:" in banner_txt and "TELEMETRY:" in banner_txt
        # Sidebar max-width capped at 58 so chat container gets majority of widescreen space
        sidebar = app.query_one("#sidebar")
        tabs_box = app.query_one("#tabs-container")
        assert sidebar.size.width <= 58 and tabs_box.size.width >= 125
        assert app.query_one("#sidebar-telemetry").display is True

        # F8 Zen Fullscreen hides banner & sidebar -> tabs fill full width
        await pilot.press("f8")
        await pilot.pause(0.1)
        assert app.screen.has_class("-zen") and tabs_box.size.width >= 180
        await pilot.press("f8")
        await pilot.pause(0.1)
        assert not app.screen.has_class("-zen")

        # F9 Sidebar Toggle expands workspace independently
        await pilot.press("f9")
        await pilot.pause(0.1)
        assert app.screen.has_class("-hide-sidebar") and tabs_box.size.width >= 180
        await pilot.press("f9")
        await pilot.pause(0.1)
        assert not app.screen.has_class("-hide-sidebar")

        # Clickable local file/folder hyperlinks in RichLog + action_open_path
        sample_f = tmp_path / "duck_story.md"
        sample_f.write_text("quack", encoding="utf-8")
        markup_str = app_mod.linkify_local_paths(f"Created {sample_f} inside {tmp_path}")
        assert "@click=app.open_path(" in markup_str and "📄" in markup_str and "📁" in markup_str
        opened_calls: list[list[str]] = []
        monkeypatch.setattr(app_mod.subprocess, "Popen", lambda cmd, **_kw: opened_calls.append(cmd))
        app.action_open_path(str(sample_f))
        app.action_open_path(str(tmp_path))
        assert opened_calls == [["open", str(sample_f)], ["open", str(tmp_path)]]

        # Toggle F5/F6 & test /cache, /todo, /sessions save
        await pilot.press("f5")
        await pilot.pause(0.1)
        assert app.agent_mode == "always"
        await pilot.press("f6")
        await pilot.pause(0.1)
        assert app.safe_mode is True

        tab = app._active_session_tab()
        assert tab is not None
        await tab.handle_submit("/cache")
        await tab.handle_submit("/sessions save")
        assert (tmp_path / "sessions.json").exists()


@pytest.mark.asyncio
async def test_interactive_layman_docs_modal_search_and_actions(
    tmp_path: Path, monkeypatch
) -> None:
    from rich.text import Text

    from myheritic.help_docs import load_help_documents, render_markdown_to_rich, search_help_docs
    from myheritic.widgets import InteractiveHelpModal, PromptTextArea

    docs = load_help_documents()
    assert len(docs) == 9
    for d in docs:
        rich_out = render_markdown_to_rich(d.markdown, linkify_fn=app_mod.linkify_local_paths)
        parsed = Text.from_markup(rich_out)
        assert len(parsed.plain) > 100

    assert search_help_docs("gptoss", docs)[0].doc_id in (
        "03-right-click-and-plans",
        "09-troubleshooting-and-faq",
    )
    assert search_help_docs("download", docs)[0].doc_id == "04-smart-agent-and-tools"

    monkeypatch.setattr(app_mod, "SESSIONS_PATH", tmp_path / "sessions.json")
    monkeypatch.setattr(he, "OUTCOMES_PATH", tmp_path / "outcomes.json")
    monkeypatch.setattr(he, "PREFS_PATH", tmp_path / "prefs.json")

    app = MyHeriticApp(auto_load_default=False, restore_sessions=False, start_engines=False)
    monkeypatch.setattr(app.discovery_mgr, "list_all_models", lambda: [])

    async with app.run_test(size=(150, 44)) as pilot:
        await pilot.pause(0.2)
        await pilot.press("f1")
        await pilot.pause(0.25)
        assert isinstance(app.screen, InteractiveHelpModal)
        tl = app.screen.query_one("#help-topic-list")
        assert tl.option_count == 9

        # Live search filters to relevant layman guides
        app.screen.query_one("#help-search").value = "download"
        await pilot.pause(0.15)
        assert 1 <= tl.option_count <= 4
        assert app.screen.filtered_docs[0].doc_id == "04-smart-agent-and-tools"

        # Clicking Quick Action 'Insert Download Example' (#help-act-1) dismisses Help & populates prompt box
        await pilot.click("#help-act-1")
        await pilot.pause(0.25)
        assert not isinstance(app.screen, InteractiveHelpModal)
        tab = app._active_session_tab()
        assert tab is not None
        assert "download https://example.com" in tab.query_one(PromptTextArea).text

        # Test clickable GitHub & Showcase URL routing and /showcase /github commands
        urls_opened: list[list[str]] = []
        monkeypatch.setattr(app_mod.subprocess, "Popen", lambda cmd, **_kw: urls_opened.append(cmd))
        await tab.handle_submit("/github")
        await tab.handle_submit("/showcase")
        assert ["open", he.MYHERITIC_REPO_URL] in urls_opened
        assert ["open", he.MYHERITIC_SHOWCASE_URL] in urls_opened

        # Typing `/docs plans` opens InteractiveHelpModal straight to Plans A-G
        await tab.handle_submit("/docs plans")
        await pilot.pause(0.25)
        assert isinstance(app.screen, InteractiveHelpModal)
        hl_idx = app.screen.query_one("#help-topic-list").highlighted or 0
        assert app.screen.filtered_docs[hl_idx].doc_id == "03-right-click-and-plans"
        await pilot.press("escape")
        await pilot.pause(0.15)
        assert not isinstance(app.screen, InteractiveHelpModal)
