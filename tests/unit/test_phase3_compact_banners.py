"""Unit tests for Phase 3 compact single-line summary strip and collapsible audit banner."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from PySide6.QtCore import QEvent, QPoint, Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMainWindow

from sessionpreplib.daw_processors.cubase import CubaseDawProcessor
from sessionpreplib.daw_processors.reaper import ReaperDawProcessor
from sessionpreplib.models import GAIN_STAGING_OFF, GAIN_STAGING_PRESERVE_MIX, GAIN_STAGING_UNITY
from sessionprepgui.controls import ElidingBannerLabel
from sessionprepgui.daw.banners import (
    CompactSummarySpec,
    build_compact_daw_summary,
    format_audit_banner_header,
    format_audit_tooltip_html,
    format_compact_bus_token,
    format_compact_gain_mode,
    summarize_audit_warning,
)
from sessionprepgui.daw.page import SessionAssemblyPage
from tests.unit.qt_helpers import dispose_window

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance()
    if not isinstance(app, QApplication):
        app = QApplication([])
    return app


def test_compact_gain_mode_tokens_cover_all_daws_without_raw_slugs() -> None:
    """Every DAW maps gain staging modes to concise human-readable tokens with no raw snake_case."""
    cases = [
        ("protools", {"gain_mode": "clip_gain_and_fader", "gain_staging_mode": GAIN_STAGING_PRESERVE_MIX}, "Clip + Fader"),
        ("dawproject", {"gain_mode": "trim_and_fader", "gain_staging_mode": GAIN_STAGING_PRESERVE_MIX}, "Trim + Fader"),
        ("reaper", {"gain_mode": "clip_gain_and_fader", "gain_staging_mode": GAIN_STAGING_PRESERVE_MIX}, "Item + Fader"),
        ("logic", {"gain_mode": "clip_gain_and_fader", "gain_staging_mode": GAIN_STAGING_PRESERVE_MIX}, "Region + Fader"),
        ("studiopro", {"gain_mode": "clip_gain_and_fader", "gain_staging_mode": GAIN_STAGING_PRESERVE_MIX}, "Clip + Fader"),
        ("cubase", {"gain_mode": "trim_and_fader", "gain_staging_mode": GAIN_STAGING_PRESERVE_MIX}, "Pre-Gain + Fader"),
        ("cubase", {"gain_mode": "clip_gain_unity", "gain_staging_mode": GAIN_STAGING_UNITY}, "Clip (Unity)"),
        ("reaper", {"gain_mode": "clip_gain_unity", "gain_staging_mode": GAIN_STAGING_UNITY}, "Item (Unity)"),
        ("logic", {"gain_mode": "clip_gain_unity", "gain_staging_mode": GAIN_STAGING_UNITY}, "Region (Unity)"),
        ("dawproject", {"gain_mode": "none", "gain_staging_mode": GAIN_STAGING_OFF}, "Gain: Off"),
    ]
    for daw, opts, expected in cases:
        got = format_compact_gain_mode(daw, opts)
        assert got == expected
        assert "_" not in got


def test_compact_bus_tokens_and_structured_tooltip_details() -> None:
    """Bus tokens distinguish preserve, unity 0 dB, uncalibrated fallback, off, and Gain Staging Off."""
    assert format_compact_bus_token(
        {"stage_bus_faders": True, "fader_ceiling_db": 6.0, "preserve_balance": True, "gain_mode": "clip_gain_and_fader"}
    ) == ("Bus +6.0 dB", "On (+6.0 dB ceiling)")
    assert format_compact_bus_token(
        {"stage_bus_faders": True, "fader_ceiling_db": 6.0, "preserve_balance": False, "gain_mode": "clip_gain_unity"},
        can_trim_bus=True,
    ) == ("Bus 0 dB", "On (0 dB unity bus faders)")
    assert format_compact_bus_token(
        {"stage_bus_faders": True, "fader_ceiling_db": 6.0, "preserve_balance": False, "gain_mode": "clip_gain_unity"},
        can_trim_bus=False,
    ) == ("Bus +6.0 dB", "On (fader fallback, +6.0 dB ceiling)")
    assert format_compact_bus_token(
        {"stage_bus_faders": False, "gain_staging_mode": GAIN_STAGING_PRESERVE_MIX}
    ) == ("Bus Off", "Off")
    assert format_compact_bus_token(
        {"stage_bus_faders": True, "gain_staging_mode": GAIN_STAGING_OFF}
    )[0] is None

    summary, tip = build_compact_daw_summary(CompactSummarySpec(
        target_title="DAWproject (.dawproject)",
        is_blank_project=False,
        mode_token="Clip + Fader",
        mode_detail="Clip Gain + Inverse Fader",
        tokens=("No VST3 Trim", "Bus +6.0 dB", "Prune", "Strip 7/12"),
        detail_rows=(
            ("VST3 Trim", "No VST3 donor (VST2 excluded)"),
            ("Bus Staging", "On (+6.0 dB ceiling)"),
            ("Orphan Buses", "Prune unused buses"),
            ("Strip Silence", "7/12 tracks (13 subclips)"),
        ),
    ))
    assert summary == "Clip + Fader \u00b7 No VST3 Trim \u00b7 Bus +6.0 dB \u00b7 Prune \u00b7 Strip 7/12"
    assert "DAWproject (.dawproject)" in tip and "7/12 tracks (13 subclips)" in tip


def test_audit_warning_summarizer_covers_multi_rate_dotted_buses_and_all_daw_patterns() -> None:
    """All 5 DAWs' audit warnings — including multi-rate mismatches and dotted bus names — condense cleanly."""
    samples = [
        (
            "Cubase/Nuendo template with Clip Gain mode: Cubase ignores DAWproject clip-gain lanes on import.",
            "Cubase ignores Clip Gain",
        ),
        (
            "No VST3 Trim donor in template (VST2 excluded) \u2014 select TrackControl/Protility to synthesize.",
            "No VST3 Trim donor",
        ),
        (
            "Template has no calibrated trackcontrol VST3 donor; bus/track Slot 1 Trim will not insert.",
            "No calibrated TrackControl donor",
        ),
        (
            "Sample-rate mismatch: template audio is 48000 Hz while assigned tracks use 44100 Hz, 96000 Hz.",
            "Sample-rate mismatch (48 vs 44.1, 96 kHz)",
        ),
        (
            "Template references 3 external file(s); relative paths will be rebased on export.",
            "3 external file refs",
        ),
        (
            "Project pan law: template sets PANLAW -3.0 dB while fallback Signal-Flow Pan Law is 0.0 dB.",
            "Pan law uses template (-3.0 dB)",
        ),
        (
            "Template contains 2 Project Alternatives (000, 001); SessionPrep will target active alternative '001'.",
            "2 Project Alternatives (alt 001)",
        ),
        (
            "Slot 1 is occupied by a non-Mixtool insert on bus(es): DRUMS v2.1, FX.1. Switch Pre-Insert Trim to InputFX.",
            "Slot 1 occupied (DRUMS v2.1, FX.1)",
        ),
        (
            "Direct Routing Summing Mode is active on DRUMS \u2014 parallel destinations excluded.",
            "Direct Routing summing active",
        ),
        (
            "Folder name contains '/' ('Drums/Perc') \u2014 '/' is reserved for nested folder paths.",
            "Folder name contains '/'",
        ),
        (
            "Duplicate template folder path detected ('FX') \u2014 rename duplicate folders.",
            "Duplicate folder path",
        ),
    ]
    for raw, expected in samples:
        assert summarize_audit_warning(raw) == expected

    hdr = format_audit_banner_header([samples[0][0], samples[1][0]])
    assert hdr == "\u26a0  Template audit (2): Cubase ignores Clip Gain \u00b7 No VST3 Trim donor"
    assert format_audit_banner_header([samples[1][0]], is_blank_project=True) == "\u26a0  Blank project: No VST3 Trim donor"
    tip = format_audit_tooltip_html([samples[0][0], samples[1][0]])
    assert "Template audit (2 warnings)" in tip and samples[0][0] in tip and samples[1][0] in tip


def test_real_qt_keyboard_mouse_drag_out_plain_text_and_hidden_parent_signals(qapp: QApplication) -> None:
    """Real QTest Return/Enter/Space activation, Alt+Space passthrough, drag-out cancel, plain-text safety, and single emission."""
    win = QMainWindow()
    page = SessionAssemblyPage(win)
    win.setCentralWidget(page)
    try:
        # PlainText safety: HTML-like template tokens stay literal and tooltips/bullets escape HTML
        lbl = ElidingBannerLabel("<b>MIX</b> <Vox> & Bus")
        assert lbl.textFormat() == Qt.TextFormat.PlainText
        assert lbl.fullText() == "<b>MIX</b> <Vox> & Bus"

        w1 = "Slot 1 is occupied by a non-Mixtool insert on bus(es): <b>MIX</b> & <Vox>. Switch Pre-Insert Trim."
        page.set_daw_mode("dawproject")
        page.right_stack.setCurrentIndex(1)
        page.set_audit_warnings([w1])

        # Hidden parent: repeated set_expanded(True) must emit expanded_changed only once
        emitted: list[bool] = []
        page.no_donor_banner.expanded_changed.connect(emitted.append)
        page.no_donor_banner.set_expanded(True)
        page.no_donor_banner.set_expanded(True)
        assert emitted == [True]
        page.no_donor_banner.collapse()
        emitted.clear()

        win.resize(960, 420)
        win.show()
        qapp.processEvents()
        assert "&lt;b&gt;MIX&lt;/b&gt;" in page.no_donor_banner.details_label.text()
        assert "&lt;b&gt;MIX&lt;/b&gt;" in page.no_donor_banner.summary_label.toolTip()

        # Real QTest keyboard Return, Enter, Space on toggle_btn & Edit link inside QMainWindow
        page.no_donor_banner.toggle_btn.setFocus()
        QTest.keyClick(page.no_donor_banner.toggle_btn, Qt.Key.Key_Return)
        assert page.no_donor_banner.is_expanded()
        QTest.keyClick(page.no_donor_banner.toggle_btn, Qt.Key.Key_Enter)
        assert not page.no_donor_banner.is_expanded()
        QTest.keyClick(page.no_donor_banner.toggle_btn, Qt.Key.Key_Space)
        assert page.no_donor_banner.is_expanded()
        QTest.keyClick(page.no_donor_banner.toggle_btn, Qt.Key.Key_Space)
        assert not page.no_donor_banner.is_expanded()

        # Plain Space ShortcutOverride is accepted; Alt+Space must NOT be accepted
        plain_space = QKeyEvent(QEvent.Type.ShortcutOverride, Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier, " ")
        plain_space.setAccepted(False)
        page.no_donor_banner.toggle_btn.event(plain_space)
        assert plain_space.isAccepted()
        alt_space = QKeyEvent(QEvent.Type.ShortcutOverride, Qt.Key.Key_Space, Qt.KeyboardModifier.AltModifier, " ")
        alt_space.setAccepted(False)
        page.no_donor_banner.toggle_btn.event(alt_space)
        assert not alt_space.isAccepted()

        edit_clicks: list[bool] = []
        page.edit_config_btn.clicked.connect(lambda: edit_clicks.append(True))
        QTest.keyClick(page.edit_config_btn, Qt.Key.Key_Return)
        QTest.keyClick(page.edit_config_btn, Qt.Key.Key_Enter)
        QTest.keyClick(page.edit_config_btn, Qt.Key.Key_Space)
        assert len(edit_clicks) == 3

        # Real mouse drag-out release cancels toggle; inside click toggles; disabled banner ignores click
        QTest.mousePress(page.no_donor_label, Qt.MouseButton.LeftButton, pos=QPoint(12, 10))
        QTest.mouseRelease(page.no_donor_label, Qt.MouseButton.LeftButton, pos=QPoint(12, 180))
        assert not page.no_donor_banner.is_expanded()
        QTest.mouseClick(page.no_donor_label, Qt.MouseButton.LeftButton, pos=QPoint(12, 10))
        assert page.no_donor_banner.is_expanded()
        assert page.no_donor_banner.header_row.height() == 26
        page.no_donor_banner.setEnabled(False)
        QTest.mouseClick(page.no_donor_label, Qt.MouseButton.LeftButton, pos=QPoint(12, 10))
        assert page.no_donor_banner.is_expanded()
    finally:
        dispose_window(win)


def test_reaper_trim_variants_cubase_pregain_dedup_and_all_auto_collapse_triggers(
    qapp: QApplication, tmp_path: Path
) -> None:
    """All 4 REAPER trim plugins map accurately, Cubase Pre-Gain avoids duplicate tokens, and all 4 collapse triggers work."""
    from sessionprepgui.mainwindow import SessionPrepWindow

    win = SessionPrepWindow()
    try:
        # 1. All 4 REAPER trim plugin variants
        rp = ReaperDawProcessor(is_blank_project=True)
        win._state.active_daw_processor = rp
        expected_reaper = {
            "jsfx_volume": "JSFX Trim",
            "auto": "Auto Trim",
            "trackcontrol": "TrackControl",
            "protility": "Protility",
        }
        for key, label in expected_reaper.items():
            win._state.session_overrides["daw_processors.reaper.reaper_trim_plugin"] = key
            win.daw_controller.sync_protools_ui_mode()
            txt = win.daw_controller.page.ptx_summary_label.text()
            assert f" \u00b7 {label} \u00b7 " in txt, f"{key} produced {txt!r}"

        # 2. Cubase Pre-Gain gain mode omits duplicate "Pre-Gain" bus-trim token
        cb = CubaseDawProcessor(is_blank_project=True)
        win._state.active_daw_processor = cb
        win._state.session_overrides["daw_processors.cubase.cubase_gain_mode"] = "trim_and_fader"
        win.daw_controller.sync_protools_ui_mode()
        cb_txt = win.daw_controller.page.ptx_summary_label.text()
        assert cb_txt.count("Pre-Gain") == 1, f"Duplicate Pre-Gain in {cb_txt!r}"

        # 3. All 4 auto-collapse triggers: warnings clear, DAW mode switch, combo switch, workspace clear
        banner = win.daw_controller.page.no_donor_banner
        w = "No VST3 Trim donor in template (VST2 excluded) \u2014 add a template donor."
        for trigger in ("clear_warnings", "set_daw_mode", "clear_workspace", "new_session_dir"):
            win.daw_controller.page.set_audit_warnings([w])
            banner.set_expanded(True)
            assert banner.is_expanded()
            if trigger == "clear_warnings":
                win.daw_controller.page.set_audit_warnings([])
            elif trigger == "set_daw_mode":
                win.daw_controller.page.set_daw_mode("reaper")
            elif trigger == "clear_workspace":
                win.daw_controller.clear_workspace()
            else:
                win.persistence_controller.clear_workspace()
            assert not banner.is_expanded(), f"Trigger {trigger} failed to collapse banner"
    finally:
        dispose_window(win)


def test_narrow_360px_banners_elide_single_line_without_clipping_action_links(qapp: QApplication) -> None:
    """At 360 px right-pane width, both banners stay 28 px tall, elide right, and keep buttons unclipped."""
    page = SessionAssemblyPage()
    try:
        page.set_daw_mode("dawproject")
        long_summary = "Clip + Fader \u00b7 No VST3 Trim \u00b7 Bus +6.0 dB \u00b7 Prune \u00b7 Repaired 3/12 \u00b7 Strip 7/12"
        page.set_summary_text(long_summary, "<b>DAWproject</b><br>Full tooltip detail")
        page.set_audit_warnings([
            "Cubase/Nuendo template with Clip Gain mode: Cubase ignores DAWproject clip-gain lanes on import.",
            "No VST3 Trim donor in template (VST2 excluded) \u2014 add a template donor.",
        ])
        page.right_stack.setCurrentIndex(1)
        page.right_pane.setFixedWidth(360)
        page.show()
        qapp.processEvents()

        assert page.ptx_summary_bar.height() == 28
        assert page.ptx_summary_label.fullText() == long_summary
        assert page.ptx_summary_label.text().endswith("\u2026")
        assert "Full tooltip detail" in page.ptx_summary_label.toolTip()
        assert page.edit_config_btn.width() >= page.edit_config_btn.sizeHint().width()
        assert page.edit_config_btn.geometry().right() <= page.ptx_summary_bar.width()

        assert page.no_donor_banner.height() == 28
        assert page.no_donor_label.text().endswith("\u2026")
        assert page.no_donor_banner.toggle_btn.width() >= page.no_donor_banner.toggle_btn.sizeHint().width()
        assert page.no_donor_banner.toggle_btn.geometry().right() <= page.no_donor_banner.width()
    finally:
        dispose_window(page)
