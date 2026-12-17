"""Unit tests for per-detection triage model, persistence, table badges, and UI."""

from __future__ import annotations

from dataclasses import replace
import json
import os
from typing import Any

import pytest
from PySide6.QtCore import QEvent, QPoint, Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QApplication

from sessionprepgui.detail.report import (
    prepare_track_report,
    render_prepared_track_report,
    render_summary_html,
)
from sessionprepgui.detail.report_triage import (
    decode_triage_set_target,
    decode_triage_target,
    encode_triage_set_target,
    encode_triage_target,
    triage_button_tooltip,
    triage_note_tooltip,
)
from sessionprepgui.detail.triage_widgets import (
    DetectionNotePopover,
    SummaryTriageHeader,
    TriageController,
)
from sessionprepgui.helpers import track_analysis_label, track_analysis_tooltip
from sessionprepgui.session.io import (
    CURRENT_VERSION,
    _migrate,
    load_session,
    save_session,
)
from sessionprepgui.tracks.table_widgets import AnalysisCellLabel
from sessionpreplib.detectors import default_detectors
from sessionpreplib.models import (
    TRIAGE_ACCEPTED,
    TRIAGE_DAW_WORK,
    TRIAGE_FALSE_DETECTION,
    TRIAGE_OPEN,
    CorrectedAnalysis,
    DetectionTriageEntry,
    DetectorResult,
    IssueLocation,
    SessionContext,
    Severity,
    TrackContext,
)
from sessionpreplib.repairs import RepairRecipe
from sessionpreplib.summary import build_diagnostic_summary
from sessionpreplib.triage import (
    TRIAGE_COMMENT_MAX_LENGTH,
    TRIAGE_FILTER_ALL,
    TRIAGE_FILTER_DAW_WORK,
    TRIAGE_FILTER_HANDLED,
    TRIAGE_FILTER_OPEN,
    collect_active_triage_keys,
    collect_summary_triage_items,
    compute_session_triage_summary,
    compute_track_triage_summary,
    format_daw_work_punch_list,
    prune_stale_triage_entries,
    resolve_effective_triage,
    set_detection_triage,
)


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance()
    if isinstance(app, QApplication):
        return app
    return QApplication([])


def _configured_detectors() -> list[Any]:
    dets = default_detectors()
    for det in dets:
        det.configure({})
    return dets


def _make_track(
    filename: str,
    *,
    status: str = "OK",
    detector_results: dict[str, DetectorResult] | None = None,
    repair_recipe: RepairRecipe | None = None,
    corrected_analysis: CorrectedAnalysis | None = None,
) -> TrackContext:
    return TrackContext(
        filename=filename,
        filepath=f"/audio/{filename}",
        audio_data=None,
        samplerate=48000,
        channels=2,
        total_samples=48000,
        bitdepth="24-bit",
        subtype="PCM_24",
        duration_sec=1.0,
        status=status,
        detector_results=detector_results or {},
        repair_recipe=repair_recipe or RepairRecipe(),
        corrected_analysis=corrected_analysis,
    )


def _make_triage_session() -> tuple[SessionContext, dict[str, Any]]:
    clip_res = DetectorResult(
        "clipping",
        Severity.PROBLEM,
        "3 clipped ranges",
        {"runs": 3, "is_clipped": True},
        issues=[IssueLocation(100, 110, 0, Severity.PROBLEM, "clipping", "Clipping")],
    )
    dc_res = DetectorResult(
        "dc_offset",
        Severity.ATTENTION,
        "DC offset -28.0 dBFS",
        {"dc_db": -28.0, "is_dc_offset": True},
    )
    dc_clean = DetectorResult("dc_offset", Severity.CLEAN, "Clean", {"dc_db": -90.0, "is_dc_offset": False})
    sub_res = DetectorResult(
        "subsonic",
        Severity.INFO,
        "Subsonic energy -14 dB",
        {"subsonic_ratio_db": -14.0, "subsonic_warn": True},
        issues=[IssueLocation(200, 800, 0, Severity.INFO, "subsonic", "Subsonic", 0, 30)],
    )
    t1 = _make_track(
        "LeadVocal.wav",
        detector_results={"clipping": clip_res, "dc_offset": dc_res, "subsonic": sub_res},
        repair_recipe=RepairRecipe(dc_remove=True),
        corrected_analysis=CorrectedAnalysis("verified", {"dc_offset": dc_clean, "clipping": clip_res}),
    )
    t2 = _make_track(
        "Bass.wav",
        detector_results={
            "dc_offset": DetectorResult("dc_offset", Severity.ATTENTION, "DC offset", {"dc_db": -32.0}),
        },
    )
    t3 = _make_track("CleanPad.wav", detector_results={"clipping": DetectorResult("clipping", Severity.CLEAN, "Clean", {})})
    dets = _configured_detectors()
    session = SessionContext(tracks=[t1, t2, t3], config={}, detectors=dets)
    summary = build_diagnostic_summary(session, dets)
    return session, summary


def test_resolve_effective_triage_auto_accepted_and_explicit_open_override() -> None:
    eff_default = resolve_effective_triage(None, "Lead.wav", "dc_offset", auto_cleared=False)
    assert eff_default.status == TRIAGE_OPEN
    assert not eff_default.is_auto_accepted
    assert eff_default.comment == ""

    eff_auto = resolve_effective_triage(None, "Lead.wav", "dc_offset", auto_cleared=True)
    assert eff_auto.status == TRIAGE_ACCEPTED
    assert eff_auto.is_auto_accepted
    assert eff_auto.display_label == "Accepted (auto)"

    # Explicit Open override beats auto_cleared.
    triage_map: dict[tuple[str | None, str], DetectionTriageEntry] = {}
    set_detection_triage(
        triage_map, "Lead.wav", "dc_offset", status=TRIAGE_OPEN, comment="Still audible", auto_cleared=True
    )
    entry = triage_map[("Lead.wav", "dc_offset")]
    assert entry.override_auto is True
    eff_override = resolve_effective_triage(triage_map, "Lead.wav", "dc_offset", auto_cleared=True)
    assert eff_override.status == TRIAGE_OPEN
    assert not eff_override.is_auto_accepted
    assert eff_override.comment == "Still audible"

    # Comment added while preserving auto-Accepted reverts to Open if repair is removed, keeping comment.
    set_detection_triage(
        triage_map,
        "Lead.wav",
        "dc_offset",
        status=TRIAGE_ACCEPTED,
        comment="Verified null test",
        auto_cleared=True,
        preserve_auto=True,
    )
    preserved = triage_map[("Lead.wav", "dc_offset")]
    assert preserved.status == TRIAGE_OPEN and preserved.override_auto is False
    assert resolve_effective_triage(triage_map, "Lead.wav", "dc_offset", auto_cleared=True).is_auto_accepted is True
    reverted = resolve_effective_triage(triage_map, "Lead.wav", "dc_offset", auto_cleared=False)
    assert reverted.status == TRIAGE_OPEN
    assert reverted.comment == "Verified null test"

    # Explicit manual Accepted survives even when auto_cleared is False.
    set_detection_triage(
        triage_map, "Lead.wav", "dc_offset", status=TRIAGE_ACCEPTED, comment="Reviewed in RX", auto_cleared=False
    )
    manual = resolve_effective_triage(triage_map, "Lead.wav", "dc_offset", auto_cleared=False)
    assert manual.status == TRIAGE_ACCEPTED and not manual.is_auto_accepted


def test_set_detection_triage_prunes_default_and_clamps_comment() -> None:
    triage_map: dict[tuple[str | None, str], DetectionTriageEntry] = {}
    long_note = "  " + ("x" * (TRIAGE_COMMENT_MAX_LENGTH + 40)) + "  "
    set_detection_triage(triage_map, "Kick.wav", "clipping", status=TRIAGE_DAW_WORK, comment=long_note)
    assert len(triage_map[("Kick.wav", "clipping")].comment) == TRIAGE_COMMENT_MAX_LENGTH

    # Resetting back to Open + empty note removes default entry.
    set_detection_triage(triage_map, "Kick.wav", "clipping", status=TRIAGE_OPEN, comment="   ")
    assert ("Kick.wav", "clipping") not in triage_map

    with pytest.raises(ValueError, match="Invalid triage status"):
        set_detection_triage(triage_map, "Kick.wav", "clipping", status="invalid_status")


def test_track_triage_summary_counts_trackable_and_info_separately() -> None:
    session, _summary = _make_triage_session()
    t1 = session.tracks[0]
    # Initially: dc_offset is auto-Fixed (1/2 handled), clipping is Open (Problem), subsonic is Info (excluded).
    s0 = compute_track_triage_summary(t1, session.detectors, session.detection_triage, config=session.config)
    assert s0.total_trackable == 2
    assert s0.handled_trackable == 1
    assert s0.open_trackable == 1
    assert s0.open_problems == 1
    assert s0.open_attention == 0
    assert s0.accepted_count == 1
    assert s0.total_information == 1

    # Mark clipping as DAW Work -> 2/2 handled, 0 open, 1 DAW Work.
    set_detection_triage(session.detection_triage, t1.filename, "clipping", status=TRIAGE_DAW_WORK, comment="RX De-clip")
    s1 = compute_track_triage_summary(t1, session.detectors, session.detection_triage, config=session.config)
    assert s1.is_complete is True
    assert s1.handled_trackable == 2
    assert s1.daw_work_count == 1
    assert s1.open_problems == 0


def test_summary_triage_items_ordering_filtering_and_daw_punch_list() -> None:
    session, summary = _make_triage_session()
    summary["problems"].append({
        "detector_id": "format_consistency",
        "title": "Sample Rate Mismatch",
        "hint": "Resample before transfer",
        "items": ["Mixed 44.1 kHz and 48 kHz"],
        "item_refs": [],
        "standalone": True,
    })
    before_order = [
        (it.category, it.track_filename, it.finding_id)
        for it in collect_summary_triage_items(summary, session)
    ]
    set_detection_triage(session.detection_triage, "LeadVocal.wav", "clipping", status=TRIAGE_DAW_WORK, comment="De-clip chorus")
    set_detection_triage(session.detection_triage, "Bass.wav", "dc_offset", status=TRIAGE_ACCEPTED, comment="Analog synth")

    items = collect_summary_triage_items(summary, session)
    after_order = [(it.category, it.track_filename, it.finding_id) for it in items]
    # Toggling triage status must keep Summary row order completely stable (no jumping on click).
    assert after_order == before_order
    trackable_items = [it for it in items if it.severity in ("problem", "attention")]
    assert [it.category for it in trackable_items] == ["problems", "problems", "attention", "attention"]
    assert [(it.track_filename, it.finding_id) for it in trackable_items] == [
        ("LeadVocal.wav", "clipping"),
        (None, "format_consistency"),
        ("Bass.wav", "dc_offset"),
        ("LeadVocal.wav", "dc_offset"),
    ]
    assert [it.effective.status for it in trackable_items] == [
        TRIAGE_DAW_WORK,
        TRIAGE_OPEN,
        TRIAGE_ACCEPTED,
        TRIAGE_ACCEPTED,
    ]

    s_sum = compute_session_triage_summary(summary, session)
    assert s_sum.total_trackable == 4
    assert s_sum.open_count == 1
    assert s_sum.daw_work_count == 1
    assert s_sum.accepted_count == 2
    assert s_sum.handled_trackable == 3
    assert s_sum.pct_handled == 75
    assert s_sum.info_count == 1

    punch = format_daw_work_punch_list(items)
    assert "DAW Work Punch List" in punch
    assert "LeadVocal.wav" in punch
    assert "De-clip chorus" in punch
    assert "Bass.wav" not in punch


def test_prune_stale_triage_entries_drops_missing_findings_and_tracks() -> None:
    session, summary = _make_triage_session()
    set_detection_triage(session.detection_triage, "LeadVocal.wav", "clipping", status=TRIAGE_DAW_WORK, comment="Keep me")
    set_detection_triage(session.detection_triage, "Deleted.wav", "clipping", status=TRIAGE_ACCEPTED, comment="Stale track")
    set_detection_triage(session.detection_triage, "Bass.wav", "clipping", status=TRIAGE_ACCEPTED, comment="Stale finding")
    set_detection_triage(session.detection_triage, None, "format_consistency", status=TRIAGE_ACCEPTED, comment="Stale session")

    active = collect_active_triage_keys(session, summary)
    pruned = prune_stale_triage_entries(session.detection_triage, active)
    assert list(pruned.keys()) == [("LeadVocal.wav", "clipping")]


def test_session_io_v10_migration_and_v11_triage_roundtrip(tmp_path: Any) -> None:
    assert CURRENT_VERSION == 11
    v10 = {
        "version": 10,
        "source_dir": str(tmp_path),
        "session_config": {},
        "session_groups": [],
        "tracks": [],
    }
    migrated = _migrate(v10)
    assert migrated["version"] == 11
    assert migrated["detection_triage"] == []

    session, _ = _make_triage_session()
    triage_map: dict[tuple[str | None, str], DetectionTriageEntry] = {}
    set_detection_triage(triage_map, "LeadVocal.wav", "clipping", status=TRIAGE_DAW_WORK, comment="De-clip in PT")
    set_detection_triage(triage_map, "LeadVocal.wav", "dc_offset", status=TRIAGE_OPEN, comment="Double-check", auto_cleared=True)
    set_detection_triage(triage_map, None, "format_consistency", status=TRIAGE_ACCEPTED, comment="Intentional")
    triage_map[("CleanPad.wav", "clipping")] = DetectionTriageEntry(TRIAGE_OPEN, "", False)

    out_path = os.path.join(tmp_path, "test.spsession")
    save_session(
        out_path,
        {
            "source_dir": str(tmp_path),
            "session_config": {},
            "session_groups": [],
            "tracks": session.tracks,
            "detection_triage": triage_map,
        },
    )
    loaded = load_session(out_path)
    restored = loaded["detection_triage"]
    assert ("CleanPad.wav", "clipping") not in restored
    assert restored[("LeadVocal.wav", "clipping")] == DetectionTriageEntry(TRIAGE_DAW_WORK, "De-clip in PT", False)
    assert restored[("LeadVocal.wav", "dc_offset")] == DetectionTriageEntry(TRIAGE_OPEN, "Double-check", True)
    assert restored[(None, "format_consistency")] == DetectionTriageEntry(TRIAGE_ACCEPTED, "Intentional", False)

    # Legacy .spsession entries with status="fixed" migrate cleanly to "accepted".
    legacy_path = os.path.join(tmp_path, "legacy_fixed.spsession")
    with open(out_path, encoding="utf-8") as fh:
        legacy_raw = json.load(fh)
    legacy_raw["detection_triage"] = [
        {"track": "LeadVocal.wav", "finding": "clipping", "status": "fixed", "comment": "Cleaned in RX"},
        {"track": "Bass.wav", "finding": "dc_offset", "status": "fixed", "override_auto": True},
    ]
    with open(legacy_path, "w", encoding="utf-8") as fh:
        json.dump(legacy_raw, fh)
    migrated_triage = load_session(legacy_path)["detection_triage"]
    assert migrated_triage[("LeadVocal.wav", "clipping")] == DetectionTriageEntry(TRIAGE_ACCEPTED, "Cleaned in RX", False)
    assert migrated_triage[("Bass.wav", "dc_offset")] == DetectionTriageEntry(TRIAGE_ACCEPTED, "", True)

    bad_path = os.path.join(tmp_path, "bad.spsession")
    with open(out_path, encoding="utf-8") as fh:
        raw = json.load(fh)
    raw["detection_triage"] = [{"track": "LeadVocal.wav", "finding_id": "clipping", "status": "bogus"}]
    with open(bad_path, "w", encoding="utf-8") as fh:
        json.dump(raw, fh)
    with pytest.raises(ValueError, match="detection_triage"):
        load_session(bad_path)


def test_track_analysis_label_reflects_remaining_open_partial_complete_and_sort_order(qapp: QApplication) -> None:
    err_track = _make_track("0_Err.wav", status="Error: corrupt")
    p_untouched = _make_track(
        "1_P_untouched.wav",
        detector_results={"clipping": DetectorResult("clipping", Severity.PROBLEM, "Clip", {})},
    )
    p_partial = _make_track(
        "2_P_partial.wav",
        detector_results={
            "clipping": DetectorResult("clipping", Severity.PROBLEM, "Clip", {}),
            "dc_offset": DetectorResult("dc_offset", Severity.ATTENTION, "DC", {}),
        },
    )
    a_untouched = _make_track(
        "3_A_untouched.wav",
        detector_results={"dc_offset": DetectorResult("dc_offset", Severity.ATTENTION, "DC", {})},
    )
    complete_daw = _make_track(
        "4_Complete_DAW.wav",
        detector_results={"clipping": DetectorResult("clipping", Severity.PROBLEM, "Clip", {})},
    )
    complete_clean = _make_track(
        "5_Complete.wav",
        detector_results={"dc_offset": DetectorResult("dc_offset", Severity.ATTENTION, "DC", {})},
    )
    info_only = _make_track(
        "6_Info.wav",
        detector_results={"subsonic": DetectorResult("subsonic", Severity.INFO, "Subsonic", {})},
    )
    ok_track = _make_track("7_OK.wav")

    triage_map: dict[tuple[str | None, str], DetectionTriageEntry] = {}
    set_detection_triage(triage_map, p_partial.filename, "dc_offset", status=TRIAGE_ACCEPTED)
    set_detection_triage(triage_map, complete_daw.filename, "clipping", status=TRIAGE_DAW_WORK, comment="Fix in PT")
    set_detection_triage(triage_map, complete_clean.filename, "dc_offset", status=TRIAGE_ACCEPTED)

    tracks = [err_track, p_untouched, p_partial, a_untouched, complete_daw, complete_clean, info_only, ok_track]
    results = [track_analysis_label(t, None, triage_map) for t in tracks]
    sort_keys = [r[3] for r in results]
    assert sort_keys == sorted(sort_keys)

    assert "1P" in results[2][0] and "1/2" in results[2][0]
    assert "\u2713 1/1" in results[4][0] and "1 DAW" in results[4][0]
    assert "\u2713 1/1" in results[5][0] and "DAW" not in results[5][0]
    assert results[6][0] == "1I"
    assert results[7][0] == "OK"

    tip = track_analysis_tooltip(complete_daw, None, triage_map)
    assert "Triage: 1/1 handled" in tip and "1 DAW Work" in tip

    lbl = AnalysisCellLabel(results[4][1])
    assert "background: transparent;" in lbl.styleSheet()
    lbl.set_selected(True)
    assert "#1e1e1e" in lbl.styleSheet() and "#6ca8e6" in lbl.styleSheet()
    lbl.set_selected(False)
    assert "#1e1e1e" not in lbl.styleSheet()


def test_file_report_renders_inline_triage_buttons_notes_and_responsive_layouts() -> None:
    session, _ = _make_triage_session()
    t1 = session.tracks[0]
    set_detection_triage(session.detection_triage, t1.filename, "clipping", status=TRIAGE_DAW_WORK, comment="De-clip in RX")
    data = prepare_track_report(t1, session, show_clean=False)

    wide_html = render_prepared_track_report(data, compact=False, narrow=False)
    assert "report-details:" not in wide_html
    assert "2 of 2 triaged" in wide_html
    assert "ui-triage-daw-on.svg" in wide_html
    assert "ui-triage-accepted-auto.svg" in wide_html
    assert "ui-triage-fixed-" not in wide_html
    assert "ui-triage-note-on.svg" in wide_html
    assert "De-clip in RX" in wide_html
    assert "report-triage-set:" in wide_html
    assert "report-triage-note:" in wide_html
    assert "report-triage-note-edit:" in wide_html

    compact_html = render_prepared_track_report(data, compact=True, narrow=False)
    assert "report-details:" not in compact_html
    assert "ui-triage-daw-on.svg" in compact_html
    assert "De-clip in RX" in compact_html

    narrow_html = render_prepared_track_report(data, narrow=True)
    assert "ui-triage-daw-on.svg" in narrow_html
    assert 'width="22" height="22"' in narrow_html
    assert ">+ Note<" not in narrow_html and ">Edit note<" not in narrow_html

    assert decode_triage_target(encode_triage_target("Sub/Mix #1.wav", "subsonic-local")) == (
        "Sub/Mix #1.wav",
        "subsonic-local",
    )
    assert decode_triage_target(encode_triage_target(None, "format_consistency")) == ("", "format_consistency")
    assert decode_triage_set_target(encode_triage_set_target("Sub/Mix #1.wav", "subsonic-local", TRIAGE_DAW_WORK)) == (
        "Sub/Mix #1.wav",
        "subsonic-local",
        TRIAGE_DAW_WORK,
    )


def test_summary_report_renders_filtered_views_daw_punch_cards_and_empty_states() -> None:
    session, summary = _make_triage_session()
    set_detection_triage(session.detection_triage, "LeadVocal.wav", "clipping", status=TRIAGE_DAW_WORK, comment="Fix chorus clip")

    html_all = render_summary_html(summary, session=session, triage_filter=TRIAGE_FILTER_ALL)
    assert "LeadVocal.wav" in html_all and "Bass.wav" in html_all
    assert "ui-triage-daw-on.svg" in html_all and "ui-triage-accepted-auto.svg" in html_all
    assert "ui-triage-fixed-" not in html_all

    html_open = render_summary_html(summary, session=session, triage_filter=TRIAGE_FILTER_OPEN)
    assert "Bass.wav" in html_open
    assert "Fix chorus clip" not in html_open

    html_daw = render_summary_html(summary, session=session, triage_filter=TRIAGE_FILTER_DAW_WORK)
    assert "Copy punch list" in html_daw
    assert "report-copy-punchlist:daw_work" in html_daw
    assert "Fix chorus clip" in html_daw

    html_handled = render_summary_html(summary, session=session, triage_filter=TRIAGE_FILTER_HANDLED)
    assert "LeadVocal.wav" in html_handled

    set_detection_triage(session.detection_triage, "LeadVocal.wav", "clipping", status=TRIAGE_ACCEPTED)
    set_detection_triage(session.detection_triage, "Bass.wav", "dc_offset", status=TRIAGE_ACCEPTED)
    assert "No findings flagged for DAW Work." in render_summary_html(
        summary, session=session, triage_filter=TRIAGE_FILTER_DAW_WORK
    )
    assert "All 3 Problem &amp; Attention findings triaged." in render_summary_html(
        summary, session=session, triage_filter=TRIAGE_FILTER_OPEN
    )


def test_summary_triage_header_progress_filters_and_narrow_wrap(qapp: QApplication) -> None:
    session, summary = _make_triage_session()
    set_detection_triage(session.detection_triage, "LeadVocal.wav", "clipping", status=TRIAGE_DAW_WORK)
    s_sum = compute_session_triage_summary(summary, session)

    header = SummaryTriageHeader()
    header.resize(900, 80)
    header.show()
    header.update_summary(s_sum)
    qapp.processEvents()

    assert header.isVisible()
    assert "2 of 3 handled (67%)" in header.progress_label.text()
    assert header.filter_buttons[TRIAGE_FILTER_ALL].text() == "All (3)"
    assert header.filter_buttons[TRIAGE_FILTER_OPEN].text() == "Open (1)"
    assert header.filter_buttons[TRIAGE_FILTER_DAW_WORK].text() == "DAW Work (1)"
    assert header.filter_buttons[TRIAGE_FILTER_HANDLED].text() == "Handled (2)"
    assert header.counts_label.isVisible()
    assert "Fixed" not in header.counts_label.text()
    assert "1 Accepted" in header.counts_label.text()

    emitted: list[str] = []
    header.filterChanged.connect(emitted.append)
    header.filter_buttons[TRIAGE_FILTER_DAW_WORK].click()
    assert emitted == [TRIAGE_FILTER_DAW_WORK]
    assert header.active_filter == TRIAGE_FILTER_DAW_WORK

    header.resize(500, 120)
    qapp.processEvents()
    assert header._wrapped is True
    assert not header.counts_label.isVisible()

    header.update_summary(replace(s_sum, total_trackable=0))
    assert not header.isVisible()
    header.close()


def test_detection_note_popover_status_selection_shortcuts_clear_and_wrap(qapp: QApplication) -> None:
    pop = DetectionNotePopover(
        title="DC Offset",
        track_label="LeadVocal.wav",
        current_status=TRIAGE_ACCEPTED,
        is_auto_accepted=True,
        current_comment="Verified",
    )
    pop.show_anchored(QPoint(400, 300), max_width=476)
    qapp.processEvents()
    assert len(pop.status_buttons) == 4
    assert pop.clear_btn.isVisible()
    assert pop._pills_wrapped is False
    # Only the active status pill uses its semantic tint (and keeps it on hover); unselected pills stay neutral muted.
    acc_css = pop.status_buttons[TRIAGE_ACCEPTED].styleSheet()
    assert "#1d3322" in acc_css and "#666666" not in acc_css
    assert "#262626" in pop.status_buttons[TRIAGE_DAW_WORK].styleSheet()
    assert "#666666" in pop.status_buttons[TRIAGE_DAW_WORK].styleSheet()
    assert "#262626" in pop.status_buttons[TRIAGE_FALSE_DETECTION].styleSheet()

    saved: list[tuple[str, str, bool]] = []
    pop.saved.connect(lambda st, note, keep: saved.append((st, note, keep)))

    pop.note_edit.setPlainText("Verified with null test")
    ctrl_enter = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Return, Qt.KeyboardModifier.ControlModifier)
    QApplication.sendEvent(pop.note_edit, ctrl_enter)
    assert saved == [(TRIAGE_ACCEPTED, "Verified with null test", True)]

    pop2 = DetectionNotePopover(
        title="Clipping",
        track_label="LeadVocal.wav",
        current_status=TRIAGE_OPEN,
        is_auto_accepted=False,
        current_comment="Old note",
    )
    pop2.show_anchored(QPoint(200, 200), max_width=360)
    qapp.processEvents()
    assert pop2._pills_wrapped is True
    pop2.status_buttons[TRIAGE_FALSE_DETECTION].click()
    pop2.clear_btn.click()
    assert pop2.note_edit.toPlainText() == ""
    assert not pop2.clear_btn.isVisible()

    cancelled: list[bool] = []
    pop2.cancelled.connect(lambda: cancelled.append(True))
    esc_ev = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier)
    QApplication.sendEvent(pop2.note_edit, esc_ev)
    assert cancelled == [True]


def test_inline_triage_toggle_tooltips_and_controller_mutations(qapp: QApplication) -> None:
    session, summary = _make_triage_session()
    header = SummaryTriageHeader()
    eff_auto = resolve_effective_triage(session.detection_triage, "LeadVocal.wav", "dc_offset", auto_cleared=True)
    assert "Accepted (auto)" in triage_button_tooltip(TRIAGE_ACCEPTED, eff_auto)
    assert "Click to set" in triage_button_tooltip(TRIAGE_DAW_WORK, eff_auto)
    assert "Add note" in triage_note_tooltip(eff_auto)

    from sessionprepgui.state import WorkspaceState

    state = WorkspaceState(config={})
    state.session = session
    state.summary = summary
    state.current_track = session.tracks[0]

    status_msgs: list[str] = []
    refreshed_analysis: list[bool] = []
    refreshed_files: list[str] = []
    rendered_summaries: list[str] = []

    class _FakeShell:
        def show_status(self, msg: str) -> None:
            status_msgs.append(msg)

        def dialog_parent(self) -> Any:
            return header

    class _FakeTable:
        def refresh_analysis_column(self) -> None:
            refreshed_analysis.append(True)

    class _FakeDetail:
        def __init__(self) -> None:
            self.active_filter = TRIAGE_FILTER_ALL

        def set_summary_triage_filter(self, flt: str) -> None:
            self.active_filter = flt
            rendered_summaries.append(flt)

        def render_summary(self) -> None:
            rendered_summaries.append(self.active_filter)

        def refresh_file_report(self, track: Any) -> None:
            refreshed_files.append(track.filename)

    detail = _FakeDetail()
    ctrl = TriageController(
        state=state,
        shell=_FakeShell(),  # type: ignore[arg-type]
        summary_header=header,
        table_ctrl=_FakeTable(),  # type: ignore[arg-type]
        detail_ctrl=detail,  # type: ignore[arg-type]
    )
    # Single-click toggle sets DAW Work; clicking DAW Work a second time resets to Open.
    ctrl.toggle_triage("LeadVocal.wav", "clipping", TRIAGE_DAW_WORK)
    assert session.detection_triage[("LeadVocal.wav", "clipping")].status == TRIAGE_DAW_WORK
    assert refreshed_analysis == [True]
    assert refreshed_files == ["LeadVocal.wav"]
    assert rendered_summaries == [TRIAGE_FILTER_ALL]
    ctrl.toggle_triage("LeadVocal.wav", "clipping", TRIAGE_DAW_WORK)
    assert ("LeadVocal.wav", "clipping") not in session.detection_triage

    # Clicking already-active Accepted (auto) explicitly reopens it with override_auto=True.
    ctrl.toggle_triage("LeadVocal.wav", "dc_offset", TRIAGE_ACCEPTED)
    reopened = session.detection_triage[("LeadVocal.wav", "dc_offset")]
    assert reopened.status == TRIAGE_OPEN and reopened.override_auto is True

    # Setting DAW Work + note and copying punch list works end to end.
    ctrl.apply_triage("LeadVocal.wav", "clipping", status=TRIAGE_DAW_WORK, comment="Fix in PT")
    ctrl.copy_daw_work_punch_list()
    clip_text = QApplication.clipboard().text()
    assert "LeadVocal.wav" in clip_text and "Fix in PT" in clip_text
    assert "Copied 1 DAW Work item" in status_msgs[-1]
    header.close()


def test_report_browser_emits_triage_and_punchlist_signals(qapp: QApplication) -> None:
    from PySide6.QtCore import QUrl

    from sessionprepgui.detail.browser import ReportBrowser

    session, summary = _make_triage_session()
    set_detection_triage(session.detection_triage, "LeadVocal.wav", "clipping", status=TRIAGE_DAW_WORK, comment="Fix")

    browser = ReportBrowser({})
    browser.resize(960, 600)
    browser.show()
    browser.present_track(session.tracks[0], session, show_clean=False)
    qapp.processEvents()

    toggles: list[tuple[str, str, str]] = []
    notes: list[tuple[str, str]] = []
    copies: list[bool] = []
    browser.triageToggleRequested.connect(lambda trk, fid, st: toggles.append((trk, fid, st)))
    browser.triageNoteRequested.connect(lambda trk, fid, _pt: notes.append((trk, fid)))
    browser.copyPunchListRequested.connect(lambda: copies.append(True))

    browser.activate_report_link(QUrl("report-triage-set:LeadVocal.wav/clipping/daw_work"))
    browser.activate_report_link(QUrl("report-triage-note:LeadVocal.wav/clipping"))
    browser.present_summary(summary, session=session, triage_filter=TRIAGE_FILTER_DAW_WORK)
    qapp.processEvents()
    browser.activate_report_link(QUrl("report-copy-punchlist:daw_work"))

    assert toggles == [("LeadVocal.wav", "clipping", "daw_work")]
    assert notes == [("LeadVocal.wav", "clipping")]
    assert copies == [True]
    browser.close()


def test_triage_edge_cases_url_encoding_group_color_and_resize(qapp: QApplication) -> None:
    from PySide6.QtCore import QUrl
    from PySide6.QtGui import QColor
    from PySide6.QtWidgets import QTableWidgetItem

    from sessionprepgui.detail.browser import ReportBrowser
    from sessionprepgui.helpers import esc
    from sessionprepgui.tracks.table_widgets import _make_analysis_cell
    from sessionprepgui.widgets import BatchEditTableWidget
    from sessionpreplib.triage import deserialize_triage_map

    # Subfolder '/' and literal '%20' filenames survive QUrl activation without double-unquoting.
    browser = ReportBrowser({})
    got: list[tuple[str, str, str]] = []
    browser.triageToggleRequested.connect(lambda trk, fid, st: got.append((trk, fid, st)))
    for fn, fid, st in (
        ("Drums/Kick 100% #1.wav", "subsonic-local", TRIAGE_DAW_WORK),
        ("Track%201.wav", "clipping", TRIAGE_ACCEPTED),
    ):
        target = encode_triage_set_target(fn, fid, st)
        browser.activate_report_link(QUrl(f"report-triage-set:{target}"))
    assert got == [
        ("Drums/Kick 100% #1.wav", "subsonic-local", TRIAGE_DAW_WORK),
        ("Track%201.wav", "clipping", TRIAGE_ACCEPTED),
    ]
    browser.close()

    # B6: HTML attribute escaping covers quotes.
    assert "&quot;" in esc('Lead "Dry".wav') and "&#x27;" in esc("Bob's.wav")

    # W11: Empty-string track is rejected by deserialize_triage_map.
    with pytest.raises(ValueError, match="track"):
        deserialize_triage_map([{"track": "", "finding": "clipping", "status": TRIAGE_ACCEPTED}])

    # W3: Group row tint preserves AnalysisCellLabel selected capsule and invariant sizeHint.
    tbl = BatchEditTableWidget()
    tbl.setColumnCount(2)
    tbl.setRowCount(1)
    tbl.setItem(0, 0, QTableWidgetItem("Lead.wav"))
    lbl, item = _make_analysis_cell('<span style="color:#44cc44">✓ 1/1</span>', 1)
    tbl.setItem(0, 1, item)
    tbl.setCellWidget(0, 1, lbl)
    lbl.ensurePolished()
    unselected_w = lbl.sizeHint().width()
    tbl.selectRow(0)
    lbl.ensurePolished()
    assert lbl.sizeHint().width() == unselected_w
    tbl.apply_row_color(0, QColor("#2a3540"))
    assert lbl.selected_capsule is True and "#1e1e1e" in lbl.styleSheet()
    tbl.close()

    # W2: Narrow -> wide resize resets column stretch on SummaryTriageHeader.
    hdr = SummaryTriageHeader()
    hdr.resize(900, 90)
    hdr.show()
    hdr.resize(480, 120)
    qapp.processEvents()
    hdr.resize(900, 90)
    qapp.processEvents()
    assert hdr._filter_grid.columnStretch(3) == 0 and hdr._filter_grid.columnStretch(5) == 1
    hdr.close()

    # W5: Ctrl+Enter saves popover even when focus is on a status pill button.
    pop = DetectionNotePopover(
        title="Clipping", track_label="Lead.wav", current_status=TRIAGE_OPEN, is_auto_accepted=False, current_comment=""
    )
    saved: list[str] = []
    pop.saved.connect(lambda st, _note, _keep: saved.append(st))
    pop.show_anchored(QPoint(300, 300))
    pop.status_buttons[TRIAGE_ACCEPTED].click()
    ev = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Return, Qt.KeyboardModifier.ControlModifier)
    QApplication.sendEvent(pop, ev)
    assert saved == [TRIAGE_ACCEPTED]


def _anchor_center_point(browser: Any, href: str) -> QPoint:
    cur = browser._anchor_cursor(href=href)
    assert cur is not None, f"Anchor not found: {href}"
    rect = browser._anchor_viewport_rect(href, QPoint(0, 0))
    return rect.center()


def test_inline_triage_pointer_double_click_drag_cancel_and_keyboard_focus(qapp: QApplication) -> None:
    from PySide6.QtCore import QPointF
    from PySide6.QtGui import QMouseEvent

    from sessionprepgui.detail.browser import ReportBrowser

    session, _summary = _make_triage_session()
    browser = ReportBrowser({})
    browser.resize(960, 600)
    browser.show()
    browser.present_track(session.tracks[0], session, show_clean=False)
    qapp.processEvents()

    toggles: list[tuple[str, str, str]] = []
    browser.triageToggleRequested.connect(lambda trk, fid, st: toggles.append((trk, fid, st)))

    acc_href = f"report-triage-set:{encode_triage_set_target('LeadVocal.wav', 'clipping', TRIAGE_ACCEPTED)}"
    pt = _anchor_center_point(browser, acc_href)
    lpt = QPointF(pt)

    def _mouse(ev_type: QEvent.Type, local: QPointF) -> None:
        ev = QMouseEvent(
            ev_type,
            local,
            QPointF(browser.viewport().mapToGlobal(local.toPoint())),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton if ev_type != QEvent.Type.MouseButtonRelease else Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
        )
        QApplication.sendEvent(browser.viewport(), ev)

    # Single click emits once and leaves no Qt text/icon selection.
    _mouse(QEvent.Type.MouseButtonPress, lpt)
    _mouse(QEvent.Type.MouseButtonRelease, lpt)
    assert toggles == [("LeadVocal.wav", "clipping", TRIAGE_ACCEPTED)]
    assert not browser.textCursor().hasSelection()

    # Rapid double-click toggles cleanly on the second click without selecting the icon.
    _mouse(QEvent.Type.MouseButtonDblClick, lpt)
    _mouse(QEvent.Type.MouseButtonRelease, lpt)
    assert len(toggles) == 2
    assert not browser.textCursor().hasSelection()

    # Dragging off before release cancels without emitting.
    _mouse(QEvent.Type.MouseButtonPress, lpt)
    _mouse(QEvent.Type.MouseButtonRelease, QPointF(5.0, 5.0))
    assert len(toggles) == 2

    # Keyboard focus + Enter activates and survives present_track re-render.
    browser.setFocus()
    assert browser._focus_exact_href(acc_href) is True
    enter_ev = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Return, Qt.KeyboardModifier.NoModifier)
    QApplication.sendEvent(browser, enter_ev)
    assert len(toggles) == 3
    browser.present_track(session.tracks[0], session, show_clean=False)
    assert browser.textCursor().charFormat().anchorHref() == acc_href
    browser.close()


def test_inline_triage_tooltip_shows_switches_hides_and_escapes_html(qapp: QApplication) -> None:
    from PySide6.QtCore import QEventLoop, QPointF, QTimer
    from PySide6.QtGui import QHelpEvent, QMouseEvent
    from PySide6.QtWidgets import QToolTip

    from sessionprepgui.detail.browser import ReportBrowser

    session, _summary = _make_triage_session()
    set_detection_triage(
        session.detection_triage,
        "LeadVocal.wav",
        "clipping",
        status=TRIAGE_DAW_WORK,
        comment="HPF <30Hz> & <b>de-clip</b>",
    )
    browser = ReportBrowser({})
    browser.resize(960, 600)
    browser.show()
    browser.present_track(session.tracks[0], session, show_clean=False)
    qapp.processEvents()

    acc_href = f"report-triage-set:{encode_triage_set_target('LeadVocal.wav', 'clipping', TRIAGE_ACCEPTED)}"
    daw_href = f"report-triage-set:{encode_triage_set_target('LeadVocal.wav', 'clipping', TRIAGE_DAW_WORK)}"
    note_href = f"report-triage-note:{encode_triage_target('LeadVocal.wav', 'clipping')}"

    def _help(pt: QPoint) -> None:
        ev = QHelpEvent(QEvent.Type.ToolTip, pt, browser.viewport().mapToGlobal(pt))
        QApplication.sendEvent(browser.viewport(), ev)

    def _move(pt: QPoint) -> None:
        ev = QMouseEvent(
            QEvent.Type.MouseMove,
            QPointF(pt),
            QPointF(browser.viewport().mapToGlobal(pt)),
            Qt.MouseButton.NoButton,
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
        )
        QApplication.sendEvent(browser.viewport(), ev)

    p_acc = _anchor_center_point(browser, acc_href)
    p_daw = _anchor_center_point(browser, daw_href)
    p_note = _anchor_center_point(browser, note_href)
    assert browser.anchorAt(p_acc) == acc_href
    assert browser.anchorAt(p_daw) == daw_href
    assert browser.anchorAt(p_note) == note_href

    _help(p_acc)
    assert QToolTip.isVisible() and "Accepted:" in QToolTip.text()

    # Moving to an adjacent button switches immediately without showing stale Accepted text.
    _move(p_daw)
    qapp.processEvents()
    assert QToolTip.isVisible() and "DAW Work (active):" in QToolTip.text()

    # Moving onto empty viewport space dismisses the tooltip (after Qt's 300ms hideTip timer).
    _move(QPoint(5, 5))
    loop = QEventLoop()
    QTimer.singleShot(350, loop.quit)
    loop.exec()
    assert not QToolTip.isVisible()
    _help(QPoint(5, 5))
    qapp.processEvents()
    assert not QToolTip.isVisible()

    # Note tooltip with '<...>' is HTML-escaped rather than interpreted as markup.
    _help(p_note)
    assert QToolTip.isVisible()
    assert "&lt;30Hz&gt;" in QToolTip.text() and "&lt;b&gt;de-clip&lt;/b&gt;" in QToolTip.text()
    QToolTip.hideText()
    browser.close()


def test_toggle_triage_preserves_notes_and_ignores_invalid_inputs(qapp: QApplication) -> None:
    from PySide6.QtCore import QUrl

    from sessionprepgui.detail.browser import ReportBrowser
    from sessionprepgui.state import WorkspaceState

    session, summary = _make_triage_session()
    header = SummaryTriageHeader()
    state = WorkspaceState(config={})
    state.session = session
    state.summary = summary
    state.current_track = session.tracks[0]

    class _NoopShell:
        def show_status(self, _msg: str) -> None:
            pass

        def dialog_parent(self) -> Any:
            return header

    class _NoopTable:
        def refresh_analysis_column(self) -> None:
            pass

    class _NoopDetail:
        def set_summary_triage_filter(self, _flt: str) -> None:
            pass

        def render_summary(self) -> None:
            pass

        def refresh_file_report(self, _track: Any) -> None:
            pass

    ctrl = TriageController(
        state=state,
        shell=_NoopShell(),  # type: ignore[arg-type]
        summary_header=header,
        table_ctrl=_NoopTable(),  # type: ignore[arg-type]
        detail_ctrl=_NoopDetail(),  # type: ignore[arg-type]
    )

    # Note preserved across Open -> Accepted -> Open toggles.
    ctrl.apply_triage("LeadVocal.wav", "clipping", status=TRIAGE_OPEN, comment="Keep watching")
    ctrl.toggle_triage("LeadVocal.wav", "clipping", TRIAGE_ACCEPTED)
    assert session.detection_triage[("LeadVocal.wav", "clipping")].status == TRIAGE_ACCEPTED
    assert session.detection_triage[("LeadVocal.wav", "clipping")].comment == "Keep watching"
    ctrl.toggle_triage("LeadVocal.wav", "clipping", TRIAGE_ACCEPTED)
    assert session.detection_triage[("LeadVocal.wav", "clipping")].status == TRIAGE_OPEN
    assert session.detection_triage[("LeadVocal.wav", "clipping")].comment == "Keep watching"

    # Note preserved when reopening or switching an auto-accepted finding.
    ctrl.apply_triage("LeadVocal.wav", "dc_offset", status=TRIAGE_ACCEPTED, comment="Auto note", auto_cleared=True, preserve_auto=True)
    ctrl.toggle_triage("LeadVocal.wav", "dc_offset", TRIAGE_ACCEPTED)
    entry = session.detection_triage[("LeadVocal.wav", "dc_offset")]
    assert entry.status == TRIAGE_OPEN and entry.override_auto is True and entry.comment == "Auto note"

    # Invalid statuses and empty finding IDs are safe no-ops in both browser and controller.
    browser = ReportBrowser({})
    emitted: list[tuple[str, str, str]] = []
    browser.triageToggleRequested.connect(lambda trk, fid, st: emitted.append((trk, fid, st)))
    browser.activate_report_link(QUrl("report-triage-set:LeadVocal.wav/clipping/bogus"))
    assert emitted == []
    ctrl.toggle_triage("LeadVocal.wav", "clipping", "bogus")
    ctrl.toggle_triage("LeadVocal.wav", "", TRIAGE_ACCEPTED)
    assert ("LeadVocal.wav", "") not in session.detection_triage
    browser.close()
    header.close()


def test_summary_in_place_triage_patch_cached_svgs_and_fast_controller_path(qapp: QApplication) -> None:
    from PySide6.QtCore import QUrl
    from PySide6.QtGui import QImage, QTextCursor, QTextDocument, QTextFormat

    from sessionprepgui.detail.browser import ReportBrowser
    from sessionprepgui.detail.report_triage import _triage_icon_uri
    from sessionprepgui.icons import icon_path
    from sessionprepgui.state import WorkspaceState

    session, summary = _make_triage_session()
    browser = ReportBrowser({})
    browser.resize(960, 600)
    browser.show()
    browser.present_summary(summary, session=session, triage_filter=TRIAGE_FILTER_ALL)
    qapp.processEvents()

    # Cached high-DPI QImage returned from memory; non-triage SVGs pass through to Qt super().
    uri = _triage_icon_uri("triage-accepted-on")
    img1 = browser.loadResource(int(QTextDocument.ResourceType.ImageResource), QUrl(uri))
    img2 = browser.loadResource(int(QTextDocument.ResourceType.ImageResource), QUrl(uri))
    assert isinstance(img1, QImage) and img1 is img2 and not img1.isNull()
    other_uri = icon_path("chevron-right").as_uri()
    other_res = browser.loadResource(int(QTextDocument.ResourceType.ImageResource), QUrl(other_uri))
    assert not isinstance(other_res, QImage)

    # In-place Summary All patch swaps icon URI, alt text, and tooltip while preserving anchorHref.
    set_detection_triage(session.detection_triage, "LeadVocal.wav", "clipping", status=TRIAGE_ACCEPTED)
    eff_acc = resolve_effective_triage(session.detection_triage, "LeadVocal.wav", "clipping")
    assert browser.patch_triage_row_in_place("LeadVocal.wav", "clipping", eff_acc) is True
    acc_href = f"report-triage-set:{encode_triage_set_target('LeadVocal.wav', 'clipping', TRIAGE_ACCEPTED)}"
    start, _end = browser._anchor_positions[acc_href]
    cur = QTextCursor(browser.document())
    cur.setPosition(start + 1)
    assert cur.charFormat().anchorHref() == acc_href
    assert cur.charFormat().toImageFormat().name().endswith("ui-triage-accepted-on.svg")
    assert cur.charFormat().property(QTextFormat.Property.ImageAltText) == "Accepted (active)"
    assert "Accepted (active)" in cur.charFormat().toolTip()

    # Reopening Accepted (auto) updates Accepted icon + alt text in place.
    set_detection_triage(
        session.detection_triage, "LeadVocal.wav", "dc_offset", status=TRIAGE_OPEN, auto_cleared=True
    )
    eff_reopen = resolve_effective_triage(
        session.detection_triage, "LeadVocal.wav", "dc_offset", auto_cleared=True
    )
    assert browser.patch_triage_row_in_place("LeadVocal.wav", "dc_offset", eff_reopen) is True
    dc_acc_href = f"report-triage-set:{encode_triage_set_target('LeadVocal.wav', 'dc_offset', TRIAGE_ACCEPTED)}"
    f_start, _f_end = browser._anchor_positions[dc_acc_href]
    cur.setPosition(f_start + 1)
    assert cur.charFormat().toImageFormat().name().endswith("ui-triage-accepted-off.svg")
    assert cur.charFormat().property(QTextFormat.Property.ImageAltText) == "Accepted"

    # Handled filter: handled->handled patches in place; handled->Open refuses and falls back.
    browser.present_summary(summary, session=session, triage_filter=TRIAGE_FILTER_HANDLED)
    set_detection_triage(session.detection_triage, "LeadVocal.wav", "clipping", status=TRIAGE_DAW_WORK)
    eff_daw = resolve_effective_triage(session.detection_triage, "LeadVocal.wav", "clipping")
    assert browser.patch_triage_row_in_place("LeadVocal.wav", "clipping", eff_daw) is True
    set_detection_triage(session.detection_triage, "LeadVocal.wav", "clipping", status=TRIAGE_OPEN)
    eff_open = resolve_effective_triage(session.detection_triage, "LeadVocal.wav", "clipping")
    assert browser.patch_triage_row_in_place("LeadVocal.wav", "clipping", eff_open) is False

    # Open & DAW Work filter refuse in-place patch when rows must be added/removed/recounted.
    browser.present_summary(summary, session=session, triage_filter=TRIAGE_FILTER_OPEN)
    assert browser.patch_triage_row_in_place("LeadVocal.wav", "clipping", eff_acc) is False
    browser.present_summary(summary, session=session, triage_filter=TRIAGE_FILTER_DAW_WORK)
    assert browser.patch_triage_row_in_place("LeadVocal.wav", "clipping", eff_acc) is False
    browser.close()

    header = SummaryTriageHeader()
    state = WorkspaceState(config={})
    state.session = session
    state.summary = summary
    state.current_track = None
    calls: list[str] = []

    class _FastShell:
        def show_status(self, _msg: str) -> None:
            pass

        def dialog_parent(self) -> Any:
            return header

    class _FastTable:
        def update_track_analysis_cell(self, fn: str) -> None:
            calls.append(f"cell:{fn}")

        def update_track_row(self, fn: str) -> None:
            calls.append(f"row:{fn}")

        def refresh_analysis_column(self) -> None:
            calls.append("col")

    class _FastDetail:
        def patch_summary_triage_in_place(self, fn: str | None, fid: str, _eff: Any) -> bool:
            calls.append(f"patch:{fn}:{fid}")
            return True

        def render_summary(self) -> None:
            calls.append("render_summary")

        def refresh_file_report(self, _track: Any) -> None:
            calls.append("refresh_file")

        def set_summary_triage_filter(self, _flt: str) -> None:
            pass

    ctrl = TriageController(
        state=state,
        shell=_FastShell(),  # type: ignore[arg-type]
        summary_header=header,
        table_ctrl=_FastTable(),  # type: ignore[arg-type]
        detail_ctrl=_FastDetail(),  # type: ignore[arg-type]
    )
    ctrl.toggle_triage("LeadVocal.wav", "clipping", TRIAGE_DAW_WORK)
    assert calls == ["cell:LeadVocal.wav", "patch:LeadVocal.wav:clipping"]
    calls.clear()
    ctrl.apply_triage("LeadVocal.wav", "clipping", status=TRIAGE_DAW_WORK, comment="Fix in PT")
    assert calls == ["cell:LeadVocal.wav", "render_summary"]
    header.close()


def test_update_track_analysis_cell_in_place_sort_and_capsule_preservation(qapp: QApplication) -> None:
    from sessionprepgui.mainwindow import SessionPrepWindow
    from sessionprepgui.tracks.table_widgets import TrackCol

    session, _summary = _make_triage_session()
    session.tracks[0].group = "Vocals"
    session.groups["Vocals"] = {"color": "Blue"}

    win = SessionPrepWindow()
    try:
        win.resize(1200, 700)
        win.show()
        win.state.session = session
        tbl_ctrl = win.track_table_controller
        tbl_ctrl.rebuild_track_table_rows(session.tracks)
        tbl_ctrl.populate_table(session)
        tbl = tbl_ctrl._track_table
        row0 = tbl_ctrl.find_table_row("LeadVocal.wav")
        tbl.selectRow(row0)
        qapp.processEvents()

        orig_lbl = tbl.cellWidget(row0, TrackCol.ANALYSIS)
        assert isinstance(orig_lbl, AnalysisCellLabel) and orig_lbl.selected_capsule is True

        # In-place update preserves the exact widget instance, capsule, and group tint.
        set_detection_triage(session.detection_triage, "LeadVocal.wav", "clipping", status=TRIAGE_ACCEPTED)
        tbl_ctrl.update_track_analysis_cell("LeadVocal.wav")
        assert tbl.cellWidget(tbl_ctrl.find_table_row("LeadVocal.wav"), TrackCol.ANALYSIS) is orig_lbl
        assert orig_lbl.selected_capsule is True and "2/2" in orig_lbl.text()

        # Sorted by Analysis column: in-place update re-sorts and preserves capsule on selected row.
        tbl.sortItems(TrackCol.ANALYSIS, Qt.SortOrder.AscendingOrder)
        set_detection_triage(session.detection_triage, "LeadVocal.wav", "clipping", status=TRIAGE_OPEN)
        tbl_ctrl.update_track_analysis_cell("LeadVocal.wav")
        moved_row = tbl_ctrl.find_table_row("LeadVocal.wav")
        moved_lbl = tbl.cellWidget(moved_row, TrackCol.ANALYSIS)
        assert isinstance(moved_lbl, AnalysisCellLabel) and moved_lbl.selected_capsule is True

        # Fallback path when cellWidget is absent still re-sorts, restores capsule, and fits column.
        tbl.removeCellWidget(moved_row, TrackCol.ANALYSIS)
        set_detection_triage(session.detection_triage, "LeadVocal.wav", "clipping", status=TRIAGE_DAW_WORK)
        tbl_ctrl.update_track_analysis_cell("LeadVocal.wav")
        rebuilt_row = tbl_ctrl.find_table_row("LeadVocal.wav")
        rebuilt_lbl = tbl.cellWidget(rebuilt_row, TrackCol.ANALYSIS)
        assert isinstance(rebuilt_lbl, AnalysisCellLabel) and rebuilt_lbl.selected_capsule is True
        assert "DAW" in rebuilt_lbl.text()
    finally:
        win.close()


