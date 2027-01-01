"""Unit and GUI regression tests for blocked/muted/parked output diagnostics in Signal Flow."""

from __future__ import annotations

import math

import numpy as np

from sessionpreplib.daw_processors.logic_signal_flow import logic_host_limits
from sessionpreplib.signal_flow import (
    PROTOOLS_GAIN_LIMITS,
    LeafAudioInput,
    MixerSend,
    MixerSession,
    MixerTrack,
    TrimPluginInfo,
    build_signal_flow,
)

_LOGIC_LIMITS = logic_host_limits()


def _tone(peak_db: float, freq_hz: float, sr: int = 48_000, duration_s: float = 0.25) -> np.ndarray:
    t = np.arange(int(sr * duration_s), dtype=np.float64) / sr
    amp = 10.0 ** (peak_db / 20.0)
    sig = amp * np.sin(2.0 * math.pi * freq_hz * t)
    return np.column_stack((sig, sig))


def _gain_trim() -> TrimPluginInfo:
    return TrimPluginInfo("utility_gain", "Gain", 0.0, -96.0, 24.0, True, False, True, 2)


def _make_parked_c_bus_session() -> tuple[MixerSession, dict[str, LeafAudioInput], dict[str, dict[str, object]]]:
    sr = 48_000
    trm = _gain_trim()
    tracks = (
        MixerTrack("Kick_01", "Audio", "Stereo", index=0, output_bus="KIK"),
        MixerTrack("Vocoder_01", "Audio", "Stereo", index=1, output_bus="HIT"),
        MixerTrack("KIK", "RoutingFolder", "Stereo", index=2, input_bus="KIK", output_bus="Bus 1"),
        MixerTrack("HIT", "RoutingFolder", "Stereo", index=3, input_bus="HIT", output_bus="Bus 17"),
        MixerTrack("cKIK", "Aux", "Stereo", index=4, input_bus="Bus 1", output_bus="MIX 1", volume_db=-144.0, slot_a_trim=trm),
        MixerTrack("cSFX", "Aux", "Stereo", index=5, input_bus="Bus 17", output_bus="MIX 1", volume_db=-144.0, slot_a_trim=trm),
        MixerTrack("MIX 1", "Aux", "Stereo", index=6, input_bus="MIX 1", output_bus="Stereo Out", volume_db=0.0, slot_a_trim=trm),
        MixerTrack("Stereo Out", "Master", "Stereo", index=7, input_bus="Stereo Out", volume_db=0.0),
    )
    leaf_audio = {
        "Kick_01": LeafAudioInput(_tone(-3.0, 90.0, sr), sr, -3.0, 3.0),
        "Vocoder_01": LeafAudioInput(_tone(1.0, 220.0, sr), sr, -7.0, 7.0),
    }
    leaf_meta: dict[str, dict[str, object]] = {
        "Kick_01": {"has_intrinsic": True, "intrinsic_gain_db": -3.0},
        "Vocoder_01": {"has_intrinsic": True, "intrinsic_gain_db": -7.0},
    }
    return MixerSession(sample_rate=sr, tracks=tracks, donor_trim_by_format={"Stereo": trm}), leaf_audio, leaf_meta


def test_all_tracks_blocked_by_parked_buses_reports_factual_diagnostic_without_false_dry_output_error() -> None:
    """When all routes end in -inf parked buses, report blocked buses instead of Dry Output Limit Exceeded."""
    session, leaf_audio, leaf_meta = _make_parked_c_bus_session()
    graph = build_signal_flow(
        session,
        leaf_audio=leaf_audio,
        leaf_metadata=leaf_meta,
        config={"target_peak": -6.0, "target_rms": -18.0, "fader_headroom_mode": "auto_balanced"},
        stage_bus_faders=True,
        attenuate_only=True,
        allow_leaf_convergence=True,
        host_limits=_LOGIC_LIMITS,
    )
    bv = graph.balance_validation
    assert bv["active_leaf_count"] == 0
    assert bv["output_blocked_buses"] == ["cKIK", "cSFX"]
    assert bv["output_blocked_reasons"] == {"cKIK": "parked at -\u221e dB", "cSFX": "parked at -\u221e dB"}
    assert bv["output_blocked_leaf_count"] == 2
    assert bv["status"] == "caveat"
    assert bv["dry_balance_verified"] is False
    assert bv["dry_output_verified"] is None
    assert bv["dry_output_peak_db"] is None
    assert bv["conflict_diagnostics"] == []
    assert "0 of 2 tracks reach output" in bv["summary"]
    assert "cKIK" in bv["summary"] and "cSFX" in bv["summary"]


def test_single_muted_or_inactive_chokepoint_bus_and_blocked_skip_track_report_exact_reason() -> None:
    """A muted/inactive downstream mix bus or parked-bus Skip track reports exact blocking bus with no false clip."""
    sr = 48_000
    trm = _gain_trim()

    def _run(*, mix_muted: bool = False, mix_inactive: bool = False, skip_only: bool = False) -> dict[str, object]:
        tracks = (
            MixerTrack("Kick_01", "Audio", "Stereo", index=0, output_bus="MIX 1"),
            MixerTrack(
                "MIX 1", "Aux", "Stereo", index=1, input_bus="MIX 1", output_bus="Master",
                volume_db=-144.0 if skip_only else 0.0, is_muted=mix_muted, is_inactive=mix_inactive,
                slot_a_trim=trm,
            ),
            MixerTrack("Master", "Master", "Stereo", index=2, input_bus="Master"),
        )
        audio = {"Kick_01": LeafAudioInput(_tone(2.0 if skip_only else -6.0, 120.0, sr), sr, 0.0, 0.0)}
        meta: dict[str, dict[str, object]] = (
            {"Kick_01": {"is_skipped": True}}
            if skip_only else {"Kick_01": {"has_intrinsic": True, "intrinsic_gain_db": 0.0}}
        )
        g = build_signal_flow(
            MixerSession(sample_rate=sr, tracks=tracks, donor_trim_by_format={"Stereo": trm}),
            leaf_audio=audio, leaf_metadata=meta,
            stage_bus_faders=True, attenuate_only=True, allow_leaf_convergence=True,
            host_limits=PROTOOLS_GAIN_LIMITS,
        )
        return g.balance_validation

    bv_muted = _run(mix_muted=True)
    assert bv_muted["output_blocked_buses"] == ["MIX 1"]
    assert bv_muted["output_blocked_reasons"] == {"MIX 1": "muted"}
    assert bv_muted["status"] == "caveat"
    assert "0 of 1 track reach output" in str(bv_muted["summary"])
    assert "blocked by muted bus: MIX 1" in str(bv_muted["summary"])

    bv_inact = _run(mix_inactive=True)
    assert bv_inact["output_blocked_buses"] == ["MIX 1"]
    assert bv_inact["output_blocked_reasons"] == {"MIX 1": "inactive"}
    assert "blocked by inactive bus: MIX 1" in str(bv_inact["summary"])

    bv_skip = _run(skip_only=True)
    assert bv_skip["output_blocked_buses"] == ["MIX 1"]
    assert bv_skip["dry_output_peak_db"] is None
    assert bv_skip["dry_output_verified"] is None
    assert bv_skip["conflict_diagnostics"] == []


def test_intentionally_parked_parallel_or_sidechain_buses_produce_zero_false_positives() -> None:
    """Templates with parked parallel/sidechain/muted FX buses stay verified with zero output-blocked warnings."""
    sr = 48_000
    trm = _gain_trim()
    tracks = (
        MixerTrack(
            "Kick_01", "Audio", "Stereo", index=0, output_bus="cKIK",
            sends=(MixerSend("KIK-SC", "A", volume_db=0.0, is_pre_fader=False),),
        ),
        MixerTrack(
            "Vox_01", "Audio", "Stereo", index=1, output_bus="cVOX",
            sends=(MixerSend("VOX-PA", "A", volume_db=0.0, is_pre_fader=False),),
        ),
        MixerTrack("HotFxSrc", "Audio", "Stereo", index=2, output_bus="FX-SUB"),
        MixerTrack("cKIK", "Aux", "Stereo", index=3, input_bus="cKIK", output_bus="MIX 1", slot_a_trim=trm),
        MixerTrack("cVOX", "Aux", "Stereo", index=4, input_bus="cVOX", output_bus="MIX 1", slot_a_trim=trm),
        MixerTrack("KIK-SC", "Aux", "Stereo", index=5, input_bus="KIK-SC", output_bus="MIX 1", volume_db=-144.0),
        MixerTrack("VOX-PA", "Aux", "Stereo", index=6, input_bus="VOX-PA", output_bus="MIX 1", volume_db=-144.0),
        MixerTrack("FX-SUB", "RoutingFolder", "Stereo", index=7, input_bus="FX-SUB", output_bus="FX-MUTED"),
        MixerTrack("FX-MUTED", "Aux", "Stereo", index=8, input_bus="FX-MUTED", output_bus="MIX 1", is_muted=True),
        MixerTrack("MIX 1", "Aux", "Stereo", index=9, input_bus="MIX 1", output_bus="Stereo Out", slot_a_trim=trm),
        MixerTrack("Stereo Out", "Master", "Stereo", index=10, input_bus="Stereo Out"),
    )
    leaf_audio = {
        "Kick_01": LeafAudioInput(_tone(-6.0, 90.0, sr), sr, 0.0, 0.0),
        "Vox_01": LeafAudioInput(_tone(-6.0, 330.0, sr), sr, 0.0, 0.0),
        "HotFxSrc": LeafAudioInput(_tone(2.5, 440.0, sr), sr, 0.0, 0.0),
    }
    leaf_meta: dict[str, dict[str, object]] = {
        "Kick_01": {"has_intrinsic": True, "intrinsic_gain_db": 0.0},
        "Vox_01": {"has_intrinsic": True, "intrinsic_gain_db": 0.0},
        "HotFxSrc": {"has_intrinsic": True, "intrinsic_gain_db": 0.0},
    }
    graph = build_signal_flow(
        MixerSession(sample_rate=sr, tracks=tracks, donor_trim_by_format={"Stereo": trm}),
        leaf_audio=leaf_audio, leaf_metadata=leaf_meta,
        config={"target_peak": -6.0, "target_rms": -18.0, "fader_headroom_mode": "auto_balanced"},
        stage_bus_faders=True, attenuate_only=True, allow_leaf_convergence=True,
        host_limits=_LOGIC_LIMITS,
    )
    bv = graph.balance_validation
    assert bv["active_leaf_count"] == 2
    assert bv["output_blocked_buses"] == []
    assert bv["output_blocked_leaf_count"] == 0
    assert bv["status"] in ("verified", "converged_shifted")
    assert bv["dry_balance_verified"] is True
    assert bv["dry_output_verified"] is True


def test_genuine_dry_output_limit_exceeded_still_fires_without_fake_cut_count() -> None:
    """When tracks reach live Master and exceed dry output ceiling, genuine Dry Output Limit Exceeded still fires."""
    from PySide6.QtWidgets import QApplication
    from sessionprepgui.daw.signal_flow_panel import SignalFlowPanel

    _app = QApplication.instance() or QApplication([])
    del _app

    sr = 48_000
    session = MixerSession(
        sample_rate=sr,
        tracks=(
            MixerTrack("SkipHot", "Audio", "Stereo", index=0, output_bus="Master"),
            MixerTrack("Master", "Master", "Stereo", index=1, input_bus="Master"),
        ),
    )
    graph = build_signal_flow(
        session,
        leaf_audio={"SkipHot": LeafAudioInput(_tone(2.5, 220.0, sr), sr, 0.0, 0.0)},
        leaf_metadata={"SkipHot": {"is_skipped": True}},
        stage_bus_faders=True, attenuate_only=True, allow_leaf_convergence=True,
        host_limits=PROTOOLS_GAIN_LIMITS,
    )
    bv = graph.balance_validation
    assert bv["output_blocked_buses"] == []
    assert bv["dry_output_verified"] is False
    assert bv["status"] == "unconverged"
    assert any("Dry output peak" in msg for msg in bv["conflict_diagnostics"])

    panel = SignalFlowPanel()
    try:
        panel.set_daw_context("protools", fader_ceiling_db=12.0)
        wide, _comp, _bg, _bdr, _fg, _hl = panel._pill_badge_spec(
            graph.to_dict(), staging_enabled=True, ignore_balance=False, all_faders_unity=False,
        )
        assert "Dry Output Limit Exceeded" in wide
        assert "1 Cut" not in wide
    finally:
        panel.deleteLater()


def test_gui_signal_flow_panel_renders_output_muted_parked_pill_banner_and_popover() -> None:
    """SignalFlowPanel, Graph View Master card, and Master popover all surface Output Muted / Parked consistently."""
    from PySide6.QtWidgets import QApplication
    from sessionprepgui.daw.signal_flow_graph_view import _master_card_lines
    from sessionprepgui.daw.signal_flow_leaf import LeafRenderContext
    from sessionprepgui.daw.signal_flow_node_popover import _explain_master_node
    from sessionprepgui.daw.signal_flow_panel import SignalFlowPanel
    from sessionprepgui.theme import COLORS

    app = QApplication.instance() or QApplication([])
    session, leaf_audio, leaf_meta = _make_parked_c_bus_session()
    graph = build_signal_flow(
        session,
        leaf_audio=leaf_audio, leaf_metadata=leaf_meta,
        config={"target_peak": -6.0, "target_rms": -18.0, "fader_headroom_mode": "auto_balanced"},
        stage_bus_faders=True, attenuate_only=True, allow_leaf_convergence=True,
        host_limits=_LOGIC_LIMITS,
    )
    gdict = graph.to_dict()

    panel = SignalFlowPanel()
    try:
        panel.set_daw_context("logic", fader_ceiling_db=6.0)
        panel.active_only_cb.setChecked(False)
        panel.show_graph(gdict, staging_enabled=True)
        app.processEvents()

        assert "Output Muted / Parked" in panel.status_pill.text()
        assert "Dry Output Limit Exceeded" not in panel.status_pill.text()
        assert panel._has_balance_banner is True
        assert "0 of 2 tracks reach output" in panel._balance_lbl.text()
        assert "buses" in panel._balance_lbl.text()
        assert panel._balance_btn is not None and panel._balance_btn.isHidden()
        assert "cKIK: parked at -\u221e dB" in panel.balance_banner.toolTip()
        assert "cSFX: parked at -\u221e dB" in panel.balance_banner.toolTip()

        wide, comp, _bg, _bdr, _fg, hl = panel._pill_badge_spec(
            gdict, staging_enabled=True, ignore_balance=False, all_faders_unity=False,
        )
        assert "0 tracks reach Stereo Out" in wide and comp == "\u25b2 Output Muted / Parked  \u24d8"
        plain, rich = panel._pill_detail_copy(
            gdict, hl, target_pk=-6.0, target_rms=-18.0, pan_law=-3.0, rms_off=0.0, conv="dbfs",
        )
        assert "Output Muted / Parked" in plain and "Stereo Out" in plain and "cKIK" in plain and "cSFX" in plain
        assert "Dry Output Exceeds Ceiling" not in plain and "Dry Output Exceeds Ceiling" not in rich

        # Graph View Master/Stereo Out card and hover popover match the blocked state (never red Dry Output Exceeded)
        master_node = gdict["nodes"]["Stereo Out"]
        card_lines = _master_card_lines(master_node, 0.0, -6.0, gdict)
        assert ("Dry", "Output Muted / Parked", COLORS["attention"]) in card_lines
        assert all("Exceeded" not in txt for _, txt, _ in card_lines)

        exp = _explain_master_node("Stereo Out", master_node, LeafRenderContext(daw_mode="logic"), gdict)
        assert any(r.label == "Dry Output" and "Output Muted / Parked" in r.value for r in exp.rows)
        assert all("Exceeds dry limit" not in r.value for r in exp.rows)
        assert any("cKIK" in ln and "cSFX" in ln for ln in exp.equation_lines)

        # Banner stays visible even with staging off; Pro Tools mode names "Master"
        panel._update_balance_strip(gdict, staging_enabled=False)
        assert panel._has_balance_banner is True
        panel.set_daw_context("protools", fader_ceiling_db=12.0)
        wide_pt, *_ = panel._pill_badge_spec(
            gdict, staging_enabled=True, ignore_balance=False, all_faders_unity=False,
        )
        assert "0 tracks reach Master" in wide_pt
    finally:
        panel.deleteLater()


def test_all_muted_zero_signal_and_legacy_session_dict_avoid_false_dry_output_exceeded() -> None:
    """All-muted v13 sessions render neutral No dry signal; legacy dicts without output_blocked_* keys stay intact."""
    from PySide6.QtWidgets import QApplication
    from sessionprepgui.daw.signal_flow_graph_view import _master_card_lines
    from sessionprepgui.daw.signal_flow_leaf import LeafRenderContext
    from sessionprepgui.daw.signal_flow_node_popover import _explain_master_node
    from sessionprepgui.daw.signal_flow_panel import SignalFlowPanel
    from sessionprepgui.theme import COLORS

    app = QApplication.instance() or QApplication([])
    sr = 48_000
    m_muted = MixerSession(
        sample_rate=sr,
        tracks=(
            MixerTrack("Kick_01", "Audio", "Stereo", index=0, output_bus="Master", is_muted=True),
            MixerTrack("Master", "Master", "Stereo", index=1, input_bus="Master"),
        ),
    )
    g_muted = build_signal_flow(
        m_muted,
        leaf_audio={"Kick_01": LeafAudioInput(_tone(-6.0, 90.0, sr), sr, 0.0, 0.0)},
        leaf_metadata={"Kick_01": {"has_intrinsic": True, "intrinsic_gain_db": 0.0}},
        stage_bus_faders=True, attenuate_only=True, allow_leaf_convergence=True,
        host_limits=PROTOOLS_GAIN_LIMITS,
    )
    bv_m = g_muted.balance_validation
    assert bv_m["output_blocked_buses"] == []
    assert bv_m["dry_output_verified"] is None
    assert bv_m["status"] == "verified"

    gd_m = g_muted.to_dict()
    panel = SignalFlowPanel()
    try:
        panel.set_daw_context("protools", fader_ceiling_db=12.0)
        panel.active_only_cb.setChecked(False)
        panel.show_graph(gd_m, staging_enabled=True)
        app.processEvents()
        assert "Dry Output Limit Exceeded" not in panel.status_pill.text()
        assert ("Dry", "No dry signal", COLORS["metadata"]) in _master_card_lines(gd_m["nodes"]["Master"], 0.0, -6.0, gd_m)
        exp_m = _explain_master_node("Master", gd_m["nodes"]["Master"], LeafRenderContext(daw_mode="protools"), gd_m)
        assert any(r.label == "Dry Output" and r.value == "No dry signal" for r in exp_m.rows)

        # Legacy .spsession balance_validation dict lacking output_blocked_* keys renders cleanly
        legacy_gd = {
            "solver_mode": "v13",
            "cut_potentials": {"C0": 0.0},
            "topological_order": ["Master"],
            "nodes": {"Master": {"track_name": "Master", "track_type": "Master", "post_fader_peak_db": -6.0}},
            "edges": [],
            "balance_validation": {
                "solver_mode": "v13", "status": "verified", "summary": "Dry balance verified",
                "dry_balance_verified": True, "dry_output_verified": True,
                "dry_output_peak_db": -6.0, "cut_count": 1,
            },
        }
        panel.show_graph(legacy_gd, staging_enabled=True)
        app.processEvents()
        assert "Dry Balance Verified" in panel.status_pill.text()
        assert ("Dry", "Dry Output Verified", COLORS["clean"]) in _master_card_lines(legacy_gd["nodes"]["Master"], 0.0, -6.0, legacy_gd)
    finally:
        panel.deleteLater()
