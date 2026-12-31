"""Unit & GUI tests for Two-Axis Gain Staging Separation (Session Policy vs. Per-DAW Track Gain Method)."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from sessionpreplib.config import (
    default_config,
    migrate_legacy_config,
    migrate_legacy_overrides,
)
from sessionpreplib.daw_processors.ardour_signal_flow import resolve_ardour_track_staging
from sessionpreplib.daw_processors.cubase_signal_flow import resolve_cubase_track_staging
from sessionpreplib.daw_processors.dawproject_signal_flow import resolve_dawproject_track_staging
from sessionpreplib.daw_processors.logic_signal_flow import resolve_logic_track_staging
from sessionpreplib.daw_processors.protools_ptx import resolve_protools_track_staging
from sessionpreplib.daw_processors.reaper_signal_flow import resolve_reaper_track_staging
from sessionpreplib.daw_processors.studiopro_signal_flow import resolve_studiopro_track_staging
from sessionpreplib.models import (
    GAIN_STAGING_OFF,
    GAIN_STAGING_PRESERVE_MIX,
    GAIN_STAGING_UNITY,
    ProcessorResult,
    SessionContext,
    TrackContext,
)
from sessionpreplib.signal_flow import (
    GAIN_MODE_CLIP_AND_FADER,
    GAIN_MODE_CLIP_UNITY,
    GAIN_MODE_NONE,
    GAIN_MODE_TRIM_AND_FADER,
    GAIN_MODE_TRIM_UNITY,
    TRACK_GAIN_METHOD_CLIP,
    TRACK_GAIN_METHOD_TRIM,
    normalize_track_gain_method,
    resolve_effective_gain_mode,
    signal_flow_attenuate_only,
)

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QComboBox, QLabel

from sessionprepgui.prefs.dialog import PreferencesDialog
from sessionprepgui.session.io import deserialize_session_state
from sessionprepgui.settings import build_defaults
from sessionprepgui.state import WorkspaceState
from tests.unit.qt_helpers import dispose_window


@pytest.fixture(autouse=True)
def _isolate_app_config_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep all GUI tests strictly isolated from the developer's live AppData config."""
    isolated = tmp_path / "appdata"
    isolated.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("APPDATA", str(isolated))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(isolated))
    monkeypatch.setattr("sessionpreplib.config.get_app_dir", lambda: str(isolated / "sessionprep"))
    monkeypatch.setattr("sessionprepgui.settings.get_app_dir", lambda: str(isolated / "sessionprep"))


@pytest.fixture(scope="module")
def qapp(_font_app):
    return _font_app


def _make_track(tmp_path: Path, gain_db: float = 6.0, *, baked_fader_db: float = -4.5) -> TrackContext:
    raw_wav = tmp_path / "Lead.wav"
    prep_wav = tmp_path / "Lead_prep.wav"
    if not raw_wav.exists():
        sf.write(raw_wav, np.zeros(480, dtype=np.float32), 48000, subtype="PCM_24")
        sf.write(prep_wav, np.zeros(480, dtype=np.float32), 48000, subtype="PCM_24")
    tc = TrackContext("Lead.wav", str(raw_wav), None, 48000, 1, 480, "24", "PCM_24", 0.01)
    tc.processed_filepath = str(prep_wav)
    tc.prepared_fader_db = baked_fader_db
    tc.processor_results["bimodal_normalize"] = ProcessorResult(
        "bimodal_normalize", gain_db, "RMS", "rms", {"fader_offset": -gain_db},
    )
    return tc


def test_two_axis_matrix_session_policy_strictly_governs_all_seven_daws(tmp_path: Path) -> None:
    """Session Gain Staging (Preserve Mix / Unity / Off) strictly leads over Track Gain Method across all 7 DAWs."""
    tc = _make_track(tmp_path, gain_db=6.0)
    cfg = default_config()

    # Core resolution helper matrix
    assert normalize_track_gain_method("trim_unity") == TRACK_GAIN_METHOD_TRIM
    assert normalize_track_gain_method("clip_gain_unity") == TRACK_GAIN_METHOD_CLIP
    assert normalize_track_gain_method("fader_only", default=TRACK_GAIN_METHOD_TRIM) == TRACK_GAIN_METHOD_TRIM
    assert normalize_track_gain_method("none", default=TRACK_GAIN_METHOD_CLIP) == TRACK_GAIN_METHOD_CLIP

    expected_modes = {
        (GAIN_STAGING_PRESERVE_MIX, TRACK_GAIN_METHOD_CLIP): GAIN_MODE_CLIP_AND_FADER,
        (GAIN_STAGING_PRESERVE_MIX, TRACK_GAIN_METHOD_TRIM): GAIN_MODE_TRIM_AND_FADER,
        (GAIN_STAGING_UNITY, TRACK_GAIN_METHOD_CLIP): GAIN_MODE_CLIP_UNITY,
        (GAIN_STAGING_UNITY, TRACK_GAIN_METHOD_TRIM): GAIN_MODE_TRIM_UNITY,
        (GAIN_STAGING_OFF, TRACK_GAIN_METHOD_CLIP): GAIN_MODE_NONE,
        (GAIN_STAGING_OFF, TRACK_GAIN_METHOD_TRIM): GAIN_MODE_NONE,
    }
    for (gs, method), exp in expected_modes.items():
        assert resolve_effective_gain_mode(method, gain_staging_mode=gs) == exp
        assert signal_flow_attenuate_only(exp, gain_staging_mode=gs) is (gs == GAIN_STAGING_PRESERVE_MIX)

    # All 6 DAW track staging resolvers obey Session Policy regardless of legacy gain_mode aliases
    for gs, exp_pre, exp_fader in (
        (GAIN_STAGING_PRESERVE_MIX, 6.0, -6.0),
        (GAIN_STAGING_UNITY, 6.0, 0.0),
        (GAIN_STAGING_OFF, 0.0, 0.0),
    ):
        sess = SessionContext(tracks=[tc], output_tracks=[tc], config=cfg, gain_staging_mode=gs)
        pt = resolve_protools_track_staging(sess, tc)
        assert (pt.clip_gain_db, pt.fader_db) == (pytest.approx(exp_pre), pytest.approx(exp_fader))

        for resolver in (
            resolve_dawproject_track_staging,
            resolve_reaper_track_staging,
            resolve_logic_track_staging,
            resolve_studiopro_track_staging,
            resolve_cubase_track_staging,
            resolve_ardour_track_staging,
        ):
            r_clip = resolver(sess, tc, gain_mode="clip_gain", apply_trim_gain=True)
            assert r_clip.clip_gain_db == pytest.approx(exp_pre)
            assert r_clip.trim_gain_db == pytest.approx(0.0)
            assert r_clip.fader_db == pytest.approx(exp_fader)

            r_trim = resolver(sess, tc, gain_mode="trim", apply_trim_gain=True)
            assert r_trim.clip_gain_db == pytest.approx(0.0)
            assert r_trim.trim_gain_db == pytest.approx(exp_pre)
            assert r_trim.fader_db == pytest.approx(exp_fader)


def test_legacy_baked_tracks_keep_prepared_fader_and_zero_pre_insert(tmp_path: Path) -> None:
    """Legacy gain-baked prepared WAVs keep prepared_fader_db in Preserve Mix and 0.0 dB pre-insert everywhere."""
    tc = _make_track(tmp_path, gain_db=6.0, baked_fader_db=-4.5)
    cfg = {**default_config(), "_use_processed": True}

    sess_pm = SessionContext(
        tracks=[tc], output_tracks=[tc], config=cfg, prepare_state="ready", gain_staging_mode=GAIN_STAGING_PRESERVE_MIX,
    )
    sess_u = SessionContext(
        tracks=[tc], output_tracks=[tc], config=cfg, prepare_state="ready", gain_staging_mode=GAIN_STAGING_UNITY,
    )
    sess_off = SessionContext(
        tracks=[tc], output_tracks=[tc], config=cfg, prepare_state="ready", gain_staging_mode=GAIN_STAGING_OFF,
    )

    pt_pm = resolve_protools_track_staging(sess_pm, tc)
    assert (pt_pm.clip_gain_db, pt_pm.fader_db) == (pytest.approx(0.0), pytest.approx(-4.5))
    assert resolve_protools_track_staging(sess_u, tc).fader_db == pytest.approx(0.0)
    with pytest.raises(ValueError, match="baked gain"):
        resolve_protools_track_staging(sess_off, tc)

    dp_pm = resolve_dawproject_track_staging(sess_pm, tc, gain_mode="trim", apply_trim_gain=True)
    assert (dp_pm.clip_gain_db, dp_pm.trim_gain_db, dp_pm.fader_db) == (0.0, 0.0, pytest.approx(-4.5))
    with pytest.raises(ValueError, match="baked gain"):
        resolve_dawproject_track_staging(sess_off, tc, gain_mode="trim", apply_trim_gain=True)


def test_legacy_config_and_override_migration_zero_cross_daw_bleed() -> None:
    """Legacy per-DAW gain_mode / insert_track_trim keys migrate cleanly without mutating default_gain_staging_mode."""
    legacy_structured = {
        "analysis": {"window": 400},
        "daw_processors": {
            "protools": {"protools_gain_mode": "fader_only"},
            "dawproject": {"dawproject_gain_mode": "clip_gain_unity", "dawproject_insert_track_trim": True},
            "reaper": {"reaper_gain_mode": "trim_unity", "reaper_insert_track_trim": False},
            "logic": {"logic_gain_mode": "region_gain_unity", "logic_insert_track_trim": True},
            "studiopro": {"studiopro_gain_mode": "none", "studiopro_insert_track_trim": True},
            "cubase": {"cubase_gain_mode": "trim_and_fader", "cubase_insert_track_trim": True},
        },
    }
    migrated, notices = migrate_legacy_config(legacy_structured)
    assert notices
    # Zero cross-DAW bleed: analysis.default_gain_staging_mode is NEVER mutated by legacy DAW keys
    assert "default_gain_staging_mode" not in migrated["analysis"]
    dps = migrated["daw_processors"]
    assert "protools_gain_mode" not in dps["protools"]
    assert dps["dawproject"] == {"dawproject_track_gain_method": "clip_gain"}
    assert dps["reaper"] == {"reaper_track_gain_method": "trim"}
    assert dps["logic"] == {"logic_track_gain_method": "clip_gain"}
    assert dps["studiopro"] == {}
    assert dps["cubase"] == {"cubase_track_gain_method": "trim"}

    # Flat CLI preset migration
    flat_migrated, flat_notices = migrate_legacy_config({
        "dawproject_gain_mode": "trim_unity",
        "dawproject_insert_track_trim": False,
        "protools_gain_mode": "none",
        "reaper_gain_mode": "clip_gain_and_fader",
        "reaper_insert_track_trim": True,
    })
    assert flat_notices
    assert flat_migrated == {
        "dawproject_track_gain_method": "trim",
        "reaper_track_gain_method": "clip_gain",
    }

    # Dotted .spsession overrides migration preserves explicit new keys and drops retired keys
    cleaned_ov, ov_notices = migrate_legacy_overrides({
        "daw_processors.protools.protools_gain_mode": "clip_gain_unity",
        "daw_processors.dawproject.dawproject_gain_mode": "clip_gain_and_fader",
        "daw_processors.dawproject.dawproject_insert_track_trim": False,
        "daw_processors.cubase.cubase_gain_mode": "trim_and_fader",
        "daw_processors.cubase.cubase_track_gain_method": "clip_gain",
        "analysis.fader_headroom_db": 6.0,
    })
    assert ov_notices
    assert cleaned_ov == {
        "daw_processors.dawproject.dawproject_track_gain_method": "clip_gain",
        "daw_processors.cubase.cubase_track_gain_method": "clip_gain",
        "analysis.fader_headroom_db": 6.0,
    }


def test_spsession_deserialization_migrates_legacy_session_config_and_overrides(tmp_path: Path) -> None:
    """Loading a v11 .spsession with legacy DAW gain_mode / insert_track_trim keys upgrades cleanly."""
    wav = tmp_path / "Kick.wav"
    sf.write(wav, np.zeros(480, dtype=np.float32), 48000, subtype="PCM_24")
    payload = {
        "schema_version": 11,
        "project_name": "LegacySong",
        "source_dir": str(tmp_path),
        "gain_staging_mode": GAIN_STAGING_PRESERVE_MIX,
        "session_config": {
            "analysis": {"window": 400},
            "daw_processors": {
                "dawproject": {"dawproject_gain_mode": "clip_gain_unity", "dawproject_insert_track_trim": True},
                "protools": {"protools_gain_mode": "fader_only"},
            },
        },
        "session_config_overrides": {
            "daw_processors.dawproject.dawproject_gain_mode": "clip_gain_unity",
            "daw_processors.dawproject.dawproject_insert_track_trim": False,
            "daw_processors.protools.protools_gain_mode": "fader_only",
        },
        "tracks": {},
        "output_tracks": {},
    }
    res = deserialize_session_state(payload)
    assert res["session_config"]["daw_processors"]["dawproject"] == {"dawproject_track_gain_method": "clip_gain"}
    assert "protools_gain_mode" not in res["session_config"]["daw_processors"]["protools"]
    assert res["session_config_overrides"] == {
        "daw_processors.dawproject.dawproject_track_gain_method": "clip_gain",
    }
    assert res["gain_staging_mode"] == GAIN_STAGING_PRESERVE_MIX


def test_default_gain_staging_mode_precedence_workspace_prefs_preset_switch_and_cli(qapp, monkeypatch) -> None:
    """default_gain_staging_mode seeds new workspaces & CLI without overwriting active sessions on preset switch."""
    from sessionprepgui.mainwindow import SessionPrepWindow

    cfg = build_defaults()
    cfg["config_presets"]["Default"]["analysis"]["default_gain_staging_mode"] = GAIN_STAGING_UNITY
    alt = deepcopy(cfg["config_presets"]["Default"])
    alt["analysis"]["default_gain_staging_mode"] = GAIN_STAGING_OFF
    cfg["config_presets"]["AltOff"] = alt

    # 1. WorkspaceState init and reset_workspace(keep_session_config=False) read default_gain_staging_mode
    state = WorkspaceState(None, config=cfg)
    assert state.default_gain_staging_mode() == GAIN_STAGING_UNITY
    assert state.gain_staging_mode == GAIN_STAGING_UNITY

    state.gain_staging_mode = GAIN_STAGING_PRESERVE_MIX
    state.reset_workspace(keep_session_config=False)
    assert state.gain_staging_mode == GAIN_STAGING_UNITY

    # 2. Switching Config Preset or clicking Revert to Preset in Phase 2 preserves active session's mode
    win = SessionPrepWindow()
    try:
        win.state.config = deepcopy(cfg)
        win.state.active_config_preset_name = "Default"
        win.state.gain_staging_mode = GAIN_STAGING_PRESERVE_MIX
        win.config_controller.populate_config_preset_combo()
        win.config_controller.init_session_config()

        win.config_controller.on_config_preset_changed("AltOff")
        assert win.state.gain_staging_mode == GAIN_STAGING_PRESERVE_MIX
        assert win.config_controller.gain_staging_selector.mode() == GAIN_STAGING_PRESERVE_MIX

        win.config_controller.on_session_config_reset()
        assert win.state.gain_staging_mode == GAIN_STAGING_PRESERVE_MIX
        assert win.config_controller.gain_staging_selector.mode() == GAIN_STAGING_PRESERVE_MIX
    finally:
        dispose_window(win)

    # 3. CLI _resolve_cli_gain_staging_mode honors config default_gain_staging_mode unless flags override it
    import sys

    root_dir = Path(__file__).resolve().parents[2]
    if str(root_dir) not in sys.path:
        sys.path.insert(0, str(root_dir))
    import sessionprep as cli_mod

    monkeypatch.setattr(sys, "argv", ["sessionprep.py", "."])
    ns_default = cli_mod.parse_arguments()
    assert cli_mod._resolve_cli_gain_staging_mode(ns_default, {"default_gain_staging_mode": GAIN_STAGING_UNITY}) == GAIN_STAGING_UNITY
    assert cli_mod._resolve_cli_gain_staging_mode(ns_default, {"default_gain_staging_mode": GAIN_STAGING_OFF}) == GAIN_STAGING_OFF
    assert cli_mod._resolve_cli_gain_staging_mode(ns_default, {"default_gain_staging_mode": "invalid"}) == GAIN_STAGING_PRESERVE_MIX

    monkeypatch.setattr(sys, "argv", ["sessionprep.py", ".", "--unity-faders"])
    ns_unity = cli_mod.parse_arguments()
    assert cli_mod._resolve_cli_gain_staging_mode(ns_unity, {"default_gain_staging_mode": GAIN_STAGING_PRESERVE_MIX}) == GAIN_STAGING_UNITY

    monkeypatch.setattr(sys, "argv", ["sessionprep.py", ".", "--gain-staging-off"])
    ns_off = cli_mod.parse_arguments()
    assert cli_mod._resolve_cli_gain_staging_mode(ns_off, {"default_gain_staging_mode": GAIN_STAGING_PRESERVE_MIX}) == GAIN_STAGING_OFF


def test_phase2_session_config_header_live_sync_wrap_and_hidden_default_row(qapp) -> None:
    """Phase 2 Session Config embeds live synced Gain Staging selector, wraps < 660 px, and hides default row."""
    from sessionprepgui.mainwindow import SessionPrepWindow

    win = SessionPrepWindow()
    try:
        cfg_ctrl = win.config_controller
        cfg_ctrl.init_session_config()
        page = cfg_ctrl.page
        header = cfg_ctrl.header_widget

        # Session-local Analysis keeps pure measurement keys; Gain Staging hides default_gain_staging_mode
        analysis_keys = [k for k, _w in cfg_ctrl.session_widgets["analysis"]]
        assert "default_gain_staging_mode" not in analysis_keys
        assert "fader_headroom_db" not in analysis_keys
        gs_keys = [k for k, _w in cfg_ctrl.session_widgets["gain_staging"]]
        assert "default_gain_staging_mode" not in gs_keys
        assert "fader_headroom_db" in gs_keys
        assert "fader_post_headroom_enabled" in gs_keys
        assert "fader_post_max_peak_db" in gs_keys
        gs_scroll = cfg_ctrl.session_stack.widget(
            cfg_ctrl.session_page_index[id(cfg_ctrl.session_tree.topLevelItem(1))]
        )
        headroom_card = gs_scroll.widget()._section_cards["Post-Fader Placement & Headroom"]
        card_titles = [lbl.text() for lbl in headroom_card.findChildren(QLabel)]
        assert "Post-Fader Placement & Headroom" in card_titles
        assert "Default Gain Staging & Headroom" not in card_titles

        # Live two-way sync between Phase 2 header, Phase 1 selector, and WorkspaceState with zero dirty overrides
        win.phase2_page.setEnabled(True)
        page.setEnabled(True)
        assert win.state.session_overrides == {}
        assert win.state.gain_staging_mode == GAIN_STAGING_PRESERVE_MIX
        cfg_ctrl.gain_staging_selector.buttons[1].click()
        qapp.processEvents()
        assert win.state.gain_staging_mode == GAIN_STAGING_UNITY
        assert win.topology_controller.page.balance_selector.mode() == GAIN_STAGING_UNITY
        assert win.state.session_overrides == {}

        win.topology_controller.page.balance_selector.buttons[2].click()
        qapp.processEvents()
        assert win.state.gain_staging_mode == GAIN_STAGING_OFF
        assert cfg_ctrl.gain_staging_selector.mode() == GAIN_STAGING_OFF
        assert win.state.session_overrides == {}

        # Responsive wrap below 660 px and single-row unwrap >= 660 px
        header.apply_wrap_for_width(480)
        assert header.is_wrapped is True
        assert not header._wrap_container.isHidden()
        header.apply_wrap_for_width(820)
        assert header.is_wrapped is False
        assert header._wrap_container.isHidden()
        assert page.minimumSizeHint().width() <= 400
    finally:
        dispose_window(win)


def test_preferences_daw_matrix_and_live_default_gain_staging_preview_reactivity(qapp) -> None:
    """Preferences shows Pro Tools info row, 2-choice methods on 6 DAWs, and live-updates all 7 previews from Gain Staging."""
    cfg = build_defaults()
    dlg = PreferencesDialog(cfg, initial_preset_section="gain_staging")
    try:
        # Gain Staging shows Default Gain Staging in "Post-Fader Placement & Headroom" card
        gs_fields = dict(dlg._cfg_widgets["gain_staging"])
        default_gs_combo = gs_fields["default_gain_staging_mode"]
        assert isinstance(default_gs_combo, QComboBox)
        assert [default_gs_combo.itemData(i) for i in range(default_gs_combo.count())] == [
            GAIN_STAGING_PRESERVE_MIX,
            GAIN_STAGING_UNITY,
            GAIN_STAGING_OFF,
        ]

        # Pro Tools has no editable gain_mode combo and shows the locked Track Gain Method Fusion row
        pt_fields = dict(dlg._cfg_widgets["daw_processors.protools"])
        assert "protools_gain_mode" not in pt_fields
        pt_page = dlg._preset_stack.widget(
            dlg._preset_page_index[id(dlg._preset_items["daw_processors.protools"])]
        ).widget()
        pt_texts = [lbl.text() for lbl in pt_page.findChildren(QLabel)]
        assert any("Track Gain Method" in t for t in pt_texts)
        assert "Fixed" in pt_texts
        locked_combos = [
            cb for cb in pt_page.findChildren(QComboBox)
            if cb.property("lockedFixed") and cb.currentText() == "Clip Gain (Native)"
        ]
        assert len(locked_combos) == 1 and not locked_combos[0].isEnabled()

        # Other 6 DAWs expose crisp 2-choice *_track_gain_method with zero *_insert_track_trim checkboxes
        for daw_id in ("dawproject", "reaper", "logic", "studiopro", "cubase", "ardour"):
            fields = dict(dlg._cfg_widgets[f"daw_processors.{daw_id}"])
            assert f"{daw_id}_gain_mode" not in fields
            assert f"{daw_id}_insert_track_trim" not in fields
            combo = fields[f"{daw_id}_track_gain_method"]
            assert isinstance(combo, QComboBox)
            assert combo.count() == 2
            assert {combo.itemData(0), combo.itemData(1)} == {TRACK_GAIN_METHOD_CLIP, TRACK_GAIN_METHOD_TRIM}

        # Changing Default Gain Staging on Analysis immediately updates all 7 DAW Signal Chain Previews
        assert len(dlg._preset_signal_chain_previews) == 7
        default_gs_combo.setCurrentIndex(default_gs_combo.findData(GAIN_STAGING_UNITY))
        qapp.processEvents()
        for prev in dlg._preset_signal_chain_previews:
            assert "Previewing Preset Default: Unity" in prev._balance_notice.text()
            assert ("Track Fader (0 dB)", False) in prev.stages

        default_gs_combo.setCurrentIndex(default_gs_combo.findData(GAIN_STAGING_OFF))
        qapp.processEvents()
        for prev in dlg._preset_signal_chain_previews:
            assert "Previewing Preset Default: Off" in prev._balance_notice.text()
            assert ("Track Fader (0 dB)", False) in prev.stages
    finally:
        dispose_window(dlg)


def test_protools_ceiling_pullback_and_dawproject_audit_and_preview_off_regressions(tmp_path: Path) -> None:
    """Direct legacy callers still honor Pro Tools ceiling pullback, DAWproject Clip Gain audit, and Off preview."""
    import zipfile
    from sessionpreplib.daw_processors.dawproject_signal_flow import audit_dawproject_template
    from sessionprepgui.prefs.signal_chain_preview import compute_dawproject_signal_chain

    # 1. Pro Tools ceiling pullback uses session-resolved mode even if legacy caller passes clip_gain_unity / none
    tc_hot = _make_track(tmp_path, gain_db=-10.0)
    sess_pm = SessionContext(
        tracks=[tc_hot], output_tracks=[tc_hot], config=default_config(), gain_staging_mode=GAIN_STAGING_PRESERVE_MIX,
    )
    for legacy_arg in ("clip_gain_and_fader", "clip_gain_unity", "none"):
        st = resolve_protools_track_staging(sess_pm, tc_hot, gain_mode=legacy_arg, fader_ceiling_db=0.0)
        assert (st.clip_gain_db, st.fader_db) == (pytest.approx(0.0), pytest.approx(0.0))

    # 2. DAWproject audit on a donorless Bitwig template emits zero missing-VST3-donor warnings for clip_gain / none
    tpl = tmp_path / "donorless_bitwig.dawproject"
    proj_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Project version="1.0"><Application name="Bitwig Studio" version="5.2"/>'
        '<Transport><Tempo value="120.0" unit="bpm"/></Transport>'
        '<Structure><Track id="t_m" name="Master" contentType="audio" loaded="true">'
        '<Channel id="c_m" role="master" audioChannels="2"><Volume id="v_m" value="1.0" unit="linear"/></Channel>'
        '</Track></Structure><Arrangement id="arr_1"><Lanes/></Arrangement></Project>'
    )
    with zipfile.ZipFile(tpl, "w") as zf:
        zf.writestr("metadata.xml", '<?xml version="1.0" encoding="UTF-8"?><MetaData/>')
        zf.writestr("project.xml", proj_xml)

    for mode_arg in ("clip_gain", "clip_gain_and_fader", "none"):
        audit = audit_dawproject_template(tpl, gain_mode=mode_arg, trim_plugin="auto")
        assert not any("No VST3 Trim donor" in w for w in audit.warnings), (mode_arg, audit.warnings)

    # 3. DAWproject Signal Chain Preview renders Clip Gain (off) when method=clip_gain and Gain Staging=Off
    dp_clip_off = compute_dawproject_signal_chain(
        gain_mode="clip_gain", trim_plugin="auto", apply_trim_gain=True,
        stage_bus_faders=True, pan_law_db=-3.0, gain_staging_mode=GAIN_STAGING_OFF,
    )
    assert ("Clip Gain (off)", False) in dp_clip_off
    assert ("Slot 1 Trim (off)", False) not in dp_clip_off
    dp_trim_off = compute_dawproject_signal_chain(
        gain_mode="trim", trim_plugin="auto", apply_trim_gain=True,
        stage_bus_faders=True, pan_law_db=-3.0, gain_staging_mode=GAIN_STAGING_OFF,
    )
    assert ("Slot 1 Trim (off)", False) in dp_trim_off
