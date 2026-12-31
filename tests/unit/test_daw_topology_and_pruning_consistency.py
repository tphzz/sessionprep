"""Unit & GUI tests for unified Phase 3 Routing & Folders, Downstream Buses & Auxes, and color toggles."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
import time
from typing import Any
import xml.etree.ElementTree as ET
import zipfile

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QApplication

from sessionpreplib.daw_processors.cubase import CubaseDawProcessor
from sessionpreplib.daw_processors.dawproject_blank import build_blank_dawproject_bytes
from sessionpreplib.daw_processors.logic import LogicDawProcessor
from sessionpreplib.daw_processors.protools_blank import build_blank_protools_ptx_bytes
from sessionpreplib.daw_processors.template_topology import (
    MASTER_NODE_ID,
    DawTemplateNode,
    DawTemplateSnapshot,
    evaluate_template_topology,
)
from sessionpreplib.models import SessionContext, TrackContext, TransferEntry
from sessionprepgui.daw.controller import SessionAssemblyController
from sessionprepgui.daw.folder_tree_presenter import partition_primary_and_legacy_aux
from sessionprepgui.settings import build_defaults
from sessionprepgui.state import WorkspaceState
from tests.unit.qt_helpers import dispose_window


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance()
    return app if isinstance(app, QApplication) else QApplication([])


class _StubShell:
    def current_phase(self) -> int:
        return 2

    def register_phase_progress_layout(self, *_a: Any) -> None:
        pass

    def is_batch_mode(self) -> bool:
        return False

    def show_status(self, *_a: Any) -> None:
        pass

    def is_closing_after_daw(self) -> bool:
        return False

    def resume_close_after_daw(self) -> None:
        pass


def _make_sample_snapshot(*, daw_mode: str = "cubase", supports_deletion: bool = True) -> DawTemplateSnapshot:
    n_kik = DawTemplateNode(
        node_id="f_kik", name="KIK", node_kind="routing_folder",
        role_label="Folder Bus", main_output_target="b_drums", vca_track="KIK-VCA",
    )
    n_snr = DawTemplateNode(
        node_id="f_snr", name="SNR", node_kind="routing_folder",
        role_label="Folder Bus", main_output_target="b_snr", vca_track="SNR-VCA",
    )
    n_fx = DawTemplateNode(
        node_id="f_fx", name="FXRV", node_kind="fx_folder",
        role_label="FX Folder", main_output_target="b_mix",
    )
    n_drums = DawTemplateNode(
        node_id="b_drums", name="ALLDRM", node_kind="bus",
        role_label="Group Bus", main_output_target="b_mix",
    )
    n_snr_bus = DawTemplateNode(
        node_id="b_snr", name="cSNR", node_kind="bus",
        role_label="Group Bus", main_output_target="b_mix",
        is_arrange_row=supports_deletion,
    )
    n_mix = DawTemplateNode(
        node_id="b_mix", name="MIX", node_kind="bus",
        role_label="Mix Bus", main_output_target=MASTER_NODE_ID,
    )
    n_vca_k = DawTemplateNode(
        node_id="v_kik", name="KIK-VCA", node_kind="vca",
        role_label="VCA", vca_controlled_ids=("f_kik",),
    )
    n_vca_s = DawTemplateNode(
        node_id="v_snr", name="SNR-VCA", node_kind="vca",
        role_label="VCA", vca_controlled_ids=("f_snr",),
    )
    all_nodes = (n_kik, n_snr, n_fx, n_drums, n_snr_bus, n_mix, n_vca_k, n_vca_s)
    return DawTemplateSnapshot(
        daw_mode=daw_mode,
        template_path="demo.tpl",
        master_name="Stereo Out",
        supports_deletion=supports_deletion,
        is_blank_project=False,
        nodes_by_id={n.node_id: n for n in all_nodes},
        nodes_by_name={n.name.lower(): n for n in all_nodes},
        ordered_folder_ids=("f_kik", "f_snr", "f_fx"),
        ordered_bus_ids=("b_drums", "b_snr", "b_mix"),
        ordered_vca_ids=("v_kik", "v_snr"),
    )


def _make_controller(tmp_path: Path, proc: Any, snap: DawTemplateSnapshot) -> tuple[WorkspaceState, SessionAssemblyController]:
    cfg = build_defaults()
    state = WorkspaceState(config=cfg)
    tc = TrackContext(
        filename="Kick.wav", filepath=str(tmp_path / "Kick.wav"), audio_data=None,
        samplerate=48000, channels=1, total_samples=48000, bitdepth="24-bit", subtype="PCM_24", duration_sec=1.0,
    )
    sess = SessionContext(tracks=[tc], output_tracks=[tc], config=cfg)
    sess.transfer_manifest = [TransferEntry(entry_id="Kick.wav", output_filename="Kick.wav", daw_track_name="Kick")]
    state.session = sess
    ctrl = SessionAssemblyController(
        state, _StubShell(),  # type: ignore[arg-type]
        on_capture_session_state=dict,
        on_enqueue_batch_item=lambda _i: False,
        on_is_prepare_running=lambda: False,
    )
    state.active_daw_processor = proc
    sess.daw_state[proc.id] = {
        "folders": [
            {"id": "f_kik", "name": "KIK", "folder_type": "routing", "parent_id": None, "index": 0},
            {"id": "f_snr", "name": "SNR", "folder_type": "routing", "parent_id": None, "index": 1},
            {"id": "f_fx", "name": "FXRV", "folder_type": "routing", "parent_id": None, "index": 2},
        ],
        "assignments": {"Kick.wav": "f_kik"},
    }
    ctrl.signal_flow_ctrl._current_snapshot = snap
    ctrl.page.set_daw_mode(snap.daw_mode, is_blank_project=False)
    return state, ctrl


def test_unified_folder_tree_renders_collapsed_downstream_section_and_remembers_expand_state(
    qapp: QApplication, tmp_path: Path,
) -> None:
    proc = CubaseDawProcessor(instance_id="cubase_0", template_name="Demo", template_path=str(tmp_path / "demo.cpr"))
    _state, ctrl = _make_controller(tmp_path, proc, _make_sample_snapshot(daw_mode="cubase", supports_deletion=True))
    try:
        ctrl.populate_folder_tree(force=True)
        tree = ctrl.page.folder_tree
        assert tree.topLevelItemCount() == 4  # KIK, SNR, FXRV + Downstream Buses & Auxes
        sec = tree.topLevelItem(3)
        assert sec.data(0, Qt.ItemDataRole.UserRole + 1) == "section"
        assert sec.text(0).startswith("Downstream Buses & Auxes (2 active \u00b7 1 pruned)")
        assert sec.isFirstColumnSpanned()
        assert not sec.isExpanded()
        assert tree.topLevelItem(0).text(3) == "\u2192 ALLDRM \u2192 MIX \u2192 Stereo Out"
        assert tree.topLevelItem(1).text(3) == "\u2192 cSNR \u2192 MIX \u2192 Stereo Out \u00b7 Pruned (empty)"
        assert tree.topLevelItem(2).text(3) == "\u2192 MIX \u2192 Stereo Out \u00b7 Preserved (FX)"
        assert sec.child(1).text(3) == "\u2192 MIX \u2192 Stereo Out \u00b7 Pruned (orphan)"
        assert "Export fate" in sec.child(1).toolTip(3)

        # Expanding Downstream Buses & Auxes is remembered across refreshes and resets on clear_workspace
        sec.setExpanded(True)
        qapp.processEvents()
        ctrl.populate_folder_tree(force=True)
        assert ctrl.page.folder_tree.topLevelItem(3).isExpanded()
        ctrl.clear_workspace()
        assert ctrl._downstream_expanded == {}

        # Logic Pro uses honest non-deletion labels: Hidden & powered off vs dim Kept (mixer-only)
        lp = LogicDawProcessor(instance_index=0, template_name="Demo", template_path=str(tmp_path / "demo.logicx"))
        _st2, ctrl2 = _make_controller(tmp_path, lp, _make_sample_snapshot(daw_mode="logic", supports_deletion=False))
        try:
            ctrl2.populate_folder_tree(force=True)
            sec2 = ctrl2.page.folder_tree.topLevelItem(3)
            assert "mixer-only" in sec2.text(0)
            assert ctrl2.page.folder_tree.topLevelItem(1).text(3) == "\u2192 cSNR \u2192 MIX \u2192 Stereo Out \u00b7 Hidden & powered off"
            assert sec2.child(1).text(3) == "\u2192 MIX \u2192 Stereo Out \u00b7 Kept (mixer-only)"
            from sessionprepgui.theme import COLORS

            assert sec2.child(1).text(2) == "\u2014"
            assert sec2.child(1).foreground(0).color().name() == COLORS["dim"]
            assert sec2.child(1).foreground(1).color().name() == COLORS["dim"]
        finally:
            ctrl2.dispose()
            dispose_window(ctrl2.page)
    finally:
        ctrl.dispose()
        dispose_window(ctrl.page)


def test_downstream_buses_section_rejects_drops_drags_and_delete_while_partitioning_legacy_aux(
    qapp: QApplication, tmp_path: Path,
) -> None:
    # Legacy .spsession aux rows: unassigned auxes move out; assigned aux rows stay preserved
    legacy_folders = [
        {"id": "f_kik", "name": "KIK", "folder_type": "routing"},
        {"id": "aux_assigned", "name": "cKIK", "folder_type": "aux"},
        {"id": "aux_empty", "name": "cSNR", "folder_type": "aux"},
    ]
    primary, demoted = partition_primary_and_legacy_aux(legacy_folders, {"t1": "aux_assigned"})
    assert [f["id"] for f in primary] == ["f_kik", "aux_assigned"]
    assert demoted == {"aux_empty"}

    proc = CubaseDawProcessor(instance_id="cubase_0", template_name="Demo", template_path=str(tmp_path / "demo.cpr"))
    _state, ctrl = _make_controller(tmp_path, proc, _make_sample_snapshot(daw_mode="cubase", supports_deletion=True))
    try:
        ctrl.page.resize(900, 600)
        ctrl.page.show()
        ctrl.populate_folder_tree(force=True)
        tree = ctrl.page.folder_tree
        sec = tree.topLevelItem(3)
        sec.setExpanded(True)
        qapp.processEvents()
        bus_item = sec.child(0)

        sec_rect = tree.visualItemRect(sec)
        bus_rect = tree.visualItemRect(bus_item)
        assert tree._resolve_drop(sec_rect.center()) == (None, -1)
        assert tree._resolve_drop(bus_rect.center()) == (None, -1)
        assert tree.mimeData([sec, bus_item]) is None

        unassigned: list[list[str]] = []
        tree.tracks_unassigned.connect(unassigned.append)
        tree.clearSelection()
        sec.setSelected(True)
        bus_item.setSelected(True)
        tree.keyPressEvent(QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Delete, Qt.KeyboardModifier.NoModifier))
        assert unassigned == []
    finally:
        ctrl.dispose()
        dispose_window(ctrl.page)


def test_live_cleanup_summary_token_updates_on_assignment_and_toggle_under_5ms(
    qapp: QApplication, tmp_path: Path,
) -> None:
    snap = _make_sample_snapshot(daw_mode="cubase", supports_deletion=True)
    proc = CubaseDawProcessor(instance_id="cubase_0", template_name="Demo", template_path=str(tmp_path / "demo.cpr"))
    state, ctrl = _make_controller(tmp_path, proc, snap)
    try:
        ctrl.populate_folder_tree(force=True)
        assert "Prune: 1F \u00b7 1B \u00b7 1V" in ctrl.page.ptx_summary_label.text()
        assert "SNR" in ctrl.page.ptx_summary_label.toolTip()
        assert "cSNR" in ctrl.page.ptx_summary_label.toolTip()

        # Reassigning Kick.wav into SNR immediately updates the live cleanup token & tree
        ctrl.assign_tracks_to_folder(["Kick.wav"], "f_snr")
        assert "Prune: 1F \u00b7 1B \u00b7 1V" in ctrl.page.ptx_summary_label.text()
        assert "ALLDRM" in ctrl.page.ptx_summary_label.toolTip()

        # Toggling cleanup off flips token to "Prune: Off" in < 5 ms pure-memory evaluation
        t0 = time.perf_counter()
        topo_off = evaluate_template_topology(snap, {"Kick.wav": "f_snr"}, cleanup_enabled=False)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert elapsed_ms < 5.0
        assert topo_off.summary_cleanup_token() == "Prune: Off"

        state.session_overrides["daw_processors.cubase.cubase_remove_empty_folders"] = False
        ctrl.populate_folder_tree(force=True)
        assert "Prune: Off" in ctrl.page.ptx_summary_label.text()
    finally:
        ctrl.dispose()
        dispose_window(ctrl.page)


def test_protools_and_dawproject_apply_track_colors_toggle_disables_track_coloring(tmp_path: Path) -> None:
    from ptxlib import PtxSession

    tc = TrackContext(
        filename="Kick.wav", filepath=str(tmp_path / "Kick.wav"), audio_data=None,
        samplerate=48000, channels=1, total_samples=48000, bitdepth="24-bit", subtype="PCM_24", duration_sec=1.0,
        group="Kick",
    )
    cfg = {
        "gui": {
            "groups": [{"name": "Kick", "color": "Red"}],
            "colors": [{"name": "Red", "argb": "#ffff0000"}],
        }
    }
    sess = SessionContext(tracks=[tc], output_tracks=[tc], config=cfg)
    sess.transfer_manifest = [TransferEntry(entry_id="Kick.wav", output_filename="Kick.wav", daw_track_name="Kick", group="Kick")]

    # Pro Tools Blank .ptx: apply_track_colors=False leaves folder color uncolored (None / default)
    ptx_colored = PtxSession.from_bytes(build_blank_protools_ptx_bytes(sess, apply_track_colors=True))
    ptx_plain = PtxSession.from_bytes(build_blank_protools_ptx_bytes(sess, apply_track_colors=False))
    f_col = next(t for t in ptx_colored.tracks if t.name == "Kick")
    f_pln = next(t for t in ptx_plain.tracks if t.name == "Kick")
    assert f_col.color_index is not None and f_col.color_index != 0xFFFE
    assert f_pln.color_index in (None, 0xFFFE)

    # DAWproject Blank .dawproject: apply_track_colors=False omits color= attribute on folder track XML
    def _folder_color(raw_bytes: bytes) -> str | None:
        with zipfile.ZipFile(BytesIO(raw_bytes)) as zf:
            root = ET.fromstring(zf.read("project.xml"))
        trk = next(t for t in root.findall("./Structure/Track") if t.get("name") == "Kick")
        return trk.get("color")

    assert _folder_color(build_blank_dawproject_bytes(sess, apply_track_colors=True)) == "#ff0000"
    assert _folder_color(build_blank_dawproject_bytes(sess, apply_track_colors=False)) is None


def test_template_mode_protools_and_dawproject_apply_track_colors_toggle(tmp_path: Path) -> None:
    import numpy as np
    import soundfile as sf
    from sessionpreplib.daw_processors.dawproject import DawProjectDawProcessor
    from sessionpreplib.daw_processors.protools_ptx_plan import build_protools_creation_plan

    wav_path = tmp_path / "Kick.wav"
    sf.write(str(wav_path), np.zeros((4800, 1), dtype=np.float32), 48000, subtype="PCM_24")
    tc = TrackContext(
        filename="Kick.wav", filepath=str(wav_path), audio_data=None,
        samplerate=48000, channels=1, total_samples=4800, bitdepth="24-bit", subtype="PCM_24", duration_sec=0.1,
        group="Kick",
    )
    base_cfg: dict[str, Any] = {
        "gui": {
            "groups": [{"name": "Kick", "color": "Red"}],
            "colors": [{"name": "Red", "argb": "#ffff0000"}],
        },
        "dawproject_apply_track_colors": True,
        "dawproject_stage_bus_faders": False,
        "dawproject_remove_unused_buses": False,
    }
    sess = SessionContext(tracks=[tc], output_tracks=[tc], config=dict(base_cfg))
    sess.transfer_manifest = [TransferEntry(entry_id="Kick.wav", output_filename="Kick.wav", daw_track_name="Kick", group="Kick")]

    # Pro Tools template planner: apply_track_colors=False yields 0xFFFE default track color
    ptx_tpl = tmp_path / "tpl.ptx"
    ptx_tpl.write_bytes(build_blank_protools_ptx_bytes(sess, apply_track_colors=True))
    from ptxlib import PtxSession

    ptx = PtxSession.from_file(ptx_tpl)
    f_trk = next(t for t in ptx.tracks if t.name == "Kick")
    pt_folders = [{"id": f_trk.uuid_braced, "name": f_trk.name, "folder_type": "routing"}]
    plan_colored = build_protools_creation_plan(
        ptx_tpl, sess, {"Kick.wav": f_trk.uuid_braced}, pt_folders,
        apply_track_colors=True, compute_signal_flow=False,
    )
    plan_plain = build_protools_creation_plan(
        ptx_tpl, sess, {"Kick.wav": f_trk.uuid_braced}, pt_folders,
        apply_track_colors=False, compute_signal_flow=False,
    )
    assert plan_colored.tracks[0].color_index != 0xFFFE
    assert plan_plain.tracks[0].color_index == 0xFFFE

    # DAWproject template writer: dawproject_apply_track_colors=False omits color on created Track/Channel/Clip
    dp_tpl = tmp_path / "tpl.dawproject"
    dp_tpl.write_bytes(build_blank_dawproject_bytes(sess, apply_track_colors=True))

    def _export_dp(apply_colors: bool) -> ET.Element:
        cfg = dict(base_cfg, dawproject_apply_track_colors=apply_colors)
        s = SessionContext(tracks=[tc], output_tracks=[tc], config=cfg)
        s.transfer_manifest = [TransferEntry(entry_id="Kick.wav", output_filename="Kick.wav", daw_track_name="KickTrack", group="Kick")]
        proc = DawProjectDawProcessor(instance_index=0, template_name="Tpl", template_path=str(dp_tpl))
        proc.configure(cfg)
        proc.fetch(s)
        fid = s.daw_state[proc.id]["folders"][0]["id"]
        s.daw_state[proc.id]["assignments"] = {"Kick.wav": fid}
        out = tmp_path / f"out_{apply_colors}.dawproject"
        proc.transfer(s, str(out))
        with zipfile.ZipFile(out) as zf:
            return ET.fromstring(zf.read("project.xml"))

    root_col = _export_dp(True)
    trk_col = next(t for t in root_col.iter("Track") if t.get("name") == "KickTrack")
    assert trk_col.get("color") == "#ff0000"
    assert trk_col.find("Channel").get("color") == "#ff0000"

    root_pln = _export_dp(False)
    trk_pln = next(t for t in root_pln.iter("Track") if t.get("name") == "KickTrack")
    assert trk_pln.get("color") is None
    assert trk_pln.find("Channel").get("color") is None
    assert all(c.get("color") is None for c in root_pln.iter("Clip"))


def test_downstream_exclude_ids_orphan_parent_survival_session_switch_and_reaper_blank_single_track(
    qapp: QApplication, tmp_path: Path,
) -> None:
    from sessionpreplib.daw_processors.reaper import ReaperDawProcessor
    from sessionprepgui.daw.controller import _build_folder_children_map

    # 1. Orphan parent_id (parent missing or demoted) promotes folder cleanly to top level
    cmap = _build_folder_children_map([
        {"id": "f_root", "name": "Root", "parent_id": None, "index": 0},
        {"id": "f_orphan", "name": "OrphanChild", "parent_id": "missing_parent", "index": 1},
    ])
    assert [f["id"] for f in cmap[None]] == ["f_root", "f_orphan"]

    # 2. Assigned legacy aux kept in primary folders is excluded from Downstream header count
    snap = _make_sample_snapshot(daw_mode="cubase", supports_deletion=True)
    proc = CubaseDawProcessor(instance_id="cubase_0", template_name="Demo", template_path=str(tmp_path / "demo.cpr"))
    state, ctrl = _make_controller(tmp_path, proc, snap)
    try:
        state.session.daw_state[proc.id]["folders"].append(
            {"id": "b_drums", "name": "ALLDRM", "folder_type": "aux", "parent_id": None, "index": 3}
        )
        state.session.daw_state[proc.id]["assignments"]["Kick.wav"] = "b_drums"
        ctrl.populate_folder_tree(force=True)
        sec = ctrl.page.folder_tree.topLevelItem(ctrl.page.folder_tree.topLevelItemCount() - 1)
        assert sec.childCount() == 2  # cSNR + MIX (b_drums stayed in primary)
        assert sec.text(0).startswith("Downstream Buses & Auxes (1 active \u00b7 1 pruned)")

        # 3. Switching to a new SessionContext clears remembered _downstream_expanded state
        sec.setExpanded(True)
        qapp.processEvents()
        assert ctrl._downstream_expanded
        new_sess = SessionContext(tracks=state.session.tracks, output_tracks=state.session.output_tracks, config=state.session.config)
        new_sess.transfer_manifest = list(state.session.transfer_manifest)
        new_sess.daw_state[proc.id] = dict(state.session.daw_state[proc.id])
        state.session = new_sess
        ctrl.populate_folder_tree()
        assert not ctrl._downstream_expanded
    finally:
        ctrl.dispose()
        dispose_window(ctrl.page)

    # 4. Blank REAPER folder with <= 1 assigned track displays "Unity folder" (not template Slot 1 Trim)
    rp = ReaperDawProcessor(instance_id="reaper_blank", is_blank_project=True)
    blank_snap = DawTemplateSnapshot(
        daw_mode="reaper", template_path="", master_name="Master", is_blank_project=True,
        nodes_by_id={"f_kik": DawTemplateNode(node_id="f_kik", name="KIK", node_kind="routing_folder", role_label="Folder Bus", main_output_target=MASTER_NODE_ID, is_blank_auto=True)},
        nodes_by_name={"kik": DawTemplateNode(node_id="f_kik", name="KIK", node_kind="routing_folder", role_label="Folder Bus", main_output_target=MASTER_NODE_ID, is_blank_auto=True)},
        ordered_folder_ids=("f_kik",), ordered_bus_ids=(),
    )
    _st_rp, ctrl_rp = _make_controller(tmp_path, rp, blank_snap)
    try:
        ctrl_rp.page.set_daw_mode("reaper", is_blank_project=True)
        ctrl_rp.populate_folder_tree(force=True)
        assert ctrl_rp.page.folder_tree.topLevelItem(0).text(2) == "Unity folder"
    finally:
        ctrl_rp.dispose()
        dispose_window(ctrl_rp.page)


def test_protools_edit_summary_suppresses_vca_and_unfetched_folder_tree_caches_cleanly(
    qapp: QApplication, tmp_path: Path,
) -> None:
    from sessionpreplib.daw_processors.protools import ProToolsDawProcessor

    # 1. Pro Tools Edit-only group type suppresses "Groups + VCAs" in Phase 3 summary & tooltip
    pt = ProToolsDawProcessor(instance_index=0, instance_name="Demo", instance_ptxt_path=str(tmp_path / "demo.ptxt"))
    snap = _make_sample_snapshot(daw_mode="protools", supports_deletion=True)
    state, ctrl = _make_controller(tmp_path, pt, snap)
    try:
        state.session_overrides["daw_processors.protools.protools_group_type"] = "Edit"
        state.session_overrides["daw_processors.protools.protools_link_template_vcas"] = True
        ctrl.populate_folder_tree(force=True)
        assert "Groups + VCAs" not in ctrl.page.ptx_summary_label.text()
        assert "Groups" in ctrl.page.ptx_summary_label.text()
        assert "On (Edit)" in ctrl.page.ptx_summary_label.toolTip()
        assert "Edit + VCAs" not in ctrl.page.ptx_summary_label.toolTip()

        # 2. Unfetched template (folders=[]) leaves hidden tree empty and hits populate cache on repeat call
        state.session.daw_state[pt.id]["folders"] = []
        ctrl.populate_folder_tree(force=True)
        assert ctrl.page.folder_tree.topLevelItemCount() == 0
        clear_calls: list[int] = []
        orig_clear = ctrl.page.folder_tree.clear
        ctrl.page.folder_tree.clear = lambda: (clear_calls.append(1), orig_clear())[1]  # type: ignore[method-assign]
        ctrl.populate_folder_tree()
        assert clear_calls == []
    finally:
        ctrl.dispose()
        dispose_window(ctrl.page)


def test_cross_daw_vca_toggle_updates_summary_strip_tooltip_staleness_and_topology_counts(
    qapp: QApplication, tmp_path: Path,
) -> None:
    """All 4 direct-VCA DAWs reflect link_template_vcas in Phase 3 summary, tooltip, staleness, and prune counts."""
    from sessionpreplib.daw_processors.ardour import ArdourDawProcessor
    from sessionpreplib.daw_processors.reaper import ReaperDawProcessor
    from sessionpreplib.daw_processors.studiopro import StudioProDawProcessor
    from sessionpreplib.models import GAIN_STAGING_OFF
    from sessionprepgui.daw.capabilities import signal_flow_staleness_reasons

    def _vca_snap(daw_mode: str) -> DawTemplateSnapshot:
        nodes = {
            "f_kik": DawTemplateNode(
                node_id="f_kik", name="KIK", node_kind="routing_folder",
                input_bus="KIK", resolved_routing_target="f_kik", resolved_routing_label="KIK",
                main_output_target=MASTER_NODE_ID, vca_track="KIK-VCA", vca_track_is_conditional=True,
                raw_folder_type="routing", bus_name="KIK", role_label="Folder Bus",
            ),
            "fx_rev": DawTemplateNode(
                node_id="fx_rev", name="REV", node_kind="fx_bus",
                main_output_target=MASTER_NODE_ID, role_label="FX Bus",
            ),
            "v_kik": DawTemplateNode(
                node_id="v_kik", name="KIK-VCA", node_kind="vca",
                vca_folder_binding_ids=("f_kik",), role_label="VCA",
            ),
            "v_drm": DawTemplateNode(
                node_id="v_drm", name="DRM-VCA", node_kind="vca",
                vca_controlled_ids=("v_kik",), role_label="VCA",
            ),
            "v_fx": DawTemplateNode(
                node_id="v_fx", name="FX-VCA", node_kind="vca",
                vca_controlled_ids=("fx_rev",), role_label="VCA",
            ),
        }
        return DawTemplateSnapshot(
            daw_mode=daw_mode, template_path=str(tmp_path / f"demo.{daw_mode}"),
            master_name="Master", nodes_by_id=nodes,
            nodes_by_name={n.name.lower(): n for n in nodes.values()},
            ordered_folder_ids=("f_kik",), ordered_bus_ids=("fx_rev",),
            ordered_vca_ids=("v_kik", "v_drm", "v_fx"), supports_deletion=True,
        )

    cases = [
        ("reaper", ReaperDawProcessor(instance_id="reaper_0", template_name="Demo", template_path=str(tmp_path / "d.rpp"))),
        ("studiopro", StudioProDawProcessor(instance_id="studiopro_0", template_name="Demo", template_path=str(tmp_path / "d.song"))),
        ("cubase", CubaseDawProcessor(instance_id="cubase_0", template_name="Demo", template_path=str(tmp_path / "d.cpr"))),
        ("ardour", ArdourDawProcessor(instance_id="ardour_0", template_name="Demo", template_path=str(tmp_path / "d.ardour"))),
    ]
    for mode, proc in cases:
        snap = _vca_snap(mode)
        state, ctrl = _make_controller(tmp_path, proc, snap)
        try:
            state.session.daw_state[proc.id]["folders"] = [
                {"id": "f_kik", "name": "KIK", "folder_type": "routing", "parent_id": None, "index": 0},
            ]
            state.session.daw_state[proc.id]["assignments"] = {"Kick.wav": "f_kik"}
            ctrl.populate_folder_tree(force=True)

            txt_on = ctrl.page.ptx_summary_label.text()
            tip_on = ctrl.page.ptx_summary_label.toolTip()
            assert "VCAs" in txt_on, f"{mode}: {txt_on}"
            assert "Template VCAs" in tip_on and "On" in tip_on
            ctx_on = ctrl.signal_flow_ctrl.current_preview_context()
            assert ctx_on.get("link_template_vcas") is True

            state.gain_staging_mode = GAIN_STAGING_OFF
            ctrl._refresh_active_daw_summary_text()
            assert "Gain: Off" in ctrl.page.ptx_summary_label.text()
            assert "VCAs" in ctrl.page.ptx_summary_label.text()
            state.gain_staging_mode = "preserve_mix"

            state.session_overrides[f"daw_processors.{mode}.{mode}_link_template_vcas"] = False
            topo_off = ctrl.signal_flow_ctrl.recompute_topology_plan()
            ctrl.populate_folder_tree(force=True)
            assert topo_off is not None and topo_off.orphan_vcas_pruned == ("KIK-VCA", "DRM-VCA")
            txt_off = ctrl.page.ptx_summary_label.text()
            tip_off = ctrl.page.ptx_summary_label.toolTip()
            assert "VCAs" not in txt_off and "Prune: 2V" in txt_off, f"{mode}: {txt_off}"
            assert "Template VCAs" in tip_off and "Off" in tip_off
            ctx_off = ctrl.signal_flow_ctrl.current_preview_context()
            assert "daw_config" in signal_flow_staleness_reasons({"preview_context": ctx_on}, ctx_off)
        finally:
            ctrl.dispose()
            dispose_window(ctrl.page)


def test_blank_mode_omits_vca_summary_and_downstream_hides_conditional_vca_when_off(
    qapp: QApplication, tmp_path: Path,
) -> None:
    """Blank project summary omits VCAs on all 4 DAWs; Downstream Buses & Auxes hides conditional VCAs when Off."""
    from sessionpreplib.daw_processors.ardour import ArdourDawProcessor
    from sessionpreplib.daw_processors.reaper import ReaperDawProcessor
    from sessionpreplib.daw_processors.studiopro import StudioProDawProcessor

    blank_cases = [
        ("reaper", ReaperDawProcessor(instance_id="reaper_blank", template_name="Blank", is_blank_project=True)),
        ("studiopro", StudioProDawProcessor(instance_id="studiopro_blank", template_name="Blank", is_blank_project=True)),
        ("cubase", CubaseDawProcessor(instance_id="cubase_blank", template_name="Blank", is_blank_project=True)),
        ("ardour", ArdourDawProcessor(instance_id="ardour_blank", template_name="Blank", is_blank_project=True)),
    ]
    for mode, proc in blank_cases:
        bsnap = DawTemplateSnapshot(
            daw_mode=mode, template_path="", master_name="Master", is_blank_project=True,
            nodes_by_id={"f_kik": DawTemplateNode(node_id="f_kik", name="KIK", node_kind="routing_folder", role_label="Folder Bus", main_output_target=MASTER_NODE_ID, is_blank_auto=True)},
            nodes_by_name={"kik": DawTemplateNode(node_id="f_kik", name="KIK", node_kind="routing_folder", role_label="Folder Bus", main_output_target=MASTER_NODE_ID, is_blank_auto=True)},
            ordered_folder_ids=("f_kik",), ordered_bus_ids=(),
        )
        _st, ctrl = _make_controller(tmp_path, proc, bsnap)
        try:
            ctrl.page.set_daw_mode(mode, is_blank_project=True)
            ctrl._refresh_active_daw_summary_text()
            assert "VCAs" not in ctrl.page.ptx_summary_label.text(), f"{mode}: {ctrl.page.ptx_summary_label.text()}"
            assert "Template VCAs" not in ctrl.page.ptx_summary_label.toolTip()
        finally:
            ctrl.dispose()
            dispose_window(ctrl.page)

    # Verify folder_tree_presenter hides conditional VCA label on downstream row when link_template_vcas=False while keeping static VCA
    nodes = {
        "f_kik": DawTemplateNode(node_id="f_kik", name="KIK", node_kind="routing_folder", role_label="Folder Bus", main_output_target="b_cond"),
        "b_cond": DawTemplateNode(node_id="b_cond", name="cCOND", node_kind="bus", role_label="Group Bus", main_output_target="b_stat", vca_track="COND-VCA", vca_track_is_conditional=True),
        "b_stat": DawTemplateNode(node_id="b_stat", name="cSTAT", node_kind="bus", role_label="Group Bus", main_output_target=MASTER_NODE_ID, vca_track="STAT-VCA", vca_track_is_conditional=False),
    }
    snap = DawTemplateSnapshot(
        daw_mode="cubase", template_path=str(tmp_path / "d.cpr"), master_name="Stereo Out",
        nodes_by_id=nodes, nodes_by_name={n.name.lower(): n for n in nodes.values()},
        ordered_folder_ids=("f_kik",), ordered_bus_ids=("b_cond", "b_stat"), supports_deletion=True,
    )
    proc = CubaseDawProcessor(instance_id="cubase_0", template_name="Demo", template_path=str(tmp_path / "d.cpr"))
    state, ctrl = _make_controller(tmp_path, proc, snap)
    try:
        state.session.daw_state[proc.id]["folders"] = [{"id": "f_kik", "name": "KIK", "folder_type": "routing", "parent_id": None, "index": 0}]
        state.session.daw_state[proc.id]["assignments"] = {"Kick.wav": "f_kik"}
        ctrl.populate_folder_tree(force=True)
        sec_on = ctrl.page.folder_tree.topLevelItem(1)
        assert "VCA: COND-VCA" in sec_on.child(0).text(2) and "VCA: STAT-VCA" in sec_on.child(1).text(2)

        state.session_overrides["daw_processors.cubase.cubase_link_template_vcas"] = False
        ctrl.populate_folder_tree(force=True)
        sec_off = ctrl.page.folder_tree.topLevelItem(1)
        assert "VCA: COND-VCA" not in sec_off.child(0).text(2)
        assert "VCA: STAT-VCA" in sec_off.child(1).text(2)
    finally:
        ctrl.dispose()
        dispose_window(ctrl.page)
