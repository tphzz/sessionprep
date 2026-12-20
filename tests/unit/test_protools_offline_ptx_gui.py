"""Focused GUI unit tests for Pro Tools Offline .ptx Transfer Mode, template .ptxt path, and Phase 3 UX."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import platform
from typing import Any

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QLineEdit,
    QMessageBox,
    QStackedWidget,
    QTreeWidget,
)

from sessionpreplib.config import classify_structured_config_change, validate_structured_config
from sessionpreplib.daw_processors import protools as _pt_mod
from sessionpreplib.daw_processors.protools import (
    ProToolsDawProcessor,
    default_protools_templates_dir,
)
from sessionpreplib.models import SessionContext, TrackContext, TransferEntry
from sessionprepgui.daw.controller import SessionAssemblyController
from sessionprepgui.prefs.config_pages import (
    build_config_pages,
    load_config_widgets,
    read_config_widgets,
)
from sessionprepgui.prefs.dialog import PreferencesDialog
from sessionprepgui.prefs.protools_prefs import (
    PTSL_ONLY_PARAM_KEYS,
    ProToolsTemplatesWidget,
)
from sessionprepgui.settings import build_defaults
from sessionprepgui.state import WorkspaceState
from tests.unit.qt_helpers import dispose_window
from tests.unit.test_protools_ptx_orchestration import _build_nested_folder_ptx


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def _dispose(*widgets: Any) -> None:
    for w in widgets:
        if w is not None:
            dispose_window(w)
    QApplication.processEvents()


class _FakeShell:
    def __init__(self) -> None:
        self.statuses: list[str] = []

    def current_phase(self) -> int:
        return 2

    def register_phase_progress_layout(self, _phase: int, _layout: Any) -> None:
        pass

    def is_batch_mode(self) -> bool:
        return False

    def is_closing_after_daw(self) -> bool:
        return False

    def resume_close_after_daw(self) -> None:
        pass

    def dialog_parent(self) -> Any:
        return None

    def progress_start(self, _msg: str) -> None:
        pass

    def progress_message(self, _msg: str) -> None:
        pass

    def progress_value(self, _cur: int, _tot: int) -> None:
        pass

    def progress_finish(self, _msg: str) -> None:
        pass

    def progress_fail(self, _msg: str) -> None:
        pass

    def show_status(self, msg: str) -> None:
        self.statuses.append(msg)


def _make_config(
    ptxt_path: str,
    proj_dir: str,
    backend: str = "offline_ptx",
    *,
    add_dawproject: bool = False,
    dawproject_path: str | None = None,
) -> dict[str, Any]:
    cfg = build_defaults()
    preset = cfg["config_presets"]["Default"]
    pt = preset["daw_processors"]["protools"]
    pt["protools_transfer_backend"] = backend
    pt["protools_project_dir"] = proj_dir
    pt["protools_templates"] = [{"group": "bnz", "name": "MixTpl", "ptxt_path": ptxt_path}]
    if add_dawproject:
        dp = preset["daw_processors"]["dawproject"]
        dp["dawproject_templates"] = [
            {"name": "DP", "template_path": dawproject_path or str(Path(proj_dir) / "t.dawproject")}
        ]
    return cfg


def test_transfer_backend_config_impact_and_ptxt_path_validation():
    cfg_a = build_defaults()
    p_a = cfg_a["config_presets"]["Default"]
    p_b = deepcopy(p_a)
    p_b["daw_processors"]["protools"]["protools_transfer_backend"] = "ptsl_hybrid"
    impact = classify_structured_config_change(p_a, p_b)
    assert impact.daw_only is True
    assert "daw_processors.protools.protools_transfer_backend" in impact.daw_keys
    assert not impact.presentation_keys and not impact.requires_phase1 and not impact.requires_phase2

    # Valid & invalid optional ptxt_path in validate_structured_config
    p_b["daw_processors"]["protools"]["protools_templates"] = [{"group": "bnz", "name": "M", "ptxt_path": "C:/a.ptxt"}]
    assert validate_structured_config(p_b) == []
    p_b["daw_processors"]["protools"]["protools_templates"] = [{"group": "bnz", "name": "M", "ptxt_path": 123}]
    assert any("protools_templates[0]" in e.key for e in validate_structured_config(p_b))


def test_protools_prefs_transfer_mode_disables_all_7_ptsl_params_and_dirty_tracking(qapp, monkeypatch):
    monkeypatch.setattr(_pt_mod, "PROTOOLS_PTSL_UI_ENABLED", True)
    cfg = build_defaults()
    preset = cfg["config_presets"]["Default"]
    tree, stack = QTreeWidget(), QStackedWidget()
    widgets_dict: dict[str, Any] = {}
    dlg = PreferencesDialog(cfg)
    try:
        daw_widgets = build_config_pages(tree, preset, widgets_dict, lambda _i, w, _k: stack.addWidget(w))
        pt_fields = dict(widgets_dict["daw_processors.protools"])
        combo = pt_fields["protools_transfer_backend"]
        assert isinstance(combo, QComboBox)
        assert combo.currentData() == "offline_ptx" and combo.currentText() == "Offline .ptx Writer"
        reset_btn = combo._param_row_widgets[2]
        assert "Offline .ptx Writer" in reset_btn.toolTip()
        for key in PTSL_ONLY_PARAM_KEYS:
            w = pt_fields[key]
            assert not w.isEnabled()
            assert all(not c.isEnabled() for c in getattr(w, "_param_row_widgets", ()))

        combo.setCurrentIndex(combo.findData("ptsl_hybrid"))
        assert combo.currentText() == "Live PTSL + .ptx Hybrid"
        assert all(pt_fields[k].isEnabled() for k in PTSL_ONLY_PARAM_KEYS)

        out = read_config_widgets(widgets_dict, daw_widgets)
        assert out["daw_processors"]["protools"]["protools_transfer_backend"] == "ptsl_hybrid"
        load_config_widgets(widgets_dict, preset, daw_widgets)
        assert combo.currentData() == "offline_ptx" and all(not pt_fields[k].isEnabled() for k in PTSL_ONLY_PARAM_KEYS)
        assert dlg._config_tree_dirty_keys() == set()
        dlg_pt = dict(dlg._cfg_widgets["daw_processors.protools"])
        dlg_combo = dlg_pt["protools_transfer_backend"]
        dlg_combo.setCurrentIndex(dlg_combo.findData("ptsl_hybrid"))
        assert "daw_processors.protools" in dlg._config_tree_dirty_keys()

        # Direct deep-link into Config Presets › Pro Tools (cold-start recovery jump)
        dlg_jump = PreferencesDialog(cfg, initial_preset_section="daw_processors.protools")
        try:
            assert dlg_jump._tabs.currentIndex() == dlg_jump._preset_tab_index
            assert dlg_jump._preset_tree.currentItem() is dlg_jump._preset_items["daw_processors.protools"]
        finally:
            _dispose(dlg_jump)
    finally:
        _dispose(tree, stack, dlg)


def test_protools_templates_widget_4_columns_browse_and_remove(qapp, monkeypatch):
    monkeypatch.setattr(platform, "system", lambda: "Windows")
    w = ProToolsTemplatesWidget()
    try:
        w.set_templates([
            {"group": "bnz", "name": "MixA", "ptxt_path": "D:/Templates/MixA.ptxt"},
            {"group": "Mixing", "name": "MixB", "fader_ceiling_db": 6.0},
        ])
        assert w._table.columnCount() == 4
        assert [w._table.horizontalHeaderItem(c).text() for c in range(4)] == [
            "Name", "Template Path", "Fader Ceiling (dB)", "Template Group",
        ]
        assert not w._table.horizontalHeader().highlightSections()
        assert w.get_templates() == [
            {"name": "MixA", "fader_ceiling_db": 12.0, "ptxt_path": "D:/Templates/MixA.ptxt", "group": "bnz"},
            {"name": "MixB", "fader_ceiling_db": 6.0, "group": "Mixing"},
        ]

        # Clearing inline QLineEdit reverts row 0 to group+name resolution while keeping fader ceiling
        row0_edit = w._table.cellWidget(0, 1).findChild(QLineEdit)
        assert row0_edit is not None
        row0_edit.setText("")
        assert w.get_templates()[0] == {"name": "MixA", "fader_ceiling_db": 12.0, "group": "bnz"}

        # Add + Browse auto-fills empty Name from .ptxt stem, then Remove deletes row
        w._on_add()
        row2_edit = w._table.cellWidget(2, 1).findChild(QLineEdit)
        assert row2_edit is not None
        monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: ("/studio/NewMix.ptxt", ""))
        w._browse_for_edit(row2_edit)
        assert w.get_templates()[2] == {
            "name": "NewMix", "fader_ceiling_db": 12.0, "ptxt_path": "/studio/NewMix.ptxt", "group": "",
        }
        w._table.setCurrentCell(2, 0)
        w._on_remove()
        assert len(w.get_templates()) == 2
    finally:
        _dispose(w)


def test_phase3_offline_ptx_ready_not_ready_stale_race_fetch_and_switch(qapp, tmp_path: Path, monkeypatch):
    ptxt = tmp_path / "MixTpl.ptxt"
    ptxt.write_bytes(_build_nested_folder_ptx(folder_has_input=True))
    proj_dir = tmp_path / "Projects"
    proj_dir.mkdir()
    shell = _FakeShell()
    state = WorkspaceState(None, config=_make_config(str(ptxt), str(proj_dir), "offline_ptx", add_dawproject=True))
    ctrl = SessionAssemblyController(
        state, shell,
        on_capture_session_state=lambda: {},
        on_enqueue_batch_item=lambda _i: False,
        on_is_prepare_running=lambda: False,
    )
    try:
        assert ctrl.page.daw_check_label.text() == "\u25cf Offline .ptx ready"
        assert not ctrl.page.offline_not_ready_banner.isVisibleTo(ctrl.page)
        assert "Clip + Fader \u00b7 Bus +12.0 dB" in ctrl.page.ptx_summary_label.text()
        assert "Pro Tools (Offline .ptx)" in ctrl.page.ptx_summary_label.toolTip()

        t1 = TrackContext("Kick.wav", str(tmp_path / "Kick.wav"), None, 48000, 1, 4800, "24", "PCM_24", 0.1)
        state.session = SessionContext(
            tracks=[t1], output_tracks=[t1], config={},
            transfer_manifest=[TransferEntry("Kick.wav", "Kick.wav", "Kick")],
            daw_state={state.active_daw_processor.id: {"folders": [{"id": "f1", "name": "KIK"}], "assignments": {"Kick.wav": "f1"}}},
        )
        ctrl.update_lifecycle_buttons()
        assert ctrl.page.transfer_action.isEnabled()

        # Stale check result from a DIFFERENT processor must not overwrite Offline Ready badge or pop a modal
        monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: (_ for _ in ()).throw(AssertionError("No modal")))
        monkeypatch.setattr(QMessageBox, "critical", lambda *a, **k: (_ for _ in ()).throw(AssertionError("No critical")))
        stale_proc = ProToolsDawProcessor(instance_index=99, instance_group="g", instance_name="Old")
        ctrl.check_worker = type("_W", (), {"_processor": stale_proc})()  # type: ignore[assignment]
        ctrl._on_daw_check_result(False, "PTSL unreachable")
        assert ctrl.page.daw_check_label.text() == "\u25cf Offline .ptx ready"

        # Offline fetch result updates concise status bar; failure suppresses QMessageBox.critical
        ctrl.fetch_worker = type("_F", (), {"_processor": state.active_daw_processor, "_session": state.session})()  # type: ignore[assignment]
        ctrl._on_daw_fetch_result(True, "Fetched", state.session)
        assert any("Offline .ptx Writer" in s and "MixTpl.ptxt" in s for s in shell.statuses)
        ctrl.fetch_worker = type("_F", (), {"_processor": state.active_daw_processor, "_session": state.session})()  # type: ignore[assignment]
        ctrl._on_daw_fetch_result(False, "Corrupt .ptxt", None)

        # Valid .ptxt + missing Project directory -> Not-Ready banner visible, Create disabled
        import zipfile
        valid_dp = tmp_path / "valid.dawproject"
        with zipfile.ZipFile(valid_dp, "w") as zf:
            zf.writestr(
                "project.xml",
                '<?xml version="1.0" encoding="UTF-8"?><Project version="1.0"><Structure>'
                '<Track id="t_m" name="Master" contentType="audio" loaded="true">'
                '<Channel id="c_m" role="master" audioChannels="2"/></Track></Structure></Project>',
            )
        state.config = _make_config(
            str(ptxt), str(tmp_path / "MissingDir"), "offline_ptx",
            add_dawproject=True, dawproject_path=str(valid_dp),
        )
        ctrl.refresh_from_config()
        assert ctrl.page.daw_check_label.text() == "\u25b2 Offline .ptx not ready"
        assert ctrl.page.offline_not_ready_banner.isVisibleTo(ctrl.page) and not ctrl.page.transfer_action.isEnabled()

        # Switch Offline Not-Ready -> ready DAWproject -> Offline Not-Ready hides & restores banner cleanly
        dp_idx = next(
            i for i in range(ctrl.page.daw_combo.count())
            if ctrl.page.daw_combo.itemText(i).startswith("DAWproject")
            and "Blank" not in ctrl.page.daw_combo.itemText(i)
        )
        ctrl.page.daw_combo.setCurrentIndex(dp_idx)
        assert not ctrl.page.offline_not_ready_banner.isVisibleTo(ctrl.page)
        ctrl.page.daw_combo.setCurrentIndex(0)
        assert ctrl.page.offline_not_ready_banner.isVisibleTo(ctrl.page)
    finally:
        ctrl.dispose()
        _dispose(ctrl.page)


def test_protools_config_params_order_and_choice_labels():
    keys = [p.key for p in ProToolsDawProcessor.config_params()]
    assert keys[:3] == ["protools_enabled", "protools_transfer_backend", "protools_project_dir"]
    spec = ProToolsDawProcessor.config_params()[1]
    assert spec.default == "offline_ptx"
    assert spec.choices == ["offline_ptx", "ptsl_hybrid"]
    assert spec.choice_labels == {
        "offline_ptx": "Offline .ptx Writer",
        "ptsl_hybrid": "Live PTSL + .ptx Hybrid",
    }


@pytest.mark.parametrize("os_name", ["Windows", "Darwin"])
def test_default_protools_templates_dir_windows_and_macos(tmp_path: Path, monkeypatch, os_name: str):
    home = tmp_path / "userhome"
    monkeypatch.setattr(platform, "system", lambda: os_name)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    assert default_protools_templates_dir() == home / "Documents" / "Pro Tools" / "Session Templates"


@pytest.mark.parametrize("os_name", ["Linux", "FreeBSD"])
def test_default_protools_templates_dir_other_os_is_none(tmp_path: Path, monkeypatch, os_name: str):
    monkeypatch.setattr(platform, "system", lambda: os_name)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    assert default_protools_templates_dir() is None


@pytest.mark.parametrize("os_name", ["Windows", "Darwin"])
def test_protools_templates_browse_starts_at_os_default_location(
    qapp, tmp_path: Path, monkeypatch, os_name: str
):
    home = tmp_path / "home"
    templates_dir = home / "Documents" / "Pro Tools" / "Session Templates"
    group_dir = templates_dir / "bnz"
    group_dir.mkdir(parents=True)
    monkeypatch.setattr(platform, "system", lambda: os_name)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))

    seen_starts: list[str] = []

    def _fake_open(_parent, _caption, start_dir, _filter):
        seen_starts.append(start_dir)
        return ("", "")

    monkeypatch.setattr(QFileDialog, "getOpenFileName", _fake_open)
    w = ProToolsTemplatesWidget()
    try:
        w.set_templates([
            {"group": "", "name": "EmptyGroup"},
            {"group": "bnz", "name": "WithGroup"},
            {"group": "MissingGroup", "name": "NoGroupDir"},
            {"group": "..", "name": "TraversalGroup"},
            {"group": "bnz", "name": "Explicit", "ptxt_path": "~/custom/Mix.ptxt"},
        ])
        for row in range(5):
            pe = w._table.cellWidget(row, 1).findChild(QLineEdit)
            assert pe is not None
            w._browse_for_edit(pe)
        assert seen_starts == [
            str(templates_dir),
            str(group_dir.resolve()),
            str(templates_dir),
            str(templates_dir),
            str(home / "custom" / "Mix.ptxt"),
        ]
    finally:
        _dispose(w)


def test_protools_templates_browse_fallback_when_default_missing_and_linux_empty(
    qapp, tmp_path: Path, monkeypatch
):
    home = tmp_path / "home"
    docs_dir = home / "Documents"
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))

    seen_starts: list[str] = []
    monkeypatch.setattr(
        QFileDialog,
        "getOpenFileName",
        lambda _p, _c, start_dir, _f: (seen_starts.append(start_dir) or "", ""),
    )
    w = ProToolsTemplatesWidget()
    try:
        # Windows/macOS: walks up missing Session Templates -> Pro Tools -> Documents -> ""
        monkeypatch.setattr(platform, "system", lambda: "Windows")
        w.set_templates([{"group": "bnz", "name": "MixA"}])
        pe0 = w._table.cellWidget(0, 1).findChild(QLineEdit)
        assert pe0 is not None
        w._browse_for_edit(pe0)
        assert seen_starts[-1] == ""

        docs_dir.mkdir(parents=True)
        w._browse_for_edit(pe0)
        assert seen_starts[-1] == str(docs_dir)

        pt_dir = docs_dir / "Pro Tools"
        pt_dir.mkdir()
        w._browse_for_edit(pe0)
        assert seen_starts[-1] == str(pt_dir)

        # Non-Windows/macOS (Linux/FreeBSD): no default even if the folder exists on disk,
        # while an explicit row path still takes precedence.
        (pt_dir / "Session Templates").mkdir(parents=True)
        for os_name in ("Linux", "FreeBSD"):
            monkeypatch.setattr(platform, "system", lambda o=os_name: o)
            w._browse_for_edit(pe0)
            assert seen_starts[-1] == ""

        w.set_templates([{"group": "Linux", "name": "MixL", "ptxt_path": "/opt/tpl/MixL.ptxt"}])
        pe_linux = w._table.cellWidget(0, 1).findChild(QLineEdit)
        assert pe_linux is not None
        w._browse_for_edit(pe_linux)
        assert seen_starts[-1] == str(Path("/opt/tpl/MixL.ptxt"))
    finally:
        _dispose(w)


def test_protools_templates_group_column_stays_editable_with_explicit_path(qapp, monkeypatch):
    monkeypatch.setattr(platform, "system", lambda: "Windows")
    w = ProToolsTemplatesWidget()
    try:
        w.set_templates([
            {"group": "bnz", "name": "MixA", "ptxt_path": "D:/Templates/MixA.ptxt", "fader_ceiling_db": 9.0},
            {"group": "Mixing", "name": "MixB"},
        ])
        # Col 3 (Template Group) MUST remain inline-editable both with and without an explicit .ptxt path
        g0 = w._table.item(0, 3)
        g1 = w._table.item(1, 3)
        assert bool(g0.flags() & Qt.ItemFlag.ItemIsEditable)
        assert bool(g1.flags() & Qt.ItemFlag.ItemIsEditable)
        assert g0.text() == "bnz" and g1.text() == "Mixing"

        # Editing Template Group inline while .ptxt path is set updates get_templates() cleanly
        g0.setText("RockMix")
        assert w.get_templates()[0] == {
            "name": "MixA", "fader_ceiling_db": 9.0, "ptxt_path": "D:/Templates/MixA.ptxt", "group": "RockMix",
        }

        # Adjusting Fader Ceiling spinbox updates get_templates() cleanly
        spin = w._table.cellWidget(0, 2).findChild(QDoubleSpinBox)
        assert isinstance(spin, QDoubleSpinBox)
        spin.setValue(6.0)
        assert w.get_templates()[0]["fader_ceiling_db"] == 6.0

        # Adding an empty row and picking a file via Browse keeps Template Group editable
        w._on_add()
        pe2 = w._table.cellWidget(2, 1).findChild(QLineEdit)
        assert pe2 is not None
        monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: ("/studio/NewMix.ptxt", ""))
        w._browse_for_edit(pe2)
        g2 = w._table.item(2, 3)
        assert bool(g2.flags() & Qt.ItemFlag.ItemIsEditable)
        g2.setText("Vocals")
        assert w.get_templates()[2] == {
            "name": "NewMix", "fader_ceiling_db": 12.0, "ptxt_path": "/studio/NewMix.ptxt", "group": "Vocals",
        }
    finally:
        _dispose(w)
