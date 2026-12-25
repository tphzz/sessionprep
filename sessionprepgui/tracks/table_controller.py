"""Phase 2 track table & Phase 3 setup table controller."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, Any

from PySide6.QtCore import QObject, QSignalBlocker, Qt, Signal, Slot
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QHeaderView,
    QMenu,
    QToolButton,
    QWidget,
)

from sessionpreplib.audio_utils import NOISE_FLOOR_PEAK_DB
from sessionpreplib.daw_processor import is_repaired_transfer_track
from sessionpreplib.models import GAIN_STAGING_OFF
from sessionpreplib.processors.peak_capped_rms import update_post_gain_metrics
from sessionpreplib.utils import protools_sort_key

from ..change_marker import change_marker_icon
from ..daw.capabilities import coerce_gui_daw_config, signal_flow_mode_mismatch_reason
from ..detail.repair_options import REPAIR_NAMES, REPAIR_SHORT_LABELS, track_repair_options
from ..helpers import track_analysis_label, track_analysis_tooltip
from ..shell import MainWindowShell
from ..state import WorkspaceState
from ..theme import (
    COLORS,
    FILE_COLOR_ERROR,
    FILE_COLOR_OK,
    FILE_COLOR_SILENT,
    FILE_COLOR_RMS_TARGET,
    FILE_COLOR_PEAK_CAPPED,
)
from ..widgets import BatchComboBox, BatchToolButton, TableCellDoubleSpinBox
from . import group_utils
from .table_layout import TRACK_TABLE_RIGHT_MIN_WIDTH, apply_track_table_layout
from .table_widgets import AnalysisCellLabel, TrackCol, _PAGE_TABS, _SortableItem, _make_analysis_cell

if TYPE_CHECKING:
    from PySide6.QtWidgets import QSplitter, QStackedWidget, QTabWidget
    from .table_widgets import _DraggableTrackTable, _SetupDragTable

_ANCHOR_LABELS = ["Default", "Max", "P99", "P95", "P90", "P85"]


@dataclass(frozen=True, slots=True)
class _SetupRowContext:
    out_map: dict[str, Any]
    assignments: dict[str, str]
    group_color_map: dict[str, str]
    group_color_rank: dict[str, int]
    group_link_map: dict[str, bool]
    pt_gain_mode: str
    leaf_shift_db: float
    fader_ceiling_db: float
_ANCHOR_TO_OVERRIDE: dict[str, str | None] = {
    "Default": None,
    "Max": "max",
    "P99": "p99",
    "P95": "p95",
    "P90": "p90",
    "P85": "p85",
}
_OVERRIDE_TO_LABEL: dict[str | None, str] = {v: k for k, v in _ANCHOR_TO_OVERRIDE.items()}


_MODE_CHOICES: tuple[tuple[str, str | None], ...] = (
    ("Auto", None),
    ("Peak", "Peak"),
    ("RMS", "RMS"),
    ("Skip", "Skip"),
)


def _mode_display_info(track: Any, pr: Any) -> tuple[str, str | None, str, str]:
    """Return ``(display_label, override, color_hex, tooltip)`` for the Gain Mode cell."""
    override = getattr(track, "classification_override", None)
    if override not in {"Peak", "RMS", "Skip"}:
        override = None
    data = pr.data if pr and isinstance(pr.data, dict) else {}
    if data.get("gain_staging_off"):
        return (
            "Off",
            override,
            COLORS["dim"],
            "Gain staging is Off in Phase 1 (Track Layout). "
            "Switch to Preserve Mix or Unity to adjust Gain Mode.",
        )
    cls = pr.classification if pr else "Unknown"
    gov = data.get("governing") or ("Peak" if "Peak" in cls else "RMS")
    grp_limited = bool(data.get("group_limited"))
    grp_track = data.get("group_governing_track")
    grp_constraint = data.get("group_governing_constraint") or gov

    if override == "Skip" or (override is None and cls == "Skip"):
        return ("Skip", "Skip", FILE_COLOR_SILENT.name(),
                "Manual override: Skip (select Auto to restore Peak-Capped RMS)" if override else "")
    if cls == "Noise Floor":
        return ("Noise Floor", override, COLORS["attention"],
                f"Held at 0.0 dB (peak <= {NOISE_FLOOR_PEAK_DB:.1f} dBFS noise floor)")
    if override is None and cls == "Error":
        return ("Error", None, FILE_COLOR_ERROR.name(), pr.error or "Normalization error")

    if override is None:
        if grp_limited:
            label = "Auto (Grp)"
            color = FILE_COLOR_PEAK_CAPPED.name() if grp_constraint == "Peak" else FILE_COLOR_RMS_TARGET.name()
        else:
            label = f"Auto ({gov})"
            color = FILE_COLOR_PEAK_CAPPED.name() if gov == "Peak" else FILE_COLOR_RMS_TARGET.name()
    else:
        label = f"{override} (Grp)" if grp_limited else override
        color = FILE_COLOR_PEAK_CAPPED.name() if override == "Peak" else FILE_COLOR_RMS_TARGET.name()

    tips: list[str] = []
    if grp_limited and grp_track:
        tips.append(f"Group gain limited by {grp_track} ({str(grp_constraint).lower()})")
    if override is not None:
        tips.append(f"Manual override: {override} (select Auto to restore Peak-Capped RMS)")
    elif data.get("forced_by_pattern"):
        tips.append("Matched by force_peak pattern")
    if data.get("boost_clamped"):
        tips.append("Auto gain clamped to max boost ceiling")
    return label, override, color, "\n".join(tips)


class TrackTableController(QObject):
    """Owns Phase 2 track table & Phase 3 setup table population, cell widgets, and batch edits."""

    track_selected = Signal(object)                    # TrackContext
    tracks_selection_changed = Signal(list)            # list[TrackContext]
    file_report_refresh_requested = Signal(object)     # TrackContext | None
    waveform_issues_refresh_requested = Signal()
    track_repairs_requested = Signal(object)           # TrackContext
    track_repairs_toggled = Signal(list, str, bool)    # (tracks, repair_key, checked)
    linked_group_levels_requested = Signal()
    setup_column_modes_requested = Signal()
    setup_splitter_fit_requested = Signal()
    setup_table_populating_changed = Signal(bool)
    setup_table_populated = Signal()
    prepare_stale_requested = Signal()
    repair_plan_requested = Signal(object, bool)       # (tracks, refresh_anchors)
    analyze_enabled_requested = Signal(bool)

    def __init__(
        self,
        state: WorkspaceState,
        shell: MainWindowShell,
        *,
        track_table: _DraggableTrackTable,
        setup_table: _SetupDragTable | None = None,
        main_splitter: QSplitter | None = None,
        right_stack: QStackedWidget | None = None,
        detail_tabs: QTabWidget | None = None,
        on_create_group_combo: Callable[[int, Any], None] | None = None,
        on_is_analysis_running: Callable[[], bool] | None = None,
        on_is_repair_running: Callable[[], bool] | None = None,
        on_get_dawproject_topology: Callable[[], Any] | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._state = state
        self._shell = shell
        self._track_table = track_table
        self._setup_table = setup_table
        self._main_splitter = main_splitter
        self._right_stack = right_stack
        self._detail_tabs = detail_tabs
        self._on_create_group_combo = on_create_group_combo
        self._on_is_analysis_running = on_is_analysis_running
        self._on_is_repair_running = on_is_repair_running
        self._on_get_dawproject_topology = on_get_dawproject_topology
        self._on_is_signal_flow_stale: Callable[[], bool] | None = None

        self.batch_filenames: set[str] = set()

    def bind_setup_table(
        self,
        table: _SetupDragTable,
        *,
        on_is_signal_flow_stale: Callable[[], bool] | None = None,
    ) -> None:
        """Attach Phase 3's setup table after lazy Phase 3 materialization."""
        self._setup_table = table
        self._on_is_signal_flow_stale = on_is_signal_flow_stale

    def _is_signal_flow_stale(self) -> bool:
        return bool(self._on_is_signal_flow_stale()) if self._on_is_signal_flow_stale is not None else False

    # ── Track selection & row lookup ─────────────────────────────────────

    @Slot(int, int)
    def on_row_clicked(self, row: int, _column: int) -> None:
        self.select_row(row)

    @Slot(int, int, int, int)
    def on_current_cell_changed(self, row: int, _col: int, prev_row: int, prev_col: int) -> None:
        tabs = self._detail_tabs
        if tabs is not None and tabs.currentWidget() is not tabs.widget(tabs.currentIndex()):
            table = self._track_table
            if 0 <= prev_row < table.rowCount() and 0 <= prev_col < table.columnCount():
                with QSignalBlocker(table):
                    table.setCurrentCell(prev_row, prev_col)
            return
        self.select_row(row)

    def select_row(self, row: int) -> None:
        session = self._state.session
        if not session or row < 0:
            return
        fname_item = self._track_table.item(row, TrackCol.FILE)
        if not fname_item:
            return
        track = next((t for t in session.tracks if t.filename == fname_item.text()), None)
        if track:
            self.track_selected.emit(track)

    @Slot()
    def on_selection_changed(self) -> None:
        session = self._state.session
        if not session:
            return
        sel_model = self._track_table.selectionModel()
        if sel_model is None:
            return
        track_map = {t.filename: t for t in session.tracks}
        selected: list[Any] = []
        seen: set[str] = set()
        for idx in sorted(sel_model.selectedRows(), key=lambda i: i.row()):
            item = self._track_table.item(idx.row(), TrackCol.FILE)
            if item is None:
                continue
            fname = item.text()
            if fname in seen:
                continue
            trk = track_map.get(fname)
            if trk is not None:
                seen.add(fname)
                selected.append(trk)
        self.sync_analysis_selection_capsules()
        self.tracks_selection_changed.emit(selected)

    def sync_analysis_selection_capsules(self) -> None:
        """Apply the high-contrast dark capsule to Analysis cells on selected rows."""
        sel_model = self._track_table.selectionModel()
        selected_rows = {idx.row() for idx in sel_model.selectedRows()} if sel_model is not None else set()
        for row in range(self._track_table.rowCount()):
            w = self._track_table.cellWidget(row, TrackCol.ANALYSIS)
            if isinstance(w, AnalysisCellLabel):
                w.set_selected(row in selected_rows)

    def set_analysis_cell(self, row: int, track: Any, detectors: Any = None) -> None:
        session = self._state.session
        triage_map = session.detection_triage if session is not None else None
        config = session.config if session is not None else None
        prev_item = self._track_table.item(row, TrackCol.ANALYSIS)
        prev_bg = prev_item.background() if prev_item is not None else None
        _plain, html, _color, sort_key = track_analysis_label(
            track, detectors, triage_map, config=config
        )
        tooltip = track_analysis_tooltip(track, detectors, triage_map, config=config)
        lbl, item = _make_analysis_cell(html, sort_key, tooltip)
        if prev_bg is not None and prev_bg.style() != Qt.BrushStyle.NoBrush:
            item.setBackground(prev_bg)
            c = prev_bg.color()
            lbl.setProperty("_base_ss", lbl.styleSheet())
            trimmed = lbl.styleSheet().rstrip().rstrip("}").rstrip()
            lbl.setStyleSheet(f"{trimmed} background-color: rgb({c.red()}, {c.green()}, {c.blue()}); }}")
        self._track_table.setItem(row, TrackCol.ANALYSIS, item)
        self._track_table.setCellWidget(row, TrackCol.ANALYSIS, lbl)
        sel_model = self._track_table.selectionModel()
        if sel_model is not None:
            lbl.set_selected(any(idx.row() == row for idx in sel_model.selectedRows()), force=True)

    def find_table_row(self, filename: str) -> int:
        for row in range(self._track_table.rowCount()):
            item = self._track_table.item(row, TrackCol.FILE)
            if item and item.text() == filename:
                return row
        return -1

    # ── Phase 2 table population ─────────────────────────────────────────

    def rebuild_track_table_rows(self, tracks: list[Any]) -> None:
        """Reset row skeleton for *tracks* before populating per-row widgets."""
        self._track_table.setSortingEnabled(False)
        self._track_table.setRowCount(len(tracks))
        for row, track in enumerate(tracks):
            item = _SortableItem(track.filename, protools_sort_key(track.filename))
            item.setForeground(FILE_COLOR_OK if track.status == "OK" else FILE_COLOR_ERROR)
            self._track_table.setItem(row, TrackCol.FILE, item)
            for col in range(1, self._track_table.columnCount()):
                cell = _SortableItem("", "")
                cell.setForeground(QColor(COLORS["dim"]))
                self._track_table.setItem(row, col, cell)
        self._track_table.setSortingEnabled(True)

    def populate_table(self, session: Any) -> None:
        """Update the Phase 2 track table with analysis results."""
        self._track_table.setSortingEnabled(False)
        track_map = {t.filename: t for t in session.tracks}
        dets = session.detectors if hasattr(session, "detectors") else None
        for row in range(self._track_table.rowCount()):
            for col in (
                TrackCol.CLASSIFICATION,
                TrackCol.GAIN,
                TrackCol.ANCHOR,
                TrackCol.GROUP,
                TrackCol.PROCESSING,
            ):
                self._track_table.removeCellWidget(row, col)
            fname_item = self._track_table.item(row, TrackCol.FILE)
            track = track_map.get(fname_item.text()) if fname_item else None
            if track is not None:
                self.populate_track_row(row, track, dets)
        self._track_table.setSortingEnabled(True)
        self.sync_analysis_selection_capsules()
        self.auto_fit_track_table()

    def populate_track_row(self, row: int, track: Any, detectors: Any) -> None:
        ch_item = _SortableItem(str(track.channels), track.channels)
        ch_item.setForeground(QColor(COLORS["metadata"]))
        self._track_table.setItem(row, TrackCol.CHANNELS, ch_item)

        self.set_analysis_cell(row, track, detectors)

        pr = track.processor_results.get("bimodal_normalize") if track.processor_results else None
        if track.status != "OK":
            self._set_static_cls_gain(row, "Error", "error", FILE_COLOR_ERROR, "", 0.0)
        elif pr and pr.classification == "Silent":
            self._set_static_cls_gain(row, "Silent", "silent", FILE_COLOR_SILENT, "0.0 dB", 0.0)
        elif pr:
            self._install_classification_and_gain_widgets(row, track, pr)
            self.create_anchor_combo(row, track)
        else:
            gain = track.manual_gain_db
            self._track_table.setItem(row, TrackCol.CLASSIFICATION, _SortableItem("", "zzz"))
            self._track_table.setItem(
                row,
                TrackCol.GAIN,
                _SortableItem(f"{gain:+.1f} dB" if gain is not None else "", gain or 0.0),
            )

        if track.status == "OK":
            if self._on_create_group_combo is not None:
                self._on_create_group_combo(row, track)
            self.create_processing_button(row, track)
            group_utils.apply_row_group_color(self._track_table, self._state, row, track.group)

    def _set_static_cls_gain(
        self, row: int, cls_text: str, cls_sort: str, cls_color: QColor, gain_text: str, gain_val: float
    ) -> None:
        cls_item = _SortableItem(cls_text, cls_sort)
        cls_item.setForeground(cls_color)
        self._track_table.setItem(row, TrackCol.CLASSIFICATION, cls_item)
        gain_item = _SortableItem(gain_text, gain_val)
        gain_item.setForeground(QColor(COLORS["metadata"]))
        self._track_table.setItem(row, TrackCol.GAIN, gain_item)

    def _gain_staging_is_off(self) -> bool:
        session = self._state.session
        if session is not None:
            return session.effective_gain_staging_mode() == GAIN_STAGING_OFF
        return self._state.gain_staging_mode == GAIN_STAGING_OFF

    def _install_classification_and_gain_widgets(self, row: int, track: Any, pr: Any) -> None:
        label, override, _color, _tip = _mode_display_info(track, pr)
        self._track_table.setItem(row, TrackCol.CLASSIFICATION, _SortableItem(label, label.lower()))
        self.replace_classification_combo(row, track, pr)

        gs_off = self._gain_staging_is_off()
        gain_db = 0.0 if gs_off else pr.gain_db
        self._track_table.setItem(row, TrackCol.GAIN, _SortableItem(f"{gain_db:+.1f}", gain_db))
        spin = TableCellDoubleSpinBox()
        spin.setRange(-60.0, 60.0)
        spin.setSingleStep(0.1)
        spin.setDecimals(1)
        spin.setSuffix(" dB")
        spin.blockSignals(True)
        spin.setValue(gain_db)
        spin.blockSignals(False)
        spin.setProperty("track_filename", track.filename)
        spin.setEnabled(not gs_off and override != "Skip" and pr.classification != "Skip")
        spin.valueChanged.connect(lambda value, s=spin: self.on_gain_changed(value, s))
        self._track_table.setCellWidget(row, TrackCol.GAIN, spin)

    # ── Phase 3 setup table population ───────────────────────────────────

    def _resolve_clip_trim_daw_context(
        self,
        dp_state: dict[str, Any],
        prefix: str,
        raw_method: Any,
        ceiling: float,
    ) -> tuple[str, float, float]:
        from sessionpreplib.signal_flow import resolve_effective_gain_mode

        flat = coerce_gui_daw_config(self._state.flat_config())
        gs_mode = self._state.gain_staging_mode
        mode = resolve_effective_gain_mode(raw_method, gain_staging_mode=gs_mode)
        stage_buses = gs_mode != GAIN_STAGING_OFF and bool(flat.get(f"{prefix}_stage_bus_faders", True))
        can_shift = stage_buses and (
            mode == "clip_gain_and_fader"
            or (bool(flat.get(f"{prefix}_apply_trim_gain", True)) and mode == "trim_and_fader")
        )
        shift = (
            self._read_leaf_shift_db(
                dp_state,
                gain_staging_mode=gs_mode,
                gain_mode=mode,
                stage_bus_faders=stage_buses,
                is_stale=self._is_signal_flow_stale(),
            )
            if can_shift else 0.0
        )
        return mode, shift, ceiling

    def _resolve_dawproject_staging_context(
        self,
        dp_state: dict[str, Any],
        flat: dict[str, Any],
        ceiling: float,
    ) -> tuple[str, float, float]:
        from sessionpreplib.signal_flow import TRACK_GAIN_METHOD_TRIM, resolve_effective_gain_mode

        gs_mode = self._state.gain_staging_mode
        raw_method = flat.get("dawproject_track_gain_method")
        if raw_method is None:
            raw_method = flat.get("dawproject_gain_mode")
        mode = resolve_effective_gain_mode(
            raw_method, gain_staging_mode=gs_mode, default_method=TRACK_GAIN_METHOD_TRIM,
        )
        topo = self._on_get_dawproject_topology() if self._on_get_dawproject_topology is not None else None
        has_cal = bool(getattr(topo, "has_calibrated_donor", False))
        stage_buses = gs_mode != GAIN_STAGING_OFF and bool(flat.get("dawproject_stage_bus_faders", True))
        can_shift = stage_buses and (
            mode == "clip_gain_and_fader"
            or (bool(flat.get("dawproject_apply_trim_gain", True)) and has_cal and mode == "trim_and_fader")
        )
        shift = (
            self._read_leaf_shift_db(
                dp_state,
                gain_staging_mode=gs_mode,
                gain_mode=mode,
                stage_bus_faders=stage_buses,
                is_stale=self._is_signal_flow_stale(),
            )
            if can_shift else 0.0
        )
        return mode, shift, ceiling

    def _resolve_setup_staging_context(
        self, dp_state: dict[str, Any],
    ) -> tuple[str, float, float]:
        from sessionpreplib.daw_processors.ardour import ArdourDawProcessor
        from sessionpreplib.daw_processors.cubase import CubaseDawProcessor
        from sessionpreplib.daw_processors.dawproject import DawProjectDawProcessor
        from sessionpreplib.daw_processors.logic import LogicDawProcessor
        from sessionpreplib.daw_processors.protools import ProToolsDawProcessor
        from sessionpreplib.daw_processors.reaper import ReaperDawProcessor
        from sessionpreplib.daw_processors.studiopro import StudioProDawProcessor
        from sessionpreplib.signal_flow import TRACK_GAIN_METHOD_CLIP, resolve_effective_gain_mode

        active_dp = self._state.active_daw_processor
        gs_mode = self._state.gain_staging_mode
        if not isinstance(
            active_dp,
            (
                ProToolsDawProcessor,
                LogicDawProcessor,
                ReaperDawProcessor,
                StudioProDawProcessor,
                CubaseDawProcessor,
                ArdourDawProcessor,
                DawProjectDawProcessor,
            ),
        ):
            return resolve_effective_gain_mode(TRACK_GAIN_METHOD_CLIP, gain_staging_mode=gs_mode), 0.0, 12.0
        flat = coerce_gui_daw_config(self._state.flat_config())
        if isinstance(active_dp, ProToolsDawProcessor):
            mode = resolve_effective_gain_mode(TRACK_GAIN_METHOD_CLIP, gain_staging_mode=gs_mode)
            stage_buses = gs_mode != GAIN_STAGING_OFF and bool(flat.get("protools_stage_bus_faders", True))
            can_shift = stage_buses and mode == "clip_gain_and_fader"
            shift = (
                self._read_leaf_shift_db(
                    dp_state,
                    gain_staging_mode=gs_mode,
                    gain_mode=mode,
                    stage_bus_faders=stage_buses,
                    is_stale=self._is_signal_flow_stale(),
                )
                if can_shift else 0.0
            )
            return mode, shift, float(active_dp.fader_ceiling_db)
        for cls, prefix in (
            (LogicDawProcessor, "logic"),
            (ReaperDawProcessor, "reaper"),
            (StudioProDawProcessor, "studiopro"),
            (CubaseDawProcessor, "cubase"),
            (ArdourDawProcessor, "ardour"),
        ):
            if isinstance(active_dp, cls):
                raw_method = flat.get(f"{prefix}_track_gain_method")
                if raw_method is None:
                    raw_method = flat.get(f"{prefix}_gain_mode")
                return self._resolve_clip_trim_daw_context(
                    dp_state, prefix, raw_method, float(active_dp.fader_ceiling_db)
                )
        return self._resolve_dawproject_staging_context(dp_state, flat, float(active_dp.fader_ceiling_db))

    @Slot()
    def populate_setup_table(self) -> None:
        """Refresh the Session Setup track table from the transfer manifest."""
        session = self._state.session
        table = self._setup_table
        if not session or table is None:
            return
        self.setup_table_populating_changed.emit(True)
        table.setSortingEnabled(False)
        try:
            table.setRowCount(0)
            manifest = session.transfer_manifest
            if not manifest:
                return

            out_map = {t.filename: t for t in session.output_tracks}
            table.setRowCount(len(manifest))
            gcm = group_utils.group_color_map(self._state)
            gcm_rank = group_utils.group_rank_map(self._state)
            glm = group_utils.gain_linked_map(self._state)

            dp_state = (
                session.daw_state.get(self._state.active_daw_processor.id, {})
                if session.daw_state and self._state.active_daw_processor
                else {}
            )
            assignments: dict[str, str] = dp_state.get("assignments", {})
            pt_gain_mode, leaf_shift_db, fader_ceiling_db = self._resolve_setup_staging_context(dp_state)

            setup_ctx = _SetupRowContext(
                out_map=out_map,
                assignments=assignments,
                group_color_map=gcm,
                group_color_rank=gcm_rank,
                group_link_map=glm,
                pt_gain_mode=pt_gain_mode,
                leaf_shift_db=leaf_shift_db,
                fader_ceiling_db=fader_ceiling_db,
            )
            for row, entry in enumerate(manifest):
                self._populate_setup_row(row, entry, setup_ctx)
        finally:
            table.setSortingEnabled(True)
            self.setup_table_populating_changed.emit(False)

        if not manifest:
            self.setup_table_populated.emit()
            return
        self.setup_table_populated.emit()
        sh = table.horizontalHeader()
        for col in range(table.columnCount()):
            if not table.isColumnHidden(col):
                sh.setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
        table.resizeColumnsToContents()
        self.setup_column_modes_requested.emit()
        self.setup_splitter_fit_requested.emit()

    @staticmethod
    def _read_leaf_shift_db(
        dp_state: dict[str, Any],
        *,
        gain_staging_mode: str = "",
        gain_mode: str = "",
        stage_bus_faders: bool = True,
        is_stale: bool = False,
    ) -> float:
        if is_stale:
            return 0.0
        sf = dp_state.get("signal_flow")
        if not isinstance(sf, dict):
            return 0.0
        if gain_staging_mode and signal_flow_mode_mismatch_reason(
            sf,
            gain_staging_mode=gain_staging_mode,
            gain_mode=gain_mode,
            stage_bus_faders=stage_bus_faders,
        ) is not None:
            return 0.0
        raw_sh = sf.get("leaf_fader_shift_db", 0.0)
        try:
            sh_f = float(raw_sh) if raw_sh is not None and not isinstance(raw_sh, bool) else 0.0
        except (TypeError, ValueError):
            sh_f = 0.0
        return sh_f if math.isfinite(sh_f) else 0.0

    def _live_repair_labels(self, session: Any, track: Any) -> list[str]:
        ids: list[str] = list(track.repair_recipe.applied_ids())
        by_name = {t.filename: t for t in session.tracks}
        src = by_name.get(track.filename)
        if src is not None:
            for k in src.repair_recipe.applied_ids():
                if k not in ids:
                    ids.append(k)
        for entry in (getattr(getattr(session, "topology", None), "entries", None) or ()):
            if entry.output_filename == track.filename:
                for s in entry.sources:
                    st = by_name.get(s.input_filename)
                    if st is not None:
                        for k in st.repair_recipe.applied_ids():
                            if k not in ids:
                                ids.append(k)
        if not ids:
            ids = [k for k in (track.applied_processors or ()) if k in REPAIR_NAMES]
        return [REPAIR_NAMES[k] for k in ids if k in REPAIR_NAMES]

    def _make_setup_file_item(self, entry: Any, track: Any) -> _SortableItem:
        session = self._state.session
        is_repaired = bool(track is not None and session is not None and is_repaired_transfer_track(session, track))
        file_display = f"{entry.output_filename}  [R]" if is_repaired else entry.output_filename
        fname_item = _SortableItem(file_display, protools_sort_key(entry.output_filename))
        fname_item.setForeground(FILE_COLOR_OK)
        fname_item.setFlags(fname_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
        fname_item.setData(Qt.ItemDataRole.UserRole, entry.entry_id)
        if is_repaired and track is not None and session is not None:
            names = self._live_repair_labels(session, track)
            detail = ", ".join(names) if names else "Corrective repairs"
            gs_note = (
                "Gain Staging is Off (0.0 dB pre-insert & faders)."
                if self._state.gain_staging_mode == GAIN_STAGING_OFF
                else "Peak-Capped RMS gain staging is applied non-destructively."
            )
            if session.prepare_state != "ready":
                fname_item.setToolTip(
                    f"Pending Prepare \u2014 run Phase 2 Prepare to render unity-gain repaired WAV ({detail}).\n{gs_note}"
                )
            else:
                fname_item.setToolTip(f"Auto-routed unity-gain repaired WAV ({detail}).\n{gs_note}")
        return fname_item

    def _populate_setup_row(
        self,
        row: int,
        entry: Any,
        ctx: _SetupRowContext,
    ) -> None:
        out_map, assignments = ctx.out_map, ctx.assignments
        gcm, gcm_rank, glm = ctx.group_color_map, ctx.group_color_rank, ctx.group_link_map
        pt_gain_mode, leaf_shift_db, fader_ceiling_db = ctx.pt_gain_mode, ctx.leaf_shift_db, ctx.fader_ceiling_db
        table = self._setup_table
        assert table is not None
        track = out_map.get(entry.output_filename)
        pr = next(iter(track.processor_results.values()), None) if track and track.processor_results else None

        tn_item = _SortableItem(entry.daw_track_name, protools_sort_key(entry.daw_track_name))
        tn_item.setForeground(QColor(COLORS["text"]))
        tn_item.setFlags(tn_item.flags() | Qt.ItemFlag.ItemIsEditable)
        tn_item.setData(Qt.ItemDataRole.UserRole, entry.entry_id)
        table.setItem(row, 0, tn_item)

        assigned = entry.entry_id in assignments
        chk_item = _SortableItem("✓" if assigned else "", int(not assigned))
        chk_item.setFlags(chk_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
        if assigned:
            chk_item.setForeground(QColor(COLORS["clean"]))
        table.setItem(row, 1, chk_item)

        table.setItem(row, 2, self._make_setup_file_item(entry, track))

        channels = track.channels if track else 0
        ch_item = _SortableItem(str(channels), channels)
        ch_item.setFlags(ch_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
        ch_item.setForeground(QColor(COLORS["metadata"]))
        table.setItem(row, 3, ch_item)

        clip_text, clip_val, fader_text, fader_val = self._setup_gain_display(track, pr, pt_gain_mode)
        shifted_row = assigned and abs(leaf_shift_db) >= 0.05
        if shifted_row:
            fader_val = round(max(-144.0, min(fader_ceiling_db, fader_val + leaf_shift_db)), 1)
            fader_text = self._fmt_signed_db(fader_val)
        cg_item = _SortableItem(clip_text, clip_val)
        cg_item.setFlags(cg_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
        cg_muted = "(baked)" in clip_text or (self._state.gain_staging_mode == GAIN_STAGING_OFF and abs(clip_val) < 0.05)
        cg_item.setForeground(QColor(COLORS["metadata"] if cg_muted else COLORS["text"]))
        table.setItem(row, 4, cg_item)

        fg_item = self._make_setup_fader_item(
            fader_text, fader_val, pt_gain_mode=pt_gain_mode, shifted_row=shifted_row, leaf_shift_db=leaf_shift_db,
        )
        table.setItem(row, 5, fg_item)

        grp = entry.group
        grp_label = group_utils.group_display_name(self._state, grp, glm) if grp else ""
        grp_rank = gcm_rank.get(grp, len(gcm_rank)) if grp else len(gcm_rank)
        grp_item = _SortableItem(grp_label, grp_rank)
        grp_item.setFlags(grp_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
        grp_item.setForeground(QColor(COLORS["text"]))
        table.setItem(row, 6, grp_item)

        if table.columnCount() > 7:
            strip_item = _SortableItem("", (3, 0, entry.daw_track_name))
            strip_item.setFlags(strip_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            strip_item.setForeground(QColor(COLORS["dim"]))
            table.setItem(row, 7, strip_item)

        group_utils.apply_row_group_color(table, self._state, row, grp, gcm)

    def _make_setup_fader_item(
        self,
        fader_text: str,
        fader_val: float,
        *,
        pt_gain_mode: str,
        shifted_row: bool,
        leaf_shift_db: float,
    ) -> _SortableItem:
        fg_item = _SortableItem(fader_text, fader_val)
        fg_item.setFlags(fg_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
        is_unity_fader = (not self._state.preserve_incoming_balance) or pt_gain_mode in (
            "clip_gain_unity", "trim_unity", "none",
        )
        fg_color = (
            COLORS["information"] if shifted_row
            else COLORS["metadata"] if (is_unity_fader and abs(fader_val) < 0.05)
            else COLORS["text"]
        )
        fg_item.setForeground(QColor(fg_color))
        if shifted_row:
            from ..daw.capabilities import capabilities_for_processor

            bus_word = capabilities_for_processor(self._state.active_daw_processor).bus_plural
            fg_item.setToolTip(
                f"Includes {leaf_shift_db:+.1f} dB global leaf headroom shift so downstream {bus_word} converge."
            )
        return fg_item

    @staticmethod
    def _fmt_signed_db(val: float) -> str:
        return "0.0 dB" if abs(val) < 0.05 else f"{val:+.1f} dB"

    def _format_plan_display(
        self, staging: Any, gain_mode: str, *, clip_modes: tuple[str, ...],
    ) -> tuple[str, float, str, float]:
        pre_gain = staging.clip_gain_db if gain_mode in clip_modes else staging.trim_gain_db
        if abs(staging.baked_gain_db) >= 0.05 and abs(pre_gain) < 0.05:
            pre_text = "0.0 dB (baked)"
        else:
            pre_text = self._fmt_signed_db(pre_gain)
        return pre_text, pre_gain, self._fmt_signed_db(staging.fader_db), staging.fader_db

    def _fallback_gain_display(
        self, clip_gain: float, fader_gain: float, gain_mode: str, *, apply_trim: bool,
    ) -> tuple[str, float, str, float]:
        if gain_mode in ("none", "fader_only"):
            return "0.0 dB", 0.0, "0.0 dB", 0.0
        if gain_mode in ("trim_and_fader", "trim_unity") and not apply_trim:
            return "0.0 dB", 0.0, "0.0 dB", 0.0
        if gain_mode in ("trim_unity", "clip_gain_unity"):
            fader_gain = 0.0
        return self._fmt_signed_db(clip_gain), clip_gain, self._fmt_signed_db(fader_gain), fader_gain

    def _setup_logic_gain_display(
        self, dp: Any, session: Any, track: Any, clip_gain: float, fader_gain: float, pt_gain_mode: str,
    ) -> tuple[str, float, str, float]:
        from sessionpreplib.daw_processors.logic_signal_flow import resolve_logic_track_staging

        flat = coerce_gui_daw_config(self._state.flat_config())
        is_trim = pt_gain_mode in ("trim_and_fader", "trim_unity")
        apply_trim = bool(flat.get("logic_apply_trim_gain", True)) and is_trim
        try:
            lp_staging = resolve_logic_track_staging(
                session, track, gain_mode=pt_gain_mode,
                apply_trim_gain=apply_trim, fader_ceiling_db=float(dp.fader_ceiling_db),
            )
        except ValueError:
            lp_staging = None
        if lp_staging is not None:
            c_txt, c_val, f_txt, f_val = self._format_plan_display(
                lp_staging, pt_gain_mode, clip_modes=("clip_gain_and_fader", "clip_gain_unity"),
            )
            if pt_gain_mode in ("clip_gain_and_fader", "clip_gain_unity") and abs(lp_staging.baked_gain_db) < 1e-9:
                c_txt = f"{int(round(c_val)):+d} dB" if abs(c_val) >= 0.5 else "0 dB"
            return c_txt, c_val, f_txt, f_val
        return self._fallback_gain_display(clip_gain, fader_gain, pt_gain_mode, apply_trim=apply_trim)

    def _setup_studiopro_gain_display(
        self, dp: Any, session: Any, track: Any, clip_gain: float, fader_gain: float, pt_gain_mode: str,
    ) -> tuple[str, float, str, float]:
        from sessionpreplib.daw_processors.studiopro_signal_flow import resolve_studiopro_track_staging

        flat = coerce_gui_daw_config(self._state.flat_config())
        is_trim = pt_gain_mode in ("trim_and_fader", "trim_unity")
        apply_trim = bool(flat.get("studiopro_apply_trim_gain", True)) and is_trim
        try:
            sp_staging = resolve_studiopro_track_staging(
                session, track, gain_mode=pt_gain_mode,
                apply_trim_gain=apply_trim, fader_ceiling_db=float(dp.fader_ceiling_db),
            )
        except ValueError:
            sp_staging = None
        if sp_staging is not None:
            return self._format_plan_display(
                sp_staging, pt_gain_mode, clip_modes=("clip_gain_and_fader", "clip_gain_unity"),
            )
        return self._fallback_gain_display(clip_gain, fader_gain, pt_gain_mode, apply_trim=apply_trim)

    def _setup_cubase_gain_display(
        self, dp: Any, session: Any, track: Any, clip_gain: float, fader_gain: float, pt_gain_mode: str,
    ) -> tuple[str, float, str, float]:
        from sessionpreplib.daw_processors.cubase_signal_flow import resolve_cubase_track_staging

        flat = coerce_gui_daw_config(self._state.flat_config())
        is_trim = pt_gain_mode in ("trim_and_fader", "trim_unity")
        apply_trim = bool(flat.get("cubase_apply_trim_gain", True)) and is_trim
        try:
            cb_staging = resolve_cubase_track_staging(
                session, track, gain_mode=pt_gain_mode,
                apply_trim_gain=apply_trim, fader_ceiling_db=float(dp.fader_ceiling_db),
            )
        except ValueError:
            cb_staging = None
        if cb_staging is not None:
            return self._format_plan_display(
                cb_staging, pt_gain_mode, clip_modes=("clip_gain_and_fader", "clip_gain_unity"),
            )
        return self._fallback_gain_display(clip_gain, fader_gain, pt_gain_mode, apply_trim=apply_trim)

    def _setup_ardour_gain_display(
        self, dp: Any, session: Any, track: Any, clip_gain: float, fader_gain: float, pt_gain_mode: str,
    ) -> tuple[str, float, str, float]:
        from sessionpreplib.daw_processors.ardour_signal_flow import resolve_ardour_track_staging

        is_trim = pt_gain_mode in ("trim_and_fader", "trim_unity")
        try:
            ar_staging = resolve_ardour_track_staging(
                session, track, gain_mode=pt_gain_mode,
                apply_trim_gain=is_trim, fader_ceiling_db=float(dp.fader_ceiling_db),
            )
        except ValueError:
            ar_staging = None
        if ar_staging is not None:
            return self._format_plan_display(
                ar_staging, pt_gain_mode, clip_modes=("clip_gain_and_fader", "clip_gain_unity"),
            )
        return self._fallback_gain_display(clip_gain, fader_gain, pt_gain_mode, apply_trim=is_trim)

    def _setup_gain_display(self, track: Any, pr: Any, pt_gain_mode: str) -> tuple[str, float, str, float]:
        from sessionpreplib.daw_processors.ardour import ArdourDawProcessor
        from sessionpreplib.daw_processors.cubase import CubaseDawProcessor
        from sessionpreplib.daw_processors.dawproject import DawProjectDawProcessor
        from sessionpreplib.daw_processors.dawproject_signal_flow import resolve_dawproject_track_staging
        from sessionpreplib.daw_processors.logic import LogicDawProcessor
        from sessionpreplib.daw_processors.protools import ProToolsDawProcessor
        from sessionpreplib.daw_processors.protools_ptx import resolve_protools_track_staging
        from sessionpreplib.daw_processors.reaper import ReaperDawProcessor
        from sessionpreplib.daw_processors.reaper_signal_flow import resolve_reaper_track_staging
        from sessionpreplib.daw_processors.studiopro import StudioProDawProcessor

        dp = self._state.active_daw_processor
        session = self._state.session
        clip_gain = pr.gain_db if pr else 0.0
        fader_gain = pr.data.get("fader_offset", 0.0) if pr else 0.0
        if isinstance(dp, ArdourDawProcessor) and track is not None and session is not None:
            return self._setup_ardour_gain_display(dp, session, track, clip_gain, fader_gain, pt_gain_mode)
        if isinstance(dp, CubaseDawProcessor) and track is not None and session is not None:
            return self._setup_cubase_gain_display(dp, session, track, clip_gain, fader_gain, pt_gain_mode)
        if isinstance(dp, StudioProDawProcessor) and track is not None and session is not None:
            return self._setup_studiopro_gain_display(dp, session, track, clip_gain, fader_gain, pt_gain_mode)
        if isinstance(dp, LogicDawProcessor) and track is not None and session is not None:
            return self._setup_logic_gain_display(dp, session, track, clip_gain, fader_gain, pt_gain_mode)
        if isinstance(dp, ReaperDawProcessor) and track is not None and session is not None:
            flat = coerce_gui_daw_config(self._state.flat_config())
            is_trim = pt_gain_mode in ("trim_and_fader", "trim_unity")
            apply_trim = bool(flat.get("reaper_apply_trim_gain", True)) and is_trim
            try:
                rp_staging = resolve_reaper_track_staging(
                    session, track, gain_mode=pt_gain_mode,
                    apply_trim_gain=apply_trim, fader_ceiling_db=float(dp.fader_ceiling_db),
                )
            except ValueError:
                rp_staging = None
            if rp_staging is not None:
                return self._format_plan_display(
                    rp_staging, pt_gain_mode, clip_modes=("clip_gain_and_fader", "clip_gain_unity"),
                )
            return self._fallback_gain_display(clip_gain, fader_gain, pt_gain_mode, apply_trim=apply_trim)
        if isinstance(dp, DawProjectDawProcessor) and track is not None and session is not None:
            flat = coerce_gui_daw_config(self._state.flat_config())
            topo = self._on_get_dawproject_topology() if self._on_get_dawproject_topology is not None else None
            has_cal = bool(getattr(topo, "has_calibrated_donor", False))
            is_trim = pt_gain_mode in ("trim_and_fader", "trim_unity")
            apply_trim = bool(flat.get("dawproject_apply_trim_gain", True)) and is_trim and has_cal
            try:
                dp_staging = resolve_dawproject_track_staging(
                    session, track, gain_mode=pt_gain_mode,
                    apply_trim_gain=apply_trim, fader_ceiling_db=float(dp.fader_ceiling_db),
                    leaf_trim_min_db=getattr(topo, "donor_min_db", None) if has_cal else None,
                    leaf_trim_max_db=getattr(topo, "donor_max_db", None) if has_cal else None,
                )
            except ValueError:
                dp_staging = None
            if dp_staging is not None:
                return self._format_plan_display(
                    dp_staging, pt_gain_mode, clip_modes=("clip_gain_and_fader", "clip_gain_unity"),
                )
            return self._fallback_gain_display(clip_gain, fader_gain, pt_gain_mode, apply_trim=apply_trim)
        if isinstance(dp, ProToolsDawProcessor) and track is not None and session is not None:
            try:
                staging = resolve_protools_track_staging(
                    session, track, gain_mode=pt_gain_mode, fader_ceiling_db=float(dp.fader_ceiling_db),
                )
            except ValueError:
                staging = None
            if staging is not None:
                return self._format_plan_display(
                    staging, "clip_gain_and_fader", clip_modes=("clip_gain_and_fader",),
                )
            return self._fallback_gain_display(clip_gain, fader_gain, pt_gain_mode, apply_trim=False)
        return self._fmt_signed_db(clip_gain), clip_gain, self._fmt_signed_db(fader_gain), fader_gain

    # ── Mode & gain overrides ────────────────────────────────────────────

    @staticmethod
    def style_classification_combo(combo: QComboBox, color_hex: str) -> None:
        combo.setStyleSheet(f"QComboBox {{ color: {color_hex}; font-weight: bold; }}")

    def _populate_mode_combo_items(self, combo: BatchComboBox, track: Any, pr: Any) -> str:
        """Populate/update *combo* items in place and return the displayed Gain Mode label."""
        label, override, color_hex, tooltip = _mode_display_info(track, pr)
        gs_off = self._gain_staging_is_off()
        selected_idx = 0
        marker = change_marker_icon()
        with QSignalBlocker(combo):
            combo.clear()
            if gs_off:
                combo.addItem("Off", None)
                combo.setCurrentIndex(0)
            else:
                for idx, (choice_label, choice_val) in enumerate(_MODE_CHOICES):
                    if choice_val == override:
                        selected_idx = idx
                        if override is not None:
                            combo.addItem(marker, label, choice_val)
                        else:
                            combo.addItem(label, choice_val)
                    else:
                        combo.addItem(choice_label, choice_val)
                combo.setCurrentIndex(selected_idx)
        combo.setEnabled(not gs_off)
        combo.setProperty("track_filename", track.filename)
        combo.setToolTip(tooltip)
        self.style_classification_combo(combo, color_hex)
        return label

    def replace_classification_combo(self, row: int, track: Any, pr: Any) -> BatchComboBox:
        combo = BatchComboBox()
        self._populate_mode_combo_items(combo, track, pr)
        combo.activated.connect(lambda idx, c=combo: self.on_classification_changed(idx, c))
        self._track_table.setCellWidget(row, TrackCol.CLASSIFICATION, combo)
        return combo

    def on_classification_changed(self, idx_or_text: int | str, combo: Any = None) -> None:
        if combo is None:
            combo = self.sender()
        session = self._state.session
        if not combo or not session:
            return
        fname = combo.property("track_filename")
        track = next((t for t in session.tracks if t.filename == fname), None) if fname else None
        if not track:
            return
        if isinstance(idx_or_text, int):
            new_override = combo.itemData(idx_or_text, Qt.ItemDataRole.UserRole)
        else:
            new_override = None if idx_or_text.startswith("Auto") else idx_or_text
        if getattr(combo, "batch_mode", False) or combo.property("_batch_mode"):
            combo.setProperty("_batch_mode", False)
            combo.batch_mode = False

            def _apply_mode(t: Any) -> None:
                t.classification_override = new_override

            self.batch_apply_combo(
                combo,
                TrackCol.CLASSIFICATION,
                "Auto" if new_override is None else str(new_override),
                _apply_mode,
                run_detectors=False,
                user_data=new_override,
            )
        else:
            if track.classification_override == new_override:
                return
            track.classification_override = new_override
            self.recalculate_processor(track)
            self.update_track_row(fname)
            self.refresh_file_tab(track)
        self.prepare_stale_requested.emit()

    def on_gain_changed(self, value: float, spin: Any = None) -> None:
        if spin is None:
            spin = self.sender()
        session = self._state.session
        if not spin or not session:
            return
        fname = spin.property("track_filename")
        track = next((t for t in session.tracks if t.filename == fname), None) if fname else None
        if not track:
            return

        track.manual_gain_db = float(value)
        pr = track.processor_results.get("bimodal_normalize")
        needs_tp_hydration = False
        if pr:
            pr.gain_db = float(value)
            pr.data["gain_db_individual"] = float(value)
            update_post_gain_metrics(pr, track, float(value), allow_disk_reload=False)
            needs_tp_hydration = bool(pr.data.get("true_peak_unverified"))
        self.linked_group_levels_requested.emit()
        if needs_tp_hydration or (self._on_is_repair_running is not None and self._on_is_repair_running()):
            self.repair_plan_requested.emit([track], False)
        self.prepare_stale_requested.emit()

        row = self.find_table_row(fname)
        if row >= 0:
            gain_sort = self._track_table.item(row, TrackCol.GAIN)
            if isinstance(gain_sort, _SortableItem):
                effective = float(pr.gain_db) if pr else float(value)
                gain_sort.setText(f"{effective:+.1f}")
                gain_sort._sort_key = effective
        if self._state.current_track and self._state.current_track.filename == fname:
            self.file_report_refresh_requested.emit(track)

    # ── RMS Anchor column ────────────────────────────────────────────────

    def create_anchor_combo(self, row: int, track: Any) -> None:
        anchor_label = _OVERRIDE_TO_LABEL.get(track.rms_anchor_override, "Default")
        self._track_table.setItem(row, TrackCol.ANCHOR, _SortableItem(anchor_label, anchor_label.lower()))
        combo = BatchComboBox()
        combo.addItems(_ANCHOR_LABELS)
        combo.blockSignals(True)
        combo.setCurrentText(anchor_label)
        combo.blockSignals(False)
        combo.setProperty("track_filename", track.filename)
        combo.setEnabled(not self._gain_staging_is_off())
        combo.setStyleSheet(f"QComboBox {{ color: {COLORS['text']}; }}")
        combo.textActivated.connect(lambda text, c=combo: self.on_rms_anchor_changed(text, c))
        self._track_table.setCellWidget(row, TrackCol.ANCHOR, combo)

    def on_rms_anchor_changed(self, text: str, combo: Any = None) -> None:
        if combo is None:
            combo = self.sender()
        session = self._state.session
        if not combo or not session:
            return
        fname = combo.property("track_filename")
        track = next((t for t in session.tracks if t.filename == fname), None) if fname else None
        if not track:
            return
        new_override = _ANCHOR_TO_OVERRIDE.get(text)

        if combo.property("_batch_mode"):
            combo.setProperty("_batch_mode", False)
            combo.batch_mode = False
            self.batch_apply_combo(
                combo, TrackCol.ANCHOR, text, lambda t: setattr(t, "rms_anchor_override", new_override), run_detectors=True
            )
        else:
            if track.rms_anchor_override == new_override:
                return
            track.rms_anchor_override = new_override
            self.repair_plan_requested.emit([track], True)
        self.prepare_stale_requested.emit()

    # ── Processing column ────────────────────────────────────────────────

    def create_processing_button(self, row: int, track: Any) -> None:
        if track.status != "OK":
            self._track_table.setItem(row, TrackCol.PROCESSING, _SortableItem("", "zzz"))
            return
        btn: Any = BatchToolButton()
        btn.setProperty("track_filename", track.filename)
        btn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(btn)
        btn.repair_actions = {}
        for key, label in REPAIR_NAMES.items():
            action = menu.addAction(label)
            action.setCheckable(True)
            action.setData(key)
            action.triggered.connect(lambda checked, a=action: self.on_repair_action_toggled(checked, a))
            btn.repair_actions[key] = action
        btn.repair_separator = menu.addSeparator()
        btn.repair_action = menu.addAction("Configure && A/B in File pane\u2026")
        btn.repair_action.triggered.connect(lambda _c=False, t=track: self.track_repairs_requested.emit(t))
        btn.setMenu(menu)
        menu.aboutToShow.connect(lambda b=btn, t=track: self.update_processing_button_label(b, t, []))
        self.update_processing_button_label(btn, track, [])
        applied_count = len(track.repair_recipe.applied_ids())
        self._track_table.setItem(row, TrackCol.PROCESSING, _SortableItem("", -applied_count))
        self._track_table.setCellWidget(row, TrackCol.PROCESSING, btn)

    def _format_processing_tooltip(self, track: Any, applied: list[str], recommended: set[str]) -> str:
        lines: list[str] = []
        if applied:
            lines.append("Active corrective processing (unity gain, rendered by Prepare):")
            for key in applied:
                if key == "low_cut" and track.repair_recipe.low_cut_hz is not None:
                    lines.append(
                        f"\u2022 Subsonic filter ({track.repair_recipe.low_cut_hz:g} Hz, 12 dB/oct Butterworth)"
                    )
                elif key == "dc_remove" and "low_cut" in applied:
                    lines.append("\u2022 DC removal (subsumed by Subsonic filter)")
                else:
                    lines.append(f"\u2022 {REPAIR_NAMES[key]}")
        else:
            lines.append("No corrective audio processing active.")
        pending_rec = [REPAIR_NAMES[k] for k in REPAIR_NAMES if k in recommended and k not in applied]
        if pending_rec:
            lines.append("Recommended by detectors: " + ", ".join(pending_rec))
        lines.append("Click to toggle per-track repairs or configure & A/B in the File pane.")
        return "\n".join(lines)

    def update_processing_button_label(self, btn: Any, track: Any, processors: Any = ()) -> None:
        del processors
        options = track_repair_options(track, self._state.session)
        recipe = track.repair_recipe
        active_map = {
            "dc_remove": recipe.dc_remove,
            "low_cut": recipe.low_cut_hz is not None,
            "ultrasonic": recipe.ultrasonic,
        }
        high_rate = track.samplerate >= 50000
        for key, action in getattr(btn, "repair_actions", {}).items():
            base = REPAIR_NAMES[key]
            with QSignalBlocker(action):
                if key == "ultrasonic" and not high_rate:
                    action.setText(f"{base}  (\u2265 50 kHz only)")
                    action.setEnabled(False)
                    action.setChecked(False)
                else:
                    suffix = "  \u00b7 recommended" if key in options.recommended else ""
                    action.setText(f"{base}{suffix}")
                    action.setEnabled(True)
                    action.setChecked(active_map[key])
        btn.repair_action.setVisible(True)
        if btn.repair_separator is not None:
            btn.repair_separator.setVisible(True)
        btn.setEnabled(track.status == "OK")

        applied = recipe.applied_ids()
        if not applied:
            btn.setText("None")
            btn.setStyleSheet(f"QToolButton {{ color: {COLORS['dim']}; }}")
        elif len(applied) <= 2:
            btn.setText("+".join(REPAIR_SHORT_LABELS[k] for k in applied))
            btn.setStyleSheet(f"QToolButton {{ color: {COLORS['text']}; font-weight: 600; }}")
        else:
            btn.setText(f"{len(applied)} active")
            btn.setStyleSheet(f"QToolButton {{ color: {COLORS['text']}; font-weight: 600; }}")
        btn.setToolTip(self._format_processing_tooltip(track, applied, options.recommended))
        row = self.find_table_row(track.filename)
        if row >= 0:
            sort_item = self._track_table.item(row, TrackCol.PROCESSING)
            if isinstance(sort_item, _SortableItem):
                sort_item._sort_key = -len(applied)

    def on_repair_action_toggled(self, checked: bool, action: Any = None) -> None:
        if action is None:
            action = self.sender()
        menu = action.parent() if action else None
        btn = menu.parent() if menu else None
        session = self._state.session
        fname = btn.property("track_filename") if btn else None
        if not btn or not fname or not session:
            return
        track = next((t for t in session.tracks if t.filename == fname), None)
        if not track or track.status != "OK":
            return
        repair_key = str(action.data() or "")
        if repair_key not in REPAIR_NAMES:
            return

        if btn.property("_batch_mode") or getattr(btn, "batch_mode", False):
            btn.setProperty("_batch_mode", False)
            btn.batch_mode = False
            batch_keys = list(self._track_table.batch_selected_keys())
            if fname not in batch_keys:
                batch_keys.append(fname)
            track_map = {t.filename: t for t in session.tracks}
            targets: list[Any] = []
            skipped_sr = 0
            for bfname in batch_keys:
                t = track_map.get(bfname)
                if not t or t.status != "OK":
                    continue
                if repair_key == "ultrasonic" and checked and t.samplerate < 50000:
                    skipped_sr += 1
                    continue
                targets.append(t)
            self._track_table.restore_selection(set(batch_keys))
            if skipped_sr:
                self._shell.show_status(
                    f"Ultrasonic filter skipped on {skipped_sr} track(s) below 50 kHz."
                )
            if targets:
                self.track_repairs_toggled.emit(targets, repair_key, bool(checked))
            return

        if repair_key == "ultrasonic" and checked and track.samplerate < 50000:
            return
        self.track_repairs_toggled.emit([track], repair_key, bool(checked))

    # ── Batch edits, recalculation & row updates ─────────────────────────

    def batch_apply_combo(
        self,
        source_combo: Any,
        column: int,
        value: str,
        prepare_fn: Callable[[Any], None],
        run_detectors: bool = True,
        *,
        user_data: Any = ...,
    ) -> None:
        session = self._state.session
        if not session or (self._on_is_analysis_running is not None and self._on_is_analysis_running()):
            return
        track_map = {t.filename: t for t in session.tracks}
        batch_keys = list(self._track_table.batch_selected_keys())
        src_fname = source_combo.property("track_filename") if source_combo is not None else None
        if src_fname and src_fname not in batch_keys:
            batch_keys.append(src_fname)
        tracks_to_reanalyze: list[Any] = []
        self._track_table.setSortingEnabled(False)
        for fname in batch_keys:
            track = track_map.get(fname)
            if not track or track.status != "OK":
                continue
            pr = track.processor_results.get("bimodal_normalize")
            if pr is not None and pr.classification == "Silent":
                continue
            prepare_fn(track)
            tracks_to_reanalyze.append(track)
            row = self.find_table_row(fname)
            if row >= 0 and isinstance(w := self._track_table.cellWidget(row, column), BatchComboBox):
                with QSignalBlocker(w):
                    if user_data is not ...:
                        idx = w.findData(user_data, Qt.ItemDataRole.UserRole)
                        if idx >= 0:
                            w.setCurrentIndex(idx)
                    else:
                        w.setCurrentText(value)
        if not tracks_to_reanalyze:
            self._track_table.setSortingEnabled(True)
            return

        self.batch_filenames = set(batch_keys)
        self._shell.progress_start("Re-analyzing\u2026")
        self._shell.progress_value(0, len(tracks_to_reanalyze))
        self.analyze_enabled_requested.emit(False)
        self.repair_plan_requested.emit(tracks_to_reanalyze, run_detectors)

    @Slot()
    def on_batch_done(self) -> None:
        self.analyze_enabled_requested.emit(True)
        if self._right_stack is not None:
            self._right_stack.setCurrentIndex(_PAGE_TABS)
        session = self._state.session
        failures = [
            t.filename
            for t in (session.tracks if session else [])
            if t.filename in self.batch_filenames and t._cache.get("repair_error")
        ]
        if failures:
            self._shell.progress_fail("Re-analysis failed for " + ", ".join(failures))
        else:
            self._shell.progress_finish("Re-analysis complete")

        self._track_table.setSortingEnabled(True)
        self._track_table.restore_selection(self.batch_filenames)
        self.batch_filenames = set()
        self.populate_setup_table()
        if self._state.current_track:
            self.refresh_file_tab(self._state.current_track)

    def recalculate_processor(self, track: Any) -> None:
        session = self._state.session
        if not session or not session.processors:
            return
        if (
            track.audio_data is None
            or track.repair_recipe.active
            or track.repair_overrides
            or track.manual_gain_db is not None
            or (self._on_is_repair_running is not None and self._on_is_repair_running())
        ):
            self.repair_plan_requested.emit([track], False)
            return
        for proc in session.processors:
            result = proc.process(track)
            result.data["gain_db_individual"] = result.gain_db
            track.processor_results[proc.id] = result
        self.linked_group_levels_requested.emit()

    @Slot()
    def refresh_mode_column(self) -> None:
        """Refresh Gain Mode, Gain, and RMS Anchor cells in-place and preserve row group tinting."""
        session = self._state.session
        if not session:
            return
        gs_off = self._gain_staging_is_off()
        track_map = {t.filename: t for t in session.tracks}
        sorting = self._track_table.isSortingEnabled()
        self._track_table.setSortingEnabled(False)
        for row in range(self._track_table.rowCount()):
            fname_item = self._track_table.item(row, TrackCol.FILE)
            track = track_map.get(fname_item.text()) if fname_item else None
            if not track or track.status != "OK":
                continue
            pr = track.processor_results.get("bimodal_normalize")
            if not pr or pr.classification == "Silent":
                continue
            existing = self._track_table.cellWidget(row, TrackCol.CLASSIFICATION)
            if isinstance(existing, BatchComboBox):
                label = self._populate_mode_combo_items(existing, track, pr)
            else:
                self.replace_classification_combo(row, track, pr)
                label, _, _, _ = _mode_display_info(track, pr)
            sort_item = self._track_table.item(row, TrackCol.CLASSIFICATION)
            if isinstance(sort_item, _SortableItem):
                sort_item.setText(label)
                sort_item._sort_key = label.lower()
            is_skip = (track.classification_override == "Skip") or (pr.classification == "Skip")
            gain_val = 0.0 if gs_off else pr.gain_db
            spin = self._track_table.cellWidget(row, TrackCol.GAIN)
            if isinstance(spin, QDoubleSpinBox):
                spin.blockSignals(True)
                spin.setValue(gain_val)
                spin.setEnabled(not gs_off and not is_skip)
                spin.blockSignals(False)
            gain_sort = self._track_table.item(row, TrackCol.GAIN)
            if isinstance(gain_sort, _SortableItem):
                gain_sort.setText(f"{gain_val:+.1f}")
                gain_sort._sort_key = gain_val
            anchor_w = self._track_table.cellWidget(row, TrackCol.ANCHOR)
            if isinstance(anchor_w, QComboBox):
                anchor_w.setEnabled(not gs_off)
            group_utils.apply_row_group_color(self._track_table, self._state, row, track.group)
        self._track_table.setSortingEnabled(sorting)

    def update_track_row(self, filename: str) -> None:
        session = self._state.session
        if not session:
            return
        track = next((t for t in session.tracks if t.filename == filename), None)
        row = self.find_table_row(filename) if track else -1
        if not track or row < 0:
            return

        self.set_analysis_cell(row, track, session.detectors)

        gs_off = self._gain_staging_is_off()
        pr = track.processor_results.get("bimodal_normalize")
        new_gain = 0.0 if gs_off else (pr.gain_db if pr else (track.manual_gain_db or 0.0))
        is_skip = (track.classification_override == "Skip") or (pr is not None and pr.classification == "Skip")

        spin = self._track_table.cellWidget(row, TrackCol.GAIN)
        if isinstance(spin, QDoubleSpinBox):
            spin.blockSignals(True)
            spin.setValue(new_gain)
            spin.setEnabled(not gs_off and not is_skip)
            spin.blockSignals(False)
        anchor_w = self._track_table.cellWidget(row, TrackCol.ANCHOR)
        if isinstance(anchor_w, QComboBox):
            anchor_w.setEnabled(not gs_off)
        gain_sort = self._track_table.item(row, TrackCol.GAIN)
        if isinstance(gain_sort, _SortableItem):
            gain_sort.setText(
                f"{new_gain:+.1f}"
                if isinstance(spin, QDoubleSpinBox)
                else (f"{new_gain:+.1f} dB" if pr or track.manual_gain_db is not None else "")
            )
            gain_sort._sort_key = new_gain

        if pr is not None and pr.classification != "Silent":
            label, _override, _color, _tip = _mode_display_info(track, pr)
            self.replace_classification_combo(row, track, pr)
            sort_item = self._track_table.item(row, TrackCol.CLASSIFICATION)
            if isinstance(sort_item, _SortableItem):
                sort_item.setText(label)
                sort_item._sort_key = label.lower()

        self.ensure_analysis_column_fits()
        group_utils.apply_row_group_color(self._track_table, self._state, row, track.group)
        self.populate_setup_table()

    def update_track_analysis_cell(self, filename: str) -> None:
        """Update only the Analysis column badge for *filename* in place without rebuilding widgets."""
        session = self._state.session
        if not session:
            return
        track = next((t for t in session.tracks if t.filename == filename), None)
        row = self.find_table_row(filename) if track else -1
        if not track or row < 0:
            return
        header = self._track_table.horizontalHeader()
        existing = self._track_table.cellWidget(row, TrackCol.ANALYSIS)
        existing_item = self._track_table.item(row, TrackCol.ANALYSIS)
        w: QWidget | None
        if isinstance(existing, AnalysisCellLabel) and isinstance(existing_item, _SortableItem):
            triage_map = session.detection_triage
            _plain, html, _color, sort_key = track_analysis_label(
                track, session.detectors, triage_map, config=session.config
            )
            tooltip = track_analysis_tooltip(track, session.detectors, triage_map, config=session.config)
            existing.setText(html)
            existing.setToolTip(tooltip)
            existing_item._sort_key = sort_key
            if (
                self._track_table.isSortingEnabled()
                and header.sortIndicatorSection() == TrackCol.ANALYSIS
            ):
                self._track_table.sortItems(TrackCol.ANALYSIS, header.sortIndicatorOrder())
                self.sync_analysis_selection_capsules()
            w = existing
        else:
            pause_sort = (
                self._track_table.isSortingEnabled()
                and header.sortIndicatorSection() == TrackCol.ANALYSIS
            )
            if pause_sort:
                self._track_table.setSortingEnabled(False)
            try:
                self.set_analysis_cell(row, track, session.detectors)
                group_utils.apply_row_group_color(self._track_table, self._state, row, track.group)
                w = self._track_table.cellWidget(row, TrackCol.ANALYSIS)
            finally:
                if pause_sort:
                    self._track_table.setSortingEnabled(True)
                    self.sync_analysis_selection_capsules()

        if w is not None:
            from .table_layout import TRACK_TABLE_EDITOR_HPAD

            w.ensurePolished()
            needed = w.sizeHint().width() + TRACK_TABLE_EDITOR_HPAD
            if needed > header.sectionSize(TrackCol.ANALYSIS):
                header.resizeSection(TrackCol.ANALYSIS, needed)
                if hasattr(self._track_table, "fit_file_column"):
                    self._track_table.fit_file_column()

    @Slot(object)
    def refresh_file_tab(self, track: Any) -> None:
        if not self._state.current_track or self._state.current_track.filename != track.filename:
            return
        self.file_report_refresh_requested.emit(track)
        self.waveform_issues_refresh_requested.emit()

    @Slot()
    def refresh_analysis_column(self) -> None:
        session = self._state.session
        if not session:
            return
        track_map = {t.filename: t for t in session.tracks}
        dets = session.detectors if hasattr(session, "detectors") else None
        self._track_table.setSortingEnabled(False)
        for row in range(self._track_table.rowCount()):
            fname_item = self._track_table.item(row, TrackCol.FILE)
            track = track_map.get(fname_item.text()) if fname_item else None
            if not track:
                continue
            self.set_analysis_cell(row, track, dets)
        self._track_table.setSortingEnabled(True)
        self.sync_analysis_selection_capsules()
        self.ensure_analysis_column_fits()

    def ensure_analysis_column_fits(self) -> None:
        """Grow the Analysis column if any updated badge exceeds its current width."""
        from .table_layout import TRACK_TABLE_EDITOR_HPAD

        header = self._track_table.horizontalHeader()
        needed = header.sectionSize(TrackCol.ANALYSIS)
        for row in range(self._track_table.rowCount()):
            w = self._track_table.cellWidget(row, TrackCol.ANALYSIS)
            if w is not None:
                w.ensurePolished()
                needed = max(needed, w.sizeHint().width() + TRACK_TABLE_EDITOR_HPAD)
        if needed > header.sectionSize(TrackCol.ANALYSIS):
            header.resizeSection(TrackCol.ANALYSIS, needed)
            if hasattr(self._track_table, "fit_file_column"):
                self._track_table.fit_file_column()

    @Slot()
    def refresh_processing_column(self) -> None:
        session = self._state.session
        if not session:
            return
        for row in range(self._track_table.rowCount()):
            fname_item = self._track_table.item(row, TrackCol.FILE)
            if not fname_item:
                continue
            track = next((t for t in session.tracks if t.filename == fname_item.text()), None)
            if not track or track.status != "OK":
                continue
            self._track_table.removeCellWidget(row, TrackCol.PROCESSING)
            self.create_processing_button(row, track)

    @Slot()
    def auto_fit_track_table(self) -> None:
        layout = apply_track_table_layout(self._track_table)
        left_min = self._track_table.minimumWidth()
        needed = max(layout.table_width, left_min)
        if self._main_splitter is None:
            return
        splitter_total = self._main_splitter.width() - self._main_splitter.handleWidth()
        if splitter_total > 0:
            right_min = TRACK_TABLE_RIGHT_MIN_WIDTH
            if self._right_stack is not None:
                right_min = max(right_min, self._right_stack.minimumWidth())
            max_left = max(splitter_total - right_min, left_min)
            left_w = min(needed, max_left)
            right_w = max(splitter_total - left_w, right_min)
            self._main_splitter.setSizes([left_w, right_w])
        self._track_table.fit_file_column()
