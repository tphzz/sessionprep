"""Controller, worker, and companion-export helper for unaltered stereo sum WAVs."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import logging
import math
from pathlib import Path
import threading
from typing import Any, cast

from PySide6.QtCore import QObject, QThread, Signal, Slot
from PySide6.QtWidgets import QMessageBox

from sessionpreplib.models import SessionContext, TrackContext
from sessionpreplib.raw_sum import (
    VALID_RAW_SUM_FORMATS,
    RawSumCancelledError,
    RawSumFileContribution,
    RawSumFormat,
    RawSumOptions,
    RawSumResult,
    RawSumTrackSource,
    ResolvedPanLaw,
    export_unaltered_sum,
    parse_pan_law_mode,
    resolve_companion_sum_path,
    resolve_daw_pan_law,
    resolve_raw_sum_sources_from_session,
    resolve_raw_sum_sources_from_topology,
    sanitize_sum_filename_stem,
)
from sessionpreplib.topology import passthrough_routes

from .export_sum_dialog import ExportSumDialogContext, ExportUnalteredSumDialog
from .settings import persist_export_sum_prefs
from .shell import MainWindowShell
from .state import WorkspaceState

log = logging.getLogger(__name__)

_FORMAT_SHORT_LABELS: dict[RawSumFormat, str] = {
    "float32": "32-bit float",
    "float64": "64-bit float",
    "pcm24": "24-bit PCM",
}


@dataclass(frozen=True, slots=True)
class CompanionSumConfig:
    """Self-contained specification for automatic Phase 3 companion sum export."""

    output_path: str
    sources: tuple[RawSumTrackSource, ...]
    options: RawSumOptions


def build_companion_sum_config(
    processor: Any,
    session: SessionContext,
    output_path: str,
    app_prefs: Mapping[str, Any],
    flat_config: Mapping[str, Any],
    *,
    cached_signal_flow: Any | None = None,
) -> CompanionSumConfig | None:
    """Build a :class:`CompanionSumConfig` when auto-export is enabled in Preferences."""
    if not bool(app_prefs.get("export_reference_sum_on_create", False)):
        return None
    if not (output_path or "").strip():
        return None
    raw_fmt = str(app_prefs.get("reference_sum_format", "float32"))
    fmt: RawSumFormat = cast(RawSumFormat, raw_fmt) if raw_fmt in VALID_RAW_SUM_FORMATS else "float32"
    pan_mode = str(app_prefs.get("reference_sum_pan_law", "match_daw"))
    active_daw = resolve_daw_pan_law(processor, flat_config, cached_signal_flow=cached_signal_flow)
    pan_db, comp = parse_pan_law_mode(pan_mode, active_daw)

    sources = tuple(
        resolve_raw_sum_sources_from_session(
            session,
            assigned_only=True,
            daw_processor_id=str(getattr(processor, "id", "") or ""),
        )
    )
    proj_name = str(getattr(session, "project_name", "") or "") or Path(output_path).stem
    companion_path = resolve_companion_sum_path(processor, output_path, proj_name)
    return CompanionSumConfig(
        output_path=str(companion_path),
        sources=sources,
        options=RawSumOptions(
            pan_law_db=pan_db,
            pan_law_compensated=comp,
            output_format=fmt,
        ),
    )


def format_raw_sum_completion_summary(res: RawSumResult) -> str:
    """Format a concise status-bar summary for a completed unaltered sum export."""
    khz = res.samplerate / 1000.0
    sr_str = f"{khz:.1f} kHz" if abs(khz - round(khz)) > 1e-6 else f"{int(round(khz))} kHz"
    fmt_str = _FORMAT_SHORT_LABELS.get(res.output_format, res.output_format)
    if math.isfinite(res.sample_peak_db):
        pk_str = f"peak {res.sample_peak_db:+.1f} dBFS"
    else:
        pk_str = "peak \u2212\u221e dBFS"
    clip_suffix = (
        f" \u2014 WARNING: {res.clipped_samples:,} clipped sample(s)"
        if res.clipped_samples > 0
        else ""
    )
    name = Path(res.output_path).name
    return (
        f"Exported unaltered sum ({res.track_count} tracks \u00b7 {sr_str} {fmt_str} "
        f"\u00b7 {pk_str}){clip_suffix} \u2192 {name}"
    )


class ExportUnalteredSumWorker(QThread):
    """Background worker streaming unaltered source stems into a stereo WAV."""

    progress_text = Signal(str)
    progress_value = Signal(int, int)
    completed = Signal(object)   # RawSumResult
    cancelled = Signal()
    failed = Signal(str)

    def __init__(
        self,
        sources: tuple[RawSumTrackSource, ...],
        output_path: str,
        options: RawSumOptions,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._sources = sources
        self._output_path = output_path
        self._options = options
        self._cancel_event = threading.Event()

    def cancel(self) -> None:
        """Thread-safely request cancellation at the next block boundary."""
        self._cancel_event.set()

    def run(self) -> None:
        def _on_progress(current: int, total: int, message: str) -> None:
            self.progress_text.emit(message)
            self.progress_value.emit(current, total)

        try:
            res = export_unaltered_sum(
                self._sources,
                self._output_path,
                self._options,
                progress_cb=_on_progress,
                cancel_cb=self._cancel_event.is_set,
            )
        except RawSumCancelledError:
            self.cancelled.emit()
            return
        except Exception as exc:
            log.warning("Unaltered sum export failed: %s", exc)
            self.failed.emit(str(exc) or type(exc).__name__)
            return
        self.completed.emit(res)


def _passthrough_sources_from_tracks(tracks: list[TrackContext]) -> list[RawSumTrackSource]:
    out: list[RawSumTrackSource] = []
    for tc in tracks:
        if tc.status != "OK" or not tc.filepath:
            continue
        ch = max(1, int(tc.channels))
        out.append(RawSumTrackSource(
            track_name=tc.filename,
            output_channels=ch,
            contributions=(RawSumFileContribution(tc.filepath, tuple(passthrough_routes(ch))),),
        ))
    return out


class ExportUnalteredSumController(QObject):
    """Owns the on-demand File > Export Unaltered Sum dialog and background worker."""

    running_changed = Signal(bool)

    def __init__(
        self,
        state: WorkspaceState,
        shell: MainWindowShell,
        *,
        is_busy_fn: Callable[[], bool],
        get_daw_context_fn: Callable[[], tuple[Any | None, Mapping[str, Any], Any | None]],
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._state = state
        self._shell = shell
        self._is_busy_fn = is_busy_fn
        self._get_daw_context_fn = get_daw_context_fn
        self._worker: ExportUnalteredSumWorker | None = None

    def is_running(self) -> bool:
        return self._worker is not None

    def has_exportable_tracks(self) -> bool:
        session = self._state.session
        if session is not None:
            pool = session.output_tracks if session.output_tracks else session.tracks
            if any(t.status == "OK" and t.filepath for t in pool):
                return True
        return any(t.status == "OK" and t.filepath for t in self._state.topo_source_tracks)

    def cancel_export(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.cancel()

    def dispose(self) -> None:
        worker = self._worker
        self._worker = None
        if worker is None:
            return
        for sig in (worker.progress_text, worker.progress_value, worker.completed, worker.cancelled, worker.failed):
            try:
                sig.disconnect()
            except (RuntimeError, TypeError):
                pass
        if worker.isRunning():
            worker.cancel()
            worker.wait()

    def _resolve_default_output_path(self) -> str:
        session = self._state.session
        proj_name = ""
        if session is not None and session.project_name:
            proj_name = str(session.project_name)
        elif self._state.source_dir:
            proj_name = Path(self._state.source_dir).name
        elif self._state.topology_dir:
            proj_name = Path(self._state.topology_dir).name
        stem = sanitize_sum_filename_stem(proj_name, fallback="Session")
        app_cfg = self._state.config.get("app", {})
        base_dir = (
            self._state.source_dir
            or self._state.topology_dir
            or str(app_cfg.get("default_project_dir", "") or "")
            or str(Path.home())
        )
        return str(Path(base_dir) / f"{stem}_Unaltered_Sum.wav")

    def _build_dialog_context(self) -> ExportSumDialogContext:
        phase = self._shell.current_phase()
        session = self._state.session
        if phase == 0 and self._state.topo_topology is not None and self._state.topo_source_tracks:
            all_sources = tuple(
                resolve_raw_sum_sources_from_topology(
                    self._state.topo_topology, self._state.topo_source_tracks,
                )
            )
        elif session is not None:
            all_sources = tuple(resolve_raw_sum_sources_from_session(session))
        else:
            all_sources = tuple(_passthrough_sources_from_tracks(self._state.topo_source_tracks))

        processor, flat_cfg, cached_sf = self._get_daw_context_fn()
        active_daw: ResolvedPanLaw | None = resolve_daw_pan_law(
            processor, flat_cfg, cached_signal_flow=cached_sf,
        )
        assigned_sources: tuple[RawSumTrackSource, ...] = ()
        if session is not None and processor is not None:
            dp_id = str(getattr(processor, "id", "") or "")
            if dp_id:
                assigned_sources = tuple(
                    resolve_raw_sum_sources_from_session(
                        session, assigned_only=True, daw_processor_id=dp_id,
                    )
                )

        app_cfg = self._state.config.get("app", {})
        raw_fmt = str(app_cfg.get("export_sum_last_format", "float32"))
        init_fmt: RawSumFormat = cast(RawSumFormat, raw_fmt) if raw_fmt in VALID_RAW_SUM_FORMATS else "float32"
        init_pan = str(app_cfg.get("export_sum_last_pan_law", "match_daw") or "match_daw")
        return ExportSumDialogContext(
            default_output_path=self._resolve_default_output_path(),
            all_sources=all_sources,
            assigned_sources=assigned_sources,
            default_assigned_only=(phase == 2 and bool(assigned_sources)),
            active_daw_pan_law=active_daw,
            initial_format=init_fmt,
            initial_pan_law_mode=init_pan,
        )

    def open_dialog_and_export(self) -> None:
        """Open the modal dialog and start an async unaltered sum export if accepted."""
        if self.is_running() or self._is_busy_fn() or not self.has_exportable_tracks():
            return
        ctx = self._build_dialog_context()
        dlg = ExportUnalteredSumDialog(ctx, parent=self._shell.dialog_parent())
        if dlg.exec() != ExportUnalteredSumDialog.DialogCode.Accepted:
            return
        res = dlg.result_config()
        if res is None:
            return

        app_cfg = self._state.config.setdefault("app", {})
        app_cfg["export_sum_last_format"] = res.selected_format
        app_cfg["export_sum_last_pan_law"] = res.selected_pan_law_mode
        persist_export_sum_prefs({
            "export_sum_last_format": res.selected_format,
            "export_sum_last_pan_law": res.selected_pan_law_mode,
        })

        worker = ExportUnalteredSumWorker(res.sources, res.output_path, res.options, parent=self)
        self._worker = worker
        worker.progress_text.connect(self._shell.progress_message)
        worker.progress_value.connect(self._shell.progress_value)
        worker.completed.connect(self._on_completed)
        worker.cancelled.connect(self._on_cancelled)
        worker.failed.connect(self._on_failed)
        worker.finished.connect(worker.deleteLater)
        self._shell.progress_start(
            "Exporting unaltered sum\u2026",
            owner=self,
            on_cancel=self.cancel_export,
        )
        worker.start()
        self.running_changed.emit(True)

    @Slot(object)
    def _on_completed(self, result: Any) -> None:
        if self.sender() is not self._worker:
            return
        self._worker = None
        self.running_changed.emit(False)
        summary = format_raw_sum_completion_summary(result)
        self._shell.progress_finish(summary)
        self._shell.show_status(summary)

    @Slot()
    def _on_cancelled(self) -> None:
        if self.sender() is not self._worker:
            return
        self._worker = None
        self.running_changed.emit(False)
        self._shell.clear_progress()
        self._shell.show_status("Unaltered sum export cancelled.")

    @Slot(str)
    def _on_failed(self, error: str) -> None:
        if self.sender() is not self._worker:
            return
        self._worker = None
        self.running_changed.emit(False)
        self._shell.progress_fail(error)
        self._shell.show_status(f"Unaltered sum export failed: {error}")
        QMessageBox.warning(
            self._shell.dialog_parent(),
            "Export Unaltered Sum Failed",
            f"Could not export unaltered sum:\n\n{error}",
        )
