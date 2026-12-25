"""Cohesive Phase 3 template audit controller with caching, async worker, and background pre-warming."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from PySide6.QtCore import QObject, QThread, QTimer, Signal, Slot
from shiboken6 import isValid

from sessionpreplib.daw_processors.template_audit_cache import (
    ASYNC_AUDIT_SIZE_THRESHOLD_BYTES,
    has_cached_template_snapshot,
    logic_bundle_stat_signature,
    template_audit_requires_async,
)

from ..shell import MainWindowShell
from ..state import WorkspaceState
from ..theme import COLORS
from .capabilities import coerce_gui_daw_config
from .page import SessionAssemblyPage


@dataclass(frozen=True)
class _DawAuditUiSpec:
    """UI presentation metadata for one offline template-audited DAW target."""

    mode: str
    label: str
    settings_button_text: str
    blank_tooltip: str
    blank_warning_keeps_green_badge: bool = False
    sync_summary_on_clean: bool = False


_DAW_AUDIT_SPECS: dict[str, _DawAuditUiSpec] = {
    "dawproject": _DawAuditUiSpec(
        mode="dawproject",
        label="DAWproject",
        settings_button_text="Open DAWproject Settings\u2026",
        blank_tooltip="Blank DAWproject",
        blank_warning_keeps_green_badge=True,
        sync_summary_on_clean=True,
    ),
    "reaper": _DawAuditUiSpec(
        mode="reaper",
        label="REAPER",
        settings_button_text="Open REAPER Settings\u2026",
        blank_tooltip="Blank REAPER Project (no template)",
    ),
    "logic": _DawAuditUiSpec(
        mode="logic",
        label="Logic Pro",
        settings_button_text="Open Logic Pro Settings\u2026",
        blank_tooltip="Blank Logic Pro Project (bundled seed)",
    ),
    "studiopro": _DawAuditUiSpec(
        mode="studiopro",
        label="Fender Studio Pro",
        settings_button_text="Open Studio Pro Settings\u2026",
        blank_tooltip="Blank Fender Studio Pro Project (zero-donor)",
    ),
    "cubase": _DawAuditUiSpec(
        mode="cubase",
        label="Cubase / Nuendo",
        settings_button_text="Open Cubase / Nuendo Settings\u2026",
        blank_tooltip="Blank Cubase / Nuendo Project (zero-donor)",
    ),
    "ardour": _DawAuditUiSpec(
        mode="ardour",
        label="Ardour",
        settings_button_text="Open Ardour Settings\u2026",
        blank_tooltip="Blank Ardour Project (zero-donor)",
    ),
}

_AMBER_STYLE = "color: #e6a23c;"


def set_stylesheet_if_changed(widget: Any, css: str) -> None:
    """Apply *css* to *widget* only when the stylesheet text actually changed."""
    if widget.styleSheet() != css:
        widget.setStyleSheet(css)


def _needs_async_audit(
    mode: str,
    processor: Any,
    flat: dict[str, Any],
    size_threshold_bytes: int,
) -> bool:
    is_blank = bool(getattr(processor, "is_blank_project", False))
    if is_blank and mode == "logic":
        from sessionpreplib.daw_processors.logic_audit import resolve_blank_logic_seed

        seed = resolve_blank_logic_seed()
        if seed is None:
            return False
        sig = logic_bundle_stat_signature(seed)
        return sig is not None and not has_cached_template_snapshot("logic", (True, sig))
    return template_audit_requires_async(
        mode,
        str(getattr(processor, "template_path", "") or ""),
        is_blank_project=is_blank,
        flat_config=flat,
        size_threshold_bytes=size_threshold_bytes,
    )


class TemplateAuditWorker(QThread):
    """Background thread that parses an uncached DAW template to warm the snapshot cache."""

    audit_completed = Signal(int, object, str, object, str)

    def __init__(
        self,
        generation: int,
        mode: str,
        processor: Any,
        flat_config: dict[str, Any],
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.generation = generation
        self.mode = mode
        self.processor = processor
        self.template_identity = getattr(processor, "template_identity", None)
        self._flat_config = dict(flat_config)

    def run(self) -> None:
        try:
            # Pass session=None so background thread never reads live mutable SessionContext.
            # Valid parses populate the thread-safe stat-keyed snapshot cache; the GUI thread
            # then re-evaluates live session track warnings in < 0.2 ms.
            audit = self.processor.audit_template(None, config=self._flat_config)
            self.audit_completed.emit(self.generation, self.template_identity, self.mode, audit, "")
        except Exception as exc:
            self.audit_completed.emit(
                self.generation, self.template_identity, self.mode, None, str(exc) or "Invalid template."
            )


class TemplateAuditController(QObject):
    """Manages fast cached/synchronous and non-blocking async Phase 3 template readiness audits."""

    readiness_changed = Signal()

    def __init__(
        self,
        state: WorkspaceState,
        shell: MainWindowShell,
        page: SessionAssemblyPage,
        *,
        on_sync_dawproject_summary: Callable[[], None],
        async_size_threshold_bytes: int = ASYNC_AUDIT_SIZE_THRESHOLD_BYTES,
        start_delay_ms: int = 15,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._state = state
        self._shell = shell
        self._page = page
        self._on_sync_dawproject_summary = on_sync_dawproject_summary
        self._async_size_threshold = async_size_threshold_bytes
        self._start_delay_ms = max(0, int(start_delay_ms))

        self.ready: bool | None = None
        self.last_warnings: tuple[str, ...] = ()
        self._generation: int = 0
        self._worker: TemplateAuditWorker | None = None
        self._pending_worker: TemplateAuditWorker | None = None
        self._retired_workers: list[TemplateAuditWorker] = []
        self._in_flight_identity: Any = None
        self._in_flight_mode: str | None = None
        self._in_flight_prewarm: bool = False
        self._launch_timer = QTimer(self)
        self._launch_timer.setSingleShot(True)
        self._launch_timer.timeout.connect(self._on_launch_timer_timeout)

    def _has_active_or_pending_worker(self) -> bool:
        if self._pending_worker is not None and isValid(self._pending_worker):
            return True
        return self._worker is not None and isValid(self._worker) and self._worker.isRunning()

    @property
    def is_checking(self) -> bool:
        return self._has_active_or_pending_worker() and not self._in_flight_prewarm

    @property
    def is_prewarming(self) -> bool:
        return self._has_active_or_pending_worker() and self._in_flight_prewarm

    def _notify_resume_close(self) -> None:
        resume_cb = getattr(self._shell, "resume_close_after_daw", None)
        if callable(resume_cb):
            resume_cb()

    def _is_closing_after_daw(self) -> bool:
        is_closing_cb = getattr(self._shell, "is_closing_after_daw", None)
        return bool(callable(is_closing_cb) and is_closing_cb())

    def _invalidate_in_flight(self) -> None:
        self._generation += 1
        self._cancel_pending_worker()
        if self._worker is not None:
            if isValid(self._worker) and self._worker.isRunning():
                self._retired_workers.append(self._worker)
            self._worker = None
        self._in_flight_identity = None
        self._in_flight_mode = None
        self._in_flight_prewarm = False

    def _matches_current_in_flight(self, mode: str, identity: Any) -> bool:
        active: TemplateAuditWorker | None = None
        if self._pending_worker is not None and isValid(self._pending_worker):
            active = self._pending_worker
        elif self._worker is not None and isValid(self._worker) and self._worker.isRunning():
            active = self._worker
        return (
            active is not None
            and active.generation == self._generation
            and self._in_flight_mode == mode
            and self._in_flight_identity == identity
        )

    def reset(self) -> None:
        """Clear readiness state and invalidate any in-flight audit generation."""
        self._invalidate_in_flight()
        self.ready = None
        self.last_warnings = ()

    def _cancel_pending_worker(self) -> None:
        self._launch_timer.stop()
        pending = self._pending_worker
        self._pending_worker = None
        if pending is not None and isValid(pending):
            pending.deleteLater()
            if self._is_closing_after_daw() and not self.has_running_workers():
                self._notify_resume_close()

    def has_running_workers(self) -> bool:
        if self._worker is not None and isValid(self._worker) and self._worker.isRunning():
            return True
        return any(isValid(w) and w.isRunning() for w in self._retired_workers)

    def dispose(self) -> None:
        """Stop and join all active or retired audit worker threads safely."""
        self._invalidate_in_flight()
        workers: list[TemplateAuditWorker] = list(self._retired_workers)
        self._retired_workers.clear()
        seen: set[int] = set()
        for worker in (*workers, *self.findChildren(TemplateAuditWorker)):
            if id(worker) in seen:
                continue
            seen.add(id(worker))
            if isValid(worker):
                worker.disconnect(self)
                if worker.isRunning():
                    worker.requestInterruption()
                    worker.wait()
                worker.deleteLater()

    def refresh(
        self,
        mode: str,
        *,
        force_sync: bool = False,
        silent_prewarm: bool = False,
    ) -> None:
        """Refresh toolbar readiness badge and audit banners for *mode* without stalling the UI."""
        spec = _DAW_AUDIT_SPECS.get(mode)
        proc = self._state.active_daw_processor
        if spec is None or proc is None or not hasattr(proc, "audit_template"):
            self.reset()
            return

        flat = coerce_gui_daw_config(self._state.flat_config())
        needs_async = (not force_sync) and _needs_async_audit(
            mode, proc, flat, self._async_size_threshold
        )
        if not needs_async:
            self._invalidate_in_flight()
            self._run_sync_audit(spec, proc, flat)
            return

        identity = getattr(proc, "template_identity", None)
        if self._matches_current_in_flight(mode, identity):
            if not silent_prewarm:
                self._in_flight_prewarm = False
                self._show_checking_state(spec)
            return

        if silent_prewarm:
            self.ready = None
            self.last_warnings = ()
            self._start_worker(mode, proc, flat, is_prewarm=True)
            return

        self._show_checking_state(spec)
        self._start_worker(mode, proc, flat, is_prewarm=False)

    def prewarm_active_template(self, mode: str) -> None:
        """Silently warm the snapshot cache in the background for an uncached heavy template."""
        spec = _DAW_AUDIT_SPECS.get(mode)
        proc = self._state.active_daw_processor
        if spec is None or proc is None or not hasattr(proc, "audit_template"):
            return
        flat = coerce_gui_daw_config(self._state.flat_config())
        if not _needs_async_audit(mode, proc, flat, self._async_size_threshold):
            return
        identity = getattr(proc, "template_identity", None)
        if self._matches_current_in_flight(mode, identity):
            return
        self._start_worker(mode, proc, flat, is_prewarm=True)

    # ── Internal execution & UI application ──────────────────────────────

    def _start_worker(
        self,
        mode: str,
        proc: Any,
        flat: dict[str, Any],
        *,
        is_prewarm: bool,
    ) -> None:
        self._invalidate_in_flight()
        gen = self._generation
        worker = TemplateAuditWorker(gen, mode, proc, flat, parent=self)
        self._in_flight_identity = getattr(proc, "template_identity", None)
        self._in_flight_mode = mode
        self._in_flight_prewarm = is_prewarm
        worker.audit_completed.connect(self._on_worker_completed)
        worker.finished.connect(self._on_worker_finished)
        if self._start_delay_ms <= 0:
            self._worker = worker
            worker.start(QThread.Priority.LowPriority)
        else:
            # Defer thread launch past the current Qt paint frame so pure-Python parsers
            # never contend for the GIL while the UI is switching tabs or restoring state.
            self._pending_worker = worker
            self._launch_timer.start(self._start_delay_ms)

    @Slot()
    def _on_launch_timer_timeout(self) -> None:
        worker = self._pending_worker
        if worker is None or not isValid(worker):
            self._pending_worker = None
            return
        self._launch_deferred_worker(worker.generation, worker)

    def _launch_deferred_worker(self, generation: int, worker: TemplateAuditWorker) -> None:
        if self._pending_worker is not worker:
            return
        self._pending_worker = None
        if generation != self._generation or not isValid(worker):
            if isValid(worker):
                worker.deleteLater()
            return
        if self._is_closing_after_daw():
            worker.deleteLater()
            if not self.has_running_workers():
                self._notify_resume_close()
            return
        self._worker = worker
        worker.start(QThread.Priority.LowPriority)

    @Slot()
    def _on_worker_finished(self) -> None:
        sender = self.sender()
        if not isinstance(sender, TemplateAuditWorker):
            return
        if self._worker is sender:
            self._worker = None
            self._in_flight_identity = None
            self._in_flight_mode = None
            self._in_flight_prewarm = False
        if sender in self._retired_workers:
            self._retired_workers.remove(sender)
        if isValid(sender):
            sender.deleteLater()
        self._notify_resume_close()

    @Slot(int, object, str, object, str)
    def _on_worker_completed(
        self,
        generation: int,
        template_identity: Any,
        mode: str,
        audit: Any,
        error_msg: str,
    ) -> None:
        is_closing_cb = getattr(self._shell, "is_closing_after_daw", None)
        if generation != self._generation or (callable(is_closing_cb) and is_closing_cb()):
            return
        active = self._state.active_daw_processor
        if active is None or getattr(active, "template_identity", None) != template_identity:
            return
        spec = _DAW_AUDIT_SPECS.get(mode)
        if spec is None:
            return
        if error_msg:
            self._apply_error(spec, error_msg)
            self.readiness_changed.emit()
            return
        if audit is not None and not audit.is_valid:
            self._apply_audit_result(spec, audit)
            self.readiness_changed.emit()
            return
        # File snapshot is now cached: evaluate live session tracks & config in < 0.2 ms.
        self._run_sync_audit(spec, active, coerce_gui_daw_config(self._state.flat_config()))
        self.readiness_changed.emit()

    def _show_checking_state(self, spec: _DawAuditUiSpec) -> None:
        self.ready = False
        self.last_warnings = ()
        self._page.daw_check_label.setText("Checking template\u2026")
        set_stylesheet_if_changed(self._page.daw_check_label, f"color: {COLORS['dim']};")
        self._page.daw_check_label.setToolTip(f"Auditing {spec.label} template in background\u2026")
        self._page.set_offline_not_ready_notice("")
        self._page.set_dawproject_donor_warning("")
        self.readiness_changed.emit()

    def _run_sync_audit(self, spec: _DawAuditUiSpec, proc: Any, flat: dict[str, Any]) -> None:
        try:
            audit = proc.audit_template(self._state.session, config=flat)
        except Exception as exc:
            self._apply_error(spec, str(exc) or f"Invalid {spec.label} template.")
            return
        self._apply_audit_result(spec, audit)

    def _apply_error(self, spec: _DawAuditUiSpec, message: str) -> None:
        self.ready = False
        self.last_warnings = ()
        self._page.daw_check_label.setText("\u25b2 Template not ready")
        set_stylesheet_if_changed(self._page.daw_check_label, _AMBER_STYLE)
        self._page.daw_check_label.setToolTip(message)
        self._page.set_offline_not_ready_notice(
            f"{spec.label} template not ready \u2014 {message}",
            button_text=spec.settings_button_text,
        )
        self._page.set_dawproject_donor_warning("")

    def _apply_audit_result(self, spec: _DawAuditUiSpec, audit: Any) -> None:
        if not audit.is_valid:
            err = audit.errors[0] if audit.errors else f"Invalid {spec.label} template."
            self._apply_error(spec, err)
            return

        self.ready = True
        self.last_warnings = audit.warnings
        self._page.set_offline_not_ready_notice("")
        clean_style = f"color: {COLORS['clean']};"
        if audit.warnings:
            n_warn = len(audit.warnings)
            if spec.blank_warning_keeps_green_badge and audit.is_blank_project:
                self._page.daw_check_label.setText("\u25cf Blank project ready")
                set_stylesheet_if_changed(self._page.daw_check_label, clean_style)
            else:
                self._page.daw_check_label.setText(f"\u25b2 Template audit ({n_warn})")
                set_stylesheet_if_changed(self._page.daw_check_label, _AMBER_STYLE)
            self._page.daw_check_label.setToolTip("\n".join(audit.warnings))
            self._page.set_audit_warnings(audit.warnings, is_blank_project=audit.is_blank_project)
            return

        lbl = "\u25cf Blank project ready" if audit.is_blank_project else "\u25cf Template ready"
        self._page.daw_check_label.setText(lbl)
        set_stylesheet_if_changed(self._page.daw_check_label, clean_style)
        self._page.daw_check_label.setToolTip(audit.template_path or spec.blank_tooltip)
        self._page.set_audit_warnings(())
        if spec.sync_summary_on_clean:
            self._on_sync_dawproject_summary()
