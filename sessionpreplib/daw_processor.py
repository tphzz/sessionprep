"""Abstract base class for DAW integration processors."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from .audio_utils import INACTIVE_NORMALIZATION_CLASSIFICATIONS, file_revision
from dataclasses import dataclass
import math
import os
import stat
from typing import Any

from .models import ParamSpec
from .models import DawCommand, DawCommandResult, SessionContext, TrackContext


@dataclass(frozen=True)
class TransferAudio:
    """Media path and corresponding DAW fader offset for a transfer entry."""

    filepath: str
    fader_db: float


class StageProgress:
    """Weighted, strictly monotonic progress mapper over ``progress_cb(current, total, message)``."""

    def __init__(
        self,
        cb: Callable[[int, int, str], None] | None,
        *,
        scale: int = 1000,
    ) -> None:
        self._cb = cb
        self._scale = max(100, int(scale))
        self._last = 0

    def emit(self, fraction: float, message: str) -> None:
        """Emit a monotonically non-decreasing progress update for *fraction* in ``[0.0, 1.0]``."""
        if self._cb is None or not math.isfinite(fraction):
            return
        clamped = max(0.0, min(1.0, float(fraction)))
        val = max(self._last, int(round(clamped * self._scale)))
        self._last = min(val, self._scale)
        self._cb(self._last, self._scale, message)

    def step(self, start: float, end: float, index: int, total: int, message: str) -> None:
        """Emit progress for step *index* of *total* mapped linearly into ``[start, end]``."""
        ratio = (0.0 if index <= 0 else 1.0) if total <= 0 else max(0.0, min(1.0, index / total))
        self.emit(start + (end - start) * ratio, message)

    def sub_callback(
        self, start: float, end: float, *, prefix: str = "",
    ) -> Callable[[int, int, str], None] | None:
        """Return a child ``progress_cb`` mapped into ``[start, end]`` (or ``None`` if disabled)."""
        if self._cb is None:
            return None

        def _forward(cur: int, total: int, msg: str) -> None:
            ratio = (0.0 if cur <= 0 else 1.0) if total <= 0 else max(0.0, min(1.0, cur / total))
            text = (
                f"{prefix}{msg}"
                if (prefix and msg and not msg.startswith(prefix))
                else (msg or prefix.rstrip())
            )
            self.emit(start + (end - start) * ratio, text)

        return _forward


_REPAIR_PROCESSOR_IDS: frozenset[str] = frozenset({"dc_remove", "low_cut", "ultrasonic"})


def track_has_baked_gain(track: TrackContext) -> bool:
    """Return True if *track*'s prepared WAV has Peak-Capped RMS loudness baked into its PCM."""
    return "bimodal_normalize" in (track.applied_processors or ())


def is_legacy_baked_prepared_track(session: SessionContext, track: TrackContext) -> bool:
    """Return True if *track* (or a prepared output it feeds) carries baked normalization gain."""
    if track_has_baked_gain(track):
        return True
    if session.output_tracks:
        baked_outputs = {
            ot.filename for ot in session.output_tracks
            if track_has_baked_gain(ot) and (
                session.prepare_state == "ready"
                or session.config.get("_use_processed") is True
                or bool(ot.processed_filepath)
            )
        }
        if baked_outputs:
            if track.filename in baked_outputs:
                return True
            topo = getattr(session, "topology", None)
            for entry in (getattr(topo, "entries", None) or ()):
                if entry.output_filename in baked_outputs and any(
                    s.input_filename == track.filename for s in entry.sources
                ):
                    return True
    return (
        session.config.get("_use_processed") is True
        and not track.applied_processors
        and not track.repair_recipe.active
        and (track.prepared_fader_db is None or abs(track.prepared_fader_db) > 0.0)
    )


def _required_repair_ids(session: SessionContext, track: TrackContext) -> set[str]:
    """Return the corrective repair IDs active on *track* or any topology source feeding it."""
    ids = set(track.repair_recipe.applied_ids())
    by_name = {t.filename: t for t in session.tracks}
    src = by_name.get(track.filename)
    if src is not None:
        ids.update(src.repair_recipe.applied_ids())
    topo = getattr(session, "topology", None)
    for entry in (getattr(topo, "entries", None) or ()):
        if entry.output_filename == track.filename:
            for s in entry.sources:
                st = by_name.get(s.input_filename)
                if st is not None:
                    ids.update(st.repair_recipe.applied_ids())
    return ids


def is_repaired_transfer_track(session: SessionContext, track: TrackContext) -> bool:
    """Return True if *track* (or any topology source feeding it) uses corrective repair audio."""
    if _required_repair_ids(session, track):
        return True
    return any(pid in _REPAIR_PROCESSOR_IDS for pid in (track.applied_processors or ()))


def _resolve_transfer_selection(
    session: SessionContext, track: TrackContext, choice: Any,
) -> tuple[bool, str, TrackContext]:
    req_repairs = _required_repair_ids(session, track) if choice is None else set()
    needs_repairs = bool(req_repairs)
    if needs_repairs:
        applied_set = set(track.applied_processors or ())
        if session.prepare_state != "ready" or not track.processed_filepath or not req_repairs <= applied_set:
            raise ValueError("Repaired audio is out of date or not yet rendered. Run Prepare in Phase 2 first.")
    if choice is None:
        prepared = needs_repairs or (bool(track.processed_filepath) and session.prepare_state != "none")
    else:
        prepared = bool(choice)
    if prepared and not session.gain_staging_enabled and is_legacy_baked_prepared_track(session, track):
        if choice is True or needs_repairs:
            raise ValueError(
                "Prepared audio has baked gain and cannot be used with Gain Staging: Off. Run Prepare again."
            )
        prepared = False
    path = track.processed_filepath if prepared else track.filepath
    source_track = track
    if not path:
        raise ValueError("The selected audio is unavailable. Run Prepare again.")
    if prepared:
        if session.prepare_state == "stale" or (choice is True and session.prepare_state != "ready"):
            raise ValueError("Prepared audio is out of date. Run Prepare again.")
    elif track.processed_filepath and _same_audio_path(path, track.processed_filepath):
        # Older saved outputs stored the prepared path in both fields.
        source = next((t for t in session.tracks if t.filename == track.filename), None)
        if source is None or _same_audio_path(source.filepath, track.processed_filepath):
            raise ValueError("The routed source is unavailable. Apply Track Layout and Prepare again.")
        path = source.filepath
        source_track = source
    return prepared, path, source_track


def resolve_transfer_audio(session: SessionContext, track: TrackContext) -> TransferAudio:
    """Resolve and verify the selected output before creating a DAW track."""
    choice = session.config.get("_use_processed")
    prepared, path, source_track = _resolve_transfer_selection(session, track, choice)

    try:
        info = os.stat(path)
    except OSError as exc:
        raise ValueError(f"The selected audio file could not be opened. {path}") from exc
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"The selected audio path is not a file. {path}")
    signature = track.prepared_file_signature if prepared else source_track.source_file_signature
    revision = track.prepared_file_revision if prepared else source_track.source_file_revision
    if ((signature is not None and signature != (info.st_size, info.st_mtime_ns))
            or (revision is not None and revision != file_revision(path, info))):
        if prepared:
            raise ValueError("The prepared file has changed. Run Prepare again.")
        raise ValueError("The routed source file has changed. Reanalyze this track.")

    fader_db = 0.0
    if prepared and track.prepared_fader_db is not None:
        fader_db = track.prepared_fader_db
    elif prepared and is_legacy_baked_prepared_track(session, track):
        fader_db = _legacy_fader_db(session, track)
    if not isinstance(fader_db, (int, float)) or not math.isfinite(fader_db):
        raise ValueError("Invalid saved fader offset. Run Prepare again.")
    return TransferAudio(os.path.abspath(path), fader_db)


def _same_audio_path(first: str, second: str) -> bool:
    return os.path.normcase(os.path.realpath(first)) == os.path.normcase(os.path.realpath(second))


def _legacy_fader_db(session: SessionContext, track: TrackContext) -> float:
    """Read legacy normalization evidence, including skips saved only on the source."""
    proc_id = "bimodal_normalize"
    source = next((t for t in session.tracks if t.filename == track.filename), track)
    if (not session.config.get(f"{proc_id}_enabled", True)
            or proc_id in track.processor_skip or proc_id in source.processor_skip):
        return 0.0
    result = track.processor_results.get(proc_id) or source.processor_results.get(proc_id)
    if result is None or result.error or result.classification in INACTIVE_NORMALIZATION_CLASSIFICATIONS:
        return 0.0
    return result.data.get("fader_offset", 0.0)


class DawProcessor(ABC):
    """Abstract base for DAW integration processors.

    Each concrete subclass handles one DAW (e.g. ProToolsProcessor,
    DAWProjectProcessor).  The processor owns all communication logic
    internally — the ABC only defines the lifecycle contract.

    Execution model (Option B):
        transfer()/sync() build a list of DawCommand objects internally,
        execute them via processor-private dispatch, and return
        DawCommandResult objects.  Commands are plain data; the processor
        is the executor.

    Lifecycle (called by GUI/CLI, not Pipeline):
        1. configure(config)        — read ParamSpec values
        2. check_connectivity()     — verify DAW is reachable
        3. fetch(session)           — pull DAW state into session.daw_state
        4. transfer(session)        — initial full push to DAW
        5. sync(session)            — incremental delta push

    Ad-hoc commands (called by GUI tools, outside lifecycle):
        6. execute_commands(session, commands) — run externally-built commands
    """

    id: str = ""
    name: str = ""
    fader_ceiling_db: float = 12.0
    output_kind: str = "folder"
    is_bundle_output: bool = False
    output_file_filter: str = ""
    output_dialog_title: str = ""

    @property
    def supports_overwrite(self) -> bool:
        """Whether interactive Create may replace an existing destination."""
        return True

    def project_root_for_output_path(self, output_path: str) -> str:
        """Return the filesystem root (folder, bundle, or file) replaced on write."""
        clean = (output_path or "").strip()
        if not clean:
            return ""
        if self.output_kind == "file" or self.is_bundle_output:
            return clean
        from pathlib import Path

        target = Path(clean)
        has_parent = bool(target.anchor) or len(target.parts) > 1
        return str(target.parent) if has_parent else clean

    def validate_output_destination(
        self,
        session: SessionContext,
        output_path: str,
        *,
        replace_existing: bool = True,
    ) -> str | None:
        """Validate *output_path* against safety/template/source-audio/Batch rules (None when safe)."""
        del session, output_path, replace_existing
        return None

    def clip_gain_quant_margin_db(self, flat_config: Mapping[str, Any]) -> float:
        """Return integer clip-gain quantization margin (dB) reserved below fader ceiling."""
        from .daw_processors.config_specs import daw_clip_gain_quant_margin_db

        return daw_clip_gain_quant_margin_db(self.id, flat_config)

    @classmethod
    def config_params(cls) -> list[ParamSpec]:
        """Base returns the enabled toggle and project dir. Subclasses call super() + [...]."""
        return [
            ParamSpec(
                key=f"{cls.id}_enabled",
                type=bool,
                default=True,
                label="Enabled",
                description=(
                    "Whether this DAW processor is available for selection "
                    "in the toolbar. Disable if you never use this DAW."
                ),
            ),
            ParamSpec(
                key=f"{cls.id}_project_dir",
                type=str,
                default="",
                label="Project directory",
                description=(
                    f"Directory where newly created {cls.name} projects are saved. "
                    "Leave empty to prompt for a location each time."
                ),
                widget_hint="path_picker_folder",
            ),
        ]

    def configure(self, config: dict[str, Any]) -> None:
        """Read config values. Subclasses should call super().configure(config)."""
        self._enabled: bool = config.get(f"{self.id}_enabled", True)
        self._connected: bool = False
        self._project_dir: str = config.get(f"{type(self).id}_project_dir", "")

    @property
    def enabled(self) -> bool:
        """Whether this processor is available for selection."""
        return self._enabled

    @property
    def project_dir(self) -> str:
        """The directory where new projects should be created."""
        return self._project_dir

    @property
    def template_identity(self) -> tuple[str, ...]:
        """Identity of the template that owns fetched folders and assignments."""
        return (self.id,)

    @property
    def connected(self) -> bool:
        """Whether the last connectivity check succeeded."""
        return self._connected

    @abstractmethod
    def check_connectivity(self) -> tuple[bool, str]:
        """Test whether the DAW is reachable.

        Returns (ok, message).  For socket-based DAWs (Pro Tools PTSL)
        this checks the connection.  For file-based DAWs (DAWProject)
        this might validate the output path.
        """

    @abstractmethod
    def fetch(
        self,
        session: SessionContext,
        *,
        ignore_cache: bool = False,
    ) -> SessionContext:
        """Pull external state from the DAW into the session.

        Populates session.daw_state[self.id] with fetched data
        (routing folders, track list, colors, etc.).  The GUI can
        then display this data in the Session Setup panel.

        ``ignore_cache`` requests a fresh fetch when the processor has an
        internal cache. Processors without a cache can ignore it.
        """

    def default_output_path(self, session: SessionContext) -> str:
        """Compute the default destination path for this processor (pure, Qt-free).

        When ``project_dir`` is configured, processors resolve the destination
        directly inside it.  When empty, file/folder-based processors may fall
        back to a session-derived path (used in unattended batch mode) or
        return ``""``.
        """
        return ""

    def output_path_in_dir(self, parent_dir: str, session: SessionContext) -> str:
        """Compute the ``transfer()`` output path inside an explicit *parent_dir*."""
        base = parent_dir.strip()
        if self.output_kind == "file":
            default_path = self.default_output_path(session)
            if default_path and base:
                return os.path.join(base, os.path.basename(default_path))
            return default_path or base
        return base

    def preview_destination_path(self, parent_dir: str, session: SessionContext) -> str:
        """Return a human-readable destination path preview inside *parent_dir*."""
        return self.output_path_in_dir(parent_dir, session)

    @abstractmethod
    def transfer(
        self,
        session: SessionContext,
        output_path: str,
        progress_cb=None,
        close_when_done: bool = True,
    ) -> list[DawCommandResult]:
        """Initial full push of session data to the DAW.

        Parameters
        ----------
        session:
            The current session context.
        output_path:
            Explicit destination path for the output file (e.g.
            ``/path/to/session.dawproject``).  The caller is responsible
            for choosing this path — supervised callers show a file dialog;
            unsupervised (batch) callers derive it from track/session data.
        progress_cb:
            Optional ``(current, total, message)`` callback.

        Returns the list of DawCommandResult for this batch.
        """

    @abstractmethod
    def sync(self, session: SessionContext) -> list[DawCommandResult]:
        """Incremental update — send only what changed since last transfer.

        Compares current session state against the snapshot stored by
        transfer() (in session.daw_state[self.id]) and sends only the
        deltas.  Same internal dispatch as transfer().
        """

    @abstractmethod
    def execute_commands(
        self, session: SessionContext, commands: list[DawCommand],
    ) -> list[DawCommandResult]:
        """Execute ad-hoc commands built by the GUI/CLI.

        Same internal dispatch as transfer()/sync(), but the commands
        are constructed externally — e.g. a GUI color picker builds
        DawCommand("set_color", "Kick", {"color_name": "Red"}) and
        hands it to the processor.

        Results are appended to session.daw_command_log.
        """
