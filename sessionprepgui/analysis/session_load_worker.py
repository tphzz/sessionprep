"""Background QThread worker for non-blocking .spsession loading and peak preloading."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import os
import threading
from typing import Any

from PySide6.QtCore import QObject, QThread, Signal

from sessionpreplib.audio import discover_audio_files, discover_track
from sessionpreplib.models import TrackContext

from ..session.io import load_session as _load_session_file, restore_layout_sources
from ..waveform.peakcache import get_source_mtime, load_peaks, peak_source_key, peaks_path_for

_DEFAULT_SKIP_P1 = "sp_01_tracklayout"
_DEFAULT_SKIP_P2 = "sp_02_prepared"
_DEFAULT_PEAKS_DIR = "sp_peaks"


@dataclass(frozen=True)
class PreloadedSessionInputs:
    """Off-thread disk I/O results ready to commit on the GUI thread."""

    source_tracks: list[TrackContext]
    output_tracks: list[TrackContext] | None
    peak_cache: dict[str, Any]
    missing_peak_items: list[tuple[str, str, str]]
    seen_peak_keys: frozenset[str]


@dataclass(frozen=True)
class SessionLoadResult:
    """Completed payload emitted by :class:`SessionLoadWorker`."""

    generation: int
    path: str
    data: dict[str, Any]
    preloaded: PreloadedSessionInputs


def _discover_source_tracks_off_thread(
    directory: str,
    *,
    recursive: bool,
    skip_folders: set[str],
    cancelled: threading.Event,
    on_progress: Callable[[int, int], None],
) -> list[TrackContext]:
    rel_paths = list(discover_audio_files(directory, recursive=recursive, skip_folders=skip_folders))
    total = len(rel_paths)
    tracks: list[TrackContext] = []
    for idx, rel in enumerate(rel_paths, start=1):
        if cancelled.is_set():
            return []
        try:
            tc = discover_track(os.path.join(directory, rel))
            tc.filename = rel
            tracks.append(tc)
        except Exception:
            pass
        on_progress(idx, total)
    return tracks


def _rebuild_layout_outputs_off_thread(
    data: Mapping[str, Any],
    source_dir: str,
    layout_dir: str | None,
    prep_folder: str,
    cancelled: threading.Event,
) -> list[TrackContext] | None:
    if data.get("output_tracks"):
        return None
    topology = data.get("topology")
    if not layout_dir or not os.path.isdir(layout_dir) or topology is None:
        return None
    import soundfile as sf

    prep_dir = os.path.join(source_dir, prep_folder)
    manifest = data.get("transfer_manifest") or ()
    manifest_group = {e.output_filename: e.group for e in manifest}
    rebuilt: list[TrackContext] = []
    for entry in getattr(topology, "entries", ()):
        if cancelled.is_set():
            return None
        topo_path = os.path.join(layout_dir, entry.output_filename)
        if not os.path.isfile(topo_path):
            continue
        try:
            info = sf.info(topo_path)
        except Exception:
            continue
        proc_path = os.path.join(prep_dir, entry.output_filename)
        out_tc = TrackContext(
            filename=entry.output_filename,
            filepath=topo_path,
            audio_data=None,
            samplerate=info.samplerate,
            channels=info.channels,
            total_samples=info.frames,
            bitdepth=str(info.subtype_info) if hasattr(info, "subtype_info") else "",
            subtype=info.subtype,
            duration_sec=info.duration,
            processed_filepath=proc_path if os.path.isfile(proc_path) else None,
        )
        out_tc.group = manifest_group.get(entry.output_filename)
        rebuilt.append(out_tc)
    return rebuilt


def _collect_peak_candidates(
    groups: Sequence[tuple[Sequence[Any], str | None]],
    peaks_folder: str,
) -> tuple[list[tuple[str, str, str, str]], frozenset[str]]:
    candidates: list[tuple[str, str, str, str]] = []
    seen: set[str] = set()
    for tracks, directory in groups:
        if not directory:
            continue
        peaks_dir = os.path.join(directory, peaks_folder)
        for track in tracks:
            filepath = track.filepath or os.path.join(directory, track.filename)
            key = peak_source_key(filepath)
            if not key or key in seen:
                continue
            seen.add(key)
            candidates.append((key, filepath, track.filename, peaks_path_for(peaks_dir, os.path.abspath(filepath))))
    return candidates, frozenset(seen)


def _probe_single_peak(
    candidate: tuple[str, str, str, str],
    cancelled: threading.Event,
) -> tuple[str, str, str, str, Any | None, bool]:
    key, filepath, filename, peaks_path = candidate
    if cancelled.is_set():
        return key, filepath, filename, peaks_path, None, False
    if not os.path.isfile(filepath):
        return key, filepath, filename, peaks_path, None, False
    existing = load_peaks(peaks_path, expected_mtime=get_source_mtime(filepath))
    return key, filepath, filename, peaks_path, existing, True


def _preload_peaks_parallel(
    candidates: Sequence[tuple[str, str, str, str]],
    *,
    cancelled: threading.Event,
    on_progress: Callable[[int, int], None],
) -> tuple[dict[str, Any], list[tuple[str, str, str]]]:
    total = len(candidates)
    if total == 0:
        return {}, []
    peak_cache: dict[str, Any] = {}
    missing_by_index: dict[int, tuple[str, str, str]] = {}
    max_workers = min(8, os.cpu_count() or 4, total)
    done_count = 0
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        future_to_idx = {
            pool.submit(_probe_single_peak, cand, cancelled): idx
            for idx, cand in enumerate(candidates)
        }
        for future in as_completed(future_to_idx):
            if cancelled.is_set():
                break
            idx = future_to_idx[future]
            key, filepath, filename, peaks_path, existing, file_exists = future.result()
            if file_exists:
                if existing is not None:
                    peak_cache[key] = existing
                else:
                    missing_by_index[idx] = (filepath, filename, peaks_path)
            done_count += 1
            on_progress(done_count, total)
    missing = [missing_by_index[i] for i in sorted(missing_by_index)]
    return peak_cache, missing


class SessionLoadWorker(QThread):
    """Load and deserialize a ``.spsession`` file plus audio/peak metadata off the GUI thread."""

    progress_message = Signal(int, str)
    progress_value = Signal(int, int, int)
    completed = Signal(object)            # SessionLoadResult
    missing_source_dir = Signal(int, str) # (generation, source_dir)
    failed = Signal(int, str)             # (generation, error_message)

    def __init__(
        self,
        generation: int,
        path: str,
        app_config: Mapping[str, Any],
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.generation = generation
        self._path = path
        self._p1_folder = str(app_config.get("phase1_output_folder", _DEFAULT_SKIP_P1) or _DEFAULT_SKIP_P1)
        self._p2_folder = str(app_config.get("phase2_output_folder", _DEFAULT_SKIP_P2) or _DEFAULT_SKIP_P2)
        self._peaks_folder = str(app_config.get("peak_cache_folder", _DEFAULT_PEAKS_DIR) or _DEFAULT_PEAKS_DIR)
        self._cancelled = threading.Event()

    def cancel(self) -> None:
        """Signal cooperative cancellation to abort between files/stages."""
        self._cancelled.set()
        self.requestInterruption()

    def _is_cancelled(self) -> bool:
        return self._cancelled.is_set() or self.isInterruptionRequested()

    def _emit_scan_progress(self, cur: int, total: int) -> None:
        if not self._is_cancelled():
            self.progress_message.emit(self.generation, f"Scanning audio files ({cur}/{total})\u2026")
            self.progress_value.emit(self.generation, cur, max(total, 1))

    def _emit_peak_progress(self, cur: int, total: int) -> None:
        if not self._is_cancelled():
            self.progress_message.emit(self.generation, f"Loading waveform peaks ({cur}/{total})\u2026")
            self.progress_value.emit(self.generation, cur, max(total, 1))

    def run(self) -> None:
        try:
            self._run_stages()
        except Exception as exc:
            if not self._is_cancelled():
                self.failed.emit(self.generation, str(exc))

    def _run_stages(self) -> None:
        if self._is_cancelled():
            return
        self.progress_message.emit(self.generation, "Loading session file\u2026")
        data = _load_session_file(self._path)
        if self._is_cancelled():
            return

        source_dir = str(data["source_dir"])
        if not os.path.isdir(source_dir):
            self.missing_source_dir.emit(self.generation, source_dir)
            return

        skip_folders = {self._p1_folder, self._p2_folder, self._peaks_folder}
        source_tracks = _discover_source_tracks_off_thread(
            source_dir,
            recursive=bool(data.get("recursive_scan", False)),
            skip_folders=skip_folders,
            cancelled=self._cancelled,
            on_progress=self._emit_scan_progress,
        )
        if self._is_cancelled():
            return

        raw_layout_dir = restore_layout_sources(data, self._p1_folder)
        layout_dir = raw_layout_dir if (raw_layout_dir and os.path.isdir(raw_layout_dir)) else None
        rebuilt_outputs = _rebuild_layout_outputs_off_thread(
            data, source_dir, layout_dir, self._p2_folder, self._cancelled,
        )
        if self._is_cancelled():
            return

        candidates, seen_keys = _collect_peak_candidates(
            ((source_tracks, source_dir), (data.get("tracks") or (), layout_dir)),
            self._peaks_folder,
        )
        peak_cache, missing_peaks = _preload_peaks_parallel(
            candidates, cancelled=self._cancelled, on_progress=self._emit_peak_progress,
        )
        if self._is_cancelled():
            return

        preloaded = PreloadedSessionInputs(
            source_tracks=source_tracks,
            output_tracks=rebuilt_outputs,
            peak_cache=peak_cache,
            missing_peak_items=missing_peaks,
            seen_peak_keys=seen_keys,
        )
        self.completed.emit(SessionLoadResult(self.generation, self._path, data, preloaded))
