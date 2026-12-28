"""Own the selected File preview and discard obsolete background results."""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from PySide6.QtCore import QObject, Qt, Signal, Slot
from shiboken6 import isValid

from sessionpreplib.audio import get_window_samples
from ..state import WorkspaceState
from ..waveform.compute import WaveformLoadWorker
from ..waveform.peakcache import peak_source_key

if TYPE_CHECKING:
    from ..waveform.panel import WaveformPanel
    from .browser import ReportBrowser
    from .controller import TrackDetailController
    from .playback import PlaybackController


class RepairPreview(QObject):
    _CACHE_MAX_ENTRIES = 8
    _SPEC_LRU_MAX_ENTRIES = 20
    _BASE_WAVEFORM_KEYS = (
        "channels",
        "samplerate",
        "total_samples",
        "peak_sample",
        "peak_channel",
        "peak_db",
        "peak_amplitude",
        "rms_window_samples",
        "rms_max_sample",
        "rms_max_db",
        "rms_max_amplitude",
        "rms_cumsums",
    )
    _SPEC_LRU_KEYS = (
        "spec_db",
        "spec_freq",
        "spec_times",
        "spec_freq_scale",
        "inspection_band",
        "samplerate",
        "total_samples",
    )

    revalidate_repair_requested = Signal(object)  # TrackContext
    invalid_source_detected = Signal(object)      # TrackContext

    def __init__(
        self,
        state: WorkspaceState,
        panel: WaveformPanel,
        file_report: ReportBrowser,
        playback: PlaybackController,
        *,
        get_detail_ctrl: Callable[[], TrackDetailController],
        is_track_repair_pending: Callable[[str], bool],
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._state = state
        self.panel = panel
        self._file_report = file_report
        self._playback = playback
        self._get_detail_ctrl = get_detail_ctrl
        self._is_track_repair_pending = is_track_repair_pending
        self.track: Any = None
        self.recipe: Any = None
        self.audition: Any = None
        self.signature: Any = None
        self.pending_play: tuple[int, str, int | None] | None = None
        self.worker: Any = None
        self.generation = 0
        self.pending = False
        self.preserve_view = False
        self.displayed = False
        self._peak_preview_active = False
        self._streaming_view_initialized = False
        self._streaming_last_frac = -1.0
        self.cache: OrderedDict[tuple[Any, ...], Any] = OrderedDict()
        self._base_cache: dict[bool, dict[str, Any]] = {}
        self._spec_lru_cache: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()
        self._spec_lru_session: Any = None
        self.panel.audition_source_changed.connect(self._source_changed)
        self.panel.inspection_band_changed.connect(self.request)
        self.panel.preview_retry.connect(self.retry)

    def clear_session_spectrogram_cache(self) -> None:
        """Clear the session-scoped cross-track spectrogram LRU cache."""
        self._spec_lru_cache.clear()
        self._spec_lru_session = self._state.session

    def _evict_track_spec_lru(self, filepath: str | None) -> None:
        if not filepath:
            return
        stale = [k for k in self._spec_lru_cache if k and k[0] == filepath]
        for k in stale:
            self._spec_lru_cache.pop(k, None)

    def _spec_lru_key(
        self,
        track: Any,
        *,
        signature: Any,
        corrected: bool,
        band: str,
        n_fft: int,
        window: str,
        freq_scale: str,
    ) -> tuple[Any, ...] | None:
        if track is None or not getattr(track, "filepath", None) or signature is None:
            return None
        recipe = getattr(track, "repair_recipe", None)
        return (track.filepath, signature, recipe, bool(corrected), band, int(n_fft), str(window), str(freq_scale))

    def select(self, track: Any, *, refresh: bool = False) -> None:
        detail = self._get_detail_ctrl()
        if self._state.session is not self._spec_lru_session:
            self.clear_session_spectrogram_cache()
        if refresh and track is not None:
            self._evict_track_spec_lru(getattr(track, "filepath", None))
        changed = self.track is not track
        if changed or refresh or self.recipe != track.repair_recipe:
            self.clear_material()
            self.track = track
            self.recipe = track.repair_recipe
            if changed:
                self.displayed = False
                self.panel.set_corrected(False)
                self.panel.reset_mix_bands()
        self.panel.set_audition_available(
            self.recipe.active, "Enable a repair to audition the corrected source."
        )
        self._file_report.set_report_source(self.panel.corrected)
        self.panel.set_inspection_rate(track.samplerate)
        self.panel.update_play_mode_channels(track.channels)
        self.panel.set_content_available(True)
        if not self.displayed:
            detail.waveform_context_generation = None
            detail.update_time_label(0)
        detail.waveform_unavailable_generation = None
        self._peak_preview_active = False if refresh else self._try_show_peak_preview(track)
        detail.refresh_waveform_issues()
        self.request()

    def _try_show_peak_preview(self, track: Any) -> bool:
        """Render cached mipmap peaks immediately while full audio loads off-thread."""
        if (
            self.displayed
            or self.panel.corrected
            or self._is_track_repair_pending(track.filename)
            or self.panel.waveform._display_mode == "spectrogram"
            or getattr(track, "status", None) != "OK"
        ):
            return False
        key = peak_source_key(getattr(track, "filepath", None))
        peak_data = self._state.peak_cache.get(key) if key else None
        if peak_data is None:
            return False
        ready = self.panel.waveform.set_preview_mode(
            track.channels, track.total_samples, track.samplerate, peak_data
        )
        if ready:
            self._get_detail_ctrl().waveform_context_generation = self._file_report.context_generation
        return bool(ready)

    def clear_material(self) -> None:
        self.generation += 1
        self.pending = False
        self._peak_preview_active = False
        if self.worker is not None:
            self.worker.cancel()
        self.audition = None
        self.signature = None
        self.pending_play = None
        self.cache.clear()
        self._base_cache.clear()
        self.panel.set_spectrogram_progress(None)

    @Slot(bool)
    def _source_changed(self, corrected: bool) -> None:
        if self.track is not None and self.track is self._state.current_track:
            detail = self._get_detail_ctrl()
            detail.pending_detector_visualization = None
            self._file_report.set_report_source(corrected)
            detail.refresh_waveform_issues()
            self.request()

    def planning(self) -> None:
        track = self.track
        current = self._state.current_track
        if track is None or current is None or track is not current:
            return
        self.clear_material()
        if not (current.repair_recipe.active or current._cache.get("repair_verification_pending")):
            self.panel.set_audition_available(False, "Enable a repair to audition the corrected source.")
            self._file_report.set_report_source(False)
        if self._playback.is_playing:
            self.panel.waveform.set_cursor(self._playback.current_sample())
            self._playback.stop()
        self.panel.play_btn.setEnabled(False)
        self.panel.stop_btn.setEnabled(False)
        self.panel.waveform.set_loading(True, preserve_view=self.displayed)
        self.panel.set_spectrogram_progress(None)
        self.panel.set_preview_notice("Updating repair preview…")

    @Slot()
    def retry(self) -> None:
        if self.track is self._state.current_track and self.track is not None:
            if self.track._cache.get("repair_error"):
                self.revalidate_repair_requested.emit(self.track)
            else:
                self.select(self.track, refresh=True)

    def play(self, sample: int, mode: str, channel: int | None) -> None:
        if self.audition is None:
            return
        self.pending_play = (sample, mode, channel)
        self.request(update_plot=False)

    @Slot()
    def request(self, *, update_plot: bool = True) -> None:
        track = self.track
        current = self._state.current_track
        if track is None or current is None or track is not current:
            return
        if self._is_track_repair_pending(current.filename):
            self.planning()
            return
        self.generation += 1
        self.pending = True
        self.preserve_view = self.displayed
        if self.panel.corrected or self.panel.waveform._display_mode == "spectrogram":
            self._peak_preview_active = False
        if update_plot and not (self._peak_preview_active and not self.displayed):
            self.panel.waveform.set_loading(True, preserve_view=self.preserve_view)
        if self.audition is None:
            self.panel.set_preview_notice()
            self.panel.play_btn.setEnabled(False)
        if self.worker is not None:
            self.worker.cancel()
        else:
            self._start()

    def _lookup_spec_lru(self, band: str, cached: Any) -> dict[str, Any] | None:
        waveform = self.panel.waveform
        spec_sig = self.signature if self.signature is not None else getattr(self.track, "source_file_signature", None)
        lru_key = self._spec_lru_key(
            self.track,
            signature=spec_sig,
            corrected=self.panel.corrected,
            band=band,
            n_fft=waveform.spec_n_fft,
            window=waveform.spec_window,
            freq_scale=waveform.spec_freq_scale,
        )
        if lru_key is None or cached is not None:
            return None
        hit = self._spec_lru_cache.get(lru_key)
        if hit is not None:
            self._spec_lru_cache.move_to_end(lru_key)
        return hit

    def _store_spec_lru(self, worker: Any, result: dict[str, Any]) -> None:
        if result.get("spec_db") is None:
            return
        sig = worker.source_signature or getattr(worker.track, "source_file_signature", None)
        lru_key = self._spec_lru_key(
            worker.track,
            signature=sig,
            corrected=worker.corrected,
            band=worker.band,
            n_fft=worker._spec_n_fft,
            window=worker._spec_window,
            freq_scale=result.get("spec_freq_scale", worker._spec_freq_scale),
        )
        if lru_key is None:
            return
        self._spec_lru_cache[lru_key] = {k: result[k] for k in self._SPEC_LRU_KEYS if k in result}
        self._spec_lru_cache.move_to_end(lru_key)
        while len(self._spec_lru_cache) > self._SPEC_LRU_MAX_ENTRIES:
            self._spec_lru_cache.popitem(last=False)

    def _start(self) -> None:
        waveform = self.panel.waveform
        self.pending = False
        self._streaming_view_initialized = False
        self._streaming_last_frac = -1.0
        spectrogram = waveform._display_mode == "spectrogram"
        band = self.panel.inspection_band if spectrogram else "full"
        win = get_window_samples(self.track, self._state.flat_config().get("window", 400))
        key = (
            self.panel.corrected,
            spectrogram,
            band,
            waveform.spec_n_fft,
            waveform.spec_window,
            waveform.spec_freq_scale,
            win,
        )
        cached = self.cache.get(key)
        if cached is not None:
            self.cache.move_to_end(key)
        base = self._base_cache.get(self.panel.corrected)
        if base is not None and base.get("rms_window_samples") != min(win, base["total_samples"]):
            base = None
        cached_spec = self._lookup_spec_lru(band, cached) if spectrogram else None
        if cached_spec is not None:
            waveform.set_cached_spectrogram(cached_spec, preserve_view=self.preserve_view)
            self.panel.set_spectrogram_progress(None)
        else:
            self.panel.set_spectrogram_progress(0.0 if (spectrogram and cached is None) else None)
        worker_cls: Any = WaveformLoadWorker
        worker: Any = worker_cls(
            None,
            self.track.samplerate,
            win,
            spec_n_fft=waveform.spec_n_fft,
            spec_window=waveform.spec_window,
            spec_freq_scale=waveform.spec_freq_scale,
            compute_spectrogram=spectrogram,
            preview_track=self.track,
            audition=self.audition,
            corrected=self.panel.corrected,
            band=band,
            cached=cached,
            base_waveform=base,
            cached_spec=cached_spec,
            source_signature=self.signature,
            parent=self,
        )
        self.worker = worker
        worker.generation = self.generation
        worker.key = key
        worker.source_ready.connect(self._source_ready, Qt.ConnectionType.QueuedConnection)
        worker.spectrogram_progress.connect(self._on_spec_progress, Qt.ConnectionType.QueuedConnection)
        worker.completed.connect(self._ready, Qt.ConnectionType.QueuedConnection)
        worker.failed.connect(self._failed, Qt.ConnectionType.QueuedConnection)
        worker.settled.connect(self._settled, Qt.ConnectionType.QueuedConnection)
        worker.start()

    def _current(self, worker: Any) -> bool:
        track = self._state.current_track
        return (
            worker is self.worker
            and worker.generation == self.generation
            and track is not None
            and worker.track is track
            and worker.recipe == track.repair_recipe
            and self._get_detail_ctrl().visualization_context_is_current()
        )

    @Slot()
    def _source_ready(self) -> None:
        """Audio can switch as soon as validated, even if the plot is still rendering."""
        worker: Any = self.sender()
        if not self._current(worker):
            return
        self.audition = worker.audition
        self.signature = worker.source_signature
        self._playback.set_audition_source(worker.corrected)
        if self.pending_play is not None:
            sample, mode, channel = self.pending_play
            self.pending_play = None
            self._playback.play(
                self.audition.original,
                self.audition.sample_rate,
                sample,
                mode=mode,
                channel=channel,
                audition=self.audition,
                corrected=worker.corrected,
                mono_fold=self.panel.mono_fold,
                mix_bands=self.panel.mix_band_state,
                loop_range=self.panel.effective_loop_samples(),
            )
        detail_ctrl = self._get_detail_ctrl()
        playing = self._playback.is_playing and detail_ctrl.is_phase_active()
        self.panel.set_content_available(True)
        self.panel.play_btn.setEnabled(not playing)
        self.panel.stop_btn.setEnabled(playing)
        pad = self.audition.monitor_gain_db
        self.panel.set_preview_notice(f"Monitor pad {pad:.1f} dB · both sources" if pad else "")

    @Slot(float, object, object)
    def _on_spec_progress(self, fraction: float, partial_db: Any, meta: Any) -> None:
        worker: Any = self.sender()
        if not self._current(worker):
            return
        if self.panel.waveform._display_mode != "spectrogram":
            return
        clamped = max(0.0, min(1.0, float(fraction)))
        if clamped < self._streaming_last_frac:
            return
        self._streaming_last_frac = clamped
        self.panel.set_spectrogram_progress(clamped)
        if partial_db is not None and isinstance(meta, dict):
            preserve = self.preserve_view or self._streaming_view_initialized
            self.panel.waveform.set_streaming_spectrogram(
                partial_db, meta, clamped, preserve_view=preserve
            )
            self._streaming_view_initialized = True

    @Slot(object)
    def _ready(self, result: Any) -> None:
        worker: Any = self.sender()
        if not self._current(worker):
            return
        preserve = self.preserve_view or self._streaming_view_initialized
        self._streaming_view_initialized = False
        self._streaming_last_frac = -1.0
        self.panel.set_spectrogram_progress(None)
        cached = self.cache.get(worker.key)
        if cached is result and not self.panel.waveform.is_loading:
            # Play and seek validate the file even when this plot is already visible.
            return
        if all(k in result for k in self._BASE_WAVEFORM_KEYS):
            self._base_cache[worker.corrected] = {k: result[k] for k in self._BASE_WAVEFORM_KEYS}
        self._store_spec_lru(worker, result)
        self.cache[worker.key] = result
        self.cache.move_to_end(worker.key)
        while len(self.cache) > self._CACHE_MAX_ENTRIES:
            self.cache.popitem(last=False)
        self._peak_preview_active = False
        self._get_detail_ctrl().on_waveform_loaded(result, self.track, preserve_view=preserve)
        self.displayed = True

    @Slot(str)
    def _failed(self, detail: str) -> None:
        worker: Any = self.sender()
        if not self._current(worker):
            return
        self.panel.set_spectrogram_progress(None)
        self._evict_track_spec_lru(getattr(worker.track, "filepath", None))
        detail_ctrl = self._get_detail_ctrl()
        self.audition = None
        self.pending_play = None
        self.cache.clear()
        self._base_cache.clear()
        self.panel.set_spectrogram_progress(None)
        if detail_ctrl.is_phase_active():
            self._playback.stop()
        self._peak_preview_active = False
        self.panel.waveform.set_unavailable()
        detail_ctrl.pending_detector_visualization = None
        detail_ctrl.waveform_context_generation = None
        detail_ctrl.waveform_unavailable_generation = self._file_report.context_generation
        self.panel.set_content_available(False)
        self.panel.set_preview_notice(f"Preview unavailable · {detail}", retry=True)
        if worker.invalid_source and (self.track.repair_recipe.active or self.track.corrected_analysis):
            self.track.corrected_analysis = None
            self.track._cache["repair_error"] = detail
            self.invalid_source_detected.emit(self.track)

    @Slot()
    def _settled(self) -> None:
        worker: Any = self.sender()
        if worker is not self.worker:
            return
        worker.wait()
        self.worker = None
        worker.deleteLater()
        if self.pending:
            self._start()

    def close(self) -> None:
        self.clear_material()
        self.clear_session_spectrogram_cache()
        worker = self.worker
        self.worker = None
        if worker is not None and (not isinstance(worker, QObject) or isValid(worker)):
            worker.wait()
