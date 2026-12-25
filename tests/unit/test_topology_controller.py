"""Isolated unit tests for TopologyController (Phase 1 Track Layout)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import soundfile as sf
from PySide6.QtWidgets import QWidget

from sessionpreplib.audio import load_track
from sessionpreplib.models import SessionContext
from sessionpreplib.topology import ChannelRoute, TopologyEntry, TopologyMapping, TopologySource
from sessionprepgui.settings import build_defaults
from sessionprepgui.state import WorkspaceState
from sessionprepgui.topology import TopologyController


class _StubShell:
    def __init__(self) -> None:
        self.parent_widget = QWidget()
        self.status_messages: list[str] = []
        self.status_prompts: list[dict[str, object]] = []
        self.prompt_dismissals: int = 0
        self.progress_events: list[tuple[str, object]] = []
        self.enabled_phases: dict[int, bool] = {}
        self.switched_phases: list[int] = []

    def show_status(self, message: str) -> None:
        self.status_messages.append(message)

    def show_status_prompt(
        self,
        prefix: str,
        highlight: str,
        suffix: str,
        *,
        tooltip: str,
        on_accept,
        on_cancel=None,
        accept_label: str = "Overwrite",
        cancel_label: str = "Cancel",
        accept_description: str = "",
        cancel_description: str = "",
        return_focus_widget=None,
    ) -> None:
        self.status_prompts.append(
            {
                "text": f"{prefix}{highlight}{suffix}",
                "tooltip": tooltip,
                "on_accept": on_accept,
                "on_cancel": on_cancel,
                "accept_label": accept_label,
                "cancel_label": cancel_label,
                "accept_description": accept_description,
                "cancel_description": cancel_description,
                "return_focus_widget": return_focus_widget,
            }
        )

    def dismiss_status_prompt(
        self, *, status_message: str | None = None, restore_focus: bool = False
    ) -> None:
        self.prompt_dismissals += 1
        if status_message is not None:
            self.status_messages.append(status_message)

    def progress_start(self, text: str, *, owner=None) -> None:
        self.progress_events.append(("start", text))

    def progress_message(self, text: str) -> None:
        self.progress_events.append(("message", text))

    def progress_value(self, current: int, total: int) -> None:
        self.progress_events.append(("value", (current, total)))

    def progress_finish(self, text: str) -> None:
        self.progress_events.append(("finish", text))

    def progress_fail(self, text: str) -> None:
        self.progress_events.append(("fail", text))

    def clear_progress(self) -> None:
        self.progress_events.append(("clear", None))

    def set_phase_enabled(self, phase_index: int, enabled: bool) -> None:
        self.enabled_phases[phase_index] = enabled

    def switch_to_phase(self, phase_index: int) -> None:
        self.switched_phases.append(phase_index)

    def current_phase(self) -> int:
        return 0

    def is_phase_enabled(self, phase_index: int) -> bool:
        return self.enabled_phases.get(phase_index, False)

    def register_phase_progress_layout(self, phase_index: int, layout) -> None:
        pass

    def dialog_parent(self) -> QWidget:
        return self.parent_widget

    def is_batch_mode(self) -> bool:
        return False

    def is_closing_after_daw(self) -> bool:
        return False

    def resume_close_after_daw(self) -> None:
        pass

    def set_window_title(self, title: str) -> None:
        pass


class _StubPlayback:
    def __init__(self) -> None:
        self.is_playing = False
        self.play_start_sample = 0

    def play(self, *args, **kwargs) -> None:
        self.is_playing = True

    def stop(self) -> None:
        self.is_playing = False


def test_topology_controller_stale_multi_request_discarded(_font_app):
    state = WorkspaceState(config=build_defaults())
    shell = _StubShell()
    ctrl = TopologyController(state, shell, _StubPlayback())
    try:
        first = ctrl.begin_waveform_request("input-file", peak_path="old.wav")
        second = ctrl.begin_waveform_request("input-multi", file_count=2)
        assert second == first + 1
        assert ctrl.wf_peak_path is None
        assert not ctrl.is_current_waveform_request(first)
        assert ctrl.is_current_waveform_request(second)

        sentinel = object()
        ctrl.multi_worker = sentinel
        ctrl.on_multi_done([], [], 48000, [], first)
        assert ctrl.multi_worker is sentinel
        assert ctrl.cached_audio is None
    finally:
        ctrl.dispose()
        ctrl.page.deleteLater()
        shell.parent_widget.deleteLater()
        _font_app.processEvents()


def test_topology_controller_populate_and_edit_invalidates_downstream(_font_app, tmp_path):
    wav = tmp_path / "kick.wav"
    sf.write(wav, np.zeros(4800), 48000)
    track = load_track(str(wav))
    track.filename = "kick.wav"

    state = WorkspaceState(config=build_defaults())
    state.source_dir = str(tmp_path)
    state.topology_dir = str(tmp_path / "sp_01_tracklayout")
    state.topo_source_tracks = [track]
    state.session = SessionContext(tracks=[track], config={})

    shell = _StubShell()
    ctrl = TopologyController(state, shell, _StubPlayback())
    edited_events: list[bool] = []
    ctrl.topology_edited.connect(lambda: edited_events.append(True))
    try:
        ctrl.populate()
        assert state.topo_topology is not None
        assert ctrl.page.apply_action.isEnabled()
        assert "1 input" in ctrl.page.status_label.text()

        ctrl.notify_topology_changed()
        assert state.topology_dir is None
        assert shell.enabled_phases[1] is False
        assert shell.enabled_phases[2] is False
        assert edited_events == [True]
    finally:
        ctrl.dispose()
        ctrl.page.deleteLater()
        shell.parent_widget.deleteLater()
        _font_app.processEvents()


def test_topology_controller_apply_error_recovers_ui(_font_app, tmp_path):
    state = WorkspaceState(config=build_defaults())
    state.source_dir = str(tmp_path)
    state.session = SessionContext(tracks=[], config={})
    state.topo_topology = TopologyMapping(
        [TopologyEntry("a.wav", 1, [TopologySource("a.wav", [ChannelRoute(0, 0, 1.0)])])]
    )

    shell = _StubShell()
    ctrl = TopologyController(state, shell, _StubPlayback())
    try:
        fake_worker = SimpleNamespace(wait=lambda: None)
        ctrl.apply_worker = fake_worker
        ctrl.page.apply_action.setEnabled(False)
        ctrl._on_apply_error(fake_worker, "disk full")
        assert ctrl.apply_worker is None
        assert ctrl.page.apply_action.isEnabled()
        assert ("fail", "disk full") in shell.progress_events
        assert "Apply topology error: disk full" in shell.status_messages
    finally:
        ctrl.dispose()
        ctrl.page.deleteLater()
        shell.parent_widget.deleteLater()
        _font_app.processEvents()


def test_topology_controller_preview_workers_delete_later_after_completion(_font_app, tmp_path):
    from PySide6.QtCore import QThread
    from sessionprepgui.analysis.worker import AudioLoadWorker

    wav = tmp_path / "kick.wav"
    sf.write(wav, np.sin(np.linspace(0, 10, 4800)), 48000)
    track = load_track(str(wav))
    track.filename = "kick.wav"
    track.audio_data = None

    state = WorkspaceState(config=build_defaults())
    state.source_dir = str(tmp_path)
    state.topo_source_tracks = [track]
    state.session = SessionContext(tracks=[track], config={})

    shell = _StubShell()
    ctrl = TopologyController(state, shell, _StubPlayback())
    try:
        ctrl.load_input_waveform("kick.wav")
        worker = ctrl.audio_worker
        assert isinstance(worker, AudioLoadWorker)
        assert worker.wait(5000)
        for _ in range(10):
            _font_app.processEvents()
        for child in list(ctrl.findChildren(QThread)):
            assert child.wait(5000)
        from PySide6.QtCore import QEvent
        for _ in range(10):
            _font_app.processEvents()
            _font_app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        # Finished workers must be deleted via QThread.finished -> deleteLater(),
        # not retained as dead QThread children holding PCM buffers.
        assert ctrl.findChildren(QThread) == []
    finally:
        ctrl.dispose()
        ctrl.page.deleteLater()
        shell.parent_widget.deleteLater()
        _font_app.processEvents()


def test_topology_controller_waveform_failed_clears_worker_and_loading(_font_app):
    state = WorkspaceState(config=build_defaults())
    shell = _StubShell()
    ctrl = TopologyController(state, shell, _StubPlayback())
    try:
        rid = ctrl.begin_waveform_request("input-file", description="bad.wav")
        bad_audio = np.full(1024, np.nan, dtype=np.float64)
        ctrl.show_waveform(bad_audio, 48000, request_id=rid)
        worker = ctrl.wf_worker
        assert worker is not None
        assert worker.wait(5000)
        for _ in range(10):
            _font_app.processEvents()
        assert ctrl.wf_worker is None
        assert not ctrl.page.wf_panel.waveform.is_loading
        assert any("Waveform error:" in msg for msg in shell.status_messages)
    finally:
        ctrl.dispose()
        ctrl.page.deleteLater()
        shell.parent_widget.deleteLater()
        _font_app.processEvents()


def test_compose_entry_peaks_matches_exact_routed_audio_and_rejects_summed():
    from sessionprepgui.waveform.peakcache import build_peaks, compose_entry_peaks
    from sessionpreplib.topology import (
        ChannelRoute,
        TopologyEntry,
        TopologySource,
        passthrough_routes,
        resolve_entry_audio,
        sum_to_mono,
    )

    rng = np.random.default_rng(7)
    stereo = (rng.standard_normal((2000, 2)) * 0.25).astype(np.float64)
    # All-positive partial-tail (1100 % 256 != 0) & exact-multiple (1024 % 256 == 0)
    partial_tail = np.full(1100, 0.5, dtype=np.float64)
    exact_mult = np.full(1024, 0.5, dtype=np.float64)
    p_stereo = build_peaks(stereo, 48000)
    p_partial = build_peaks(partial_tail, 48000)
    p_exact = build_peaks(exact_mult, 48000)
    peaks_map = {"stereo.wav": p_stereo, "partial.wav": p_partial, "exact.wav": p_exact}
    audio_map = {
        "stereo.wav": (stereo, 48000),
        "partial.wav": (partial_tail, 48000),
        "exact.wav": (exact_mult, 48000),
    }

    # 1:1 passthrough returns the cached PeakData directly
    pass_entry = TopologyEntry("stereo.wav", 2, [TopologySource("stereo.wav", passthrough_routes(2))])
    assert compose_entry_peaks(pass_entry, peaks_map) is p_stereo

    # Merge + polarity flip + partial-tail zero-clamp + exact-multiple non-clamp
    routed_entry = TopologyEntry(
        "merged.wav",
        3,
        [
            TopologySource("stereo.wav", [ChannelRoute(1, 0, gain=-0.5)]),
            TopologySource("partial.wav", [ChannelRoute(0, 1, gain=1.0)]),
            TopologySource("exact.wav", [ChannelRoute(0, 2, gain=1.0)]),
        ],
    )
    composed = compose_entry_peaks(routed_entry, peaks_map)
    expected = build_peaks(resolve_entry_audio(routed_entry, audio_map), 48000)
    assert composed is not None
    assert (composed.channels, composed.total_samples, composed.samplerate) == (
        expected.channels, expected.total_samples, expected.samplerate,
    )
    for got_lvl, exp_lvl in zip(composed.levels, expected.levels):
        assert got_lvl.samples_per_bin == exp_lvl.samples_per_bin
        np.testing.assert_allclose(got_lvl.data, exp_lvl.data, atol=1e-6)
    # Partial tail bin [1024:1100) padded with 0.0 clamps min to 0.0; exact bin [768:1024) stays 0.5
    assert float(composed.levels[0].data[4, 1, 0]) == 0.0
    assert float(composed.levels[0].data[3, 2, 0]) == 0.5

    # Rejects summed target, SR mismatch, mip mismatch, out-of-range route, and non-finite gain
    assert compose_entry_peaks(TopologyEntry("s.wav", 1, [TopologySource("stereo.wav", sum_to_mono(2))]), peaks_map) is None
    sr_peaks = {"a.wav": p_stereo, "b.wav": build_peaks(partial_tail, 44100)}
    assert compose_entry_peaks(
        TopologyEntry("m.wav", 2, [TopologySource("a.wav", [ChannelRoute(0, 0)]), TopologySource("b.wav", [ChannelRoute(0, 1)])]),
        sr_peaks,
    ) is None
    mip_peaks = {"a.wav": p_stereo, "b.wav": build_peaks(np.full(512, 0.2), 48000)}
    assert compose_entry_peaks(
        TopologyEntry("m.wav", 2, [TopologySource("a.wav", [ChannelRoute(0, 0)]), TopologySource("b.wav", [ChannelRoute(0, 1)])]),
        mip_peaks,
    ) is None
    assert compose_entry_peaks(TopologyEntry("o.wav", 1, [TopologySource("stereo.wav", [ChannelRoute(5, 0)])]), peaks_map) is None
    assert compose_entry_peaks(TopologyEntry("g.wav", 1, [TopologySource("stereo.wav", [ChannelRoute(0, 0, gain=float("nan"))])]), peaks_map) is None


def test_phase1_output_waveform_uses_instant_peak_preview_and_skips_stft_in_waveform_mode(_font_app, tmp_path):
    from sessionprepgui.waveform.peakcache import build_peaks, peak_source_key
    from sessionpreplib.topology import ChannelRoute, TopologyEntry, TopologyMapping, TopologySource

    sr = 48000
    t = np.linspace(0, 0.2, int(sr * 0.2), endpoint=False)
    stereo = np.column_stack([np.sin(2 * np.pi * 220 * t), np.cos(2 * np.pi * 440 * t)])
    wav = tmp_path / "drums.wav"
    sf.write(wav, stereo, sr)
    track = load_track(str(wav))
    track.filename = "drums.wav"
    track.audio_data = None

    state = WorkspaceState(config=build_defaults())
    state.source_dir = str(tmp_path)
    state.topo_source_tracks = [track]
    state.session = SessionContext(tracks=[track], config={})
    state.peak_cache[peak_source_key(str(wav))] = build_peaks(stereo, sr)
    state.topo_topology = TopologyMapping(entries=[
        TopologyEntry("drums.wav", 2, [TopologySource("drums.wav", [ChannelRoute(0, 0), ChannelRoute(1, 1)])]),
        TopologyEntry("drums_R.wav", 1, [TopologySource("drums.wav", [ChannelRoute(1, 0)])]),
    ])

    shell = _StubShell()
    ctrl = TopologyController(state, shell, _StubPlayback())
    try:
        for out_name, expected_ch in (("drums.wav", 2), ("drums_R.wav", 1)):
            ctrl.load_output_waveform(out_name)
            wf = ctrl.page.wf_panel.waveform
            # Instant preview is visible immediately before background decode completes
            assert not wf.is_loading
            assert wf._num_channels == expected_ch
            assert wf._wf_renderer._peak_data is not None

            for worker_attr in ("resolve_worker", "wf_worker"):
                worker = getattr(ctrl, worker_attr)
                if worker is not None:
                    assert worker.wait(5000)
                for _ in range(10):
                    _font_app.processEvents()

            # In waveform mode, STFT spectrogram is skipped and peaks remain attached
            assert wf._spec_renderer._spec_db is None
            assert wf._wf_renderer._peak_data is not None
            assert ctrl.page.wf_panel.play_btn.isEnabled()

        # Switching to spectrogram mode computes STFT lazily on demand
        ctrl.page.wf_panel.spec_action.trigger()
        for _ in range(5):
            _font_app.processEvents()
        if ctrl.wf_worker is not None:
            assert ctrl.wf_worker.wait(5000)
            for _ in range(10):
                _font_app.processEvents()
        assert ctrl.page.wf_panel.waveform._spec_renderer._spec_db is not None
    finally:
        ctrl.dispose()
        ctrl.page.deleteLater()
        shell.parent_widget.deleteLater()
        _font_app.processEvents()


def test_resolve_entry_audio_passthrough_returns_independent_float64_copy_and_dedupes_reads(tmp_path, monkeypatch):
    from sessionprepgui.analysis.worker import TopoAudioResolveWorker
    from sessionpreplib.topology import ChannelRoute, TopologyEntry, TopologySource, passthrough_routes, resolve_entry_audio

    src_arr = np.array([[0.25, -0.5], [0.5, -0.25]], dtype=np.float32)
    entry = TopologyEntry("out.wav", 2, [TopologySource("in.wav", passthrough_routes(2))])
    resolved = resolve_entry_audio(entry, {"in.wav": (src_arr, 48000)})
    assert resolved.dtype == np.float64 and resolved.flags.c_contiguous
    np.testing.assert_allclose(resolved, src_arr.astype(np.float64))
    resolved[0, 0] = 0.99
    assert float(src_arr[0, 0]) == 0.25

    wav = tmp_path / "dup.wav"
    sf.write(wav, src_arr, 48000)
    read_calls = 0
    orig_read = sf.read

    def counting_read(*args, **kwargs):
        nonlocal read_calls
        read_calls += 1
        return orig_read(*args, **kwargs)

    monkeypatch.setattr(sf, "read", counting_read)
    dup_entry = TopologyEntry(
        "dup_out.wav",
        2,
        [
            TopologySource("dup.wav", [ChannelRoute(0, 0)]),
            TopologySource("dup.wav", [ChannelRoute(1, 1)]),
        ],
    )
    worker = TopoAudioResolveWorker(dup_entry, str(tmp_path))
    worker.run()
    assert read_calls == 1

    # Mono (N, 1) passthrough squeezes to C-contiguous 1-D float64
    mono_2d = np.array([[0.1], [-0.2], [0.3]], dtype=np.float32)
    mono_res = resolve_entry_audio(
        TopologyEntry("m.wav", 1, [TopologySource("m.wav", passthrough_routes(1))]),
        {"m.wav": (mono_2d, 48000)},
    )
    assert mono_res.ndim == 1 and mono_res.dtype == np.float64 and mono_res.flags.c_contiguous
    assert resolve_entry_audio(TopologyEntry("empty.wav", 2, []), {}).shape == (0, 2)


def test_phase1_preview_guards_stale_cache_spectrogram_race_topology_edit_and_async_peaks(_font_app, tmp_path):
    from sessionprepgui.waveform.peakcache import build_peaks, peak_source_key
    from sessionpreplib.topology import ChannelRoute, TopologyEntry, TopologyMapping, TopologySource

    sr = 48000
    a_sig = np.full((2048, 2), 0.25, dtype=np.float64)
    b_sig = np.full((2048, 2), 0.5, dtype=np.float64)
    wav_a, wav_b = tmp_path / "a.wav", tmp_path / "b.wav"
    sf.write(wav_a, a_sig, sr)
    sf.write(wav_b, b_sig, sr)
    t_a, t_b = load_track(str(wav_a)), load_track(str(wav_b))
    t_a.filename, t_b.filename = "a.wav", "b.wav"
    t_a.audio_data = t_b.audio_data = None
    key_a, key_b = peak_source_key(str(wav_a)), peak_source_key(str(wav_b))

    state = WorkspaceState(config=build_defaults())
    state.source_dir = str(tmp_path)
    state.topo_source_tracks = [t_a, t_b]
    state.session = SessionContext(tracks=[t_a, t_b], config={})
    state.peak_cache[key_a] = build_peaks(a_sig, sr)
    state.topo_topology = TopologyMapping(entries=[
        TopologyEntry("a.wav", 2, [TopologySource("a.wav", [ChannelRoute(0, 0), ChannelRoute(1, 1)])]),
        TopologyEntry("b_mono.wav", 1, [TopologySource("b.wav", [ChannelRoute(0, 0)])]),
    ])
    shell = _StubShell()
    ctrl = TopologyController(state, shell, _StubPlayback())
    try:
        # 1. Input preview survives topology edit without breaking Play/Spectrogram cache
        ctrl._selected_side = "input"
        ctrl.cached_audio = (str(wav_a), a_sig, a_sig, sr)
        ctrl.notify_topology_changed()
        assert ctrl.cached_audio is not None and ctrl.cached_audio[0] == str(wav_a)

        # 2. Switching to b_mono.wav clears stale cached_audio; mid-flight Spectrogram switch does not paint Track A
        ctrl.load_output_waveform("b_mono.wav")
        assert ctrl.cached_audio is None
        assert ctrl._wf_pending_output_keys == frozenset({key_b})
        # Unrelated peak completion is ignored
        ctrl.on_peak_file_done(key_a, state.peak_cache[key_a])
        assert ctrl._wf_pending_output_entry is not None
        # Matching peak completion populates composed peak preview
        state.peak_cache[key_b] = build_peaks(b_sig, sr)
        ctrl.on_peak_file_done(key_b, state.peak_cache[key_b])
        assert ctrl._wf_pending_output_entry is None and ctrl._wf_composed_peaks is not None
        # Mid-flight switch to Spectrogram enters loading cleanly without launching stale Track A
        if ctrl.resolve_worker is not None:
            ctrl._on_display_mode_changed("spectrogram")
            assert ctrl.page.wf_panel.waveform.is_loading
            assert ctrl.wf_worker is None
        for attr in ("resolve_worker", "wf_worker"):
            w = getattr(ctrl, attr)
            if w is not None:
                assert w.wait(5000)
            for _ in range(10):
                _font_app.processEvents()

        # 3. Loading an output while already in Spectrogram mode keeps loading state (no premature preview flash)
        ctrl.page.wf_panel.spec_action.trigger()
        ctrl.load_output_waveform("a.wav")
        assert ctrl.page.wf_panel.waveform.is_loading
        assert not ctrl._wf_preview_ready

        # 4. Empty output selection after topology edit resets waveform request & pending peak state
        ctrl._selected_side = "output"
        ctrl.page.output_tree.clearSelection()
        ctrl.notify_topology_changed()
        assert ctrl.wf_peak_path is None
        assert ctrl._wf_composed_peaks is None
        assert ctrl._wf_pending_output_entry is None
    finally:
        ctrl.dispose()
        ctrl.page.deleteLater()
        shell.parent_widget.deleteLater()
        _font_app.processEvents()


def test_phase1_multi_track_solo_preserves_stereo_sides_and_pan_law_wiring(_font_app, tmp_path):
    import soundfile as sf
    from sessionprepgui.analysis.worker import TopoMultiAudioWorker
    from sessionprepgui.settings import _merge_structured
    from sessionpreplib.monitor import MonitorPlayback

    class _RecordingPlayback(_StubPlayback):
        def __init__(self) -> None:
            super().__init__()
            self.calls: list[tuple[np.ndarray, int, int, str, int | None, bool]] = []

        def play(self, audio, sr, start=0, mode="as_is", channel=None, *, mono_fold: bool = False, **_kw) -> None:
            self.calls.append((audio, sr, start, mode, channel, bool(mono_fold)))
            self.is_playing = True

    # 1. Verify settings._merge_structured preserves string/float pan law and falls back on invalid
    assert _merge_structured(build_defaults(), {"app": {"monitor_pan_law_db": -6.0}})["app"]["monitor_pan_law_db"] == "-6"
    assert _merge_structured(build_defaults(), {"app": {"monitor_pan_law_db": 0.0}})["app"]["monitor_pan_law_db"] == "0"
    assert _merge_structured(build_defaults(), {"app": {"monitor_pan_law_db": "bad"}})["app"]["monitor_pan_law_db"] == "-3"

    # 2. Run real TopoMultiAudioWorker across -3 / 0 / -6 dB pan laws on stereo + mono files
    sr, n = 48000, 1024
    t = np.arange(n, dtype=np.float64) / sr
    stereo_data = np.zeros((n, 2), dtype=np.float64)
    stereo_data[: n // 2, 1] = 0.5 * np.sin(2.0 * np.pi * 1000.0 * t[: n // 2])
    mono_data = np.zeros(n, dtype=np.float64)
    mono_data[n // 2 :] = 0.5 * np.sin(2.0 * np.pi * 1000.0 * t[n // 2 :])
    p_stereo = str(tmp_path / "stereo.wav")
    p_mono = str(tmp_path / "mono.wav")
    sf.write(p_stereo, stereo_data, sr, subtype="DOUBLE")
    sf.write(p_mono, mono_data, sr, subtype="DOUBLE")

    worker_results: dict[float, tuple[list[np.ndarray], np.ndarray, list[str], list[int | None]]] = {}
    for pan_db in (0.0, -3.0, -6.0):
        w = TopoMultiAudioWorker([(p_stereo, "St"), (p_mono, "Mo")], "input", str(tmp_path), pan_law_db=pan_db)
        captured: list[tuple] = []
        w.completed.connect(lambda d, pb_a, r, lbls, out=captured: out.append((d, pb_a, r, lbls)))
        w.run()
        assert len(captured) == 1
        disp, pb_a, _, lbls = captured[0]
        worker_results[pan_db] = (disp, pb_a, lbls, list(w.lane_sides))
        ratio = float(np.max(np.abs(pb_a[n // 2 :, 0])) / np.max(np.abs(pb_a[: n // 2, 1])))
        assert abs(ratio - 10.0 ** (pan_db / 20.0)) < 1e-5

    # 3. Verify TopologyController solo routing: channel_as_is preserves L/R side, channel_mono centers
    cfg = build_defaults()
    cfg["app"]["monitor_pan_law_db"] = "0"
    state = WorkspaceState(config=cfg)
    shell = _StubShell()
    pb = _RecordingPlayback()
    ctrl = TopologyController(state, shell, pb)
    try:
        disp, summed, lbls, sides = worker_results[0.0]
        assert sides == [0, 1, None]
        ctrl.on_multi_done(disp, summed, sr, lbls, ctrl.wf_request_id, lane_sides=sides, applied_gain_db=5.0)
        ctrl.page.wf_panel.update_play_mode_channels(3, labels=lbls)

        def _select_mode(target):
            idx = next(
                i for i in range(ctrl.page.wf_panel._play_mode_combo.count())
                if ctrl.page.wf_panel._play_mode_combo.itemData(i) == target
            )
            ctrl.page.wf_panel._play_mode_combo.setCurrentIndex(idx)
            ctrl.play_preview()

        # Stereo Left lane (ch 0) -> Left speaker only ([L, 0])
        ctrl.page.wf_panel.mono_toggle.setChecked(False)
        _select_mode(("channel_as_is", 0))
        audio_l, _, _, mode_l, ch_l, mono_l = pb.calls[-1]
        assert mode_l == "channel_as_is" and ch_l == 0 and not mono_l and audio_l.shape == (n, 2)
        assert float(np.max(np.abs(audio_l[:, 1]))) == 0.0

        # Stereo Right lane (ch 1) -> Right speaker only ([0, R])
        _select_mode(("channel_as_is", 1))
        audio_r, _, _, mode_r, ch_r, mono_r = pb.calls[-1]
        assert mode_r == "channel_as_is" and ch_r == 1 and not mono_r and audio_r.shape == (n, 2)
        assert float(np.max(np.abs(audio_r[:, 0]))) == 0.0 and float(np.max(np.abs(audio_r[:, 1]))) > 0.1
        out_buf = np.zeros((n, 2), dtype=np.float32)
        MonitorPlayback(audio_r, sr, 0, mode=mode_r, channel=ch_r, mono_fold=False).render(out_buf)
        assert float(np.max(np.abs(out_buf[:, 0]))) == 0.0 and float(np.max(np.abs(out_buf[:, 1]))) > 0.1

        # Stereo Right lane (ch 1) + orthogonal Mono toggle -> centered unity mono
        ctrl.page.wf_panel.mono_toggle.setChecked(True)
        _select_mode(("channel_as_is", 1))
        audio_rm, _, _, mode_rm, ch_rm, mono_rm = pb.calls[-1]
        assert mode_rm == "channel_as_is" and ch_rm == 1 and mono_rm is True
        out_mono = np.zeros((n, 2), dtype=np.float32)
        MonitorPlayback(audio_rm, sr, 0, mode=mode_rm, channel=ch_rm, mono_fold=True).render(out_mono)
        assert np.allclose(out_mono[:, 0], out_mono[:, 1], atol=1e-6) and float(np.max(np.abs(out_mono[:, 0]))) > 0.1
        ctrl.page.wf_panel.mono_toggle.setChecked(False)

        # Mono lane (ch 2) -> centered mono; verify status trim telemetry & multichannel sides
        _select_mode(("channel_as_is", 2))
        assert pb.calls[-1][3] == "mono"
        assert any("+5.0 dB monitor trim" in msg for msg in shell.status_messages)
        prev_count = len(shell.status_messages)
        ctrl.on_multi_done(disp, summed, sr, lbls, ctrl.wf_request_id, lane_sides=sides, applied_gain_db=0.01)
        assert len(shell.status_messages) == prev_count
        assert [TopoMultiAudioWorker._channel_stereo_side(3, c) for c in range(3)] == [0, 1, None]
        assert [TopoMultiAudioWorker._channel_stereo_side(5, c) for c in range(5)] == [0, 1, None, 0, 1]
        assert [TopoMultiAudioWorker._channel_stereo_side(6, c) for c in range(6)] == [0, 1, None, None, 0, 1]
        assert [TopoMultiAudioWorker._channel_stereo_side(8, c) for c in range(8)] == [0, 1, None, None, 0, 1, 0, 1]

        # 4. Verify on_monitor_pan_law_changed triggers refresh for both cached and in-flight multi loads
        refreshes: list[str] = []
        ctrl._do_selection_changed = lambda: refreshes.append(ctrl._sel_side)  # type: ignore[method-assign]
        ctrl._selected_side = "input"
        ctrl.on_monitor_pan_law_changed()
        assert refreshes == ["input"] and ctrl.cached_audio is None

        # In-flight worker race (cached_audio is None while multi_worker is active)
        ctrl.multi_worker = object()
        ctrl.on_monitor_pan_law_changed()
        assert refreshes == ["input", "input"]
    finally:
        ctrl.multi_worker = None
        ctrl.dispose()
        ctrl.page.deleteLater()
        shell.parent_widget.deleteLater()
        _font_app.processEvents()


def test_phase1_multi_selection_instant_peak_preview_and_view_preservation(_font_app, tmp_path):
    from sessionprepgui.waveform.peakcache import build_peaks, peak_source_key
    from sessionpreplib.topology import (
        ChannelRoute,
        TopologyEntry,
        TopologyMapping,
        TopologySource,
        sum_to_mono,
    )

    sr = 48000
    sig_a = np.column_stack([np.full(4096, 0.25), np.full(4096, -0.25)])
    sig_b = np.full(2048, 0.5, dtype=np.float64)
    wav_a, wav_b = tmp_path / "drums.wav", tmp_path / "bass.wav"
    sf.write(wav_a, sig_a, sr)
    sf.write(wav_b, sig_b, sr)
    t_a, t_b = load_track(str(wav_a)), load_track(str(wav_b))
    t_a.filename, t_b.filename = "drums.wav", "bass.wav"
    t_a.audio_data = t_b.audio_data = None
    key_a, key_b = peak_source_key(str(wav_a)), peak_source_key(str(wav_b))

    state = WorkspaceState(config=build_defaults())
    state.source_dir = str(tmp_path)
    state.topo_source_tracks = [t_a, t_b]
    state.session = SessionContext(tracks=[t_a, t_b], config={})
    state.peak_cache[key_a] = build_peaks(sig_a, sr)
    state.peak_cache[key_b] = build_peaks(sig_b, sr)
    state.topo_topology = TopologyMapping(entries=[
        TopologyEntry("drums.wav", 2, [TopologySource("drums.wav", [ChannelRoute(0, 0), ChannelRoute(1, 1)])]),
        TopologyEntry("bass.wav", 1, [TopologySource("bass.wav", [ChannelRoute(0, 0)])]),
        TopologyEntry("summed.wav", 1, [TopologySource("drums.wav", sum_to_mono(2))]),
    ])

    shell = _StubShell()
    ctrl = TopologyController(state, shell, _StubPlayback())
    prioritized: list[str] = []
    ctrl.peak_prioritize_requested.connect(prioritized.append)
    try:
        ctrl.populate()
        # 1. Multi-input instant peak preview + view/scroll/cursor preservation across audio completion
        in_items = [ctrl.page.input_tree.topLevelItem(i) for i in range(2)]
        ctrl.load_multi_input(in_items, None)
        wf = ctrl.page.wf_panel.waveform
        assert not wf.is_loading
        assert wf._num_channels == 3
        assert wf._total_samples == 4096
        assert wf._wf_renderer._peak_data is not None
        assert wf._channel_labels == ("drums (L)", "drums (R)", "bass (M)")
        assert "/ 00:00.085" in ctrl.page.wf_panel.time_label.text()

        # Simulate user zoom/scroll/seek before background decode finishes
        wf.resize(400, 90)
        wf._sync_vertical_scroll()
        wf._view_start, wf._view_end = 512, 2048
        wf._vscroll_px = 20
        wf._cursor_sample = 1024
        ctrl._on_wf_seek(1024)
        assert "00:00.021 / 00:00.085" in ctrl.page.wf_panel.time_label.text()

        for attr in ("multi_worker", "wf_worker"):
            w = getattr(ctrl, attr)
            if w is not None:
                assert w.wait(5000)
            for _ in range(10):
                _font_app.processEvents()
        assert wf._view_start == 512 and wf._view_end == 2048
        assert wf._vscroll_px == 20
        assert wf._cursor_sample == 1024
        assert wf._wf_renderer._peak_data is not None
        assert ctrl.page.wf_panel.play_btn.isEnabled()

        # 2. Multi-output instant peak preview + summed output fallback
        out_items = [ctrl.page.output_tree.topLevelItem(i) for i in range(2)]
        ctrl.load_multi_output(out_items, None)
        assert not wf.is_loading and wf._num_channels == 3
        assert wf._wf_renderer._peak_data is not None

        summed_items = [ctrl.page.output_tree.topLevelItem(1), ctrl.page.output_tree.topLevelItem(2)]
        ctrl.load_multi_output(summed_items, None)
        assert wf.is_loading and ctrl._wf_composed_peaks is None

        # 3. Missing peak triggers prioritization, async preview, and late post-load attachment
        saved_b = state.peak_cache.pop(key_b)
        prioritized.clear()
        ctrl.load_multi_input(in_items, None)
        assert wf.is_loading
        assert key_b in prioritized
        assert ctrl._wf_pending_multi_keys == frozenset({key_b})
        # Let decode finish BEFORE peak arrives, then deliver late peak
        for attr in ("multi_worker", "wf_worker"):
            w = getattr(ctrl, attr)
            if w is not None:
                assert w.wait(5000)
            for _ in range(10):
                _font_app.processEvents()
        assert not wf.is_loading and wf._wf_renderer._peak_data is None
        state.peak_cache[key_b] = saved_b
        ctrl.on_peak_file_done(key_b, saved_b)
        assert wf._wf_renderer._peak_data is not None

        # 4. Spectrogram mode suppresses premature preview flash while keeping composed peaks
        ctrl.page.wf_panel.spec_action.trigger()
        ctrl.load_multi_input(in_items, None)
        assert wf.is_loading and not ctrl._wf_preview_ready
        assert ctrl._wf_composed_peaks is not None
    finally:
        ctrl.dispose()
        ctrl.page.deleteLater()
        shell.parent_widget.deleteLater()
        _font_app.processEvents()


def test_phase1_pending_play_starts_on_first_space_and_cancels_cleanly(_font_app, tmp_path):
    from sessionprepgui.waveform.peakcache import build_peaks, peak_source_key

    class _RecordingPlayback(_StubPlayback):
        def __init__(self) -> None:
            super().__init__()
            self.starts: list[int] = []

        def play(self, _audio, _sr, start=0, **_kw) -> None:
            self.starts.append(start)
            self.is_playing = True
            self.play_start_sample = start

    sr = 48000
    sig_a, sig_b = np.full(4096, 0.25), np.full(4096, 0.5)
    wav_a, wav_b = tmp_path / "a.wav", tmp_path / "b.wav"
    sf.write(wav_a, sig_a, sr)
    sf.write(wav_b, sig_b, sr)
    t_a, t_b = load_track(str(wav_a)), load_track(str(wav_b))
    t_a.filename, t_b.filename = "a.wav", "b.wav"
    t_a.audio_data = t_b.audio_data = None
    key_a, key_b = peak_source_key(str(wav_a)), peak_source_key(str(wav_b))

    state = WorkspaceState(config=build_defaults())
    state.source_dir = str(tmp_path)
    state.topo_source_tracks = [t_a, t_b]
    state.session = SessionContext(tracks=[t_a, t_b], config={})
    state.peak_cache[key_a] = build_peaks(sig_a, sr)
    state.peak_cache[key_b] = build_peaks(sig_b, sr)

    shell = _StubShell()
    pb = _RecordingPlayback()
    ctrl = TopologyController(state, shell, pb)
    try:
        ctrl.populate()
        in_items = [ctrl.page.input_tree.topLevelItem(i) for i in range(2)]

        # 1. Instant preview enables Play immediately; Space queues pending_play & starts at seek pos
        ctrl.load_multi_input(in_items, None)
        wf = ctrl.page.wf_panel.waveform
        assert not wf.is_loading and ctrl.page.wf_panel.play_btn.isEnabled()
        wf._cursor_sample = 1234
        ctrl.toggle_playback()
        assert ctrl.pending_play is True
        assert not ctrl.page.wf_panel.play_btn.isEnabled()
        assert ctrl.page.wf_panel.stop_btn.isEnabled()

        for attr in ("multi_worker", "wf_worker"):
            w = getattr(ctrl, attr)
            if w is not None:
                assert w.wait(5000)
            for _ in range(10):
                _font_app.processEvents()
        assert pb.is_playing and pb.starts == [1234]
        assert not ctrl.pending_play
        assert not ctrl.page.wf_panel.play_btn.isEnabled()
        assert ctrl.page.wf_panel.stop_btn.isEnabled()

        # 2. Second Space while pending_play cancels cleanly without starting playback
        ctrl.stop_preview()
        ctrl.load_multi_input(in_items, None)
        ctrl.toggle_playback()
        assert ctrl.pending_play is True
        ctrl.toggle_playback()
        assert ctrl.pending_play is False
        assert ctrl.page.wf_panel.play_btn.isEnabled()
        assert not ctrl.page.wf_panel.stop_btn.isEnabled()
        for attr in ("multi_worker", "wf_worker"):
            w = getattr(ctrl, attr)
            if w is not None:
                assert w.wait(5000)
            for _ in range(10):
                _font_app.processEvents()
        assert not pb.is_playing and len(pb.starts) == 1

        # 3. Switching phase away cancels pending_play; in-loading async peak enables Play
        saved_b = state.peak_cache.pop(key_b)
        ctrl.load_multi_input(in_items, None)
        assert wf.is_loading and not ctrl.page.wf_panel.play_btn.isEnabled()
        state.peak_cache[key_b] = saved_b
        ctrl.on_peak_file_done(key_b, saved_b)
        assert not wf.is_loading and ctrl.page.wf_panel.play_btn.isEnabled()
        ctrl.toggle_playback()
        assert ctrl.pending_play is True
        ctrl.set_phase_active(False)
        assert ctrl.pending_play is False

        # 4. AudioLoadWorker returning audio_data=None clears pending_play & transport buttons
        ctrl.cancel_preview_workers()
        ctrl.cached_audio = None
        rid = ctrl.begin_waveform_request("input-file", peak_path=str(wav_a))
        ctrl.audio_worker = object()
        ctrl._wf_preview_ready = True
        ctrl.play_preview()
        assert ctrl.pending_play is True and ctrl.page.wf_panel.stop_btn.isEnabled()
        ctrl._on_audio_loaded(SimpleNamespace(audio_data=None, samplerate=sr), str(wav_a), rid)
        assert not ctrl.pending_play
        assert not ctrl.page.wf_panel.stop_btn.isEnabled()
        assert not ctrl.page.wf_panel.play_btn.isEnabled()
    finally:
        ctrl.dispose()
        ctrl.page.deleteLater()
        shell.parent_widget.deleteLater()
        _font_app.processEvents()
