"""Unit and null-test suite for sessionpreplib.raw_sum."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from sessionpreplib import raw_sum
from sessionpreplib.daw_processors import default_daw_processors
from sessionpreplib.models import SessionContext, TrackContext, TransferEntry
from sessionpreplib.processors.peak_capped_rms import PeakCappedRmsProcessor
from sessionpreplib.raw_sum import (
    RawSumCancelledError,
    RawSumFileContribution,
    RawSumFormat,
    RawSumOptions,
    RawSumTrackSource,
    ResolvedPanLaw,
    export_unaltered_sum,
    parse_pan_law_mode,
    resolve_companion_sum_path,
    resolve_daw_pan_law,
    resolve_raw_sum_sources_from_session,
    resolve_raw_sum_sources_from_topology,
    sanitize_sum_filename_stem,
    validate_output_sum_path,
    validate_raw_sum_sources,
)
from sessionpreplib.signal_flow.math import pan_gains
from sessionpreplib.topology import (
    ChannelRoute,
    TopologyEntry,
    TopologyMapping,
    TopologySource,
    passthrough_routes,
    resolve_entry_audio,
)


def _write_wav(path: Path, data: np.ndarray, sr: int = 48_000, subtype: str = "FLOAT") -> str:
    sf.write(str(path), data, sr, subtype=subtype)
    return str(path)


def _make_track(path: str, channels: int, sr: int = 48_000, frames: int = 4096) -> TrackContext:
    return TrackContext(
        filename=Path(path).name,
        filepath=path,
        audio_data=None,
        samplerate=sr,
        channels=channels,
        bitdepth="32-bit Float",
        subtype="FLOAT",
        duration_sec=frames / float(sr),
        total_samples=frames,
        status="OK",
    )


def _null_residual_db(actual: np.ndarray, expected: np.ndarray) -> float:
    diff = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
    peak = float(np.max(diff))
    return float("-inf") if peak == 0.0 else float(20.0 * math.log10(peak))


@pytest.mark.parametrize(
    ("pan_law_db", "compensated"),
    [
        (0.0, False),
        (-2.5, False),
        (-3.0, False),
        (-4.5, False),
        (-6.0, False),
        (-3.0, True),
    ],
)
@pytest.mark.parametrize("fmt", ["float32", "float64"])
def test_null_test_mixed_mono_stereo_all_pan_laws(
    tmp_path: Path, pan_law_db: float, compensated: bool, fmt: RawSumFormat
) -> None:
    rng = np.random.default_rng(20270101)
    n = 8192
    t = np.arange(n, dtype=np.float64) / 48_000.0
    mono = (0.35 * np.sin(2 * np.pi * 440.0 * t) + 0.1 * rng.standard_normal(n)).astype(np.float64)
    stereo = np.column_stack([
        0.25 * np.sin(2 * np.pi * 220.0 * t) + 0.05 * rng.standard_normal(n),
        0.30 * np.cos(2 * np.pi * 330.0 * t) + 0.05 * rng.standard_normal(n),
    ])

    p_mono = _write_wav(tmp_path / "kick_m.wav", mono, subtype="DOUBLE")
    p_stereo = _write_wav(tmp_path / "pad_st.wav", stereo, subtype="DOUBLE")
    sources = [
        RawSumTrackSource("kick_m.wav", 1, (RawSumFileContribution(p_mono, tuple(passthrough_routes(1))),)),
        RawSumTrackSource("pad_st.wav", 2, (RawSumFileContribution(p_stereo, tuple(passthrough_routes(2))),)),
    ]

    out_wav = tmp_path / f"sum_{fmt}.wav"
    res = export_unaltered_sum(
        sources,
        str(out_wav),
        RawSumOptions(pan_law_db=pan_law_db, pan_law_compensated=compensated, output_format=fmt),
    )
    rendered, sr = sf.read(str(out_wav), dtype="float64", always_2d=True)
    assert sr == 48_000
    assert rendered.shape == (n, 2)

    g_l, g_r = pan_gains(0.0, pan_law_db, compensated=compensated)
    if compensated:
        assert g_l == pytest.approx(1.0) and g_r == pytest.approx(1.0)
    expected = np.column_stack([stereo[:, 0] + mono * g_l, stereo[:, 1] + mono * g_r])

    residual = _null_residual_db(rendered, expected)
    limit = -300.0 if fmt == "float64" else -140.0
    assert residual < limit
    assert res.mono_count == 1
    assert res.stereo_count == 1
    assert res.clipped_samples == 0


def test_null_test_against_peak_capped_rms_and_inverse_fader_bounce(tmp_path: Path) -> None:
    sr = 48_000
    n = 48_000
    t = np.arange(n, dtype=np.float64) / sr
    signals = {
        "vox_m.wav": (0.22 * np.sin(2 * np.pi * 440.0 * t)),
        "bass_m.wav": (0.08 * np.sin(2 * np.pi * 110.0 * t)),
        "keys_st.wav": np.column_stack([
            0.40 * np.sin(2 * np.pi * 523.25 * t),
            0.35 * np.sin(2 * np.pi * 659.25 * t),
        ]),
    }

    tracks: list[TrackContext] = []
    for name, sig in signals.items():
        fp = _write_wav(tmp_path / name, sig, sr=sr, subtype="DOUBLE")
        tc = _make_track(fp, 1 if sig.ndim == 1 else 2, sr=sr, frames=n)
        tc.audio_data = sig.copy()
        tracks.append(tc)

    session = SessionContext(tracks=tracks, output_tracks=tracks, config={"target_rms": -18.0, "target_peak": -6.0})
    proc = PeakCappedRmsProcessor()
    proc.configure(session.config)
    for tc in tracks:
        tc.processor_results[proc.id] = proc.process(tc)

    pan_db = -3.0
    g_l, g_r = pan_gains(0.0, pan_db, compensated=False)
    daw_staged_sum = np.zeros((n, 2), dtype=np.float64)
    for tc in tracks:
        gain_db = float(tc.processor_results[proc.id].gain_db)
        assert abs(gain_db) > 0.1
        fader_db = -gain_db
        staged = tc.audio_data * (10.0 ** (gain_db / 20.0)) * (10.0 ** (fader_db / 20.0))
        if tc.channels == 1:
            daw_staged_sum[:, 0] += staged * g_l
            daw_staged_sum[:, 1] += staged * g_r
        else:
            daw_staged_sum += staged

    sources = resolve_raw_sum_sources_from_session(session)
    out_f64 = tmp_path / "raw_f64.wav"
    out_f32 = tmp_path / "raw_f32.wav"
    export_unaltered_sum(sources, str(out_f64), RawSumOptions(pan_law_db=pan_db, output_format="float64"))
    export_unaltered_sum(sources, str(out_f32), RawSumOptions(pan_law_db=pan_db, output_format="float32"))

    raw_f64, _ = sf.read(str(out_f64), dtype="float64", always_2d=True)
    raw_f32, _ = sf.read(str(out_f32), dtype="float64", always_2d=True)
    assert _null_residual_db(raw_f64, daw_staged_sum) < -290.0
    assert _null_residual_db(raw_f32, daw_staged_sum) < -140.0


def test_multi_batch_over_64_tracks_matches_single_pass_exact(tmp_path: Path) -> None:
    rng = np.random.default_rng(77)
    n = 4096
    sources: list[RawSumTrackSource] = []
    expected = np.zeros((n, 2), dtype=np.float64)
    g_l, g_r = pan_gains(0.0, -3.0, compensated=False)

    for idx in range(72):
        if idx % 2 == 0:
            sig = rng.uniform(-0.02, 0.02, size=n).astype(np.float64)
            fp = _write_wav(tmp_path / f"m_{idx:03d}.wav", sig, subtype="DOUBLE")
            sources.append(RawSumTrackSource(f"m_{idx:03d}.wav", 1, (RawSumFileContribution(fp, tuple(passthrough_routes(1))),)))
            expected[:, 0] += sig * g_l
            expected[:, 1] += sig * g_r
        else:
            sig = rng.uniform(-0.02, 0.02, size=(n, 2)).astype(np.float64)
            fp = _write_wav(tmp_path / f"s_{idx:03d}.wav", sig, subtype="DOUBLE")
            sources.append(RawSumTrackSource(f"s_{idx:03d}.wav", 2, (RawSumFileContribution(fp, tuple(passthrough_routes(2))),)))
            expected += sig

    out_path = tmp_path / "sum_72.wav"
    res = export_unaltered_sum(
        sources,
        str(out_path),
        RawSumOptions(pan_law_db=-3.0, output_format="float64", block_frames=1024),
    )
    rendered, _ = sf.read(str(out_path), dtype="float64", always_2d=True)
    assert res.track_count == 72
    assert _null_residual_db(rendered, expected) < -295.0


def test_unequal_lengths_zero_padded_from_sample_zero(tmp_path: Path) -> None:
    short = np.full(1000, 0.25, dtype=np.float64)
    long_st = np.column_stack([np.full(3500, 0.10, dtype=np.float64), np.full(3500, -0.15, dtype=np.float64)])
    p_short = _write_wav(tmp_path / "short.wav", short, subtype="DOUBLE")
    p_long = _write_wav(tmp_path / "long.wav", long_st, subtype="DOUBLE")

    sources = [
        RawSumTrackSource("short.wav", 1, (RawSumFileContribution(p_short, tuple(passthrough_routes(1))),)),
        RawSumTrackSource("long.wav", 2, (RawSumFileContribution(p_long, tuple(passthrough_routes(2))),)),
    ]
    out_wav = tmp_path / "unequal.wav"
    res = export_unaltered_sum(sources, str(out_wav), RawSumOptions(pan_law_db=0.0, output_format="float64", block_frames=1024))
    data, _ = sf.read(str(out_wav), dtype="float64", always_2d=True)
    assert res.total_frames == 3500
    np.testing.assert_allclose(data[:1000, 0], 0.35, atol=1e-12)
    np.testing.assert_allclose(data[:1000, 1], 0.10, atol=1e-12)
    np.testing.assert_allclose(data[1000:, 0], 0.10, atol=1e-12)
    np.testing.assert_allclose(data[1000:, 1], -0.15, atol=1e-12)


def test_phase1_unapplied_topology_matches_materialized_tracklayout(tmp_path: Path) -> None:
    rng = np.random.default_rng(1234)
    n = 3000
    quad = rng.uniform(-0.2, 0.2, size=(n, 4)).astype(np.float64)
    left_m = rng.uniform(-0.2, 0.2, size=n).astype(np.float64)
    right_m = rng.uniform(-0.2, 0.2, size=n).astype(np.float64)

    p_quad = _write_wav(tmp_path / "quad.wav", quad, subtype="DOUBLE")
    p_l = _write_wav(tmp_path / "gtr_L.wav", left_m, subtype="DOUBLE")
    p_r = _write_wav(tmp_path / "gtr_R.wav", right_m, subtype="DOUBLE")

    inputs = [_make_track(p_quad, 4, frames=n), _make_track(p_l, 1, frames=n), _make_track(p_r, 1, frames=n)]
    topo = TopologyMapping(entries=[
        TopologyEntry(
            output_filename="pair_a.wav",
            output_channels=2,
            sources=[TopologySource("quad.wav", [ChannelRoute(0, 0), ChannelRoute(1, 1)])],
        ),
        TopologyEntry(
            output_filename="mono_c.wav",
            output_channels=1,
            sources=[TopologySource("quad.wav", [ChannelRoute(2, 0)])],
        ),
        TopologyEntry(
            output_filename="gtr_st.wav",
            output_channels=2,
            sources=[
                TopologySource("gtr_L.wav", [ChannelRoute(0, 0)]),
                TopologySource("gtr_R.wav", [ChannelRoute(0, 1)]),
            ],
        ),
    ])

    unapplied_sources = resolve_raw_sum_sources_from_topology(topo, inputs)
    out_unapplied = tmp_path / "unapplied.wav"
    export_unaltered_sum(unapplied_sources, str(out_unapplied), RawSumOptions(pan_law_db=-3.0, output_format="float64"))

    layout_dir = tmp_path / "sp_01_tracklayout"
    layout_dir.mkdir()
    track_audio = {"quad.wav": (quad, 48_000), "gtr_L.wav": (left_m, 48_000), "gtr_R.wav": (right_m, 48_000)}
    materialized: list[TrackContext] = []
    for entry in topo.entries:
        resolved_arr = resolve_entry_audio(entry, track_audio)
        out_fp = _write_wav(layout_dir / entry.output_filename, resolved_arr, subtype="DOUBLE")
        materialized.append(_make_track(out_fp, entry.output_channels, frames=n))
    session = SessionContext(tracks=inputs, output_tracks=materialized, config={})
    applied_sources = resolve_raw_sum_sources_from_session(session)
    out_applied = tmp_path / "applied.wav"
    export_unaltered_sum(applied_sources, str(out_applied), RawSumOptions(pan_law_db=-3.0, output_format="float64"))

    a, _ = sf.read(str(out_unapplied), dtype="float64", always_2d=True)
    b, _ = sf.read(str(out_applied), dtype="float64", always_2d=True)
    assert _null_residual_db(a, b) == float("-inf")


def test_phase2_processed_filepath_and_skip_mode_are_ignored(tmp_path: Path) -> None:
    raw_sig = np.full((1024, 2), 0.4, dtype=np.float64)
    repaired_sig = np.full((1024, 2), 0.01, dtype=np.float64)
    p_raw = _write_wav(tmp_path / "stem.wav", raw_sig, subtype="DOUBLE")
    p_proc = _write_wav(tmp_path / "stem_proc.wav", repaired_sig, subtype="DOUBLE")

    tc = _make_track(p_raw, 2, frames=1024)
    tc.processed_filepath = p_proc
    tc.classification_override = "Skip"
    tc.processor_skip.add("bimodal_normalize")
    session = SessionContext(tracks=[tc], output_tracks=[tc], config={})

    sources = resolve_raw_sum_sources_from_session(session)
    assert len(sources) == 1
    assert sources[0].contributions[0].filepath == p_raw

    out = tmp_path / "raw_only.wav"
    export_unaltered_sum(sources, str(out), RawSumOptions(output_format="float64"))
    rendered, _ = sf.read(str(out), dtype="float64", always_2d=True)
    np.testing.assert_allclose(rendered, raw_sig, atol=1e-12)


def test_assigned_only_scope_excludes_unassigned_duplicates_and_empty_assignments(tmp_path: Path) -> None:
    sig = np.full(1024, 0.5, dtype=np.float64)
    p1 = _write_wav(tmp_path / "kick.wav", sig, subtype="DOUBLE")
    p2 = _write_wav(tmp_path / "click.wav", np.ones((1024, 2)) * 0.2, subtype="DOUBLE")
    t1, t2 = _make_track(p1, 1, frames=1024), _make_track(p2, 2, frames=1024)
    manifest = [
        TransferEntry(entry_id="kick.wav", output_filename="kick.wav", daw_track_name="Kick"),
        TransferEntry(entry_id="kick.wav#2", output_filename="kick.wav", daw_track_name="Kick Parallel"),
        TransferEntry(entry_id="click.wav", output_filename="click.wav", daw_track_name="Click"),
    ]
    session = SessionContext(
        tracks=[t1, t2],
        output_tracks=[t1, t2],
        config={},
        transfer_manifest=manifest,
        daw_state={"protools": {"assignments": {"kick.wav": "folder_drums"}}},
    )

    assigned = resolve_raw_sum_sources_from_session(session, assigned_only=True, daw_processor_id="protools")
    assert [s.track_name for s in assigned] == ["Kick"]
    out = tmp_path / "one_kick.wav"
    export_unaltered_sum(assigned, str(out), RawSumOptions(pan_law_db=0.0, output_format="float64"))
    rendered, _ = sf.read(str(out), dtype="float64", always_2d=True)
    expected = np.column_stack([sig, sig])
    assert _null_residual_db(rendered, expected) == float("-inf")

    session.daw_state["protools"]["assignments"]["kick.wav#2"] = "folder_drums"
    both = resolve_raw_sum_sources_from_session(session, assigned_only=True, daw_processor_id="protools")
    assert [s.track_name for s in both] == ["Kick", "Kick Parallel"]

    session.daw_state["protools"]["assignments"] = {}
    assert resolve_raw_sum_sources_from_session(session, assigned_only=True, daw_processor_id="protools") == []


def test_resolve_daw_pan_law_all_seven_daws(tmp_path: Path) -> None:
    cfg = {
        "protools_pan_law_db": -2.5,
        "dawproject_pan_law_db": -4.5,
        "reaper_pan_law_db": 0.0,
        "logic_pan_law_db": -3.0,
    }
    pt_blank = SimpleNamespace(id="protools", is_blank_project=True)
    res_pt = resolve_daw_pan_law(pt_blank, cfg)
    assert res_pt == ResolvedPanLaw(-2.5, False, "Pro Tools", "")

    pt_cached = SimpleNamespace(id="protools", is_blank_project=False, name="MixTpl")
    res_pt_sf = resolve_daw_pan_law(pt_cached, cfg, cached_signal_flow=SimpleNamespace(pan_law_db=-6.0, pan_law_compensated=False))
    assert res_pt_sf == ResolvedPanLaw(-6.0, False, "Pro Tools", "MixTpl")

    logic_dp = SimpleNamespace(
        id="logic",
        is_blank_project=False,
        template_name="LogicMix",
        audit_template=lambda: SimpleNamespace(detected_pan_law=SimpleNamespace(depth_db=-3.0, compensated=True)),
    )
    res_logic = resolve_daw_pan_law(logic_dp, cfg)
    assert res_logic == ResolvedPanLaw(-3.0, True, "Logic Pro", "LogicMix")
    assert res_logic.format_badge() == "\u22123.0 dB compensated"
    assert res_logic.center_gain_db() == 0.0

    reaper_dp = SimpleNamespace(
        id="reaper",
        is_blank_project=False,
        template_name="ReaperMix",
        audit_template=lambda: SimpleNamespace(template_pan_law=SimpleNamespace(depth_db=-4.5, compensated=False)),
    )
    assert resolve_daw_pan_law(reaper_dp, cfg) == ResolvedPanLaw(-4.5, False, "REAPER", "ReaperMix")

    for daw_id, expected_label, depth in [
        ("cubase", "Cubase / Nuendo", -3.0),
        ("studiopro", "Fender Studio Pro", -3.0),
        ("ardour", "Ardour", -6.0),
    ]:
        dp = SimpleNamespace(
            id=daw_id,
            is_blank_project=False,
            template_name="Tpl",
            audit_template=lambda d=depth: SimpleNamespace(pan_law_db=d),
        )
        assert resolve_daw_pan_law(dp, cfg) == ResolvedPanLaw(depth, False, expected_label, "Tpl")

    dawp = SimpleNamespace(id="dawproject", is_blank_project=True)
    assert resolve_daw_pan_law(dawp, cfg) == ResolvedPanLaw(-4.5, False, "DAWproject", "")

    assert parse_pan_law_mode("match_daw", res_logic) == (-3.0, True)
    assert parse_pan_law_mode("match_daw", None) == (0.0, False)
    assert parse_pan_law_mode("-4.5", res_logic) == (-4.5, False)
    assert parse_pan_law_mode("invalid", res_logic) == (0.0, False)


def test_resolve_companion_sum_path_folder_bundle_and_file_daws(tmp_path: Path) -> None:
    by_id = {dp.id: dp for dp in default_daw_processors()}
    assert sanitize_sum_filename_stem('Song: "A/B"*?') == "Song_ _A_B___"
    assert sanitize_sum_filename_stem("   ... ") == "Session"

    for folder_id, suffix in [
        ("protools", "MyMix/MyMix.ptx"),
        ("reaper", "MyMix/MyMix.rpp"),
        ("cubase", "MyMix/MyMix.cpr"),
        ("studiopro", "MyMix/MyMix.song"),
        ("ardour", "MyMix/MyMix.ardour"),
    ]:
        out = tmp_path / suffix
        out.parent.mkdir(parents=True, exist_ok=True)
        resolved = resolve_companion_sum_path(by_id[folder_id], str(out), "MyMix")
        assert resolved == out.parent / "MyMix_Unaltered_Sum.wav"

    logic_out = tmp_path / "LogicExports" / "MyMix.logicx"
    assert resolve_companion_sum_path(by_id["logic"], str(logic_out), "MyMix") == (
        tmp_path / "LogicExports" / "MyMix_Unaltered_Sum.wav"
    )
    dawp_out = tmp_path / "DAWProj" / "MyMix.dawproject"
    assert resolve_companion_sum_path(by_id["dawproject"], str(dawp_out), "MyMix") == (
        tmp_path / "DAWProj" / "MyMix_Unaltered_Sum.wav"
    )


def test_validation_rejects_mixed_rates_multichannel_missing_and_empty(tmp_path: Path) -> None:
    assert not validate_raw_sum_sources([]).is_valid

    p48 = _write_wav(tmp_path / "a48.wav", np.zeros((1024, 2)), sr=48_000)
    p44 = _write_wav(tmp_path / "b44.wav", np.zeros((1024, 2)), sr=44_100)
    v_mixed = validate_raw_sum_sources([
        RawSumTrackSource("a48.wav", 2, (RawSumFileContribution(p48, tuple(passthrough_routes(2))),)),
        RawSumTrackSource("b44.wav", 2, (RawSumFileContribution(p44, tuple(passthrough_routes(2))),)),
    ])
    assert not v_mixed.is_valid
    assert "sample rates" in v_mixed.blocking_title.lower()
    assert v_mixed.sample_rates == (44_100, 48_000)

    p6 = _write_wav(tmp_path / "surround.wav", np.zeros((1024, 6)), sr=48_000)
    v_multi = validate_raw_sum_sources([
        RawSumTrackSource("surround.wav", 6, (RawSumFileContribution(p6, tuple(passthrough_routes(6))),)),
    ])
    assert not v_multi.is_valid
    assert "surround.wav" in v_multi.blocking_reason
    assert v_multi.multichannel_tracks == (("surround.wav", 6),)

    p0 = _write_wav(tmp_path / "empty.wav", np.zeros((0, 2), dtype=np.float32), sr=48_000)
    v_empty = validate_raw_sum_sources([
        RawSumTrackSource("empty.wav", 2, (RawSumFileContribution(p0, tuple(passthrough_routes(2))),)),
    ])
    assert not v_empty.is_valid
    assert "0 audio frames" in v_empty.blocking_reason

    v_missing = validate_raw_sum_sources([
        RawSumTrackSource("gone.wav", 2, (RawSumFileContribution(str(tmp_path / "gone.wav"), tuple(passthrough_routes(2))),)),
    ])
    assert not v_missing.is_valid

    v_bad_gain = validate_raw_sum_sources([
        RawSumTrackSource("a48.wav", 2, (RawSumFileContribution(p48, (ChannelRoute(0, 0, float("nan")),)),)),
    ])
    assert not v_bad_gain.is_valid


def test_non_finite_samples_and_overwrite_input_refused(tmp_path: Path) -> None:
    bad = np.zeros((1024, 2), dtype=np.float32)
    bad[100, 1] = np.nan
    p_bad = _write_wav(tmp_path / "nan.wav", bad, subtype="FLOAT")
    src = [RawSumTrackSource("nan.wav", 2, (RawSumFileContribution(p_bad, tuple(passthrough_routes(2))),))]

    assert validate_output_sum_path(p_bad, src) is not None
    with pytest.raises(ValueError, match="overwrite source audio file"):
        export_unaltered_sum(src, p_bad)

    dest = tmp_path / "out_nan.wav"
    with pytest.raises(ValueError, match="Non-finite"):
        export_unaltered_sum(src, str(dest))
    assert not dest.exists()
    assert list(tmp_path.glob("*.tmp.wav")) == []


def test_pcm24_clips_safely_and_counts_overs_while_float32_preserves_headroom(tmp_path: Path) -> None:
    n = 2048
    hot = np.full((n, 2), 0.75, dtype=np.float64)
    p1 = _write_wav(tmp_path / "h1.wav", hot, subtype="DOUBLE")
    p2 = _write_wav(tmp_path / "h2.wav", hot, subtype="DOUBLE")
    sources = [
        RawSumTrackSource("h1.wav", 2, (RawSumFileContribution(p1, tuple(passthrough_routes(2))),)),
        RawSumTrackSource("h2.wav", 2, (RawSumFileContribution(p2, tuple(passthrough_routes(2))),)),
    ]

    out_f32 = tmp_path / "hot_f32.wav"
    res_f32 = export_unaltered_sum(sources, str(out_f32), RawSumOptions(output_format="float32"))
    data_f32, _ = sf.read(str(out_f32), dtype="float64", always_2d=True)
    assert res_f32.clipped_samples == 0
    assert res_f32.sample_peak_db == pytest.approx(20.0 * math.log10(1.5), abs=1e-4)
    np.testing.assert_allclose(data_f32, 1.5, atol=1e-6)

    out_p24 = tmp_path / "hot_p24.wav"
    res_p24 = export_unaltered_sum(sources, str(out_p24), RawSumOptions(output_format="pcm24"))
    data_p24, _ = sf.read(str(out_p24), dtype="float64", always_2d=True)
    assert res_p24.clipped_samples == n * 2
    assert float(np.max(np.abs(data_p24))) <= 1.0


def test_cancellation_raises_and_cleans_up_temp_file(tmp_path: Path) -> None:
    p = _write_wav(tmp_path / "tone.wav", np.ones((8192, 2), dtype=np.float32) * 0.25)
    sources = [RawSumTrackSource("tone.wav", 2, (RawSumFileContribution(p, tuple(passthrough_routes(2))),))]
    dest = tmp_path / "existing.wav"
    dest.write_bytes(b"KEEP_EXISTING")

    calls = 0

    def cancel_on_second() -> bool:
        nonlocal calls
        calls += 1
        return calls >= 2

    with pytest.raises(RawSumCancelledError):
        export_unaltered_sum(
            sources,
            str(dest),
            RawSumOptions(block_frames=1024),
            cancel_cb=cancel_on_second,
        )
    assert dest.read_bytes() == b"KEEP_EXISTING"
    assert list(tmp_path.glob("*.tmp.wav")) == []


def test_rf64_threshold_selection_and_container_write(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert raw_sum._select_container_format(1000, "float32") == ("FLOAT", "WAV")
    assert raw_sum._select_container_format(600_000_000, "float32") == ("FLOAT", "RF64")

    monkeypatch.setattr(raw_sum, "_RF64_THRESHOLD_BYTES", 100)
    p = _write_wav(tmp_path / "small.wav", np.ones((1024, 2), dtype=np.float32) * 0.2)
    sources = [RawSumTrackSource("small.wav", 2, (RawSumFileContribution(p, tuple(passthrough_routes(2))),))]
    out = tmp_path / "rf64_sum.wav"
    res = export_unaltered_sum(sources, str(out), RawSumOptions(output_format="float32"))
    assert res.container_format == "RF64"
    info = sf.info(str(out))
    assert info.format == "RF64"
    assert info.frames == 1024


def test_real_blank_daw_processors_pan_law_and_untrusted_config_guard(tmp_path: Path) -> None:
    from sessionpreplib.daw_processors.reaper import ReaperDawProcessor

    reaper_blank = ReaperDawProcessor(is_blank_project=True)
    res_reaper = resolve_daw_pan_law(reaper_blank, {"reaper_pan_law_db": -3.0})
    assert res_reaper == ResolvedPanLaw(-3.0, False, "REAPER", "")

    mono = np.sin(2 * np.pi * 440.0 * np.arange(4096, dtype=np.float64) / 48_000.0)
    p_mono = _write_wav(tmp_path / "m.wav", mono, subtype="DOUBLE")
    out = tmp_path / "reaper_blank_sum.wav"
    assert res_reaper is not None
    export_unaltered_sum(
        [RawSumTrackSource("m.wav", 1, (RawSumFileContribution(p_mono, tuple(passthrough_routes(1))),))],
        str(out),
        RawSumOptions(pan_law_db=res_reaper.pan_law_db, pan_law_compensated=res_reaper.compensated, output_format="float64"),
    )
    rendered, _ = sf.read(str(out), dtype="float64", always_2d=True)
    g_l, g_r = pan_gains(0.0, -3.0, compensated=False)
    assert _null_residual_db(rendered, np.column_stack([mono * g_l, mono * g_r])) < -300.0

    # Untrusted bool / positive / out-of-range config values fall back safely and invalid audit falls through to cached SF
    for dp in default_daw_processors():
        bad_cfg = {f"{dp.id}_pan_law_db": True}
        resolved = resolve_daw_pan_law(dp, bad_cfg)
        assert resolved is not None
        assert -24.0 <= resolved.pan_law_db <= 0.0

    invalid_audit_dp = SimpleNamespace(
        id="cubase",
        is_blank_project=False,
        template_name="Broken",
        audit_template=lambda config=None: SimpleNamespace(is_valid=False, pan_law_db=-6.0),
    )
    res_fallback = resolve_daw_pan_law(
        invalid_audit_dp, {}, cached_signal_flow={"pan_law_db": -4.5, "pan_law_compensated": False}
    )
    assert res_fallback == ResolvedPanLaw(-4.5, False, "Cubase / Nuendo", "Broken")


@pytest.mark.parametrize("fmt", ["float32", "float64", "pcm24"])
def test_non_finite_accumulator_overflow_and_inf_input_rejected_all_formats(
    tmp_path: Path, fmt: RawSumFormat
) -> None:
    n = 1024
    huge_pos = np.full((n, 2), 1e308, dtype=np.float64)
    huge_neg = np.full((n, 2), -1e308, dtype=np.float64)
    p_pos1 = _write_wav(tmp_path / "pos1.wav", huge_pos, subtype="DOUBLE")
    p_pos2 = _write_wav(tmp_path / "pos2.wav", huge_pos, subtype="DOUBLE")
    p_neg = _write_wav(tmp_path / "neg.wav", huge_neg, subtype="DOUBLE")

    inf_sources = [
        RawSumTrackSource("pos1", 2, (RawSumFileContribution(p_pos1, tuple(passthrough_routes(2))),)),
        RawSumTrackSource("pos2", 2, (RawSumFileContribution(p_pos2, tuple(passthrough_routes(2))),)),
    ]
    nan_sources = inf_sources + [
        RawSumTrackSource(
            "neg",
            2,
            (RawSumFileContribution(p_neg, (ChannelRoute(0, 0, 10.0), ChannelRoute(1, 1, 10.0))),),
        ),
    ]
    with np.errstate(over="ignore", invalid="ignore"):
        for tag, srcs in [("inf", inf_sources), ("nan", nan_sources)]:
            dest = tmp_path / f"ovf_{tag}_{fmt}.wav"
            with pytest.raises(ValueError, match="overflowed|exceeded"):
                export_unaltered_sum(srcs, str(dest), RawSumOptions(output_format=fmt))
            assert not dest.exists()

    inf_in = np.zeros((n, 2), dtype=np.float32)
    inf_in[10, 0] = np.inf
    p_inf_in = _write_wav(tmp_path / f"inf_in_{fmt}.wav", inf_in, subtype="FLOAT")
    dest_in = tmp_path / f"out_inf_in_{fmt}.wav"
    with pytest.raises(ValueError, match="Non-finite"):
        export_unaltered_sum(
            [RawSumTrackSource("inf_in", 2, (RawSumFileContribution(p_inf_in, tuple(passthrough_routes(2))),))],
            str(dest_in),
            RawSumOptions(output_format=fmt),
        )
    assert not dest_in.exists()
    assert list(tmp_path.glob("*.tmp.wav")) == []


def test_block_size_invariance_and_multi_block_batched_seeking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rng = np.random.default_rng(909)
    n = 7777
    mono = rng.uniform(-0.2, 0.2, size=n).astype(np.float64)
    stereo = rng.uniform(-0.2, 0.2, size=(n, 2)).astype(np.float64)
    pm = _write_wav(tmp_path / "m.wav", mono, subtype="DOUBLE")
    ps = _write_wav(tmp_path / "s.wav", stereo, subtype="DOUBLE")
    sources = [
        RawSumTrackSource("m.wav", 1, (RawSumFileContribution(pm, tuple(passthrough_routes(1))),)),
        RawSumTrackSource("s.wav", 2, (RawSumFileContribution(ps, tuple(passthrough_routes(2))),)),
    ]

    renders: list[np.ndarray] = []
    for blk in (1024, 1025, 4096, 65536):
        out = tmp_path / f"blk_{blk}.wav"
        export_unaltered_sum(sources, str(out), RawSumOptions(pan_law_db=-3.0, output_format="float64", block_frames=blk))
        arr, _ = sf.read(str(out), dtype="float64", always_2d=True)
        renders.append(arr)
    for arr in renders[1:]:
        assert _null_residual_db(arr, renders[0]) == float("-inf")

    # Force multi-group (> max_open) AND multi-block (total_blocks >= 3) seeking
    monkeypatch.setattr(raw_sum, "_MAX_OPEN_FILES", 2)
    monkeypatch.setattr(raw_sum, "_BATCHED_BLOCK_FRAMES", 2048)
    multi_srcs = []
    expected = np.zeros((n, 2), dtype=np.float64)
    for idx in range(5):
        sig = rng.uniform(-0.05, 0.05, size=(n, 2)).astype(np.float64)
        fp = _write_wav(tmp_path / f"grp_{idx}.wav", sig, subtype="DOUBLE")
        multi_srcs.append(RawSumTrackSource(f"grp_{idx}.wav", 2, (RawSumFileContribution(fp, tuple(passthrough_routes(2))),)))
        expected += sig
    blocks_seen: list[tuple[int, int]] = []
    out_batched = tmp_path / "batched_seek.wav"
    export_unaltered_sum(
        multi_srcs,
        str(out_batched),
        RawSumOptions(output_format="float64", block_frames=2048),
        progress_cb=lambda cur, tot, _m: blocks_seen.append((cur, tot)),
    )
    assert len(blocks_seen) >= 4
    batched_arr, _ = sf.read(str(out_batched), dtype="float64", always_2d=True)
    assert _null_residual_db(batched_arr, expected) == float("-inf")


def _strip_wav_peak_timestamp(raw: bytes) -> bytes:
    """Zero out libsndfile's 4-byte Unix-seconds timestamp inside a WAV PEAK chunk."""
    idx = raw.find(b"PEAK")
    if idx < 0 or idx + 16 > len(raw):
        return raw
    return raw[:idx + 12] + b"\x00\x00\x00\x00" + raw[idx + 16:]


def test_multirate_impulse_alignment_symmetry_headroom_silence_and_bad_options(tmp_path: Path) -> None:
    # Multi-rate sample-0 impulse alignment + repeat-run determinism (Tests 12, 13, 18)
    for sr in (44_100, 48_000, 96_000, 192_000):
        imp = np.zeros((2048, 2), dtype=np.float64)
        imp[0, 0] = 1.0
        imp[17, 1] = -0.5
        fp = _write_wav(tmp_path / f"imp_{sr}.wav", imp, sr=sr, subtype="DOUBLE")
        src = [RawSumTrackSource("imp", 2, (RawSumFileContribution(fp, tuple(passthrough_routes(2))),))]
        o1, o2 = tmp_path / f"o1_{sr}.wav", tmp_path / f"o2_{sr}.wav"
        export_unaltered_sum(src, str(o1), RawSumOptions(output_format="float64"))
        export_unaltered_sum(src, str(o2), RawSumOptions(output_format="float64"))
        assert _strip_wav_peak_timestamp(o1.read_bytes()) == _strip_wav_peak_timestamp(o2.read_bytes())
        arr, read_sr = sf.read(str(o1), dtype="float64", always_2d=True)
        assert read_sr == sr
        assert arr[0, 0] == 1.0 and arr[17, 1] == -0.5

    # L/R swap symmetry & non-unity / polarity-inverting route gains (Test 10)
    rng = np.random.default_rng(42)
    st = rng.uniform(-0.3, 0.3, size=(2048, 2)).astype(np.float64)
    p_st = _write_wav(tmp_path / "st.wav", st, subtype="DOUBLE")
    p_sw = _write_wav(tmp_path / "sw.wav", st[:, ::-1], subtype="DOUBLE")
    o_a, o_b = tmp_path / "sym_a.wav", tmp_path / "sym_b.wav"
    export_unaltered_sum(
        [RawSumTrackSource("st", 2, (RawSumFileContribution(p_st, tuple(passthrough_routes(2))),))],
        str(o_a), RawSumOptions(output_format="float64"),
    )
    export_unaltered_sum(
        [RawSumTrackSource("sw", 2, (RawSumFileContribution(p_sw, tuple(passthrough_routes(2))),))],
        str(o_b), RawSumOptions(output_format="float64"),
    )
    a_arr, _ = sf.read(str(o_a), dtype="float64", always_2d=True)
    b_arr, _ = sf.read(str(o_b), dtype="float64", always_2d=True)
    assert _null_residual_db(a_arr, b_arr[:, ::-1]) == float("-inf")

    o_pol = tmp_path / "pol_cancel.wav"
    export_unaltered_sum(
        [
            RawSumTrackSource("pos", 2, (RawSumFileContribution(p_st, (ChannelRoute(0, 0, 0.5), ChannelRoute(1, 1, 0.5))),)),
            RawSumTrackSource("neg", 2, (RawSumFileContribution(p_st, (ChannelRoute(0, 0, -0.5), ChannelRoute(1, 1, -0.5))),)),
            RawSumTrackSource("mute", 2, (RawSumFileContribution(p_st, (ChannelRoute(0, 0, 0.0), ChannelRoute(1, 1, 0.0))),)),
        ],
        str(o_pol), RawSumOptions(output_format="float64"),
    )
    res_pol_arr, _ = sf.read(str(o_pol), dtype="float64", always_2d=True)
    assert float(np.max(np.abs(res_pol_arr))) == 0.0

    # Silence +24 dBFS headroom & relative float32 null mark + known-bad reference check (Tests 6, 7, 9)
    p_sil = _write_wav(tmp_path / "sil.wav", np.zeros((1024, 2), dtype=np.float64), subtype="DOUBLE")
    res_sil = export_unaltered_sum(
        [RawSumTrackSource("sil", 2, (RawSumFileContribution(p_sil, tuple(passthrough_routes(2))),))],
        str(tmp_path / "out_sil.wav"), RawSumOptions(output_format="float32"),
    )
    assert res_sil.sample_peak_db == float("-inf") and res_sil.clipped_samples == 0

    hot_peak = 10.0 ** (24.0 / 20.0)
    hot = np.column_stack([
        hot_peak * np.sin(2 * np.pi * 1000.0 * np.arange(2048, dtype=np.float64) / 48_000.0),
        hot_peak * np.cos(2 * np.pi * 1000.0 * np.arange(2048, dtype=np.float64) / 48_000.0),
    ])
    p_hot = _write_wav(tmp_path / "hot24.wav", hot, subtype="DOUBLE")
    o_hot = tmp_path / "out_hot24.wav"
    res_hot = export_unaltered_sum(
        [RawSumTrackSource("hot", 2, (RawSumFileContribution(p_hot, tuple(passthrough_routes(2))),))],
        str(o_hot), RawSumOptions(output_format="float32"),
    )
    hot_arr, _ = sf.read(str(o_hot), dtype="float64", always_2d=True)
    assert res_hot.sample_peak_db == pytest.approx(24.0, abs=1e-3)
    assert _null_residual_db(hot_arr, hot) - 24.0 < -140.0
    # Known-bad reference (1-sample delay) must dramatically fail the null mark
    assert _null_residual_db(hot_arr[1:], hot[:-1]) - 24.0 > -25.0

    # Invalid options rejected cleanly
    for bad_opts in (
        RawSumOptions(pan_law_db=1.0),
        RawSumOptions(pan_law_db=-30.0),
        RawSumOptions(pan_law_db=float("nan")),
        RawSumOptions(output_format="wav16"),  # type: ignore[arg-type]
    ):
        with pytest.raises(ValueError):
            export_unaltered_sum(
                [RawSumTrackSource("sil", 2, (RawSumFileContribution(p_sil, tuple(passthrough_routes(2))),))],
                str(tmp_path / "bad_opt.wav"), bad_opts,
            )
