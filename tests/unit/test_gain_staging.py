"""Analytic envelope, PCM and fader oracles for the Peak-Capped RMS normalization plan."""

import html
import json
import math
import re
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from sessionpreplib.audio import load_track, resolve_rms_anchor
from sessionpreplib.daw_processor import resolve_transfer_audio
from sessionpreplib.detectors import SilenceDetector
from sessionpreplib.models import SessionContext, TrackContext
from sessionpreplib.pipeline import Pipeline
from sessionpreplib.processors.peak_capped_rms import PeakCappedRmsProcessor
from sessionpreplib.reports import save_json
from sessionpreplib.signal_flow.math import GAIN_MODE_CLIP_AND_FADER, resolve_track_staging


def _evaluate(samples, rate, filename="Bass_01.wav", **settings):
    track = TrackContext(
        filename, "", audio_data=samples, samplerate=rate,
        channels=1, total_samples=len(samples), duration_sec=len(samples) / rate,
        bitdepth="64-bit float", subtype="DOUBLE",
    )
    proc = PeakCappedRmsProcessor()
    proc.configure(settings)
    return proc.process(track)


@pytest.mark.parametrize("trim_db", [-6, -7])
def test_held_pcm_note_keeps_rms_normalization_across_input_trims(tmp_path, trim_db):
    rate = 48000
    frames = np.arange(62400)
    t = frames / rate
    cycle = np.sin(2 * np.pi * (frames % 480) / 480)
    held = cycle * np.minimum(1, t / .010) * np.clip((1 - t) / .040, 0, 1)
    path = tmp_path / "Note.wav"
    sf.write(path, held * 10**(trim_db / 20), rate, subtype="PCM_24")
    source, _ = sf.read(path)
    rms = np.sqrt(np.mean(source[480:960]**2))
    gain = 10**(-18 / 20) / rms
    track = load_track(str(path))
    pipeline = Pipeline([SilenceDetector()], [PeakCappedRmsProcessor()])
    session = SessionContext([track], {})
    pipeline.analyze_phase1(session)
    pipeline.analyze_phase2(session)
    pipeline.plan(session)
    result = track.processor_results["bimodal_normalize"]
    assert result.classification == "Auto (RMS)"
    assert result.data["governing"] == "RMS"
    pipeline.execute(session, str(tmp_path / "printed"))
    printed, _ = sf.read(tmp_path / "printed" / path.name)
    np.testing.assert_allclose(printed, source * gain, atol=2**-23, rtol=0)
    assert 20 * np.log10(max(abs(printed))) == pytest.approx(-18 + 10 * np.log10(2), abs=.0001)


def test_post_repair_signal_determines_peak_capped_rms_gain_and_report(tmp_path):
    from sessionpreplib.repairs import render_corrected

    rate = 48000
    samples = np.zeros(rate)
    samples[2400:8160] = 0.25  # unipolar pulse with significant DC mean
    path = tmp_path / "Pulse.wav"
    sf.write(path, samples, rate, subtype="PCM_24")
    track = load_track(str(path))
    track.repair_overrides["dc_remove"] = True
    proc = PeakCappedRmsProcessor()
    pipeline = Pipeline([SilenceDetector()], [proc], {})
    session = SessionContext([track], {})
    pipeline.analyze_phase1(session)
    pipeline.analyze_phase2(session)
    pipeline.plan(session)
    result = track.processor_results[proc.id]
    corrected = render_corrected(track.audio_data, rate, track.repair_recipe)
    expected_peak_db = 20 * math.log10(float(np.max(np.abs(corrected))))
    raw_rms_db = 20 * math.log10(0.25)
    assert result.data["detected_peak_db"] == pytest.approx(expected_peak_db, abs=0.01)
    # DC removal alters the pulse body RMS substantially relative to the unipolar raw pulse
    assert result.data["detected_rms_db"] < raw_rms_db - 1.0
    rendered = html.unescape(re.sub("<[^>]*>", " ", proc.render_html(result, track, verbose=True))).replace("−", "-")
    assert f"{result.data['detected_rms_db']:.1f} dBFS" in rendered


@pytest.mark.parametrize("force_peak,filename,expected_mode", [
    ("kick|snare", "Kick_01.wav", "Peak"),
    ("kick|snare", "SNARE_TOP.wav", "Peak"),
    ("kick|snare", "Bass_01.wav", "Auto"),
    ("", "Kick_01.wav", "Auto"),
])
def test_force_peak_regex_override(force_peak, filename, expected_mode):
    samples = np.tile([0.125, -0.125], 1000)
    result = _evaluate(samples, 2000, filename=filename, force_peak=force_peak)
    assert result.data["mode"] == expected_mode
    if expected_mode == "Peak":
        assert result.data["governing"] == "Peak"
        assert result.classification == "Peak"
        assert result.gain_db == pytest.approx(-6.0 - 20 * math.log10(0.125), abs=0.01)
    else:
        assert result.data["governing"] == "RMS"
        assert result.classification == "Auto (RMS)"


def test_rms_window_at_the_relative_gate_is_included():
    samples = np.tile([0.5, -0.25, 0.125], 100)
    width_db = 10 * np.log10(0.5**2) - 10 * np.log10(0.25**2)
    t_eq = TrackContext("eq.wav", "", audio_data=samples, samplerate=1000, channels=1,
                        total_samples=len(samples), bitdepth="64-bit float", subtype="DOUBLE",
                        duration_sec=len(samples) / 1000)
    t_ab = TrackContext("ab.wav", "", audio_data=samples, samplerate=1000, channels=1,
                        total_samples=len(samples), bitdepth="64-bit float", subtype="DOUBLE",
                        duration_sec=len(samples) / 1000)
    eq = resolve_rms_anchor(t_eq, window_ms=1, stereo_mode="avg", gate_relative_db=width_db, rms_anchor_mode="percentile", rms_percentile=25.0)
    ab = resolve_rms_anchor(t_ab, window_ms=1, stereo_mode="avg", gate_relative_db=width_db - 1e-8, rms_anchor_mode="percentile", rms_percentile=25.0)
    assert eq["rms_anchor_db"] == pytest.approx(20 * np.log10(0.25))
    assert ab["rms_anchor_db"] == pytest.approx(20 * np.log10(0.5))


@pytest.mark.parametrize("rate", [16000, 44100, 48000])
def test_percussion_backbeat_and_sustained_bass_phrase(rate):
    # Original four-note bass line and two-hit snare backbeat at 120 BPM.
    beat = np.arange(rate // 2) / rate
    smooth_gate = np.minimum(1.0, np.minimum(beat, 0.5 - beat) / 0.015)
    bass = np.concatenate([
        smooth_gate * (0.2 * np.sin(2 * np.pi * hz * beat) + 0.04 * np.sin(4 * np.pi * hz * beat))
        for hz in (110.0, 130.8128, 146.8324, 110.0)
    ])
    snare = np.zeros_like(bass)
    noise = np.random.default_rng(42).uniform(-0.35, 0.35, size=len(beat))
    hit = np.exp(-beat / 0.029) * (noise + 0.25 * np.sin(2 * np.pi * 185 * beat))
    for tick, accent in ((1, 0.8), (3, 1.0)):
        snare[tick * len(beat):(tick + 1) * len(beat)] = hit * accent
    assert _evaluate(snare, rate).data["governing"] == "Peak"
    assert _evaluate(bass, rate).data["governing"] == "RMS"


@pytest.mark.parametrize("stereo_mode,anchor,override,high,convention", [
    ("avg", "percentile", None, 0.25, "standard"),
    ("sum", "percentile", None, 0.25, "aes17"),
    ("avg", "max", None, 0.25, "aes17"),
    ("sum", "max", "Peak", 0.25, "standard"),
    ("avg", "percentile", None, 0.875, "aes17"),
])
def test_reported_target_gain_and_decoded_stereo_pcm(tmp_path, stereo_mode, anchor, override,
                                                    high, convention):
    envelope = np.repeat([0.125, high], [900, 100])
    envelope[::2] *= -1
    original = np.column_stack((envelope, -envelope))
    source = tmp_path / "Keys.wav"
    sf.write(source, original, 1000, subtype="PCM_24")
    track = load_track(str(source))
    track.classification_override = override
    config = dict(window=1, rms_anchor=anchor, rms_percentile=75, stereo_mode=stereo_mode,
                  dbfs_convention=convention, target_rms=-18.0, target_peak=-6.0, fader_headroom_db=0)
    processor = PeakCappedRmsProcessor()
    pipeline = Pipeline([SilenceDetector()], [processor], config, max_workers=1)
    session = SessionContext([track], config)
    pipeline.analyze_phase1(session)
    pipeline.analyze_phase2(session)
    pipeline.plan(session)
    result = track.processor_results[processor.id]
    amplitude = high if anchor == "max" else 0.125
    rms = 20 * math.log10(amplitude) + (10 * math.log10(2) if stereo_mode == "sum" else 0)
    peak_gain = -6.0 - 20 * math.log10(high)
    rms_gain = -18.0 - rms
    use_peak = override == "Peak" or (override is None and peak_gain < rms_gain)
    gain = peak_gain if use_peak else rms_gain
    assert result.data["detected_rms_db"] == pytest.approx(rms)
    assert result.gain_db == pytest.approx(gain)
    pipeline.execute(session, str(tmp_path / "printed"))
    decoded, rate = sf.read(tmp_path / "printed" / source.name, always_2d=True)
    assert rate == 1000
    np.testing.assert_allclose(decoded, original * 10 ** (gain / 20), rtol=0, atol=2**-23)
    report = tmp_path / "readings.json"
    save_json(session, config, str(report), [])
    receipt = json.loads(report.read_text(encoding="utf8"))["tracks"][0]["processing"]
    assert receipt["gain_applied_db"] == pytest.approx(gain, abs=0.005)
    assert receipt["fader_db"] == pytest.approx(-gain, abs=0.005)

    # Under AES17, ONLY RMS shifts by +3.01 dB; sample peak stays unshifted.
    rms_offset = 10 * math.log10(2) if convention == "aes17" else 0.0
    summary = html.unescape(re.sub("<[^>]*>", " ", processor.render_html(result))).replace("−", "-")
    expected_peak = 20 * math.log10(high) + gain
    expected_rms = rms + gain + rms_offset
    assert f"peak {expected_peak:.1f} dBFS" in summary
    assert f"RMS {expected_rms:.1f} dBFS" in summary


def test_linked_and_bypassed_tracks_reach_receipts_and_manifest_with_one_headroom_shift(tmp_path):
    config = {"_fader_ceiling_db": 6, "fader_headroom_mode": "custom", "fader_headroom_db": 3}
    tracks = []
    for name, manual, group in [
        ("Room L", 6, "Pair"), ("Room R", -2, "Pair"), ("Snare", -9, None),
        ("Bypassed", -20, "Pair"), ("Silent", -25, "Pair"),
    ]:
        path = tmp_path / f"{name}.wav"
        samples = np.zeros(4800) if name == "Silent" else np.tile([-0.0625, 0.0625], 2400)
        sf.write(path, samples, 48000, subtype="PCM_24")
        track = load_track(str(path))
        track.group = group
        track.manual_gain_db = manual
        tracks.append(track)
    tracks[3].processor_skip.add("bimodal_normalize")
    pipeline = Pipeline([SilenceDetector()], [PeakCappedRmsProcessor()],
                        config, max_workers=1)
    session = SessionContext(tracks, config)
    pipeline.analyze_phase1(session)
    pipeline.analyze_phase2(session)
    pipeline.plan(session)

    # Eligible gains are -2 (Pair, 1 logical unit) and -9 (Snare). v13 centers the bank within B=+3.0 dB.
    shift = session.gain_staging["bimodal_normalize"].fader_rebalance_shift
    assert shift <= -6.0 + 1e-6
    expected = {
        "Room L.wav": 2.0 + shift,
        "Room R.wav": 2.0 + shift,
        "Snare.wav": 9.0 + shift,
        "Bypassed.wav": 0.0,
    }
    assert expected["Snare.wav"] <= 3.0 + 1e-6
    for track in tracks[:3]:
        result = track.processor_results["bimodal_normalize"]
        assert result.gain_db + expected[track.filename] == pytest.approx(shift)
        for narrow in (True, False):
            rendered = html.unescape(pipeline.audio_processors[0].render_html(result, track, narrow=narrow))
            assert f"Fader rebalanced (P95): −{abs(shift):.1f} dB shift" in rendered
    assert tracks[4].processor_results["bimodal_normalize"].data["fader_offset"] == 0
    pipeline.prepare(session, str(tmp_path / "prepared"))
    outputs = {t.filename: t for t in session.output_tracks}
    assert {entry.output_filename for entry in session.transfer_manifest} == set(expected)
    for entry in session.transfer_manifest:
        output = outputs[entry.output_filename]
        media = resolve_transfer_audio(session, output)
        assert media.fader_db == 0.0
        staging = resolve_track_staging(session, output, GAIN_MODE_CLIP_AND_FADER)
        assert staging.fader_db == pytest.approx(expected[entry.output_filename])
        assert entry.group == ("Pair" if entry.output_filename != "Snare.wav" else None)
    pipeline.execute(session, str(tmp_path / "printed"))
    report_path = tmp_path / "results.json"
    save_json(session, config, str(report_path), [])
    records = json.loads(report_path.read_text(encoding="utf8"))["tracks"]
    assert {r["filename"]: r["processing"]["fader_db"] for r in records} == pytest.approx(
        {**expected, "Silent.wav": 0}, abs=0.01,
    )

    # Raising the -4 dB Room anchor to unity raises Snare from +3 to +7,
    # above the DAW's +6 dB maximum. The planner preserves relative balance.
    anchor_pipeline = Pipeline([SilenceDetector()], [PeakCappedRmsProcessor()],
                               dict(config, anchor="room l"), max_workers=1)
    anchor_pipeline.plan(session, preserve_selections={track.filename for track in tracks})
    faders = [t.processor_results["bimodal_normalize"].data["fader_offset"] for t in tracks]
    assert faders == pytest.approx([0, 0, 7, 0, 0])


@pytest.mark.parametrize("ceiling,headroom,gains,expected_shift,expected_faders", [
    # +6 dB DAW with default 8 dB headroom floors target max fader at 0.0 dB unity (NOT -2.0 dB)
    (6.0, 8.0, [-7.0, -3.0, 0.5], 7.0, [0.0, -4.0, -7.5]),
    # Boosted-only tracks (raw faders <= 0 dB) receive 0.0 dB shift on +6 dB / 8 dB headroom
    (6.0, 8.0, [2.0, 4.0], 0.0, [-2.0, -4.0]),
    # Pro Tools (+12 dB) with 8 dB headroom keeps +4.0 dB max fader
    (12.0, 8.0, [-7.0, -3.0], 3.0, [4.0, 0.0]),
    # Studio Pro (+10 dB) with 8 dB headroom keeps +2.0 dB max fader
    (10.0, 8.0, [-7.0, -3.0], 5.0, [2.0, -2.0]),
    # Low headroom (+6 dB ceiling, 3 dB headroom) still caps at +3.0 dB
    (6.0, 3.0, [-7.0, -3.0], 4.0, [3.0, -1.0]),
    # Zero headroom disables rebalancing
    (6.0, 0.0, [-7.0, -3.0], 0.0, [7.0, 3.0]),
])
def test_fader_rebalance_unity_floor_clamps_low_ceiling_daws_to_zero_db(
    ceiling: float,
    headroom: float,
    gains: list[float],
    expected_shift: float,
    expected_faders: list[float],
) -> None:
    """_rebalance_and_anchor floors target max fader at max(0.0, ceiling - headroom_db)."""
    from sessionpreplib.gain_staging import apply_group_gains
    from sessionpreplib.models import GAIN_STAGING_PRESERVE_MIX, ProcessorResult

    tracks = []
    for idx, g in enumerate(gains):
        tc = TrackContext(f"T{idx}.wav", "", None, 48000, 1, 4800, "24", "PCM_24", 0.1)
        tc.processor_results["bimodal_normalize"] = ProcessorResult(
            "bimodal_normalize", g, "Auto (Peak)", "Peak",
            {"gain_db": g, "gain_db_individual": g, "fader_offset": -g},
        )
        tracks.append(tc)
    session = SessionContext(
        tracks=tracks,
        config={"_fader_ceiling_db": ceiling, "fader_headroom_db": headroom},
        processors=[PeakCappedRmsProcessor()],
        gain_staging_mode=GAIN_STAGING_PRESERVE_MIX,
    )
    apply_group_gains(
        session, linked_groups=set(), headroom_db=headroom, anchor=None,
        solver_mode="legacy_v12", allow_disk_reload=False,
    )
    assert session.gain_staging["bimodal_normalize"].fader_rebalance_shift == pytest.approx(-expected_shift)
    actual = [t.processor_results["bimodal_normalize"].data["fader_offset"] for t in tracks]
    assert actual == pytest.approx(expected_faders)


@pytest.mark.parametrize("gain_mode", [GAIN_MODE_CLIP_AND_FADER, "trim_and_fader"])
def test_reaper_track_staging_clamps_fader_and_pulls_back_pre_gain_at_limits(tmp_path, gain_mode: str) -> None:
    """resolve_reaper_track_staging clamps upper/lower faders, double saturation, baked bypass, and non-finite ceiling."""
    from sessionpreplib.daw_processors.reaper_signal_flow import resolve_reaper_track_staging
    from sessionpreplib.models import GAIN_STAGING_PRESERVE_MIX, ProcessorResult

    wav = tmp_path / "Hot.wav"
    sf.write(wav, np.zeros(4800), 48000, subtype="PCM_24")

    def _run(gain_db: float, fader_off: float, ceiling: Any, *, baked: bool = False):
        tc = TrackContext("Hot.wav", str(wav), None, 48000, 1, 4800, "24", "PCM_24", 0.1)
        if baked:
            tc.processed_filepath = str(wav)
            tc.applied_processors = ["bimodal_normalize"]
            tc.prepared_fader_db = fader_off
        tc.processor_results["bimodal_normalize"] = ProcessorResult(
            "bimodal_normalize", gain_db, "Auto (Peak)", "Peak",
            {"gain_db": gain_db, "gain_db_individual": gain_db, "fader_offset": fader_off},
        )
        session = SessionContext(
            tracks=[tc], config={}, prepare_state="ready" if baked else "none",
            gain_staging_mode=GAIN_STAGING_PRESERVE_MIX,
        )
        return resolve_reaper_track_staging(session, tc, gain_mode=gain_mode, fader_ceiling_db=ceiling)

    is_clip = gain_mode == GAIN_MODE_CLIP_AND_FADER
    # 1. Upper fader clamp (+10.0 > +6.0 ceiling) pulls back pre-gain to preserve 0.0 dB net
    p_hi = _run(-10.0, 10.0, 6.0)
    pre_hi = p_hi.clip_gain_db if is_clip else p_hi.trim_gain_db
    assert p_hi.fader_db == pytest.approx(6.0)
    assert pre_hi == pytest.approx(-6.0)
    assert pre_hi + p_hi.fader_db == pytest.approx(0.0)

    # 2. Lower fader clamp (-150.0 < -144.0 floor) pulls back pre-gain to preserve -130.0 dB net
    p_lo = _run(20.0, -150.0, 12.0)
    pre_lo = p_lo.clip_gain_db if is_clip else p_lo.trim_gain_db
    assert p_lo.fader_db == pytest.approx(-144.0)
    assert pre_lo == pytest.approx(14.0)
    assert pre_lo + p_lo.fader_db == pytest.approx(-130.0)

    # 3. Double saturation (pre-gain hits +24 dB cap while fader hits -144 dB floor) stays finite & bounded
    p_sat = _run(24.0, -200.0, 12.0)
    assert p_sat.fader_db == pytest.approx(-144.0)

    # 4. Non-finite/boolean ceiling safely falls back to 12.0 dB instead of bypassing clamp
    for bad_ceil in (float("nan"), float("inf"), True):
        p_bad = _run(-18.0, 18.0, bad_ceil)
        assert p_bad.fader_db == pytest.approx(12.0)
        assert (p_bad.clip_gain_db if is_clip else p_bad.trim_gain_db) == pytest.approx(-12.0)

    # 5. Baked prepared track does not apply pre-gain clamp-and-pullback
    p_baked = _run(-10.0, 4.0, 6.0, baked=True)
    assert p_baked.clip_gain_db == 0.0 and p_baked.trim_gain_db == 0.0
    assert p_baked.fader_db == pytest.approx(4.0)


def test_logic_default_active_daw_ceiling_clamps_to_6db() -> None:
    """default_active_daw_fader_ceiling_db clamps Logic Pro template ceilings to 6.0 dB."""
    from sessionpreplib.daw_processors.config_specs import default_active_daw_fader_ceiling_db

    cfg = {
        "protools_enabled": False,
        "dawproject_enabled": False,
        "reaper_enabled": False,
        "logic_enabled": True,
        "logic_templates": [{"name": "Mix", "template_path": "/tmp/Mix.logicx", "fader_ceiling_db": 18.0}],
    }
    assert default_active_daw_fader_ceiling_db(cfg) == pytest.approx(6.0)
    cfg["logic_templates"][0]["fader_ceiling_db"] = True
    assert default_active_daw_fader_ceiling_db(cfg) == pytest.approx(6.0)
