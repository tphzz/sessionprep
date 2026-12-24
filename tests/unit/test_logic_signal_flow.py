"""Unit tests for Logic Pro signal-flow adapter, Region Gain quantization, and Slot 1 Gain inspection."""

from __future__ import annotations

from pathlib import Path
import shutil

import numpy as np
import pytest
import soundfile as sf

from sessionpreplib.config import default_config
from sessionpreplib.daw_processors.audio_src import _stream_resample_wav, convert_and_write_wav
from sessionpreplib.daw_processors.logic import LogicDawProcessor
from sessionpreplib.daw_processors.logic_audit import SUPPORTED_LOGIC_FORMATS, resolve_blank_logic_seed
from sessionpreplib.daw_processors.logic_signal_flow import (
    LOGIC_FADER_MAX_DB,
    _gain_switches_neutral,
    _parse_logic_levels,
    inspect_logic_slot1_gain,
    logic_to_mixer_session,
    normalize_logic_gain_mode,
    resolve_logic_track_staging,
)
from sessionpreplib.daw_processors.logic_writer import apply_bus_signal_flow_to_data, apply_slot1_utility_gain
from sessionpreplib.gain_staging import apply_group_gains
from sessionpreplib.models import (
    GAIN_STAGING_OFF,
    GAIN_STAGING_UNITY,
    ProcessorResult,
    SessionContext,
    TrackContext,
    TransferEntry,
)


def _make_wav_track(tmp_path: Path, name: str, amp: float, gain_db: float, *, ch: int = 1, grp: str = "KIK") -> TrackContext:
    sr = 48000
    t = np.arange(sr) / sr
    sig = amp * np.sin(2 * np.pi * 120 * t)
    if ch == 2:
        sig = np.column_stack([sig, amp * np.cos(2 * np.pi * 120 * t)])
    p = tmp_path / name
    sf.write(p, sig.astype(np.float32), sr, subtype="PCM_24")
    tc = TrackContext(
        filename=name, filepath=str(p), audio_data=None, samplerate=sr, channels=ch,
        total_samples=sr, bitdepth="24-bit", subtype="PCM_24", duration_sec=1.0, group=grp,
    )
    tc.processor_results["bimodal_normalize"] = ProcessorResult(
        processor_id="bimodal_normalize", classification="RMS", gain_db=gain_db, method="rms",
        data={"gain_db": gain_db, "fader_offset": -gain_db},
    )
    return tc


def test_logic_track_staging_preserves_rebalance_anchor_and_ceiling_balance(tmp_path: Path) -> None:
    from sessionpreplib.processors.peak_capped_rms import PeakCappedRmsProcessor

    tc_hot = _make_wav_track(tmp_path, "hot_snare.wav", 0.9, gain_db=-10.3)
    tc_quiet = _make_wav_track(tmp_path, "quiet_pad.wav", 0.25, gain_db=4.4)
    cfg = default_config()
    cfg["_fader_ceiling_db"] = LOGIC_FADER_MAX_DB
    sess = SessionContext(
        tracks=[tc_hot, tc_quiet], output_tracks=[tc_hot, tc_quiet], config=cfg, processors=[PeakCappedRmsProcessor()]
    )

    # (a) Rebalanced with 4.0 dB headroom against Logic's +6.0 dB fader ceiling
    apply_group_gains(sess, linked_groups=set(), headroom_db=4.0, anchor=None, allow_disk_reload=False)
    p_hot = resolve_logic_track_staging(sess, tc_hot, gain_mode="clip_gain_and_fader")
    p_quiet = resolve_logic_track_staging(sess, tc_quiet, gain_mode="clip_gain_and_fader")
    assert p_hot.fader_db <= LOGIC_FADER_MAX_DB and p_hot.fader_db <= 2.5
    assert abs((p_hot.clip_gain_db + p_hot.fader_db) - (p_quiet.clip_gain_db + p_quiet.fader_db)) < 0.01

    # (b) Rebalanced with 0.0 dB headroom
    apply_group_gains(sess, linked_groups=set(), headroom_db=0.0, anchor=None, allow_disk_reload=False)
    p_hot0 = resolve_logic_track_staging(sess, tc_hot, gain_mode="clip_gain_and_fader")
    p_quiet0 = resolve_logic_track_staging(sess, tc_quiet, gain_mode="clip_gain_and_fader")
    assert p_hot0.fader_db <= LOGIC_FADER_MAX_DB
    assert abs((p_hot0.clip_gain_db + p_hot0.fader_db) - (p_quiet0.clip_gain_db + p_quiet0.fader_db)) < 0.01

    # (c) Un-rebalanced hot track still preserves 0.00 dB net gain under +6.0 dB fader ceiling
    tc_raw_hot = _make_wav_track(tmp_path, "raw_hot.wav", 0.9, gain_db=-10.3)
    sess_raw = SessionContext(tracks=[tc_raw_hot], output_tracks=[tc_raw_hot], config=cfg)
    p_rg = resolve_logic_track_staging(sess_raw, tc_raw_hot, gain_mode="clip_gain_and_fader")
    assert p_rg.fader_db <= LOGIC_FADER_MAX_DB
    assert (p_rg.clip_gain_db + p_rg.fader_db) == pytest.approx(0.0, abs=0.01)
    p_tr = resolve_logic_track_staging(sess_raw, tc_raw_hot, gain_mode="trim_and_fader", apply_trim_gain=True)
    assert p_tr.fader_db <= LOGIC_FADER_MAX_DB
    assert (p_tr.trim_gain_db + p_tr.fader_db) == pytest.approx(0.0, abs=0.01)

    # (d) Named anchor keeps anchor fader at 0.0 dB and zero relative spread
    tc_a = _make_wav_track(tmp_path, "anchor_snare.wav", 0.5, gain_db=-3.0, grp="SNR")
    tc_b = _make_wav_track(tmp_path, "bg_pad.wav", 0.3, gain_db=2.0, grp="PAD")
    sess_anc = SessionContext(
        tracks=[tc_a, tc_b], output_tracks=[tc_a, tc_b], config=cfg, processors=[PeakCappedRmsProcessor()]
    )
    apply_group_gains(sess_anc, linked_groups=set(), headroom_db=0.0, anchor="anchor_snare", allow_disk_reload=False)
    pa = resolve_logic_track_staging(sess_anc, tc_a, gain_mode="clip_gain_and_fader")
    pb = resolve_logic_track_staging(sess_anc, tc_b, gain_mode="clip_gain_and_fader")
    assert pa.fader_db == pytest.approx(0.0, abs=0.01)
    assert pb.fader_db == pytest.approx(-5.0, abs=0.01)
    assert abs((pa.clip_gain_db + pa.fader_db) - (pb.clip_gain_db + pb.fader_db)) < 0.01

    # (e) Unity, Off, apply_trim_gain=False, and mode aliases
    sess_u = SessionContext(tracks=[tc_quiet], output_tracks=[tc_quiet], config=cfg, gain_staging_mode=GAIN_STAGING_UNITY)
    pu = resolve_logic_track_staging(sess_u, tc_quiet, gain_mode="clip_gain_and_fader")
    assert pu.clip_gain_db == pytest.approx(4.0) and pu.fader_db == pytest.approx(0.0)
    sess_off = SessionContext(tracks=[tc_quiet], output_tracks=[tc_quiet], config=cfg, gain_staging_mode=GAIN_STAGING_OFF)
    poff = resolve_logic_track_staging(sess_off, tc_quiet, gain_mode="clip_gain_and_fader")
    assert poff.clip_gain_db == 0.0 and poff.trim_gain_db == 0.0 and poff.fader_db == 0.0
    p_no_trim = resolve_logic_track_staging(sess_raw, tc_raw_hot, gain_mode="trim_and_fader", apply_trim_gain=False)
    assert p_no_trim.trim_gain_db == 0.0 and p_no_trim.fader_db == 0.0
    assert normalize_logic_gain_mode("region_gain_and_fader") == "clip_gain_and_fader"
    assert normalize_logic_gain_mode("region_gain_unity") == "clip_gain_and_fader"
    assert normalize_logic_gain_mode("trim") == "trim_and_fader"


def test_logic_slot1_gain_detector_rejects_bypassed_and_dirty_balance() -> None:
    from logicxkit.logic.services.arrange.project_copy import find_project
    from logicxkit.logic.services.arrange.stacks import read_tracks
    from logicxkit.logic.services.mixer.binding import bound_channels
    from logicxkit.logic.services.mixer.plugin_params import load_tables, set_by_name
    from logicxkit.logic.services.mixer.slots import set_slot_bypass
    from logicxkit.logic.services.mixer.transplant import slot_at
    from logicxkit.logic.services.stream.stream import HEADER, project_records
    from logicxkit.logic.services.stream.validate import writing_formats
    from logicxkit.logicx.container import project_data

    seed = resolve_blank_logic_seed()
    assert seed is not None
    data = project_data(find_project(seed))
    oid = int(read_tracks(data)[0]["object_id"])
    owner = bound_channels(data)[oid]

    with writing_formats(SUPPORTED_LOGIC_FORMATS):
        data, applied = apply_slot1_utility_gain(data, owner, -3.5, stereo=False, object_id=oid)
    assert applied
    clean = inspect_logic_slot1_gain(data, owner, object_id=oid)
    assert clean is not None and clean.is_clean_donor and clean.gain_db == pytest.approx(-3.5, abs=0.05)

    # Automated Slot 1 is rejected as non-clean
    auto_chk = inspect_logic_slot1_gain(data, owner, automated_slot1_objects={oid}, object_id=oid)
    assert auto_chk is not None and not auto_chk.is_clean_donor

    # Bypassed Slot 1 Gain is detected as non-clean donor, and apply_slot1_utility_gain unbypasses & patches it (Q1)
    rec = slot_at(data, owner, 1)
    assert rec is not None
    byp_raw = set_slot_bypass(rec.raw, True)
    byp_data = data[:24] + b"".join(
        byp_raw if (r.owner == rec.owner and r.key == rec.key and r.raw == rec.raw) else r.raw
        for r in project_records(data)
    )
    byp_chk = inspect_logic_slot1_gain(byp_data, owner, object_id=oid)
    assert byp_chk is not None and byp_chk.is_bypassed and not byp_chk.is_clean_donor
    with writing_formats(SUPPORTED_LOGIC_FORMATS):
        unbyp_data, applied2 = apply_slot1_utility_gain(byp_data, owner, 2.0, stereo=False, object_id=oid)
    assert applied2
    after_unbyp = inspect_logic_slot1_gain(unbyp_data, owner, object_id=oid)
    assert after_unbyp is not None and not after_unbyp.is_bypassed and after_unbyp.gain_db == pytest.approx(2.0, abs=0.05)

    # Non-zero Balance is detected as dirty donor, yet patching Gain in place preserves Balance (Q2)
    table = load_tables().get((183, 815))
    assert table is not None
    dirty_payload = set_by_name(table, rec.raw[HEADER:], {"Balance": 25.0})
    dirty_data = data[:24] + b"".join(
        rec.raw[:HEADER] + dirty_payload if (r.owner == rec.owner and r.key == rec.key and r.raw == rec.raw) else r.raw
        for r in project_records(data)
    )
    dirty_chk = inspect_logic_slot1_gain(dirty_data, owner, object_id=oid)
    assert dirty_chk is not None and not dirty_chk.is_clean_donor
    with writing_formats(SUPPORTED_LOGIC_FORMATS):
        patched_dirty, applied_dirty = apply_slot1_utility_gain(dirty_data, owner, -4.5, stereo=False, object_id=oid)
    assert applied_dirty
    patched_chk = inspect_logic_slot1_gain(patched_dirty, owner, object_id=oid)
    assert patched_chk is not None and not patched_chk.is_clean_donor and patched_chk.gain_db == pytest.approx(-4.5, abs=0.05)


def test_logic_to_mixer_session_and_preview_signal_flow_with_overrides(tmp_path: Path) -> None:
    from logicxkit.logic._edit import bump_track_count
    from logicxkit.logic.services.arrange.project_copy import find_project
    from logicxkit.logic.services.arrange.stack_summing import create_summing_stack
    from logicxkit.logic.services.arrange.stacks import read_tracks
    from logicxkit.logic.services.stream.validate import writing_formats
    from logicxkit.logicx.container import project_data

    # Create a template with 1 Summing Stack ("KIK")
    tpl = tmp_path / "OneStack.logicx"
    seed = resolve_blank_logic_seed()
    assert seed is not None
    shutil.copytree(seed, tpl)
    df = tpl / "Alternatives" / "000" / "ProjectData"
    raw = df.read_bytes()
    with writing_formats(SUPPORTED_LOGIC_FORMATS):
        oid = int(read_tracks(raw)[0]["object_id"])
        raw, _s = create_summing_stack(raw, name="KIK", members=[oid])
    df.write_bytes(raw)
    bump_track_count(df, by=1)

    mmap = logic_to_mixer_session(project_data(find_project(tpl)), sample_rate=48000)
    names = {t.name for t in mmap.mixer.tracks}
    assert "KIK" in names and "Stereo Out" in names

    # Run offline Signal Flow preview with 2 hot tracks summing into KIK
    tc1 = _make_wav_track(tmp_path, "Kick_In.wav", 0.55, gain_db=0.0, grp="KIK")
    tc2 = _make_wav_track(tmp_path, "Kick_Out.wav", 0.55, gain_db=0.0, grp="KIK")
    cfg = default_config()
    sess = SessionContext(tracks=[tc1, tc2], output_tracks=[tc1, tc2], config=cfg, project_name="SFTest")
    sess.transfer_manifest = [
        TransferEntry(entry_id="e1", output_filename="Kick_In.wav", daw_track_name="Kick_In", group="KIK"),
        TransferEntry(entry_id="e2", output_filename="Kick_Out.wav", daw_track_name="Kick_Out", group="KIK"),
    ]
    proc = LogicDawProcessor(instance_index=0, template_name="OneStack", template_path=str(tpl))
    proc.configure(cfg)
    proc.fetch(sess)
    kik_id = next(f["id"] for f in sess.daw_state[proc.id]["folders"] if f["name"] == "KIK")
    sess.daw_state[proc.id]["assignments"] = {"e1": kik_id, "e2": kik_id}

    graph = proc.preview_signal_flow(sess)
    assert graph is not None
    assert "KIK" in graph.nodes and "Stereo Out" in graph.nodes
    kik_node = graph.nodes["KIK"]
    assert kik_node.recommended_fader_db <= LOGIC_FADER_MAX_DB + 1e-6

    # Verify bus_fader_overrides take effect
    sess.daw_state[proc.id]["bus_fader_overrides"] = {"KIK": -2.5}
    graph_ov = proc.preview_signal_flow(sess)
    assert graph_ov is not None
    assert graph_ov.nodes["KIK"].is_overridden
    assert graph_ov.nodes["KIK"].recommended_fader_db == pytest.approx(-2.5, abs=0.05)


def test_logic_preview_matches_transfer_when_track_shares_stack_name(tmp_path: Path) -> None:
    tc = _make_wav_track(tmp_path, "Kick.wav", 0.5, gain_db=0.0, grp="Kick")
    cfg = default_config()
    cfg["logic_strip_scope"] = "off"
    sess = SessionContext(tracks=[tc], output_tracks=[tc], config=cfg, project_name="SameName")
    sess.transfer_manifest = [TransferEntry("e1", "Kick.wav", "Kick", group="Kick")]

    proc = LogicDawProcessor(is_blank_project=True)
    proc.configure(cfg)
    proc.fetch(sess)
    sess.daw_state[proc.id]["assignments"] = {"e1": "blank_group:Kick"}

    preview = proc.preview_signal_flow(sess)
    assert preview is not None
    assert "Kick" in preview.nodes and preview.nodes["Kick"].track_type == "RoutingFolder"
    assert preview.edges
    assert preview.nodes["Stereo Out"].pre_insert_peak_db is not None

    dest = tmp_path / "SameName.logicx"
    res = proc.transfer(sess, str(dest))
    assert res and all(r.success for r in res)
    sf_dict = sess.daw_state[proc.id]["signal_flow"]
    assert sf_dict is not None
    tx_peak = sf_dict["nodes"]["Stereo Out"]["pre_insert_peak_db"]
    assert tx_peak is not None
    assert abs(preview.nodes["Stereo Out"].pre_insert_peak_db - float(tx_peak)) <= 0.1


def test_logic_slot1_nonfinite_safety_switch_guard_and_failed_bus_fader(monkeypatch: pytest.MonkeyPatch) -> None:
    import struct

    from logicxkit.logic._binary import find_blocks
    from logicxkit.logic.services.arrange.project_copy import find_project
    from logicxkit.logic.services.arrange.stacks import read_tracks
    from logicxkit.logic.services.mixer.binding import bound_channels
    from logicxkit.logic.services.mixer.levels import read_levels
    from logicxkit.logic.services.mixer.transplant import slot_at
    from logicxkit.logic.services.stream.stream import HEADER, project_records, reassemble
    from logicxkit.logic.services.stream.validate import writing_formats
    from logicxkit.logicx.container import project_data

    seed = resolve_blank_logic_seed()
    assert seed is not None
    base = project_data(find_project(seed))
    oid = int(read_tracks(base)[0]["object_id"])
    owner = bound_channels(base)[oid]

    # Non-finite gains (NaN, +inf, -inf) must resolve to 0.0 dB, NEVER +24.0 dB
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        with writing_formats(SUPPORTED_LOGIC_FORMATS):
            d_nf, ok = apply_slot1_utility_gain(base, owner, bad_val, stereo=False, object_id=oid)
        assert ok
        chk = inspect_logic_slot1_gain(d_nf, owner, object_id=oid)
        assert chk is not None and chk.gain_db == pytest.approx(0.0, abs=1e-3)

    # Unmapped switch mutation (float index 6 != neutral donor) marks dirty donor, patches Gain preserving switch (Q2),
    # while automated Slot 1 refuses patching and blocks the compensating bus fader boost!
    with writing_formats(SUPPORTED_LOGIC_FORMATS):
        d_clean, _ = apply_slot1_utility_gain(base, owner, 0.0, stereo=False, object_id=oid)
    rec = slot_at(d_clean, owner, 1)
    assert rec is not None
    payload = bytearray(rec.raw[HEADER:])
    off = find_blocks(bytes(payload))[0][0] + 12 + 6 * 4
    struct.pack_into("<f", payload, off, 1.0)
    d_sw = reassemble(
        d_clean,
        [rec.raw[:HEADER] + bytes(payload) if r.raw == rec.raw else r.raw for r in project_records(d_clean)],
    )
    sw_chk = inspect_logic_slot1_gain(d_sw, owner, object_id=oid)
    assert sw_chk is not None and not sw_chk.is_clean_donor

    with writing_formats(SUPPORTED_LOGIC_FORMATS):
        d_dirty_ok, failed_dirty, _tlog_d, flog_d = apply_bus_signal_flow_to_data(
            d_sw, {"BusA": owner}, {"BusA": oid}, {"BusA": -6.0}, {"BusA": 6.0},
            apply_trim_gain=True, fader_ceiling_db=6.0, auto_slot1=set(),
        )
    assert "BusA" not in failed_dirty and len(flog_d) == 1
    assert inspect_logic_slot1_gain(d_dirty_ok, owner, object_id=oid).gain_db == pytest.approx(-6.0, abs=0.05)  # type: ignore[union-attr]
    # Preserved non-default switch float at index 6
    rec_after = slot_at(d_dirty_ok, owner, 1)
    assert rec_after is not None and struct.unpack_from("<f", rec_after.raw[HEADER:], off)[0] == pytest.approx(1.0)

    # Automated Slot 1 blocks trim write AND skips compensating fader boost
    with writing_formats(SUPPORTED_LOGIC_FORMATS):
        d_after, failed, _tlog, flog = apply_bus_signal_flow_to_data(
            d_sw, {"BusA": owner}, {"BusA": oid}, {"BusA": -6.0}, {"BusA": 6.0},
            apply_trim_gain=True, fader_ceiling_db=6.0, auto_slot1={oid},
        )
    assert "BusA" in failed and flog == []
    assert abs(read_levels(d_after)[owner]["fader_db"]) < 0.2

    # _gain_switches_neutral fails closed if donor reference floats cannot be loaded
    import sessionpreplib.daw_processors.logic_signal_flow as lsf

    monkeypatch.setattr(lsf, "_neutral_gain_donor_floats", lambda: ())
    assert _gain_switches_neutral(rec.raw[HEADER:]) is False


def test_logic_mixer_session_pan_symmetry_and_real_stereo_out() -> None:
    from logicxkit.logic.services.arrange.project_copy import find_project
    from logicxkit.logic.services.mixer.binding import channels
    from logicxkit.logic.services.mixer.levels import fader_word, set_levels
    from logicxkit.logic.services.stream.validate import writing_formats
    from logicxkit.logicx.container import project_data

    # Negative mono pan divides by 64.0; positive divides by 63.0
    assert _parse_logic_levels({"fader_db": 0.0, "pan_display": -64, "mute": False}, fmt="Mono")[1] == -100.0
    assert _parse_logic_levels({"fader_db": 0.0, "pan_display": -32, "mute": False}, fmt="Mono")[1] == -50.0
    assert _parse_logic_levels({"fader_db": 0.0, "pan_display": 63, "mute": False}, fmt="Mono")[1] == 100.0

    # Real Output 1-2 fader & Slot 1 insert are reflected on Stereo Out MixerTrack
    seed = resolve_blank_logic_seed()
    assert seed is not None
    data = project_data(find_project(seed))
    out_ow = next(ow for ow, ch in channels(data).items() if ch.label in ("Output 1-2", "Stereo Out"))
    with writing_formats(SUPPORTED_LOGIC_FORMATS):
        data, _ = set_levels(data, {out_ow: {"fader_fixed": fader_word(-3.5)}})
        data, ok = apply_slot1_utility_gain(data, out_ow, -1.5, stereo=True)
    assert ok
    mmap = logic_to_mixer_session(data, sample_rate=48000, apply_trim_gain=True)
    master = next(t for t in mmap.mixer.tracks if t.name == "Stereo Out")
    assert master.volume_db == pytest.approx(-3.5, abs=0.15)
    assert len(master.inserts) == 1
    assert master.slot_a_trim is not None and master.slot_a_trim.gain_db == pytest.approx(-1.5, abs=0.05)


def test_audio_src_passband_aliasing_streaming_equivalence_and_safety(tmp_path: Path) -> None:
    # 1. 48 -> 44.1 kHz passband flatness (20 kHz) and alias floor (23.9 kHz)
    t48 = np.arange(48000) / 48000.0
    for freq, lo_db, hi_db in [(1000, -0.05, 0.05), (20000, -0.05, 0.05), (23900, -200.0, -120.0)]:
        src = tmp_path / f"s48_{freq}.wav"
        dst = tmp_path / f"d44_{freq}.wav"
        sf.write(src, (0.5 * np.sin(2 * np.pi * freq * t48)).astype(np.float64), 48000, subtype="DOUBLE")
        convert_and_write_wav(src, dst, target_sr=44100, bit_depth=32, wav_subtype="FLOAT")
        y, sr = sf.read(dst, dtype="float64")
        assert sr == 44100
        mid = y[len(y) // 4 : 3 * len(y) // 4]
        db = 20.0 * np.log10(max(1e-12, float(np.max(np.abs(mid))) / 0.5))
        assert lo_db <= db <= hi_db, f"48->44.1 {freq} Hz measured {db:.2f} dB"

    # 2. Streaming overlap-save matches whole-file SRC to < -135 dBFS on odd frame length
    n_odd = 60007
    sig = 0.4 * np.sin(2 * np.pi * 997 * np.arange(n_odd) / 44100.0)
    s_odd = tmp_path / "odd44.wav"
    d_whole = tmp_path / "odd48_whole.wav"
    d_stream = tmp_path / "odd48_stream.wav"
    sf.write(s_odd, sig.astype(np.float64), 44100, subtype="DOUBLE")
    convert_and_write_wav(s_odd, d_whole, target_sr=48000, bit_depth=32, wav_subtype="FLOAT")
    _stream_resample_wav(s_odd, d_stream, target_sr=48000, bit_depth=32, wav_subtype="FLOAT", src_sr=44100, channels=1)
    yw, _ = sf.read(d_whole, dtype="float64")
    ys, _ = sf.read(d_stream, dtype="float64")
    assert len(yw) == len(ys)
    max_err_db = 20.0 * np.log10(max(1e-12, float(np.max(np.abs(yw - ys)))))
    assert max_err_db < -135.0

    # 3. Non-finite sample rejection & >0 dBFS PCM_24 clip_peaks reporting
    bad_wav = tmp_path / "nan.wav"
    sf.write(bad_wav, np.array([0.0, np.nan, 0.0], dtype=np.float32), 48000, subtype="FLOAT")
    with pytest.raises(ValueError, match="Non-finite"):
        convert_and_write_wav(bad_wav, tmp_path / "nan_out.wav", target_sr=48000, bit_depth=24)

    hot_wav = tmp_path / "hot_float.wav"
    sf.write(hot_wav, (1.5 * np.sin(2 * np.pi * 440 * np.arange(4800) / 48000.0)).astype(np.float32), 48000, subtype="FLOAT")
    peaks: list[float] = []
    convert_and_write_wav(hot_wav, tmp_path / "hot_pcm24.wav", target_sr=48000, bit_depth=24, clip_peaks=peaks)
    assert peaks and peaks[0] == pytest.approx(1.5, abs=0.05)


def test_logic_declared_pan_law_compensated_and_uncompensated_signal_flow(tmp_path: Path) -> None:
    from logicxkit.logic._edit import bump_track_count
    from logicxkit.logic.services.arrange.stack_summing import create_summing_stack
    from logicxkit.logic.services.arrange.stacks import read_tracks
    from logicxkit.logic.services.stream.stream import project_records, reassemble
    from logicxkit.logic.services.stream.validate import writing_formats
    from sessionpreplib.daw_processors.logic_audit import (
        GNOS_PAN_LAW_OFFSET,
        LOGIC_PAN_LAWS,
        read_logic_pan_law,
    )
    from sessionpreplib.signal_flow.math import pan_gains

    # 1. Compensated pan law gives exact 0.0 dB at center and +|depth| dB at hard L/R
    for depth in (-3.0, -4.5, -6.0):
        gl_c, gr_c = pan_gains(0.0, depth, compensated=True)
        assert gl_c == pytest.approx(1.0, abs=1e-6) and gr_c == pytest.approx(1.0, abs=1e-6)
        gl_l, gr_l = pan_gains(-100.0, depth, compensated=True)
        assert 20.0 * np.log10(gl_l) == pytest.approx(-depth, abs=1e-4) and gr_l == 0.0
        gl_u, _ = pan_gains(0.0, depth, compensated=False)
        assert 20.0 * np.log10(gl_u) == pytest.approx(depth, abs=1e-4)

    # 2. All 7 Logic Pan Law enum codes decode cleanly from gnoS[178]
    seed = resolve_blank_logic_seed()
    assert seed is not None
    base_data = (seed / "Alternatives" / "000" / "ProjectData").read_bytes()
    assert read_logic_pan_law(base_data) == LOGIC_PAN_LAWS[0x02]

    def _patch_pan_code(raw_data: bytes, code: int) -> bytes:
        out: list[bytes] = []
        for rec in project_records(raw_data):
            if rec.tag == b"gnoS":
                buf = bytearray(rec.raw)
                buf[GNOS_PAN_LAW_OFFSET] = code
                out.append(bytes(buf))
            else:
                out.append(rec.raw)
        return reassemble(raw_data, out)

    for code, expected in LOGIC_PAN_LAWS.items():
        assert read_logic_pan_law(_patch_pan_code(base_data, code)) == expected

    # 3. Signal Flow honors template's declared pan law: -3 dB compensated (0x02) vs -3 dB uncompensated (0x01)
    # produces an exact +3.0 dB difference on centered mono tracks summed into a stereo Summing Stack
    tc = _make_wav_track(tmp_path, "MonoKick.wav", 0.25, gain_db=0.0, ch=1, grp="KIK")
    cfg = default_config()
    cfg["logic_strip_scope"] = "off"
    cfg["logic_pan_law_db"] = -6.0  # Must be overridden by template's declared gnoS pan law!
    peaks_by_code: dict[int, float] = {}
    for code in (0x01, 0x02):
        tpl = tmp_path / f"Pan_{code}.logicx"
        shutil.copytree(seed, tpl)
        df = tpl / "Alternatives" / "000" / "ProjectData"
        with writing_formats(SUPPORTED_LOGIC_FORMATS):
            d = _patch_pan_code(df.read_bytes(), code)
            oid = int(read_tracks(d)[0]["object_id"])
            d, _ = create_summing_stack(d, name="KIK", members=[oid])
        df.write_bytes(d)
        bump_track_count(df, by=1)

        sess = SessionContext(tracks=[tc], output_tracks=[tc], config=cfg, project_name=f"PanTest{code}")
        sess.transfer_manifest = [TransferEntry("e1", "MonoKick.wav", "MonoKick", group="KIK")]
        proc = LogicDawProcessor(instance_index=0, template_name=f"Pan{code}", template_path=str(tpl))
        proc.configure(cfg)
        proc.fetch(sess)
        kik_id = next(f["id"] for f in sess.daw_state[proc.id]["folders"] if f["name"] == "KIK")
        sess.daw_state[proc.id]["assignments"] = {"e1": kik_id}
        g = proc.preview_signal_flow(sess)
        assert g is not None and g.nodes["KIK"].pre_insert_peak_db is not None
        peaks_by_code[code] = float(g.nodes["KIK"].pre_insert_peak_db)
    assert (peaks_by_code[0x02] - peaks_by_code[0x01]) == pytest.approx(3.0, abs=0.1)
