"""Clean-room registry, encoders, and decoders for all 17 Avid stock AAX plugins.

Covers every Pro Tools stock state format (``elck``, ``All ``, ``MD_3``, ``PiII``) plus
parameter automation metadata (``plugin_lane_meta``).

Portions derived from knobmob/ptx-session-kit (MIT), Copyright (c) 2026 John Forward / knobmob prod.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
import struct
from typing import Any

from .models import PtxValidationError
from .plugin_trim_reader import avid_trim_db_to_i32, avid_trim_i32_to_db
from .writer_primitives import build_zchunk, encode_lp_str

_I32_MIN = -0x8000_0000
_I32_MAX = 0x7FFF_FFFF


@dataclass(frozen=True)
class StockPluginSpec:
    """Binary identity & state format descriptor for an Avid stock AAX plugin."""

    name: str
    bundle_id: str
    mfr: bytes
    prod: bytes
    mono17: bytes
    mono38: bytes
    stereo17: bytes
    stereo38: bytes
    fmt: str  # "elck", "All ", "MD_3", "PiII"
    version: int
    latency_code: int = 0
    mono_to_stereo: bool = False
    force_stereo_1017: bool = False
    be_len_override: int | None = None


STOCK_AVID_PLUGINS: tuple[StockPluginSpec, ...] = (
    StockPluginSpec("EQ3 1-Band", "com.digidesign.aax.eq3.1band", b"Digi", b"1be3", b"1emr", b"1emr", b"1esr", b"1esr", "elck", -1),
    StockPluginSpec("EQ3 7-Band", "com.digidesign.aax.eq3.7band", b"Digi", b"47e3", b"7emr", b"7emr", b"7esr", b"7esr", "elck", -1),
    StockPluginSpec("Channel Strip", "com.avid.aax.sdk.ChannelStrip", b"AVID", b"ChSt", b"CMRT", b"CMRT", b"CSRT", b"CSRT", "elck", -1, latency_code=0x64),
    StockPluginSpec("Dyn3 Compressor/Limiter", "com.avid.aax.dyn3.Compressor", b"Digi", b"dn3c", b"CMRT", b"CMRT", b"CSRT", b"CSRT", "elck", -1, latency_code=0x64),
    StockPluginSpec("AutoPan", "com.avid.aax.tl.AutoPan", b"TrLn", b"APan", b"rtms", b"rtms", b"rtss", b"rtss", "elck", -1, latency_code=0x64, mono_to_stereo=True),
    StockPluginSpec("Click II", "com.avid.aax.sdk.megaclick", b"Digi", b"clik", b"CkRT", b"CkRT", b"CkRT", b"CkRT", "elck", -1, be_len_override=36),
    StockPluginSpec("Trim", "com.avid.aax.trim", b"Digi", b"Trim", b"TR11", b"TR11", b"TR11", b"TR11", "All ", 2),
    StockPluginSpec("D-Verb", "com.avid.aax.dverb", b"Digi", b"Rvrb", b"movh", b"movh", b"stvh", b"stvh", "All ", 1),
    StockPluginSpec("Dither", "com.avid.aax.dither", b"Digi", b"Dthr", b"msrd", b"msrd", b"ssrd", b"ssrd", "All ", 1, force_stereo_1017=True),
    StockPluginSpec("POW-r Dither", "com.avid.aax.powr", b"Digi", b"POWr", b"mmpr", b"mmpr", b"sspr", b"sspr", "All ", 1),
    StockPluginSpec("Time Adjuster", "com.avid.aax.timeadjuster", b"Digi", b"PIGD", b"11pl", b"11pl", b"11pl", b"11pl", "All ", 3),
    StockPluginSpec("BF-76", "com.avid.aax.bf76", b"BFD ", b"1176", b"mm76", b"mm76", b"mm76", b"mm76", "All ", 10, latency_code=0x64),
    StockPluginSpec("Sci-Fi", "com.avid.aax.scifi", b"Digi", b"SciF", b"RMSF", b"stmo", b"RMSF", b"stmo", "All ", 1),
    StockPluginSpec("Lo-Fi", "com.avid.aax.lofi", b"Digi", b"LoFi", b"RMLF", b"ltmo", b"RMLF", b"ltmo", "All ", 1),
    StockPluginSpec("SansAmp PSA-1", "com.avid.aax.sansamp", b"BFD ", b"PSA1", b"mmps", b"mmps", b"mmps", b"mmps", "All ", 5),
    StockPluginSpec("Mod Delay III", "com.avid.aax.moddelay3", b"Avid", b"mdl3", b"xmm3", b"xmm3", b"xss3", b"xss3", "MD_3", 8, be_len_override=92),
    StockPluginSpec("Pitch II", "com.avid.aax.pitch", b"Digi", b"Pish", b"mmPi", b"mmPi", b"ssPi", b"ssPi", "PiII", 1),
)

_BY_NAME: dict[str, StockPluginSpec] = {s.name.lower(): s for s in STOCK_AVID_PLUGINS}
_BY_BUNDLE: dict[str, StockPluginSpec] = {s.bundle_id.lower(): s for s in STOCK_AVID_PLUGINS}
_BY_PROD: dict[str, StockPluginSpec] = {s.prod.decode("latin1").lower(): s for s in STOCK_AVID_PLUGINS}

_ELCK_DEFAULTS: dict[str, tuple[tuple[str, float, bool], ...]] = {
    "EQ3 1-Band": (
        ("l_hak1", 0.0, False), ("d_gain", 0.0, True), ("d_ctrf", 1000.0, True), ("d_bndw", 1.0, True),
        ("l_slop", 1.0, False), ("l_type", 3.0, False), ("d_trim", 0.0, True), ("l_Phse", 0.0, False),
    ),
    "EQ3 7-Band": (
        ("l_hak3", 0.0, False), ("l_hak1", 0.0, False), ("d_inpt", 0.0, True), ("d_outp", 0.0, True),
        ("l_Phse", 0.0, False), ("l_hprg", 1.0, False), ("l_in 1", 0.0, False), ("d_hpfq", 1.0, True),
        ("l_hpfs", 0.0, False), ("d_frq1", 20.0, True), ("l_in 2", 1.0, False), ("d_gai2", 0.0, True),
        ("d_frq2", 100.0, True), ("d_bnd2", 1.0, True), ("l_lfrg", 1.0, False), ("l_in 3", 1.0, False),
        ("d_gai3", 0.0, True), ("d_frq3", 200.0, True), ("d_bnd3", 1.0, True), ("l_in 4", 1.0, False),
        ("d_gai4", 0.0, True), ("d_frq4", 1000.0, True), ("d_bnd4", 1.0, True), ("l_in 5", 1.0, False),
        ("d_gai5", 0.0, True), ("d_frq5", 2000.0, True), ("d_bnd5", 1.0, True), ("l_in 6", 1.0, False),
        ("d_gai6", 0.0, True), ("d_frq6", 6000.0, True), ("d_bnd6", 1.0, True), ("l_hfrg", 1.0, False),
        ("l_lprg", 1.0, False), ("l_in 7", 0.0, False), ("d_lpfq", 1.0, True), ("l_lpfs", 0.0, False),
        ("d_frq7", 20000.0, True), ("l_hak2", 0.0, False),
    ),
    "Dyn3 Compressor/Limiter": (
        ("d_sldG", 0.0, True), ("d_sld2", 3.0, True), ("d_sld1", 0.01, True), ("d_sld3", 0.08, True),
        ("d_sldD", 0.0, True), ("d_sldC", -24.0, True), ("l_Phse", 0.0, False), ("d_HiFF", 20000.0, True),
        ("l_HiRG", 1.0, False), ("l_HiFE", 0.0, False), ("d_LoFF", 20.0, True), ("l_LoRG", 1.0, False),
        ("l_LoFE", 0.0, False), ("l_sldE", 0.0, False),
    ),
    "AutoPan": (
        ("d_outg", 0.0, True), ("d_angl", 0.0, True), ("d_posi", 100.0, True), ("d_sprd", 75.0, True),
        ("d_wdth", 100.0, True), ("d_offs", 50.0, True), ("l_mods", 0.0, False), ("l_dirn", 0.0, False),
        ("d_temp", 120.0, True), ("l_wave", 0.0, False), ("l_mtrg", 0.0, False), ("l_ones", 0.0, False),
        ("l_mbck", 0.0, False), ("l_etrg", 0.0, False), ("l_dura", 12.0, False), ("d_thrs", -20.0, True),
        ("d_attk", 10.0, True), ("d_rels", 20.0, True), ("l_ukey", 0.0, False), ("d_stem", 120.0, True),
        ("l_ftem", 0.0, False), ("l_vers", 0.0, False),
    ),
    "Channel Strip": (
        ("l_Process Order", 0.0, False), ("l_Phase Switch In/Out", 0.0, False), ("d_Input Trim", 0.0, True),
        ("d_Fader Volume", 0.0, True), ("l_Fader Volume Pre/Post", 0.0, False), ("l_Fader Volume On/Off", 1.0, False),
        ("l_EQ On/Off", 1.0, False), ("l_Filters On/Off", 1.0, False), ("l_Dynamics On/Off", 1.0, False),
        ("l_Dynamics Range", 0.0, False), ("l_Dynamics Reveal", 0.0, False), ("l_EQ Range", 0.0, False),
        ("l_EQ Reveal", 0.0, False), ("l_Meters Tab", 0.0, False), ("l_Order Tab", 0.0, False),
        ("l_Dynamics Tab", 1.0, False), ("l_EQ Tab", 0.0, False), ("l_Cmp In/Out", 1.0, False),
        ("d_Cmp Ratio", 1.0, True), ("d_Cmp Knee", 0.0, True), ("d_Cmp Attack Time", 0.0001, True),
        ("d_Cmp Release Time", 0.2, True), ("d_Cmp Gain Makeup", 0.0, True), ("d_Cmp Threshold", -24.0, True),
        ("d_Cmp Depth", -36.0, True), ("l_Exp In/Out", 1.0, False), ("d_Exp Ratio", 1.0, True),
        ("d_Exp Knee", 0.0, True), ("d_Exp Attack Time", 2e-5, True), ("d_Exp Release Time", 0.2, True),
        ("d_Exp Threshold", -58.0, True), ("d_Exp Depth", -36.0, True), ("d_Exp Hold Time", 0.001, True),
        ("d_Exp Hysteresis", 0.0, True), ("l_Sc Filter In/Out", 1.0, False), ("l_Sc Filter Type", 0.0, False),
        ("d_Sc Filter Frequency", 20.0, True), ("l_Sc Listen In/Out", 0.0, False), ("l_Sc Source", 0.0, False),
        ("l_Sc Detector Type Avg/Pk", 1.0, False), ("l_EQ Low In/Out", 1.0, False), ("l_EQ Low Type", 0.0, False),
        ("d_EQ Low Gain", 0.0, True), ("d_EQ Low Frequency", 41.2, True), ("d_EQ Low Q", 0.5, True),
        ("l_EQ Low Listen In/Out", 0.0, False), ("l_EQ Low-Mid In/Out", 1.0, False), ("d_EQ Low-Mid Gain", 0.0, True),
        ("d_EQ Low-Mid Frequency", 329.0, True), ("d_EQ Low-Mid Q", 0.5, True), ("l_EQ Low-Mid Listen In/Out", 0.0, False),
        ("l_EQ High-Mid In/Out", 1.0, False), ("d_EQ High-Mid Gain", 0.0, True), ("d_EQ High-Mid Frequency", 2630.0, True),
        ("d_EQ High-Mid Q", 0.5, True), ("l_EQ High-Mid Listen In/Out", 0.0, False), ("l_EQ High In/Out", 1.0, False),
        ("l_EQ High Type", 0.0, False), ("d_EQ High Gain", 0.0, True), ("d_EQ High Frequency", 10500.0, True),
        ("d_EQ High Q", 0.5, True), ("l_EQ High Listen In/Out", 0.0, False), ("l_Filter 1 In/Out", 0.0, False),
        ("l_Filter 1 Type", 0.0, False), ("d_Filter 1 Frequency", 20.6, True), ("d_Filter 1 Q", 0.5, True),
        ("l_Filter 1 Slope 12/24dB", 0.0, False), ("l_Filter 1 Listen In/Out", 0.0, False), ("l_Filter 2 In/Out", 0.0, False),
        ("l_Filter 2 Type", 1.0, False), ("d_Filter 2 Frequency", 21000.0, True), ("d_Filter 2 Q", 0.5, True),
        ("l_Filter 2 Slope 12/24dB", 0.0, False), ("l_Filter 2 Listen In/Out", 0.0, False),
    ),
    "Click II": (("d_AcAt", 0.5, True), ("d_UnAt", 0.5, True)),
}

_ALL_DEFAULTS: dict[str, tuple[int, ...]] = {
    "Trim": (0x41104100, _I32_MIN, _I32_MIN, _I32_MIN),
    "D-Verb": (_I32_MIN, _I32_MAX, 0x20FFFFFF, _I32_MAX, 0x60000000, 0, 0x40AB3680, _I32_MAX, _I32_MIN, 0),
    "Dither": (0, _I32_MAX, _I32_MAX),
    "POW-r Dither": (_I32_MAX, _I32_MIN),
    "Time Adjuster": (0, 0, 0, 0, 0, 0, 4, 4),
    "BF-76": (-558345749, 558345748, -730144512, 816043929, _I32_MIN, _I32_MAX),
    "Sci-Fi": (_I32_MAX, _I32_MIN, _I32_MIN, _I32_MIN, _I32_MIN, _I32_MIN, _I32_MIN),
    "Lo-Fi": (_I32_MAX, _I32_MAX, _I32_MAX, _I32_MIN, _I32_MIN, 0, _I32_MIN, _I32_MIN),
    "SansAmp PSA-1": (0, -1073741824, 0, -42949673, 858993459, 85899345, 644245094, 515396075, 747324309),
}

_ALL_PARAM_SLOTS: dict[str, tuple[tuple[int, str], ...]] = {
    "D-Verb": ((0, "algorithm_norm"), (1, "size_norm"), (2, "decay_norm"), (3, "mix"), (4, "diffusion"), (8, "pre_delay_norm")),
    "BF-76": ((0, "input"), (1, "output"), (2, "attack"), (3, "release"), (4, "ratio"), (5, "meter_mode")),
    "Sci-Fi": ((0, "input_level"), (1, "effect_type"), (2, "effect_frequency"), (3, "effect_depth"), (4, "slot_4"), (5, "mod_depth"), (6, "mod_rate_slew_thresh")),
    "Lo-Fi": ((0, "sample_rate_norm"), (1, "sample_size_norm"), (2, "anti_alias_norm"), (3, "noise_norm"), (6, "distortion"), (7, "saturation")),
    "SansAmp PSA-1": ((0, "pre_amp"), (1, "buzz"), (2, "punch"), (3, "crunch"), (4, "drive"), (5, "low"), (6, "high"), (7, "level")),
    "Dither": ((0, "bit_resolution_norm"), (1, "noise_shaping_norm"), (2, "dither_type_norm")),
    "POW-r Dither": ((0, "bit_resolution_norm"), (1, "noise_shaping_norm")),
}

_FRIENDLY_ELCK_ALIASES: dict[str, dict[str, str]] = {
    "EQ3 1-Band": {"gain_db": "d_gain", "freq_hz": "d_ctrf", "q": "d_bndw", "trim_db": "d_trim", "phase_invert": "l_Phse", "type": "l_type", "slope": "l_slop"},
    "EQ3 7-Band": {"input_gain_db": "d_inpt", "output_gain_db": "d_outp", "phase_invert": "l_Phse", "hpf_hz": "d_frq1", "lpf_hz": "d_frq7"},
    "Dyn3 Compressor/Limiter": {"threshold_db": "d_sldC", "ratio": "d_sld2", "attack_s": "d_sld1", "release_s": "d_sld3", "knee_db": "d_sldG", "makeup_gain_db": "d_sldD", "phase_invert": "l_Phse"},
}


_GLOBAL_FRIENDLY_ELCK_ALIASES: dict[str, str] = {
    alias: target
    for mapping in _FRIENDLY_ELCK_ALIASES.values()
    for alias, target in mapping.items()
}


def resolve_elck_param_key(key: str, plugin_name: str | None = None) -> str:
    """Resolve a friendly alias (e.g. ``'threshold_db'``) to its raw ``elck`` tag (e.g. ``'d_sldC'``)."""
    if plugin_name is not None:
        specific = _FRIENDLY_ELCK_ALIASES.get(plugin_name, {}).get(key)
        if specific is not None:
            return specific
    return _GLOBAL_FRIENDLY_ELCK_ALIASES.get(key, key)


def lookup_stock_plugin(query: str) -> StockPluginSpec | None:
    """Look up any of the 17 stock Avid plugins by display name, bundle ID, or product 4CC."""
    key = query.strip().lower()
    return _BY_NAME.get(key) or _BY_BUNDLE.get(key) or _BY_PROD.get(key)


def trim_db_to_norm(db: float, range_db: float = 6.0) -> float:
    """Convert Avid Trim gain in dB to normalized ``[0.0..1.0]`` via the canonical 10-bit Pro Tools taper."""
    return _be_i32_to_norm(avid_trim_db_to_i32(db, range_db=range_db))


def _norm_to_be_i32(norm: float) -> int:
    fv = float(norm)
    if not math.isfinite(fv):
        raise PtxValidationError(f"Normalized parameter value must be finite, got {norm!r}")
    scaled = int(round((fv - 0.5) * 4_294_967_296.0))
    return max(_I32_MIN, min(_I32_MAX, scaled))


def _be_i32_to_norm(val: int) -> float:
    return round(val / 4_294_967_296.0 + 0.5, 6)


def _click_extra() -> bytes:
    acc = b"Classic Click Acc".ljust(60, b"\x00")
    main = b"Classic Click".ljust(60, b"\x00")
    tail = struct.pack(">9i", 13, 2, _I32_MIN, _I32_MIN, 2, _I32_MIN, _I32_MIN, _I32_MAX, _I32_MAX)
    return struct.pack(">ii", 224, 1) + b"DigiclikCkRTAll " + (b"\x00" * 32) + struct.pack(">ii", 35, 36) + acc + struct.pack(">I", 17) + main + tail


def _pack_elck(spec_name: str, overrides: Mapping[str, Any]) -> bytes:
    defs = _ELCK_DEFAULTS.get(spec_name, ())
    valid_names = {pname for pname, _, _ in defs}
    aliases = _FRIENDLY_ELCK_ALIASES.get(spec_name, {})
    norm_ovr: dict[str, Any] = {}
    for k, v in overrides.items():
        mapped = aliases.get(k, k)
        if mapped in valid_names:
            norm_ovr[mapped] = v
        elif f"d_{mapped}" in valid_names:
            norm_ovr[f"d_{mapped}"] = v
        elif f"l_{mapped}" in valid_names:
            norm_ovr[f"l_{mapped}"] = v
        else:
            raise PtxValidationError(f"Unknown parameter {k!r} for stock plugin {spec_name!r}")
    out = bytearray(b"\x01\x01\x01\x01")
    for pname, default_val, is_float in defs:
        nb = pname.encode("ascii")
        pad = (4 - ((len(nb) + 1) % 4)) % 4
        out.extend(nb + b"\x00" + (b"\x00" * pad))
        val = norm_ovr.get(pname, default_val)
        if is_float:
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise PtxValidationError(f"Parameter {pname!r} must be numeric, got {val!r}")
            fv = float(val)
            if not math.isfinite(fv):
                raise PtxValidationError(f"Parameter {pname!r} must be finite, got {val!r}")
            out.extend(struct.pack(">d", fv))
        else:
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                raise PtxValidationError(f"Parameter {pname!r} must be a finite integer, got {val!r}")
            iv = int(val)
            if not (_I32_MIN <= iv <= _I32_MAX):
                raise PtxValidationError(f"Parameter {pname!r} out of i32 range: {val!r}")
            out.extend(struct.pack(">i", iv))
    if spec_name == "Click II":
        out.extend(_click_extra())
    return bytes(out)


def _parse_i32_delay(val: Any, label: str) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise PtxValidationError(f"{label} must be a finite integer, got {val!r}")
    fv = float(val)
    if not math.isfinite(fv):
        raise PtxValidationError(f"{label} must be finite: {val!r}")
    d = int(round(fv))
    if not (_I32_MIN <= d <= _I32_MAX):
        raise PtxValidationError(f"{label} out of i32 range: {d}")
    return d


def _pack_all(spec_name: str, overrides: Mapping[str, Any]) -> bytes:
    vals = list(_ALL_DEFAULTS.get(spec_name, ()))
    consumed: set[str] = set()
    if spec_name == "Trim" and len(vals) >= 4:
        if "gain_range_db" in overrides:
            consumed.add("gain_range_db")
            raw_rng = overrides["gain_range_db"]
            if isinstance(raw_rng, bool) or not isinstance(raw_rng, (int, float)) or not math.isfinite(float(raw_rng)):
                raise PtxValidationError(f"gain_range_db must be finite: {raw_rng!r}")
            vals[3] = _I32_MAX if float(raw_rng) >= 12.0 else _I32_MIN
        rng = 12.0 if vals[3] > 0 else 6.0
        if "gain_db" in overrides:
            consumed.add("gain_db")
            raw_g = overrides["gain_db"]
            if isinstance(raw_g, bool) or not isinstance(raw_g, (int, float)) or not math.isfinite(float(raw_g)):
                raise PtxValidationError(f"gain_db must be finite: {raw_g!r}")
            vals[0] = avid_trim_db_to_i32(float(raw_g), range_db=rng)
        elif "gain_norm" in overrides:
            consumed.add("gain_norm")
            raw_n = overrides["gain_norm"]
            if isinstance(raw_n, bool) or not isinstance(raw_n, (int, float)) or not math.isfinite(float(raw_n)):
                raise PtxValidationError(f"gain_norm must be finite: {raw_n!r}")
            vals[0] = _norm_to_be_i32(float(raw_n))
        if "phase_invert" in overrides:
            consumed.add("phase_invert")
            vals[1] = _I32_MAX if bool(overrides["phase_invert"]) else _I32_MIN
        if "mute" in overrides:
            consumed.add("mute")
            vals[2] = _I32_MAX if bool(overrides["mute"]) else _I32_MIN
    elif spec_name == "Time Adjuster" and len(vals) >= 8:
        if "delay_samples" in overrides:
            consumed.add("delay_samples")
            vals[6] = vals[7] = _parse_i32_delay(overrides["delay_samples"], "delay_samples")
        if "delay_samples_l" in overrides:
            consumed.add("delay_samples_l")
            vals[6] = _parse_i32_delay(overrides["delay_samples_l"], "delay_samples_l")
        if "delay_samples_r" in overrides:
            consumed.add("delay_samples_r")
            vals[7] = _parse_i32_delay(overrides["delay_samples_r"], "delay_samples_r")
    else:
        for idx, key in _ALL_PARAM_SLOTS.get(spec_name, ()):
            if key in overrides and idx < len(vals):
                consumed.add(key)
                raw_v = overrides[key]
                if isinstance(raw_v, bool) or not isinstance(raw_v, (int, float)) or not math.isfinite(float(raw_v)):
                    raise PtxValidationError(f"Parameter {key!r} must be finite: {raw_v!r}")
                vals[idx] = _norm_to_be_i32(float(raw_v))
    unknown = set(overrides) - consumed
    if unknown:
        raise PtxValidationError(f"Unknown parameter(s) {sorted(unknown)} for stock plugin {spec_name!r}")
    return struct.pack(f">{len(vals)}i", *vals)


def _pack_md3(c38: bytes) -> bytes:
    head = struct.pack(
        ">12i", _I32_MAX, _I32_MAX, _I32_MIN, _I32_MIN, _I32_MAX, _I32_MAX,
        -0x73333333, -0x73333333, _I32_MAX, _I32_MAX, _I32_MIN, _I32_MIN,
    )
    mid = struct.pack(">5i", -0x448676F3, -0x6739CE74, -0x6739CE74, _I32_MIN, _I32_MIN)
    return head + (b"\x00" * 10) + mid + (b"\x00" * 11) + b"\x01\x00\x00" + struct.pack(">II", 57, 8) + b"Avidmdl3" + c38 + b"ShHi" + (b"\x00" * 33)


def _pack_piii() -> bytes:
    hdr = struct.pack(">4I3d", 1, 0x0100_0000, 0x0100_0000, 3, 1.0, 0.03, 0.5) + (b"\x00" * 24)
    ch = struct.pack(">d", 100.0) + (b"\x00" * 8) + struct.pack(">Q", 0x40D5_887F_FFFF_FFFD) + (b"\x00" * 20)
    return (hdr + ch + ch)[:-4]


def build_stock_plugin_1017(spec: StockPluginSpec, *, use_stereo: bool = True) -> bytes:
    """Serialize a canonical ``0x1017`` (v9) plugin registry entry for *spec*."""
    is_st = use_stereo and (spec.stereo17 != spec.mono17 or spec.force_stereo_1017)
    c17 = spec.stereo17 if use_stereo else spec.mono17
    if spec.mono_to_stereo and not use_stereo:
        mid, tail4, ch_in, ch_out = b"\x01\x00\x02\x01", b"\x00\x01\x00\x01", 1, 2
    elif is_st:
        mid, tail4, ch_in, ch_out = b"\x02\x01\x02\x01", b"\x01\x01\x01\x01", 2, 2
    else:
        mid, tail4, ch_in, ch_out = b"\x01\x00\x01\x00", b"\x00\x00\x00\x00", 1, 1
    body = (
        b"\x03"
        + encode_lp_str(spec.name)
        + spec.mfr[::-1] + spec.prod[::-1] + c17[::-1]
        + mid
        + struct.pack("<HB", spec.latency_code, 0)
        + encode_lp_str(spec.bundle_id)
        + tail4
        + struct.pack("<II", ch_in, ch_out)
    )
    return build_zchunk(0x1017, body, version=9)


def build_stock_plugin_1038(
    spec: StockPluginSpec,
    *,
    use_stereo: bool = True,
    params: Mapping[str, Any] | None = None,
) -> bytes:
    """Serialize a complete, zero-blob ``0x1038`` (v2) DSP state chunk for any of the 17 stock plugins."""
    ovr = dict(params or {})
    c38 = spec.stereo38 if use_stereo else spec.mono38
    if spec.fmt == "elck":
        fmt_b, cname, payload = b"elck", b"Complete Controls State".ljust(32, b"\x00"), _pack_elck(spec.name, ovr)
    elif spec.fmt == "All ":
        fmt_b, cname, payload = b"All ", b"\x00" * 32, _pack_all(spec.name, ovr)
    elif spec.fmt == "MD_3":
        if ovr:
            raise PtxValidationError(f"Stock plugin {spec.name!r} does not accept parameter overrides: {sorted(ovr)}")
        fmt_b, cname, payload = b"MD_3", b"\x00" * 32, _pack_md3(c38)
    elif spec.fmt == "PiII":
        if ovr:
            raise PtxValidationError(f"Stock plugin {spec.name!r} does not accept parameter overrides: {sorted(ovr)}")
        fmt_b, cname, payload = b"PiII", b"\x00" * 32, _pack_piii()
    else:
        raise PtxValidationError(f"Unsupported stock plugin format: {spec.fmt!r}")
    be_sz = 56 + (spec.be_len_override if spec.be_len_override is not None else len(payload))
    inner = struct.pack(">Ii", be_sz, spec.version) + spec.mfr + spec.prod + c38 + fmt_b + cname + payload
    d1038 = struct.pack("<II", 1, len(inner)) + inner + b"\x00\x00\x00\x00"
    return build_zchunk(0x1038, d1038, version=2)


def decode_stock_binary_params(plugin_name: str, state_type_4cc: str, raw_payload: bytes) -> dict[str, Any] | None:
    """Decode non-``elck`` Avid stock plugin payloads (``All ``, ``MD_3``, ``PiII``)."""
    spec = lookup_stock_plugin(plugin_name)
    if state_type_4cc == "All " and spec is not None and len(raw_payload) >= 8:
        cnt = len(raw_payload) // 4
        vals = struct.unpack_from(f">{cnt}i", raw_payload, 0)
        if spec.name == "Trim" and cnt >= 4:
            gn = _be_i32_to_norm(vals[0])
            gr = 12.0 if vals[3] > 0 else 6.0
            return {
                "gain_norm": gn,
                "gain_db": avid_trim_i32_to_db(vals[0], range_db=gr),
                "phase_invert": vals[1] > 0,
                "mute": vals[2] > 0,
                "gain_range_db": gr,
                "master_bypass": bool(cnt >= 5 and vals[4] > 0),
            }
        if spec.name == "Time Adjuster" and cnt >= 8:
            return {"delay_samples_l": vals[6], "delay_samples_r": vals[7], "master_bypass": bool(cnt >= 9 and vals[8] > 0)}
        slots = _ALL_PARAM_SLOTS.get(spec.name)
        if slots:
            out: dict[str, Any] = {k: _be_i32_to_norm(vals[idx]) for idx, k in slots if idx < cnt}
            base_len = len(_ALL_DEFAULTS.get(spec.name, ()))
            out["master_bypass"] = bool(cnt > base_len and vals[base_len] > 0)
            return out
    if state_type_4cc == "MD_3" and len(raw_payload) >= 78:
        v = struct.unpack_from(">12i", raw_payload, 0)
        return {"mix_norm": _be_i32_to_norm(v[0]), "feedback_norm": _be_i32_to_norm(v[6]), "lpf_norm": _be_i32_to_norm(v[4])}
    if state_type_4cc == "PiII" and len(raw_payload) >= 100:
        d1, d2, d3 = struct.unpack_from(">3d", raw_payload, 16)
        return {"coarse_ratio": round(d1, 4), "crossfade_sec": round(d2, 4), "min_pitch_norm": round(d3, 4)}
    return None


def plugin_lane_meta(param_id: str, param_name: str = "") -> tuple[bytes, int | None]:
    """Return ``(meta4_bytes, discrete_steps_or_None)`` for a ``0x260F`` plugin automation lane."""
    if param_id == "MasterBypassID" or param_name == "Master Bypass":
        return b"\x01\x00\x01\x02", 2
    idl = param_id.lower()
    nml = param_name.lower()
    if idl in ("process order", "sc filter type", "filter 1 type", "filter 2 type", "hpfs", "lpfs", "effect type", "mod type", "meter num", "meter den"):
        return b"\x00\x00\x01\x04", 4
    if idl == "sc source":
        return b"\x00\x00\x01\x03", 3
    if idl.startswith("in ") or idl in ("phse", "hife", "lofe", "hprg", "lfrg", "hfrg", "lprg", "hirg", "lorg") or any(k in nml for k in ("in/out", "on/off", "pre/post", "enable", "phase invert")):
        return b"\x00\x00\x01\x02", 2
    return b"\x00\x01\x01\x00", None
