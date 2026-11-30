"""Pure read-only Slot A Trim plugin specs and binary state inspector (L1)."""

from __future__ import annotations

from dataclasses import dataclass
import math
import struct
import zlib

from ..signal_flow.trim_codecs import (
    PROTILITY_MAX_DB,
    PROTILITY_MIN_DB,
    TRACKCONTROL_MAX_DB,
    TRACKCONTROL_MIN_DB,
    decode_trackcontrol_dgct_zip,
    extract_trackcontrol_state,
    norm_zero as _norm_zero,
    read_protility_vc2_state,
    trackcontrol_norm_to_db,
)
from .codec import find_subchunks
from .models import PtxPluginInfo, PtxValidationError, SlotATrimInfo

_AVID_OFF_I32 = -0x80000000


@dataclass(frozen=True)
class SlotATrimSpec:
    """Strict AAX identity and valid gain range for a supported Slot A trim plugin."""

    plugin_id: str
    display_name: str
    manufacturer_4cc: str
    product_4cc: str
    type_4ccs: tuple[str, ...]
    bundle_ids: tuple[str, ...]
    min_db: float
    max_db: float


SLOT_A_TRIM_SPECS: tuple[SlotATrimSpec, ...] = (
    SlotATrimSpec(
        plugin_id="trackcontrol",
        display_name="TrackControl",
        manufacturer_4cc="DMGA",
        product_4cc="TrCt",
        type_4ccs=("RTMN", "RTST"),
        bundle_ids=("com.dmgaudio.TrackControl.aax",),
        min_db=TRACKCONTROL_MIN_DB,
        max_db=TRACKCONTROL_MAX_DB,
    ),
    SlotATrimSpec(
        plugin_id="trim",
        display_name="Trim",
        manufacturer_4cc="Digi",
        product_4cc="Trim",
        type_4ccs=("TR11",),
        bundle_ids=("com.avid.aax.trim",),
        min_db=-144.0,
        max_db=6.0,
    ),
    SlotATrimSpec(
        plugin_id="protility",
        display_name="Protility",
        manufacturer_4cc="PrAu",
        product_4cc="PrTy",
        type_4ccs=("jcbb", "jccc"),
        bundle_ids=("com.Process.Audio.Protility",),
        min_db=PROTILITY_MIN_DB,
        max_db=PROTILITY_MAX_DB,
    ),
)

_AVID_TRIM_TAPER: tuple[tuple[float, int], ...] = (
    (-144.0, 0),
    (-90.0, 18),
    (-60.0, 58),
    (-48.0, 92),
    (-36.0, 150),
    (-30.0, 194),
    (-24.0, 250),
    (-12.0, 473),
    (-6.0, 622),
    (0.0, 772),
    (6.0, 1023),
)

_MONO_ONLY_4CCS = frozenset({"RTMN", "jcbb"})
_STEREO_ONLY_4CCS = frozenset({"RTST", "jccc"})


def match_slot_a_trim_spec(pinfo: PtxPluginInfo) -> SlotATrimSpec | None:
    """Match *pinfo* strictly by AAX 4CC triple and bundle ID."""
    for spec in SLOT_A_TRIM_SPECS:
        if (
            pinfo.manufacturer_4cc == spec.manufacturer_4cc
            and pinfo.product_4cc == spec.product_4cc
            and pinfo.type_4cc in spec.type_4ccs
            and (not pinfo.bundle_id or pinfo.bundle_id in spec.bundle_ids)
        ):
            return spec
    return None


def avid_trim_db_to_step(db: float) -> int:
    """Convert dB in ``[-144.0, +6.0]`` to Avid Trim's 10-bit step ``0..1023``."""
    if isinstance(db, bool) or not isinstance(db, (int, float)) or not math.isfinite(float(db)):
        raise PtxValidationError(f"Avid Trim gain_db must be finite, got {db!r}")
    val = float(db)
    if val <= _AVID_TRIM_TAPER[0][0]:
        return 0
    if val >= _AVID_TRIM_TAPER[-1][0]:
        return 1023
    for i in range(len(_AVID_TRIM_TAPER) - 1):
        d0, s0 = _AVID_TRIM_TAPER[i]
        d1, s1 = _AVID_TRIM_TAPER[i + 1]
        if d0 <= val <= d1:
            t = (val - d0) / (d1 - d0)
            return max(0, min(1023, int(round(s0 + t * (s1 - s0)))))
    return 772


def avid_trim_db_to_i32(db: float, range_db: float = 6.0) -> int:
    """Convert Avid Trim gain in dB to big-endian signed ``int32`` for ``+6 dB`` or ``+12 dB`` mode."""
    if isinstance(db, bool) or not isinstance(db, (int, float)) or not math.isfinite(float(db)):
        raise PtxValidationError(f"Avid Trim gain_db must be finite, got {db!r}")
    val = float(db)
    rng = 12.0 if range_db >= 12.0 else 6.0
    if val <= 0.0:
        return _avid_trim_step_to_i32(avid_trim_db_to_step(val))
    step = 772 + int(round(min(1.0, val / rng) * (1023 - 772)))
    return _avid_trim_step_to_i32(max(772, min(1023, step)))


def avid_trim_i32_to_db(raw_i32: int, range_db: float = 6.0) -> float:
    """Convert Avid Trim signed ``int32`` gain parameter back to dB for ``+6 dB`` or ``+12 dB`` mode."""
    step = _avid_trim_i32_to_step(raw_i32)
    rng = 12.0 if range_db >= 12.0 else 6.0
    if step <= 772 or rng <= 6.0:
        return avid_trim_step_to_db(step)
    return _norm_zero(round(((step - 772) / (1023 - 772)) * rng, 2))


def build_synthetic_slot_a_trim_info(plugin_id: str, track_format: str) -> SlotATrimInfo:
    """Return a pure read-model ``SlotATrimInfo`` descriptor for donor-free Slot A Trim synthesis."""
    pid = plugin_id.strip().lower()
    spec = next((s for s in SLOT_A_TRIM_SPECS if s.plugin_id == pid), None)
    if spec is None:
        raise PtxValidationError(f"Unsupported donor-free Slot A Trim plugin ID: {plugin_id!r}")
    if track_format not in ("Mono", "Stereo"):
        raise PtxValidationError(f"Donor-free Slot A Trim only supports Mono/Stereo, got {track_format!r}")
    type_4cc = spec.type_4ccs[0] if (track_format == "Mono" or len(spec.type_4ccs) == 1) else spec.type_4ccs[-1]
    return SlotATrimInfo(
        plugin_id=spec.plugin_id,
        plugin_name=spec.display_name,
        fourcc=f"{spec.manufacturer_4cc}/{spec.product_4cc}/{type_4cc}",
        bundle_id=spec.bundle_ids[0],
        gain_db=0.0,
        min_db=spec.min_db,
        max_db=spec.max_db,
        is_active=True,
        is_bypassed=False,
        is_clean_donor=True,
    )


def avid_trim_step_to_db(step: int) -> float:
    """Convert Avid Trim's 10-bit step ``0..1023`` back to dB."""
    s = max(0, min(1023, int(step)))
    if s <= 0:
        return -144.0
    if s >= 1023:
        return 6.0
    for i in range(len(_AVID_TRIM_TAPER) - 1):
        d0, s0 = _AVID_TRIM_TAPER[i]
        d1, s1 = _AVID_TRIM_TAPER[i + 1]
        if s0 <= s <= s1:
            t = (s - s0) / (s1 - s0)
            return _norm_zero(round(d0 + t * (d1 - d0), 2))
    return 6.0


def _avid_trim_step_to_i32(step: int) -> int:
    s = max(0, min(1023, int(step)))
    if s >= 1023:
        return 0x7FFFFFFE
    return ((s << 22) | (s << 12) | (s << 2)) - 0x80000000


def _avid_trim_i32_to_step(raw_i32: int) -> int:
    u = (raw_i32 + (1 << 31)) / float((1 << 32) - 1)
    return max(0, min(1023, int(round(u * 1023.0))))


def _read_trackcontrol_state(b1038: bytes, expected_tag: bytes) -> tuple[float, bool, bool] | None:
    if expected_tag not in b1038[:64]:
        return None
    dgct = b1038.find(b"DGCT")
    ep = b1038.find(b"d_2dl \x00\x00", 0, dgct) if dgct >= 20 else -1
    if ep == -1 or ep + 16 > dgct:
        return None
    chunk_start = dgct - 20
    chunk_len = struct.unpack_from(">I", b1038, chunk_start)[0]
    zpos = b1038.find(b"ZIP ", dgct)
    z_end = chunk_start + chunk_len
    if zpos == -1 or z_end > len(b1038) or zpos + 4 >= z_end:
        return None
    try:
        js, _trailing = decode_trackcontrol_dgct_zip(b1038[zpos + 4 : z_end])
        parsed = extract_trackcontrol_state(js)
        if parsed is not None:
            return parsed
        elck_val = struct.unpack_from(">d", b1038, ep + 8)[0]
        return (trackcontrol_norm_to_db(elck_val), False, False) if math.isfinite(elck_val) else None
    except (ValueError, TypeError, KeyError, zlib.error, UnicodeDecodeError):
        return None


def _read_avid_trim_db(b1038: bytes, expected_tag: bytes) -> float | None:
    tag_pos = b1038.find(expected_tag + b"All ", 0, 48)
    if tag_pos < 8 or tag_pos + 64 > len(b1038):
        return None
    raw_gain, flag1, flag2, flag3 = struct.unpack_from(">iiii", b1038, tag_pos + 48)
    if (flag1, flag2, flag3) != (_AVID_OFF_I32, _AVID_OFF_I32, _AVID_OFF_I32):
        return None
    return avid_trim_step_to_db(_avid_trim_i32_to_step(raw_gain))


def _read_protility_state(b1038: bytes, expected_tag: bytes) -> tuple[float, bool, bool] | None:
    if expected_tag not in b1038[:64]:
        return None
    juce = b1038.find(b"juce")
    gp = b1038.find(b"d_GAIN\x00\x00", 0, juce) if juce >= 20 else -1
    if gp == -1 or gp + 16 > juce:
        return None
    chunk_start = juce - 20
    chunk_len = struct.unpack_from(">I", b1038, chunk_start)[0]
    chunk_end = chunk_start + chunk_len
    if chunk_end > len(b1038):
        return None
    vc2 = b1038.find(b"VC2!", juce, chunk_end)
    if vc2 == -1 or vc2 + 8 > chunk_end:
        return None
    xml_len = struct.unpack_from("<I", b1038, vc2 + 4)[0]
    xml_start = vc2 + 8
    if xml_start + xml_len > chunk_end:
        return None
    return read_protility_vc2_state(b1038[xml_start : xml_start + xml_len])


def inspect_slot_a_trim(
    slot_blk: bytes,
    pinfo: PtxPluginInfo,
    *,
    is_active: bool,
    is_bypassed: bool,
    track_format: str = "",
    has_sidechain: bool = False,
) -> SlotATrimInfo | None:
    """Validate Slot A plugin identity and state blob, returning decoded gain info or ``None``."""
    spec = match_slot_a_trim_spec(pinfo)
    if spec is None:
        return None
    if track_format == "Mono" and pinfo.type_4cc in _STEREO_ONLY_4CCS:
        return None
    if track_format == "Stereo" and pinfo.type_4cc in _MONO_ONLY_4CCS:
        return None
    s1038 = find_subchunks(slot_blk, 0x1038)
    if len(s1038) != 1:
        return None
    b1038 = s1038[0]
    expected_tag = f"{pinfo.manufacturer_4cc}{pinfo.product_4cc}{pinfo.type_4cc}".encode("latin1")
    is_clean = False
    state_bypassed = False
    if spec.plugin_id == "trackcontrol":
        state = _read_trackcontrol_state(b1038, expected_tag)
        if state is None:
            return None
        gain_db, is_clean, state_bypassed = state
    elif spec.plugin_id == "trim":
        t_db = _read_avid_trim_db(b1038, expected_tag)
        if t_db is None:
            return None
        gain_db, is_clean = t_db, True
    elif spec.plugin_id == "protility":
        state = _read_protility_state(b1038, expected_tag)
        if state is None:
            return None
        gain_db, is_clean, state_bypassed = state
    else:
        return None
    effective_bypassed = is_bypassed or state_bypassed
    if has_sidechain or (track_format and track_format not in ("Mono", "Stereo")):
        is_clean = False
    fourcc = f"{pinfo.manufacturer_4cc}/{pinfo.product_4cc}/{pinfo.type_4cc}"
    return SlotATrimInfo(
        plugin_id=spec.plugin_id,
        plugin_name=spec.display_name,
        fourcc=fourcc,
        bundle_id=pinfo.bundle_id,
        gain_db=gain_db,
        min_db=spec.min_db,
        max_db=spec.max_db,
        is_active=is_active,
        is_bypassed=effective_bypassed,
        is_clean_donor=is_clean,
    )
