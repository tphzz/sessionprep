"""Ergonomic value parsers and typed units for the ``sessionpreplib.ptx`` public API.

Supports human-friendly time specs (``Samples``, ``Seconds``, ``Ms``, ``Ticks``, ``BarBeat``,
``Timecode``, and string shorthands like ``"bar:5"``, ``"5|1|000"``, ``"5:1:0"``, ``"2.5s"``,
``"12ms"``, ``"t960000"``, ``"ppq:960"``), MIDI pitch names (``"C4"``, ``"F#3"``), key
signatures (``"D minor"``), slot identifiers (``"A".."J"`` or ``0..9``), colors (palette
index, ``#RRGGBB``, or name), SMPTE frame rates, and audio pull codes.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
import re
from typing import Literal, Protocol, TypeGuard

from .models import (
    AUDIO_PULL_CODE_MAP,
    FPS_CODE_MAP,
    RECORD_MODE_MAP,
    SEND_SLOTS,
    TICKS_PER_QUARTER,
    PtxMeterEvent,
    PtxTimeConverter,
    PtxValidationError,
    closest_pt_color_index,
)

# Curated human-friendly color names mapped to Pro Tools 12 palette indices.
COLOR_NAME_MAP: dict[str, int] = {
    "red": 32,
    "crimson": 56,
    "orange": 34,
    "amber": 35,
    "gold": 35,
    "yellow": 36,
    "lime": 37,
    "green": 40,
    "emerald": 41,
    "mint": 42,
    "teal": 43,
    "cyan": 44,
    "sky": 45,
    "blue": 46,
    "navy": 71,
    "indigo": 25,
    "violet": 27,
    "purple": 28,
    "magenta": 29,
    "pink": 30,
    "rose": 31,
    "brown": 58,
    "olive": 61,
    "slate": 92,
    "gray": 93,
    "grey": 93,
    "dark_red": 80,
    "dark_green": 88,
    "dark_blue": 95,
    "dark_purple": 76,
}

_NOTE_SEMITONES: dict[str, int] = {
    "C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11,
}
_NOTE_RE = re.compile(r"^\s*([A-Ga-g])([#b]?)(-?\d+)\s*$", re.ASCII)
_BAR_BEAT_PIPE_RE = re.compile(r"^\s*(\d+)\|(\d+)(?:\|(\d+))?\s*$", re.ASCII)
_BAR_BEAT_COLON_RE = re.compile(r"^\s*(\d+):(\d+):(\d+)\s*$", re.ASCII)
_BAR_PREFIX_RE = re.compile(r"^\s*bar\s*:\s*(\d+)(?:\.(\d+))?\s*$", re.IGNORECASE | re.ASCII)
_BARS_DUR_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*(bars?|beats?)\s*$", re.IGNORECASE | re.ASCII)
_TIMECODE_RE = re.compile(r"^\s*(\d{1,2}):(\d{2}):(\d{2})([:;])(\d{2,3})\s*$", re.ASCII)
_NONDROP_RE = re.compile(r"(?<![a-z])(?:non[\s-]?drop|ndf?)\b", re.IGNORECASE | re.ASCII)
_RECORD_MODE_TO_CODE = {v.lower().replace(" ", ""): k for k, v in RECORD_MODE_MAP.items()}


def _is_ascii_digits(text: str) -> bool:
    return bool(text) and text.isascii() and text.isdigit()


def _safe_parse_int(text: str, label: str, *, max_digits: int = 18) -> int:
    s = text.strip()
    digits = s[1:] if s.startswith("-") else s
    if not _is_ascii_digits(digits) or len(digits) > max_digits:
        raise PtxValidationError(f"{label} integer value is invalid or out of range: {text!r}")
    try:
        return int(s)
    except ValueError as exc:
        raise PtxValidationError(f"{label} integer value is invalid: {text!r}") from exc


def _safe_int_round(val: float, label: str) -> int:
    if not math.isfinite(val):
        raise PtxValidationError(f"{label} must be finite, got {val!r}")
    try:
        return int(round(val))
    except (OverflowError, ValueError) as exc:
        raise PtxValidationError(f"{label} overflowed integer conversion: {val!r}") from exc


def normalize_timebase(timebase: str) -> Literal["Samples", "Ticks"]:
    """Validate and normalize a Pro Tools timebase name to ``'Samples'`` or ``'Ticks'``."""
    if not isinstance(timebase, str):
        raise PtxValidationError(f"Unsupported timebase {timebase!r}; expected 'Samples' or 'Ticks'")
    norm = timebase.strip().lower()
    if norm == "samples":
        return "Samples"
    if norm == "ticks":
        return "Ticks"
    raise PtxValidationError(f"Unsupported timebase {timebase!r}; expected 'Samples' or 'Ticks'")


def parse_record_mode_code(mode: str | int) -> int:
    """Resolve a Pro Tools record mode code (``0..3``) or label (e.g. ``'QuickPunch'``) to code."""
    if isinstance(mode, bool):
        raise PtxValidationError(f"Unsupported record_mode: {mode!r}")
    if isinstance(mode, int):
        if mode not in RECORD_MODE_MAP:
            raise PtxValidationError(f"Unsupported record_mode code: {mode!r}")
        return mode
    key = str(mode).strip().lower().replace("_", "").replace("-", "").replace(" ", "")
    if key not in _RECORD_MODE_TO_CODE:
        raise PtxValidationError(f"Unsupported record_mode: {mode!r}")
    return _RECORD_MODE_TO_CODE[key]


def build_sequential_meter_events(
    specs: Sequence[PtxMeterEvent | tuple[int, int, int]],
) -> list[PtxMeterEvent]:
    """Convert ``PtxMeterEvent`` or 1-based ``(bar, num, den)`` tuples into tick-positioned events."""
    if not specs:
        raise PtxValidationError("Meter map requires at least one meter event")
    rows: list[tuple[int, int, int, PtxMeterEvent | None]] = []
    for item in specs:
        if isinstance(item, PtxMeterEvent):
            rows.append((max(1, item.bar), item.numerator, item.denominator, item))
        else:
            if not isinstance(item, (tuple, list)) or len(item) != 3:
                raise PtxValidationError(f"Invalid meter tuple (bar, num, den): {item!r}")
            bar, num, den = item
            if (
                isinstance(bar, bool) or not isinstance(bar, int) or bar < 1
                or isinstance(num, bool) or not isinstance(num, int) or num <= 0
                or isinstance(den, bool) or not isinstance(den, int) or den <= 0
            ):
                raise PtxValidationError(f"Invalid meter tuple (bar, num, den): {item!r}")
            rows.append((bar, num, den, None))
    rows.sort(key=lambda r: r[0])
    out: list[PtxMeterEvent] = []
    cur_bar, cur_tick, cur_num, cur_den = 1, 0, 4, 4
    for bar, num, den, existing in rows:
        if existing is not None:
            out.append(existing)
            cur_bar, cur_tick, cur_num, cur_den = max(1, existing.bar), existing.tick, existing.numerator, existing.denominator
        else:
            if bar > cur_bar:
                cur_tick += (bar - cur_bar) * ((TICKS_PER_QUARTER * 4 * cur_num) // cur_den)
            out.append(PtxMeterEvent(tick=cur_tick, numerator=num, denominator=den, bar=bar))
            cur_bar, cur_num, cur_den = bar, num, den
    return sorted(out, key=lambda m: m.tick)

_MAJOR_KEYS: dict[str, int] = {
    "cb": -7, "gb": -6, "db": -5, "ab": -4, "eb": -3, "bb": -2, "f": -1,
    "c": 0, "g": 1, "d": 2, "a": 3, "e": 4, "b": 5, "f#": 6, "c#": 7,
}
_MINOR_KEYS: dict[str, int] = {
    "ab": -7, "eb": -6, "bb": -5, "f": -4, "c": -3, "g": -2, "d": -1,
    "a": 0, "e": 1, "b": 2, "f#": 3, "c#": 4, "g#": 5, "d#": 6, "a#": 7,
}
_MAJOR_NAMES = ("Cb", "Gb", "Db", "Ab", "Eb", "Bb", "F", "C", "G", "D", "A", "E", "B", "F#", "C#")
_MINOR_NAMES = ("Ab", "Eb", "Bb", "F", "C", "G", "D", "A", "E", "B", "F#", "C#", "G#", "D#", "A#")


@dataclass(frozen=True)
class Samples:
    """Explicit sample count / position."""

    value: int


@dataclass(frozen=True)
class Seconds:
    """Explicit duration or timeline position in seconds."""

    value: float


@dataclass(frozen=True)
class Ms:
    """Explicit duration or timeline position in milliseconds."""

    value: float


@dataclass(frozen=True)
class Ticks:
    """Explicit raw Pro Tools session ticks (960,000 ticks per quarter note).

    Use :meth:`from_ppq` to construct from standard 960 PPQ MIDI ticks.
    """

    value: int

    @classmethod
    def from_ppq(cls, ppq_ticks: int) -> Ticks:
        """Convert 960-PPQ MIDI ticks into Pro Tools 960,000-tick resolution."""
        if isinstance(ppq_ticks, bool) or not isinstance(ppq_ticks, int):
            raise PtxValidationError(f"ppq_ticks must be an int, got {ppq_ticks!r}")
        return cls(ppq_ticks * 1000)


@dataclass(frozen=True)
class BarBeat:
    """1-based bar and beat position (with optional 0..959 PPQ tick subdivision)."""

    bar: int
    beat: int = 1
    tick: int = 0


@dataclass(frozen=True)
class Timecode:
    """SMPTE timecode string (``HH:MM:SS:FF`` or ``HH:MM:SS;FF``)."""

    value: str


class BarBeatLike(Protocol):
    """Structural protocol matching ``PtxBarBeat`` (1-based bar/beat + 960,000-tick remainder)."""

    @property
    def bar(self) -> int: ...

    @property
    def beat(self) -> int: ...

    @property
    def ticks(self) -> int: ...


TimeSpec = int | Samples | Seconds | Ms | Ticks | BarBeat | BarBeatLike | Timecode | str
NoteSpec = int | str
KeySpec = str | tuple[int, bool]
SlotSpec = int | str
ColorSpec = int | str
FpsSpec = int | str | float
PullSpec = int | str


def _require_positive_rate(sample_rate: int, tempo_bpm: float, fps: float, start_seconds: float) -> None:
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, (int, float)) or not math.isfinite(float(sample_rate)) or sample_rate <= 0:
        raise PtxValidationError(f"sample_rate must be finite and > 0, got {sample_rate!r}")
    if isinstance(tempo_bpm, bool) or not isinstance(tempo_bpm, (int, float)) or not math.isfinite(float(tempo_bpm)) or float(tempo_bpm) <= 0.0:
        raise PtxValidationError(f"tempo_bpm must be finite and > 0, got {tempo_bpm!r}")
    if isinstance(fps, bool) or not isinstance(fps, (int, float)) or not math.isfinite(float(fps)) or float(fps) <= 0.0:
        raise PtxValidationError(f"fps must be finite and > 0, got {fps!r}")
    if isinstance(start_seconds, bool) or not isinstance(start_seconds, (int, float)) or not math.isfinite(float(start_seconds)):
        raise PtxValidationError(f"start_seconds must be finite, got {start_seconds!r}")


def _require_finite_float(val: float, label: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
        raise PtxValidationError(f"{label} must be finite, got {val!r}")
    return float(val)


def _require_int_unit(val: int, label: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise PtxValidationError(f"{label} must be an int, got {val!r}")
    return val


def format_key_signature(sharps: int, is_major: bool = True) -> str:
    """Format ``(sharps, is_major)`` into a readable key name (e.g. ``'D minor'``, ``'C major'``)."""
    if isinstance(sharps, bool) or not isinstance(sharps, int) or not (-7 <= sharps <= 7):
        raise PtxValidationError(f"Key signature sharps out of range -7..+7: {sharps!r}")
    idx = sharps + 7
    root = _MAJOR_NAMES[idx] if is_major else _MINOR_NAMES[idx]
    return f"{root} {'major' if is_major else 'minor'}"


def parse_key_signature(spec: KeySpec) -> tuple[int, bool]:
    """Parse a key name (``'D minor'``, ``'F# major'``, ``'Am'``) or ``(sharps, is_major)`` tuple."""
    if isinstance(spec, tuple):
        if (
            len(spec) != 2
            or isinstance(spec[0], bool)
            or not isinstance(spec[0], int)
            or not isinstance(spec[1], bool)
        ):
            raise PtxValidationError(f"Key tuple must be (sharps: int, is_major: bool), got {spec!r}")
        if not (-7 <= spec[0] <= 7):
            raise PtxValidationError(f"Key signature sharps out of range -7..+7: {spec[0]!r}")
        return spec[0], spec[1]
    raw = str(spec).strip()
    if not raw:
        raise PtxValidationError("Key signature string cannot be empty")
    low = raw.lower()
    is_major = True
    root = low
    if low.endswith(" minor"):
        is_major, root = False, low[:-6].strip()
    elif low.endswith(" major"):
        is_major, root = True, low[:-6].strip()
    elif low.endswith(" min"):
        is_major, root = False, low[:-4].strip()
    elif low.endswith(" maj"):
        is_major, root = True, low[:-4].strip()
    elif len(low) >= 2 and low.endswith("m") and low not in ("am", "bm", "cm", "dm", "em", "fm", "gm", "f#m", "c#m", "g#m", "d#m", "a#m", "bbm", "ebm", "abm"):
        raise PtxValidationError(f"Unrecognized key signature: {spec!r}")
    elif low.endswith("m") and len(low) >= 2:
        is_major, root = False, low[:-1].strip()
    table = _MAJOR_KEYS if is_major else _MINOR_KEYS
    if root not in table:
        raise PtxValidationError(f"Unrecognized key signature: {spec!r}")
    return table[root], is_major


def parse_note_number(note: NoteSpec) -> int:
    """Convert an integer MIDI note ``0..127`` or pitch name (e.g. ``'C4'``, ``'F#3'``) to ``0..127``."""
    if isinstance(note, int) and not isinstance(note, bool):
        if not (0 <= note <= 127):
            raise PtxValidationError(f"MIDI note out of range 0..127: {note!r}")
        return note
    if not isinstance(note, str):
        raise PtxValidationError(f"Invalid MIDI note spec: {note!r}")
    m = _NOTE_RE.match(note)
    if not m:
        raise PtxValidationError(f"Invalid MIDI pitch name: {note!r}")
    letter, acc, oct_str = m.group(1).upper(), m.group(2), m.group(3)
    semi = _NOTE_SEMITONES[letter] + (1 if acc == "#" else (-1 if acc == "b" else 0))
    midi = (_safe_parse_int(oct_str, "MIDI octave", max_digits=4) + 1) * 12 + semi
    if not (0 <= midi <= 127):
        raise PtxValidationError(f"MIDI pitch {note!r} resolves out of range 0..127 ({midi})")
    return midi


def parse_slot_index(slot: SlotSpec, *, max_slots: int = 10) -> int:
    """Convert slot letter (``'A'..'J'``, case-insensitive) or 0-based int to ``0..max_slots-1``."""
    if isinstance(slot, int) and not isinstance(slot, bool):
        if not (0 <= slot < max_slots):
            raise PtxValidationError(f"Slot index out of range 0..{max_slots - 1}: {slot!r}")
        return slot
    if isinstance(slot, str):
        s = slot.strip().upper()
        if len(s) == 1 and s in SEND_SLOTS[:max_slots]:
            return SEND_SLOTS.index(s)
        if _is_ascii_digits(s):
            idx = _safe_parse_int(s, "Slot index", max_digits=4)
            if 0 <= idx < max_slots:
                return idx
    raise PtxValidationError(f"Invalid slot specifier {slot!r}; expected 'A'..'J' or 0..{max_slots - 1}")


def parse_color_index(color: ColorSpec) -> int:
    """Resolve a Pro Tools color index, ``#RRGGBB``/``#AARRGGBB`` hex, or color name to a palette index."""
    if isinstance(color, int) and not isinstance(color, bool):
        if color == -2:
            return 0xFFFE
        if not (0 <= color <= 0xFFFF):
            raise PtxValidationError(f"Color index out of u16 range: {color!r}")
        return color
    if isinstance(color, str):
        key = color.strip().lower().replace(" ", "_").replace("-", "_")
        if key in ("default", "none", ""):
            return 0xFFFE
        if key in COLOR_NAME_MAP:
            return COLOR_NAME_MAP[key]
        idx = closest_pt_color_index(color)
        if idx is not None:
            return idx
    raise PtxValidationError(f"Unsupported color specifier: {color!r}")


def parse_fps_code(fps: FpsSpec) -> int:
    """Resolve a numeric ``0x204D`` FPS code or label (e.g. ``'24'``, ``'29.97 Drop'``, ``23.976``) to code."""
    if isinstance(fps, bool):
        raise PtxValidationError(f"Unsupported SMPTE FPS value: {fps!r}")
    if isinstance(fps, float):
        if not math.isfinite(fps):
            raise PtxValidationError(f"Unsupported SMPTE FPS value: {fps!r}")
    if isinstance(fps, int):
        if fps in FPS_CODE_MAP:
            return fps
        for code, (_rfps, nfps, _lbl, drop) in FPS_CODE_MAP.items():
            if not drop and nfps == fps and abs(_rfps - fps) < 1e-6:
                return code
        raise PtxValidationError(f"Unsupported SMPTE FPS code/rate: {fps!r}")
    raw_low = str(fps).strip().lower()
    for code, (_rfps, _nfps, lbl, _drop) in FPS_CODE_MAP.items():
        if lbl.lower() == raw_low:
            return code
    cleaned = _NONDROP_RE.sub("", raw_low).strip()
    is_drop = ("drop" in cleaned) or ("df" in cleaned)
    num_part = re.sub(r"[^0-9.]", "", cleaned)
    parsed_num: float | None = None
    if num_part:
        try:
            cand = float(num_part)
            parsed_num = cand if math.isfinite(cand) else None
        except ValueError:
            parsed_num = None
    for code, (rfps, _nfps, _lbl, drop) in FPS_CODE_MAP.items():
        if drop == is_drop and parsed_num is not None and abs(parsed_num - rfps) < 0.02:
            return code
    raise PtxValidationError(f"Unsupported SMPTE frame rate: {fps!r}")


_PULL_ALIASES: dict[str, int] = {
    "": 12000,
    "none": 12000,
    "0": 12000,
    "0%": 12000,
    "0.1% up": 12011,
    "+0.1%": 12011,
    "0.1% down": 11988,
    "-0.1%": 11988,
    "4% up": 12500,
    "+4%": 12500,
    "+4.1667%": 12500,
    "4% down": 11520,
    "-4%": 11520,
    "4% up 0.1% up": 12512,
    "+4% +0.1%": 12512,
    "+4.1667% +0.1%": 12512,
    "4% up 0.1% down": 12487,
    "+4% -0.1%": 12487,
    "+4.1667% -0.1%": 12487,
    "4% down 0.1% up": 11531,
    "-4% +0.1%": 11531,
    "4% down 0.1% down": 11508,
    "-4% -0.1%": 11508,
}


def parse_pull_code(pull: PullSpec) -> int:
    """Resolve a numeric ``0x2023`` pull code (e.g. ``12000``) or label (e.g. ``'-0.1%'``, ``'0.1% down'``, ``'None'``)."""
    if isinstance(pull, int) and not isinstance(pull, bool):
        if pull in AUDIO_PULL_CODE_MAP:
            return pull
        raise PtxValidationError(f"Unsupported pull code: {pull!r}")
    norm = " ".join(str(pull).strip().lower().split())
    if norm in _PULL_ALIASES:
        return _PULL_ALIASES[norm]
    for code, label in AUDIO_PULL_CODE_MAP.items():
        if label.lower() == norm:
            return code
    raise PtxValidationError(f"Unsupported pull rate label: {pull!r}")


def _bar_beat_to_ticks(
    bar: int,
    beat: int,
    raw_sub_ticks: int,
    *,
    meter_num: int = 4,
    meter_den: int = 4,
    timeline: PtxTimeConverter | None = None,
) -> int:
    if bar < 1 or beat < 1 or raw_sub_ticks < 0:
        raise PtxValidationError(f"Invalid bar/beat position: {bar}|{beat}|{raw_sub_ticks}")
    if timeline is not None:
        return timeline.bar_beat_to_ticks(bar, beat, raw_sub_ticks)
    beat_ticks = (TICKS_PER_QUARTER * 4) // max(1, meter_den)
    bar_ticks = beat_ticks * max(1, meter_num)
    return (bar - 1) * bar_ticks + (beat - 1) * beat_ticks + raw_sub_ticks


def _timecode_to_seconds(tc: str, fps: float, *, start_seconds: float = 0.0) -> float:
    m = _TIMECODE_RE.match(tc)
    if not m:
        raise PtxValidationError(f"Invalid SMPTE timecode: {tc!r}")
    hh = _safe_parse_int(m.group(1), "Timecode hours", max_digits=2)
    mm = _safe_parse_int(m.group(2), "Timecode minutes", max_digits=2)
    ss = _safe_parse_int(m.group(3), "Timecode seconds", max_digits=2)
    sep = m.group(4)
    ff = _safe_parse_int(m.group(5), "Timecode frames", max_digits=3)
    nominal = max(1, int(round(fps)))
    if not (0 <= mm < 60 and 0 <= ss < 60 and 0 <= ff < nominal):
        raise PtxValidationError(f"SMPTE timecode component out of range for {nominal} fps: {tc!r}")
    if sep == ";" and nominal in (30, 60, 120):
        scale = max(1, nominal // 30)
        total_min = hh * 60 + mm
        dropped = 2 * scale * (total_min - total_min // 10)
        total_frames = (hh * 3600 + mm * 60 + ss) * nominal + ff - dropped
        total_sec = total_frames / fps
    else:
        total_sec = ((hh * 3600 + mm * 60 + ss) * nominal + ff) / fps
    return max(0.0, total_sec - start_seconds)


def _is_ptx_bar_beat(spec: object) -> TypeGuard[BarBeatLike]:
    return (
        not isinstance(spec, BarBeat)
        and hasattr(spec, "bar")
        and hasattr(spec, "beat")
        and hasattr(spec, "ticks")
    )


def parse_time_to_ticks(
    spec: TimeSpec,
    *,
    sample_rate: int = 48000,
    tempo_bpm: float = 120.0,
    meter: tuple[int, int] = (4, 4),
    timeline: PtxTimeConverter | None = None,
    fps: float = 24.0,
    start_seconds: float = 0.0,
    is_duration: bool = False,
) -> int:
    """Convert any ``TimeSpec`` into Pro Tools session ticks (960,000 ticks/quarter)."""
    _require_positive_rate(sample_rate, tempo_bpm, fps, start_seconds)
    if isinstance(spec, bool):
        raise PtxValidationError(f"Invalid time spec: {spec!r}")
    if isinstance(spec, int):
        return spec
    if isinstance(spec, Ticks):
        return _require_int_unit(spec.value, "Ticks")
    if isinstance(spec, Samples):
        sec = _require_int_unit(spec.value, "Samples") / float(sample_rate)
        return timeline.seconds_to_ticks(sec) if timeline else _safe_int_round(sec * (tempo_bpm / 60.0) * TICKS_PER_QUARTER, "Samples")
    if isinstance(spec, Seconds):
        val = _require_finite_float(spec.value, "Seconds")
        return timeline.seconds_to_ticks(val) if timeline else _safe_int_round(val * (tempo_bpm / 60.0) * TICKS_PER_QUARTER, "Seconds")
    if isinstance(spec, Ms):
        sec = _require_finite_float(spec.value, "Ms") / 1000.0
        return timeline.seconds_to_ticks(sec) if timeline else _safe_int_round(sec * (tempo_bpm / 60.0) * TICKS_PER_QUARTER, "Ms")
    if isinstance(spec, BarBeat):
        b = _require_int_unit(spec.bar, "BarBeat.bar")
        bt = _require_int_unit(spec.beat, "BarBeat.beat")
        tk = _require_int_unit(spec.tick, "BarBeat.tick")
        return _bar_beat_to_ticks(b, bt, tk * 1000, meter_num=meter[0], meter_den=meter[1], timeline=timeline)
    if _is_ptx_bar_beat(spec):
        b = _require_int_unit(spec.bar, "PtxBarBeat.bar")
        bt = _require_int_unit(spec.beat, "PtxBarBeat.beat")
        tk = _require_int_unit(spec.ticks, "PtxBarBeat.ticks")
        return _bar_beat_to_ticks(b, bt, tk, meter_num=meter[0], meter_den=meter[1], timeline=timeline)
    if isinstance(spec, Timecode):
        sec = _timecode_to_seconds(spec.value, fps, start_seconds=0.0 if is_duration else start_seconds)
        return timeline.seconds_to_ticks(sec) if timeline else _safe_int_round(sec * (tempo_bpm / 60.0) * TICKS_PER_QUARTER, "Timecode")
    if isinstance(spec, str):
        return _parse_time_str_to_ticks(
            spec, sample_rate=sample_rate, tempo_bpm=tempo_bpm, meter=meter,
            timeline=timeline, fps=fps, start_seconds=start_seconds, is_duration=is_duration,
        )
    raise PtxValidationError(f"Unsupported TimeSpec: {spec!r}")


def _parse_time_str_to_ticks(
    text: str,
    *,
    sample_rate: int,
    tempo_bpm: float,
    meter: tuple[int, int],
    timeline: PtxTimeConverter | None,
    fps: float,
    start_seconds: float,
    is_duration: bool,
) -> int:
    s = text.strip()
    if s.lower().startswith("bar:") and ("|" in s or s.count(":") >= 3):
        s = s[4:].strip()
    if _TIMECODE_RE.match(s):
        return parse_time_to_ticks(
            Timecode(s), sample_rate=sample_rate, tempo_bpm=tempo_bpm, meter=meter,
            timeline=timeline, fps=fps, start_seconds=start_seconds, is_duration=is_duration,
        )
    if m := _BAR_BEAT_PIPE_RE.match(s):
        return _bar_beat_to_ticks(
            _safe_parse_int(m.group(1), "bar"), _safe_parse_int(m.group(2), "beat"),
            _safe_parse_int(m.group(3) or "0", "tick") * 1000, meter_num=meter[0], meter_den=meter[1], timeline=timeline,
        )
    if m := _BAR_BEAT_COLON_RE.match(s):
        return _bar_beat_to_ticks(
            _safe_parse_int(m.group(1), "bar"), _safe_parse_int(m.group(2), "beat"),
            _safe_parse_int(m.group(3), "tick") * 1000, meter_num=meter[0], meter_den=meter[1], timeline=timeline,
        )
    if m := _BAR_PREFIX_RE.match(s):
        return _bar_beat_to_ticks(
            _safe_parse_int(m.group(1), "bar"), _safe_parse_int(m.group(2) or "1", "beat"),
            0, meter_num=meter[0], meter_den=meter[1], timeline=timeline,
        )
    if m := _BARS_DUR_RE.match(s):
        qty = _require_finite_float(float(m.group(1)), "duration")
        beat_ticks = (TICKS_PER_QUARTER * 4) // max(1, meter[1])
        unit_ticks = beat_ticks * max(1, meter[0]) if m.group(2).lower().startswith("bar") else beat_ticks
        return _safe_int_round(qty * unit_ticks, "duration")
    low = s.lower()
    if low.startswith("ppq:") and _is_ascii_digits(low[4:]):
        return _safe_parse_int(low[4:], "ppq") * 1000
    if low.startswith("t") and _is_ascii_digits(low[1:]):
        return _safe_parse_int(low[1:], "ticks")
    if low.endswith("ms"):
        try:
            ms_val = _require_finite_float(float(low[:-2]), "Ms")
        except ValueError as exc:
            raise PtxValidationError(f"Unrecognized time string: {text!r}") from exc
        return parse_time_to_ticks(Ms(ms_val), sample_rate=sample_rate, tempo_bpm=tempo_bpm, meter=meter, timeline=timeline)
    if low.endswith("s"):
        try:
            sec_val = _require_finite_float(float(low[:-1]), "Seconds")
        except ValueError as exc:
            raise PtxValidationError(f"Unrecognized time string: {text!r}") from exc
        return parse_time_to_ticks(Seconds(sec_val), sample_rate=sample_rate, tempo_bpm=tempo_bpm, meter=meter, timeline=timeline)
    if _is_ascii_digits(s):
        return _safe_parse_int(s, "ticks")
    raise PtxValidationError(f"Unrecognized time string: {text!r}")


def parse_time_to_samples(
    spec: TimeSpec,
    *,
    sample_rate: int = 48000,
    tempo_bpm: float = 120.0,
    meter: tuple[int, int] = (4, 4),
    timeline: PtxTimeConverter | None = None,
    fps: float = 24.0,
    start_seconds: float = 0.0,
    is_duration: bool = False,
) -> int:
    """Convert any ``TimeSpec`` into integer audio samples."""
    _require_positive_rate(sample_rate, tempo_bpm, fps, start_seconds)
    if isinstance(spec, bool):
        raise PtxValidationError(f"Invalid time spec: {spec!r}")
    if isinstance(spec, int):
        return spec
    if isinstance(spec, Samples):
        return _require_int_unit(spec.value, "Samples")
    if isinstance(spec, Seconds):
        return _safe_int_round(_require_finite_float(spec.value, "Seconds") * sample_rate, "Seconds")
    if isinstance(spec, Ms):
        return _safe_int_round((_require_finite_float(spec.value, "Ms") / 1000.0) * sample_rate, "Ms")
    if isinstance(spec, Timecode):
        sec = _timecode_to_seconds(spec.value, fps, start_seconds=0.0 if is_duration else start_seconds)
        return _safe_int_round(sec * sample_rate, "Timecode")
    if isinstance(spec, (Ticks, BarBeat)) or _is_ptx_bar_beat(spec):
        tk = parse_time_to_ticks(spec, sample_rate=sample_rate, tempo_bpm=tempo_bpm, meter=meter, timeline=timeline)
        sec = timeline.ticks_to_seconds(tk) if timeline else (tk / TICKS_PER_QUARTER) * (60.0 / tempo_bpm)
        return _safe_int_round(sec * sample_rate, "TimeSpec")
    if isinstance(spec, str):
        s = spec.strip()
        if _TIMECODE_RE.match(s):
            sec = _timecode_to_seconds(s, fps, start_seconds=0.0 if is_duration else start_seconds)
            return _safe_int_round(sec * sample_rate, "Timecode")
        low = s.lower()
        if low.endswith("ms"):
            try:
                return _safe_int_round((_require_finite_float(float(low[:-2]), "Ms") / 1000.0) * sample_rate, "Ms")
            except ValueError as exc:
                raise PtxValidationError(f"Invalid millisecond time spec: {spec!r}") from exc
        if low.endswith("s") and not _BARS_DUR_RE.match(s):
            try:
                return _safe_int_round(_require_finite_float(float(low[:-1]), "Seconds") * sample_rate, "Seconds")
            except ValueError as exc:
                raise PtxValidationError(f"Invalid second time spec: {spec!r}") from exc
        if _is_ascii_digits(s):
            return _safe_parse_int(s, "samples")
        tk = parse_time_to_ticks(
            s, sample_rate=sample_rate, tempo_bpm=tempo_bpm, meter=meter,
            timeline=timeline, fps=fps, start_seconds=start_seconds, is_duration=is_duration,
        )
        sec = timeline.ticks_to_seconds(tk) if timeline else (tk / TICKS_PER_QUARTER) * (60.0 / tempo_bpm)
        return _safe_int_round(sec * sample_rate, "TimeSpec")
    raise PtxValidationError(f"Unsupported TimeSpec: {spec!r}")
