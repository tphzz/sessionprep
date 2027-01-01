"""Pure-Python audio, monitoring, spectrum, and Strip Silence constants and helpers.

Zero third-party imports (no NumPy, SciPy, or soundfile) so configuration,
logging, and Phase 1 UI startup remain fast without loading native DSP DLLs.
"""

from __future__ import annotations

import fnmatch
from hashlib import file_digest
import math
import os
import re
import sys

from .models import ParamSpec

# Supported audio file extensions (lowercase, with leading dot)
AUDIO_EXTENSIONS = (".wav", ".aif", ".aiff")

# Conversion & normalization constants
AES17_OFFSET = 10.0 * math.log10(2.0)  # dB offset: 20 * log10(sqrt(2)) ≈ 3.010299956639812
NOISE_FLOOR_PEAK_DB = -70.0
TIE_BREAK_EPS_DB = 1e-9
INACTIVE_NORMALIZATION_CLASSIFICATIONS = frozenset(
    {"Skip", "Silent", "Noise Floor", "Error", "Unknown"}
)

# Spectrum frequency scale constants
FREQ_SCALE_LOG = "log"
FREQ_SCALE_MEL = "mel"
VALID_FREQ_SCALES: tuple[str, ...] = (FREQ_SCALE_LOG, FREQ_SCALE_MEL)
DEFAULT_FREQ_SCALE: str = FREQ_SCALE_LOG

# Monitoring pan-law & loop constants
VALID_MONITOR_PAN_LAWS: tuple[str, ...] = ("-3", "0", "-6")
DEFAULT_MONITOR_PAN_LAW: str = "-3"
MIN_LOOP_SECONDS: float = 0.050

# Strip Silence schema constants
STRIP_SCOPE_OFF = "off"
STRIP_SCOPE_GROUP_OPT_IN = "group_opt_in"
STRIP_SCOPE_ALL_TRACKS = "all_tracks"
VALID_STRIP_SCOPES: frozenset[str] = frozenset({
    STRIP_SCOPE_OFF,
    STRIP_SCOPE_GROUP_OPT_IN,
    STRIP_SCOPE_ALL_TRACKS,
})

STRIP_REF_RAW = "raw"
STRIP_REF_POST_GAIN = "post_gain"
VALID_STRIP_REFS: frozenset[str] = frozenset({
    STRIP_REF_RAW,
    STRIP_REF_POST_GAIN,
})

STRIP_ALL_SILENT_KEEP_WHOLE = "keep_whole_warn"
STRIP_ALL_SILENT_SKIP_EMPTY = "skip_empty"
VALID_STRIP_ALL_SILENT: frozenset[str] = frozenset({
    STRIP_ALL_SILENT_KEEP_WHOLE,
    STRIP_ALL_SILENT_SKIP_EMPTY,
})

STRIP_OVERRIDE_FOLLOW = "follow_group"
STRIP_OVERRIDE_FORCE_ON = "force_on"
STRIP_OVERRIDE_FORCE_OFF = "force_off"
STRIP_OVERRIDE_CUSTOM = "custom"
VALID_STRIP_OVERRIDES: frozenset[str] = frozenset({
    STRIP_OVERRIDE_FOLLOW,
    STRIP_OVERRIDE_FORCE_ON,
    STRIP_OVERRIDE_FORCE_OFF,
    STRIP_OVERRIDE_CUSTOM,
})

# Built-in conservative opt-in groups (spot mics & intermittent sources).
DEFAULT_STRIP_OPT_IN_GROUPS: frozenset[str] = frozenset({
    "kick",
    "snare",
    "toms",
    "vox",
    "bgs",
    "fx",
})


def default_group_strip_silence(group_name: str, *, is_new_group: bool = False) -> bool:
    """Return default Strip Silence opt-in for a group.

    Newly created user groups default to ``True``; existing built-in group names
    use the conservative opt-in table; unknown legacy groups default to ``False``.
    """
    if is_new_group:
        return True
    return group_name.strip().lower() in DEFAULT_STRIP_OPT_IN_GROUPS


def min_loop_samples(sample_rate: float) -> int:
    """Return the minimum valid loop region length in samples (>= 50 ms, >= 64 samples)."""
    if not math.isfinite(sample_rate) or sample_rate <= 0:
        raise ValueError("Sample rate must be positive and finite.")
    return max(64, math.ceil(MIN_LOOP_SECONDS * sample_rate))


def monitor_fade_length(sample_rate: float) -> int:
    """Sample count of the 10 ms Blackman-windowed monitoring fade kernel."""
    if not math.isfinite(sample_rate) or sample_rate <= 0:
        raise ValueError("Sample rate must be positive and finite.")
    return max(2, round(0.01 * sample_rate))


def hz_to_mel_scalar(frequency: float) -> float:
    return 2595.0 * math.log10(1.0 + float(frequency) / 700.0)


def mel_to_hz_scalar(mel: float) -> float:
    return 700.0 * (10.0 ** (float(mel) / 2595.0) - 1.0)


def hz_to_log_scalar(frequency: float) -> float:
    return math.log2(max(float(frequency), 1e-6))


def log_to_hz_scalar(log_val: float) -> float:
    return float(2.0 ** float(log_val))


def parse_monitor_pan_law_db(value: object) -> float:
    """Resolve a persisted or numeric pan-law preference to ``-3.0``, ``0.0``, or ``-6.0`` dB."""
    text = str(value).strip() if value is not None else ""
    if text in VALID_MONITOR_PAN_LAWS:
        return float(text)
    try:
        numeric = float(text)
    except ValueError:
        return float(DEFAULT_MONITOR_PAN_LAW)
    for valid in VALID_MONITOR_PAN_LAWS:
        if math.isclose(numeric, float(valid), abs_tol=1e-6):
            return float(valid)
    return float(DEFAULT_MONITOR_PAN_LAW)


def format_monitor_pan_law_choice(value: object) -> str:
    """Normalize a persisted or numeric pan-law value to its canonical choice token."""
    return str(int(round(parse_monitor_pan_law_db(value))))


def migrate_legacy_override(value: str | None) -> str | None:
    """Map legacy v7 classification_override values to Peak-Capped RMS modes.

    ``"Transient"`` -> ``"Peak"``, ``"Sustained"`` -> ``None`` (Auto),
    ``"Skip"`` -> ``"Skip"``; current modes ``"Peak"``, ``"RMS"``, ``None`` pass through.
    """
    if value is None or value == "" or value == "Auto":
        return None
    if value == "Transient":
        return "Peak"
    if value == "Sustained":
        return None
    if value in ("Peak", "RMS", "Skip"):
        return value
    return None


def legacy_patterns_to_regex(raw: str | list[str] | None) -> str:
    """Translate legacy substring/glob/suffix tokens into a single regex string."""
    if not raw:
        return ""
    if isinstance(raw, str):
        return raw.strip()
    parts: list[str] = []
    for item in raw:
        tok = str(item).strip()
        if not tok:
            continue
        if "*" in tok or "?" in tok:
            translated = fnmatch.translate(tok)
            parts.append(rf"\A{translated}" if not translated.startswith(r"\A") else translated)
        elif tok.endswith("$") and len(tok) > 1:
            parts.append(rf"\A{re.escape(tok[:-1])}(?:\.(?:wav|aiff?))?\Z")
        else:
            parts.append(re.escape(tok))
    return "|".join(parts)


def parse_rms_anchor_override(
    override: str | None,
    default_mode: str = "percentile",
    default_percentile: float = 95.0,
) -> tuple[str, float]:
    """Safely resolve a per-track ``rms_anchor_override`` string to ``(mode, percentile)``."""
    if not isinstance(override, str) or not override.strip():
        return default_mode, float(default_percentile)
    token = override.strip().lower()
    if token == "max":
        return "max", float(default_percentile)
    if token.startswith("p") and len(token) > 1:
        try:
            pct = float(token[1:])
        except ValueError:
            return default_mode, float(default_percentile)
        if math.isfinite(pct) and 0.0 < pct <= 100.0:
            return "percentile", pct
    return default_mode, float(default_percentile)


def compute_peak_capped_gain(
    peak_db: float,
    rms_db: float,
    target_peak_db: float,
    target_rms_db: float,
    *,
    max_gain_db: float = 24.0,
    mode: str = "Auto",
) -> tuple[str, float, bool]:
    """Pure Peak-Capped RMS gain decision shared by track and bus staging.

    Returns ``(governing, clamped_gain_db, boost_clamped)`` where *governing* is
    ``"Peak"``, ``"RMS"``, ``"NoiseFloor"``, or ``"Silent"``.
    """
    if not math.isfinite(peak_db):
        return "Silent", 0.0, False
    if peak_db <= NOISE_FLOOR_PEAK_DB or (mode != "Peak" and not math.isfinite(rms_db)):
        return "NoiseFloor", 0.0, False
    g_pk = target_peak_db - peak_db
    g_rms = target_rms_db - rms_db if math.isfinite(rms_db) else g_pk
    if mode == "Peak":
        governing, raw = "Peak", g_pk
    elif mode == "RMS":
        governing, raw = "RMS", g_rms
    elif g_pk <= g_rms + TIE_BREAK_EPS_DB:
        governing, raw = "Peak", g_pk
    else:
        governing, raw = "RMS", g_rms
    cap = float(max_gain_db)
    return governing, min(raw, cap), raw > cap


def db_to_linear(db: float) -> float:
    return 10 ** (db / 20.0)


def linear_to_db(linear: float) -> float:
    if linear <= 0:
        return -math.inf
    return float(20.0 * math.log10(linear))


def dbfs_offset(config: dict) -> float:
    """Return the dBFS offset for the configured convention.

    Standard → 0.0; AES17 → +3.0103 dB.
    """
    return AES17_OFFSET if config.get("dbfs_convention") == "aes17" else 0.0


def format_duration(samples: int, samplerate: int) -> str:
    if samplerate <= 0:
        return "00:00.000"
    seconds = samples / samplerate
    m = int(seconds // 60)
    s = int(seconds % 60)
    ms = int((seconds % 1) * 1000)
    return f"{m:02d}:{s:02d}.{ms:03d}"


def validate_analysis_level(peak: float, samples: int) -> None:
    """Require finite samples and room to square windowed spectral sums in DOUBLE."""
    if not math.isfinite(peak):
        raise ValueError("Source contains non-finite samples")
    if samples and peak > math.sqrt(sys.float_info.max) / samples:
        raise ValueError("Source level exceeds the finite range for analysis. Lower the source level.")


if sys.platform == "win32":
    import ctypes
    from ctypes import wintypes
    import msvcrt

    class _FileBasicInfo(ctypes.Structure):
        _fields_ = [(key, ctypes.c_int64) for key in
                    ("creation", "access", "write", "change")] + [("attributes", wintypes.DWORD)]


class SourceChangedError(ValueError):
    """A source no longer matches the audio being read or its saved analysis."""


def file_revision(path: str, stat: os.stat_result, *, allow_digest: bool = True) -> str | None:
    """Detect replacements and rewrites that preserve the WAV size and mtime."""
    if sys.platform == "win32":
        with open(path, "rb") as stream:
            info = _FileBasicInfo()
            handle = wintypes.HANDLE(msvcrt.get_osfhandle(stream.fileno()))
            if ctypes.windll.kernel32.GetFileInformationByHandleEx(
                    handle, 0, ctypes.byref(info), ctypes.sizeof(info)) and info.change:
                changed = info.change
            else:
                # Some remote filesystems provide no change timestamp.
                return file_digest(stream, "sha256").hexdigest() if allow_digest else None
    else:
        changed = stat.st_ctime_ns
    return f"{stat.st_dev}:{stat.st_ino}:{changed}"


_STRIP_SCOPE_LABELS = {
    STRIP_SCOPE_OFF: "Off",
    STRIP_SCOPE_GROUP_OPT_IN: "Opt-in by group (per-track override)",
    STRIP_SCOPE_ALL_TRACKS: "All audio tracks (per-track override)",
}
_STRIP_REF_LABELS = {
    STRIP_REF_RAW: "Raw source audio (pre-gain)",
    STRIP_REF_POST_GAIN: "Post-gain audio (after Track Gain)",
}
_STRIP_ALL_SILENT_LABELS = {
    STRIP_ALL_SILENT_KEEP_WHOLE: "Keep whole clip untouched + warn",
    STRIP_ALL_SILENT_SKIP_EMPTY: "Create empty track (no clips placed)",
}


def build_strip_silence_params(prefix: str) -> list[ParamSpec]:
    """Return the unified 8-parameter Strip Silence schema for any DAW processor."""
    return [
        ParamSpec(
            key=f"{prefix}scope", type=str, default=STRIP_SCOPE_GROUP_OPT_IN,
            choices=[STRIP_SCOPE_OFF, STRIP_SCOPE_GROUP_OPT_IN, STRIP_SCOPE_ALL_TRACKS],
            choice_labels=_STRIP_SCOPE_LABELS, label="Strip Silence Scope",
            description="Controls which audio tracks receive non-destructive Strip Silence subclip placement.",
        ),
        ParamSpec(
            key=f"{prefix}threshold_db", type=float, default=-60.0, min=-96.0, max=-6.0,
            widget_hint="slider", label="Strip Threshold (dB)",
            description="Peak level below which audio is treated as silence when creating non-destructive subclips.",
        ),
        ParamSpec(
            key=f"{prefix}min_duration_ms", type=int, default=1500, min=10, max=10000,
            widget_hint="slider", label="Min Strip Duration (ms)",
            description="Minimum silent gap duration between active phrases before splitting into separate subclips.",
        ),
        ParamSpec(
            key=f"{prefix}start_pad_ms", type=int, default=25, min=0, max=2000,
            widget_hint="slider", label="Clip Start Pad (ms)",
            description="Pre-roll margin added before each detected audio onset to preserve breath and attack transients.",
        ),
        ParamSpec(
            key=f"{prefix}end_pad_ms", type=int, default=100, min=0, max=5000,
            widget_hint="slider", label="Clip End Pad (ms)",
            description="Release margin added after each active phrase to protect natural decay and room tails.",
        ),
        ParamSpec(
            key=f"{prefix}micro_fade_ms", type=float, default=3.0, min=0.0, max=50.0,
            widget_hint="slider", label="Boundary Micro-Fade (ms)",
            description="Non-overlapping fade-in/fade-out length written on internal Strip Silence cut edges (0 disables).",
        ),
        ParamSpec(
            key=f"{prefix}detection_ref", type=str, default=STRIP_REF_RAW,
            choices=[STRIP_REF_RAW, STRIP_REF_POST_GAIN], choice_labels=_STRIP_REF_LABELS,
            label="Detection Reference",
            description="Whether Strip Threshold is evaluated against raw source peaks or post-Track Gain peaks.",
        ),
        ParamSpec(
            key=f"{prefix}all_silent_policy", type=str, default=STRIP_ALL_SILENT_KEEP_WHOLE,
            choices=[STRIP_ALL_SILENT_KEEP_WHOLE, STRIP_ALL_SILENT_SKIP_EMPTY],
            choice_labels=_STRIP_ALL_SILENT_LABELS, label="If Entire Track Is Below Threshold",
            description="Safety behavior when every block of an opted-in track falls below Strip Threshold.",
        ),
    ]
