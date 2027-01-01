"""Pure unaltered stereo sum WAV exporter and 7-DAW pan-law resolver.

Streams raw, unrepaired, un-gained source PCM in ``float64`` blocks with bounded
open file descriptors so sessions of any size can be exported losslessly for DAW
null tests and delivered-balance referencing.

Numeric contract:
- ``float64`` accumulation with unconditional finiteness check before writing.
- ``float32`` null residual is ``< -140 dB`` relative to sum peak (``< -140 dBFS``
  at or below ``0 dBFS``); ``float64`` is ``< -300 dB`` relative to peak.
- ``sample_peak_db`` measures the pre-clip ``float64`` sum peak; ``pcm24`` writes
  undithered samples clipped to ``[-1.0, 1.0]`` and reports exact ``clipped_samples``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
import math
import os
from pathlib import Path
import tempfile
from typing import TYPE_CHECKING, Any, Literal

from .daw_processors.project_io import path_is_same_or_inside
from .daw_processors.template_audit_cache import (
    file_stat_signature,
    get_cached_template_snapshot,
    store_cached_template_snapshot,
)
from .models import SessionContext, TrackContext
from .topology import ChannelRoute, TopologyMapping, passthrough_routes

if TYPE_CHECKING:
    import numpy as np
    import soundfile as sf

RawSumFormat = Literal["float32", "float64", "pcm24"]

VALID_RAW_SUM_FORMATS: tuple[RawSumFormat, ...] = ("float32", "float64", "pcm24")
VALID_RAW_SUM_PAN_LAW_MODES: tuple[str, ...] = (
    "match_daw",
    "0.0",
    "-2.5",
    "-3.0",
    "-4.5",
    "-6.0",
)

_FORMAT_TO_SUBTYPE: dict[RawSumFormat, tuple[str, int]] = {
    "float32": ("FLOAT", 4),
    "float64": ("DOUBLE", 8),
    "pcm24": ("PCM_24", 3),
}
_RF64_THRESHOLD_BYTES = 3_900_000_000
_MAX_OPEN_FILES = 64
_DEFAULT_BLOCK_FRAMES = 65_536
_BATCHED_BLOCK_FRAMES = 262_144
_UNSAFE_FILENAME_CHARS = '<>:"/\\|?*'


class RawSumCancelledError(RuntimeError):
    """Raised when an unaltered sum export is cancelled by the caller."""


@dataclass(frozen=True, slots=True)
class RawSumFileContribution:
    """One input file's channel-routed contribution to an output track."""

    filepath: str
    routes: tuple[ChannelRoute, ...]


@dataclass(frozen=True, slots=True)
class RawSumTrackSource:
    """One logical mono or stereo track participating in an unaltered sum."""

    track_name: str
    output_channels: int
    contributions: tuple[RawSumFileContribution, ...]


@dataclass(frozen=True, slots=True)
class ResolvedPanLaw:
    """Active DAW/template mono pan law resolved for null-test parity."""

    pan_law_db: float
    compensated: bool
    source_label: str
    template_name: str = ""

    def format_badge(self) -> str:
        depth = "0.0 dB" if abs(self.pan_law_db) < 1e-6 else f"\u2212{abs(self.pan_law_db):.1f} dB"
        return f"{depth} compensated" if self.compensated else depth

    def center_gain_db(self) -> float:
        """Effective center gain in dB applied to mono tracks."""
        return 0.0 if self.compensated else float(self.pan_law_db)


@dataclass(frozen=True, slots=True)
class RawSumOptions:
    """Parameters controlling an unaltered stereo sum export."""

    pan_law_db: float = 0.0
    pan_law_compensated: bool = False
    output_format: RawSumFormat = "float32"
    block_frames: int = _DEFAULT_BLOCK_FRAMES


@dataclass(frozen=True, slots=True)
class RawSumValidation:
    """Header-only preflight validation result for a set of raw sum sources."""

    is_valid: bool
    blocking_title: str = ""
    blocking_reason: str = ""
    samplerate: int | None = None
    max_frames: int = 0
    track_count: int = 0
    mono_count: int = 0
    stereo_count: int = 0
    multichannel_tracks: tuple[tuple[str, int], ...] = ()
    sample_rates: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class RawSumResult:
    """Measured outcome of a completed unaltered stereo sum export."""

    output_path: str
    track_count: int
    mono_count: int
    stereo_count: int
    samplerate: int
    total_frames: int
    duration_s: float
    output_format: RawSumFormat
    pan_law_db: float
    pan_law_compensated: bool
    sample_peak_db: float
    clipped_samples: int
    container_format: str = "WAV"


@dataclass(frozen=True, slots=True)
class _FileHeaderInfo:
    samplerate: int
    frames: int
    channels: int


def sanitize_sum_filename_stem(project_name: str, fallback: str = "Session") -> str:
    """Return a filesystem-safe filename stem for ``<stem>_Unaltered_Sum.wav``."""
    raw = (project_name or "").strip()
    cleaned = "".join("_" if (ch in _UNSAFE_FILENAME_CHARS or ord(ch) < 32) else ch for ch in raw)
    cleaned = cleaned.strip(" .")
    return cleaned or fallback


def resolve_companion_sum_path(
    processor: Any,
    output_path: str,
    project_name: str,
) -> Path:
    """Resolve the companion ``<ProjectName>_Unaltered_Sum.wav`` path for any DAW target."""
    stem = sanitize_sum_filename_stem(project_name or Path(output_path).stem)
    filename = f"{stem}_Unaltered_Sum.wav"
    out_kind = str(getattr(processor, "output_kind", "folder") or "folder")
    is_bundle = bool(getattr(processor, "is_bundle_output", False))
    if out_kind == "folder" and not is_bundle:
        if hasattr(processor, "project_root_for_output_path"):
            root = Path(str(processor.project_root_for_output_path(output_path)))
        else:
            out_p = Path(output_path)
            root = out_p if out_p.is_dir() else out_p.parent
        return root / filename
    return Path(output_path).parent / filename


def _resolve_track_channels(tc: TrackContext) -> int:
    if int(tc.channels) > 0:
        return int(tc.channels)
    if tc.filepath and os.path.isfile(tc.filepath):
        import soundfile as sf

        try:
            return max(1, int(sf.info(tc.filepath).channels))
        except Exception:
            pass
    return 1


def resolve_raw_sum_sources_from_session(
    session: SessionContext,
    *,
    assigned_only: bool = False,
    daw_processor_id: str | None = None,
) -> list[RawSumTrackSource]:
    """Build unaltered track sources from a Phase 2/3 session (always raw ``filepath``)."""
    tracks = list(session.output_tracks) if session.output_tracks else list(session.tracks)
    track_map = {t.filename: t for t in tracks}
    selected: list[tuple[str, TrackContext]] = []

    if assigned_only:
        if not daw_processor_id or not session.transfer_manifest:
            return []
        daw_state = (session.daw_state or {}).get(daw_processor_id) or {}
        assignments = daw_state.get("assignments") if isinstance(daw_state, dict) else None
        if not isinstance(assignments, dict) or not assignments:
            return []
        for entry in session.transfer_manifest:
            if not assignments.get(entry.entry_id):
                continue
            tc = track_map.get(entry.output_filename)
            if tc is not None and tc.status == "OK":
                selected.append((entry.daw_track_name or tc.filename, tc))
    else:
        for tc in tracks:
            if tc.status == "OK":
                selected.append((tc.filename, tc))

    out: list[RawSumTrackSource] = []
    for name, tc in selected:
        if not tc.filepath:
            continue
        ch = _resolve_track_channels(tc)
        out.append(RawSumTrackSource(
            track_name=name,
            output_channels=ch,
            contributions=(RawSumFileContribution(filepath=tc.filepath, routes=tuple(passthrough_routes(ch))),),
        ))
    return out


def resolve_raw_sum_sources_from_topology(
    topology: TopologyMapping,
    input_tracks: Sequence[TrackContext],
) -> list[RawSumTrackSource]:
    """Build unaltered track sources directly from a Phase 1 ``TopologyMapping``."""
    by_name = {t.filename: t for t in input_tracks if t.status == "OK" and t.filepath}
    out: list[RawSumTrackSource] = []
    for entry in topology.entries:
        contribs: list[RawSumFileContribution] = []
        for src in entry.sources:
            tc = by_name.get(src.input_filename)
            if tc is None or not src.routes:
                continue
            contribs.append(RawSumFileContribution(filepath=tc.filepath, routes=tuple(src.routes)))
        if contribs:
            out.append(RawSumTrackSource(
                track_name=entry.output_filename,
                output_channels=int(entry.output_channels),
                contributions=tuple(contribs),
            ))
    return out


def _read_protools_template_pan_law(template_path: str, fallback_db: float) -> float:
    raw = (template_path or "").strip()
    if not raw:
        return fallback_db
    path = Path(raw)
    if not path.is_file():
        return fallback_db
    sig = file_stat_signature(path)
    if sig is not None:
        cached = get_cached_template_snapshot("protools_pan_law", sig)
        if isinstance(cached, (int, float)) and math.isfinite(float(cached)):
            return float(cached)
    try:
        from ptxlib import PtxSession

        ptx = PtxSession.from_file(path)
        depth = ptx.info.pan_depth_db
        val = float(depth) if (depth is not None and math.isfinite(float(depth))) else fallback_db
    except Exception:
        return fallback_db
    if sig is not None:
        store_cached_template_snapshot("protools_pan_law", sig, val)
    return val


def _valid_pan_law_db(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    val = float(value)
    return val if (math.isfinite(val) and -24.0 <= val <= 0.0) else None


def _extract_audit_pan_law(
    daw_mode: str,
    audit_result: Any,
) -> tuple[float, bool] | None:
    if audit_result is None or not bool(getattr(audit_result, "is_valid", True)):
        return None
    if daw_mode == "logic":
        det = getattr(audit_result, "detected_pan_law", None)
        if det is not None:
            val = _valid_pan_law_db(getattr(det, "depth_db", None))
            if val is not None:
                return val, bool(getattr(det, "compensated", False))
    if daw_mode == "reaper":
        tpl = getattr(audit_result, "template_pan_law", None)
        if tpl is not None:
            val = _valid_pan_law_db(getattr(tpl, "depth_db", None))
            if val is not None:
                return val, bool(getattr(tpl, "compensated", False))
        tpl_db = _valid_pan_law_db(getattr(audit_result, "template_pan_law_db", None))
        if tpl_db is not None:
            return tpl_db, False
    pan_db = _valid_pan_law_db(getattr(audit_result, "pan_law_db", None))
    if pan_db is not None:
        return pan_db, False
    return None


def _daw_mode_for_processor(processor: Any) -> tuple[str, str, float]:
    pid = str(getattr(processor, "id", "") or "").lower()
    if pid.startswith("protools"):
        return "protools", "Pro Tools", -3.0
    if pid.startswith("dawproject"):
        return "dawproject", "DAWproject", -3.0
    if pid.startswith("reaper"):
        return "reaper", "REAPER", 0.0
    if pid.startswith("logic"):
        return "logic", "Logic Pro", -3.0
    if pid.startswith("studiopro"):
        return "studiopro", "Fender Studio Pro", -3.0
    if pid.startswith("cubase"):
        return "cubase", "Cubase / Nuendo", -3.0
    if pid.startswith("ardour"):
        return "ardour", "Ardour", -3.0
    return "generic", str(getattr(processor, "name", "") or "DAW"), 0.0


def _extract_cached_sf_pan_law(cached_signal_flow: Any) -> tuple[float, bool] | None:
    if cached_signal_flow is None:
        return None
    if isinstance(cached_signal_flow, Mapping):
        sf_pan = cached_signal_flow.get("pan_law_db")
        sf_comp = bool(cached_signal_flow.get("pan_law_compensated", False))
    else:
        sf_pan = getattr(cached_signal_flow, "pan_law_db", None)
        sf_comp = bool(getattr(cached_signal_flow, "pan_law_compensated", False))
    val = _valid_pan_law_db(sf_pan)
    return (val, sf_comp) if val is not None else None


def _call_processor_audit(processor: Any, cfg: Mapping[str, Any]) -> Any:
    audit_fn = getattr(processor, "audit_template", None)
    if not callable(audit_fn):
        return None
    try:
        return audit_fn(config=dict(cfg))
    except TypeError:
        try:
            return audit_fn()
        except Exception:
            return None
    except Exception:
        return None


def _template_display_name(processor: Any) -> str:
    if bool(getattr(processor, "is_blank_project", False)):
        return ""
    for attr in ("template_name", "_instance_name", "name"):
        val = str(getattr(processor, attr, "") or "").strip()
        if val:
            return val
    return ""


def _resolve_protools_template_path(processor: Any) -> str:
    resolver = getattr(processor, "resolve_template_ptxt_path", None)
    if callable(resolver):
        try:
            resolved = resolver()
            if resolved:
                return str(resolved)
        except Exception:
            pass
    return str(getattr(processor, "ptxt_path", "") or getattr(processor, "template_path", "") or "")


def resolve_daw_pan_law(
    processor: Any | None,
    flat_config: Mapping[str, Any] | None = None,
    *,
    cached_signal_flow: Any | None = None,
    audit_result: Any | None = None,
) -> ResolvedPanLaw | None:
    """Resolve the active Phase 3 DAW/template mono pan law and compensation flag."""
    if processor is None:
        return None
    cfg = flat_config or {}
    mode, daw_label, default_db = _daw_mode_for_processor(processor)
    if mode == "generic":
        return None
    tpl_name = _template_display_name(processor)
    valid_cfg = _valid_pan_law_db(cfg.get(f"{mode}_pan_law_db"))
    fallback_db = valid_cfg if valid_cfg is not None else default_db

    if mode == "dawproject":
        return ResolvedPanLaw(fallback_db, False, daw_label, tpl_name)

    sf_resolved = _extract_cached_sf_pan_law(cached_signal_flow)
    if mode == "protools":
        if sf_resolved is not None:
            return ResolvedPanLaw(sf_resolved[0], sf_resolved[1], daw_label, tpl_name)
        if bool(getattr(processor, "is_blank_project", False)):
            return ResolvedPanLaw(fallback_db, False, daw_label, "")
        tpl_path = _resolve_protools_template_path(processor)
        pt_db = _valid_pan_law_db(_read_protools_template_pan_law(tpl_path, fallback_db))
        return ResolvedPanLaw(pt_db if pt_db is not None else fallback_db, False, daw_label, tpl_name)

    if audit_result is None:
        audit_result = _call_processor_audit(processor, cfg)
    extracted = _extract_audit_pan_law(mode, audit_result)
    if extracted is not None:
        return ResolvedPanLaw(extracted[0], extracted[1], daw_label, tpl_name)
    if sf_resolved is not None:
        return ResolvedPanLaw(sf_resolved[0], sf_resolved[1], daw_label, tpl_name)
    return ResolvedPanLaw(fallback_db, False, daw_label, tpl_name)


def parse_pan_law_mode(mode: str, active_daw: ResolvedPanLaw | None) -> tuple[float, bool]:
    """Resolve a persisted pan-law mode string into ``(pan_law_db, compensated)``."""
    raw = (mode or "match_daw").strip().lower()
    if raw == "match_daw":
        if active_daw is not None:
            return active_daw.pan_law_db, active_daw.compensated
        return 0.0, False
    try:
        val = float(raw)
        if math.isfinite(val) and -24.0 <= val <= 0.0:
            return val, False
    except ValueError:
        pass
    return 0.0, False


def _inspect_source_headers(
    sources: Sequence[RawSumTrackSource],
) -> tuple[dict[str, _FileHeaderInfo], str | None]:
    import soundfile as sf

    headers: dict[str, _FileHeaderInfo] = {}
    for src in sources:
        for contrib in src.contributions:
            fp = contrib.filepath
            if fp in headers:
                continue
            if not fp or not os.path.isfile(fp):
                return headers, f"Source audio file not found: {fp or src.track_name}"
            try:
                info = sf.info(fp)
            except Exception as exc:
                return headers, f"Cannot read audio header for '{src.track_name}': {exc}"
            if info.samplerate <= 0 or info.channels <= 0:
                return headers, f"Invalid audio stream metadata in '{src.track_name}'."
            headers[fp] = _FileHeaderInfo(
                samplerate=int(info.samplerate),
                frames=int(info.frames),
                channels=int(info.channels),
            )
    return headers, None


def _format_rate_khz(sr: int) -> str:
    khz = sr / 1000.0
    return f"{khz:.1f} kHz" if abs(khz - round(khz)) > 1e-6 else f"{int(round(khz))} kHz"


def _validate_channel_routes(
    sources: Sequence[RawSumTrackSource],
    headers: Mapping[str, _FileHeaderInfo],
) -> tuple[str, str] | None:
    for src in sources:
        if src.output_channels < 1:
            return "Invalid track channel count", f"Track '{src.track_name}' has invalid channel count ({src.output_channels})."
        for contrib in src.contributions:
            hdr = headers[contrib.filepath]
            for route in contrib.routes:
                if route.source_channel < 0 or route.source_channel >= hdr.channels:
                    return (
                        "Invalid channel route",
                        f"Track '{src.track_name}' references missing channel {route.source_channel + 1}.",
                    )
                if route.target_channel < 0 or route.target_channel >= src.output_channels:
                    return (
                        "Invalid channel route",
                        f"Track '{src.track_name}' routes to invalid target channel {route.target_channel + 1}.",
                    )
                if not math.isfinite(float(route.gain)):
                    return (
                        "Invalid channel route gain",
                        f"Track '{src.track_name}' has a non-finite route gain.",
                    )
    return None


def _check_rates_and_multichannel(
    rates: tuple[int, ...],
    multi: tuple[tuple[str, int], ...],
) -> tuple[str, str] | None:
    if len(rates) > 1:
        rates_txt = ", ".join(_format_rate_khz(r) for r in rates)
        return (
            "Mixed sample rates detected",
            f"Cannot export a sample-accurate sum: source tracks use multiple sample rates "
            f"({rates_txt}). Convert tracks to a single sample rate first.",
        )
    if multi:
        first_name, first_ch = multi[0]
        extra = f" (+{len(multi) - 1} more)" if len(multi) > 1 else ""
        return (
            "Multichannel (>2 ch) source track cannot be summed",
            f"{first_name} has {first_ch} channels{extra}. Route or split multichannel files "
            "to mono/stereo in Phase 1 Track Layout before exporting a stereo sum.",
        )
    return None


def validate_raw_sum_sources(sources: Sequence[RawSumTrackSource]) -> RawSumValidation:
    """Validate source tracks via audio headers only (fast preflight for dialog & export)."""
    if not sources:
        return RawSumValidation(
            is_valid=False,
            blocking_title="No readable tracks selected",
            blocking_reason="Load or assign at least one readable audio track before exporting an unaltered sum.",
        )

    mono_count = sum(1 for s in sources if s.output_channels == 1)
    stereo_count = sum(1 for s in sources if s.output_channels == 2)
    multi = tuple((s.track_name, s.output_channels) for s in sources if s.output_channels > 2)
    base: dict[str, Any] = {
        "track_count": len(sources),
        "mono_count": mono_count,
        "stereo_count": stereo_count,
        "multichannel_tracks": multi,
    }

    headers, io_err = _inspect_source_headers(sources)
    if io_err is not None:
        return RawSumValidation(is_valid=False, blocking_title="Source audio unavailable", blocking_reason=io_err, **base)

    rates = tuple(sorted({h.samplerate for h in headers.values()}))
    max_frames = max((h.frames for h in headers.values()), default=0)
    sr_or_none = rates[0] if len(rates) == 1 else None

    err = _check_rates_and_multichannel(rates, multi) or _validate_channel_routes(sources, headers)
    if err is not None:
        return RawSumValidation(
            is_valid=False, blocking_title=err[0], blocking_reason=err[1],
            samplerate=sr_or_none, max_frames=max_frames, sample_rates=rates, **base,
        )
    if max_frames <= 0:
        return RawSumValidation(
            is_valid=False, blocking_title="Empty audio tracks",
            blocking_reason="Cannot export unaltered sum: all selected tracks have 0 audio frames.",
            samplerate=sr_or_none, max_frames=0, sample_rates=rates, **base,
        )
    return RawSumValidation(is_valid=True, samplerate=rates[0], max_frames=max_frames, sample_rates=rates, **base)


def validate_output_sum_path(
    output_path: str,
    sources: Sequence[RawSumTrackSource],
) -> str | None:
    """Return an error string if *output_path* is invalid or collides with an input file."""
    raw = (output_path or "").strip()
    if not raw:
        return "Choose an output WAV file path."
    dest = Path(raw)
    if dest.is_dir():
        return f"Output path points to an existing directory: {dest}"
    for src in sources:
        for contrib in src.contributions:
            if contrib.filepath and path_is_same_or_inside(dest, Path(contrib.filepath)):
                return f"Output path cannot overwrite source audio file: {contrib.filepath}"
    return None


def _partition_sources_by_open_files(
    sources: Sequence[RawSumTrackSource],
    max_open: int = _MAX_OPEN_FILES,
) -> list[list[RawSumTrackSource]]:
    groups: list[list[RawSumTrackSource]] = []
    cur_group: list[RawSumTrackSource] = []
    cur_files: set[str] = set()
    for src in sources:
        needed = {c.filepath for c in src.contributions}
        if cur_group and len(cur_files | needed) > max_open:
            groups.append(cur_group)
            cur_group = []
            cur_files = set()
        cur_group.append(src)
        cur_files.update(needed)
    if cur_group:
        groups.append(cur_group)
    return groups


def _accumulate_track_block(
    acc: np.ndarray,
    src: RawSumTrackSource,
    handles: Mapping[str, sf.SoundFile],
    frame_offset: int,
    n_frames: int,
    mono_gains: tuple[float, float],
) -> None:
    import numpy as np

    mono_buf: np.ndarray | None = None
    if src.output_channels == 1:
        mono_buf = np.zeros(n_frames, dtype=np.float64)
    for contrib in src.contributions:
        fh = handles[contrib.filepath]
        if frame_offset >= fh.frames:
            continue
        to_read = min(n_frames, fh.frames - frame_offset)
        if fh.tell() != frame_offset:
            fh.seek(frame_offset)
        block = fh.read(to_read, dtype="float64", always_2d=True)
        actual = block.shape[0]
        if actual <= 0:
            continue
        if not np.isfinite(block).all():
            raise ValueError(f"Non-finite audio samples (NaN/Inf) detected in '{src.track_name}'.")
        if mono_buf is not None:
            for route in contrib.routes:
                g = float(route.gain)
                if g == 1.0:
                    mono_buf[:actual] += block[:, route.source_channel]
                elif g != 0.0:
                    mono_buf[:actual] += block[:, route.source_channel] * g
        else:
            for route in contrib.routes:
                tgt = route.target_channel
                if tgt not in (0, 1):
                    continue
                g = float(route.gain)
                if g == 1.0:
                    acc[:actual, tgt] += block[:, route.source_channel]
                elif g != 0.0:
                    acc[:actual, tgt] += block[:, route.source_channel] * g
    if mono_buf is not None:
        g_l, g_r = mono_gains
        if g_l == 1.0:
            acc[:, 0] += mono_buf
        elif g_l != 0.0:
            acc[:, 0] += mono_buf * g_l
        if g_r == 1.0:
            acc[:, 1] += mono_buf
        elif g_r != 0.0:
            acc[:, 1] += mono_buf * g_r


def _write_sum_block(
    out_fh: sf.SoundFile,
    acc: np.ndarray,
    output_format: RawSumFormat,
) -> tuple[float, int]:
    import numpy as np

    if not np.isfinite(acc).all():
        raise ValueError("Summed audio overflowed finite float64 range.")
    block_peak = float(np.max(np.abs(acc))) if acc.size else 0.0
    clipped = 0
    if output_format == "float32":
        out_block = acc.astype(np.float32)
        if not np.isfinite(out_block).all():
            raise ValueError("Summed audio exceeded 32-bit float range.")
        out_fh.write(out_block)
    elif output_format == "float64":
        out_fh.write(acc)
    else:
        clipped = int(np.count_nonzero(np.abs(acc) > 1.0))
        out_fh.write(np.clip(acc, -1.0, 1.0))
    return block_peak, clipped


def _open_group_handles(
    stack: ExitStack,
    group: Sequence[RawSumTrackSource],
) -> dict[str, sf.SoundFile]:
    import soundfile as sf

    handles: dict[str, sf.SoundFile] = {}
    for src in group:
        for contrib in src.contributions:
            if contrib.filepath not in handles:
                handles[contrib.filepath] = stack.enter_context(sf.SoundFile(contrib.filepath, "r"))
    return handles


def _stream_blocks_to_file(
    out_fh: sf.SoundFile,
    sources: Sequence[RawSumTrackSource],
    total_frames: int,
    options: RawSumOptions,
    *,
    progress_cb: Callable[[int, int, str], None] | None,
    cancel_cb: Callable[[], bool] | None,
) -> tuple[float, int]:
    import numpy as np
    from .signal_flow.math import pan_gains

    mono_gains = pan_gains(0.0, options.pan_law_db, compensated=options.pan_law_compensated)
    groups = _partition_sources_by_open_files(sources, _MAX_OPEN_FILES)
    single_open = len(groups) == 1
    block_frames = max(1024, int(options.block_frames))
    if not single_open:
        block_frames = max(block_frames, _BATCHED_BLOCK_FRAMES)
    total_blocks = max(1, (total_frames + block_frames - 1) // block_frames)

    peak_linear = 0.0
    total_clipped = 0
    with ExitStack() as persistent_stack:
        persistent_handles = _open_group_handles(persistent_stack, groups[0]) if single_open else {}
        for blk_idx in range(total_blocks):
            if cancel_cb is not None and cancel_cb():
                raise RawSumCancelledError("Unaltered sum export cancelled.")
            offset = blk_idx * block_frames
            n_frames = min(block_frames, total_frames - offset)
            acc = np.zeros((n_frames, 2), dtype=np.float64)
            if single_open:
                for src in groups[0]:
                    _accumulate_track_block(acc, src, persistent_handles, offset, n_frames, mono_gains)
            else:
                for grp in groups:
                    if cancel_cb is not None and cancel_cb():
                        raise RawSumCancelledError("Unaltered sum export cancelled.")
                    with ExitStack() as grp_stack:
                        grp_handles = _open_group_handles(grp_stack, grp)
                        for src in grp:
                            _accumulate_track_block(acc, src, grp_handles, offset, n_frames, mono_gains)

            blk_peak, blk_clipped = _write_sum_block(out_fh, acc, options.output_format)
            peak_linear = max(peak_linear, blk_peak)
            total_clipped += blk_clipped
            if progress_cb is not None:
                pct = min(99, int((blk_idx + 1) * 100 / total_blocks)) if (blk_idx + 1) < total_blocks else 100
                progress_cb(
                    blk_idx + 1,
                    total_blocks,
                    f"Summing unaltered tracks \u2014 block {blk_idx + 1} / {total_blocks} ({pct}%)\u2026",
                )
    return peak_linear, total_clipped


def _select_container_format(max_frames: int, output_format: RawSumFormat) -> tuple[str, str]:
    subtype, bps = _FORMAT_TO_SUBTYPE[output_format]
    projected_bytes = max_frames * 2 * bps
    return subtype, ("RF64" if projected_bytes > _RF64_THRESHOLD_BYTES else "WAV")


def export_unaltered_sum(
    sources: Sequence[RawSumTrackSource],
    output_path: str,
    options: RawSumOptions | None = None,
    *,
    progress_cb: Callable[[int, int, str], None] | None = None,
    cancel_cb: Callable[[], bool] | None = None,
) -> RawSumResult:
    """Stream-sum *sources* in ``float64`` and atomically write a stereo WAV/RF64 file."""
    opts = options or RawSumOptions()
    if opts.output_format not in _FORMAT_TO_SUBTYPE:
        raise ValueError(f"Unsupported output format: {opts.output_format!r}")
    if not math.isfinite(opts.pan_law_db) or opts.pan_law_db < -24.0 or opts.pan_law_db > 0.0:
        raise ValueError(f"Invalid mono pan law: {opts.pan_law_db!r} dB")

    val = validate_raw_sum_sources(sources)
    if not val.is_valid or val.samplerate is None:
        raise ValueError(val.blocking_reason or "Invalid raw sum sources.")
    dest_err = validate_output_sum_path(output_path, sources)
    if dest_err is not None:
        raise ValueError(dest_err)

    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    subtype, container = _select_container_format(val.max_frames, opts.output_format)

    import soundfile as sf

    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.stem}.", suffix=".tmp.wav", dir=str(dest.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        with sf.SoundFile(
            str(tmp_path), mode="w", samplerate=val.samplerate, channels=2, subtype=subtype, format=container,
        ) as out_fh:
            peak_linear, total_clipped = _stream_blocks_to_file(
                out_fh, sources, val.max_frames, opts, progress_cb=progress_cb, cancel_cb=cancel_cb,
            )
        os.replace(str(tmp_path), str(dest))
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise

    peak_db = float(20.0 * math.log10(peak_linear)) if peak_linear > 0.0 else float("-inf")
    return RawSumResult(
        output_path=str(dest), track_count=val.track_count, mono_count=val.mono_count,
        stereo_count=val.stereo_count, samplerate=val.samplerate, total_frames=val.max_frames,
        duration_s=val.max_frames / float(val.samplerate), output_format=opts.output_format,
        pan_law_db=opts.pan_law_db, pan_law_compensated=opts.pan_law_compensated,
        sample_peak_db=peak_db, clipped_samples=total_clipped, container_format=container,
    )
