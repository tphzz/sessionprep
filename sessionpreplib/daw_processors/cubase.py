"""Offline Steinberg Cubase / Nuendo (``.cpr``) DAW processor for Mix Templates and Blank Projects."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
import logging
import math
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any

from cprlib import (
    CprSession,
    CprValidationError,
    OfflineAudioEventSpec,
    OfflineAudioTrackRequest,
    OfflineCprWriteRequest,
    OfflineFolderRequest,
    OfflineGroupChannelRequest,
    build_offline_cpr_bytes,
    patch_session_settings,
    prune_empty_folders,
)
from cprlib.lowlevel import atomic_write_bytes
import soundfile as sf

from ..daw_processor import DawProcessor, StageProgress
from ..models import CubaseDawState, DawCommand, DawCommandResult, ParamSpec, SessionContext, TrackContext
from ..signal_flow import (
    GAIN_MODE_CLIP_AND_FADER,
    GAIN_MODE_TRIM_AND_FADER,
    GAIN_MODE_TRIM_UNITY,
    MixerSession,
    MixerTrack,
    SignalFlowGraph,
    TrackStagingPlan,
    resolve_effective_gain_mode,
)
from ..strip_silence import (
    STRIP_SCOPE_GROUP_OPT_IN,
    StripPeakEnvelope,
    StripSilenceParams,
    StripSilenceResult,
    compute_peak_envelopes_parallel,
    compute_strip_regions_for_file,
    compute_strip_regions_from_envelope,
)
from .cubase_audit import (
    CUBASE_DEFAULT_FADER_CEILING_DB,
    CUBASE_DEFAULT_PAN_LAW_DB,
    CUBASE_FADER_MAX_DB,
    CubaseTemplateAudit,
    audit_cubase_template,
    cpr_has_existing_audio,
    is_cubase_float_sample_format,
    resolve_target_cubase_bit_depth,
    resolve_target_cubase_samplerate,
)
from .cubase_signal_flow import (
    CUBASE_MAIN_BUS_ID,
    CubaseFolderVcaBinding,
    CubaseMixerMap,
    CubaseStageOptions,
    _compute_cubase_vca_chain_state,
    collect_cubase_assignable_folders,
    cubase_config_params,
    cubase_pre_gain_trim_info,
    cubase_strip_silence_config_params,
    cubase_to_mixer_session,
    cubase_trim_policy,
    cubase_vca_effective_state,
    discover_cubase_folder_vcas,
    normalize_cubase_gain_mode,
    resolve_cubase_track_staging,
    resolve_cubase_track_strip,
    run_cubase_signal_flow,
)
from .cubase_writer import (
    DEFAULT_CUBASE_PALETTE,
    StagedCubaseWav,
    apply_cubase_bus_and_leaf_staging,
    build_cubase_event_specs,
    clamp_cubase_fader_db,
    clamp_cubase_pre_gain_db,
    cleanup_dir_safe,
    commit_cubase_project_atomic,
    finalize_cubase_cpr_bytes,
    nearest_cubase_color_index,
    rgb_hex_to_argb_u32,
    stage_cubase_wav,
)
from .daw_topology_extractors import _cpr_walk_folder_specs, extract_cubase_snapshot_from_session
from .project_io import DestinationCheckSpec, canonical_project_path, validate_project_destination
from .template_topology import evaluate_template_topology

log = logging.getLogger(__name__)

BLANK_CUBASE_INSTANCE_ID = "cubase_blank"
BLANK_CUBASE_DISPLAY_NAME = "Blank Cubase / Nuendo Project"
_BLANK_FOLDER_PREFIX = "__cubase_blank_folder__:"
_AUDIO_EXTS = frozenset({".wav", ".wave", ".aif", ".aiff", ".flac", ".mp3", ".m4a", ".ogg", ".caf"})
_BITDEPTH_TEXT_TO_FMT: dict[str, tuple[int, bool]] = {
    "16-bit": (16, False),
    "24-bit": (24, False),
    "32-bit": (32, False),
    "32-bit float": (32, True),
    "64-bit": (64, True),
    "64-bit float": (64, True),
}
_SUBTYPE_TO_FMT: dict[str, tuple[int, bool]] = {
    "PCM_16": (16, False),
    "PCM_24": (24, False),
    "PCM_32": (32, False),
    "FLOAT": (32, True),
    "DOUBLE": (64, True),
}


@dataclass(frozen=True)
class _CubaseLeafRecord:
    entry_id: str
    folder_id: str
    folder_name: str
    folder_dict: Mapping[str, Any]
    track_name: str
    entry: Any
    out_tc: TrackContext
    plan: TrackStagingPlan
    strip_res: StripSilenceResult | None = None
    color_hex: str | None = None


@dataclass(frozen=True)
class _PlacedCubaseTrack:
    rec: _CubaseLeafRecord
    clips_created: int
    channel_index: int | None = None
    track_index: int | None = None


@dataclass
class _CubaseMediaContext:
    staged_audio_dir: Path
    final_audio_dir: Path
    project_sr: int
    used_names_lc: set[str]
    staged_by_src: dict[str, StagedCubaseWav]
    clip_warnings: list[tuple[str, float]]
    project_bd: int = 24
    project_is_float: bool = False


_RESERVED_BLANK_NAMES_CF: frozenset[str] = frozenset({
    "stereo out",
    "main",
    "master",
    "vca",
    "input/output",
})


def _safe_blank_group_name(raw_name: str, used_lc: set[str]) -> str:
    clean = " ".join((raw_name or "").replace("/", " - ").split()).strip(" -") or "Tracks"
    if clean.casefold() in _RESERVED_BLANK_NAMES_CF:
        clean = f"{clean} (Bus)"
    cand = clean
    suffix = 2
    while cand.casefold() in used_lc:
        cand = f"{clean} ({suffix})"
        suffix += 1
    used_lc.add(cand.casefold())
    return cand


def _strip_known_audio_ext(name: str) -> str:
    stem, ext = os.path.splitext(name)
    return stem if ext.lower() in _AUDIO_EXTS and stem.strip() else name


def _dedup_name(base: str, used_lc: set[str]) -> str:
    clean = base.strip() or "Track"
    cand = clean
    suffix = 2
    while cand.lower() in used_lc:
        cand = f"{clean} ({suffix})"
        suffix += 1
    used_lc.add(cand.lower())
    return cand


def _argb_to_rgb_hex(argb: str) -> str | None:
    s = (argb or "").strip().lstrip("#")
    if len(s) == 8:
        s = s[2:]
    if len(s) == 6 and all(c in "0123456789abcdefABCDEF" for c in s):
        return f"#{s.lower()}"
    return None


def _blank_project_folders(session: SessionContext) -> list[dict[str, Any]]:
    """Synthesize virtual top-level linked Folder + Group descriptors from active SessionPrep groups."""
    names: list[str] = []
    seen_lc: set[str] = set()
    for grp in session.config.get("gui", {}).get("groups", []):
        if isinstance(grp, Mapping):
            nm = str(grp.get("name", "")).strip()
            if nm and nm.lower() not in seen_lc:
                seen_lc.add(nm.lower())
                names.append(nm)
    for entry in session.transfer_manifest:
        nm = (entry.group or "").strip()
        if nm and nm.lower() not in seen_lc:
            seen_lc.add(nm.lower())
            names.append(nm)
    if not names:
        names.append("Tracks")
    used_bus_lc: set[str] = set(_RESERVED_BLANK_NAMES_CF)
    folders: list[dict[str, Any]] = []
    for idx, nm in enumerate(names):
        safe_nm = _safe_blank_group_name(nm, used_bus_lc)
        folders.append({
            "id": f"{_BLANK_FOLDER_PREFIX}{nm}",
            "name": safe_nm,
            "group_name": nm,
            "folder_type": "routing",
            "index": idx,
            "parent_id": None,
            "folder_path": [safe_nm],
            "folder_selector": safe_nm,
            "bus_name": safe_nm,
            "has_direct_bus": True,
            "output_bus_name": "Stereo Out",
            "is_blank_auto": True,
        })
    return folders


class CubaseDawProcessor(DawProcessor):
    """Offline Steinberg Cubase / Nuendo (``.cpr``) DAW processor for Mix Templates and Blank Projects."""

    id: str = "cubase"
    name: str = "Cubase / Nuendo"
    fader_ceiling_db: float = CUBASE_DEFAULT_FADER_CEILING_DB
    output_kind: str = "folder"
    output_file_filter: str = ""
    output_dialog_title: str = "Select Parent Folder for Cubase / Nuendo Project"

    def __init__(
        self,
        *,
        instance_id: str | None = None,
        template_name: str = "",
        template_path: str = "",
        fader_ceiling_db: float = CUBASE_DEFAULT_FADER_CEILING_DB,
        is_blank_project: bool = False,
    ) -> None:
        self.id = instance_id or "cubase"
        self._template_name = template_name or (BLANK_CUBASE_DISPLAY_NAME if is_blank_project else "")
        self._template_path = "" if is_blank_project else (template_path or "").strip()
        self._is_blank_project = bool(is_blank_project)
        raw_ceil = float(fader_ceiling_db) if math.isfinite(fader_ceiling_db) else CUBASE_DEFAULT_FADER_CEILING_DB
        self.fader_ceiling_db = max(0.0, min(CUBASE_FADER_MAX_DB, raw_ceil))
        self.name = f"Cubase / Nuendo \u2013 {self._template_name}" if self._template_name else "Cubase / Nuendo"
        self._enabled = True
        self._connected = False
        self._project_dir = ""
        self._strip_scope = STRIP_SCOPE_GROUP_OPT_IN
        self._strip_params = StripSilenceParams()

    @property
    def is_blank_project(self) -> bool:
        return self._is_blank_project

    @property
    def template_path(self) -> str:
        return self._template_path

    @property
    def template_name(self) -> str:
        return self._template_name

    @property
    def template_identity(self) -> tuple[str, ...]:
        if self._is_blank_project:
            return ("cubase", "blank")
        return ("cubase", os.path.normcase(os.path.abspath(self._template_path)) if self._template_path else self.id)

    @classmethod
    def config_params(cls) -> list[ParamSpec]:
        return super().config_params() + cubase_config_params() + cubase_strip_silence_config_params()

    @classmethod
    def create_instances(cls, flat_config: dict[str, Any]) -> list[CubaseDawProcessor]:
        """Expand configured ``cubase_templates`` plus optional zero-donor Blank Project."""
        instances: list[CubaseDawProcessor] = []
        raw_templates = flat_config.get("cubase_templates", [])
        if isinstance(raw_templates, list):
            for idx, item in enumerate(raw_templates):
                if not isinstance(item, Mapping):
                    continue
                tpath = str(item.get("template_path") or item.get("path") or "").strip()
                tname = str(item.get("name", "") or "").strip() or (Path(tpath).stem if tpath else f"Template {idx + 1}")
                if not tpath:
                    continue
                raw_ceil = item.get("fader_ceiling_db", CUBASE_DEFAULT_FADER_CEILING_DB)
                try:
                    ceiling = CUBASE_DEFAULT_FADER_CEILING_DB if isinstance(raw_ceil, bool) else float(raw_ceil)
                    if not math.isfinite(ceiling):
                        ceiling = CUBASE_DEFAULT_FADER_CEILING_DB
                except (TypeError, ValueError):
                    ceiling = CUBASE_DEFAULT_FADER_CEILING_DB
                instances.append(cls(
                    instance_id=f"cubase_{idx}",
                    template_name=tname,
                    template_path=tpath,
                    fader_ceiling_db=ceiling,
                    is_blank_project=False,
                ))
        if flat_config.get("cubase_enable_blank_project", True):
            instances.append(cls(
                instance_id=BLANK_CUBASE_INSTANCE_ID,
                template_name=BLANK_CUBASE_DISPLAY_NAME,
                template_path="",
                fader_ceiling_db=CUBASE_DEFAULT_FADER_CEILING_DB,
                is_blank_project=True,
            ))
        return instances

    def configure(self, config: dict[str, Any]) -> None:
        saved = config.get(f"{self.id}_enabled")
        if saved is None:
            config[f"{self.id}_enabled"] = config.get("cubase_enabled", True)
        super().configure(config)
        self._project_dir = str(config.get("cubase_project_dir", "") or "")
        self._strip_scope = str(
            config.get("cubase_strip_scope", STRIP_SCOPE_GROUP_OPT_IN) or STRIP_SCOPE_GROUP_OPT_IN
        )
        self._strip_params = StripSilenceParams.from_mapping(config, prefix="cubase_strip_")

    # ── Audit & Connectivity ───────────────────────────────────────────

    def audit_template(
        self,
        session: SessionContext | None = None,
        *,
        config: dict[str, Any] | None = None,
    ) -> CubaseTemplateAudit:
        del config
        rates: list[int] = []
        formats: list[tuple[int, bool]] = []
        chans: list[int] = []
        if session is not None:
            s_state = session.daw_state.get(self.id, {})
            assigned = set((s_state.get("assignments") or {}).keys())
            out_map = {t.filename: t for t in session.output_tracks}
            for entry in session.transfer_manifest:
                if not assigned or entry.entry_id in assigned:
                    tc = out_map.get(entry.output_filename)
                    if tc is not None:
                        if tc.samplerate and tc.samplerate > 0:
                            rates.append(int(tc.samplerate))
                        fmt = _SUBTYPE_TO_FMT.get((tc.subtype or "").strip().upper()) or _BITDEPTH_TEXT_TO_FMT.get(
                            (tc.bitdepth or "").strip().lower()
                        )
                        if fmt is not None:
                            formats.append(fmt)
                        if tc.channels and tc.channels > 0:
                            chans.append(int(tc.channels))
        return audit_cubase_template(
            self._template_path,
            is_blank_project=self._is_blank_project,
            track_sample_rates=tuple(rates),
            track_formats=tuple(formats),
            track_channel_counts=tuple(chans),
        )

    def check_connectivity(self) -> tuple[bool, str]:
        audit = self.audit_template()
        self._connected = audit.is_valid
        if not audit.is_valid:
            return False, "; ".join(audit.errors) or "Cubase / Nuendo template is not ready."
        if self._is_blank_project:
            return True, "Blank Cubase / Nuendo Project ready (zero-donor)."
        return True, f"Cubase / Nuendo template ready ({os.path.basename(self._template_path)})."

    # ── Fetch & Output Paths ───────────────────────────────────────────

    def fetch(
        self,
        session: SessionContext,
        *,
        ignore_cache: bool = False,
    ) -> SessionContext:
        del ignore_cache
        prev = session.daw_state.get(self.id, {})
        prev_assigned = frozenset((prev.get("assignments") or {}).values())
        if self._is_blank_project:
            folders = _blank_project_folders(session)
        else:
            sess = CprSession.open(self._template_path, allow_legacy=False)
            folders = collect_cubase_assignable_folders(sess, preserve_bus_ids=prev_assigned)

        valid_ids = {f["id"] for f in folders}
        assignments = {eid: fid for eid, fid in (prev.get("assignments") or {}).items() if fid in valid_ids}
        old_order = prev.get("track_order") or {}
        track_order = {
            fid: [eid for eid in eids if assignments.get(eid) == fid]
            for fid, eids in old_order.items()
            if fid in valid_ids
        }
        track_order = {fid: eids for fid, eids in track_order.items() if eids}
        new_state: CubaseDawState = {"folders": folders, "assignments": assignments}
        if track_order:
            new_state["track_order"] = track_order
        if isinstance(prev.get("bus_fader_overrides"), dict) and prev["bus_fader_overrides"]:
            new_state["bus_fader_overrides"] = dict(prev["bus_fader_overrides"])
        if isinstance(prev.get("bus_outlier_overrides"), dict) and prev["bus_outlier_overrides"]:
            new_state["bus_outlier_overrides"] = dict(prev["bus_outlier_overrides"])
        if isinstance(prev.get("strip_overrides"), dict) and prev["strip_overrides"]:
            new_state["strip_overrides"] = dict(prev["strip_overrides"])
        session.daw_state[self.id] = dict(new_state)
        return session

    def _safe_project_stem(self, session: SessionContext) -> str:
        raw = (
            session.project_name
            if getattr(session, "project_name", "")
            else (self._template_name or "cubase_session")
        )
        return "".join(c if c.isalnum() or c in " _-" else "_" for c in raw).strip() or "cubase_session"

    def output_path_in_dir(self, parent_dir: str, session: SessionContext) -> str:
        """Compute ``<parent_dir>/<ProjectName>/<ProjectName>.cpr``."""
        base = parent_dir.strip()
        safe = self._safe_project_stem(session)
        filename = f"{safe}.cpr"
        return os.path.join(base, safe, filename) if base else filename

    def default_output_path(self, session: SessionContext) -> str:
        """Compute default ``<OutputDir>/<ProjectName>/<ProjectName>.cpr`` path."""
        base_dir = self._project_dir.strip()
        if not base_dir:
            source_dir = session.config.get("_source_dir", "")
            output_folder = session.config.get("_output_folder", "sp_02_prepared")
            base_dir = os.path.join(source_dir, output_folder) if source_dir else ""
        return self.output_path_in_dir(base_dir, session)

    # ── Stage Options & Leaf Resolution ────────────────────────────────

    def _stage_options_from_session(self, session: SessionContext) -> CubaseStageOptions:
        cfg = session.config or {}
        s_state = session.daw_state.get(self.id, {})
        overrides = s_state.get("bus_fader_overrides")
        bus_out_ovr = s_state.get("bus_outlier_overrides")
        raw_method = cfg.get("cubase_track_gain_method")
        if raw_method is None:
            raw_method = cfg.get("cubase_gain_mode")
        raw_mode = normalize_cubase_gain_mode(raw_method)
        eff_mode = resolve_effective_gain_mode(raw_mode, gain_staging_mode=session.effective_gain_staging_mode())
        eff_insert_trim = eff_mode in (GAIN_MODE_TRIM_AND_FADER, GAIN_MODE_TRIM_UNITY)
        return CubaseStageOptions(
            gain_mode=eff_mode,
            insert_track_trim=eff_insert_trim,
            apply_trim_gain=bool(cfg.get("cubase_apply_trim_gain", True)),
            stage_bus_faders=bool(cfg.get("cubase_stage_bus_faders", True)),
            auto_route_folders=bool(cfg.get("cubase_auto_route_folders", True)),
            remove_empty_folders=bool(cfg.get("cubase_remove_empty_folders", True)),
            apply_track_colors=bool(cfg.get("cubase_apply_track_colors", True)),
            link_template_vcas=bool(cfg.get("cubase_link_template_vcas", True)),
            fader_ceiling_db=float(self.fader_ceiling_db),
            bus_fader_overrides=dict(overrides) if isinstance(overrides, dict) else None,
            bus_outlier_overrides=dict(bus_out_ovr) if isinstance(bus_out_ovr, dict) else None,
        )

    def _effective_strip_settings(
        self, session: SessionContext
    ) -> tuple[str, StripSilenceParams, dict[str, Any] | None]:
        cfg = session.config or {}
        scope = str(cfg.get("cubase_strip_scope", self._strip_scope) or STRIP_SCOPE_GROUP_OPT_IN)
        merged = {f"cubase_strip_{k}": v for k, v in self._strip_params.to_dict().items()}
        for k, v in cfg.items():
            if isinstance(k, str) and k.startswith("cubase_strip_"):
                merged[k] = v
        params = StripSilenceParams.from_mapping(merged, prefix="cubase_strip_")
        raw_ov = session.daw_state.get(self.id, {}).get("strip_overrides")
        return scope, params, raw_ov if isinstance(raw_ov, dict) else None

    def _resolve_group_color(self, group_name: str | None, session: SessionContext) -> str | None:
        if not group_name:
            return None
        groups = session.config.get("gui", {}).get("groups", [])
        cname = next((g.get("color") for g in groups if isinstance(g, Mapping) and g.get("name") == group_name), None)
        if not cname:
            return None
        colors = session.config.get("gui", {}).get("colors", [])
        for c in colors:
            if isinstance(c, Mapping) and c.get("name") == cname and c.get("argb"):
                return _argb_to_rgb_hex(str(c["argb"]))
        return None

    @staticmethod
    def _ordered_assignments(
        assignments: Mapping[str, str], track_order: Mapping[str, list[str]]
    ) -> list[tuple[str, str]]:
        work: list[tuple[str, str]] = []
        seen: set[str] = set()
        for fid, eids in track_order.items():
            for eid in eids:
                if eid not in seen and assignments.get(eid) == fid:
                    work.append((eid, fid))
                    seen.add(eid)
        for eid, fid in sorted(assignments.items()):
            if eid not in seen:
                work.append((eid, fid))
        return work

    def _compute_strip_envelopes(
        self,
        session: SessionContext,
        staged: list[tuple[str, str, dict[str, Any], Any, TrackContext, TrackStagingPlan]],
    ) -> dict[str, StripPeakEnvelope]:
        scope, base_params, strip_ov = self._effective_strip_settings(session)
        paths = [
            plan.filepath
            for eid, _fid, _fd, entry, out_tc, plan in staged
            if resolve_cubase_track_strip(
                session, eid, entry.group or out_tc.group or "",
                scope=scope, base_params=base_params, strip_overrides=strip_ov,
            ).enabled and plan.filepath and os.path.isfile(plan.filepath)
        ]
        return compute_peak_envelopes_parallel(paths, ignore_errors=True) if paths else {}

    @staticmethod
    def _resolve_one_strip(
        session: SessionContext,
        eid: str,
        group_name: str,
        plan: TrackStagingPlan,
        *,
        envelopes: Mapping[str, StripPeakEnvelope],
        scope: str,
        base_params: StripSilenceParams,
        strip_ov: dict[str, Any] | None,
    ) -> StripSilenceResult | None:
        dec = resolve_cubase_track_strip(
            session, eid, group_name, scope=scope, base_params=base_params, strip_overrides=strip_ov
        )
        if not dec.enabled:
            return None
        pre_db = plan.trim_gain_db + plan.clip_gain_db
        env = envelopes.get(plan.filepath)
        try:
            return (
                compute_strip_regions_from_envelope(env, dec.params, gain_db=pre_db)
                if env is not None
                else compute_strip_regions_for_file(plan.filepath, dec.params, gain_db=pre_db)
            )
        except Exception as exc:
            log.warning("Strip Silence failed for %s; keeping whole clip: %s", plan.filepath, exc)
            return None

    def _resolve_leaf_records(
        self,
        session: SessionContext,
        opts: CubaseStageOptions,
        results: list[DawCommandResult],
        *,
        compute_strips: bool,
        used_names_lc: set[str],
    ) -> list[_CubaseLeafRecord]:
        s_state = session.daw_state.get(self.id, {})
        work = self._ordered_assignments(s_state.get("assignments") or {}, s_state.get("track_order") or {})
        folder_map = {f["id"]: f for f in s_state.get("folders", [])}
        manifest_map = {e.entry_id: e for e in session.transfer_manifest}
        out_map = {t.filename: t for t in session.output_tracks}
        can_leaf_trim = opts.insert_track_trim and opts.apply_trim_gain

        staged: list[tuple[str, str, dict[str, Any], Any, TrackContext, TrackStagingPlan]] = []
        for eid, fid in work:
            fdict, entry = folder_map.get(fid), manifest_map.get(eid)
            out_tc = out_map.get(entry.output_filename) if entry else None
            if not fdict or not entry or not out_tc:
                results.append(DawCommandResult(
                    DawCommand("add_track", eid, {"folder_id": fid}), False,
                    f"Folder, manifest entry, or output track not found: {fid} / {eid}",
                ))
                continue
            try:
                plan = resolve_cubase_track_staging(
                    session, out_tc,
                    gain_mode=opts.gain_mode,
                    apply_trim_gain=can_leaf_trim,
                    fader_ceiling_db=opts.fader_ceiling_db,
                )
            except ValueError as exc:
                results.append(DawCommandResult(DawCommand("add_track", eid, {"folder_id": fid}), False, str(exc)))
                continue
            staged.append((eid, fid, fdict, entry, out_tc, plan))

        envelopes = self._compute_strip_envelopes(session, staged) if compute_strips else {}
        scope, base_params, strip_ov = self._effective_strip_settings(session)
        records: list[_CubaseLeafRecord] = []
        for eid, fid, fdict, entry, out_tc, plan in staged:
            strip_res = self._resolve_one_strip(
                session, eid, entry.group or out_tc.group or "", plan,
                envelopes=envelopes, scope=scope, base_params=base_params, strip_ov=strip_ov,
            ) if compute_strips else None
            raw_name = (entry.daw_track_name or "").strip() or (out_tc.filename or "").strip() or "Track"
            tname = _dedup_name(_strip_known_audio_ext(raw_name), used_names_lc)
            color = self._resolve_group_color(entry.group, session) if opts.apply_track_colors else None
            records.append(_CubaseLeafRecord(
                entry_id=eid, folder_id=fid, folder_name=str(fdict.get("name", "")),
                folder_dict=fdict, track_name=tname, entry=entry, out_tc=out_tc,
                plan=plan, strip_res=strip_res, color_hex=color,
            ))
        return records

    @staticmethod
    def _record_audio_formats(records: list[_CubaseLeafRecord]) -> tuple[list[int], list[tuple[int, bool]]]:
        rates: list[int] = []
        formats: list[tuple[int, bool]] = []
        for rec in records:
            sr = 0
            fmt: tuple[int, bool] | None = None
            if rec.plan.filepath and os.path.isfile(rec.plan.filepath):
                try:
                    info = sf.info(rec.plan.filepath)
                    sr = int(info.samplerate)
                    fmt = _SUBTYPE_TO_FMT.get(str(info.subtype).upper())
                except Exception:
                    sr = 0
            if sr <= 0 and rec.out_tc.samplerate:
                sr = int(rec.out_tc.samplerate)
            if fmt is None and rec.out_tc.subtype:
                fmt = _SUBTYPE_TO_FMT.get(rec.out_tc.subtype.strip().upper())
            if fmt is None and rec.out_tc.bitdepth:
                fmt = _BITDEPTH_TEXT_TO_FMT.get(rec.out_tc.bitdepth.strip().lower())
            if sr > 0:
                rates.append(sr)
            if fmt is not None:
                formats.append(fmt)
        return rates, formats

    # ── Pure Offline Signal Flow Preview ───────────────────────────────

    def _build_blank_preview_map(
        self, records: list[_CubaseLeafRecord], opts: CubaseStageOptions
    ) -> CubaseMixerMap:
        tracks: list[MixerTrack] = []
        bus_by_folder: dict[str, str] = {}
        name_by_folder: dict[str, str] = {}
        used_bus_lc: set[str] = set(_RESERVED_BLANK_NAMES_CF)
        donor = cubase_pre_gain_trim_info(0.0)
        idx = 0
        for rec in records:
            if rec.folder_id not in bus_by_folder:
                bid = f"__cubase_blank_bus_{len(bus_by_folder) + 1}"
                safe_fname = _safe_blank_group_name(rec.folder_name, used_bus_lc)
                bus_by_folder[rec.folder_id] = bid
                name_by_folder[rec.folder_id] = safe_fname
                tracks.append(MixerTrack(
                    name=safe_fname, track_type="RoutingFolder", format="Stereo", index=idx,
                    input_bus=bid, input_is_bus=True, output_bus=CUBASE_MAIN_BUS_ID,
                    volume_db=0.0, slot_a_trim=donor if opts.apply_trim_gain else None,
                ))
                idx += 1
            fmt = "Stereo" if (rec.out_tc.channels and rec.out_tc.channels >= 2) else "Mono"
            out_bus = bus_by_folder[rec.folder_id] if opts.auto_route_folders else CUBASE_MAIN_BUS_ID
            tracks.append(MixerTrack(
                name=rec.track_name, track_type="Audio", format=fmt, index=idx,
                input_bus=None, input_is_bus=False, output_bus=out_bus,
                parent_folder=name_by_folder[rec.folder_id], volume_db=rec.plan.fader_db,
                pan_left=0.0 if fmt == "Mono" else None,
            ))
            idx += 1
        tracks.append(MixerTrack(
            name="Stereo Out", track_type="Master", format="Stereo", index=idx,
            input_bus=None, input_is_bus=False, output_bus=CUBASE_MAIN_BUS_ID, volume_db=0.0,
        ))
        rates, _fmts = self._record_audio_formats(records)
        eff_sr = resolve_target_cubase_samplerate(rates, template_sr=48000, has_existing_audio=False)
        dmap = {"Mono": donor, "Stereo": donor} if opts.apply_trim_gain else None
        policy = cubase_trim_policy(apply_trim_gain=opts.apply_trim_gain)
        return CubaseMixerMap(
            mixer=MixerSession(
                sample_rate=eff_sr,
                tracks=tuple(tracks),
                donor_trim_by_format=dmap,
                trim_policy=policy,
            ),
            pan_law_db=CUBASE_DEFAULT_PAN_LAW_DB,
        )

    def _prune_preview_tracks(
        self,
        tracks: list[MixerTrack],
        sess: CprSession,
        mmap: CubaseMixerMap,
        records: list[_CubaseLeafRecord],
        opts: CubaseStageOptions,
    ) -> list[MixerTrack]:
        snap = extract_cubase_snapshot_from_session(sess, self._template_path)
        assignments = {rec.entry_id: rec.folder_id for rec in records}
        topo = evaluate_template_topology(
            snap,
            assignments,
            cleanup_enabled=True,
            auto_route_enabled=opts.auto_route_folders,
            link_template_vcas=opts.link_template_vcas,
        )
        dropped_nids = {nid for nid, plan in topo.plans_by_id.items() if plan.fate in ("pruned_empty", "pruned_orphan")}
        if not dropped_nids:
            return tracks
        _specs, ch_idx_to_fid = _cpr_walk_folder_specs(sess)
        kept: list[MixerTrack] = []
        for mt in tracks:
            ch_idx = mmap.channel_index_by_name.get(mt.name)
            nid = ch_idx_to_fid.get(ch_idx, f"group:{ch_idx}") if ch_idx is not None else None
            if nid not in dropped_nids:
                kept.append(mt)
        return kept

    def _build_template_preview_map(
        self,
        sess: CprSession,
        records: list[_CubaseLeafRecord],
        opts: CubaseStageOptions,
    ) -> CubaseMixerMap:
        raw_sr = sess.settings.sample_rate or sess.info.sample_rate or 48000
        tpl_sr = int(round(float(raw_sr))) if float(raw_sr) > 0 else 48000
        rates, _fmts = self._record_audio_formats(records)
        eff_sr = resolve_target_cubase_samplerate(
            rates, template_sr=tpl_sr, has_existing_audio=cpr_has_existing_audio(sess)
        )
        mmap = cubase_to_mixer_session(sess, sample_rate=eff_sr, apply_trim_gain=opts.apply_trim_gain)
        vca_bindings = (
            discover_cubase_folder_vcas(sess, auto_route_folders=opts.auto_route_folders)
            if opts.link_template_vcas
            else {}
        )
        vca_chain = _compute_cubase_vca_chain_state(sess) if vca_bindings else {}
        tracks = list(mmap.mixer.tracks)
        if opts.remove_empty_folders:
            tracks = self._prune_preview_tracks(tracks, sess, mmap, records, opts)
        idx = len(tracks)
        for rec in records:
            target_name = mmap.folder_id_to_track_name.get(rec.folder_id) if opts.auto_route_folders else None
            out_bus = mmap.bus_id_by_track_name.get(target_name) if target_name else CUBASE_MAIN_BUS_ID
            vca_bind = vca_bindings.get(rec.folder_id)
            vca_off, vca_mut = (
                cubase_vca_effective_state(sess, vca_bind.vca_channel_index, vca_chain_state=vca_chain)
                if vca_bind is not None
                else (0.0, False)
            )
            fmt = "Stereo" if (rec.out_tc.channels and rec.out_tc.channels >= 2) else "Mono"
            tracks.append(MixerTrack(
                name=rec.track_name, track_type="Audio", format=fmt, index=idx,
                input_bus=None, input_is_bus=False, output_bus=out_bus or CUBASE_MAIN_BUS_ID,
                parent_folder=rec.folder_name, volume_db=rec.plan.fader_db,
                is_muted=vca_mut, vca_offset_db=vca_off,
                pan_left=0.0 if fmt == "Mono" else None,
            ))
            idx += 1
        return replace(mmap, mixer=replace(mmap.mixer, sample_rate=eff_sr, tracks=tuple(tracks)))

    def preview_signal_flow(
        self,
        session: SessionContext,
        *,
        progress_cb: Callable[[int, int, str], None] | None = None,
        cancel_cb: Callable[[], bool] | None = None,
    ) -> SignalFlowGraph | None:
        """Compute offline Signal Flow DAG preview without writing to disk."""
        s_state = session.daw_state.get(self.id, {})
        if not s_state.get("assignments"):
            return None
        opts = self._stage_options_from_session(session)
        used_names: set[str] = {"stereo out", "main", "master"}
        tpl_sess: CprSession | None = None
        if self._is_blank_project:
            sanitized_used = set(_RESERVED_BLANK_NAMES_CF)
            for f in s_state.get("folders", []):
                if isinstance(f, Mapping) and str(f.get("name", "")).strip():
                    raw_nm = str(f["name"]).strip()
                    used_names.add(raw_nm.lower())
                    used_names.add(_safe_blank_group_name(raw_nm, sanitized_used).lower())
        else:
            tpl_sess = CprSession.open(self._template_path, allow_legacy=False)
            used_names |= {t.name.strip().lower() for t in tpl_sess.tracks if t.name}
            used_names |= {c.name.strip().lower() for c in tpl_sess.channels if c.name}
        scratch: list[DawCommandResult] = []
        records = self._resolve_leaf_records(session, opts, scratch, compute_strips=False, used_names_lc=used_names)
        if not records:
            return None
        mmap = (
            self._build_blank_preview_map(records, opts)
            if tpl_sess is None
            else self._build_template_preview_map(tpl_sess, records, opts)
        )
        leaf_entries = {r.track_name.lower(): (r.plan.filepath, r.plan) for r in records}
        leaf_gains = {
            r.track_name.lower(): (r.plan.clip_gain_db, r.plan.fader_db, r.plan.baked_gain_db, r.plan.trim_gain_db)
            for r in records
        }
        leaf_tracks = {r.track_name: r.out_tc for r in records}
        return run_cubase_signal_flow(
            mmap, session, leaf_entries, leaf_gains, opts,
            leaf_tracks=leaf_tracks, progress_cb=progress_cb, cancel_cb=cancel_cb,
        )

    # ── Project Building, Template Patching & Bus Convergence ──────────

    @staticmethod
    def _stage_leaf_events(
        rec: _CubaseLeafRecord,
        media: _CubaseMediaContext,
    ) -> tuple[tuple[OfflineAudioEventSpec, ...], int]:
        if rec.strip_res is not None and not rec.strip_res.regions:
            return (), (2 if (rec.out_tc.channels and rec.out_tc.channels >= 2) else 1)
        staged = stage_cubase_wav(
            Path(rec.plan.filepath),
            media.staged_audio_dir,
            media.final_audio_dir,
            target_sr=media.project_sr,
            target_bit_depth=media.project_bd,
            target_is_float=media.project_is_float,
            used_names_lc=media.used_names_lc,
            staged_by_src=media.staged_by_src,
        )
        if staged.clipped_peak > 1.0:
            media.clip_warnings.append((rec.track_name, staged.clipped_peak))
        events = build_cubase_event_specs(
            rec.track_name, staged, clip_gain_db=rec.plan.clip_gain_db, strip_res=rec.strip_res
        )
        return events, staged.channels

    @staticmethod
    def _leaf_pre_gain_db(rec: _CubaseLeafRecord, opts: CubaseStageOptions) -> float:
        if not opts.insert_track_trim:
            return 0.0
        return clamp_cubase_pre_gain_db(rec.plan.trim_gain_db) if opts.apply_trim_gain else 0.0

    @staticmethod
    def _bind_placed_channel_indices(
        cpr_bytes: bytes,
        placed: list[_PlacedCubaseTrack],
        existing_bus_uids: set[int],
        existing_id_strings: set[str],
    ) -> tuple[list[_PlacedCubaseTrack], CprSession]:
        sess = CprSession.from_bytes(cpr_bytes, allow_legacy=False)
        new_audio = [
            ch for ch in sess.channels
            if ch.channel_type == "audio"
            and (ch.bus_uid is None or ch.bus_uid not in existing_bus_uids)
            and (not ch.id_string or ch.id_string not in existing_id_strings)
        ]
        by_name: dict[str, deque[int]] = {}
        for ch in new_audio:
            key = (ch.name or "").strip().lower()
            if key:
                by_name.setdefault(key, deque()).append(ch.index)
        track_idx_by_ch = {
            trk.channel_index: t_idx
            for t_idx, trk in enumerate(sess.tracks)
            if trk.track_type == "audio" and trk.channel_index is not None
        }
        out: list[_PlacedCubaseTrack] = []
        for item in placed:
            cands = by_name.get(item.rec.track_name.strip().lower())
            idx = cands.popleft() if cands else None
            t_idx = track_idx_by_ch.get(idx) if idx is not None else None
            out.append(replace(item, channel_index=idx, track_index=t_idx))
        return out, sess

    @staticmethod
    def _copy_existing_template_audio(
        tpl_sess: CprSession,
        template_path: str,
        media: _CubaseMediaContext,
    ) -> None:
        """Reserve existing pool filenames and copy sibling template ``Audio/`` files into staged ``Audio/``."""
        tpl_dir = Path(template_path).parent if template_path else None
        for clip in tpl_sess.pool_clips:
            if not clip.filename:
                continue
            fname = Path(clip.filename).name
            media.used_names_lc.add(fname.lower())
            if tpl_dir is None:
                continue
            cand = tpl_dir / "Audio" / fname
            if not cand.is_file() and clip.directory:
                alt = Path(clip.directory) / fname
                if alt.is_file():
                    cand = alt
            if cand.is_file():
                media.staged_audio_dir.mkdir(parents=True, exist_ok=True)
                dst = media.staged_audio_dir / fname
                if not dst.exists():
                    shutil.copy2(cand, dst)

    def _build_blank_palette(
        self,
        grouped: list[tuple[str, str, str, list[_CubaseLeafRecord]]],
        session: SessionContext,
        apply_colors: bool,
    ) -> tuple[tuple[tuple[str, int], ...], dict[str, int]]:
        entries: list[tuple[str, int]] = []
        group_color_idx: dict[str, int] = {}
        if apply_colors:
            for fid, gname, orig_grp, _grecs in grouped:
                chex = self._resolve_group_color(orig_grp, session)
                argb = rgb_hex_to_argb_u32(chex) if chex else None
                if argb is not None:
                    group_color_idx[fid] = len(entries)
                    entries.append((gname, argb))
        for cname, cargb in DEFAULT_CUBASE_PALETTE:
            if len(entries) >= 16:
                break
            entries.append((cname, cargb))
        return tuple(entries), group_color_idx

    def _build_blank_cpr_bytes(
        self,
        session: SessionContext,
        records: list[_CubaseLeafRecord],
        opts: CubaseStageOptions,
        media: _CubaseMediaContext,
        *,
        final_cpr_path: Path,
        progress: StageProgress | None = None,
    ) -> tuple[bytes, list[_PlacedCubaseTrack], CprSession]:
        grouped: list[tuple[str, str, str, list[_CubaseLeafRecord]]] = []
        g_index: dict[str, int] = {}
        used_bus_lc: set[str] = set(_RESERVED_BLANK_NAMES_CF)
        for rec in records:
            gi = g_index.get(rec.folder_id)
            if gi is None:
                safe_gname = _safe_blank_group_name(rec.folder_name, used_bus_lc)
                orig_grp = str(rec.folder_dict.get("group_name") or rec.folder_name)
                g_index[rec.folder_id] = len(grouped)
                grouped.append((rec.folder_id, safe_gname, orig_grp, [rec]))
            else:
                grouped[gi][3].append(rec)

        palette, color_by_fid = self._build_blank_palette(grouped, session, opts.apply_track_colors)
        folder_reqs: list[OfflineFolderRequest] = []
        group_reqs: list[OfflineGroupChannelRequest] = []
        track_reqs: list[OfflineAudioTrackRequest] = []
        placed: list[_PlacedCubaseTrack] = []
        total_rec = max(1, len(records))
        staged_idx = 0
        for fid, gname, _orig_grp, grecs in grouped:
            cidx = color_by_fid.get(fid)
            folder_reqs.append(OfflineFolderRequest(name=gname, color_index=cidx, expanded=True))
            group_reqs.append(OfflineGroupChannelRequest(
                name=gname, channels=2, folder=gname, link_to_folder=True,
                output_bus="Stereo Out", color_index=cidx,
            ))
            for rec in grecs:
                if progress is not None:
                    progress.step(0.15, 0.52, staged_idx, total_rec, f"Staging audio ({staged_idx + 1}/{total_rec}): {rec.track_name}\u2026")
                events, ch_cnt = self._stage_leaf_events(rec, media)
                staged_idx += 1
                track_reqs.append(OfflineAudioTrackRequest(
                    name=rec.track_name,
                    channels=ch_cnt,
                    folder=gname,
                    output_bus=gname if opts.auto_route_folders else "Stereo Out",
                    volume_db=clamp_cubase_fader_db(rec.plan.fader_db, ceiling_db=opts.fader_ceiling_db),
                    pre_gain_db=self._leaf_pre_gain_db(rec, opts),
                    color_index=cidx,
                    events=events,
                ))
                placed.append(_PlacedCubaseTrack(rec=rec, clips_created=len(events)))

        if progress is not None:
            progress.emit(0.55, f"Building blank Cubase / Nuendo project ({len(track_reqs)} tracks)\u2026")
        req = OfflineCprWriteRequest(
            sample_rate=float(media.project_sr),
            bit_depth=media.project_bd,
            is_float=media.project_is_float,
            bpm=120.0,
            pan_law_code=6,
            project_name=final_cpr_path.name,
            project_dir=str(canonical_project_path(final_cpr_path.parent)),
            audio_dir=canonical_project_path(final_cpr_path.parent, "Audio"),
            copy_audio_files=False,
            colors=palette,
            folders=tuple(folder_reqs),
            group_channels=tuple(group_reqs),
            tracks=tuple(track_reqs),
            initial_view=None,
            deselect_tracks=True,
        )
        cpr_bytes, _res = build_offline_cpr_bytes(req)
        if progress is not None:
            progress.emit(0.65, "Indexing mixer channels\u2026")
        bound, sess = self._bind_placed_channel_indices(cpr_bytes, placed, set(), set())
        return cpr_bytes, bound, sess

    @staticmethod
    def _maybe_patch_template_settings(
        tpl_sess: CprSession,
        base_bytes: bytes,
        media: _CubaseMediaContext,
        final_cpr_path: Path,
        results: list[DawCommandResult],
    ) -> bytes:
        raw_sr = tpl_sess.settings.sample_rate or tpl_sess.info.sample_rate or 48000
        tpl_sr = int(round(float(raw_sr))) if float(raw_sr) > 0 else 48000
        tpl_flt = is_cubase_float_sample_format(tpl_sess.settings.sample_format)
        tpl_bd = int(tpl_sess.settings.bit_depth) if (tpl_sess.settings.bit_depth and tpl_sess.settings.bit_depth > 0) else (32 if tpl_flt else 24)
        sr_changed = media.project_sr != tpl_sr
        tpl_fmt_lc = (tpl_sess.settings.sample_format or "").strip().lower()
        tpl_rec_lc = (tpl_sess.settings.record_file_type or "").strip().lower()
        bd_changed = (
            (not tpl_flt)
            and (not media.project_is_float)
            and (media.project_bd != tpl_bd)
            and (tpl_fmt_lc in ("int16", "int24", "int32"))
            and (not tpl_rec_lc or "wave" in tpl_rec_lc or tpl_rec_lc == "wav")
        )
        if not (sr_changed or bd_changed):
            return base_bytes
        patched = True
        try:
            base_bytes = patch_session_settings(
                base_bytes,
                sample_rate=float(media.project_sr) if sr_changed else None,
                bit_depth=media.project_bd if bd_changed else None,
            )
        except CprValidationError:
            if not sr_changed:
                log.debug("Skipping Cubase bit-depth patch (template record format does not support in-place bit-depth patching)")
                patched = False
            else:
                base_bytes = patch_session_settings(base_bytes, sample_rate=float(media.project_sr), bit_depth=None)
        if patched:
            results.append(DawCommandResult(
                DawCommand("set_project_samplerate", final_cpr_path.name, {
                    "from_sr": tpl_sr, "to_sr": media.project_sr,
                    "bit_depth": media.project_bd, "is_float": media.project_is_float,
                }),
                True,
            ))
        return base_bytes

    @staticmethod
    def _prune_template_orphans(
        cpr_bytes: bytes,
        results: list[DawCommandResult],
        *,
        progress: StageProgress | None = None,
    ) -> bytes:
        """Prune empty template folders, orphaned downstream Group buses, and unused VCAs."""
        if progress is not None:
            progress.emit(0.61, "Pruning empty folders, unused buses, and VCAs\u2026")
        prune_res = prune_empty_folders(
            cpr_bytes,
            prune_unused_buses=True,
            prune_unused_vcas=True,
            preserve_fx_folders=True,
        )
        if prune_res.total_removed > 0:
            results.append(DawCommandResult(
                DawCommand("prune_empty_folders", "template", {
                    "folders_pruned": len(prune_res.folders_removed),
                    "buses_pruned": len(prune_res.buses_removed),
                    "vcas_pruned": len(prune_res.vcas_removed),
                    "link_groups_pruned": len(prune_res.link_groups_removed),
                    "total_pruned": prune_res.total_removed,
                }),
                True,
            ))
        return prune_res.output_bytes

    @staticmethod
    def _record_vca_link_commands(
        vca_members: Mapping[tuple[str, str, str], list[str]],
        results: list[DawCommandResult],
    ) -> None:
        for (folder_name, vca_name, vca_group), members in vca_members.items():
            results.append(DawCommandResult(
                DawCommand("link_vca", vca_name, {"folder": folder_name, "vca_group": vca_group, "members": members}),
                True,
            ))

    def _build_template_track_requests(
        self,
        tpl_sess: CprSession,
        records: list[_CubaseLeafRecord],
        opts: CubaseStageOptions,
        media: _CubaseMediaContext,
        results: list[DawCommandResult],
        progress: StageProgress | None = None,
    ) -> tuple[list[OfflineAudioTrackRequest], list[_PlacedCubaseTrack]]:
        vca_bindings: dict[str, CubaseFolderVcaBinding] = (
            discover_cubase_folder_vcas(tpl_sess, auto_route_folders=opts.auto_route_folders)
            if opts.link_template_vcas
            else {}
        )
        track_reqs: list[OfflineAudioTrackRequest] = []
        placed: list[_PlacedCubaseTrack] = []
        vca_members: dict[tuple[str, str, str], list[str]] = {}
        total_rec = max(1, len(records))
        for idx, rec in enumerate(records):
            if progress is not None:
                progress.step(0.15, 0.52, idx, total_rec, f"Staging audio ({idx + 1}/{total_rec}): {rec.track_name}\u2026")
            events, ch_cnt = self._stage_leaf_events(rec, media)
            is_folder = rec.folder_id.startswith("folder:")
            folder_sel = str(rec.folder_dict.get("folder_selector") or "").strip() if is_folder else None
            bus_uid = rec.folder_dict.get("bus_uid")
            out_bus: str | int | None = None
            if opts.auto_route_folders:
                if isinstance(bus_uid, int) and not isinstance(bus_uid, bool) and bus_uid > 0:
                    out_bus = bus_uid
                else:
                    bname = str(rec.folder_dict.get("bus_name") or "").strip()
                    if bname:
                        out_bus = bname
            cidx = (
                nearest_cubase_color_index(rec.color_hex, tpl_sess.color_palette)
                if opts.apply_track_colors
                else None
            )
            vca_bind = vca_bindings.get(rec.folder_id)
            track_reqs.append(OfflineAudioTrackRequest(
                name=rec.track_name,
                channels=ch_cnt,
                folder=folder_sel or None,
                output_bus=out_bus,
                volume_db=clamp_cubase_fader_db(rec.plan.fader_db, ceiling_db=opts.fader_ceiling_db),
                pre_gain_db=self._leaf_pre_gain_db(rec, opts),
                color_index=cidx,
                vca_group=vca_bind.vca_group if vca_bind is not None else None,
                events=events,
            ))
            if vca_bind is not None:
                vca_members.setdefault((rec.folder_name, vca_bind.vca_name, vca_bind.vca_group), []).append(rec.track_name)
            placed.append(_PlacedCubaseTrack(rec=rec, clips_created=len(events)))
        self._record_vca_link_commands(vca_members, results)
        return track_reqs, placed

    def _patch_template_cpr_bytes(
        self,
        tpl_sess: CprSession,
        records: list[_CubaseLeafRecord],
        opts: CubaseStageOptions,
        media: _CubaseMediaContext,
        *,
        final_cpr_path: Path,
        results: list[DawCommandResult],
        progress: StageProgress | None = None,
    ) -> tuple[bytes, list[_PlacedCubaseTrack], CprSession]:
        existing_bus_uids = {ch.bus_uid for ch in tpl_sess.channels if ch.bus_uid is not None}
        existing_id_strings = {ch.id_string for ch in tpl_sess.channels if ch.id_string}
        base_bytes = self._maybe_patch_template_settings(
            tpl_sess, Path(self._template_path).read_bytes(), media, final_cpr_path, results
        )
        self._copy_existing_template_audio(tpl_sess, self._template_path, media)
        track_reqs, placed = self._build_template_track_requests(
            tpl_sess, records, opts, media, results, progress=progress,
        )
        if progress is not None:
            progress.emit(0.55, f"Injecting {len(track_reqs)} tracks into Cubase / Nuendo project\u2026")
        req = OfflineCprWriteRequest(
            template_bytes=base_bytes,
            project_name=final_cpr_path.name,
            project_dir=str(canonical_project_path(final_cpr_path.parent)),
            audio_dir=canonical_project_path(final_cpr_path.parent, "Audio"),
            copy_audio_files=False,
            tracks=tuple(track_reqs),
            initial_view=None,
            deselect_tracks=True,
            folder_insert_position="before_vca",
        )
        cpr_bytes, _res = build_offline_cpr_bytes(req)
        if opts.remove_empty_folders:
            cpr_bytes = self._prune_template_orphans(cpr_bytes, results, progress=progress)
        if progress is not None:
            progress.emit(0.65, "Indexing mixer channels\u2026")
        bound, sess = self._bind_placed_channel_indices(cpr_bytes, placed, existing_bus_uids, existing_id_strings)
        return cpr_bytes, bound, sess

    @staticmethod
    def _collect_leaf_updates(
        placed: list[_PlacedCubaseTrack],
        placed_mname: Mapping[str, str],
        channel_index_by_name: Mapping[str, int],
        graph: SignalFlowGraph,
        opts: CubaseStageOptions,
    ) -> tuple[dict[int, float], dict[int, float], list[tuple[str, int | None, int, float]], dict[str, float]]:
        faders: dict[int, float] = {}
        trims: dict[int, float] = {}
        ev_gains: list[tuple[str, int | None, int, float]] = []
        final_faders: dict[str, float] = {}
        is_v13 = graph.solver_mode == "v13"
        allow_conv = opts.gain_mode in (GAIN_MODE_TRIM_AND_FADER, GAIN_MODE_CLIP_AND_FADER)
        for item in placed:
            rec = item.rec
            mname = placed_mname.get(rec.entry_id, rec.track_name)
            node = graph.nodes.get(mname)
            ch_idx = item.channel_index if item.channel_index is not None else channel_index_by_name.get(mname)
            eps = 1e-4 if (is_v13 and allow_conv and abs(rec.plan.baked_gain_db) < 1e-9) else 0.05
            if node is not None and is_v13 and allow_conv:
                if opts.insert_track_trim and opts.apply_trim_gain and ch_idx is not None and abs(node.leaf_trim_db - rec.plan.trim_gain_db) >= eps:
                    trims[ch_idx] = node.leaf_trim_db
                elif (not opts.insert_track_trim) and abs(rec.plan.baked_gain_db) < 1e-9 and abs(node.clip_gain_db - rec.plan.clip_gain_db) >= eps and item.clips_created > 0:
                    ev_gains.append((rec.track_name, item.track_index, item.clips_created, node.clip_gain_db))
            if node is not None and abs(node.recommended_fader_db - rec.plan.fader_db) >= eps:
                if ch_idx is not None:
                    faders[ch_idx] = node.recommended_fader_db
                final_faders[rec.entry_id] = node.recommended_fader_db
            else:
                final_faders[rec.entry_id] = rec.plan.fader_db
        return faders, trims, ev_gains, final_faders

    def _apply_bus_staging_and_convergence(
        self,
        cpr_bytes: bytes,
        session: SessionContext,
        placed: list[_PlacedCubaseTrack],
        opts: CubaseStageOptions,
        results: list[DawCommandResult],
        *,
        project_sr: int,
        pre_parsed_sess: CprSession | None = None,
        progress: StageProgress | None = None,
    ) -> tuple[bytes, SignalFlowGraph, dict[str, float]]:
        sess = pre_parsed_sess if pre_parsed_sess is not None else CprSession.from_bytes(cpr_bytes, allow_legacy=False)
        mmap = cubase_to_mixer_session(sess, sample_rate=project_sr, apply_trim_gain=opts.apply_trim_gain)
        leaf_entries: dict[str, tuple[str, TrackStagingPlan]] = {}
        leaf_gains: dict[str, tuple[float, float, float, float]] = {}
        leaf_tracks: dict[str, TrackContext] = {}
        placed_mname: dict[str, str] = {}
        for item in placed:
            mname = (
                mmap.channel_name_by_index.get(item.channel_index) if item.channel_index is not None else None
            ) or item.rec.track_name
            placed_mname[item.rec.entry_id] = mname
            if item.clips_created <= 0:
                continue
            key = mname.lower()
            leaf_entries[key] = (item.rec.plan.filepath, item.rec.plan)
            leaf_gains[key] = (
                item.rec.plan.clip_gain_db, item.rec.plan.fader_db,
                item.rec.plan.baked_gain_db, item.rec.plan.trim_gain_db,
            )
            leaf_tracks[mname] = item.rec.out_tc
        sf_cb = progress.sub_callback(0.68, 0.88, prefix="Computing Signal Flow: ") if progress is not None else None
        graph = run_cubase_signal_flow(
            mmap, session, leaf_entries, leaf_gains, opts,
            leaf_tracks=leaf_tracks, strict_slot_a=True, progress_cb=sf_cb,
        )
        leaf_fader_updates, leaf_trim_updates, leaf_event_gains, final_faders = self._collect_leaf_updates(
            placed, placed_mname, mmap.channel_index_by_name, graph, opts,
        )
        if progress is not None:
            progress.emit(0.89, "Applying bus Pre-Gain and fader staging\u2026")
        current_channels = {ch.index: (ch.pre_gain_db, ch.volume_db) for ch in sess.channels}
        updated, trim_log, fader_log = apply_cubase_bus_and_leaf_staging(
            cpr_bytes,
            channel_index_by_name=mmap.channel_index_by_name,
            raw_name_by_index=mmap.raw_channel_name_by_index,
            recommended_trims=graph.recommended_slot_a_trims(),
            recommended_faders=graph.recommended_bus_faders(),
            leaf_fader_updates=leaf_fader_updates,
            leaf_trim_updates=leaf_trim_updates,
            leaf_event_gains=leaf_event_gains,
            apply_trim_gain=opts.apply_trim_gain,
            fader_ceiling_db=opts.fader_ceiling_db,
            current_channels=current_channels,
        )
        for bname, trim_db, applied, plug_lbl in trim_log:
            results.append(DawCommandResult(
                DawCommand("set_slot_a_trim", bname, {
                    "plugin": plug_lbl, "trim_db": round(trim_db, 2),
                    "gain_applied": applied, "scope": "bus",
                }),
                applied,
                "" if applied else f"Could not apply {plug_lbl} on bus '{bname}'.",
            ))
        for bname, fdb in fader_log:
            results.append(DawCommandResult(DawCommand("set_fader", bname, {"fader_db": fdb}), True))
        return updated, graph, final_faders

    # ── Transfer Execution (Atomic <Project>/<Project>.cpr + Audio/) ───

    def _normalize_output_cpr_path(self, session: SessionContext, output_path: str) -> Path:
        dest_cpr = Path(output_path)
        if dest_cpr.suffix.lower() != ".cpr":
            stem = self._safe_project_stem(session)
            dest_cpr = dest_cpr / stem / f"{stem}.cpr"
        return dest_cpr

    def validate_output_destination(
        self,
        session: SessionContext,
        output_path: str,
        *,
        replace_existing: bool = True,
    ) -> str | None:
        if not (output_path or "").strip():
            return None
        dest_cpr = self._normalize_output_cpr_path(session, output_path)
        return validate_project_destination(DestinationCheckSpec(
            output_path=dest_cpr,
            project_root=dest_cpr.parent,
            output_kind="folder",
            daw_label="Cubase / Nuendo",
            template_path=self._template_path,
            is_blank_project=self._is_blank_project,
            replace_existing=replace_existing,
            session=session,
        ))

    def transfer(
        self,
        session: SessionContext,
        output_path: str,
        progress_cb: Callable[[int, int, str], None] | None = None,
        close_when_done: bool = True,
    ) -> list[DawCommandResult]:
        del close_when_done
        if not session.daw_state.get(self.id, {}).get("assignments"):
            return []
        dest_cpr = self._normalize_output_cpr_path(session, output_path)
        replace_existing = not session.config.get("_batch_transfer", False)
        err_msg = self.validate_output_destination(session, str(dest_cpr), replace_existing=replace_existing)
        if err_msg:
            return [DawCommandResult(DawCommand("save_project", str(dest_cpr), {}), False, err_msg)]
        opts = self._stage_options_from_session(session)
        results: list[DawCommandResult] = []
        progress = StageProgress(progress_cb)
        progress.emit(0.01, "Building Cubase / Nuendo project\u2026")
        dest_dir = dest_cpr.parent
        tmp_root: Path | None = None
        try:
            dest_dir.parent.mkdir(parents=True, exist_ok=True)
            tmp_root = Path(tempfile.mkdtemp(prefix=f".{dest_dir.name}.sp_stage_", dir=str(dest_dir.parent)))
            graph, placed, final_faders, clip_warnings = self._execute_staged_transfer(
                session, opts, dest_cpr, tmp_root, results,
                replace_existing=replace_existing, progress=progress,
            )
            if not placed:
                session.daw_command_log.extend(results)
                return results
            if graph is not None:
                sf_dict = graph.to_dict()
                from .export_readback import attach_export_readback_to_signal_flow

                attach_export_readback_to_signal_flow(
                    "cubase", str(dest_cpr), sf_dict, leaf_uses_trim=(opts.insert_track_trim and opts.apply_trim_gain),
                )
                session.daw_state.setdefault(self.id, {})["signal_flow"] = sf_dict
            self._append_transfer_results(results, placed, final_faders, clip_warnings, str(dest_cpr), graph=graph, opts=opts)
            progress.emit(1.0, f"Saved {dest_cpr.name}")
        except Exception as exc:
            for r in results:
                if r.success:
                    r.success = False
                    r.error = "Track could not be published because Cubase / Nuendo project save failed."
            results.append(DawCommandResult(DawCommand("save_project", str(dest_cpr), {}), False, f"Failed to save: {exc}"))
        finally:
            if tmp_root is not None:
                cleanup_dir_safe(tmp_root)
        session.daw_command_log.extend(results)
        return results

    def _execute_staged_transfer(
        self,
        session: SessionContext,
        opts: CubaseStageOptions,
        dest_cpr: Path,
        tmp_root: Path,
        results: list[DawCommandResult],
        *,
        replace_existing: bool,
        progress: StageProgress | None = None,
    ) -> tuple[SignalFlowGraph | None, list[_PlacedCubaseTrack], dict[str, float], list[tuple[str, float]]]:
        if progress is not None:
            progress.emit(0.03, "Preparing blank Cubase / Nuendo project\u2026" if self._is_blank_project else "Loading Cubase / Nuendo template\u2026")
        tpl_sess = None if self._is_blank_project else CprSession.open(self._template_path, allow_legacy=False)
        used_names: set[str] = {"stereo out", "main", "master"}
        if tpl_sess is not None:
            used_names |= {t.name.strip().lower() for t in tpl_sess.tracks if t.name}
            used_names |= {c.name.strip().lower() for c in tpl_sess.channels if c.name}
        else:
            sanitized_used = set(_RESERVED_BLANK_NAMES_CF)
            for f in session.daw_state.get(self.id, {}).get("folders", []):
                if isinstance(f, Mapping) and str(f.get("name", "")).strip():
                    raw_nm = str(f["name"]).strip()
                    used_names.add(raw_nm.lower())
                    used_names.add(_safe_blank_group_name(raw_nm, sanitized_used).lower())
        if progress is not None:
            progress.emit(0.08, "Analyzing track layout and Strip Silence\u2026")
        records = self._resolve_leaf_records(session, opts, results, compute_strips=True, used_names_lc=used_names)
        if not records:
            return None, [], {}, []

        rates, formats = self._record_audio_formats(records)
        if tpl_sess is not None:
            raw_sr = tpl_sess.settings.sample_rate or tpl_sess.info.sample_rate or 48000
            tpl_sr = int(round(float(raw_sr))) if float(raw_sr) > 0 else 48000
            tpl_flt = is_cubase_float_sample_format(tpl_sess.settings.sample_format)
            tpl_bd = int(tpl_sess.settings.bit_depth) if (tpl_sess.settings.bit_depth and tpl_sess.settings.bit_depth > 0) else (32 if tpl_flt else 24)
            has_audio = cpr_has_existing_audio(tpl_sess)
        else:
            tpl_sr, tpl_bd, tpl_flt, has_audio = 48000, 24, False, False

        project_sr = resolve_target_cubase_samplerate(rates, template_sr=tpl_sr, has_existing_audio=has_audio)
        project_bd, project_flt = resolve_target_cubase_bit_depth(
            formats, template_bit_depth=tpl_bd, template_is_float=tpl_flt,
            has_existing_audio=has_audio, is_blank_project=tpl_sess is None,
        )
        staged_dir = tmp_root / dest_cpr.parent.name
        staged_dir.mkdir(parents=True, exist_ok=True)
        media = _CubaseMediaContext(
            staged_audio_dir=staged_dir / "Audio", final_audio_dir=dest_cpr.parent / "Audio",
            project_sr=project_sr, project_bd=project_bd, project_is_float=project_flt,
            used_names_lc=set(), staged_by_src={}, clip_warnings=[],
        )
        if tpl_sess is None:
            cpr_bytes, placed, built_sess = self._build_blank_cpr_bytes(
                session, records, opts, media, final_cpr_path=dest_cpr, progress=progress,
            )
        else:
            cpr_bytes, placed, built_sess = self._patch_template_cpr_bytes(
                tpl_sess, records, opts, media, final_cpr_path=dest_cpr, results=results, progress=progress,
            )

        cpr_bytes, graph, final_faders = self._apply_bus_staging_and_convergence(
            cpr_bytes, session, placed, opts, results,
            project_sr=project_sr, pre_parsed_sess=built_sess, progress=progress,
        )
        if progress is not None:
            progress.emit(0.94, "Validating Cubase / Nuendo project\u2026")
        final_bytes = finalize_cubase_cpr_bytes(cpr_bytes)
        if progress is not None:
            progress.emit(0.98, f"Saving {dest_cpr.name}\u2026")
        atomic_write_bytes(staged_dir / dest_cpr.name, final_bytes)
        commit_cubase_project_atomic(staged_dir, dest_cpr.parent, replace_existing=replace_existing)
        return graph, placed, final_faders, media.clip_warnings

    @staticmethod
    def _append_transfer_results(
        results: list[DawCommandResult],
        placed: list[_PlacedCubaseTrack],
        final_faders: Mapping[str, float],
        clip_warnings: list[tuple[str, float]],
        output_path: str,
        *,
        graph: SignalFlowGraph | None = None,
        opts: CubaseStageOptions | None = None,
    ) -> None:
        is_v13 = graph is not None and graph.solver_mode == "v13"
        uses_trim = bool(opts is not None and opts.insert_track_trim and opts.apply_trim_gain)
        for item in placed:
            rec = item.rec
            fader_out = final_faders.get(rec.entry_id, rec.plan.fader_db)
            results.append(DawCommandResult(
                DawCommand("add_track", rec.entry_id, {"folder": rec.folder_name, "fader_db": fader_out}),
                True,
            ))
            nd = graph.nodes.get(rec.track_name) if (is_v13 and graph is not None) else None
            cg_val = (
                nd.clip_gain_db
                if (nd is not None and not uses_trim and abs(rec.plan.baked_gain_db) < 1e-9)
                else rec.plan.clip_gain_db
            )
            if abs(cg_val) >= 0.05:
                results.append(DawCommandResult(
                    DawCommand("set_clip_gain", rec.track_name, {"clip_gain_db": round(cg_val, 2)}),
                    True,
                ))
            if rec.strip_res is not None:
                results.append(DawCommandResult(
                    DawCommand("strip_silence", rec.track_name, {
                        "clips": item.clips_created,
                        "stripped_pct": round(rec.strip_res.stripped_ratio * 100.0, 1),
                        "kept_whole_fallback": bool(rec.strip_res.kept_whole_fallback),
                    }),
                    True,
                ))
        for track_name, peak in clip_warnings:
            peak_db = round(20.0 * math.log10(max(1e-12, peak)), 2)
            results.append(DawCommandResult(
                DawCommand("stage_audio_warning", track_name, {"clipped_peak_dbfs": peak_db, "reason": "pcm24_clip"}),
                True,
                f"Staged fixed-point WAV for '{track_name}' exceeded 0 dBFS ({peak_db:+.2f} dBFS) and was clipped to full scale.",
            ))
        results.append(DawCommandResult(DawCommand("save_project", output_path, {}), True))

    def sync(self, session: SessionContext) -> list[DawCommandResult]:
        del session
        return []

    def execute_commands(
        self, session: SessionContext, commands: list[DawCommand]
    ) -> list[DawCommandResult]:
        del session, commands
        return []
