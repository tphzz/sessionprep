"""Offline Ardour 7 / 8 / 9 (``.ardour`` / ``.template``) DAW processor for Mix Templates and Blank Projects."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
import logging
import math
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any
import uuid
from xml.etree import ElementTree as ET

from ..daw_processor import DawProcessor, StageProgress
from ..models import ArdourDawState, DawCommand, DawCommandResult, ParamSpec, SessionContext, TrackContext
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
from .ardour_audit import (
    ARDOUR_DEFAULT_FADER_CEILING_DB,
    ARDOUR_DEFAULT_PAN_LAW_DB,
    ARDOUR_FADER_MAX_DB,
    ArdourTemplateAudit,
    ardour_has_existing_audio,
    audit_ardour_template,
    resolve_target_ardour_bit_depth,
    resolve_target_ardour_samplerate,
)
from .ardour_signal_flow import (
    ARDOUR_MAIN_BUS_ID,
    ArdourMixerMap,
    ArdourStageOptions,
    ardour_bus_chain_vca_numbers,
    ardour_config_params,
    ardour_input_trim_info,
    ardour_strip_silence_config_params,
    ardour_to_mixer_session,
    ardour_trim_policy,
    collect_ardour_assignable_folders,
    compute_ardour_vca_chain_state,
    normalize_ardour_gain_mode,
    resolve_ardour_track_staging,
    resolve_ardour_track_strip,
    run_ardour_signal_flow,
)
from .ardour_writer import (
    ArdourTrackSpec,
    StagedArdourWav,
    add_ardour_audio_track,
    add_ardour_bus_and_group,
    apply_ardour_bus_and_leaf_staging,
    atomic_write_bytes,
    clamp_ardour_fader_db,
    clamp_ardour_trim_db,
    cleanup_dir_safe,
    commit_ardour_project_atomic,
    detach_unslaved_route_group_vcas,
    ensure_ardour_session_dirs,
    finalize_ardour_xml_bytes,
    normalize_ardour_strip_order,
    prune_ardour_template_orphans,
    stage_ardour_wav,
    update_ardour_session_range,
)
from .ardour_xml import (
    ArdourIdAllocator,
    ArdourSession,
    build_blank_ardour_xml,
    legalize_ardour_dir_name,
    parse_ardour_file,
    parse_ardour_xml,
    update_ardour_sample_format,
)
from .daw_topology_extractors import extract_ardour_snapshot_from_session
from .project_io import DestinationCheckSpec, validate_project_destination
from .template_topology import evaluate_template_topology

log = logging.getLogger(__name__)

BLANK_ARDOUR_INSTANCE_ID = "ardour_blank"
BLANK_ARDOUR_DISPLAY_NAME = "Blank Ardour Project"
_BLANK_FOLDER_PREFIX = "__ardour_blank_folder__:"
_AUDIO_EXTS = frozenset({".wav", ".wave", ".aif", ".aiff", ".flac", ".mp3", ".m4a", ".ogg", ".caf"})
_BITDEPTH_TEXT_TO_FMT: dict[str, tuple[int, bool]] = {
    "16-bit": (16, False),
    "24-bit": (24, False),
    "32-bit": (32, True),
    "32-bit float": (32, True),
    "64-bit": (32, True),
    "64-bit float": (32, True),
}
_SUBTYPE_TO_FMT: dict[str, tuple[int, bool]] = {
    "PCM_16": (16, False),
    "PCM_24": (24, False),
    "PCM_32": (32, True),
    "FLOAT": (32, True),
    "DOUBLE": (32, True),
}
_RESERVED_BLANK_NAMES_CF: frozenset[str] = frozenset({"master", "monitor", "auditioner", "foldback", "click"})


@dataclass(frozen=True)
class _ArdourLeafRecord:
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
class _PlacedArdourTrack:
    rec: _ArdourLeafRecord
    route_id: str
    clips_created: int


@dataclass
class _ArdourMediaContext:
    audiofiles_dir: Path
    project_sr: int
    project_bd: int
    project_is_float: bool
    used_names_lc: set[str]
    staged_by_src: dict[str, StagedArdourWav]
    source_ids_by_file: dict[str, tuple[str, ...]]
    clip_warnings: list[tuple[str, float]]


def _sanitize_ardour_route_name(raw_name: str, fallback: str) -> str:
    clean = (raw_name or "").replace(":", " - ").replace("/", " - ")
    return " ".join(clean.split()).strip(" -") or fallback


def _safe_blank_group_name(raw_name: str, used_lc: set[str]) -> str:
    clean = _sanitize_ardour_route_name(raw_name, "Tracks")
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
    clean = _sanitize_ardour_route_name(base, "Track")
    cand = clean
    suffix = 2
    while cand.lower() in used_lc:
        cand = f"{clean} ({suffix})"
        suffix += 1
    used_lc.add(cand.lower())
    return cand


def _vca_ancestor_numbers(sess: ArdourSession, start_num: int) -> frozenset[int]:
    vca_by_num = {v.number: v for v in sess.vcas}
    seen: set[int] = set()
    stack = [start_num]
    while stack:
        cur = stack.pop()
        if cur in seen or cur <= 0:
            continue
        seen.add(cur)
        vobj = vca_by_num.get(cur)
        if vobj is not None:
            stack.extend(vobj.master_numbers)
    return frozenset(seen)


def _resolve_leaf_vca_number(
    sess: ArdourSession,
    folder_dict: Mapping[str, Any],
    target_bus_route_id: str,
) -> int:
    """Return RouteGroup VCA number for a newly placed leaf track, skipping double-slaved bus chains."""
    if not str(folder_dict.get("route_group_id") or ""):
        return 0
    vca_num = int(folder_dict.get("vca_number") or 0)
    if vca_num <= 0:
        return 0
    if target_bus_route_id:
        bus_vcas = ardour_bus_chain_vca_numbers(sess, target_bus_route_id)
        if _vca_ancestor_numbers(sess, vca_num) & bus_vcas:
            return 0
    return vca_num


def _argb_to_rgb_hex(argb: str) -> str | None:
    s = (argb or "").strip().lstrip("#")
    if len(s) == 8:
        s = s[2:]
    if len(s) == 6 and all(c in "0123456789abcdefABCDEF" for c in s):
        return f"#{s.lower()}"
    return None


def _blank_project_folders(session: SessionContext) -> list[dict[str, Any]]:
    """Synthesize virtual top-level AudioBus + RouteGroup targets from active SessionPrep groups."""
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
            "route_group_id": "",
            "route_group_name": safe_nm,
            "bus_route_id": "",
            "bus_name": safe_nm,
            "has_direct_bus": True,
            "output_bus_name": "Master",
            "vca_number": 0,
            "is_blank_auto": True,
        })
    return folders


class ArdourDawProcessor(DawProcessor):
    """Offline Ardour 7 / 8 / 9 (``.ardour`` / ``.template``) DAW processor."""

    id: str = "ardour"
    name: str = "Ardour"
    fader_ceiling_db: float = ARDOUR_DEFAULT_FADER_CEILING_DB
    output_kind: str = "folder"
    output_file_filter: str = ""
    output_dialog_title: str = "Select Parent Folder for Ardour Session"

    def __init__(
        self,
        *,
        instance_id: str | None = None,
        template_name: str = "",
        template_path: str = "",
        fader_ceiling_db: float = ARDOUR_DEFAULT_FADER_CEILING_DB,
        is_blank_project: bool = False,
    ) -> None:
        self.id = instance_id or "ardour"
        self._template_name = template_name or (BLANK_ARDOUR_DISPLAY_NAME if is_blank_project else "")
        self._template_path = "" if is_blank_project else (template_path or "").strip()
        self._is_blank_project = bool(is_blank_project)
        raw_ceil = float(fader_ceiling_db) if math.isfinite(fader_ceiling_db) else ARDOUR_DEFAULT_FADER_CEILING_DB
        self.fader_ceiling_db = max(0.0, min(ARDOUR_FADER_MAX_DB, raw_ceil))
        self.name = f"Ardour \u2013 {self._template_name}" if self._template_name else "Ardour"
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
            return ("ardour", "blank")
        return ("ardour", os.path.normcase(os.path.abspath(self._template_path)) if self._template_path else self.id)

    @classmethod
    def config_params(cls) -> list[ParamSpec]:
        return super().config_params() + ardour_config_params() + ardour_strip_silence_config_params()

    @classmethod
    def create_instances(cls, flat_config: dict[str, Any]) -> list[ArdourDawProcessor]:
        """Expand configured ``ardour_templates`` plus optional zero-donor Blank Project."""
        instances: list[ArdourDawProcessor] = []
        raw_templates = flat_config.get("ardour_templates", [])
        if isinstance(raw_templates, list):
            for idx, item in enumerate(raw_templates):
                if not isinstance(item, Mapping):
                    continue
                tpath = str(item.get("template_path") or item.get("path") or "").strip()
                tname = str(item.get("name", "") or "").strip() or (Path(tpath).stem if tpath else f"Template {idx + 1}")
                if not tpath:
                    continue
                raw_ceil = item.get("fader_ceiling_db", ARDOUR_DEFAULT_FADER_CEILING_DB)
                try:
                    ceiling = ARDOUR_DEFAULT_FADER_CEILING_DB if isinstance(raw_ceil, bool) else float(raw_ceil)
                    if not math.isfinite(ceiling):
                        ceiling = ARDOUR_DEFAULT_FADER_CEILING_DB
                except (TypeError, ValueError):
                    ceiling = ARDOUR_DEFAULT_FADER_CEILING_DB
                instances.append(cls(
                    instance_id=f"ardour_{idx}",
                    template_name=tname,
                    template_path=tpath,
                    fader_ceiling_db=ceiling,
                    is_blank_project=False,
                ))
        if flat_config.get("ardour_enable_blank_project", True):
            instances.append(cls(
                instance_id=BLANK_ARDOUR_INSTANCE_ID,
                template_name=BLANK_ARDOUR_DISPLAY_NAME,
                template_path="",
                fader_ceiling_db=ARDOUR_DEFAULT_FADER_CEILING_DB,
                is_blank_project=True,
            ))
        return instances

    def configure(self, config: dict[str, Any]) -> None:
        saved = config.get(f"{self.id}_enabled")
        if saved is None:
            config[f"{self.id}_enabled"] = config.get("ardour_enabled", True)
        super().configure(config)
        self._project_dir = str(config.get("ardour_project_dir", "") or "")
        self._strip_scope = str(
            config.get("ardour_strip_scope", STRIP_SCOPE_GROUP_OPT_IN) or STRIP_SCOPE_GROUP_OPT_IN
        )
        self._strip_params = StripSilenceParams.from_mapping(config, prefix="ardour_strip_")

    # ── Audit & Connectivity ───────────────────────────────────────────

    def audit_template(
        self,
        session: SessionContext | None = None,
        *,
        config: dict[str, Any] | None = None,
    ) -> ArdourTemplateAudit:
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
        return audit_ardour_template(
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
            return False, "; ".join(audit.errors) or "Ardour template is not ready."
        if self._is_blank_project:
            return True, "Blank Ardour Project ready (zero-donor)."
        return True, f"Ardour template ready ({os.path.basename(self._template_path)})."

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
            sess = parse_ardour_file(self._template_path)
            folders = collect_ardour_assignable_folders(sess, preserve_bus_ids=prev_assigned)

        valid_ids = {f["id"] for f in folders}
        assignments = {eid: fid for eid, fid in (prev.get("assignments") or {}).items() if fid in valid_ids}
        old_order = prev.get("track_order") or {}
        track_order = {
            fid: [eid for eid in eids if assignments.get(eid) == fid]
            for fid, eids in old_order.items()
            if fid in valid_ids
        }
        track_order = {fid: eids for fid, eids in track_order.items() if eids}
        new_state: ArdourDawState = {"folders": folders, "assignments": assignments}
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
            else (self._template_name or "ardour_session")
        )
        return "".join(c if c.isalnum() or c in " _-" else "_" for c in raw).strip() or "ardour_session"

    def output_path_in_dir(self, parent_dir: str, session: SessionContext) -> str:
        """Compute ``<parent_dir>/<ProjectName>/<ProjectName>.ardour``."""
        base = parent_dir.strip()
        safe = self._safe_project_stem(session)
        filename = f"{safe}.ardour"
        return os.path.join(base, safe, filename) if base else filename

    def default_output_path(self, session: SessionContext) -> str:
        """Compute default ``<OutputDir>/<ProjectName>/<ProjectName>.ardour`` path."""
        base_dir = self._project_dir.strip()
        if not base_dir:
            source_dir = session.config.get("_source_dir", "")
            output_folder = session.config.get("_output_folder", "sp_02_prepared")
            base_dir = os.path.join(source_dir, output_folder) if source_dir else ""
        return self.output_path_in_dir(base_dir, session)

    # ── Stage Options & Leaf Resolution ────────────────────────────────

    def _stage_options_from_session(self, session: SessionContext) -> ArdourStageOptions:
        cfg = session.config or {}
        s_state = session.daw_state.get(self.id, {})
        overrides = s_state.get("bus_fader_overrides")
        bus_out_ovr = s_state.get("bus_outlier_overrides")
        raw_mode = normalize_ardour_gain_mode(cfg.get("ardour_track_gain_method"))
        eff_mode = resolve_effective_gain_mode(raw_mode, gain_staging_mode=session.effective_gain_staging_mode())
        eff_insert_trim = eff_mode in (GAIN_MODE_TRIM_AND_FADER, GAIN_MODE_TRIM_UNITY)
        return ArdourStageOptions(
            gain_mode=eff_mode,
            insert_track_trim=eff_insert_trim,
            apply_trim_gain=bool(cfg.get("ardour_apply_trim_gain", True)),
            stage_bus_faders=bool(cfg.get("ardour_stage_bus_faders", True)),
            auto_route_folders=bool(cfg.get("ardour_auto_route_folders", True)),
            remove_empty_folders=bool(cfg.get("ardour_remove_empty_folders", True)),
            apply_track_colors=bool(cfg.get("ardour_apply_track_colors", True)),
            link_template_vcas=bool(cfg.get("ardour_link_template_vcas", True)),
            fader_ceiling_db=float(self.fader_ceiling_db),
            bus_fader_overrides=dict(overrides) if isinstance(overrides, dict) else None,
            bus_outlier_overrides=dict(bus_out_ovr) if isinstance(bus_out_ovr, dict) else None,
        )

    def _effective_strip_settings(
        self, session: SessionContext
    ) -> tuple[str, StripSilenceParams, dict[str, Any] | None]:
        cfg = session.config or {}
        scope = str(cfg.get("ardour_strip_scope", self._strip_scope) or STRIP_SCOPE_GROUP_OPT_IN)
        merged = {f"ardour_strip_{k}": v for k, v in self._strip_params.to_dict().items()}
        for k, v in cfg.items():
            if isinstance(k, str) and k.startswith("ardour_strip_"):
                merged[k] = v
        params = StripSilenceParams.from_mapping(merged, prefix="ardour_strip_")
        raw_ov = session.daw_state.get(self.id, {}).get("strip_overrides")
        return scope, params, raw_ov if isinstance(raw_ov, dict) else None

    def _resolve_group_color(self, group_name: str | None, session: SessionContext) -> str | None:
        if not group_name:
            return None
        groups = session.config.get("gui", {}).get("groups", [])
        cname = next((g.get("color") for g in groups if isinstance(g, Mapping) and g.get("name") == group_name), None)
        if not cname:
            return None
        for c in session.config.get("gui", {}).get("colors", []):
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
            if resolve_ardour_track_strip(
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
        dec = resolve_ardour_track_strip(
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
            log.warning("Strip Silence failed for %s; keeping whole region: %s", plan.filepath, exc)
            return None

    def _resolve_leaf_records(
        self,
        session: SessionContext,
        opts: ArdourStageOptions,
        results: list[DawCommandResult],
        *,
        compute_strips: bool,
        used_names_lc: set[str],
    ) -> list[_ArdourLeafRecord]:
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
                plan = resolve_ardour_track_staging(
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
        records: list[_ArdourLeafRecord] = []
        for eid, fid, fdict, entry, out_tc, plan in staged:
            strip_res = self._resolve_one_strip(
                session, eid, entry.group or out_tc.group or "", plan,
                envelopes=envelopes, scope=scope, base_params=base_params, strip_ov=strip_ov,
            ) if compute_strips else None
            raw_name = (entry.daw_track_name or "").strip() or (out_tc.filename or "").strip() or "Track"
            tname = _dedup_name(_strip_known_audio_ext(raw_name), used_names_lc)
            color = self._resolve_group_color(entry.group, session) if opts.apply_track_colors else None
            records.append(_ArdourLeafRecord(
                entry_id=eid, folder_id=fid, folder_name=str(fdict.get("name", "")),
                folder_dict=fdict, track_name=tname, entry=entry, out_tc=out_tc,
                plan=plan, strip_res=strip_res, color_hex=color,
            ))
        return records

    @staticmethod
    def _record_audio_formats(records: list[_ArdourLeafRecord]) -> tuple[list[int], list[tuple[int, bool]]]:
        import soundfile as sf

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
        self, records: list[_ArdourLeafRecord], opts: ArdourStageOptions
    ) -> ArdourMixerMap:
        tracks: list[MixerTrack] = []
        bus_by_folder: dict[str, str] = {}
        name_by_folder: dict[str, str] = {}
        used_bus_lc: set[str] = set(_RESERVED_BLANK_NAMES_CF)
        donor = ardour_input_trim_info(0.0)
        idx = 0
        for rec in records:
            if rec.folder_id not in bus_by_folder:
                bid = f"__ardour_blank_bus_{len(bus_by_folder) + 1}"
                safe_fname = _safe_blank_group_name(rec.folder_name, used_bus_lc)
                bus_by_folder[rec.folder_id] = bid
                name_by_folder[rec.folder_id] = safe_fname
                tracks.append(MixerTrack(
                    name=safe_fname, track_type="RoutingFolder", format="Stereo", index=idx,
                    input_bus=bid, input_is_bus=True, output_bus=ARDOUR_MAIN_BUS_ID,
                    volume_db=0.0, slot_a_trim=donor if opts.apply_trim_gain else None,
                ))
                idx += 1
            fmt = "Stereo" if (rec.out_tc.channels and rec.out_tc.channels >= 2) else "Mono"
            out_bus = bus_by_folder[rec.folder_id] if opts.auto_route_folders else ARDOUR_MAIN_BUS_ID
            tracks.append(MixerTrack(
                name=rec.track_name, track_type="Audio", format=fmt, index=idx,
                input_bus=None, input_is_bus=False, output_bus=out_bus,
                parent_folder=name_by_folder[rec.folder_id], volume_db=rec.plan.fader_db,
                pan_left=0.0 if fmt == "Mono" else None,
            ))
            idx += 1
        tracks.append(MixerTrack(
            name="Master", track_type="Master", format="Stereo", index=idx,
            input_bus=None, input_is_bus=False, output_bus=ARDOUR_MAIN_BUS_ID, volume_db=0.0,
        ))
        rates, _fmts = self._record_audio_formats(records)
        eff_sr = resolve_target_ardour_samplerate(rates, template_sr=48000, has_existing_audio=False)
        dmap = {"Mono": donor, "Stereo": donor} if opts.apply_trim_gain else None
        return ArdourMixerMap(
            mixer=MixerSession(
                sample_rate=eff_sr,
                tracks=tuple(tracks),
                donor_trim_by_format=dmap,
                trim_policy=ardour_trim_policy(apply_trim_gain=opts.apply_trim_gain),
            ),
            pan_law_db=ARDOUR_DEFAULT_PAN_LAW_DB,
        )

    def _prune_preview_tracks(
        self,
        tracks: list[MixerTrack],
        sess: ArdourSession,
        mmap: ArdourMixerMap,
        records: list[_ArdourLeafRecord],
        opts: ArdourStageOptions,
    ) -> list[MixerTrack]:
        snap = extract_ardour_snapshot_from_session(sess, self._template_path)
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
        rg_by_bus_id = {rg.subgroup_bus_id: f"group:{rg.group_id}" for rg in sess.route_groups if rg.subgroup_bus_id}
        kept: list[MixerTrack] = []
        for mt in tracks:
            rid = mmap.route_id_by_name.get(mt.name)
            nid = (rg_by_bus_id.get(rid) or f"bus:{rid}") if rid else None
            if nid not in dropped_nids:
                kept.append(mt)
        return kept

    def _build_template_preview_map(
        self,
        sess: ArdourSession,
        records: list[_ArdourLeafRecord],
        opts: ArdourStageOptions,
    ) -> ArdourMixerMap:
        rates, _fmts = self._record_audio_formats(records)
        eff_sr = resolve_target_ardour_samplerate(
            rates, template_sr=sess.info.sample_rate, has_existing_audio=ardour_has_existing_audio(sess)
        )
        mmap = ardour_to_mixer_session(sess, sample_rate=eff_sr, apply_trim_gain=opts.apply_trim_gain)
        vca_state = compute_ardour_vca_chain_state(sess)
        tracks = list(mmap.mixer.tracks)
        if opts.remove_empty_folders:
            tracks = self._prune_preview_tracks(tracks, sess, mmap, records, opts)
        idx = len(tracks)
        for rec in records:
            target_name = mmap.folder_id_to_track_name.get(rec.folder_id) if opts.auto_route_folders else None
            out_bus = mmap.bus_id_by_track_name.get(target_name) if target_name else ARDOUR_MAIN_BUS_ID
            target_bus_rid = str(rec.folder_dict.get("bus_route_id") or "") if opts.auto_route_folders else ""
            leaf_vca = (
                _resolve_leaf_vca_number(sess, rec.folder_dict, target_bus_rid)
                if opts.link_template_vcas
                else 0
            )
            vca_off, vca_mut = vca_state.get(leaf_vca, (0.0, False)) if leaf_vca > 0 else (0.0, False)
            fmt = "Stereo" if (rec.out_tc.channels and rec.out_tc.channels >= 2) else "Mono"
            tracks.append(MixerTrack(
                name=rec.track_name, track_type="Audio", format=fmt, index=idx,
                input_bus=None, input_is_bus=False, output_bus=out_bus or ARDOUR_MAIN_BUS_ID,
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
        used_names: set[str] = set(_RESERVED_BLANK_NAMES_CF)
        tpl_sess: ArdourSession | None = None
        if self._is_blank_project:
            sanitized_used = set(_RESERVED_BLANK_NAMES_CF)
            for f in s_state.get("folders", []):
                if isinstance(f, Mapping) and str(f.get("name", "")).strip():
                    raw_nm = str(f["name"]).strip()
                    used_names.add(raw_nm.lower())
                    used_names.add(_safe_blank_group_name(raw_nm, sanitized_used).lower())
        else:
            tpl_sess = parse_ardour_file(self._template_path)
            used_names |= {r.name.strip().lower() for r in tpl_sess.routes if r.name}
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
        return run_ardour_signal_flow(
            mmap, session, leaf_entries, leaf_gains, opts,
            leaf_tracks=leaf_tracks, progress_cb=progress_cb, cancel_cb=cancel_cb,
        )

    # ── Project Building, Template Patching & Bus Convergence ──────────

    @staticmethod
    def _stage_leaf_wav(rec: _ArdourLeafRecord, media: _ArdourMediaContext) -> tuple[StagedArdourWav | None, int]:
        if rec.strip_res is not None and not rec.strip_res.regions:
            return None, (2 if (rec.out_tc.channels and rec.out_tc.channels >= 2) else 1)
        staged = stage_ardour_wav(
            Path(rec.plan.filepath),
            media.audiofiles_dir,
            target_sr=media.project_sr,
            target_bit_depth=media.project_bd,
            target_is_float=media.project_is_float,
            used_names_lc=media.used_names_lc,
            staged_by_src=media.staged_by_src,
        )
        if staged.clipped_peak > 1.0:
            media.clip_warnings.append((rec.track_name, staged.clipped_peak))
        return staged, staged.channels

    @staticmethod
    def _leaf_trim_db(rec: _ArdourLeafRecord, opts: ArdourStageOptions) -> float:
        if not opts.insert_track_trim:
            return 0.0
        return clamp_ardour_trim_db(rec.plan.trim_gain_db) if opts.apply_trim_gain else 0.0

    @staticmethod
    def _copy_template_sidecars(
        tpl_sess: ArdourSession,
        template_path: str,
        staged_dir: Path,
        media: _ArdourMediaContext,
    ) -> None:
        """Copy existing template ``interchange/*/audiofiles/*`` and ``plugins/*`` into the staged folder."""
        for src in tpl_sess.sources:
            if src.name:
                media.used_names_lc.add(Path(src.name).name.lower())
        tpl_dir = Path(template_path).parent if template_path else None
        if tpl_dir is None or not tpl_dir.is_dir():
            return
        ic_dir = tpl_dir / "interchange"
        if ic_dir.is_dir():
            for child in ic_dir.iterdir():
                af = child / "audiofiles"
                if af.is_dir():
                    for item in af.iterdir():
                        if item.is_file():
                            dst = media.audiofiles_dir / item.name
                            if not dst.exists():
                                shutil.copy2(item, dst)
                            media.used_names_lc.add(item.name.lower())
                mf = child / "midifiles"
                if mf.is_dir():
                    dst_mf = media.audiofiles_dir.parent / "midifiles"
                    for item in mf.iterdir():
                        if item.is_file():
                            dst = dst_mf / item.name
                            if not dst.exists():
                                shutil.copy2(item, dst)
        tpl_plugins = tpl_dir / "plugins"
        if tpl_plugins.is_dir():
            shutil.copytree(tpl_plugins, staged_dir / "plugins", dirs_exist_ok=True)

    def _precreate_blank_folder_buses(
        self,
        root: ET.Element,
        alloc: ArdourIdAllocator,
        session: SessionContext,
        records: Sequence[_ArdourLeafRecord],
        opts: ArdourStageOptions,
    ) -> dict[str, tuple[str, str, str]]:
        """Create Blank-Project folder buses in SessionPrep group order before inserting member tracks."""
        used_folders: dict[str, Mapping[str, Any]] = {}
        for rec in records:
            used_folders.setdefault(rec.folder_id, rec.folder_dict)
        ordered_fids = sorted(
            used_folders,
            key=lambda fid: int(used_folders[fid].get("index", 0) or 0),
        )
        bus_by_fid: dict[str, tuple[str, str, str]] = {}
        used_bus_lc: set[str] = set(_RESERVED_BLANK_NAMES_CF)
        for fid in ordered_fids:
            fdict = used_folders[fid]
            fname = str(fdict.get("name") or "")
            safe_gname = _safe_blank_group_name(fname, used_bus_lc)
            orig_grp = str(fdict.get("group_name") or fname)
            gcolor = self._resolve_group_color(orig_grp, session) if opts.apply_track_colors else None
            bid, rg_id = add_ardour_bus_and_group(
                root, alloc, safe_gname, target_bus_name="Master", color_hex=gcolor
            )
            bus_by_fid[fid] = (bid, safe_gname, rg_id)
        return bus_by_fid

    def _build_blank_root(
        self,
        session: SessionContext,
        records: list[_ArdourLeafRecord],
        opts: ArdourStageOptions,
        media: _ArdourMediaContext,
        *,
        project_stem: str,
        progress: StageProgress | None = None,
    ) -> tuple[ET.Element, ArdourIdAllocator, list[_PlacedArdourTrack]]:
        blank_bytes = build_blank_ardour_xml(
            project_stem, media.project_sr, bit_depth=media.project_bd, is_float=media.project_is_float
        )
        sess = parse_ardour_xml(blank_bytes)
        root = sess.root
        alloc = ArdourIdAllocator(root)
        sps = sess.info.superclocks_per_second

        bus_by_fid = self._precreate_blank_folder_buses(root, alloc, session, records, opts)
        anchor_by_rid: dict[str, str] = {}
        placed: list[_PlacedArdourTrack] = []
        max_end_sc = 0
        total_rec = max(1, len(records))
        for idx, rec in enumerate(records):
            if progress is not None:
                progress.step(0.15, 0.55, idx, total_rec, f"Staging audio ({idx + 1}/{total_rec}): {rec.track_name}\u2026")
            bus_rid, bus_name, rg_id = bus_by_fid[rec.folder_id]
            staged_wav, ch_cnt = self._stage_leaf_wav(rec, media)
            spec = ArdourTrackSpec(
                name=rec.track_name,
                staged_wav=staged_wav,
                channels=ch_cnt,
                target_bus_name=bus_name if opts.auto_route_folders else "Master",
                target_bus_route_id=bus_rid if opts.auto_route_folders else "",
                route_group_id=rg_id,
                route_group_name=bus_name,
                region_gain_db=rec.plan.clip_gain_db,
                trim_db=self._leaf_trim_db(rec, opts),
                fader_db=clamp_ardour_fader_db(rec.plan.fader_db, ceiling_db=opts.fader_ceiling_db),
                color_hex=rec.color_hex if opts.apply_track_colors else None,
                strip_res=rec.strip_res,
            )
            rid, clips, end_sc = add_ardour_audio_track(root, alloc, spec, media.source_ids_by_file, sps=sps)
            anchor_by_rid[rid] = bus_rid
            max_end_sc = max(max_end_sc, end_sc)
            placed.append(_PlacedArdourTrack(rec=rec, route_id=rid, clips_created=clips))
        update_ardour_session_range(root, max_end_sc)
        normalize_ardour_strip_order(root, inserted_anchor_by_route_id=anchor_by_rid, master_at_end=True)
        return root, alloc, placed

    @staticmethod
    def _resolve_template_anchor_route_id(
        root: ET.Element,
        folder_dict: Mapping[str, Any],
        *,
        inserted_rids: frozenset[str],
    ) -> str:
        """Return the surviving template route ID to place new member tracks directly after."""
        bus_rid = str(folder_dict.get("bus_route_id") or "").strip()
        if bus_rid:
            return bus_rid
        rg_id = str(folder_dict.get("route_group_id") or "").strip()
        if not rg_id:
            return ""
        rgs_el, routes_el = root.find("RouteGroups"), root.find("Routes")
        if rgs_el is None or routes_el is None:
            return ""
        member_ids: set[str] = set()
        for rg_el in rgs_el.findall("RouteGroup"):
            if (rg_el.get("id") or "").strip() == rg_id:
                member_ids = {tok for tok in (rg_el.get("routes") or "").split() if tok and tok not in inserted_rids}
                break
        if not member_ids:
            return ""
        best_rid = ""
        best_key: tuple[int, int] | None = None
        skip_flags = {"MasterOut", "MonitorOut", "Auditioner", "SurroundMaster", "FoldbackBus"}
        for xml_idx, r_el in enumerate(routes_el.findall("Route")):
            rid = (r_el.get("id") or "").strip()
            if rid not in member_ids:
                continue
            pi = r_el.find("PresentationInfo")
            flags = {tok.strip() for tok in ((pi.get("flags") if pi is not None else "") or "").split(",") if tok.strip()}
            if flags & skip_flags:
                continue
            raw_ord = (pi.get("order") if pi is not None else "") or ""
            ord_val = int(raw_ord) if raw_ord.isdigit() else xml_idx
            cand_key = (ord_val, xml_idx)
            if best_key is None or cand_key > best_key:
                best_key, best_rid = cand_key, rid
        return best_rid

    @staticmethod
    def _prune_template_root_orphans(
        root: ET.Element,
        records: list[_ArdourLeafRecord],
        results: list[DawCommandResult],
        progress: StageProgress | None,
    ) -> None:
        if progress is not None:
            progress.emit(0.61, "Pruning unused template buses, groups, and VCAs\u2026")
        assigned_bus_ids = {
            str(rec.folder_dict.get("bus_route_id") or "")
            for rec in records
            if rec.folder_dict.get("bus_route_id")
        }
        prune_res = prune_ardour_template_orphans(root, preserve_bus_ids=assigned_bus_ids)
        if prune_res.total_removed > 0:
            results.append(DawCommandResult(
                DawCommand("prune_empty_folders", "template", {
                    "buses_pruned": len(prune_res.buses_removed),
                    "groups_pruned": len(prune_res.groups_removed),
                    "vcas_pruned": len(prune_res.vcas_removed),
                    "total_pruned": prune_res.total_removed,
                }),
                True,
            ))

    def _insert_template_tracks(
        self,
        tpl_sess: ArdourSession,
        root: ET.Element,
        alloc: ArdourIdAllocator,
        records: list[_ArdourLeafRecord],
        opts: ArdourStageOptions,
        media: _ArdourMediaContext,
        progress: StageProgress | None = None,
    ) -> tuple[list[_PlacedArdourTrack], int]:
        sps = tpl_sess.info.superclocks_per_second
        master = tpl_sess.master_route()
        master_name = master.name if master is not None else "Master"
        placed: list[_PlacedArdourTrack] = []
        max_end_sc = 0
        total_rec = max(1, len(records))
        for idx, rec in enumerate(records):
            if progress is not None:
                progress.step(0.15, 0.55, idx, total_rec, f"Staging audio ({idx + 1}/{total_rec}): {rec.track_name}\u2026")
            staged_wav, ch_cnt = self._stage_leaf_wav(rec, media)
            bname = str(rec.folder_dict.get("bus_name") or "").strip()
            target_bus_rid = str(rec.folder_dict.get("bus_route_id") or "") if opts.auto_route_folders else ""
            target_bus = (bname or master_name) if opts.auto_route_folders else master_name
            spec = ArdourTrackSpec(
                name=rec.track_name,
                staged_wav=staged_wav,
                channels=ch_cnt,
                target_bus_name=target_bus,
                target_bus_route_id=target_bus_rid,
                route_group_id=str(rec.folder_dict.get("route_group_id") or ""),
                route_group_name=str(rec.folder_dict.get("route_group_name") or ""),
                vca_number=(
                    _resolve_leaf_vca_number(tpl_sess, rec.folder_dict, target_bus_rid)
                    if opts.link_template_vcas
                    else 0
                ),
                region_gain_db=rec.plan.clip_gain_db,
                trim_db=self._leaf_trim_db(rec, opts),
                fader_db=clamp_ardour_fader_db(rec.plan.fader_db, ceiling_db=opts.fader_ceiling_db),
                color_hex=rec.color_hex if opts.apply_track_colors else None,
                strip_res=rec.strip_res,
            )
            rid, clips, end_sc = add_ardour_audio_track(root, alloc, spec, media.source_ids_by_file, sps=sps)
            max_end_sc = max(max_end_sc, end_sc)
            placed.append(_PlacedArdourTrack(rec=rec, route_id=rid, clips_created=clips))
        return placed, max_end_sc

    def _patch_template_root(
        self,
        tpl_sess: ArdourSession,
        records: list[_ArdourLeafRecord],
        opts: ArdourStageOptions,
        media: _ArdourMediaContext,
        *,
        staged_dir: Path,
        project_stem: str,
        results: list[DawCommandResult],
        progress: StageProgress | None = None,
    ) -> tuple[ET.Element, ArdourIdAllocator, list[_PlacedArdourTrack]]:
        root = tpl_sess.root
        root.set("name", project_stem)
        root.set("sample-rate", str(media.project_sr))
        root.set("uuid", str(uuid.uuid4()))
        if not ardour_has_existing_audio(tpl_sess):
            update_ardour_sample_format(root, media.project_bd, media.project_is_float)
        if root.get("session-range-is-free") is None:
            root.set("session-range-is-free", "1")
        if media.project_sr != tpl_sess.info.sample_rate:
            results.append(DawCommandResult(
                DawCommand("set_project_samplerate", f"{project_stem}.ardour", {
                    "from_sr": tpl_sess.info.sample_rate, "to_sr": media.project_sr,
                }),
                True,
            ))
        self._copy_template_sidecars(tpl_sess, self._template_path, staged_dir, media)
        alloc = ArdourIdAllocator(root)
        placed, max_end_sc = self._insert_template_tracks(tpl_sess, root, alloc, records, opts, media, progress=progress)
        update_ardour_session_range(root, max_end_sc)
        if not opts.link_template_vcas:
            if opts.remove_empty_folders:
                detach_unslaved_route_group_vcas(root, None)
            else:
                populated_rg_ids = {
                    str(rec.folder_dict.get("route_group_id") or "")
                    for rec in records
                    if rec.folder_dict.get("route_group_id")
                }
                detach_unslaved_route_group_vcas(root, populated_rg_ids)
        if opts.remove_empty_folders:
            self._prune_template_root_orphans(root, records, results, progress)
        inserted_rids = frozenset(item.route_id for item in placed)
        anchor_by_rid = {
            item.route_id: self._resolve_template_anchor_route_id(
                root, item.rec.folder_dict, inserted_rids=inserted_rids
            )
            for item in placed
        }
        normalize_ardour_strip_order(root, inserted_anchor_by_route_id=anchor_by_rid, master_at_end=True)
        return root, alloc, placed

    @staticmethod
    def _collect_leaf_updates(
        placed: list[_PlacedArdourTrack],
        placed_mname: Mapping[str, str],
        graph: SignalFlowGraph,
        opts: ArdourStageOptions,
    ) -> tuple[dict[str, float], dict[str, float], dict[str, float], dict[str, float]]:
        faders: dict[str, float] = {}
        trims: dict[str, float] = {}
        rgs: dict[str, float] = {}
        final_faders: dict[str, float] = {}
        is_v13 = graph.solver_mode == "v13"
        allow_conv = opts.gain_mode in (GAIN_MODE_TRIM_AND_FADER, GAIN_MODE_CLIP_AND_FADER)
        for item in placed:
            rec = item.rec
            node = graph.nodes.get(placed_mname.get(rec.entry_id, rec.track_name))
            eps = 1e-4 if (is_v13 and allow_conv and abs(rec.plan.baked_gain_db) < 1e-9) else 0.05
            if node is not None and is_v13 and allow_conv:
                if opts.insert_track_trim and opts.apply_trim_gain and abs(node.leaf_trim_db - rec.plan.trim_gain_db) >= eps:
                    trims[item.route_id] = node.leaf_trim_db
                elif (not opts.insert_track_trim) and abs(rec.plan.baked_gain_db) < 1e-9 and abs(node.clip_gain_db - rec.plan.clip_gain_db) >= eps:
                    rgs[item.route_id] = node.clip_gain_db
            if node is not None and abs(node.recommended_fader_db - rec.plan.fader_db) >= eps:
                faders[item.route_id] = node.recommended_fader_db
                final_faders[rec.entry_id] = node.recommended_fader_db
            else:
                final_faders[rec.entry_id] = rec.plan.fader_db
        return faders, trims, rgs, final_faders

    def _apply_bus_staging_and_convergence(
        self,
        root: ET.Element,
        alloc: ArdourIdAllocator,
        session: SessionContext,
        placed: list[_PlacedArdourTrack],
        opts: ArdourStageOptions,
        results: list[DawCommandResult],
        *,
        project_sr: int,
        progress: StageProgress | None = None,
    ) -> tuple[SignalFlowGraph, dict[str, float]]:
        alloc.sync_to_root(root)
        built_sess = parse_ardour_xml(finalize_ardour_xml_bytes(root, alloc))
        mmap = ardour_to_mixer_session(built_sess, sample_rate=project_sr, apply_trim_gain=opts.apply_trim_gain)
        leaf_entries: dict[str, tuple[str, TrackStagingPlan]] = {}
        leaf_gains: dict[str, tuple[float, float, float, float]] = {}
        leaf_tracks: dict[str, TrackContext] = {}
        placed_mname: dict[str, str] = {}
        for item in placed:
            mname = mmap.route_name_by_id.get(item.route_id) or item.rec.track_name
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
        graph = run_ardour_signal_flow(
            mmap, session, leaf_entries, leaf_gains, opts,
            leaf_tracks=leaf_tracks, strict_slot_a=True, progress_cb=sf_cb,
        )
        leaf_fader_updates, leaf_trim_updates, leaf_rg_updates, final_faders = self._collect_leaf_updates(
            placed, placed_mname, graph, opts,
        )
        if progress is not None:
            progress.emit(0.89, "Applying bus Input Trim and fader staging\u2026")
        current_routes = {r.route_id: (r.trim_db, r.trim_active, r.fader_db) for r in built_sess.routes}
        trim_log, fader_log = apply_ardour_bus_and_leaf_staging(
            root,
            route_id_by_name=mmap.route_id_by_name,
            recommended_trims=graph.recommended_slot_a_trims(),
            recommended_faders=graph.recommended_bus_faders(),
            leaf_fader_updates=leaf_fader_updates,
            leaf_trim_updates=leaf_trim_updates,
            leaf_region_gain_updates=leaf_rg_updates,
            apply_trim_gain=opts.apply_trim_gain,
            fader_ceiling_db=opts.fader_ceiling_db,
            current_routes=current_routes,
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
        return graph, final_faders

    # ── Transfer Execution (Atomic <Project>/<Project>.ardour + interchange/) ──

    def _normalize_output_ardour_path(self, session: SessionContext, output_path: str) -> Path:
        dest_ardour = Path(output_path)
        if dest_ardour.suffix.lower() != ".ardour":
            stem = self._safe_project_stem(session)
            dest_ardour = dest_ardour / stem / f"{stem}.ardour"
        return dest_ardour

    def validate_output_destination(
        self,
        session: SessionContext,
        output_path: str,
        *,
        replace_existing: bool = True,
    ) -> str | None:
        if not (output_path or "").strip():
            return None
        dest_ardour = self._normalize_output_ardour_path(session, output_path)
        return validate_project_destination(DestinationCheckSpec(
            output_path=dest_ardour,
            project_root=dest_ardour.parent,
            output_kind="folder",
            daw_label="Ardour",
            template_path=self._template_path,
            is_blank_project=self._is_blank_project,
            replace_existing=replace_existing,
            forbid_inside_template_parent=True,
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
        dest_ardour = self._normalize_output_ardour_path(session, output_path)
        replace_existing = not session.config.get("_batch_transfer", False)
        err_msg = self.validate_output_destination(session, str(dest_ardour), replace_existing=replace_existing)
        if err_msg:
            return [DawCommandResult(DawCommand("save_project", str(dest_ardour), {}), False, err_msg)]
        opts = self._stage_options_from_session(session)
        results: list[DawCommandResult] = []
        progress = StageProgress(progress_cb)
        progress.emit(0.01, "Building Ardour session\u2026")
        dest_dir = dest_ardour.parent
        tmp_root: Path | None = None
        try:
            dest_dir.parent.mkdir(parents=True, exist_ok=True)
            tmp_root = Path(tempfile.mkdtemp(prefix=f".{dest_dir.name}.sp_stage_", dir=str(dest_dir.parent)))
            graph, placed, final_faders, clip_warnings = self._execute_staged_transfer(
                session, opts, dest_ardour, tmp_root, results,
                replace_existing=replace_existing, progress=progress,
            )
            if not placed:
                session.daw_command_log.extend(results)
                return results
            if graph is not None:
                sf_dict = graph.to_dict()
                from .export_readback import attach_export_readback_to_signal_flow

                attach_export_readback_to_signal_flow(
                    "ardour", str(dest_ardour), sf_dict, leaf_uses_trim=(opts.insert_track_trim and opts.apply_trim_gain),
                )
                session.daw_state.setdefault(self.id, {})["signal_flow"] = sf_dict
            self._append_transfer_results(results, placed, final_faders, clip_warnings, str(dest_ardour), graph=graph, opts=opts)
            progress.emit(1.0, f"Saved {dest_ardour.name}")
        except Exception as exc:
            for r in results:
                if r.success:
                    r.success = False
                    r.error = "Track could not be published because Ardour session save failed."
            results.append(DawCommandResult(DawCommand("save_project", str(dest_ardour), {}), False, f"Failed to save: {exc}"))
        finally:
            if tmp_root is not None:
                cleanup_dir_safe(tmp_root)
        session.daw_command_log.extend(results)
        return results

    def _execute_staged_transfer(
        self,
        session: SessionContext,
        opts: ArdourStageOptions,
        dest_ardour: Path,
        tmp_root: Path,
        results: list[DawCommandResult],
        *,
        replace_existing: bool,
        progress: StageProgress | None = None,
    ) -> tuple[SignalFlowGraph | None, list[_PlacedArdourTrack], dict[str, float], list[tuple[str, float]]]:
        if progress is not None:
            progress.emit(0.03, "Preparing blank Ardour session\u2026" if self._is_blank_project else "Loading Ardour template\u2026")
        tpl_sess = None if self._is_blank_project else parse_ardour_file(self._template_path)
        used_names: set[str] = set(_RESERVED_BLANK_NAMES_CF)
        if tpl_sess is not None:
            used_names |= {r.name.strip().lower() for r in tpl_sess.routes if r.name}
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
            tpl_sr, tpl_bd, tpl_flt = tpl_sess.info.sample_rate, tpl_sess.info.bit_depth, tpl_sess.info.is_float
            has_audio = ardour_has_existing_audio(tpl_sess)
        else:
            tpl_sr, tpl_bd, tpl_flt, has_audio = 48000, 24, False, False

        project_sr = resolve_target_ardour_samplerate(rates, template_sr=tpl_sr, has_existing_audio=has_audio)
        project_bd, project_flt = resolve_target_ardour_bit_depth(
            formats, template_bit_depth=tpl_bd, template_is_float=tpl_flt,
            has_existing_audio=has_audio, is_blank_project=tpl_sess is None,
        )
        project_stem = dest_ardour.stem
        staged_dir = tmp_root / dest_ardour.parent.name
        audiofiles_dir = ensure_ardour_session_dirs(staged_dir, legalize_ardour_dir_name(project_stem))
        media = _ArdourMediaContext(
            audiofiles_dir=audiofiles_dir, project_sr=project_sr, project_bd=project_bd,
            project_is_float=project_flt, used_names_lc=set(), staged_by_src={},
            source_ids_by_file={}, clip_warnings=[],
        )
        if tpl_sess is None:
            root, alloc, placed = self._build_blank_root(
                session, records, opts, media, project_stem=project_stem, progress=progress,
            )
        else:
            root, alloc, placed = self._patch_template_root(
                tpl_sess, records, opts, media, staged_dir=staged_dir,
                project_stem=project_stem, results=results, progress=progress,
            )

        graph, final_faders = self._apply_bus_staging_and_convergence(
            root, alloc, session, placed, opts, results, project_sr=project_sr, progress=progress,
        )
        if progress is not None:
            progress.emit(0.94, "Validating Ardour session XML\u2026")
        final_bytes = finalize_ardour_xml_bytes(root, alloc)
        if progress is not None:
            progress.emit(0.98, f"Saving {dest_ardour.name}\u2026")
        atomic_write_bytes(staged_dir / dest_ardour.name, final_bytes)
        commit_ardour_project_atomic(staged_dir, dest_ardour.parent, replace_existing=replace_existing)
        return graph, placed, final_faders, media.clip_warnings

    @staticmethod
    def _append_transfer_results(
        results: list[DawCommandResult],
        placed: list[_PlacedArdourTrack],
        final_faders: Mapping[str, float],
        clip_warnings: list[tuple[str, float]],
        output_path: str,
        *,
        graph: SignalFlowGraph | None = None,
        opts: ArdourStageOptions | None = None,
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
