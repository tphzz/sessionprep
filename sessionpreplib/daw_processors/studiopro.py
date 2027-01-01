"""Offline Fender Studio Pro (``.song``) DAW processor supporting Mix Templates and Blank Project mode."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
import logging
import math
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any

import soundfile as sf
import songlib
from songlib.lowlevel import SongBuffer, atomic_write_bytes, verify_song_archive

from ..daw_processor import DawProcessor, StageProgress
from ..models import DawCommand, DawCommandResult, ParamSpec, SessionContext, StudioProDawState, TrackContext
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
from .daw_topology_extractors import extract_studiopro_snapshot_from_session
from .studiopro_audit import (
    STUDIOPRO_DEFAULT_PAN_LAW_DB,
    STUDIOPRO_FADER_MAX_DB,
    StudioProTemplateAudit,
    audit_studiopro_template,
    resolve_target_studiopro_bit_depth,
    resolve_target_studiopro_samplerate,
    song_has_existing_audio,
)
from .studiopro_signal_flow import (
    STUDIOPRO_MAIN_BUS_ID,
    TRIM_PLUGIN_MIXTOOL,
    StudioProFolderVcaBinding,
    StudioProMixerMap,
    StudioProStageOptions,
    _compute_vca_chain_state,
    collect_studiopro_assignable_folders,
    discover_studiopro_folder_vcas,
    normalize_studiopro_gain_mode,
    normalize_studiopro_trim_plugin,
    resolve_studiopro_track_staging,
    resolve_studiopro_track_strip,
    run_studiopro_signal_flow,
    studiopro_config_params,
    studiopro_donor_trim_info,
    studiopro_strip_silence_config_params,
    studiopro_to_mixer_session,
    studiopro_trim_policy,
    studiopro_vca_effective_state,
)
from .project_io import DestinationCheckSpec, canonical_project_path, validate_project_destination
from .studiopro_writer import (
    StagedStudioProWav,
    apply_studiopro_bus_and_leaf_staging,
    build_mixtool_insert_spec,
    build_studiopro_clip_specs,
    clamp_studiopro_fader_db,
    clamp_studiopro_trim_db,
    cleanup_dir_safe,
    commit_studiopro_project_atomic,
    extend_song_length_seconds,
    finalize_studiopro_song_bytes,
    prune_empty_folders_buses_and_vcas_exact,
    rename_folder_tracks_by_id,
    retarget_channel_destinations_by_uid,
    stage_studiopro_wav,
)
from .template_topology import evaluate_template_topology

log = logging.getLogger(__name__)

BLANK_STUDIOPRO_INSTANCE_ID = "studiopro_blank"
BLANK_STUDIOPRO_DISPLAY_NAME = "Blank Fender Studio Pro Project"
_BLANK_FOLDER_PREFIX = "__studiopro_blank_folder__:"
_AUDIO_EXTS = frozenset({".wav", ".wave", ".aif", ".aiff", ".flac", ".mp3", ".m4a", ".ogg", ".caf"})
_BITDEPTH_TEXT_TO_INT: dict[str, int] = {
    "16-bit": 16,
    "24-bit": 24,
    "32-bit": 32,
    "32-bit float": 32,
    "64-bit": 64,
    "64-bit float": 64,
}


@dataclass(frozen=True)
class _StudioProLeafRecord:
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
class _StudioProTemplateAddCtx:
    main_out: str
    doc_path_str: str
    sentinel_by_tid: Mapping[str, str]
    folder_by_id: Mapping[str, Mapping[str, Any]]
    vca_bindings: Mapping[str, StudioProFolderVcaBinding]


@dataclass(frozen=True)
class _PlacedStudioProTrack:
    rec: _StudioProLeafRecord
    clips_created: int
    clip_end_seconds: float
    channel_uid: str = ""


@dataclass
class _StudioProMediaContext:
    staged_media_dir: Path
    final_media_dir: Path
    project_sr: int
    used_names_lc: set[str]
    staged_by_src: dict[str, StagedStudioProWav]
    clip_warnings: list[tuple[str, float]]
    project_bd: int = 24


def _safe_blank_bus_folder_name(raw_name: str, used_lc: set[str]) -> str:
    clean = (raw_name or "").strip() or "Tracks"
    if clean.lower() in ("main", "master"):
        clean = f"{clean} (Bus)"
    cand = clean
    suffix = 2
    while cand.lower() in used_lc:
        cand = f"{clean} ({suffix})"
        suffix += 1
    used_lc.add(cand.lower())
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
    """Synthesize virtual top-level Bus Folder descriptors from active SessionPrep groups."""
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
    used_bus_lc: set[str] = {"main", "master"}
    folders: list[dict[str, Any]] = []
    for idx, nm in enumerate(names):
        safe_nm = _safe_blank_bus_folder_name(nm, used_bus_lc)
        folders.append({
            "id": f"{_BLANK_FOLDER_PREFIX}{nm}",
            "name": safe_nm,
            "group_name": nm,
            "folder_type": "routing",
            "index": idx,
            "parent_id": None,
            "bus_name": safe_nm,
            "has_direct_bus": True,
            "is_blank_auto": True,
        })
    return folders


class StudioProDawProcessor(DawProcessor):
    """Offline Fender Studio Pro (``.song``) DAW processor for Mix Templates and Blank Projects."""

    id: str = "studiopro"
    name: str = "Fender Studio Pro"
    fader_ceiling_db: float = STUDIOPRO_FADER_MAX_DB
    output_kind: str = "folder"
    output_file_filter: str = ""
    output_dialog_title: str = "Select Parent Folder for Fender Studio Pro Song"

    def __init__(
        self,
        *,
        instance_id: str | None = None,
        template_name: str = "",
        template_path: str = "",
        fader_ceiling_db: float = STUDIOPRO_FADER_MAX_DB,
        is_blank_project: bool = False,
    ) -> None:
        self.id = instance_id or "studiopro"
        self._template_name = template_name or (BLANK_STUDIOPRO_DISPLAY_NAME if is_blank_project else "")
        self._template_path = "" if is_blank_project else (template_path or "").strip()
        self._is_blank_project = bool(is_blank_project)
        raw_ceil = float(fader_ceiling_db) if math.isfinite(fader_ceiling_db) else STUDIOPRO_FADER_MAX_DB
        self.fader_ceiling_db = max(0.0, min(STUDIOPRO_FADER_MAX_DB, raw_ceil))
        self.name = f"Fender Studio Pro \u2013 {self._template_name}" if self._template_name else "Fender Studio Pro"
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
            return ("studiopro", "blank")
        return ("studiopro", os.path.normcase(os.path.abspath(self._template_path)) if self._template_path else self.id)

    @classmethod
    def config_params(cls) -> list[ParamSpec]:
        return super().config_params() + studiopro_config_params() + studiopro_strip_silence_config_params()

    @classmethod
    def create_instances(cls, flat_config: dict[str, Any]) -> list[StudioProDawProcessor]:
        """Expand configured ``studiopro_templates`` plus optional zero-donor Blank Project."""
        instances: list[StudioProDawProcessor] = []
        raw_templates = flat_config.get("studiopro_templates", [])
        if isinstance(raw_templates, list):
            for idx, item in enumerate(raw_templates):
                if not isinstance(item, Mapping):
                    continue
                tpath = str(item.get("template_path") or item.get("path") or "").strip()
                tname = str(item.get("name", "") or "").strip() or (Path(tpath).stem if tpath else f"Template {idx + 1}")
                if not tpath:
                    continue
                raw_ceil = item.get("fader_ceiling_db", STUDIOPRO_FADER_MAX_DB)
                try:
                    ceiling = STUDIOPRO_FADER_MAX_DB if isinstance(raw_ceil, bool) else float(raw_ceil)
                    if not math.isfinite(ceiling):
                        ceiling = STUDIOPRO_FADER_MAX_DB
                except (TypeError, ValueError):
                    ceiling = STUDIOPRO_FADER_MAX_DB
                instances.append(cls(
                    instance_id=f"studiopro_{idx}",
                    template_name=tname,
                    template_path=tpath,
                    fader_ceiling_db=ceiling,
                    is_blank_project=False,
                ))
        if flat_config.get("studiopro_enable_blank_project", True):
            instances.append(cls(
                instance_id=BLANK_STUDIOPRO_INSTANCE_ID,
                template_name=BLANK_STUDIOPRO_DISPLAY_NAME,
                template_path="",
                fader_ceiling_db=STUDIOPRO_FADER_MAX_DB,
                is_blank_project=True,
            ))
        return instances

    def configure(self, config: dict[str, Any]) -> None:
        saved = config.get(f"{self.id}_enabled")
        if saved is None:
            config[f"{self.id}_enabled"] = config.get("studiopro_enabled", True)
        super().configure(config)
        self._project_dir = str(config.get("studiopro_project_dir", "") or "")
        self._strip_scope = str(
            config.get("studiopro_strip_scope", STRIP_SCOPE_GROUP_OPT_IN) or STRIP_SCOPE_GROUP_OPT_IN
        )
        self._strip_params = StripSilenceParams.from_mapping(config, prefix="studiopro_strip_")

    # ── Audit & Connectivity ───────────────────────────────────────────

    def audit_template(
        self,
        session: SessionContext | None = None,
        *,
        config: dict[str, Any] | None = None,
    ) -> StudioProTemplateAudit:
        cfg = config if config is not None else ((session.config or {}) if session is not None else {})
        rates: list[int] = []
        depths: list[int] = []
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
                        bd = _BITDEPTH_TEXT_TO_INT.get((tc.bitdepth or "").strip().lower())
                        if bd is not None:
                            depths.append(bd)
                        if tc.channels and tc.channels > 0:
                            chans.append(int(tc.channels))
        return audit_studiopro_template(
            self._template_path,
            is_blank_project=self._is_blank_project,
            trim_plugin=normalize_studiopro_trim_plugin(cfg.get("studiopro_trim_plugin")),
            stage_bus_faders=bool(cfg.get("studiopro_stage_bus_faders", True)),
            track_sample_rates=tuple(rates),
            track_bit_depths=tuple(depths),
            track_channel_counts=tuple(chans),
        )

    def check_connectivity(self) -> tuple[bool, str]:
        audit = self.audit_template()
        self._connected = audit.is_valid
        if not audit.is_valid:
            return False, "; ".join(audit.errors) or "Fender Studio Pro template is not ready."
        if self._is_blank_project:
            return True, "Blank Fender Studio Pro Project ready (zero-donor)."
        return True, f"Fender Studio Pro template ready ({os.path.basename(self._template_path)})."

    # ── Fetch & Output Paths ───────────────────────────────────────────

    def fetch(
        self,
        session: SessionContext,
        *,
        ignore_cache: bool = False,
    ) -> SessionContext:
        prev = session.daw_state.get(self.id, {})
        prev_assigned = frozenset((prev.get("assignments") or {}).values())
        if self._is_blank_project:
            folders = _blank_project_folders(session)
        else:
            song = songlib.SongSession.open(self._template_path)
            folders = collect_studiopro_assignable_folders(song, preserve_bus_ids=prev_assigned)

        valid_ids = {f["id"] for f in folders}
        assignments = {eid: fid for eid, fid in (prev.get("assignments") or {}).items() if fid in valid_ids}
        old_order = prev.get("track_order") or {}
        track_order = {
            fid: [eid for eid in eids if assignments.get(eid) == fid]
            for fid, eids in old_order.items()
            if fid in valid_ids
        }
        track_order = {fid: eids for fid, eids in track_order.items() if eids}
        new_state: StudioProDawState = {"folders": folders, "assignments": assignments}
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
            else (self._template_name or "studiopro_session")
        )
        return "".join(c if c.isalnum() or c in " _-" else "_" for c in raw).strip() or "studiopro_session"

    def output_path_in_dir(self, parent_dir: str, session: SessionContext) -> str:
        """Compute ``<parent_dir>/<ProjectName>/<ProjectName>.song``."""
        base = parent_dir.strip()
        safe = self._safe_project_stem(session)
        filename = f"{safe}.song"
        return os.path.join(base, safe, filename) if base else filename

    def default_output_path(self, session: SessionContext) -> str:
        """Compute default ``<OutputDir>/<ProjectName>/<ProjectName>.song`` path."""
        base_dir = self._project_dir.strip()
        if not base_dir:
            source_dir = session.config.get("_source_dir", "")
            output_folder = session.config.get("_output_folder", "sp_02_prepared")
            base_dir = os.path.join(source_dir, output_folder) if source_dir else ""
        return self.output_path_in_dir(base_dir, session)

    # ── Stage Options & Leaf Resolution ────────────────────────────────

    def _stage_options_from_session(self, session: SessionContext) -> StudioProStageOptions:
        cfg = session.config or {}
        s_state = session.daw_state.get(self.id, {})
        overrides = s_state.get("bus_fader_overrides")
        bus_out_ovr = s_state.get("bus_outlier_overrides")
        raw_method = cfg.get("studiopro_track_gain_method")
        if raw_method is None:
            raw_method = cfg.get("studiopro_gain_mode")
        raw_mode = normalize_studiopro_gain_mode(raw_method)
        eff_mode = resolve_effective_gain_mode(raw_mode, gain_staging_mode=session.effective_gain_staging_mode())
        eff_insert_trim = eff_mode in (GAIN_MODE_TRIM_AND_FADER, GAIN_MODE_TRIM_UNITY)
        return StudioProStageOptions(
            gain_mode=eff_mode,
            insert_track_trim=eff_insert_trim,
            trim_plugin=normalize_studiopro_trim_plugin(cfg.get("studiopro_trim_plugin")),
            apply_trim_gain=bool(cfg.get("studiopro_apply_trim_gain", True)),
            stage_bus_faders=bool(cfg.get("studiopro_stage_bus_faders", True)),
            auto_route_folders=bool(cfg.get("studiopro_auto_route_folders", True)),
            remove_empty_folders=bool(cfg.get("studiopro_remove_empty_folders", True)),
            apply_track_colors=bool(cfg.get("studiopro_apply_track_colors", True)),
            link_template_vcas=bool(cfg.get("studiopro_link_template_vcas", True)),
            fader_ceiling_db=float(self.fader_ceiling_db),
            bus_fader_overrides=dict(overrides) if isinstance(overrides, dict) else None,
            bus_outlier_overrides=dict(bus_out_ovr) if isinstance(bus_out_ovr, dict) else None,
        )

    def _effective_strip_settings(
        self, session: SessionContext
    ) -> tuple[str, StripSilenceParams, dict[str, Any] | None]:
        cfg = session.config or {}
        scope = str(cfg.get("studiopro_strip_scope", self._strip_scope) or STRIP_SCOPE_GROUP_OPT_IN)
        merged = {f"studiopro_strip_{k}": v for k, v in self._strip_params.to_dict().items()}
        for k, v in cfg.items():
            if isinstance(k, str) and k.startswith("studiopro_strip_"):
                merged[k] = v
        params = StripSilenceParams.from_mapping(merged, prefix="studiopro_strip_")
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
            if resolve_studiopro_track_strip(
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
        dec = resolve_studiopro_track_strip(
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
        opts: StudioProStageOptions,
        results: list[DawCommandResult],
        *,
        compute_strips: bool,
        used_names_lc: set[str],
    ) -> list[_StudioProLeafRecord]:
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
                plan = resolve_studiopro_track_staging(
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
        records: list[_StudioProLeafRecord] = []
        for eid, fid, fdict, entry, out_tc, plan in staged:
            strip_res = self._resolve_one_strip(
                session, eid, entry.group or out_tc.group or "", plan,
                envelopes=envelopes, scope=scope, base_params=base_params, strip_ov=strip_ov,
            ) if compute_strips else None
            raw_name = (entry.daw_track_name or "").strip() or (out_tc.filename or "").strip() or "Track"
            tname = _dedup_name(_strip_known_audio_ext(raw_name), used_names_lc)
            color = self._resolve_group_color(entry.group, session) if opts.apply_track_colors else None
            records.append(_StudioProLeafRecord(
                entry_id=eid, folder_id=fid, folder_name=str(fdict.get("name", "")),
                folder_dict=fdict, track_name=tname, entry=entry, out_tc=out_tc,
                plan=plan, strip_res=strip_res, color_hex=color,
            ))
        return records

    @staticmethod
    def _record_audio_formats(records: list[_StudioProLeafRecord]) -> tuple[list[int], list[int]]:
        rates: list[int] = []
        depths: list[int] = []
        sub_to_bits = {"PCM_16": 16, "PCM_24": 24, "PCM_32": 32, "FLOAT": 32, "DOUBLE": 64}
        for rec in records:
            sr = 0
            bd: int | None = None
            if rec.plan.filepath and os.path.isfile(rec.plan.filepath):
                try:
                    info = sf.info(rec.plan.filepath)
                    sr = int(info.samplerate)
                    bd = sub_to_bits.get(str(info.subtype).upper())
                except Exception:
                    sr = 0
            if sr <= 0 and rec.out_tc.samplerate:
                sr = int(rec.out_tc.samplerate)
            if bd is None and rec.out_tc.bitdepth:
                bd = _BITDEPTH_TEXT_TO_INT.get(rec.out_tc.bitdepth.strip().lower())
            if sr > 0:
                rates.append(sr)
            if bd is not None:
                depths.append(bd)
        return rates, depths

    # ── Pure Offline Signal Flow Preview ───────────────────────────────

    def _build_blank_preview_map(
        self, records: list[_StudioProLeafRecord], opts: StudioProStageOptions
    ) -> StudioProMixerMap:
        tracks: list[MixerTrack] = []
        bus_by_folder: dict[str, str] = {}
        name_by_folder: dict[str, str] = {}
        used_bus_lc: set[str] = {"main", "master"}
        donor = studiopro_donor_trim_info(opts.trim_plugin)
        idx = 0
        for rec in records:
            if rec.folder_id not in bus_by_folder:
                bid = f"__studiopro_blank_bus_{len(bus_by_folder) + 1}"
                safe_fname = _safe_blank_bus_folder_name(rec.folder_name, used_bus_lc)
                bus_by_folder[rec.folder_id] = bid
                name_by_folder[rec.folder_id] = safe_fname
                tracks.append(MixerTrack(
                    name=safe_fname, track_type="RoutingFolder", format="Stereo", index=idx,
                    input_bus=bid, input_is_bus=True, output_bus=STUDIOPRO_MAIN_BUS_ID,
                    volume_db=0.0, slot_a_trim=donor if (opts.apply_trim_gain and donor.pre_slot_a) else None,
                ))
                idx += 1
            fmt = "Stereo" if (rec.out_tc.channels and rec.out_tc.channels >= 2) else "Mono"
            out_bus = bus_by_folder[rec.folder_id] if opts.auto_route_folders else STUDIOPRO_MAIN_BUS_ID
            tracks.append(MixerTrack(
                name=rec.track_name, track_type="Audio", format=fmt, index=idx,
                input_bus=None, input_is_bus=False, output_bus=out_bus,
                parent_folder=name_by_folder[rec.folder_id], volume_db=rec.plan.fader_db,
                pan_left=0.0 if fmt == "Mono" else None,
            ))
            idx += 1
        tracks.append(MixerTrack(
            name="Main", track_type="Master", format="Stereo", index=idx,
            input_bus=None, input_is_bus=False, output_bus=STUDIOPRO_MAIN_BUS_ID, volume_db=0.0,
        ))
        rates, _depths = self._record_audio_formats(records)
        eff_sr = resolve_target_studiopro_samplerate(rates, template_sr=48000, has_existing_audio=False)
        dmap = {"Mono": donor, "Stereo": donor} if opts.apply_trim_gain else None
        policy = studiopro_trim_policy(opts.trim_plugin, apply_trim_gain=opts.apply_trim_gain)
        return StudioProMixerMap(
            mixer=MixerSession(
                sample_rate=eff_sr,
                tracks=tuple(tracks),
                donor_trim_by_format=dmap,
                trim_policy=policy,
            ),
            pan_law_db=STUDIOPRO_DEFAULT_PAN_LAW_DB,
        )

    @staticmethod
    def _read_song_xml_safe(song_bytes: bytes | None = None, song_path: str = "") -> str | None:
        try:
            raw = song_bytes if song_bytes is not None else (Path(song_path).read_bytes() if song_path and os.path.isfile(song_path) else None)
            if not raw:
                return None
            buf = SongBuffer.from_bytes(raw)
            return buf.read_text("Song/song.xml") if buf.has_entry("Song/song.xml") else None
        except Exception:
            return None

    def _prune_preview_tracks(
        self,
        tracks: list[MixerTrack],
        song: songlib.SongSession,
        mmap: StudioProMixerMap,
        records: list[_StudioProLeafRecord],
        opts: StudioProStageOptions,
        *,
        song_xml: str | None = None,
    ) -> list[MixerTrack]:
        snap = extract_studiopro_snapshot_from_session(song, self._template_path, song_xml=song_xml)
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
        uid_to_nid: dict[str, str] = {}
        for trk in song.tracks:
            if trk.tag == "FolderTrack" and trk.channel_id:
                uid_to_nid[trk.channel_id.lower()] = f"folder:{trk.track_id or trk.index}"
        for ch in song.channels:
            if ch.uid:
                uid_to_nid.setdefault(ch.uid.lower(), f"bus:{ch.uid}")
        return [
            mt for mt in tracks
            if uid_to_nid.get((mmap.channel_uid_by_name.get(mt.name) or "").lower()) not in dropped_nids
        ]

    def _build_template_preview_map(
        self,
        song: songlib.SongSession,
        records: list[_StudioProLeafRecord],
        opts: StudioProStageOptions,
    ) -> StudioProMixerMap:
        tpl_sr = int(song.info.sample_rate or 48000)
        rates, _depths = self._record_audio_formats(records)
        eff_sr = resolve_target_studiopro_samplerate(
            rates, template_sr=tpl_sr, has_existing_audio=song_has_existing_audio(song)
        )
        song_xml = self._read_song_xml_safe(song_path=self._template_path)
        mmap = studiopro_to_mixer_session(
            song, sample_rate=eff_sr, trim_plugin=opts.trim_plugin, apply_trim_gain=opts.apply_trim_gain
        )
        vca_bindings = (
            discover_studiopro_folder_vcas(song, song_xml, auto_route_folders=opts.auto_route_folders)
            if opts.link_template_vcas
            else {}
        )
        vca_chain = _compute_vca_chain_state(song) if vca_bindings else {}
        tracks = list(mmap.mixer.tracks)
        if opts.remove_empty_folders:
            tracks = self._prune_preview_tracks(tracks, song, mmap, records, opts, song_xml=song_xml)
        idx = len(tracks)
        for rec in records:
            target_name = mmap.folder_id_to_track_name.get(rec.folder_id) if opts.auto_route_folders else None
            out_bus = mmap.bus_id_by_track_name.get(target_name) if target_name else STUDIOPRO_MAIN_BUS_ID
            vca_bind = vca_bindings.get(rec.folder_id)
            vca_off, vca_mut = (
                studiopro_vca_effective_state(song, vca_bind.vca_uid, vca_chain_state=vca_chain)
                if vca_bind is not None
                else (0.0, False)
            )
            fmt = "Stereo" if (rec.out_tc.channels and rec.out_tc.channels >= 2) else "Mono"
            tracks.append(MixerTrack(
                name=rec.track_name, track_type="Audio", format=fmt, index=idx,
                input_bus=None, input_is_bus=False, output_bus=out_bus or STUDIOPRO_MAIN_BUS_ID,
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
        used_names: set[str] = {"main", "master"}
        tpl_song: songlib.SongSession | None = None
        if self._is_blank_project:
            used_names |= {
                str(f.get("name", "")).strip().lower()
                for f in s_state.get("folders", [])
                if isinstance(f, Mapping) and str(f.get("name", "")).strip()
            }
        else:
            tpl_song = songlib.SongSession.open(self._template_path)
            used_names |= {t.name.strip().lower() for t in tpl_song.tracks if t.name}
            used_names |= {(c.label or c.name).strip().lower() for c in tpl_song.channels if c.label or c.name}
        scratch: list[DawCommandResult] = []
        records = self._resolve_leaf_records(session, opts, scratch, compute_strips=False, used_names_lc=used_names)
        if not records:
            return None
        mmap = (
            self._build_blank_preview_map(records, opts)
            if tpl_song is None
            else self._build_template_preview_map(tpl_song, records, opts)
        )
        leaf_entries = {r.track_name.lower(): (r.plan.filepath, r.plan) for r in records}
        leaf_gains = {
            r.track_name.lower(): (r.plan.clip_gain_db, r.plan.fader_db, r.plan.baked_gain_db, r.plan.trim_gain_db)
            for r in records
        }
        leaf_tracks = {r.track_name: r.out_tc for r in records}
        return run_studiopro_signal_flow(
            mmap, session, leaf_entries, leaf_gains, opts,
            leaf_tracks=leaf_tracks, progress_cb=progress_cb, cancel_cb=cancel_cb,
        )

    # ── Song Building, Template Patching & Bus Convergence ─────────────

    @staticmethod
    def _stage_leaf_clips(
        rec: _StudioProLeafRecord,
        media: _StudioProMediaContext,
    ) -> tuple[tuple[songlib.SongClipSpec, ...], float]:
        if rec.strip_res is not None and not rec.strip_res.regions:
            return (), 0.0
        staged = stage_studiopro_wav(
            Path(rec.plan.filepath),
            media.staged_media_dir,
            media.final_media_dir,
            target_sr=media.project_sr,
            target_bit_depth=media.project_bd,
            used_names_lc=media.used_names_lc,
            staged_by_src=media.staged_by_src,
        )
        if staged.clipped_peak > 1.0:
            media.clip_warnings.append((rec.track_name, staged.clipped_peak))
        clips = build_studiopro_clip_specs(
            rec.track_name, staged, clip_gain_db=rec.plan.clip_gain_db, strip_res=rec.strip_res
        )
        max_end = max(
            ((c.start_seconds or 0.0) + (c.length_seconds or 0.0) for c in clips),
            default=0.0,
        )
        return clips, max_end

    @staticmethod
    def _leaf_trim_kwargs(rec: _StudioProLeafRecord, opts: StudioProStageOptions) -> tuple[float, tuple[songlib.SongInsertSpec, ...]]:
        if not opts.insert_track_trim:
            return 0.0, ()
        trim_db = clamp_studiopro_trim_db(rec.plan.trim_gain_db) if opts.apply_trim_gain else 0.0
        if opts.trim_plugin == TRIM_PLUGIN_MIXTOOL:
            return 0.0, (build_mixtool_insert_spec(trim_db),)
        return trim_db, ()

    @staticmethod
    def _bind_placed_channel_uids(
        song_bytes: bytes,
        placed: list[_PlacedStudioProTrack],
        existing_uids_lc: set[str],
    ) -> list[_PlacedStudioProTrack]:
        song = songlib.SongSession.from_bytes(song_bytes)
        new_audio = [
            (ch, ch.uid) for ch in song.channels
            if ch.kind == "AudioTrackChannel" and ch.uid and ch.uid.lower() not in existing_uids_lc
        ]
        if len(new_audio) == len(placed):
            return [replace(item, channel_uid=uid) for item, (_ch, uid) in zip(placed, new_audio)]
        by_name: dict[str, list[str]] = {}
        for ch, uid in new_audio:
            key = (ch.label or ch.name or "").strip().lower()
            if key:
                by_name.setdefault(key, []).append(uid)
        out: list[_PlacedStudioProTrack] = []
        for item in placed:
            cands = by_name.get(item.rec.track_name.strip().lower())
            uid = cands.pop(0) if cands else ""
            out.append(replace(item, channel_uid=uid))
        return out

    @staticmethod
    def _duplicate_folder_sentinels(tpl_song: songlib.SongSession) -> tuple[dict[str, str], dict[str, str]]:
        counts: dict[str, int] = {}
        folders = [t for t in tpl_song.tracks if t.tag == "FolderTrack" and t.track_id]
        for trk in folders:
            key = (trk.name or "").strip().lower()
            counts[key] = counts.get(key, 0) + 1
        sentinels: dict[str, str] = {}
        originals: dict[str, str] = {}
        for idx, trk in enumerate(folders):
            key = (trk.name or "").strip().lower()
            if counts.get(key, 0) > 1 and trk.track_id:
                tid_lc = trk.track_id.lower()
                sentinels[tid_lc] = f"__sp_folder_{idx}_{trk.track_id}__"
                originals[tid_lc] = trk.name
        return sentinels, originals

    @staticmethod
    def _stage_existing_template_media(
        tpl_song: songlib.SongSession,
        template_path: str,
        media: _StudioProMediaContext,
        editor: songlib.SongSessionEditor,
    ) -> None:
        tpl_dir = Path(template_path).parent if template_path else None
        copied_by_src: dict[str, str] = {}
        for clip in tpl_song.media:
            if not clip.media_id or not clip.file_path:
                continue
            raw_p = Path(clip.file_path)
            cand: Path | None = None
            if raw_p.is_absolute():
                if raw_p.is_file():
                    cand = raw_p
            elif tpl_dir is not None:
                rel_cand = tpl_dir / raw_p
                if rel_cand.is_file():
                    cand = rel_cand
            if cand is None and tpl_dir is not None:
                alt = tpl_dir / "Media" / raw_p.name
                if alt.is_file():
                    cand = alt
            if cand is None:
                media.used_names_lc.add(raw_p.name.lower())
                continue
            src_key = os.path.normcase(os.path.realpath(str(cand)))
            final_clip = copied_by_src.get(src_key)
            if final_clip is None:
                media.staged_media_dir.mkdir(parents=True, exist_ok=True)
                dst_name = cand.name
                stem, suf = cand.stem, cand.suffix
                idx = 2
                while dst_name.lower() in media.used_names_lc:
                    dst_name = f"{stem}_{idx}{suf}"
                    idx += 1
                media.used_names_lc.add(dst_name.lower())
                shutil.copy2(cand, media.staged_media_dir / dst_name)
                final_clip = canonical_project_path(
                    media.final_media_dir.parent, media.final_media_dir.name, dst_name
                ).as_posix()
                copied_by_src[src_key] = final_clip
            editor.relink_clip(media_id=clip.media_id, new_path=final_clip)

    @staticmethod
    def _expand_folder_chain(
        start_fid: str,
        folder_by_id: Mapping[str, Mapping[str, Any]],
        sentinel_by_tid: Mapping[str, str],
        expanded_ids: set[str],
        editor: songlib.SongSessionEditor,
    ) -> None:
        cur_fid: str | None = start_fid
        visited: set[str] = set()
        while cur_fid and cur_fid not in visited:
            visited.add(cur_fid)
            fd = folder_by_id.get(cur_fid)
            if not fd:
                break
            if cur_fid not in expanded_ids:
                expanded_ids.add(cur_fid)
                tid_lc = str(fd.get("track_id") or "").lower()
                target_name = sentinel_by_tid.get(tid_lc) or str(fd.get("name") or "")
                if target_name:
                    editor.set_folder_expanded(target_name, expanded=True)
            nxt = fd.get("parent_id")
            cur_fid = str(nxt) if nxt else None

    def _build_blank_song_bytes(
        self,
        session: SessionContext,
        records: list[_StudioProLeafRecord],
        opts: StudioProStageOptions,
        media: _StudioProMediaContext,
        *,
        project_bd: int,
        final_song_path: Path,
        progress: StageProgress | None = None,
    ) -> tuple[bytes, list[_PlacedStudioProTrack]]:
        title = self._safe_project_stem(session)
        b = songlib.SongSessionBuilder(
            title=title, sample_rate=media.project_sr, bit_depth=project_bd, tempo_bpm=120.0,
        )
        grouped: list[tuple[str, str, str, list[_StudioProLeafRecord]]] = []
        g_index: dict[str, int] = {}
        used_bus_lc: set[str] = {"main", "master"}
        for rec in records:
            gi = g_index.get(rec.folder_id)
            if gi is None:
                safe_gname = _safe_blank_bus_folder_name(rec.folder_name, used_bus_lc)
                orig_grp = str(rec.folder_dict.get("group_name") or rec.folder_name)
                g_index[rec.folder_id] = len(grouped)
                grouped.append((rec.folder_id, safe_gname, orig_grp, [rec]))
            else:
                grouped[gi][3].append(rec)

        placed: list[_PlacedStudioProTrack] = []
        max_end_sec = 0.0
        total_rec = max(1, len(records))
        staged_idx = 0
        for _fid, gname, orig_grp, grecs in grouped:
            gcolor = self._resolve_group_color(orig_grp, session) if opts.apply_track_colors else None
            b.add_bus_folder(gname, color=gcolor, expanded=True, output_name="Main")
            for rec in grecs:
                if progress is not None:
                    progress.step(0.15, 0.55, staged_idx, total_rec, f"Staging audio ({staged_idx + 1}/{total_rec}): {rec.track_name}\u2026")
                clips, clip_end = self._stage_leaf_clips(rec, media)
                staged_idx += 1
                max_end_sec = max(max_end_sec, clip_end)
                fmt = "Stereo" if (rec.out_tc.channels and rec.out_tc.channels >= 2) else "Mono"
                in_gain, inserts = self._leaf_trim_kwargs(rec, opts)
                b.add_audio_track(
                    rec.track_name,
                    format=fmt,
                    volume_db=clamp_studiopro_fader_db(rec.plan.fader_db, ceiling_db=opts.fader_ceiling_db),
                    input_gain_db=in_gain,
                    output_name=gname if opts.auto_route_folders else "Main",
                    color=rec.color_hex,
                    parent_folder=gname,
                    clips=clips,
                    inserts=inserts,
                )
                placed.append(_PlacedStudioProTrack(rec=rec, clips_created=len(clips), clip_end_seconds=clip_end))

        if progress is not None:
            progress.emit(0.60, f"Assembling Fender Studio Pro song ({len(placed)} tracks)\u2026")
        base_spec = b.to_spec()
        final_spec = replace(
            base_spec,
            length_seconds=max(base_spec.length_seconds, round(max_end_sec + 16.0, 2)),
            document_path=canonical_project_path(final_song_path.parent, final_song_path.name).as_posix(),
        )
        song_bytes = songlib.build_song_bytes_from_spec(final_spec)
        return song_bytes, self._bind_placed_channel_uids(song_bytes, placed, set())

    @staticmethod
    def _finalize_patched_template_bytes(
        raw_bytes: bytes,
        placed: list[_PlacedStudioProTrack],
        *,
        existing_uids_lc: set[str],
        orig_by_tid: Mapping[str, str],
        auto_route_folders: bool,
        remove_empty_folders: bool,
        max_end_sec: float,
        tempo_bpm: float,
    ) -> tuple[bytes, list[_PlacedStudioProTrack], int, int, int]:
        out_bytes = rename_folder_tracks_by_id(raw_bytes, orig_by_tid) if orig_by_tid else raw_bytes
        bound = StudioProDawProcessor._bind_placed_channel_uids(out_bytes, placed, existing_uids_lc)
        retarget_map = {
            item.channel_uid: (
                str(item.rec.folder_dict.get("bus_channel_uid")),
                str(item.rec.folder_dict.get("bus_name")),
            )
            for item in bound
            if auto_route_folders
            and item.channel_uid
            and item.rec.folder_dict.get("bus_channel_uid")
            and item.rec.folder_dict.get("bus_name")
        }
        if retarget_map:
            out_bytes = retarget_channel_destinations_by_uid(out_bytes, retarget_map)
        pruned_folders, pruned_buses, pruned_vcas = 0, 0, 0
        if remove_empty_folders:
            out_bytes, pruned_folders, pruned_buses, pruned_vcas = prune_empty_folders_buses_and_vcas_exact(out_bytes)
        if max_end_sec > 0.0:
            out_bytes = extend_song_length_seconds(
                out_bytes, round(max_end_sec + 16.0, 2), tempo_bpm=tempo_bpm
            )
        check = verify_song_archive(out_bytes)
        if not check.is_valid:
            raise RuntimeError("; ".join(check.errors[:3]) or "Patched template archive verification failed")
        return out_bytes, bound, pruned_folders, pruned_buses, pruned_vcas

    @staticmethod
    def _record_vca_link_commands(
        vca_members: Mapping[tuple[str, str], list[str]],
        results: list[DawCommandResult],
    ) -> None:
        for (folder_name, vca_name), members in vca_members.items():
            results.append(DawCommandResult(
                DawCommand("link_vca", vca_name, {"folder": folder_name, "members": members}),
                True,
            ))

    def _add_template_leaf_tracks(
        self,
        editor: songlib.SongSessionEditor,
        records: list[_StudioProLeafRecord],
        opts: StudioProStageOptions,
        media: _StudioProMediaContext,
        ctx: _StudioProTemplateAddCtx,
        results: list[DawCommandResult],
        progress: StageProgress | None = None,
    ) -> tuple[list[_PlacedStudioProTrack], float]:
        placed: list[_PlacedStudioProTrack] = []
        vca_members: dict[tuple[str, str], list[str]] = {}
        expanded_ids: set[str] = set()
        max_end_sec = 0.0
        total_rec = max(1, len(records))
        for idx, rec in enumerate(records):
            if progress is not None:
                progress.step(0.15, 0.55, idx, total_rec, f"Staging audio ({idx + 1}/{total_rec}): {rec.track_name}\u2026")
            clips, clip_end = self._stage_leaf_clips(rec, media)
            max_end_sec = max(max_end_sec, clip_end)
            fmt = "Stereo" if (rec.out_tc.channels and rec.out_tc.channels >= 2) else "Mono"
            in_gain, inserts = self._leaf_trim_kwargs(rec, opts)
            is_folder = rec.folder_id.startswith("folder:")
            tid_lc = str(rec.folder_dict.get("track_id") or "").lower()
            parent_folder = (ctx.sentinel_by_tid.get(tid_lc) or rec.folder_name) if is_folder else None
            bus_name = str(rec.folder_dict.get("bus_name") or "").strip()
            vca_bind = ctx.vca_bindings.get(rec.folder_id)
            editor.add_audio_track(
                rec.track_name, format=fmt,
                volume_db=clamp_studiopro_fader_db(rec.plan.fader_db, ceiling_db=opts.fader_ceiling_db),
                input_gain_db=in_gain,
                output_name=bus_name if (opts.auto_route_folders and bus_name) else ctx.main_out,
                vca_parent=(vca_bind.vca_lookup_name or vca_bind.vca_name) if vca_bind is not None else None,
                color=rec.color_hex, parent_folder=parent_folder,
                clips=clips, inserts=inserts, document_path=ctx.doc_path_str,
            )
            if vca_bind is not None:
                vca_members.setdefault((rec.folder_name, vca_bind.vca_name), []).append(rec.track_name)
            placed.append(_PlacedStudioProTrack(rec=rec, clips_created=len(clips), clip_end_seconds=clip_end))
            if is_folder:
                self._expand_folder_chain(rec.folder_id, ctx.folder_by_id, ctx.sentinel_by_tid, expanded_ids, editor)
        self._record_vca_link_commands(vca_members, results)
        return placed, max_end_sec

    def _patch_template_song_bytes(
        self,
        tpl_song: songlib.SongSession,
        session: SessionContext,
        records: list[_StudioProLeafRecord],
        opts: StudioProStageOptions,
        media: _StudioProMediaContext,
        *,
        project_bd: int,
        final_song_path: Path,
        results: list[DawCommandResult],
        progress: StageProgress | None = None,
    ) -> tuple[bytes, list[_PlacedStudioProTrack], int, int, int]:
        tpl_sr, tpl_bd = int(tpl_song.info.sample_rate or 48000), int(tpl_song.info.bit_depth or 24)
        existing_uids_lc = {c.uid.lower() for c in tpl_song.channels if c.uid}
        main_out = next(
            ((c.label or c.name).strip() for c in tpl_song.channels if c.kind == "AudioOutputChannel" and (c.label or c.name or "").strip()),
            "Main",
        )
        sentinel_by_tid, orig_by_tid = self._duplicate_folder_sentinels(tpl_song)
        tpl_bytes = Path(self._template_path).read_bytes()
        vca_bindings: dict[str, StudioProFolderVcaBinding] = (
            discover_studiopro_folder_vcas(
                tpl_song, self._read_song_xml_safe(song_bytes=tpl_bytes), auto_route_folders=opts.auto_route_folders,
            )
            if opts.link_template_vcas
            else {}
        )
        work_bytes = rename_folder_tracks_by_id(tpl_bytes, sentinel_by_tid) if sentinel_by_tid else tpl_bytes
        editor = songlib.SongSessionEditor.from_bytes(work_bytes)
        doc_path_str = canonical_project_path(final_song_path.parent, final_song_path.name).as_posix()
        editor.set_document_path(doc_path_str)
        editor.set_metainfo("Document:Title", self._safe_project_stem(session))
        if media.project_sr != tpl_sr or project_bd != tpl_bd:
            editor.set_session_audio_format(sample_rate=media.project_sr, bit_depth=project_bd)
            results.append(DawCommandResult(
                DawCommand("set_project_samplerate", final_song_path.name, {
                    "from_sr": tpl_sr, "to_sr": media.project_sr, "bit_depth": project_bd,
                }),
                True,
            ))
        self._stage_existing_template_media(tpl_song, self._template_path, media, editor)
        folder_by_id = {f["id"]: f for f in (session.daw_state.get(self.id, {}).get("folders") or [])}
        add_ctx = _StudioProTemplateAddCtx(
            main_out=main_out, doc_path_str=doc_path_str,
            sentinel_by_tid=sentinel_by_tid, folder_by_id=folder_by_id, vca_bindings=vca_bindings,
        )
        placed, max_end_sec = self._add_template_leaf_tracks(
            editor, records, opts, media, add_ctx, results, progress=progress,
        )
        if progress is not None:
            progress.emit(0.60, f"Assembling Fender Studio Pro song ({len(placed)} tracks)\u2026")
        patch_res = editor.to_result(verify=False)
        return self._finalize_patched_template_bytes(
            patch_res.output_bytes, placed,
            existing_uids_lc=existing_uids_lc, orig_by_tid=orig_by_tid,
            auto_route_folders=opts.auto_route_folders,
            remove_empty_folders=opts.remove_empty_folders,
            max_end_sec=max_end_sec,
            tempo_bpm=float(tpl_song.info.tempo_bpm or 120.0),
        )

    @staticmethod
    def _collect_leaf_updates(
        placed: list[_PlacedStudioProTrack],
        placed_mname: Mapping[str, str],
        uid_by_name: Mapping[str, str],
        graph: SignalFlowGraph,
        opts: StudioProStageOptions,
    ) -> tuple[dict[str, float], dict[str, float], dict[str, float], dict[str, float]]:
        faders: dict[str, float] = {}
        trims: dict[str, float] = {}
        clip_gains: dict[str, float] = {}
        final_faders: dict[str, float] = {}
        is_v13 = graph.solver_mode == "v13"
        allow_conv = opts.gain_mode in (GAIN_MODE_TRIM_AND_FADER, GAIN_MODE_CLIP_AND_FADER)
        for item in placed:
            rec = item.rec
            mname = placed_mname.get(rec.entry_id, rec.track_name)
            node = graph.nodes.get(mname)
            uid = item.channel_uid or uid_by_name.get(mname)
            eps = 1e-4 if (is_v13 and allow_conv and abs(rec.plan.baked_gain_db) < 1e-9) else 0.05
            if node is not None and is_v13 and allow_conv:
                if opts.insert_track_trim and opts.apply_trim_gain and uid and abs(node.leaf_trim_db - rec.plan.trim_gain_db) >= eps:
                    trims[uid] = node.leaf_trim_db
                elif (not opts.insert_track_trim) and abs(rec.plan.baked_gain_db) < 1e-9 and abs(node.clip_gain_db - rec.plan.clip_gain_db) >= eps and item.clips_created > 0:
                    clip_gains[uid or rec.track_name] = node.clip_gain_db
            if node is not None and abs(node.recommended_fader_db - rec.plan.fader_db) >= eps:
                if uid:
                    faders[uid] = node.recommended_fader_db
                final_faders[rec.entry_id] = node.recommended_fader_db
            else:
                final_faders[rec.entry_id] = rec.plan.fader_db
        return faders, trims, clip_gains, final_faders

    def _apply_bus_staging_and_convergence(
        self,
        song_bytes: bytes,
        session: SessionContext,
        placed: list[_PlacedStudioProTrack],
        opts: StudioProStageOptions,
        results: list[DawCommandResult],
        *,
        project_sr: int,
        progress: StageProgress | None = None,
    ) -> tuple[bytes, SignalFlowGraph, dict[str, float]]:
        song = songlib.SongSession.from_bytes(song_bytes)
        mmap = studiopro_to_mixer_session(
            song, sample_rate=project_sr, trim_plugin=opts.trim_plugin, apply_trim_gain=opts.apply_trim_gain
        )
        leaf_entries: dict[str, tuple[str, TrackStagingPlan]] = {}
        leaf_gains: dict[str, tuple[float, float, float, float]] = {}
        leaf_tracks: dict[str, TrackContext] = {}
        placed_mname: dict[str, str] = {}
        for item in placed:
            mname = (mmap.channel_name_by_uid.get(item.channel_uid.lower()) if item.channel_uid else None) or item.rec.track_name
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
        graph = run_studiopro_signal_flow(
            mmap, session, leaf_entries, leaf_gains, opts,
            leaf_tracks=leaf_tracks, strict_slot_a=True, progress_cb=sf_cb,
        )
        leaf_fader_updates, leaf_trim_updates, leaf_clip_gains, final_faders = self._collect_leaf_updates(
            placed, placed_mname, mmap.channel_uid_by_name, graph, opts,
        )
        if progress is not None:
            progress.emit(0.90, "Applying bus trims and faders\u2026")
        updated, trim_log, fader_log = apply_studiopro_bus_and_leaf_staging(
            song_bytes,
            song,
            mmap.channel_uid_by_name,
            recommended_trims=graph.recommended_slot_a_trims(),
            recommended_faders=graph.recommended_bus_faders(),
            leaf_fader_updates=leaf_fader_updates,
            leaf_trim_updates=leaf_trim_updates,
            leaf_clip_gains=leaf_clip_gains,
            trim_plugin=opts.trim_plugin,
            apply_trim_gain=opts.apply_trim_gain,
            fader_ceiling_db=opts.fader_ceiling_db,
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

    # ── Transfer Execution (Atomic <Project>/<Project>.song + Media/) ──

    def _normalize_output_song_path(self, session: SessionContext, output_path: str) -> Path:
        dest_song = Path(output_path)
        if dest_song.suffix.lower() != ".song":
            stem = self._safe_project_stem(session)
            dest_song = dest_song / stem / f"{stem}.song"
        return dest_song

    def validate_output_destination(
        self,
        session: SessionContext,
        output_path: str,
        *,
        replace_existing: bool = True,
    ) -> str | None:
        if not (output_path or "").strip():
            return None
        dest_song = self._normalize_output_song_path(session, output_path)
        return validate_project_destination(DestinationCheckSpec(
            output_path=dest_song,
            project_root=dest_song.parent,
            output_kind="folder",
            daw_label="Fender Studio Pro",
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
        dest_song = self._normalize_output_song_path(session, output_path)
        replace_existing = not session.config.get("_batch_transfer", False)
        err_msg = self.validate_output_destination(session, str(dest_song), replace_existing=replace_existing)
        if err_msg:
            return [DawCommandResult(DawCommand("save_project", str(dest_song), {}), False, err_msg)]
        opts = self._stage_options_from_session(session)
        results: list[DawCommandResult] = []
        progress = StageProgress(progress_cb)
        progress.emit(0.01, "Building Fender Studio Pro song\u2026")
        dest_dir = dest_song.parent
        tmp_root: Path | None = None
        try:
            dest_dir.parent.mkdir(parents=True, exist_ok=True)
            tmp_root = Path(tempfile.mkdtemp(prefix=f".{dest_dir.name}.sp_stage_", dir=str(dest_dir.parent)))
            graph, placed, final_faders, pruned_counts, clip_warnings = self._execute_staged_transfer(
                session, opts, dest_song, tmp_root, results,
                replace_existing=replace_existing, progress=progress,
            )
            if not placed:
                session.daw_command_log.extend(results)
                return results
            if graph is not None:
                sf_dict = graph.to_dict()
                from .export_readback import attach_export_readback_to_signal_flow

                attach_export_readback_to_signal_flow(
                    "studiopro", str(dest_song), sf_dict,
                    trim_plugin=opts.trim_plugin, leaf_uses_trim=(opts.insert_track_trim and opts.apply_trim_gain),
                )
                session.daw_state.setdefault(self.id, {})["signal_flow"] = sf_dict
            self._append_transfer_results(
                results, placed, final_faders, pruned_counts, clip_warnings, str(dest_song), graph=graph, opts=opts,
            )
            progress.emit(1.0, f"Saved {dest_song.name}")
        except Exception as exc:
            for r in results:
                if r.success:
                    r.success = False
                    r.error = "Track could not be published because Fender Studio Pro song save failed."
            results.append(DawCommandResult(DawCommand("save_project", str(dest_song), {}), False, f"Failed to save: {exc}"))
        finally:
            if tmp_root is not None:
                cleanup_dir_safe(tmp_root)
        session.daw_command_log.extend(results)
        return results

    def _execute_staged_transfer(
        self,
        session: SessionContext,
        opts: StudioProStageOptions,
        dest_song: Path,
        tmp_root: Path,
        results: list[DawCommandResult],
        *,
        replace_existing: bool,
        progress: StageProgress | None = None,
    ) -> tuple[SignalFlowGraph | None, list[_PlacedStudioProTrack], dict[str, float], tuple[int, int, int], list[tuple[str, float]]]:
        if progress is not None:
            progress.emit(0.03, "Preparing blank Fender Studio Pro song\u2026" if self._is_blank_project else "Loading Fender Studio Pro template\u2026")
        tpl_song = None if self._is_blank_project else songlib.SongSession.open(self._template_path)
        used_names: set[str] = {"main", "master"}
        if tpl_song is not None:
            used_names |= {t.name.strip().lower() for t in tpl_song.tracks if t.name}
            used_names |= {(c.label or c.name).strip().lower() for c in tpl_song.channels if c.label or c.name}
        else:
            used_names |= {
                str(f.get("name", "")).strip().lower()
                for f in session.daw_state.get(self.id, {}).get("folders", [])
                if isinstance(f, Mapping) and str(f.get("name", "")).strip()
            }
        if progress is not None:
            progress.emit(0.08, "Analyzing track layout and Strip Silence\u2026")
        records = self._resolve_leaf_records(session, opts, results, compute_strips=True, used_names_lc=used_names)
        if not records:
            return None, [], {}, (0, 0, 0), []

        rates, depths = self._record_audio_formats(records)
        tpl_sr = int(tpl_song.info.sample_rate or 48000) if tpl_song is not None else 48000
        tpl_bd = int(tpl_song.info.bit_depth or 24) if tpl_song is not None else 24
        has_audio = song_has_existing_audio(tpl_song) if tpl_song is not None else False
        project_sr = resolve_target_studiopro_samplerate(rates, template_sr=tpl_sr, has_existing_audio=has_audio)
        project_bd = resolve_target_studiopro_bit_depth(depths, template_bit_depth=tpl_bd, has_existing_audio=has_audio)

        staged_dir = tmp_root / dest_song.parent.name
        staged_dir.mkdir(parents=True, exist_ok=True)
        media = _StudioProMediaContext(
            staged_media_dir=staged_dir / "Media", final_media_dir=dest_song.parent / "Media",
            project_sr=project_sr, project_bd=project_bd, used_names_lc=set(), staged_by_src={}, clip_warnings=[],
        )
        pruned_folders, pruned_buses, pruned_vcas = 0, 0, 0
        if tpl_song is None:
            song_bytes, placed = self._build_blank_song_bytes(
                session, records, opts, media, project_bd=project_bd, final_song_path=dest_song, progress=progress,
            )
        else:
            song_bytes, placed, pruned_folders, pruned_buses, pruned_vcas = self._patch_template_song_bytes(
                tpl_song, session, records, opts, media, project_bd=project_bd,
                final_song_path=dest_song, results=results, progress=progress,
            )

        song_bytes, graph, final_faders = self._apply_bus_staging_and_convergence(
            song_bytes, session, placed, opts, results, project_sr=project_sr, progress=progress,
        )
        if progress is not None:
            progress.emit(0.95, f"Validating and saving {dest_song.name}\u2026")
        final_bytes = finalize_studiopro_song_bytes(song_bytes)
        atomic_write_bytes(staged_dir / dest_song.name, final_bytes)
        commit_studiopro_project_atomic(staged_dir, dest_song.parent, replace_existing=replace_existing)
        return graph, placed, final_faders, (pruned_folders, pruned_buses, pruned_vcas), media.clip_warnings

    @staticmethod
    def _append_transfer_results(
        results: list[DawCommandResult],
        placed: list[_PlacedStudioProTrack],
        final_faders: Mapping[str, float],
        pruned_counts: tuple[int, int, int],
        clip_warnings: list[tuple[str, float]],
        output_path: str,
        *,
        graph: SignalFlowGraph | None = None,
        opts: StudioProStageOptions | None = None,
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
                f"Staged 24-bit PCM WAV for '{track_name}' exceeded 0 dBFS ({peak_db:+.2f} dBFS) and was clipped to full scale.",
            ))
        if any(pruned_counts):
            results.append(DawCommandResult(
                DawCommand("prune_empty_folders", "template", {
                    "folders_pruned": pruned_counts[0],
                    "buses_pruned": pruned_counts[1],
                    "vcas_pruned": pruned_counts[2],
                }),
                True,
            ))
        results.append(DawCommandResult(DawCommand("save_project", output_path, {}), True))

    def sync(self, session: SessionContext) -> list[DawCommandResult]:
        return []

    def execute_commands(
        self, session: SessionContext, commands: list[DawCommand]
    ) -> list[DawCommandResult]:
        return []
