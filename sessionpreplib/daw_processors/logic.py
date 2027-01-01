"""Logic Pro (``.logicx``) offline DAW processor — Mix Template Mode & Blank Project Mode."""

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

from ..daw_processor import DawProcessor, StageProgress
from ..models import DawCommand, DawCommandResult, LogicDawState, ParamSpec, SessionContext, TrackContext
from ..signal_flow import (
    GAIN_MODE_CLIP_AND_FADER,
    GAIN_MODE_TRIM_AND_FADER,
    GAIN_MODE_TRIM_UNITY,
    MixerSession,
    MixerTrack,
    SignalFlowGraph,
    TrackStagingPlan,
    TrimPolicyConfig,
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
from .dawproject_signal_flow import strip_known_audio_ext as _strip_known_audio_ext
from .daw_topology_extractors import extract_logic_snapshot_from_bytes
from .template_topology import evaluate_template_topology
from .logic_audit import (
    SUPPORTED_LOGIC_FORMATS,
    LogicTemplateAudit,
    audit_logic_template,
    logic_project_samplerate,
    read_active_project_data,
    read_logic_pan_law,
    resolve_active_alternative,
    resolve_blank_logic_seed,
    resolve_target_logic_samplerate,
)
from .logic_colors import hex_to_logic_colour
from .logic_signal_flow import (
    LOGIC_DEFAULT_PAN_LAW_DB,
    LOGIC_FADER_MAX_DB,
    LOGIC_GAIN_PLUGIN_NAME,
    LOGIC_STEREO_OUT_BUS_ID,
    LogicMixerMap,
    LogicStageOptions,
    _automated_slot1_objects,
    logic_config_params,
    logic_donor_trim_info,
    logic_strip_silence_config_params,
    logic_to_mixer_session,
    normalize_logic_gain_mode,
    resolve_logic_track_staging,
    resolve_logic_track_strip,
    run_logic_signal_flow,
)
from .logic_writer import (
    LogicRegionSpotSpec,
    apply_bus_signal_flow_to_data,
    apply_slot1_utility_gain,
    cleanup_dir_safe,
    collect_logic_assignable_folders,
    commit_logicx_bundle_atomic,
    find_clean_placeholder_oids,
    hide_and_power_off_tracks,
    patch_track_regions_gain_db,
    reuse_audio_track,
    seed_used_media_names,
    set_channel_fader_db,
    set_logic_project_samplerate,
    spot_and_strip_audio_region,
    stage_logic_wav_for_import,
    update_logic_metadata_samplerate,
)
from .project_io import DestinationCheckSpec, validate_project_destination

log = logging.getLogger(__name__)

BLANK_LOGIC_INSTANCE_ID = "logic_blank"
BLANK_LOGIC_DISPLAY_NAME = "Blank Logic Pro Project"
_BLANK_FOLDER_PREFIX = "blank_group:"


@dataclass(frozen=True)
class _LogicLeafRecord:
    entry_id: str
    folder_id: str
    folder_name: str
    track_name: str
    entry: Any
    out_tc: TrackContext
    plan: TrackStagingPlan
    strip_res: StripSilenceResult | None
    colour: int | None


@dataclass(frozen=True)
class _PlacedLogicTrack:
    rec: _LogicLeafRecord
    object_id: int
    owner: int
    regions_created: int


@dataclass(frozen=True)
class _LogicMediaContext:
    """Bundled media staging state threaded across Logic Pro track placement helpers."""

    staging_wavs: Path
    media_dir: Path
    project_sr: int
    used_nfd_lc: set[str]
    clip_warnings: list[tuple[str, float]]


def _dedup_name(base: str, used_lc: set[str]) -> str:
    low = base.strip().lower()
    if not low or low not in used_lc:
        if low:
            used_lc.add(low)
        return base
    n = 2
    while f"{base}_{n}".lower() in used_lc:
        n += 1
    resolved = f"{base}_{n}"
    used_lc.add(resolved.lower())
    return resolved


def _blank_project_folders(session: SessionContext) -> list[dict[str, Any]]:
    """Synthesize virtual Summing Stack folders from active SessionPrep groups."""
    groups_cfg = session.config.get("gui", {}).get("groups", [])
    ordered_names: list[str] = [
        str(g["name"]) for g in groups_cfg if isinstance(g, Mapping) and str(g.get("name", "")).strip()
    ]
    seen_lc = {n.lower() for n in ordered_names}
    for entry in session.transfer_manifest:
        grp = (entry.group or "").strip()
        if grp and grp.lower() not in seen_lc:
            ordered_names.append(grp)
            seen_lc.add(grp.lower())
    if not ordered_names:
        ordered_names = ["Tracks"]
    return [
        {"id": f"{_BLANK_FOLDER_PREFIX}{nm}", "name": nm, "parent_id": None, "folder_type": "RoutingFolder"}
        for nm in ordered_names
    ]


class LogicDawProcessor(DawProcessor):
    """Offline Logic Pro (``.logicx``) DAW processor (Mix Templates + Blank Project)."""

    id = "logic"
    name = "Logic Pro"
    fader_ceiling_db = LOGIC_FADER_MAX_DB
    output_kind = "folder"
    is_bundle_output = True
    output_file_filter = ""
    output_dialog_title = "Select Parent Folder for Logic Pro Project"

    def __init__(
        self,
        instance_index: int | None = None,
        template_name: str = "",
        template_path: str = "",
        fader_ceiling_db: float | None = None,
        *,
        is_blank_project: bool = False,
    ) -> None:
        self._instance_index = instance_index
        self._is_blank_project = bool(is_blank_project)
        self._template_name = BLANK_LOGIC_DISPLAY_NAME if self._is_blank_project else template_name
        self._template_path = "" if self._is_blank_project else template_path
        if fader_ceiling_db is not None:
            self.fader_ceiling_db = float(fader_ceiling_db)
        if self._is_blank_project:
            self.id = BLANK_LOGIC_INSTANCE_ID
            self.name = f"Logic Pro \u2013 {BLANK_LOGIC_DISPLAY_NAME}"
        elif instance_index is not None:
            self.id = f"logic_{instance_index}"
            self.name = f"Logic Pro \u2013 {template_name}" if template_name else f"Logic Pro ({instance_index + 1})"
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
            return ("logic", "blank")
        norm = os.path.normcase(os.path.realpath(self._template_path)) if self._template_path else ""
        return ("logic", norm)

    @classmethod
    def config_params(cls) -> list[ParamSpec]:
        return super().config_params() + logic_config_params() + logic_strip_silence_config_params()

    @classmethod
    def create_instances(cls, flat_config: dict[str, Any]) -> list[LogicDawProcessor]:
        """Expand ``logic_templates`` (and optional Blank Project) into processor instances."""
        instances: list[LogicDawProcessor] = []
        templates = flat_config.get("logic_templates", [])
        if isinstance(templates, list):
            for idx, entry in enumerate(templates):
                if not isinstance(entry, Mapping):
                    continue
                tname = str(entry.get("name", "")).strip() or f"Template {idx + 1}"
                tpath = str(entry.get("template_path") or entry.get("path") or "").strip()
                raw_ceil = entry.get("fader_ceiling_db", LOGIC_FADER_MAX_DB)
                ceil = float(raw_ceil) if isinstance(raw_ceil, (int, float)) else LOGIC_FADER_MAX_DB
                instances.append(cls(instance_index=idx, template_name=tname, template_path=tpath, fader_ceiling_db=ceil))
        if bool(flat_config.get("logic_enable_blank_project", True)):
            instances.append(cls(is_blank_project=True, fader_ceiling_db=LOGIC_FADER_MAX_DB))
        return instances

    def configure(self, config: dict[str, Any]) -> None:
        super().configure(config)
        self._enabled = bool(config.get("logic_enabled", True))
        self._project_dir = str(config.get("logic_project_dir", "") or "")
        self._strip_scope = str(config.get("logic_strip_scope", STRIP_SCOPE_GROUP_OPT_IN) or STRIP_SCOPE_GROUP_OPT_IN)
        self._strip_params = StripSilenceParams.from_mapping(config, prefix="logic_strip_")

    # ── Audit & Connectivity ───────────────────────────────────────────

    def audit_template(
        self,
        session: SessionContext | None = None,
        *,
        config: Mapping[str, Any] | None = None,
    ) -> LogicTemplateAudit:
        cfg = config if config is not None else ((session.config or {}) if session is not None else {})
        rates: list[int] = []
        chans: list[int] = []
        if session is not None:
            l_state = session.daw_state.get(self.id, {})
            assigned = set((l_state.get("assignments") or {}).keys())
            out_map = {t.filename: t for t in session.output_tracks}
            for entry in session.transfer_manifest:
                if not assigned or entry.entry_id in assigned:
                    tc = out_map.get(entry.output_filename)
                    if tc is not None:
                        if tc.samplerate and tc.samplerate > 0:
                            rates.append(int(tc.samplerate))
                        if tc.channels and tc.channels > 0:
                            chans.append(int(tc.channels))
        raw_method = cfg.get("logic_track_gain_method")
        if raw_method is None:
            raw_method = cfg.get("logic_gain_mode")
        eff_mode = resolve_effective_gain_mode(
            normalize_logic_gain_mode(raw_method),
            gain_staging_mode=session.effective_gain_staging_mode() if session is not None else None,
        )
        return audit_logic_template(
            self._template_path,
            is_blank_project=self._is_blank_project,
            gain_mode=eff_mode,
            track_sample_rates=tuple(rates),
            track_channel_counts=tuple(chans),
        )

    def check_connectivity(self) -> tuple[bool, str]:
        audit = self.audit_template()
        self._connected = audit.is_valid
        if not audit.is_valid:
            return False, "; ".join(audit.errors) or "Logic Pro template is not ready."
        if self._is_blank_project:
            return True, f"Blank Logic Pro Project ready ({audit.format_label})."
        return True, f"Logic Pro template ready ({audit.format_label})."

    # ── Fetch & Output Paths ───────────────────────────────────────────

    def fetch(
        self,
        session: SessionContext,
        *,
        ignore_cache: bool = False,
    ) -> SessionContext:
        if self._is_blank_project:
            folders = _blank_project_folders(session)
        else:
            from logicxkit.logic.services.arrange.project_copy import find_project

            proj = find_project(Path(self._template_path))
            data, _alt, _alts = read_active_project_data(proj)
            folders = collect_logic_assignable_folders(data)

        prev = session.daw_state.get(self.id, {})
        valid_ids = {f["id"] for f in folders}
        assignments = {eid: fid for eid, fid in (prev.get("assignments") or {}).items() if fid in valid_ids}
        old_order = prev.get("track_order") or {}
        track_order = {
            fid: [eid for eid in eids if assignments.get(eid) == fid]
            for fid, eids in old_order.items()
            if fid in valid_ids
        }
        track_order = {fid: eids for fid, eids in track_order.items() if eids}
        new_state: LogicDawState = {"folders": folders, "assignments": assignments}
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
            else (self._template_name or "logic_session")
        )
        return "".join(c if c.isalnum() or c in " _-" else "_" for c in raw).strip() or "logic_session"

    def output_path_in_dir(self, parent_dir: str, session: SessionContext) -> str:
        """Compute ``<parent_dir>/<ProjectName>.logicx`` (no extra wrapper folder)."""
        base = parent_dir.strip()
        bundle_name = f"{self._safe_project_stem(session)}.logicx"
        return os.path.join(base, bundle_name) if base else bundle_name

    def default_output_path(self, session: SessionContext) -> str:
        """Compute default ``<OutputDir>/<ProjectName>.logicx`` path."""
        base_dir = self._project_dir.strip()
        if not base_dir:
            source_dir = session.config.get("_source_dir", "")
            output_folder = session.config.get("_output_folder", "sp_02_prepared")
            base_dir = os.path.join(source_dir, output_folder) if source_dir else ""
        return self.output_path_in_dir(base_dir, session)

    # ── Stage Options & Leaf Resolution ────────────────────────────────

    def _stage_options_from_session(self, session: SessionContext) -> LogicStageOptions:
        cfg = session.config or {}
        l_state = session.daw_state.get(self.id, {})
        overrides = l_state.get("bus_fader_overrides")
        bus_out_ovr = l_state.get("bus_outlier_overrides")
        raw_method = cfg.get("logic_track_gain_method")
        if raw_method is None:
            raw_method = cfg.get("logic_gain_mode")
        raw_mode = normalize_logic_gain_mode(raw_method)
        eff_mode = resolve_effective_gain_mode(raw_mode, gain_staging_mode=session.effective_gain_staging_mode())
        eff_insert_trim = eff_mode in (GAIN_MODE_TRIM_AND_FADER, GAIN_MODE_TRIM_UNITY)
        return LogicStageOptions(
            gain_mode=eff_mode,
            insert_track_trim=eff_insert_trim,
            apply_trim_gain=bool(cfg.get("logic_apply_trim_gain", True)),
            stage_bus_faders=bool(cfg.get("logic_stage_bus_faders", True)),
            pan_law_db=float(cfg.get("logic_pan_law_db", LOGIC_DEFAULT_PAN_LAW_DB)),
            hide_unused_stacks=bool(cfg.get("logic_hide_unused_stacks", True)),
            apply_track_colors=bool(cfg.get("logic_apply_track_colors", True)),
            fader_ceiling_db=float(self.fader_ceiling_db),
            bus_fader_overrides=dict(overrides) if isinstance(overrides, dict) else None,
            bus_outlier_overrides=dict(bus_out_ovr) if isinstance(bus_out_ovr, dict) else None,
        )

    def _effective_strip_settings(
        self, session: SessionContext
    ) -> tuple[str, StripSilenceParams, dict[str, Any] | None]:
        cfg = session.config or {}
        scope = str(cfg.get("logic_strip_scope", self._strip_scope) or STRIP_SCOPE_GROUP_OPT_IN)
        merged = {f"logic_strip_{k}": v for k, v in self._strip_params.to_dict().items()}
        for k, v in cfg.items():
            if isinstance(k, str) and k.startswith("logic_strip_"):
                merged[k] = v
        params = StripSilenceParams.from_mapping(merged, prefix="logic_strip_")
        raw_ov = session.daw_state.get(self.id, {}).get("strip_overrides")
        return scope, params, raw_ov if isinstance(raw_ov, dict) else None

    def _resolve_group_colour(self, group_name: str | None, session: SessionContext) -> int | None:
        if not group_name:
            return None
        groups = session.config.get("gui", {}).get("groups", [])
        cname = next((g.get("color") for g in groups if isinstance(g, Mapping) and g.get("name") == group_name), None)
        if not cname:
            return None
        colors = session.config.get("gui", {}).get("colors", [])
        for c in colors:
            if isinstance(c, Mapping) and c.get("name") == cname and c.get("argb"):
                return hex_to_logic_colour(str(c["argb"]))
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

    def _resolve_leaf_records(
        self,
        session: SessionContext,
        opts: LogicStageOptions,
        results: list[DawCommandResult],
        *,
        compute_strips: bool,
        used_names_lc: set[str],
    ) -> list[_LogicLeafRecord]:
        l_state = session.daw_state.get(self.id, {})
        work = self._ordered_assignments(l_state.get("assignments") or {}, l_state.get("track_order") or {})
        folder_map = {f["id"]: f for f in l_state.get("folders", [])}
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
                plan = resolve_logic_track_staging(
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
        records: list[_LogicLeafRecord] = []
        for eid, fid, fdict, entry, out_tc, plan in staged:
            strip_res = self._resolve_one_strip(
                session, eid, entry.group or out_tc.group or "", plan,
                envelopes=envelopes, scope=scope, base_params=base_params, strip_ov=strip_ov,
            ) if compute_strips else None
            raw_name = (entry.daw_track_name or "").strip() or (out_tc.filename or "").strip() or "Track"
            tname = _dedup_name(_strip_known_audio_ext(raw_name), used_names_lc)
            colour = self._resolve_group_colour(entry.group, session) if opts.apply_track_colors else None
            records.append(_LogicLeafRecord(
                entry_id=eid, folder_id=fid, folder_name=str(fdict.get("name", "")),
                track_name=tname, entry=entry, out_tc=out_tc, plan=plan,
                strip_res=strip_res, colour=colour,
            ))
        return records

    def _compute_strip_envelopes(
        self,
        session: SessionContext,
        staged: list[tuple[str, str, dict[str, Any], Any, TrackContext, TrackStagingPlan]],
    ) -> dict[str, StripPeakEnvelope]:
        scope, base_params, strip_ov = self._effective_strip_settings(session)
        paths = [
            plan.filepath
            for eid, _fid, _fd, entry, out_tc, plan in staged
            if resolve_logic_track_strip(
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
        dec = resolve_logic_track_strip(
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

    # ── Pure Offline Signal Flow Preview ───────────────────────────────

    @staticmethod
    def _record_sample_rates(records: list[_LogicLeafRecord]) -> list[int]:
        import soundfile as sf

        rates: list[int] = []
        for rec in records:
            sr = 0
            if rec.plan.filepath and os.path.isfile(rec.plan.filepath):
                try:
                    sr = int(sf.info(rec.plan.filepath).samplerate)
                except Exception:
                    sr = 0
            if sr <= 0 and rec.out_tc.samplerate:
                sr = int(rec.out_tc.samplerate)
            if sr > 0:
                rates.append(sr)
        return rates

    def _load_template_preview_base(self, opts: LogicStageOptions) -> tuple[LogicMixerMap, int, bool, bytes]:
        from logicxkit.logic.services.arrange.project_copy import find_project
        from logicxkit.logic.services.regions.audio_regions import read_audio_regions

        proj = find_project(Path(self._template_path))
        data, active_alt, _alts = read_active_project_data(proj)
        tpl_sr = logic_project_samplerate(proj, data=data, alternative=active_alt)
        has_audio = bool(read_audio_regions(data))
        mmap = logic_to_mixer_session(data, sample_rate=tpl_sr, apply_trim_gain=opts.apply_trim_gain)
        return mmap, tpl_sr, has_audio, data

    def _apply_preview_hidden_flags(
        self,
        tracks: list[MixerTrack],
        mmap: LogicMixerMap,
        tpl_data: bytes,
        records: list[_LogicLeafRecord],
    ) -> list[MixerTrack]:
        snap = extract_logic_snapshot_from_bytes(tpl_data, self._template_path)
        assignments = {rec.entry_id: rec.folder_id for rec in records}
        topo = evaluate_template_topology(snap, assignments, cleanup_enabled=True, auto_route_enabled=True)
        hidden_nids = {nid for nid, plan in topo.plans_by_id.items() if plan.fate == "hidden_powered_off"}
        if not hidden_nids:
            return tracks
        out: list[MixerTrack] = []
        for mt in tracks:
            oid = mmap.object_id_by_track_name.get(mt.name)
            ow = mmap.owner_by_track_name.get(mt.name)
            is_hidden = (
                (oid is not None and f"stack:{oid}" in hidden_nids)
                or (ow is not None and f"aux:{ow}" in hidden_nids)
            )
            out.append(replace(mt, is_inactive=True) if is_hidden else mt)
        return out

    def _build_preview_mixer_map(
        self,
        records: list[_LogicLeafRecord],
        opts: LogicStageOptions,
        *,
        base_info: tuple[LogicMixerMap, int, bool, bytes] | None = None,
    ) -> LogicMixerMap:
        if self._is_blank_project:
            return self._build_blank_preview_map(records, opts)
        mmap, tpl_sr, has_audio, tpl_data = (
            base_info if base_info is not None else self._load_template_preview_base(opts)
        )
        eff_sr = resolve_target_logic_samplerate(
            self._record_sample_rates(records), template_sr=tpl_sr, has_existing_audio=has_audio
        )
        tracks = list(mmap.mixer.tracks)
        if opts.hide_unused_stacks:
            tracks = self._apply_preview_hidden_flags(tracks, mmap, tpl_data, records)
        idx = len(tracks)
        for rec in records:
            target_name = mmap.folder_id_to_track_name.get(rec.folder_id)
            out_bus = mmap.bus_id_by_track_name.get(target_name) if target_name else LOGIC_STEREO_OUT_BUS_ID
            vca_off, vca_mut = mmap.folder_vca_by_id.get(rec.folder_id, (0.0, False))
            fmt = "Stereo" if (rec.out_tc.channels and rec.out_tc.channels >= 2) else "Mono"
            tracks.append(MixerTrack(
                name=rec.track_name,
                track_type="Audio",
                format=fmt,
                index=idx,
                input_bus=None,
                input_is_bus=False,
                output_bus=out_bus or LOGIC_STEREO_OUT_BUS_ID,
                parent_folder=target_name or "",
                volume_db=rec.plan.fader_db,
                pan_left=0.0 if fmt == "Mono" else None,
                is_muted=vca_mut,
                vca_offset_db=vca_off,
            ))
            idx += 1
        return replace(mmap, mixer=replace(mmap.mixer, sample_rate=eff_sr, tracks=tuple(tracks)))

    @classmethod
    def _build_blank_preview_map(
        cls, records: list[_LogicLeafRecord], opts: LogicStageOptions
    ) -> LogicMixerMap:
        tracks: list[MixerTrack] = []
        bus_by_folder: dict[str, str] = {}
        idx = 0
        for rec in records:
            if rec.folder_id not in bus_by_folder:
                bid = f"__logic_blank_bus_{len(bus_by_folder) + 1}"
                bus_by_folder[rec.folder_id] = bid
                tracks.append(MixerTrack(
                    name=rec.folder_name, track_type="RoutingFolder", format="Stereo", index=idx,
                    input_bus=bid, input_is_bus=True, output_bus=LOGIC_STEREO_OUT_BUS_ID, volume_db=0.0,
                ))
                idx += 1
            fmt = "Stereo" if (rec.out_tc.channels and rec.out_tc.channels >= 2) else "Mono"
            tracks.append(MixerTrack(
                name=rec.track_name, track_type="Audio", format=fmt, index=idx,
                input_bus=None, input_is_bus=False, output_bus=bus_by_folder[rec.folder_id],
                parent_folder=rec.folder_name, volume_db=rec.plan.fader_db, pan_left=0.0 if fmt == "Mono" else None,
            ))
            idx += 1
        tracks.append(MixerTrack(
            name="Stereo Out", track_type="Master", format="Stereo", index=idx,
            input_bus=None, input_is_bus=False, output_bus=LOGIC_STEREO_OUT_BUS_ID, volume_db=0.0,
        ))
        donor = logic_donor_trim_info()
        dmap = {"Mono": donor, "Stereo": donor} if opts.apply_trim_gain else None
        trim_policy = (
            TrimPolicyConfig(
                preferred_plugin_id=donor.plugin_id,
                preferred_plugin_label=LOGIC_GAIN_PLUGIN_NAME,
                slot_label="Slot 1",
                next_slot_label="Slot 2",
                pre_slot_a=False,
                donor_by_format=dmap or {},
            )
            if opts.apply_trim_gain
            else None
        )
        seed = resolve_blank_logic_seed()
        tpl_sr, pan_law = 48000, None
        if seed is not None:
            try:
                seed_data, alt, _alts = read_active_project_data(seed)
                tpl_sr = logic_project_samplerate(seed, data=seed_data, alternative=alt)
                pan_law = read_logic_pan_law(seed_data)
            except Exception:
                tpl_sr = logic_project_samplerate(seed)
        eff_sr = resolve_target_logic_samplerate(
            cls._record_sample_rates(records), template_sr=tpl_sr, has_existing_audio=False
        )
        return LogicMixerMap(
            mixer=MixerSession(
                sample_rate=eff_sr,
                tracks=tuple(tracks),
                donor_trim_by_format=dmap,
                trim_policy=trim_policy,
            ),
            pan_law=pan_law,
        )

    def preview_signal_flow(
        self,
        session: SessionContext,
        *,
        progress_cb: Callable[[int, int, str], None] | None = None,
        cancel_cb: Callable[[], bool] | None = None,
    ) -> SignalFlowGraph | None:
        """Compute offline Signal Flow DAG preview without writing disk."""
        l_state = session.daw_state.get(self.id, {})
        if not l_state.get("assignments"):
            return None
        opts = self._stage_options_from_session(session)
        used_names: set[str] = {"stereo out", "output 1-2", "master"}
        base_info: tuple[LogicMixerMap, int, bool, bytes] | None = None
        if self._is_blank_project:
            used_names |= {
                str(f.get("name", "")).strip().lower()
                for f in l_state.get("folders", [])
                if isinstance(f, Mapping) and str(f.get("name", "")).strip()
            }
        else:
            base_info = self._load_template_preview_base(opts)
            used_names |= {t.name.strip().lower() for t in base_info[0].mixer.tracks if t.name}
        scratch: list[DawCommandResult] = []
        records = self._resolve_leaf_records(session, opts, scratch, compute_strips=False, used_names_lc=used_names)
        if not records:
            return None
        mmap = self._build_preview_mixer_map(records, opts, base_info=base_info)
        leaf_entries = {r.track_name.lower(): (r.plan.filepath, r.plan) for r in records}
        leaf_gains = {
            r.track_name.lower(): (r.plan.clip_gain_db, r.plan.fader_db, r.plan.baked_gain_db, r.plan.trim_gain_db)
            for r in records
        }
        leaf_tracks = {r.track_name: r.out_tc for r in records}
        return run_logic_signal_flow(
            mmap, session, leaf_entries, leaf_gains, opts,
            leaf_tracks=leaf_tracks, progress_cb=progress_cb, cancel_cb=cancel_cb,
        )

    # ── Transfer Execution (Atomic .logicx Package Creation) ───────────

    def _place_blank_tracks(
        self,
        data: bytes,
        records: list[_LogicLeafRecord],
        session: SessionContext,
        opts: LogicStageOptions,
        media: _LogicMediaContext,
        *,
        progress: StageProgress | None = None,
    ) -> tuple[bytes, list[_PlacedLogicTrack], int]:
        from logicxkit.logic.services.arrange.addtrack import add_track
        from logicxkit.logic.services.arrange.stack_summing import create_summing_stack
        from logicxkit.logic.services.arrange.stacks import read_tracks
        from logicxkit.logic.services.mixer.binding import bound_channels, channels

        chans = channels(data)
        bmap = bound_channels(data)
        starter_oid = next(
            (int(t["object_id"]) for t in read_tracks(data) if bmap.get(int(t["object_id"])) in chans and chans[bmap[int(t["object_id"])]].label.startswith("Audio ")),
            None,
        )
        grouped: list[tuple[str, str, list[_LogicLeafRecord]]] = []
        group_index: dict[str, int] = {}
        for rec in records:
            gi = group_index.get(rec.folder_id)
            if gi is None:
                group_index[rec.folder_id] = len(grouped)
                grouped.append((rec.folder_id, rec.folder_name, [rec]))
            else:
                grouped[gi][2].append(rec)

        placed: list[_PlacedLogicTrack] = []
        group_oids: list[tuple[str, list[int]]] = []
        last_oid = starter_oid if starter_oid is not None else int(read_tracks(data)[0]["object_id"])
        added_count = 0
        placed_idx = 0
        total_rec = max(1, len(records))

        for _fid, gname, grecs in grouped:
            oids: list[int] = []
            for rec in grecs:
                if progress is not None:
                    progress.step(0.16, 0.62, placed_idx, total_rec, f"Staging track ({placed_idx + 1}/{total_rec}): {rec.track_name}\u2026")
                stereo = bool(rec.out_tc.channels and rec.out_tc.channels >= 2)
                if placed_idx == 0 and starter_oid is not None:
                    data, owner = reuse_audio_track(data, starter_oid, name=rec.track_name, stereo=stereo, colour=rec.colour)
                    oid = starter_oid
                else:
                    data, made = add_track(
                        data, name=rec.track_name, after=last_oid, kind="audio",
                        stereo=stereo, colour=rec.colour, member=False,
                    )
                    oid, owner = int(made["object_id"]), int(made["owner"])
                    added_count += 1
                last_oid = oid
                placed_idx += 1
                data, regs = self._apply_leaf_audio_and_gain(data, rec, oid, owner, opts, media)
                placed.append(_PlacedLogicTrack(rec=rec, object_id=oid, owner=owner, regions_created=regs))
                oids.append(oid)
            if oids:
                group_oids.append((gname, oids))

        if progress is not None and group_oids:
            progress.emit(0.64, "Creating Summing Stacks\u2026")
        for gname, oids in group_oids:
            gcolour = self._resolve_group_colour(gname, session) if opts.apply_track_colors else None
            data, _made = create_summing_stack(data, name=gname, members=oids, colour=gcolour)
            added_count += 1
        return data, placed, added_count

    def _place_template_tracks(
        self,
        data: bytes,
        records: list[_LogicLeafRecord],
        opts: LogicStageOptions,
        media: _LogicMediaContext,
        *,
        progress: StageProgress | None = None,
    ) -> tuple[bytes, list[_PlacedLogicTrack], list[str], int]:
        from logicxkit.logic.services.arrange.addtrack import add_track
        from logicxkit.logic.services.arrange.stacks import read_tracks
        from logicxkit.logic.services.mixer.binding import channels, input_labels
        from logicxkit.logic.services.mixer.routing import set_output

        by_folder: dict[str, list[_LogicLeafRecord]] = {}
        for rec in records:
            by_folder.setdefault(rec.folder_id, []).append(rec)

        initial_in_lbls = input_labels(data)
        aux_bus_label_by_fid: dict[str, str | None] = {
            fid: initial_in_lbls.get(int(fid.split(":", 1)[1])) for fid in by_folder if fid.startswith("aux:")
        }
        placed: list[_PlacedLogicTrack] = []
        extra_unused_oids: list[int] = []
        populated_stack_oids: set[int] = set()
        added_count = 0
        total_rec = max(1, len(records))
        done_counter = [0]

        for fid, folder_recs in by_folder.items():
            if fid.startswith("stack:"):
                st_oid = int(fid.split(":", 1)[1])
                populated_stack_oids.add(st_oid)
                data, sub_placed, extra_ph, delta = self._populate_stack(
                    data, st_oid, folder_recs, opts, media,
                    progress=progress, done_counter=done_counter, total_rec=total_rec,
                )
                placed.extend(sub_placed)
                extra_unused_oids.extend(extra_ph)
                added_count += delta
            elif fid.startswith("aux:"):
                bus_lbl = aux_bus_label_by_fid.get(fid)
                last_oid = int(read_tracks(data)[-1]["object_id"])
                for rec in folder_recs:
                    if progress is not None:
                        progress.step(0.16, 0.64, done_counter[0], total_rec, f"Staging track ({done_counter[0] + 1}/{total_rec}): {rec.track_name}\u2026")
                    stereo = bool(rec.out_tc.channels and rec.out_tc.channels >= 2)
                    data, made = add_track(
                        data, name=rec.track_name, after=last_oid, kind="audio",
                        stereo=stereo, colour=rec.colour, member=False,
                    )
                    oid, owner = int(made["object_id"]), int(made["owner"])
                    last_oid = oid
                    added_count += 1
                    if bus_lbl:
                        bus_ow = next((o for o, c in channels(data).items() if c.label == bus_lbl), None)
                        if bus_ow is not None:
                            data = set_output(data, owner, bus_ow)
                    data, regs = self._apply_leaf_audio_and_gain(data, rec, oid, owner, opts, media)
                    done_counter[0] += 1
                    placed.append(_PlacedLogicTrack(rec=rec, object_id=oid, owner=owner, regions_created=regs))

        hidden_names: list[str] = []
        if opts.hide_unused_stacks:
            data, hidden_names = self._hide_unused_template_stacks(
                data, populated_stack_oids, extra_unused_oids
            )
        return data, placed, hidden_names, added_count

    @staticmethod
    def _seed_active_logic_objects(
        data: bytes,
        lmap: LogicMixerMap,
        all_stacks: list[Any],
        arrange_tracks: list[dict[str, Any]],
        populated_stack_oids: set[int],
        extra_unused_oids: set[int],
    ) -> tuple[set[int], set[int], set[str]]:
        """Seed active arrange object IDs, active mixer owners, and template-fed input buses."""
        key_to_oid = {int(t["key"]): int(t["object_id"]) for t in arrange_tracks}
        stack_oids = {int(s.object_id) for s in all_stacks}
        member_oids_all = {
            key_to_oid[int(mk)] for st in all_stacks for mk, _nm in st.members if int(mk) in key_to_oid
        }
        non_stack_oids = [int(t["object_id"]) for t in arrange_tracks if int(t["object_id"]) not in stack_oids]
        clean_ph = set(find_clean_placeholder_oids(data, non_stack_oids)) | extra_unused_oids

        active_oids: set[int] = set(populated_stack_oids)
        for st in all_stacks:
            m_oids = [key_to_oid[int(mk)] for mk, _nm in st.members if int(mk) in key_to_oid]
            if any(oid not in stack_oids and oid not in clean_ph for oid in m_oids):
                active_oids.add(int(st.object_id))
        for oid in non_stack_oids:
            if oid not in member_oids_all and oid not in clean_ph:
                active_oids.add(oid)

        main_fed = {mt.output_bus for mt in lmap.mixer.tracks if mt.output_bus and mt.output_bus != LOGIC_STEREO_OUT_BUS_ID}
        active_send_fed = {
            s.destination_bus for mt in lmap.mixer.tracks for s in mt.sends
            if not s.is_muted and s.destination_bus != LOGIC_STEREO_OUT_BUS_ID and (s.volume_db or -144.0) > -90.0
        }
        template_fed = main_fed | {
            s.destination_bus for mt in lmap.mixer.tracks for s in mt.sends if not s.is_muted
        }
        active_owners: set[int] = set()
        for mt in lmap.mixer.tracks:
            mt_oid = lmap.object_id_by_track_name.get(mt.name)
            ow = lmap.owner_by_track_name.get(mt.name)
            if mt_oid is not None and mt_oid in active_oids and ow is not None:
                active_owners.add(ow)
            if (
                mt.track_type == "Aux"
                and mt.input_bus
                and mt.input_bus not in main_fed
                and mt.input_bus not in active_send_fed
                and mt.output_bus
                and mt.output_bus != LOGIC_STEREO_OUT_BUS_ID
                and ow is not None
            ):
                active_owners.add(ow)
                if mt_oid is not None:
                    active_oids.add(mt_oid)
        return active_oids, active_owners, template_fed

    @staticmethod
    def _propagate_active_logic_routing(
        lmap: LogicMixerMap,
        all_stacks: list[Any],
        active_oids: set[int],
        active_owners: set[int],
    ) -> None:
        stack_by_oid = {int(s.object_id): s for s in all_stacks}
        mt_by_owner = {
            ow: mt for mt in lmap.mixer.tracks if (ow := lmap.owner_by_track_name.get(mt.name)) is not None
        }
        owner_by_bus = {
            mt.input_bus: ow for mt in lmap.mixer.tracks
            if mt.input_bus and (ow := lmap.owner_by_track_name.get(mt.name)) is not None
        }
        oid_by_owner = {
            ow: oid for nm, ow in lmap.owner_by_track_name.items()
            if (oid := lmap.object_id_by_track_name.get(nm)) is not None
        }
        owner_by_oid = {oid: ow for ow, oid in oid_by_owner.items()}
        changed = True
        while changed:
            changed = False
            for oid in list(active_oids):
                ow = owner_by_oid.get(oid)
                if ow is not None and ow not in active_owners:
                    active_owners.add(ow)
                    changed = True
                cur = stack_by_oid.get(oid)
                while cur is not None and cur.parent is not None:
                    p_oid = int(cur.parent)
                    if p_oid not in active_oids:
                        active_oids.add(p_oid)
                        changed = True
                    cur = stack_by_oid.get(p_oid)
            for ow in list(active_owners):
                mt = mt_by_owner.get(ow)
                if mt is None:
                    continue
                targets = [mt.output_bus] + [s.destination_bus for s in mt.sends if not s.is_muted]
                for bus in targets:
                    dst_ow = owner_by_bus.get(bus) if bus else None
                    if dst_ow is not None and dst_ow not in active_owners:
                        active_owners.add(dst_ow)
                        changed = True
                        dst_oid = oid_by_owner.get(dst_ow)
                        if dst_oid is not None and dst_oid not in active_oids:
                            active_oids.add(dst_oid)

    @classmethod
    def _hide_unused_template_stacks(
        cls,
        data: bytes,
        populated_stack_oids: set[int],
        extra_unused_oids: list[int],
    ) -> tuple[bytes, list[str]]:
        from logicxkit.logic.services.arrange.stacks import read_stacks, read_tracks

        all_stacks = read_stacks(data)
        arrange_tracks = read_tracks(data)
        arrange_oids = {int(t["object_id"]) for t in arrange_tracks}
        key_to_oid = {int(t["key"]): int(t["object_id"]) for t in arrange_tracks}
        stack_oids = {int(s.object_id) for s in all_stacks}
        lmap = logic_to_mixer_session(data, apply_trim_gain=False)
        active_oids, active_owners, template_fed = cls._seed_active_logic_objects(
            data, lmap, all_stacks, arrange_tracks, populated_stack_oids, set(extra_unused_oids),
        )
        cls._propagate_active_logic_routing(lmap, all_stacks, active_oids, active_owners)

        hide_oids = list(extra_unused_oids)
        hidden_names: list[str] = []
        for st in all_stacks:
            if int(st.object_id) in active_oids:
                continue
            hide_oids.append(int(st.object_id))
            hidden_names.append(st.name)
            for m_key, _m_name in st.members:
                m_oid = key_to_oid.get(int(m_key))
                if m_oid is not None and m_oid not in active_oids:
                    hide_oids.append(m_oid)
        for mt in lmap.mixer.tracks:
            if mt.track_type != "Aux" or not mt.input_bus or mt.input_bus not in template_fed:
                continue
            oid = lmap.object_id_by_track_name.get(mt.name)
            ow = lmap.owner_by_track_name.get(mt.name)
            if oid is not None and oid in arrange_oids and oid not in stack_oids and ow not in active_owners:
                hide_oids.append(oid)
                hidden_names.append(mt.name)
        if hide_oids:
            data = hide_and_power_off_tracks(data, list(dict.fromkeys(hide_oids)))
        return data, hidden_names

    def _populate_stack(
        self,
        data: bytes,
        stack_oid: int,
        folder_recs: list[_LogicLeafRecord],
        opts: LogicStageOptions,
        media: _LogicMediaContext,
        *,
        progress: StageProgress | None = None,
        done_counter: list[int] | None = None,
        total_rec: int = 1,
    ) -> tuple[bytes, list[_PlacedLogicTrack], list[int], int]:
        from logicxkit.logic.services.arrange.addtrack import add_track
        from logicxkit.logic.services.arrange.stacks import read_stacks, read_tracks

        all_stacks = read_stacks(data)
        stack_oids = {int(s.object_id) for s in all_stacks}
        st = next((s for s in all_stacks if int(s.object_id) == stack_oid), None)
        if st is None:
            raise ValueError(f"Summing Stack object {stack_oid} not found in template.")
        key_to_oid = {int(t["key"]): int(t["object_id"]) for t in read_tracks(data)}
        member_oids = [key_to_oid[int(m_key)] for m_key, _nm in st.members if int(m_key) in key_to_oid]
        direct_non_stack = [oid for oid in member_oids if oid not in stack_oids]
        placeholders = find_clean_placeholder_oids(data, direct_non_stack)
        reused_oid = placeholders[0] if placeholders else None
        extra_placeholders = placeholders[1:] if len(placeholders) > 1 else []
        anchor_oid = reused_oid if reused_oid is not None else (direct_non_stack[-1] if direct_non_stack else stack_oid)

        placed: list[_PlacedLogicTrack] = []
        added_count = 0
        for idx, rec in enumerate(folder_recs):
            if progress is not None and done_counter is not None:
                progress.step(0.16, 0.64, done_counter[0], total_rec, f"Staging track ({done_counter[0] + 1}/{total_rec}): {rec.track_name}\u2026")
            stereo = bool(rec.out_tc.channels and rec.out_tc.channels >= 2)
            if idx == 0 and reused_oid is not None:
                data, owner = reuse_audio_track(data, reused_oid, name=rec.track_name, stereo=stereo, colour=rec.colour)
                oid = reused_oid
            else:
                data, made = add_track(
                    data, name=rec.track_name, after=anchor_oid, kind="audio",
                    stereo=stereo, colour=rec.colour, member=True,
                )
                oid, owner = int(made["object_id"]), int(made["owner"])
                anchor_oid = oid
                added_count += 1
            data, regs = self._apply_leaf_audio_and_gain(data, rec, oid, owner, opts, media)
            if done_counter is not None:
                done_counter[0] += 1
            placed.append(_PlacedLogicTrack(rec=rec, object_id=oid, owner=owner, regions_created=regs))
        return data, placed, extra_placeholders, added_count

    @staticmethod
    def _apply_leaf_audio_and_gain(
        data: bytes,
        rec: _LogicLeafRecord,
        oid: int,
        owner: int,
        opts: LogicStageOptions,
        media: _LogicMediaContext,
    ) -> tuple[bytes, int]:
        stereo = bool(rec.out_tc.channels and rec.out_tc.channels >= 2)
        if opts.insert_track_trim:
            trim_db = rec.plan.trim_gain_db if opts.apply_trim_gain else 0.0
            data, _ok = apply_slot1_utility_gain(data, owner, trim_db, stereo=stereo, object_id=oid)
        data = set_channel_fader_db(data, owner, rec.plan.fader_db, ceiling_db=opts.fader_ceiling_db)
        if rec.strip_res is not None and not rec.strip_res.regions:
            return data, 0
        staged = stage_logic_wav_for_import(
            Path(rec.plan.filepath), media.staging_wavs, target_sr=media.project_sr, used_nfd_lc=media.used_nfd_lc
        )
        if staged.clipped_peak > 1.0:
            media.clip_warnings.append((rec.track_name, staged.clipped_peak))
        spot_spec = LogicRegionSpotSpec(
            track_name=rec.track_name,
            staged_wav=staged.path,
            media_dir=media.media_dir,
            project_sr=media.project_sr,
            src_sr=staged.src_sr,
            total_frames=staged.frames,
            region_gain_db=round(float(rec.plan.clip_gain_db), 1) + 0.0,
            colour=rec.colour,
            strip_res=rec.strip_res,
        )
        return spot_and_strip_audio_region(data, spot_spec)

    def _apply_bus_staging_and_convergence(
        self,
        data: bytes,
        session: SessionContext,
        placed: list[_PlacedLogicTrack],
        opts: LogicStageOptions,
        results: list[DawCommandResult],
        *,
        project_sr: int,
        progress: StageProgress | None = None,
    ) -> tuple[bytes, SignalFlowGraph, dict[str, float]]:
        from logicxkit.logic.services.mixer.binding import bound_channels

        live_bmap = bound_channels(data)
        mmap = logic_to_mixer_session(data, sample_rate=project_sr, apply_trim_gain=opts.apply_trim_gain)
        leaf_entries: dict[str, tuple[str, TrackStagingPlan]] = {}
        leaf_gains: dict[str, tuple[float, float, float, float]] = {}
        leaf_tracks: dict[str, TrackContext] = {}
        for item in placed:
            if item.regions_created <= 0:
                continue
            cur_owner = live_bmap.get(item.object_id, item.owner)
            mname_raw = mmap.owner_to_track_name.get(cur_owner, item.rec.track_name)
            mname = mname_raw.lower()
            leaf_entries[mname] = (item.rec.plan.filepath, item.rec.plan)
            leaf_gains[mname] = (
                item.rec.plan.clip_gain_db, item.rec.plan.fader_db,
                item.rec.plan.baked_gain_db, item.rec.plan.trim_gain_db,
            )
            leaf_tracks[mname_raw] = item.rec.out_tc
        sf_cb = progress.sub_callback(0.66, 0.88, prefix="Computing Signal Flow: ") if progress is not None else None
        graph = run_logic_signal_flow(
            mmap, session, leaf_entries, leaf_gains, opts,
            leaf_tracks=leaf_tracks, strict_slot_a=True, progress_cb=sf_cb,
        )
        if progress is not None:
            progress.emit(0.90, "Applying bus trims and faders\u2026")
        auto_slot1 = _automated_slot1_objects(data)
        data, _failed, trim_log, fader_log = apply_bus_signal_flow_to_data(
            data, mmap.owner_by_track_name, mmap.object_id_by_track_name,
            graph.recommended_slot_a_trims(), graph.recommended_bus_faders(),
            apply_trim_gain=opts.apply_trim_gain, fader_ceiling_db=opts.fader_ceiling_db, auto_slot1=auto_slot1,
        )
        for bname, trim_db, applied in trim_log:
            results.append(DawCommandResult(DawCommand("set_slot_a_trim", bname, {
                "plugin": LOGIC_GAIN_PLUGIN_NAME, "trim_db": round(trim_db, 2),
                "gain_applied": applied, "scope": "bus",
            }), applied, "" if applied else f"Could not apply Slot 1 Utility -> Gain on bus '{bname}'."))
        for bname, fdb in fader_log:
            results.append(DawCommandResult(DawCommand("set_fader", bname, {"fader_db": fdb}), True))

        final_faders: dict[str, float] = {}
        live_bmap_after = bound_channels(data)
        is_v13 = graph.solver_mode == "v13"
        allow_conv = opts.gain_mode in (GAIN_MODE_TRIM_AND_FADER, GAIN_MODE_CLIP_AND_FADER)
        for item in placed:
            cur_owner = live_bmap_after.get(item.object_id, item.owner)
            mname = mmap.owner_to_track_name.get(live_bmap.get(item.object_id, item.owner), item.rec.track_name)
            node = graph.nodes.get(mname)
            eps = 1e-4 if (is_v13 and allow_conv and abs(item.rec.plan.baked_gain_db) < 1e-9) else 0.05
            trim_failed = False
            if node is not None and is_v13 and allow_conv:
                stereo = bool(item.rec.out_tc.channels and item.rec.out_tc.channels >= 2)
                if opts.insert_track_trim and opts.apply_trim_gain and abs(node.leaf_trim_db - item.rec.plan.trim_gain_db) >= eps:
                    data, ok_tr = apply_slot1_utility_gain(data, cur_owner, node.leaf_trim_db, stereo=stereo, object_id=item.object_id)
                    if not ok_tr:
                        trim_failed = True
                elif (not opts.insert_track_trim) and abs(item.rec.plan.baked_gain_db) < 1e-9 and abs(round(node.clip_gain_db, 1) - round(item.rec.plan.clip_gain_db, 1)) >= 0.05:
                    data = patch_track_regions_gain_db(
                        data, item.rec.track_name, round(float(node.clip_gain_db), 1) + 0.0, object_id=item.object_id,
                    )
            if node is not None and not trim_failed and abs(node.recommended_fader_db - item.rec.plan.fader_db) >= eps:
                data = set_channel_fader_db(data, cur_owner, node.recommended_fader_db, ceiling_db=opts.fader_ceiling_db)
                final_faders[item.rec.entry_id] = node.recommended_fader_db
            else:
                final_faders[item.rec.entry_id] = item.rec.plan.fader_db
        return data, graph, final_faders

    def validate_output_destination(
        self,
        session: SessionContext,
        output_path: str,
        *,
        replace_existing: bool = True,
    ) -> str | None:
        if not (output_path or "").strip():
            return None
        dest = Path(output_path)
        return validate_project_destination(DestinationCheckSpec(
            output_path=dest,
            project_root=dest,
            output_kind="folder",
            daw_label="Logic Pro",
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
        dest = Path(output_path)
        replace_existing = not session.config.get("_batch_transfer", False)
        dest_err = self.validate_output_destination(session, output_path, replace_existing=replace_existing)
        if dest_err:
            return [DawCommandResult(DawCommand("save_project", output_path, {}), False, dest_err)]
        opts = self._stage_options_from_session(session)
        results: list[DawCommandResult] = []
        progress = StageProgress(progress_cb)
        progress.emit(0.01, "Building Logic Pro project\u2026")
        tmp_root: Path | None = None
        try:
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp_root = Path(tempfile.mkdtemp(prefix=f".{dest.name}.sp_stage_", dir=str(dest.parent)))
            graph, placed, final_faders, hidden_names, clip_warnings = self._execute_staged_transfer(
                session, opts, dest, tmp_root, results,
                replace_existing=replace_existing, progress=progress,
            )
            if not placed:
                session.daw_command_log.extend(results)
                return results
            if graph is not None:
                sf_dict = graph.to_dict()
                from .export_readback import attach_export_readback_to_signal_flow

                attach_export_readback_to_signal_flow(
                    "logic", str(dest), sf_dict, leaf_uses_trim=(opts.insert_track_trim and opts.apply_trim_gain),
                )
                session.daw_state.setdefault(self.id, {})["signal_flow"] = sf_dict
            self._append_transfer_results(
                results, placed, final_faders, hidden_names, clip_warnings, output_path, graph=graph, opts=opts,
            )
            progress.emit(1.0, f"Saved {dest.name}")
        except Exception as exc:
            for r in results:
                if r.success:
                    r.success = False
                    r.error = "Track could not be published because Logic Pro project save failed."
            results.append(DawCommandResult(DawCommand("save_project", output_path, {}), False, f"Failed to save: {exc}"))
        finally:
            if tmp_root is not None:
                cleanup_dir_safe(tmp_root)
        session.daw_command_log.extend(results)
        return results

    def _prepare_staged_bundle(
        self, dest: Path, tmp_root: Path, progress: StageProgress | None,
    ) -> tuple[Path, Path, Path, Path, bytes, int]:
        if progress is not None:
            progress.emit(0.03, "Preparing blank Logic Pro project\u2026" if self._is_blank_project else "Copying Logic Pro template\u2026")
        src_bundle = resolve_blank_logic_seed() if self._is_blank_project else Path(self._template_path)
        if src_bundle is None or not src_bundle.is_dir():
            raise FileNotFoundError(f"Logic Pro source bundle not found: {src_bundle}")
        staged_bundle = tmp_root / (dest.name if dest.suffix.lower() == ".logicx" else f"{dest.name}.logicx")
        shutil.copytree(src_bundle, staged_bundle)
        staging_wavs = tmp_root / "_wavs"
        staging_wavs.mkdir(parents=True, exist_ok=True)
        media_dir = staged_bundle / "Media" / "Audio Files"
        media_dir.mkdir(parents=True, exist_ok=True)
        alt, _alts = resolve_active_alternative(staged_bundle)
        data_file = staged_bundle / "Alternatives" / alt / "ProjectData"
        data = data_file.read_bytes()
        tpl_sr = logic_project_samplerate(staged_bundle, data=data, alternative=alt)
        return staged_bundle, staging_wavs, media_dir, data_file, data, tpl_sr

    def _execute_staged_transfer(
        self,
        session: SessionContext,
        opts: LogicStageOptions,
        dest: Path,
        tmp_root: Path,
        results: list[DawCommandResult],
        *,
        replace_existing: bool,
        progress: StageProgress | None = None,
    ) -> tuple[SignalFlowGraph | None, list[_PlacedLogicTrack], dict[str, float], list[str], list[tuple[str, float]]]:
        from logicxkit.logic._edit import bump_track_count
        from logicxkit.logic.services.arrange.stacks import read_tracks
        from logicxkit.logic.services.regions.audio_regions import read_audio_regions
        from logicxkit.logic.services.stream.validate import validate_project, writing_formats

        staged_bundle, staging_wavs, media_dir, data_file, data, tpl_sr = self._prepare_staged_bundle(
            dest, tmp_root, progress,
        )
        has_existing_audio = bool(read_audio_regions(data))
        used_names = {"stereo out", "output 1-2", "master"} | {
            str(t.get("name") or "").strip().lower() for t in read_tracks(data) if t.get("name")
        }
        if self._is_blank_project:
            used_names |= {
                str(f.get("name", "")).strip().lower()
                for f in session.daw_state.get(self.id, {}).get("folders", [])
                if isinstance(f, Mapping) and str(f.get("name", "")).strip()
            }
        if progress is not None:
            progress.emit(0.10, "Analyzing track layout and Strip Silence\u2026")
        records = self._resolve_leaf_records(session, opts, results, compute_strips=True, used_names_lc=used_names)
        if not records:
            return None, [], {}, [], []

        project_sr = resolve_target_logic_samplerate(
            self._record_sample_rates(records), template_sr=tpl_sr, has_existing_audio=has_existing_audio
        )
        media = _LogicMediaContext(
            staging_wavs=staging_wavs, media_dir=media_dir, project_sr=project_sr,
            used_nfd_lc=seed_used_media_names(data, media_dir), clip_warnings=[],
        )
        with writing_formats(SUPPORTED_LOGIC_FORMATS):
            if project_sr != tpl_sr:
                data = set_logic_project_samplerate(data, project_sr)
                results.append(DawCommandResult(
                    DawCommand("set_project_samplerate", dest.name, {"from_sr": tpl_sr, "to_sr": project_sr}), True
                ))
            if self._is_blank_project:
                data, placed, added = self._place_blank_tracks(data, records, session, opts, media, progress=progress)
                hidden_names: list[str] = []
            else:
                data, placed, hidden_names, added = self._place_template_tracks(data, records, opts, media, progress=progress)
            data, graph, final_faders = self._apply_bus_staging_and_convergence(
                data, session, placed, opts, results, project_sr=project_sr, progress=progress,
            )
            if progress is not None:
                progress.emit(0.95, f"Validating and saving {dest.name}\u2026")
            problems = validate_project(data)
            if problems:
                raise RuntimeError(f"Generated Logic Pro ProjectData failed validation: {'; '.join(problems[:3])}")

        data_file.write_bytes(data)
        if project_sr != tpl_sr:
            update_logic_metadata_samplerate(data_file.parent / "MetaData.plist", project_sr)
        if added > 0 and (data_file.parent / "MetaData.plist").is_file():
            bump_track_count(data_file, by=added)
        commit_logicx_bundle_atomic(staged_bundle, dest, replace_existing=replace_existing)
        return graph, placed, final_faders, hidden_names, media.clip_warnings

    @staticmethod
    def _append_transfer_results(
        results: list[DawCommandResult],
        placed: list[_PlacedLogicTrack],
        final_faders: Mapping[str, float],
        hidden_names: list[str],
        clip_warnings: list[tuple[str, float]],
        output_path: str,
        *,
        graph: SignalFlowGraph | None = None,
        opts: LogicStageOptions | None = None,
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
                    DawCommand("set_region_gain", rec.track_name, {"region_gain_db": round(float(cg_val), 1) + 0.0}),
                    True,
                ))
            if rec.strip_res is not None:
                results.append(DawCommandResult(
                    DawCommand("strip_silence", rec.track_name, {
                        "clips": item.regions_created,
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
        for hn in hidden_names:
            results.append(DawCommandResult(DawCommand("hide_unused_stack", hn, {}), True))
        results.append(DawCommandResult(DawCommand("save_project", output_path, {}), True))

    def sync(self, session: SessionContext) -> list[DawCommandResult]:
        return []

    def execute_commands(
        self, session: SessionContext, commands: list[DawCommand]
    ) -> list[DawCommandResult]:
        return []
