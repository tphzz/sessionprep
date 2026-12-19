"""REAPER (``.rpp``) offline DAW processor — Template Mode & Blank Project Mode."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import logging
import math
import os
from pathlib import Path
import shutil
from typing import Any

from ..daw_processor import DawProcessor, StageProgress
from ..file_io import atomic_writer
from ..models import DawCommand, DawCommandResult, ParamSpec, ReaperDawState, SessionContext, TrackContext
from ..signal_flow import (
    GAIN_MODE_TRIM_AND_FADER,
    GAIN_MODE_TRIM_UNITY,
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
from .dawproject_signal_flow import strip_known_audio_ext as _strip_known_audio_ext
from .reaper_audit import ReaperTemplateAudit, audit_reaper_template
from .reaper_rpp import (
    RppChunk,
    RppLine,
    RppTrackNode,
    collect_reaper_assignable_folders,
    db_to_reaper_amp,
    extract_folder_tree,
    flatten_folder_tree,
    format_rpp_tokens,
    hex_color_to_peakcol,
    new_reaper_guid,
    parse_rpp,
    remap_auxrecv_indices,
    replace_project_tracks,
    serialize_rpp,
    set_track_fader_db,
    track_name,
)
from .reaper_signal_flow import (
    ReaperStageOptions,
    normalize_reaper_gain_mode,
    reaper_config_params,
    reaper_strip_silence_config_params,
    resolve_reaper_track_staging,
    resolve_reaper_track_strip,
    rpp_to_mixer_session,
    run_reaper_signal_flow,
)
from .reaper_trim import (
    apply_reaper_slot1_trim,
    collect_reaper_vst3_donors,
    normalize_reaper_trim_plugin,
    resolve_reaper_trim_donor,
)

log = logging.getLogger(__name__)

BLANK_REAPER_INSTANCE_ID = "reaper_blank"
BLANK_REAPER_DISPLAY_NAME = "Blank REAPER Project"
_BLANK_FOLDER_PREFIX = "blank_group:"


@dataclass(frozen=True)
class _ReaperLeafRecord:
    entry_id: str
    folder_id: str
    folder_name: str
    track_name: str
    entry: Any
    out_tc: TrackContext
    plan: TrackStagingPlan
    strip_res: StripSilenceResult | None
    media_rel_path: str | None


@dataclass(frozen=True)
class _ReaperItemSpec:
    name: str
    media_rel_path: str
    position_sec: float
    length_sec: float
    soffs_sec: float
    item_gain_db: float
    fade_in_sec: float
    fade_out_sec: float
    iid: int


def _argb_to_rgb_hex(argb: str) -> str | None:
    raw = (argb or "").strip().lstrip("#")
    if len(raw) == 8:
        return f"#{raw[2:]}"
    if len(raw) == 6:
        return f"#{raw}"
    return None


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


def _build_blank_rpp_root(samplerate: int, pan_law_db: float) -> RppChunk:
    sr = int(samplerate) if samplerate > 0 else 48000
    pan_amp = db_to_reaper_amp(pan_law_db)
    return RppChunk(
        tag="REAPER_PROJECT",
        args=["0.1", "7.0", "0"],
        raw_header='<REAPER_PROJECT 0.1 "7.0" 0',
        children=[
            RppLine("RIPPLE 0"),
            RppLine("GROUPOVERRIDE 0 0 0"),
            RppLine("AUTOXFADE 129"),
            RppLine("ENVATTACH 3"),
            RppLine("MIXERUIFLAGS 11 48"),
            RppLine("PEAKGAIN 1"),
            RppLine("FEEDBACK 0"),
            RppLine(f"PANLAW {pan_amp:.10f}"),
            RppLine("PROJOFFS 0 0 0"),
            RppLine("MAXPROJLEN 0 600"),
            RppLine("GRID 3199 8 1 8 1 0 0 0"),
            RppLine("TIMEMODE 1 5 -1 30 0 0 -1"),
            RppLine(f"SAMPLERATE {sr} 0 0"),
            RppLine('RECORD_PATH "Media" ""'),
            RppLine("TEMPO 120 4 4"),
            RppLine("PLAYRATE 1 0 0.25 4"),
            RppLine("MASTERPLAYSPEEDENV 1 0 0.25 4"),
            RppLine("MASTERVOLPAN 1 0 -1 -1 1"),
            RppLine("MASTERMUTESOLO 0"),
            RppLine("MASTER_NCH 2 2"),
        ],
    )


def _build_rpp_item_chunk(spec: _ReaperItemSpec) -> RppChunk:
    vol_amp = db_to_reaper_amp(spec.item_gain_db)
    return RppChunk(
        tag="ITEM",
        children=[
            RppLine(f"POSITION {spec.position_sec:.14f}"),
            RppLine("SNAPOFFS 0.00000000000000"),
            RppLine(f"LENGTH {max(0.0, spec.length_sec):.14f}"),
            RppLine("LOOP 0"),
            RppLine("ALLTAKES 0"),
            RppLine(f"FADEIN 1 {max(0.0, spec.fade_in_sec):.6f} 0 1 0 0 0"),
            RppLine(f"FADEOUT 1 {max(0.0, spec.fade_out_sec):.6f} 0 1 0 0 0"),
            RppLine("MUTE 0 0"),
            RppLine("SEL 0"),
            RppLine(f"IGUID {new_reaper_guid()}"),
            RppLine(f"IID {spec.iid}"),
            RppLine(format_rpp_tokens(["NAME", spec.name])),
            RppLine(f"VOLPAN {vol_amp:.14f} 0 1 -1"),
            RppLine(f"SOFFS {max(0.0, spec.soffs_sec):.14f}"),
            RppLine("PLAYRATE 1 1 0 -1 0 0.0025"),
            RppLine("CHANMODE 0"),
            RppLine(f"GUID {new_reaper_guid()}"),
            RppChunk(
                tag="SOURCE",
                args=["WAVE"],
                children=[RppLine(format_rpp_tokens(["FILE", spec.media_rel_path]))],
            ),
        ],
    )


def _build_rpp_track_chunk(
    name: str,
    *,
    fader_db: float = 0.0,
    channels: int = 2,
    hex_color: str | None = None,
    items: list[RppChunk] | None = None,
) -> tuple[str, RppChunk]:
    uid = new_reaper_guid()
    nchan = 2 if channels <= 2 else (channels + (channels % 2))
    lines: list[RppLine | RppChunk] = [
        RppLine(format_rpp_tokens(["NAME", name])),
    ]
    peakcol = hex_color_to_peakcol(hex_color) if hex_color else None
    if peakcol is not None:
        lines.append(RppLine(f"PEAKCOL {peakcol}"))
    lines.extend([
        RppLine("BEAT -1"),
        RppLine("AUTOMODE 0"),
        RppLine(f"VOLPAN {db_to_reaper_amp(fader_db):.14f} 0 -1 -1 1"),
        RppLine("MUTESOLO 0 0 0"),
        RppLine("IPHASE 0"),
        RppLine("PLAYOFFS 0 1"),
        RppLine("ISBUS 0 0"),
        RppLine("BUSCOMP 0 0 0 0 0"),
        RppLine("SHOWINMIX 1 0.6667 0.5 1 0.5 0 0 0"),
        RppLine("FREEMODE 0"),
        RppLine("SEL 0"),
        RppLine("REC 0 0 1 0 0 0 0 0"),
        RppLine("VU 2"),
        RppLine("TRACKHEIGHT 0 0 0 0 0 0"),
        RppLine("INQ 0 0 0 0.5 100 0 0 100"),
        RppLine(f"NCHAN {nchan}"),
        RppLine("FX 1"),
        RppLine(f"TRACKID {uid}"),
        RppLine("PERF 0"),
        RppLine("MIDIOUT -1"),
        RppLine("MAINSEND 1 0"),
    ])
    if items:
        lines.extend(items)
    return uid, RppChunk(tag="TRACK", args=[uid], children=lines)


def _build_track_items(
    rec: _ReaperLeafRecord,
    iid_counter: list[int],
) -> list[RppChunk]:
    if rec.media_rel_path is None:
        return []
    out_tc = rec.out_tc
    sr = float(out_tc.samplerate) if out_tc.samplerate and out_tc.samplerate > 0 else 48000.0
    full_dur = float(out_tc.duration_sec) if out_tc.duration_sec > 0 else (
        float(out_tc.total_samples) / sr if out_tc.total_samples > 0 else 0.0
    )
    strip = rec.strip_res
    if strip is not None:
        if not strip.regions:
            return []
        whole = (
            len(strip.regions) == 1
            and strip.regions[0].start_sample == 0
            and strip.regions[0].end_sample == strip.total_samples
        )
        if not whole:
            items: list[RppChunk] = []
            multi = len(strip.regions) > 1
            for idx, reg in enumerate(strip.regions, 1):
                iid_counter[0] += 1
                items.append(_build_rpp_item_chunk(_ReaperItemSpec(
                    name=f"{rec.track_name}-{idx:02d}" if multi else rec.track_name,
                    media_rel_path=rec.media_rel_path,
                    position_sec=reg.start_sample / sr,
                    length_sec=reg.length_samples / sr,
                    soffs_sec=reg.start_sample / sr,
                    item_gain_db=rec.plan.clip_gain_db,
                    fade_in_sec=(reg.fade_in_samples / sr) if reg.fade_in_samples > 0 else 0.0,
                    fade_out_sec=(reg.fade_out_samples / sr) if reg.fade_out_samples > 0 else 0.0,
                    iid=iid_counter[0],
                )))
            return items
    iid_counter[0] += 1
    return [_build_rpp_item_chunk(_ReaperItemSpec(
        name=rec.track_name,
        media_rel_path=rec.media_rel_path,
        position_sec=0.0,
        length_sec=full_dur,
        soffs_sec=0.0,
        item_gain_db=rec.plan.clip_gain_db,
        fade_in_sec=0.0,
        fade_out_sec=0.0,
        iid=iid_counter[0],
    ))]


def _allocate_media_rel_path(
    source_path: str,
    used_names_lc: set[str],
    staged_by_src: dict[str, str],
) -> tuple[str, bool]:
    key = os.path.normcase(os.path.realpath(source_path))
    existing = staged_by_src.get(key)
    if existing is not None:
        return existing, False
    base = (Path(source_path).name or "audio.wav").replace("\\", "_")
    stem, ext = os.path.splitext(base)
    candidate = base
    suffix = 2
    while candidate.lower() in used_names_lc:
        candidate = f"{stem}_{suffix}{ext}"
        suffix += 1
    used_names_lc.add(candidate.lower())
    rel = f"Media/{candidate}"
    staged_by_src[key] = rel
    return rel, True


def _stage_media_files(
    rpp_dir: Path,
    staged_files: list[tuple[str, str]],
    *,
    progress: StageProgress | None = None,
) -> None:
    """Copy resolved audio files into ``<rpp_dir>/Media/`` with size verification."""
    if not staged_files:
        return
    media_dir = rpp_dir / "Media"
    media_dir.mkdir(parents=True, exist_ok=True)
    total = len(staged_files)
    for idx, (src_path, rel_path) in enumerate(staged_files):
        if progress is not None:
            progress.step(0.72, 0.95, idx, total, f"Staging media ({idx + 1}/{total}): {Path(rel_path).name}\u2026")
        dest = rpp_dir / Path(rel_path)
        if os.path.normcase(os.path.realpath(src_path)) == os.path.normcase(os.path.realpath(str(dest))):
            continue
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        try:
            shutil.copy2(src_path, tmp)
            if tmp.stat().st_size != Path(src_path).stat().st_size:
                raise OSError(f"Media staging size mismatch for {src_path}")
            os.replace(tmp, dest)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise


def _collect_subtree_uids(node: RppTrackNode, out: set[str]) -> None:
    out.add(node.uid)
    for child in node.children:
        _collect_subtree_uids(child, out)


def _subtree_has_active_content(node: RppTrackNode, protected_uids: set[str]) -> bool:
    if node.uid in protected_uids:
        return True
    if node.chunk.find_chunk("ITEM") is not None:
        return True
    if not node.was_folder and not node.children and bool(node.chunk.find_lines("AUXRECV")):
        return True
    return any(_subtree_has_active_content(child, protected_uids) for child in node.children)


def _prune_empty_rpp_folders(
    roots: list[RppTrackNode],
    protected_uids: set[str],
    *,
    empty_entry_uids: set[str] | None = None,
) -> tuple[list[RppTrackNode], list[str], set[str]]:
    """Prune template folders (including empty entry-point bus folders) with no active content."""
    removed_names: list[str] = []
    removed_uids: set[str] = set()
    entry_uids = empty_entry_uids or set()

    def _walk(nodes: list[RppTrackNode]) -> list[RppTrackNode]:
        kept: list[RppTrackNode] = []
        for nd in nodes:
            is_prunable_folder = nd.was_folder or (nd.uid in entry_uids)
            if is_prunable_folder and not _subtree_has_active_content(nd, protected_uids):
                removed_names.append(track_name(nd.chunk) or nd.uid)
                _collect_subtree_uids(nd, removed_uids)
                continue
            if nd.children:
                nd.children = _walk(nd.children)
            kept.append(nd)
        return kept

    return _walk(roots), removed_names, removed_uids


def _valid_auxrecv_source_uids(
    recvs: list[RppLine],
    old_uid_by_index: dict[int, str],
) -> list[str]:
    uids: list[str] = []
    for ln in recvs:
        toks = ln.tokens
        if len(toks) < 2:
            continue
        try:
            src_idx = int(toks[1])
        except ValueError:
            continue
        uid = old_uid_by_index.get(src_idx)
        if uid is not None:
            uids.append(uid)
    return uids


def _prune_orphaned_rpp_buses(
    roots: list[RppTrackNode],
    old_uid_by_index: dict[int, str],
    removed_uids: set[str],
) -> tuple[list[RppTrackNode], list[str]]:
    """Iteratively prune template receive-only buses whose upstream feeders were all pruned."""
    removed_names: list[str] = []
    if not removed_uids:
        return roots, removed_names
    pruned = set(removed_uids)
    changed = True
    while changed:
        changed = False

        def _walk(nodes: list[RppTrackNode]) -> list[RppTrackNode]:
            nonlocal changed
            kept: list[RppTrackNode] = []
            for nd in nodes:
                if nd.children:
                    nd.children = _walk(nd.children)
                recvs = nd.chunk.find_lines("AUXRECV")
                if recvs and not nd.children and nd.chunk.find_chunk("ITEM") is None:
                    valid_src_uids = _valid_auxrecv_source_uids(recvs, old_uid_by_index)
                    if valid_src_uids and all(uid in pruned for uid in valid_src_uids):
                        removed_names.append(track_name(nd.chunk) or nd.uid)
                        pruned.add(nd.uid)
                        changed = True
                        continue
                kept.append(nd)
            return kept

        roots = _walk(roots)
    return roots, removed_names


def _find_folder_node(nodes: list[RppTrackNode], target_uid: str) -> RppTrackNode | None:
    for nd in nodes:
        if nd.uid == target_uid:
            return nd
        found = _find_folder_node(nd.children, target_uid)
        if found is not None:
            return found
    return None


def _blank_project_folders(session: SessionContext) -> list[dict[str, Any]]:
    """Synthesize virtual top-level folder descriptors from active SessionPrep groups."""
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
    return [
        {
            "id": f"{_BLANK_FOLDER_PREFIX}{nm}",
            "name": nm,
            "folder_type": "routing",
            "index": idx,
            "parent_id": None,
            "is_blank_auto": True,
        }
        for idx, nm in enumerate(names)
    ]


class ReaperDawProcessor(DawProcessor):
    """Offline REAPER ``.rpp`` DAW processor supporting Mix Templates and Blank Project mode."""

    id: str = "reaper"
    name: str = "REAPER"
    fader_ceiling_db: float = 12.0
    output_kind: str = "folder"
    output_file_filter: str = ""
    output_dialog_title: str = "Select Parent Folder for REAPER Project"

    def __init__(
        self,
        *,
        instance_id: str | None = None,
        template_name: str = "",
        template_path: str = "",
        fader_ceiling_db: float = 12.0,
        is_blank_project: bool = False,
    ) -> None:
        self.id = instance_id or "reaper"
        self._template_name = template_name or (BLANK_REAPER_DISPLAY_NAME if is_blank_project else "")
        self._template_path = "" if is_blank_project else (template_path or "")
        self._is_blank_project = bool(is_blank_project)
        self.fader_ceiling_db = float(fader_ceiling_db)
        if self._template_name:
            self.name = f"REAPER – {self._template_name}"
        else:
            self.name = "REAPER"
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
            return ("reaper", "blank")
        return ("reaper", os.path.normcase(os.path.abspath(self._template_path)) if self._template_path else self.id)

    @classmethod
    def config_params(cls) -> list[ParamSpec]:
        return (
            super().config_params()
            + reaper_config_params()
            + reaper_strip_silence_config_params()
        )

    @classmethod
    def create_instances(cls, flat_config: dict[str, Any]) -> list[ReaperDawProcessor]:
        """Expand configured ``reaper_templates`` plus optional Blank REAPER Project."""
        instances: list[ReaperDawProcessor] = []
        raw_templates = flat_config.get("reaper_templates", [])
        if isinstance(raw_templates, list):
            for idx, item in enumerate(raw_templates):
                if not isinstance(item, Mapping):
                    continue
                tpath = str(item.get("template_path", "") or "").strip()
                tname = str(item.get("name", "") or "").strip() or (Path(tpath).stem if tpath else f"Template {idx + 1}")
                if not tpath:
                    continue
                raw_ceil = item.get("fader_ceiling_db", 12.0)
                try:
                    ceiling = 12.0 if isinstance(raw_ceil, bool) else float(raw_ceil)
                    if not math.isfinite(ceiling):
                        ceiling = 12.0
                except (TypeError, ValueError):
                    ceiling = 12.0
                instances.append(cls(
                    instance_id=f"reaper_{idx}",
                    template_name=tname,
                    template_path=tpath,
                    fader_ceiling_db=ceiling,
                    is_blank_project=False,
                ))
        if flat_config.get("reaper_enable_blank_project", True):
            instances.append(cls(
                instance_id=BLANK_REAPER_INSTANCE_ID,
                template_name=BLANK_REAPER_DISPLAY_NAME,
                template_path="",
                fader_ceiling_db=12.0,
                is_blank_project=True,
            ))
        return instances

    def configure(self, config: dict[str, Any]) -> None:
        saved = config.get(f"{self.id}_enabled")
        if saved is None:
            config[f"{self.id}_enabled"] = config.get("reaper_enabled", True)
        super().configure(config)
        self._strip_scope = str(
            config.get("reaper_strip_scope", STRIP_SCOPE_GROUP_OPT_IN) or STRIP_SCOPE_GROUP_OPT_IN
        )
        self._strip_params = StripSilenceParams.from_mapping(config, prefix="reaper_strip_")

    # ── Connectivity & Audit ───────────────────────────────────────────

    def check_connectivity(self) -> tuple[bool, str]:
        if self._is_blank_project:
            self._connected = True
            return True, "Blank project ready"
        audit = audit_reaper_template(self._template_path, insert_track_trim=False, apply_trim_gain=False)
        self._connected = audit.is_valid
        if not audit.is_valid:
            return False, audit.errors[0] if audit.errors else "Invalid REAPER template."
        return True, f"Template ready: {os.path.basename(self._template_path)}"

    def audit_template(
        self,
        session: SessionContext | None = None,
        *,
        config: dict[str, Any] | None = None,
    ) -> ReaperTemplateAudit:
        cfg = config if config is not None else ((session.config or {}) if session is not None else {})
        rates: list[int] = []
        if session is not None:
            r_state = session.daw_state.get(self.id, {})
            assignments = r_state.get("assignments") or {}
            out_map = {t.filename: t for t in session.output_tracks}
            for entry in session.transfer_manifest:
                if entry.entry_id in assignments:
                    tc = out_map.get(entry.output_filename)
                    if tc is not None and tc.samplerate and tc.samplerate > 0:
                        rates.append(int(tc.samplerate))
        raw_method = cfg.get("reaper_track_gain_method")
        if raw_method is None:
            raw_method = cfg.get("reaper_gain_mode")
        eff_mode = resolve_effective_gain_mode(
            normalize_reaper_gain_mode(raw_method),
            gain_staging_mode=session.effective_gain_staging_mode() if session is not None else None,
        )
        return audit_reaper_template(
            self._template_path,
            is_blank_project=self._is_blank_project,
            trim_plugin=normalize_reaper_trim_plugin(cfg.get("reaper_trim_plugin")),
            insert_track_trim=eff_mode in (GAIN_MODE_TRIM_AND_FADER, GAIN_MODE_TRIM_UNITY),
            apply_trim_gain=bool(cfg.get("reaper_apply_trim_gain", True)),
            configured_pan_law_db=float(cfg.get("reaper_pan_law_db", 0.0)),
            track_sample_rates=tuple(rates),
        )

    # ── Fetch ──────────────────────────────────────────────────────────

    def fetch(
        self,
        session: SessionContext,
        *,
        ignore_cache: bool = False,
    ) -> SessionContext:
        if self._is_blank_project:
            folders = _blank_project_folders(session)
        else:
            text = Path(self._template_path).read_text(encoding="utf-8", errors="replace")
            root = parse_rpp(text)
            tracks = root.find_chunks("TRACK")
            tree = extract_folder_tree(tracks)
            folders, _entry_uids = collect_reaper_assignable_folders(tracks, tree)

        prev = session.daw_state.get(self.id, {})
        valid_ids = {f["id"] for f in folders}
        assignments = {
            eid: fid for eid, fid in (prev.get("assignments") or {}).items()
            if fid in valid_ids
        }
        old_order = prev.get("track_order") or {}
        track_order = {
            fid: [eid for eid in eids if assignments.get(eid) == fid]
            for fid, eids in old_order.items()
            if fid in valid_ids
        }
        track_order = {fid: eids for fid, eids in track_order.items() if eids}
        new_state: ReaperDawState = {"folders": folders, "assignments": assignments}
        if track_order:
            new_state["track_order"] = track_order
        if isinstance(prev.get("bus_fader_overrides"), dict) and prev["bus_fader_overrides"]:
            new_state["bus_fader_overrides"] = dict(prev["bus_fader_overrides"])
        if isinstance(prev.get("strip_overrides"), dict) and prev["strip_overrides"]:
            new_state["strip_overrides"] = dict(prev["strip_overrides"])
        session.daw_state[self.id] = dict(new_state)
        return session

    def _safe_project_stem(self, session: SessionContext) -> str:
        raw = (
            session.project_name
            if getattr(session, "project_name", "")
            else (self._template_name or "reaper_session")
        )
        return "".join(c if c.isalnum() or c in " _-" else "_" for c in raw).strip() or "reaper_session"

    def output_path_in_dir(self, parent_dir: str, session: SessionContext) -> str:
        """Compute ``<parent_dir>/<ProjectName>/<ProjectName>.rpp``."""
        base = parent_dir.strip()
        safe_name = self._safe_project_stem(session)
        filename = f"{safe_name}.rpp"
        return os.path.join(base, safe_name, filename) if base else filename

    def default_output_path(self, session: SessionContext) -> str:
        """Compute default ``<OutputDir>/<ProjectName>/<ProjectName>.rpp`` path."""
        base_dir = self._project_dir.strip()
        if not base_dir:
            source_dir = session.config.get("_source_dir", "")
            output_folder = session.config.get("_output_folder", "sp_02_prepared")
            base_dir = os.path.join(source_dir, output_folder) if source_dir else ""
        return self.output_path_in_dir(base_dir, session)

    # ── Stage Options & Helpers ────────────────────────────────────────

    def _stage_options_from_session(self, session: SessionContext) -> ReaperStageOptions:
        cfg = session.config or {}
        r_state = session.daw_state.get(self.id, {})
        overrides = r_state.get("bus_fader_overrides")
        raw_method = cfg.get("reaper_track_gain_method")
        if raw_method is None:
            raw_method = cfg.get("reaper_gain_mode")
        raw_mode = normalize_reaper_gain_mode(raw_method)
        eff_mode = resolve_effective_gain_mode(raw_mode, gain_staging_mode=session.effective_gain_staging_mode())
        return ReaperStageOptions(
            gain_mode=eff_mode,
            insert_track_trim=eff_mode in (GAIN_MODE_TRIM_AND_FADER, GAIN_MODE_TRIM_UNITY),
            trim_plugin=normalize_reaper_trim_plugin(cfg.get("reaper_trim_plugin")),
            apply_trim_gain=bool(cfg.get("reaper_apply_trim_gain", True)),
            stage_bus_faders=bool(cfg.get("reaper_stage_bus_faders", True)),
            pan_law_db=float(cfg.get("reaper_pan_law_db", 0.0)),
            remove_empty_folders=bool(cfg.get("reaper_remove_empty_folders", True)),
            apply_track_colors=bool(cfg.get("reaper_apply_track_colors", True)),
            fader_ceiling_db=float(self.fader_ceiling_db),
            bus_fader_overrides=dict(overrides) if isinstance(overrides, dict) else None,
        )

    def _effective_strip_settings(
        self, session: SessionContext,
    ) -> tuple[str, StripSilenceParams, dict[str, Any] | None]:
        cfg = session.config or {}
        scope = str(cfg.get("reaper_strip_scope", self._strip_scope) or STRIP_SCOPE_GROUP_OPT_IN)
        merged = {f"reaper_strip_{k}": v for k, v in self._strip_params.to_dict().items()}
        for k, v in cfg.items():
            if isinstance(k, str) and k.startswith("reaper_strip_"):
                merged[k] = v
        params = StripSilenceParams.from_mapping(merged, prefix="reaper_strip_")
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
    def _ordered_assignments(assignments: Mapping[str, str], track_order: Mapping[str, list[str]]) -> list[tuple[str, str]]:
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

    def _stage_leaf_entries(
        self,
        session: SessionContext,
        opts: ReaperStageOptions,
        donors: dict[str, Any],
        results: list[DawCommandResult],
    ) -> list[tuple[str, str, dict[str, Any], Any, TrackContext, TrackStagingPlan]]:
        r_state = session.daw_state.get(self.id, {})
        work = self._ordered_assignments(r_state.get("assignments") or {}, r_state.get("track_order") or {})
        folder_map = {f["id"]: f for f in r_state.get("folders", [])}
        manifest_map = {e.entry_id: e for e in session.transfer_manifest}
        out_map = {t.filename: t for t in session.output_tracks}
        _pid, _donor, trim_info = resolve_reaper_trim_donor(donors, opts.trim_plugin)
        can_leaf_trim = opts.insert_track_trim and opts.apply_trim_gain and trim_info is not None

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
                plan = resolve_reaper_track_staging(
                    session, out_tc,
                    gain_mode=opts.gain_mode,
                    apply_trim_gain=can_leaf_trim,
                    fader_ceiling_db=opts.fader_ceiling_db,
                    leaf_trim_min_db=trim_info.min_db if trim_info else None,
                    leaf_trim_max_db=trim_info.max_db if trim_info else None,
                )
            except ValueError as exc:
                results.append(DawCommandResult(DawCommand("add_track", eid, {"folder_id": fid}), False, str(exc)))
                continue
            staged.append((eid, fid, fdict, entry, out_tc, plan))
        return staged

    def _resolve_leaf_records(
        self,
        session: SessionContext,
        opts: ReaperStageOptions,
        donors: dict[str, Any],
        results: list[DawCommandResult],
        *,
        compute_strips: bool,
        used_names_lc: set[str],
    ) -> tuple[list[_ReaperLeafRecord], list[tuple[str, str]]]:
        staged_entries = self._stage_leaf_entries(session, opts, donors, results)
        envelopes: dict[str, StripPeakEnvelope] = {}
        scope, base_params, strip_ov = self._effective_strip_settings(session)
        if compute_strips and staged_entries:
            paths = [
                plan.filepath for eid, _fid, _fd, entry, out_tc, plan in staged_entries
                if resolve_reaper_track_strip(
                    session, eid, entry.group or out_tc.group or "",
                    scope=scope, base_params=base_params, strip_overrides=strip_ov,
                ).enabled and plan.filepath and os.path.isfile(plan.filepath)
            ]
            if paths:
                envelopes = compute_peak_envelopes_parallel(paths, ignore_errors=True)

        records: list[_ReaperLeafRecord] = []
        staged_media: list[tuple[str, str]] = []
        used_media_lc: set[str] = set()
        staged_by_src: dict[str, str] = {}
        for eid, fid, fdict, entry, out_tc, plan in staged_entries:
            strip_res: StripSilenceResult | None = None
            if compute_strips:
                dec = resolve_reaper_track_strip(
                    session, eid, entry.group or out_tc.group or "",
                    scope=scope, base_params=base_params, strip_overrides=strip_ov,
                )
                if dec.enabled:
                    pre_db = plan.trim_gain_db + plan.clip_gain_db
                    env = envelopes.get(plan.filepath)
                    try:
                        strip_res = (
                            compute_strip_regions_from_envelope(env, dec.params, gain_db=pre_db)
                            if env is not None
                            else compute_strip_regions_for_file(plan.filepath, dec.params, gain_db=pre_db)
                        )
                    except Exception as exc:
                        log.warning("Strip Silence failed for %s; keeping whole clip: %s", plan.filepath, exc)
                        strip_res = None
            media_rel: str | None = None
            if strip_res is None or strip_res.regions:
                media_rel, needs_copy = _allocate_media_rel_path(plan.filepath, used_media_lc, staged_by_src)
                if needs_copy:
                    staged_media.append((plan.filepath, media_rel))
            raw_name = (entry.daw_track_name or "").strip() or (out_tc.filename or "").strip() or "Track"
            tname = _dedup_name(_strip_known_audio_ext(raw_name), used_names_lc)
            records.append(_ReaperLeafRecord(
                entry_id=eid, folder_id=fid, folder_name=str(fdict.get("name", "")),
                track_name=tname, entry=entry, out_tc=out_tc, plan=plan,
                strip_res=strip_res, media_rel_path=media_rel,
            ))
        return records, staged_media

    def _insert_leaf_nodes(
        self,
        session: SessionContext,
        tree: list[RppTrackNode],
        records: list[_ReaperLeafRecord],
        opts: ReaperStageOptions,
        donors: dict[str, Any],
    ) -> tuple[dict[str, tuple[RppChunk, _ReaperLeafRecord]], set[str]]:
        iid_counter = [0]
        blank_folders: dict[str, RppTrackNode] = {}
        leaf_chunks: dict[str, tuple[RppChunk, _ReaperLeafRecord]] = {}
        protected_uids: set[str] = set()
        for rec in records:
            color = self._resolve_group_color(rec.entry.group, session) if opts.apply_track_colors else None
            ch_count = rec.out_tc.channels if (rec.out_tc.channels and rec.out_tc.channels > 0) else 2
            uid, trk_chunk = _build_rpp_track_chunk(
                rec.track_name, fader_db=rec.plan.fader_db, channels=ch_count,
                hex_color=color, items=_build_track_items(rec, iid_counter),
            )
            if opts.insert_track_trim:
                trim_db = rec.plan.trim_gain_db if opts.apply_trim_gain else 0.0
                apply_reaper_slot1_trim(trk_chunk, trim_db, preferred_plugin=opts.trim_plugin, donors=donors)
            child_node = RppTrackNode(uid=uid, chunk=trk_chunk, was_folder=False)
            protected_uids.add(uid)
            leaf_chunks[uid] = (trk_chunk, rec)
            if self._is_blank_project:
                fnode = blank_folders.get(rec.folder_id)
                if fnode is None:
                    fcolor = self._resolve_group_color(rec.folder_name, session) if opts.apply_track_colors else None
                    fuid, fchunk = _build_rpp_track_chunk(rec.folder_name, fader_db=0.0, channels=2, hex_color=fcolor)
                    fnode = RppTrackNode(uid=fuid, chunk=fchunk, was_folder=True)
                    blank_folders[rec.folder_id] = fnode
                    tree.append(fnode)
                fnode.children.append(child_node)
            else:
                target_folder = _find_folder_node(tree, rec.folder_id)
                if target_folder is not None:
                    target_folder.children.append(child_node)
                    protected_uids.add(target_folder.uid)
                else:
                    tree.append(child_node)
        return leaf_chunks, protected_uids

    def _assemble_project_ast(
        self,
        session: SessionContext,
        opts: ReaperStageOptions,
        results: list[DawCommandResult],
        *,
        compute_strips: bool,
        progress_cb: Callable[[int, int, str], None] | None = None,
        cancel_cb: Callable[[], bool] | None = None,
        stage_progress: StageProgress | None = None,
    ) -> tuple[RppChunk, list[_ReaperLeafRecord], list[tuple[str, str]], SignalFlowGraph | None, list[str], list[str], dict[str, float]]:
        if stage_progress is not None:
            stage_progress.emit(0.03, "Preparing blank REAPER project\u2026" if self._is_blank_project else "Loading REAPER template\u2026")
        if self._is_blank_project:
            rates = [int(t.samplerate) for t in session.output_tracks if t.samplerate and t.samplerate > 0]
            root = _build_blank_rpp_root(rates[0] if rates else 48000, opts.pan_law_db)
            tree: list[RppTrackNode] = []
            old_uid_by_idx: dict[int, str] = {}
            donors: dict[str, Any] = {}
            empty_entry_uids: set[str] = set()
        else:
            root = parse_rpp(Path(self._template_path).read_text(encoding="utf-8", errors="replace"))
            tracks = root.find_chunks("TRACK")
            tree = extract_folder_tree(tracks)
            _tpl_folders, empty_entry_uids = collect_reaper_assignable_folders(tracks, tree)
            old_uid_by_idx = {idx: nd.uid for idx, nd in enumerate(flatten_folder_tree(tree))}
            donors = collect_reaper_vst3_donors(root)

        used_names_lc = {"master"} | {
            track_name(t).strip().lower() for t in root.find_chunks("TRACK") if track_name(t).strip()
        }
        if stage_progress is not None:
            stage_progress.emit(0.10, "Analyzing track layout and Strip Silence\u2026")
        records, staged_media = self._resolve_leaf_records(
            session, opts, donors, results, compute_strips=compute_strips, used_names_lc=used_names_lc,
        )
        if not records:
            return root, records, staged_media, None, [], [], {}

        if stage_progress is not None:
            stage_progress.emit(0.24, f"Building {len(records)} REAPER tracks and routing\u2026")
        leaf_by_uid, protected_uids = self._insert_leaf_nodes(session, tree, records, opts, donors)
        removed_folders: list[str] = []
        removed_buses: list[str] = []
        if not self._is_blank_project and opts.remove_empty_folders:
            tree, removed_folders, removed_uids = _prune_empty_rpp_folders(
                tree, protected_uids, empty_entry_uids=empty_entry_uids,
            )
            tree, removed_buses = _prune_orphaned_rpp_buses(tree, old_uid_by_idx, removed_uids)

        flat_nodes = flatten_folder_tree(tree)
        if old_uid_by_idx:
            remap_auxrecv_indices(old_uid_by_idx, flat_nodes)
        replace_project_tracks(root, [nd.chunk for nd in flat_nodes])
        root.set_line("RECORD_PATH", ["Media", ""])

        sf_cb = stage_progress.sub_callback(0.30, 0.65, prefix="Computing Signal Flow: ") if stage_progress is not None else progress_cb
        graph, final_faders = self._apply_signal_flow(
            root, session, leaf_by_uid, opts, donors, results,
            progress_cb=sf_cb, cancel_cb=cancel_cb,
        )
        if stage_progress is not None:
            stage_progress.emit(0.68, "Applied bus trims and faders\u2026")
        return root, records, staged_media, graph, removed_folders, removed_buses, final_faders

    def _apply_signal_flow(
        self,
        root: RppChunk,
        session: SessionContext,
        leaf_by_uid: dict[str, tuple[RppChunk, _ReaperLeafRecord]],
        opts: ReaperStageOptions,
        donors: dict[str, Any],
        results: list[DawCommandResult],
        *,
        progress_cb: Callable[[int, int, str], None] | None = None,
        cancel_cb: Callable[[], bool] | None = None,
    ) -> tuple[SignalFlowGraph | None, dict[str, float]]:
        mmap = rpp_to_mixer_session(
            root, preferred_trim_plugin=opts.trim_plugin, apply_trim_gain=opts.apply_trim_gain,
        )
        mixer_name_by_uid = {uid: nm for nm, uid in mmap.track_uid_by_name.items()}
        leaf_entries: dict[str, tuple[str, TrackStagingPlan]] = {}
        leaf_gains: dict[str, tuple[float, float, float, float]] = {}
        for uid, (_chunk, rec) in leaf_by_uid.items():
            if rec.media_rel_path is None:
                continue
            mname = mixer_name_by_uid.get(uid, rec.track_name).lower()
            leaf_entries[mname] = (rec.plan.filepath, rec.plan)
            leaf_gains[mname] = (
                rec.plan.clip_gain_db, rec.plan.fader_db, rec.plan.baked_gain_db, rec.plan.trim_gain_db,
            )
        graph = run_reaper_signal_flow(
            mmap, session, leaf_entries, leaf_gains, opts, progress_cb=progress_cb, cancel_cb=cancel_cb,
        )
        failed_bus_names: set[str] = set()
        if opts.apply_trim_gain:
            for bname, trim_db in graph.recommended_slot_a_trims().items():
                chunk = mmap.track_chunk_by_name.get(bname)
                if chunk is None:
                    continue
                info = apply_reaper_slot1_trim(chunk, trim_db, preferred_plugin=opts.trim_plugin, donors=donors)
                applied = bool(info.get("gain_applied"))
                if not applied:
                    failed_bus_names.add(bname)
                results.append(DawCommandResult(DawCommand("set_slot_a_trim", bname, {
                    "plugin": info.get("plugin"),
                    "trim_db": info.get("target_db", 0.0),
                    "gain_applied": applied,
                    "auto_inserted": bool(info.get("auto_inserted", False)),
                    "scope": "bus",
                }), applied, "" if applied else f"Could not apply Slot 1 Trim on bus '{bname}'."))
        for bname, fader_db in graph.recommended_bus_faders().items():
            if bname in failed_bus_names:
                continue
            chunk = mmap.track_chunk_by_name.get(bname)
            if chunk is not None:
                set_track_fader_db(chunk, fader_db)
                results.append(DawCommandResult(DawCommand("set_fader", bname, {"fader_db": fader_db}), True))
        final_faders: dict[str, float] = {}
        for uid, (chunk, rec) in leaf_by_uid.items():
            mname = mixer_name_by_uid.get(uid, rec.track_name)
            node = graph.nodes.get(mname)
            if node is not None and abs(node.recommended_fader_db - rec.plan.fader_db) >= 0.05:
                set_track_fader_db(chunk, node.recommended_fader_db)
                final_faders[rec.entry_id] = node.recommended_fader_db
            else:
                final_faders[rec.entry_id] = rec.plan.fader_db
        return graph, final_faders

    # ── Preview & Transfer ─────────────────────────────────────────────

    def preview_signal_flow(
        self,
        session: SessionContext,
        *,
        progress_cb: Callable[[int, int, str], None] | None = None,
        cancel_cb: Callable[[], bool] | None = None,
    ) -> SignalFlowGraph | None:
        """Compute offline Signal Flow DAG preview without copying media or writing ``.rpp``."""
        if not session.daw_state.get(self.id, {}).get("assignments"):
            return None
        opts = self._stage_options_from_session(session)
        scratch_results: list[DawCommandResult] = []
        _root, _recs, _media, graph, _rf, _rb, _ff = self._assemble_project_ast(
            session, opts, scratch_results, compute_strips=False,
            progress_cb=progress_cb, cancel_cb=cancel_cb,
        )
        return graph

    def transfer(
        self,
        session: SessionContext,
        output_path: str,
        progress_cb: Callable[[int, int, str], None] | None = None,
        close_when_done: bool = True,
    ) -> list[DawCommandResult]:
        if not session.daw_state.get(self.id, {}).get("assignments"):
            return []
        path = Path(output_path)
        if not self._is_blank_project and self._template_path:
            if path.resolve() == Path(self._template_path).resolve():
                return [DawCommandResult(
                    DawCommand("save_project", output_path, {}), False,
                    "Choose a different output path to preserve the REAPER .rpp template.",
                )]
        opts = self._stage_options_from_session(session)
        results: list[DawCommandResult] = []
        progress = StageProgress(progress_cb)
        progress.emit(0.01, "Building REAPER project\u2026")
        try:
            replace_existing = not session.config.get("_batch_transfer", False)
            if not replace_existing and path.exists():
                raise FileExistsError(f"Output file already exists: {path}")
            root, records, staged_media, graph, removed_folders, removed_buses, final_faders = self._assemble_project_ast(
                session, opts, results, compute_strips=True, stage_progress=progress,
            )
            if not records:
                session.daw_command_log.extend(results)
                return results
            rpp_text = serialize_rpp(root)
            path.parent.mkdir(parents=True, exist_ok=True)
            _stage_media_files(path.parent, staged_media, progress=progress)
            progress.emit(0.96, f"Saving {path.name}\u2026")
            with atomic_writer(path, binary=False, replace_existing=replace_existing) as stream:
                stream.write(rpp_text)
            if graph is not None:
                session.daw_state.setdefault(self.id, {})["signal_flow"] = graph.to_dict()
            self._append_transfer_results(
                results, records, final_faders, removed_folders, removed_buses, output_path,
            )
            progress.emit(1.0, f"Saved {path.name}")
        except Exception as exc:
            for r in results:
                if r.success:
                    r.success = False
                    r.error = "Track could not be published because REAPER project save failed."
            results.append(DawCommandResult(DawCommand("save_project", output_path, {}), False, f"Failed to save: {exc}"))
        session.daw_command_log.extend(results)
        return results

    @staticmethod
    def _append_transfer_results(
        results: list[DawCommandResult],
        records: list[_ReaperLeafRecord],
        final_faders: dict[str, float],
        removed_folders: list[str],
        removed_buses: list[str],
        output_path: str,
    ) -> None:
        for rec in records:
            fader_out = final_faders.get(rec.entry_id, rec.plan.fader_db)
            results.append(DawCommandResult(
                DawCommand("add_track", rec.entry_id, {"folder": rec.folder_name, "fader_db": fader_out}),
                True,
            ))
            if abs(rec.plan.clip_gain_db) >= 0.05:
                results.append(DawCommandResult(
                    DawCommand("set_item_gain", rec.track_name, {"item_gain_db": round(rec.plan.clip_gain_db, 1)}),
                    True,
                ))
            if rec.strip_res is not None:
                results.append(DawCommandResult(
                    DawCommand("strip_silence", rec.track_name, {
                        "clips": len(rec.strip_res.regions),
                        "stripped_pct": round(rec.strip_res.stripped_ratio * 100.0, 1),
                        "kept_whole_fallback": bool(rec.strip_res.kept_whole_fallback),
                    }),
                    True,
                ))
        for fn in removed_folders:
            results.append(DawCommandResult(DawCommand("remove_empty_folder", fn, {}), True))
        for bn in removed_buses:
            results.append(DawCommandResult(DawCommand("remove_unused_bus", bn, {}), True))
        results.append(DawCommandResult(DawCommand("save_project", output_path, {}), True))

    def sync(self, session: SessionContext) -> list[DawCommandResult]:
        return []

    def execute_commands(
        self, session: SessionContext, commands: list[DawCommand],
    ) -> list[DawCommandResult]:
        return []
