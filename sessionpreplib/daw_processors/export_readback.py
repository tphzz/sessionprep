"""Serialized DAW project export readback verification across all 7 supported DAW formats."""

from __future__ import annotations

from collections.abc import Collection, Mapping
import logging
import math
from pathlib import Path
import re
from typing import Any
import xml.etree.ElementTree as ET
import zipfile

from ..fader_grid import BALANCE_SPREAD_LIMIT_DB, validate_realized_path_intervals
from ..signal_flow.dry_null import ExportReadbackReport, verify_serialized_controls

log = logging.getLogger(__name__)
_MIN_DB = -144.0
_STRICT_SERIALIZED_TOL_DB = 0.02


def _lin_to_db(val: float) -> float:
    return _MIN_DB if (not math.isfinite(val) or val <= 0.0) else float(20.0 * math.log10(val))


def _readback_reaper(
    artifact_path: str,
    *,
    trim_plugin: str | None = None,
) -> tuple[dict[str, float], dict[str, float], dict[str, list[float]]]:
    del trim_plugin
    from .reaper_rpp import parse_rpp
    from .reaper_signal_flow import rpp_to_mixer_session

    root = parse_rpp(Path(artifact_path).read_text(encoding="utf-8", errors="replace"))
    mmap = rpp_to_mixer_session(root)
    faders: dict[str, float] = {}
    trims: dict[str, float] = {}
    clips: dict[str, list[float]] = {}
    for mtrk in mmap.mixer.tracks:
        if mtrk.volume_db is not None and math.isfinite(mtrk.volume_db):
            faders[mtrk.name] = float(mtrk.volume_db)
        if mtrk.slot_a_trim is not None and math.isfinite(mtrk.slot_a_trim.gain_db):
            trims[mtrk.name] = float(mtrk.slot_a_trim.gain_db)
        trk = mmap.track_chunk_by_name.get(mtrk.name)
        if trk is None:
            continue
        vals: list[float] = []
        for item in trk.find_chunks("ITEM"):
            vline = item.find_line("VOLPAN")
            if vline is not None and len(vline.tokens) >= 2:
                try:
                    vals.append(_lin_to_db(float(vline.tokens[1])))
                except ValueError:
                    pass
        if vals:
            clips[mtrk.name] = vals
    return faders, trims, clips


def _readback_protools(
    artifact_path: str,
    *,
    trim_plugin: str | None = None,
) -> tuple[dict[str, float], dict[str, float], dict[str, list[float]]]:
    del trim_plugin
    from ptxlib import PtxSession

    from ..ptx.signal_flow import ptx_to_mixer_session

    ptx = PtxSession.from_file(artifact_path)
    mixer = ptx_to_mixer_session(ptx)
    faders: dict[str, float] = {}
    trims: dict[str, float] = {}
    clips: dict[str, list[float]] = {}
    for mtrk in mixer.tracks:
        if mtrk.volume_db is not None and math.isfinite(mtrk.volume_db):
            faders[mtrk.name] = float(mtrk.volume_db)
        if mtrk.slot_a_trim is not None and math.isfinite(mtrk.slot_a_trim.gain_db):
            trims[mtrk.name] = float(mtrk.slot_a_trim.gain_db)
    for ptrk in ptx.tracks:
        if ptrk.track_type != "Audio":
            continue
        vals: list[float] = []
        for ev in ptx.resolve_audio_events(ptrk):
            cg = getattr(ev, "clip_gain_db", None)
            if cg is not None and math.isfinite(float(cg)):
                vals.append(float(cg))
        if vals:
            clips[ptrk.name] = vals
    return faders, trims, clips


def _readback_cubase(
    artifact_path: str,
    *,
    trim_plugin: str | None = None,
) -> tuple[dict[str, float], dict[str, float], dict[str, list[float]]]:
    del trim_plugin
    from cprlib import CprSession

    from .cubase_signal_flow import cubase_to_mixer_session

    cpr = CprSession.from_file(artifact_path)
    mmap = cubase_to_mixer_session(cpr, apply_trim_gain=True)
    faders: dict[str, float] = {}
    trims: dict[str, float] = {}
    clips: dict[str, list[float]] = {}
    for mtrk in mmap.mixer.tracks:
        if mtrk.volume_db is not None and math.isfinite(mtrk.volume_db):
            faders[mtrk.name] = float(mtrk.volume_db)
        if mtrk.slot_a_trim is not None and math.isfinite(mtrk.slot_a_trim.gain_db):
            trims[mtrk.name] = float(mtrk.slot_a_trim.gain_db)
    for ch in cpr.channels:
        mname = mmap.channel_name_by_index.get(ch.index) or ch.name
        if mname not in faders and ch.volume_db is not None and math.isfinite(ch.volume_db):
            faders[mname] = float(ch.volume_db)
        if mname not in trims and ch.pre_gain_db is not None and math.isfinite(ch.pre_gain_db):
            trims[mname] = float(ch.pre_gain_db)
    audio_names_by_raw: dict[str, list[str]] = {}
    for ch in cpr.channels:
        if (ch.channel_type or "").lower() == "audio":
            audio_names_by_raw.setdefault(ch.name, []).append(mmap.channel_name_by_index.get(ch.index) or ch.name)
    raw_seen: dict[str, int] = {}
    for trk in cpr.tracks:
        if trk.track_type != "audio" or not trk.events:
            continue
        ch_idx = getattr(trk, "channel_index", None)
        if ch_idx is not None and ch_idx in mmap.channel_name_by_index:
            tname = mmap.channel_name_by_index[ch_idx]
        else:
            occ = raw_seen.get(trk.name, 0)
            raw_seen[trk.name] = occ + 1
            cands = audio_names_by_raw.get(trk.name, [])
            tname = cands[occ] if occ < len(cands) else trk.name
        vals = [
            float(cg)
            for ev in trk.events
            if (cg := getattr(ev, "gain_db", None)) is not None and math.isfinite(float(cg))
        ]
        if vals:
            clips[tname] = vals
    return faders, trims, clips


def _extract_studiopro_clip_gains(
    artifact_path: str,
    uid_to_name: Mapping[str, str] | None = None,
) -> dict[str, list[float]]:
    from songlib.lowlevel import SongBuffer, db_from_gain, extract_xml_attr, find_balanced_blocks

    buf = SongBuffer.from_file(artifact_path)
    text = buf.read_text("Song/song.xml")
    uid_map = {k.lower(): v for k, v in (uid_to_name or {}).items() if k and v}
    clips: dict[str, list[float]] = {}
    for ls, le, open_tag in find_balanced_blocks(text, "List"):
        if extract_xml_attr(open_tag, "x:id") != "Tracks":
            continue
        inner = text[ls:le]
        for s, e, m_open in find_balanced_blocks(inner, "MediaTrack"):
            blk = inner[s:e]
            cid_m = re.search(r"<UID\b[^>]*\bx:id=[\"']channelID[\"'][^>]*>", blk)
            ch_uid = (extract_xml_attr(cid_m.group(0), "uid") or "").lower() if cid_m else ""
            tname = uid_map.get(ch_uid) or (extract_xml_attr(m_open, "name") or "").strip()
            if not tname:
                continue
            evs = find_balanced_blocks(blk, "AudioEvent")
            if not evs:
                continue
            vals: list[float] = []
            for es, ee, _ in evs:
                eblk = blk[es:ee]
                m = re.search(r'<Attributes\b[^>]*\bx:id="volumeCurve"[^>]*\blevel="([^"]+)"', eblk)
                if m:
                    try:
                        db = db_from_gain(float(m.group(1)))
                        if db is not None and math.isfinite(db):
                            vals.append(float(db))
                            continue
                    except ValueError:
                        pass
                vals.append(0.0)
            if vals:
                clips[tname] = vals
    return clips


def _readback_studiopro(
    artifact_path: str,
    *,
    trim_plugin: str | None = None,
) -> tuple[dict[str, float], dict[str, float], dict[str, list[float]]]:
    import songlib

    from .studiopro_signal_flow import (
        TRIM_PLUGIN_INPUT_FX,
        TRIM_PLUGIN_MIXTOOL,
        inspect_studiopro_slot1_mixtool,
        normalize_studiopro_trim_plugin,
        studiopro_to_mixer_session,
    )

    song = songlib.SongSession.open(artifact_path)
    eff_trim = normalize_studiopro_trim_plugin(trim_plugin) if trim_plugin is not None else TRIM_PLUGIN_INPUT_FX
    mmap = studiopro_to_mixer_session(song, trim_plugin=eff_trim, apply_trim_gain=True)
    faders: dict[str, float] = {}
    trims: dict[str, float] = {}
    uid_to_name = {uid.lower(): name for uid, name in mmap.channel_name_by_uid.items() if uid and name}
    for trk in mmap.mixer.tracks:
        if trk.volume_db is not None and math.isfinite(trk.volume_db):
            faders[trk.name] = float(trk.volume_db)
        if trk.slot_a_trim is not None and math.isfinite(trk.slot_a_trim.gain_db):
            trims[trk.name] = float(trk.slot_a_trim.gain_db)
    for ch in song.channels:
        tname = uid_to_name.get((ch.uid or "").lower())
        if not tname:
            continue
        mixtool = inspect_studiopro_slot1_mixtool(ch)
        in_gain = float(ch.input_gain_db) if (ch.input_gain_db is not None and math.isfinite(ch.input_gain_db)) else None
        if trim_plugin == TRIM_PLUGIN_MIXTOOL and mixtool is not None and math.isfinite(mixtool.gain_db):
            trims[tname] = float(mixtool.gain_db)
        elif trim_plugin == TRIM_PLUGIN_INPUT_FX and in_gain is not None:
            trims[tname] = in_gain
        elif mixtool is not None and math.isfinite(mixtool.gain_db) and (in_gain is None or abs(in_gain) < 1e-6 or abs(mixtool.gain_db) >= 1e-6):
            trims[tname] = float(mixtool.gain_db)
        elif in_gain is not None:
            trims.setdefault(tname, in_gain)
    clips = _extract_studiopro_clip_gains(artifact_path, uid_to_name)
    return faders, trims, clips


def _extract_dawproject_lane_clip_gains(lanes: Any) -> list[float]:
    vals: list[float] = []
    clip_els = list(lanes.findall(".//Clip"))
    if clip_els:
        for cel in clip_els:
            if cel.find(".//Audio") is None:
                continue
            found = False
            for pts in cel.iter("Points"):
                tgt = pts.find("Target")
                if tgt is not None and (tgt.get("expression") or "").strip() == "gain":
                    rp = pts.find("RealPoint")
                    if rp is not None and rp.get("value") is not None:
                        try:
                            vals.append(_lin_to_db(float(rp.get("value", "1.0"))))
                            found = True
                            break
                        except ValueError:
                            pass
            if not found:
                vals.append(0.0)
        return vals
    for pts in lanes.iter("Points"):
        tgt = pts.find("Target")
        if tgt is not None and (tgt.get("expression") or "").strip() == "gain":
            rp = pts.find("RealPoint")
            if rp is not None and rp.get("value") is not None:
                try:
                    vals.append(_lin_to_db(float(rp.get("value", "1.0"))))
                except ValueError:
                    pass
    if not vals and lanes.find(".//Audio") is not None:
        vals.append(0.0)
    return vals


def _readback_dawproject(
    artifact_path: str,
    *,
    trim_plugin: str | None = None,
) -> tuple[dict[str, float], dict[str, float], dict[str, list[float]]]:
    del trim_plugin
    from lxml import etree

    from .dawproject_signal_flow import dawproject_xml_to_mixer_session

    with zipfile.ZipFile(artifact_path, "r") as zf:
        names_lc = {m.replace("\\", "/").lower(): m for m in zf.namelist()}

        def _read_member(rel: str) -> bytes | None:
            actual = names_lc.get(rel.replace("\\", "/").lower())
            return zf.read(actual) if actual else None

        root = etree.fromstring(zf.read("project.xml"))
        mmap = dawproject_xml_to_mixer_session(root, _read_member, apply_trim_gain=True)
        faders: dict[str, float] = {}
        trims: dict[str, float] = {}
        for mtrk in mmap.mixer.tracks:
            if mtrk.volume_db is not None and math.isfinite(mtrk.volume_db):
                faders[mtrk.name] = float(mtrk.volume_db)
            if mtrk.slot_a_trim is not None and math.isfinite(mtrk.slot_a_trim.gain_db):
                trims[mtrk.name] = float(mtrk.slot_a_trim.gain_db)
        tid_to_name: dict[str, str] = {}
        for el in root.iter("Track"):
            tid = (el.get("id") or "").strip()
            if not tid:
                continue
            ch_el = el.find("Channel")
            cid = (ch_el.get("id") or "").strip() if ch_el is not None else ""
            mapped = mmap.node_by_channel_id.get(cid) if cid else None
            raw_nm = (el.get("name") or "").strip()
            if mapped or raw_nm:
                tid_to_name[tid] = mapped or raw_nm
        clips: dict[str, list[float]] = {}
        for lanes in root.iter("Lanes"):
            tname = tid_to_name.get((lanes.get("track") or "").strip())
            if not tname:
                continue
            vals = _extract_dawproject_lane_clip_gains(lanes)
            if vals:
                clips.setdefault(tname, []).extend(vals)
    return faders, trims, clips


def _readback_ardour(
    artifact_path: str,
    *,
    trim_plugin: str | None = None,
) -> tuple[dict[str, float], dict[str, float], dict[str, list[float]]]:
    del trim_plugin
    from .ardour_signal_flow import ardour_to_mixer_session
    from .ardour_xml import parse_ardour_xml

    raw_bytes = Path(artifact_path).read_bytes()
    sess = parse_ardour_xml(raw_bytes)
    mmap = ardour_to_mixer_session(sess, apply_trim_gain=True)
    faders: dict[str, float] = {}
    trims: dict[str, float] = {}
    clips: dict[str, list[float]] = {}
    for mtrk in mmap.mixer.tracks:
        if mtrk.volume_db is not None and math.isfinite(mtrk.volume_db):
            faders[mtrk.name] = float(mtrk.volume_db)
        if mtrk.slot_a_trim is not None and math.isfinite(mtrk.slot_a_trim.gain_db):
            trims[mtrk.name] = float(mtrk.slot_a_trim.gain_db)

    root = ET.fromstring(raw_bytes)
    pl_by_id: dict[str, ET.Element] = {}
    pl_by_route: dict[str, ET.Element] = {}
    pls = root.find("Playlists")
    if pls is not None:
        for pl in pls.findall("Playlist"):
            pid = (pl.get("id") or "").strip()
            oid = (pl.get("orig-track-id") or "").strip()
            if pid:
                pl_by_id[pid] = pl
            if oid:
                pl_by_route[oid] = pl
    for route in root.iter("Route"):
        rid = (route.get("id") or "").strip()
        name = mmap.route_name_by_id.get(rid) or (route.get("name") or "").strip()
        if not name:
            continue
        for proc in route.findall("Processor"):
            ptype = (proc.get("type") or "").lower()
            ctrl = proc.find("Controllable")
            if ctrl is None or ctrl.get("value") is None:
                continue
            db = _lin_to_db(float(ctrl.get("value", "1.0")))
            if ptype == "amp":
                faders.setdefault(name, db)
            elif ptype == "trim":
                trims.setdefault(name, db)
        matched_pl = pl_by_id.get((route.get("audio-playlist") or "").strip())
        if matched_pl is None:
            matched_pl = pl_by_route.get(rid)
        if matched_pl is not None:
            vals = [
                _lin_to_db(float(sa)) if (sa := reg.get("scale-amplitude")) is not None else 0.0
                for reg in matched_pl.findall("Region")
            ]
            if vals:
                clips[name] = vals
    return faders, trims, clips


def _readback_logic(
    artifact_path: str,
    *,
    trim_plugin: str | None = None,
) -> tuple[dict[str, float], dict[str, float], dict[str, list[float]]]:
    del trim_plugin
    from logicxkit.logic.services.regions.region_locate import listed

    from .logic_audit import resolve_active_alternative
    from .logic_signal_flow import logic_to_mixer_session

    p = Path(artifact_path)
    if p.is_dir():
        alt, _alts = resolve_active_alternative(p)
        proj_data = p / "Alternatives" / alt / "ProjectData"
    else:
        proj_data = p
    data = proj_data.read_bytes()
    mmap = logic_to_mixer_session(data)
    faders: dict[str, float] = {}
    trims: dict[str, float] = {}
    for mtrk in mmap.mixer.tracks:
        if mtrk.volume_db is not None and math.isfinite(mtrk.volume_db):
            faders[mtrk.name] = float(mtrk.volume_db)
        if mtrk.slot_a_trim is not None and math.isfinite(mtrk.slot_a_trim.gain_db):
            trims[mtrk.name] = float(mtrk.slot_a_trim.gain_db)
    name_by_obj = {oid: nm for nm, oid in mmap.object_id_by_track_name.items()}
    clips: dict[str, list[float]] = {}
    for loc in listed(data):
        if loc.kind != "audio" or loc.audio is None:
            continue
        nm = name_by_obj.get(loc.audio.object_id) or getattr(loc.audio, "track", None)
        if nm:
            gain = getattr(loc.audio.params, "gain", 0)
            clips.setdefault(str(nm), []).append(float(gain))
    return faders, trims, clips


_READBACK_EXTRACTORS = {
    "reaper": _readback_reaper,
    "protools": _readback_protools,
    "cubase": _readback_cubase,
    "studiopro": _readback_studiopro,
    "dawproject": _readback_dawproject,
    "ardour": _readback_ardour,
    "logic": _readback_logic,
}


def read_daw_export_controls(
    daw_mode: str,
    artifact_path: str,
    *,
    trim_plugin: str | None = None,
) -> tuple[dict[str, float], dict[str, float], dict[str, tuple[float, ...]]]:
    """Extract raw deserialized ``(faders, trims, clip_gains_per_track)`` from a serialized DAW file."""
    mode = (daw_mode or "").strip().lower()
    extractor = _READBACK_EXTRACTORS.get(mode)
    if extractor is None:
        return {}, {}, {}
    faders, trims, clips_multi = extractor(artifact_path, trim_plugin=trim_plugin)
    return faders, trims, {k: tuple(v) for k, v in clips_multi.items()}


def _worst_clip_gain_per_track(
    clips_multi: Mapping[str, list[float]],
    planned_clip_gains: Mapping[str, float] | None,
) -> dict[str, float]:
    """Select the worst-deviating clip gain per track so partially patched multi-clip tracks never pass."""
    planned_lc = {k.lower(): float(v) for k, v in (planned_clip_gains or {}).items()}
    out: dict[str, float] = {}
    for nm, vals in clips_multi.items():
        if not vals:
            continue
        tgt = planned_lc.get(nm.lower())
        out[nm] = max(vals, key=lambda v: abs(v - tgt)) if tgt is not None else vals[0]
    return out


def _readback_and_verify(
    daw_mode: str,
    artifact_path: str,
    planned_faders: Mapping[str, float],
    *,
    planned_trims: Mapping[str, float] | None = None,
    planned_clip_gains: Mapping[str, float] | None = None,
    trim_plugin: str | None = None,
    tolerance_db: float = 0.15,
    optional_zero_trims: Collection[str] | None = None,
) -> tuple[ExportReadbackReport, dict[str, float], dict[str, float], dict[str, float]]:
    mode = (daw_mode or "").strip().lower()
    extractor = _READBACK_EXTRACTORS.get(mode)
    has_planned = bool(planned_faders or planned_trims or planned_clip_gains)
    if extractor is None:
        return (
            ExportReadbackReport(
                daw_mode=mode,
                verification_boundary="plan",
                artifact_path=str(artifact_path),
                passed=not has_planned,
                max_error_db=0.0,
                tolerance_db=tolerance_db,
                checked_controls=0,
                missing_nodes=(f"unsupported_daw_mode:{mode}",) if has_planned else (),
            ),
            {}, {}, {},
        )
    rb_faders, rb_trims, rb_clips_multi = extractor(artifact_path, trim_plugin=trim_plugin)
    if optional_zero_trims and planned_trims:
        eff_rb_trims = dict(rb_trims)
        rb_trims_lc = {k.lower() for k in rb_trims}
        rb_faders_lc = {k.lower() for k in rb_faders}
        for nm in optional_zero_trims:
            if nm in planned_trims and abs(float(planned_trims[nm])) <= 1e-9:
                if nm.lower() not in rb_trims_lc and nm.lower() in rb_faders_lc:
                    eff_rb_trims[nm] = 0.0
    else:
        eff_rb_trims = rb_trims
    rb_clips = _worst_clip_gain_per_track(rb_clips_multi, planned_clip_gains)
    rep = verify_serialized_controls(
        daw_mode=mode,
        artifact_path=artifact_path,
        planned_faders=planned_faders,
        readback_faders=rb_faders,
        planned_trims=planned_trims,
        readback_trims=eff_rb_trims,
        planned_clip_gains=planned_clip_gains,
        readback_clip_gains=rb_clips,
        boundary="serialized",
        tolerance_db=tolerance_db,
    )
    return rep, rb_faders, eff_rb_trims, rb_clips


def verify_daw_export_readback(
    daw_mode: str,
    artifact_path: str,
    planned_faders: Mapping[str, float],
    *,
    planned_trims: Mapping[str, float] | None = None,
    planned_clip_gains: Mapping[str, float] | None = None,
    trim_plugin: str | None = None,
    tolerance_db: float = 0.15,
    optional_zero_trims: Collection[str] | None = None,
) -> ExportReadbackReport:
    """Read back written controls directly from serialized DAW project files (all 7 hosts)."""
    rep, _f, _t, _c = _readback_and_verify(
        daw_mode, artifact_path, planned_faders,
        planned_trims=planned_trims, planned_clip_gains=planned_clip_gains,
        trim_plugin=trim_plugin, tolerance_db=tolerance_db,
        optional_zero_trims=optional_zero_trims,
    )
    return rep


def _bus_trim_written(nd: Mapping[str, Any], *, solver_mode: str = "v13") -> bool:
    if not (nd.get("staged") and nd.get("slot_a_trim_plugin")):
        return False
    if str(nd.get("staging_strategy") or "") not in ("trim_and_fader", "trim_only"):
        return False
    if nd.get("recommended_trim_db") is None:
        return False
    prec = max(1, int(nd.get("slot_a_trim_precision") or 1))
    eps = 1e-4 if solver_mode == "v13" else (0.02 if prec >= 2 else 0.05)
    rec_t = float(nd["recommended_trim_db"])
    tpl_t = float(nd.get("template_trim_db") or 0.0)
    return bool(
        nd.get("slot_a_trim_active")
        or nd.get("slot_a_trim_replace")
        or abs(rec_t - tpl_t) >= eps
        or abs(rec_t) >= eps
    )


def _planned_controls_from_sf_dict(
    sf_dict: Mapping[str, Any],
    *,
    leaf_uses_trim: bool,
) -> tuple[dict[str, float], dict[str, float], dict[str, float], set[str]]:
    faders: dict[str, float] = {}
    trims: dict[str, float] = {}
    clips: dict[str, float] = {}
    opt_zero_trims: set[str] = set()
    solver_mode = str(sf_dict.get("solver_mode") or "v13")
    nodes = sf_dict.get("nodes") or {}
    for nm, nd in nodes.items():
        if not isinstance(nd, Mapping):
            continue
        ttype = str(nd.get("track_type") or "")
        if ttype in ("Audio", "Instrument"):
            if nd.get("pre_fader_peak_db") is None and nd.get("classification") in ("Silent", "Error"):
                continue
            if nd.get("recommended_fader_db") is not None:
                faders[nm] = float(nd["recommended_fader_db"])
            baked = float(nd.get("baked_gain_db") or 0.0)
            if leaf_uses_trim and abs(baked) <= 1e-9 and nd.get("leaf_trim_db") is not None:
                lt = float(nd["leaf_trim_db"])
                trims[nm] = lt
                if abs(lt) <= 1e-9:
                    opt_zero_trims.add(nm)
            elif not leaf_uses_trim and abs(baked) <= 1e-9 and nd.get("clip_gain_db") is not None:
                clips[nm] = float(nd["clip_gain_db"])
        elif nd.get("staged") or nd.get("is_overridden"):
            strat = str(nd.get("staging_strategy") or "")
            if (
                (nd.get("is_overridden") or strat in ("trim_and_fader", "fader_only"))
                and nd.get("recommended_fader_db") is not None
            ):
                faders[nm] = float(nd["recommended_fader_db"])
            if _bus_trim_written(nd, solver_mode=solver_mode):
                trims[nm] = float(nd["recommended_trim_db"])
    return faders, trims, clips, opt_zero_trims


def _is_active_sf_node(nd: Mapping[str, Any]) -> bool:
    return not bool(nd.get("is_muted") or nd.get("is_inactive") or nd.get("is_parallel_parked"))


def _active_serialized_graph(
    sf_dict: Mapping[str, Any],
) -> tuple[list[str], dict[str, list[str]], list[str]]:
    nodes = sf_dict.get("nodes") or {}
    order = [str(n) for n in (sf_dict.get("topological_order") or ()) if n in nodes]
    if not order:
        return [], {}, []
    active = {n for n in order if isinstance(nodes[n], Mapping) and _is_active_sf_node(nodes[n])}
    raw_out: dict[str, list[str]] = {n: [] for n in order}
    act_out: dict[str, list[str]] = {n: [] for n in order}
    for e in sf_dict.get("edges") or ():
        if not isinstance(e, Mapping) or e.get("kind", "main") != "main":
            continue
        src, tgt = str(e.get("source") or ""), str(e.get("target") or "")
        if src in nodes and tgt in nodes:
            raw_out.setdefault(src, []).append(tgt)
            if src in active and tgt in active:
                act_out.setdefault(src, []).append(tgt)
    live_reach: set[str] = set()
    for n in reversed(order):
        if n not in active:
            continue
        nd = nodes[n]
        if str(nd.get("track_type") or "") == "Master":
            live_reach.add(n)
        elif act_out.get(n):
            if any(t in live_reach for t in act_out[n]):
                live_reach.add(n)
        elif not raw_out.get(n) and bool(nd.get("output_bus")):
            live_reach.add(n)
    leaves = [
        n for n in order
        if n in live_reach
        and str(nodes[n].get("track_type") or "") in ("Audio", "Instrument")
        and nodes[n].get("post_fader_peak_db") is not None
        and not bool(nodes[n].get("is_balance_excluded"))
        and str(nodes[n].get("classification") or "") not in ("Silent", "Error")
    ]
    routed: set[str] = set(leaves)
    for n in order:
        if n in routed:
            for nxt in act_out.get(n, ()):
                if nxt in live_reach:
                    routed.add(nxt)
    routed_order = [n for n in order if n in routed]
    main_in: dict[str, list[str]] = {n: [] for n in routed_order}
    for n in routed_order:
        for nxt in act_out.get(n, ()):
            if nxt in routed:
                main_in[nxt].append(n)
    return routed_order, main_in, leaves


def _node_plan_and_serialized_deltas(
    nodes: Mapping[str, Any],
    order: list[str],
    rb_maps: tuple[dict[str, float], dict[str, float], dict[str, float]],
    *,
    leaf_uses_trim: bool,
    solver_mode: str,
) -> tuple[dict[str, float], dict[str, float]]:
    rb_f_lc, rb_t_lc, rb_c_lc = rb_maps
    ser_deltas: dict[str, float] = {}
    err_deltas: dict[str, float] = {}
    for nm in order:
        nd = nodes[nm]
        lc = nm.lower()
        ttype = str(nd.get("track_type") or "")
        if ttype in ("Audio", "Instrument"):
            baked = float(nd.get("baked_gain_db") or 0.0)
            if abs(baked) > 1e-9:
                plan_pre = ser_pre = baked
            elif leaf_uses_trim:
                plan_pre = float(nd.get("leaf_trim_db") or 0.0)
                ser_pre = rb_t_lc.get(lc, plan_pre)
            else:
                plan_pre = float(nd.get("clip_gain_db") or 0.0)
                ser_pre = rb_c_lc.get(lc, plan_pre)
            plan_fdr = float(nd.get("recommended_fader_db") or 0.0)
            ser_fdr = rb_f_lc.get(lc, plan_fdr)
            plan_d, ser_d = plan_pre + plan_fdr, ser_pre + ser_fdr
        else:
            tpl_t = float(nd["template_trim_db"]) if (nd.get("slot_a_trim_active") and nd.get("template_trim_db") is not None) else 0.0
            tpl_f = float(nd["template_fader_db"]) if nd.get("template_fader_db") is not None else 0.0
            tw = _bus_trim_written(nd, solver_mode=solver_mode)
            rec_t = nd.get("recommended_trim_db")
            plan_t = float(rec_t) if (tw and rec_t is not None) else tpl_t
            ser_t = rb_t_lc.get(lc, plan_t) if (tw or nd.get("slot_a_trim_active")) else tpl_t
            strat = str(nd.get("staging_strategy") or "")
            fw = bool(nd.get("is_overridden") or (nd.get("staged") and strat in ("trim_and_fader", "fader_only")))
            rec_f = nd.get("recommended_fader_db")
            plan_f = float(rec_f) if (fw and rec_f is not None) else tpl_f
            ser_f = rb_f_lc.get(lc, plan_f)
            plan_d = (plan_t - tpl_t) + (plan_f - tpl_f)
            ser_d = (ser_t - tpl_t) + (ser_f - tpl_f)
        ser_deltas[nm] = ser_d
        err_deltas[nm] = ser_d - plan_d
    return ser_deltas, err_deltas


def _verify_serialized_path_balance(
    sf_dict: Mapping[str, Any],
    rb_faders: Mapping[str, float],
    rb_trims: Mapping[str, float],
    rb_clips: Mapping[str, float],
    *,
    leaf_uses_trim: bool,
) -> list[str]:
    routed_order, main_in, leaves = _active_serialized_graph(sf_dict)
    if not routed_order or not leaves:
        return []
    nodes = sf_dict.get("nodes") or {}
    bv = sf_dict.get("balance_validation") or {}
    rb_maps = (
        {k.lower(): float(v) for k, v in rb_faders.items()},
        {k.lower(): float(v) for k, v in rb_trims.items()},
        {k.lower(): float(v) for k, v in rb_clips.items()},
    )
    ser_deltas, err_deltas = _node_plan_and_serialized_deltas(
        nodes, routed_order, rb_maps,
        leaf_uses_trim=leaf_uses_trim,
        solver_mode=str(sf_dict.get("solver_mode") or "v13"),
    )
    errs: list[str] = []
    err_rep = validate_realized_path_intervals(
        routed_order, main_in, leaves=leaves,
        node_deltas_db=err_deltas, spread_limit_db=BALANCE_SPREAD_LIMIT_DB,
    )
    max_cum = max((max(abs(lo), abs(hi)) for lo, hi in err_rep.node_out_intervals.values()), default=0.0)
    if max_cum > BALANCE_SPREAD_LIMIT_DB + 1e-6:
        errs.append(
            f"Serialized cumulative path drift {max_cum:.3f} dB exceeds {BALANCE_SPREAD_LIMIT_DB:.2f} dB"
        )
    if bv.get("dry_balance_verified") and not bv.get("overridden_busses"):
        routed_set = set(routed_order)
        strict_specs = [
            (str(sr["group_id"]), tuple(sr["members"]), sr.get("comparison_tap"))
            for sr in (bv.get("strict_group_results") or ())
            if isinstance(sr, Mapping) and sr.get("group_id") and sr.get("members")
            and all(m in routed_set for m in sr["members"])
            and (not sr.get("comparison_tap") or sr["comparison_tap"] in routed_set)
        ]
        ser_rep = validate_realized_path_intervals(
            routed_order, main_in, leaves=leaves,
            node_deltas_db=ser_deltas, strict_groups=strict_specs,
            spread_limit_db=BALANCE_SPREAD_LIMIT_DB,
        )
        if ser_rep.violations:
            errs.append(
                f"Serialized dry-balance spread {ser_rep.max_spread_db:.3f} dB exceeds {BALANCE_SPREAD_LIMIT_DB:.2f} dB"
            )
        for gid, (_ok, _sh, sg_spread) in ser_rep.strict_group_status.items():
            if sg_spread is not None and sg_spread > _STRICT_SERIALIZED_TOL_DB + 1e-9:
                errs.append(
                    f"Serialized strict phase group '{gid}' drifted by {sg_spread:.3f} dB "
                    f"(limit {_STRICT_SERIALIZED_TOL_DB:.2f} dB)"
                )
    return errs


def _mark_readback_failed(bv: dict[str, Any], message: str) -> None:
    bv["verification_boundary"] = "plan"
    bv["dry_balance_verified"] = False
    bv["converged"] = False
    if str(bv.get("status") or "") not in ("error", "blocked"):
        bv["status"] = "unconverged"
    diags = bv.get("conflict_diagnostics")
    if isinstance(diags, list):
        if message not in diags:
            diags.append(message)
    else:
        bv["conflict_diagnostics"] = [message]
    bv["summary"] = message


def attach_export_readback_to_signal_flow(
    daw_mode: str,
    artifact_path: str,
    sf_dict: dict[str, Any],
    *,
    trim_plugin: str | None = None,
    leaf_uses_trim: bool = False,
    tolerance_db: float = 0.05,
) -> ExportReadbackReport | None:
    """Verify serialized DAW export controls and upgrade ``verification_boundary`` in *sf_dict*."""
    bv = sf_dict.get("balance_validation")
    if not isinstance(bv, dict):
        return None
    faders, trims, clips, opt_zero_trims = _planned_controls_from_sf_dict(sf_dict, leaf_uses_trim=leaf_uses_trim)
    if not (faders or trims or clips):
        return None
    try:
        rep, rb_faders, rb_trims, rb_clips = _readback_and_verify(
            daw_mode, artifact_path, faders,
            planned_trims=trims, planned_clip_gains=clips,
            trim_plugin=trim_plugin, tolerance_db=tolerance_db,
            optional_zero_trims=opt_zero_trims,
        )
    except Exception as exc:
        msg = f"Serialized export readback failed ({daw_mode}): {exc}"
        log.warning("Export readback verification failed for %s (%s): %s", daw_mode, artifact_path, exc)
        _mark_readback_failed(bv, msg)
        return None
    rb_dict = rep.to_dict()
    bv["export_readback"] = rb_dict
    if rep.passed:
        path_errs = _verify_serialized_path_balance(
            sf_dict, rb_faders, rb_trims, rb_clips, leaf_uses_trim=leaf_uses_trim,
        )
        if path_errs:
            msg = f"Serialized export path drift ({daw_mode}): {'; '.join(path_errs)}"
            rb_dict["passed"] = False
            rb_dict["verification_boundary"] = "plan"
            rb_dict["path_errors"] = list(path_errs)
            log.warning("%s (%s)", msg, artifact_path)
            _mark_readback_failed(bv, msg)
            return ExportReadbackReport(
                daw_mode=rep.daw_mode, verification_boundary="plan",
                artifact_path=rep.artifact_path, passed=False,
                max_error_db=rep.max_error_db, tolerance_db=rep.tolerance_db,
                checked_controls=rep.checked_controls, mismatches=rep.mismatches,
                missing_nodes=rep.missing_nodes + tuple(path_errs),
            )
        bv["verification_boundary"] = rep.verification_boundary
    else:
        msg = (
            f"Serialized export readback mismatch ({daw_mode}): "
            f"max_err={rep.max_error_db:.3f} dB, mismatches={len(rep.mismatches)}, missing={len(rep.missing_nodes)}"
        )
        log.warning(
            "Serialized export readback drift on %s (%s): max_err=%.3f dB, mismatches=%d, missing=%d",
            daw_mode, artifact_path, rep.max_error_db, len(rep.mismatches), len(rep.missing_nodes),
        )
        _mark_readback_failed(bv, msg)
    return rep
