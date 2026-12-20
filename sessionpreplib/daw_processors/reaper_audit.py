"""Offline audit for REAPER (``.rpp``) mix templates and blank-project readiness."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

from .reaper_rpp import (
    ReaperPanLaw,
    collect_reaper_assignable_folders,
    extract_folder_tree,
    parse_rpp,
    project_pan_law,
    project_samplerate,
)
from .reaper_trim import (
    collect_reaper_vst3_donors,
    normalize_reaper_trim_plugin,
)
from .template_audit_cache import (
    file_stat_signature,
    get_cached_template_snapshot,
    store_cached_template_snapshot,
)


@dataclass(frozen=True)
class ReaperTemplateAudit:
    """Result of auditing a REAPER ``.rpp`` template (or Blank Project target)."""

    template_path: str
    is_valid: bool
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    is_blank_project: bool = False
    template_samplerate: int | None = None
    template_pan_law_db: float | None = None
    template_pan_law: ReaperPanLaw | None = None
    track_count: int = 0
    folder_count: int = 0
    vst3_donors: tuple[str, ...] = ()

    @property
    def has_warnings(self) -> bool:
        return bool(self.warnings)


def _collect_audit_warnings(
    *,
    tpl_sr: int,
    tpl_pan_law: ReaperPanLaw | None,
    configured_pan_law_db: float,
    track_sample_rates: tuple[int, ...],
    trim_plugin: str,
    insert_track_trim: bool,
    apply_trim_gain: bool,
    donor_keys: frozenset[str],
) -> list[str]:
    warnings: list[str] = []
    mismatched_rates = sorted({int(r) for r in track_sample_rates if r > 0 and int(r) != tpl_sr})
    if mismatched_rates:
        rates_str = ", ".join(f"{r} Hz" for r in mismatched_rates)
        warnings.append(
            f"Sample-rate mismatch: template SAMPLERATE is {tpl_sr} Hz while assigned tracks use "
            f"{rates_str} (REAPER will resample on playback)."
        )
    if tpl_pan_law is not None and (
        abs(tpl_pan_law.depth_db - float(configured_pan_law_db)) >= 0.05 or tpl_pan_law.compensated
    ):
        warnings.append(
            f"Project pan law: template sets PANLAW {tpl_pan_law.label} while "
            f"fallback Signal-Flow Pan Law is {configured_pan_law_db:.1f} dB — Signal Flow "
            f"estimates will use template {tpl_pan_law.label}."
        )
    pref = normalize_reaper_trim_plugin(trim_plugin)
    if pref in ("trackcontrol", "protility") and (insert_track_trim or apply_trim_gain) and pref not in donor_keys:
        warnings.append(
            f"Template has no calibrated {pref} VST3 donor; bus/track Slot 1 Trim will not "
            "insert VST3 until a donor track exists or JSFX utility/volume is selected."
        )
    return warnings


@dataclass(frozen=True)
class _ReaperTemplateSnapshot:
    """Immutable file-level metadata extracted from a parsed ``.rpp`` template."""

    tpl_sr: int
    tpl_pan_law: ReaperPanLaw | None
    track_count: int
    folder_count: int
    donor_keys: frozenset[str]


def _load_reaper_template_snapshot(path: Path) -> _ReaperTemplateSnapshot:
    sig = file_stat_signature(path)
    if sig is not None:
        cached = get_cached_template_snapshot("reaper", sig)
        if isinstance(cached, _ReaperTemplateSnapshot):
            return cached
    root = parse_rpp(path.read_text(encoding="utf-8", errors="replace"))
    tracks = root.find_chunks("TRACK")
    tree = extract_folder_tree(tracks)
    donors = collect_reaper_vst3_donors(root)
    folders, _entry_uids = collect_reaper_assignable_folders(tracks, tree)
    snap = _ReaperTemplateSnapshot(
        tpl_sr=project_samplerate(root),
        tpl_pan_law=project_pan_law(root),
        track_count=len(tracks),
        folder_count=len(folders),
        donor_keys=frozenset(donors.keys()),
    )
    if sig is not None:
        store_cached_template_snapshot("reaper", sig, snap)
    return snap


def audit_reaper_template(
    template_path: str,
    *,
    is_blank_project: bool = False,
    trim_plugin: str = "jsfx_volume",
    insert_track_trim: bool = False,
    apply_trim_gain: bool = True,
    configured_pan_law_db: float = 0.0,
    track_sample_rates: tuple[int, ...] = (),
) -> ReaperTemplateAudit:
    """Audit a REAPER ``.rpp`` template file against session track rates and settings."""
    if is_blank_project:
        cfg_pan = round(float(configured_pan_law_db), 2)
        return ReaperTemplateAudit(
            template_path="",
            is_valid=True,
            is_blank_project=True,
            template_samplerate=track_sample_rates[0] if track_sample_rates else 48000,
            template_pan_law_db=cfg_pan,
            template_pan_law=ReaperPanLaw(cfg_pan, False, f"{cfg_pan:.1f} dB"),
        )
    raw_path = (template_path or "").strip()
    if not raw_path:
        return ReaperTemplateAudit("", False, errors=("No REAPER .rpp template path configured.",))
    path = Path(raw_path)
    if not path.is_file():
        return ReaperTemplateAudit(raw_path, False, errors=(f"REAPER template not found: {raw_path}",))
    if path.suffix.lower() != ".rpp":
        return ReaperTemplateAudit(
            raw_path, False, errors=(f"Expected a .rpp REAPER project file, got: {os.path.basename(raw_path)}",),
        )
    try:
        snap = _load_reaper_template_snapshot(path)
    except (OSError, ValueError) as exc:
        return ReaperTemplateAudit(raw_path, False, errors=(f"Invalid REAPER .rpp template: {exc}",))

    warnings = _collect_audit_warnings(
        tpl_sr=snap.tpl_sr,
        tpl_pan_law=snap.tpl_pan_law,
        configured_pan_law_db=configured_pan_law_db,
        track_sample_rates=track_sample_rates,
        trim_plugin=trim_plugin,
        insert_track_trim=insert_track_trim,
        apply_trim_gain=apply_trim_gain,
        donor_keys=snap.donor_keys,
    )
    return ReaperTemplateAudit(
        template_path=raw_path,
        is_valid=True,
        warnings=tuple(warnings),
        template_samplerate=snap.tpl_sr,
        template_pan_law_db=snap.tpl_pan_law.depth_db if snap.tpl_pan_law is not None else None,
        template_pan_law=snap.tpl_pan_law,
        track_count=snap.track_count,
        folder_count=snap.folder_count,
        vst3_donors=tuple(sorted(snap.donor_keys)),
    )
