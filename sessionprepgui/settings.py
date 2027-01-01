"""Persistent GUI configuration (sessionprep.config.json).

On first launch the file is created in the OS-specific user preferences
directory with all built-in defaults.  On subsequent launches it is validated,
loaded, and merged with the current defaults so that newly added keys always
receive a value.

The config file uses a four-section JSON format::

    {
        "app":            { ... },          # application-level settings
        "colors":         [ ... ],          # global color palette
        "config_presets":  { "Default": {...}, ... },
        "group_presets":   { "Default": [...], ... },
    }

Locations:
    Windows : %APPDATA%\\sessionprep\\sessionprep.config.json
    macOS   : ~/Library/Application Support/sessionprep/sessionprep.config.json
    Linux   : $XDG_CONFIG_HOME/sessionprep/sessionprep.config.json
              (defaults to ~/.config/sessionprep/sessionprep.config.json)
"""

from __future__ import annotations

import copy
import json
import logging
import os
from typing import Any

from sessionpreplib.audio_utils import (
    DEFAULT_FREQ_SCALE,
    DEFAULT_MONITOR_PAN_LAW,
    VALID_FREQ_SCALES,
    default_group_strip_silence,
    format_monitor_pan_law_choice,
)
from sessionpreplib.config import (
    PRESENTATION_PARAMS,
    build_structured_defaults,
    get_app_dir,
    migrate_legacy_config,
    validate_structured_config,
)
from sessionpreplib.raw_sum import VALID_RAW_SUM_FORMATS, VALID_RAW_SUM_PAN_LAW_MODES
from .theme import PT_DEFAULT_COLORS

log = logging.getLogger(__name__)

CONFIG_FILENAME = "sessionprep.config.json"
DEFAULT_SCALE_FACTOR = 1.15
SCALE_FACTOR_DEFAULT_VERSION = 2

# ---------------------------------------------------------------------------
# Presentation defaults  (config-preset-scoped)
# ---------------------------------------------------------------------------

_PRESENTATION_DEFAULTS: dict[str, Any] = {p.key: p.default for p in PRESENTATION_PARAMS}

# ---------------------------------------------------------------------------
# Application defaults  (global, never per-session)
# ---------------------------------------------------------------------------

_APP_DEFAULTS: dict[str, Any] = {
    "scale_factor": DEFAULT_SCALE_FACTOR,
    "_scale_factor_default_version": SCALE_FACTOR_DEFAULT_VERSION,
    "report_verbosity": "normal",
    "phase1_output_folder": "sp_01_tracklayout",
    "phase2_output_folder": "sp_02_prepared",
    "peak_cache_folder": "sp_peaks",
    "spectrogram_colormap": "magma",
    "spectrogram_freq_scale": DEFAULT_FREQ_SCALE,
    "default_project_dir": "",
    "invert_scroll": "default",
    "monitor_pan_law_db": DEFAULT_MONITOR_PAN_LAW,
    "export_reference_sum_on_create": False,
    "reference_sum_format": "float32",
    "reference_sum_pan_law": "match_daw",
    "export_sum_last_format": "float32",
    "export_sum_last_pan_law": "match_daw",
    "setting_help_detached": False,
    "setting_help_geometry": None,
    "detector_help_detached": False,
    "detector_help_geometry": None,
    "active_config_preset": "Default",
    "active_group_preset": "Default",
    "active_protools_track_height_preset": "Default",
    "protools_track_height_presets": {
        "Default": {
            "scope": "all",
            "mode": "track_type",
            "all_height": "THeight_Small",
            "heights": {
                "TT_Audio": "THeight_Small",
                "TT_Aux": "THeight_Small",
                "TT_Instrument": "THeight_Small",
                "TT_Midi": "THeight_Small",
                "TT_Master": "THeight_Medium",
                "TT_Vca": "THeight_Medium",
                "TT_BasicFolder": "THeight_Medium",
                "TT_RoutingFolder": "THeight_Medium",
                "TT_Video": "THeight_Mini",
                "TT_Tempo": "THeight_Mini",
                "TT_Markers": "THeight_Mini",
                "TT_Meter": "THeight_Mini",
                "TT_KeySignature": "THeight_Mini",
                "TT_ChordSymbols": "THeight_Mini",
                "TT_CompLane": "THeight_Mini",
            },
        },
    },
}

# ---------------------------------------------------------------------------
# Default group presets
# ---------------------------------------------------------------------------

_DEFAULT_GROUPS: list[dict[str, Any]] = [
    # Drums
    {
        "name": "Kick",
        "color": "Guardsman Red",
        "gain_linked": True,
        "daw_target": "Kick",
        "match_method": "contains",
        "match_pattern": "kick,kik,kck,bd",
    },
    {
        "name": "Snare",
        "color": "Dodger Blue Light",
        "gain_linked": True,
        "daw_target": "Snare",
        "match_method": "contains",
        "match_pattern": "snare,snr",
    },
    {
        "name": "Toms",
        "color": "Tia Maria",
        "gain_linked": True,
        "daw_target": "Toms",
        "match_method": "contains",
        "match_pattern": "tom,floor tom",
    },
    {
        "name": "OH",
        "color": "Java",
        "gain_linked": True,
        "daw_target": "OH",
        "match_method": "contains",
        "match_pattern": "oh,overhead,hh,hihat,hi-hat,hi hat,cymbal",
    },
    {
        "name": "Room",
        "color": "Purple",
        "gain_linked": False,
        "daw_target": "Room",
        "match_method": "contains",
        "match_pattern": "room,rm,ambient",
    },
    {
        "name": "Perc",
        "color": "Corn Harvest",
        "gain_linked": False,
        "daw_target": "Perc",
        "match_method": "contains",
        "match_pattern": "perc,shaker,tamb,conga,bongo",
    },
    {
        "name": "Loops",
        "color": "Cafe Royale",
        "gain_linked": False,
        "daw_target": "Loops",
        "match_method": "contains",
        "match_pattern": "loop",
    },
    # Bass
    {
        "name": "Bass",
        "color": "Christi",
        "gain_linked": False,
        "daw_target": "Bass",
        "match_method": "contains",
        "match_pattern": "bass,bas",
    },
    # Guitars
    {
        "name": "E.Gtr",
        "color": "Pizza",
        "gain_linked": False,
        "daw_target": "E.Gtr",
        "match_method": "contains",
        "match_pattern": "e.gtr,egtr,elecgtr,elec gtr,electric guitar,dist gtr",
    },
    {
        "name": "A.Gtr",
        "color": "Lima",
        "gain_linked": False,
        "daw_target": "A.Gtr",
        "match_method": "contains",
        "match_pattern": "a.gtr,agtr,acoustic gtr,ac gtr,acoustic guitar,nylon",
    },
    # Keys & Synths
    {
        "name": "Keys",
        "color": "Malachite",
        "gain_linked": False,
        "daw_target": "Keys",
        "match_method": "contains",
        "match_pattern": "keys,piano,pno,organ,rhodes,wurli",
    },
    {
        "name": "Synths",
        "color": "Electric Violet Light",
        "gain_linked": False,
        "daw_target": "Synths",
        "match_method": "contains",
        "match_pattern": "synth,moog",
    },
    {
        "name": "Leads",
        "color": "Electric Violet Dark",
        "gain_linked": False,
        "daw_target": "Leads",
        "match_method": "contains",
        "match_pattern": "lead",
    },
    # Strings & Pads
    {
        "name": "Strings",
        "color": "Eastern Blue",
        "gain_linked": False,
        "daw_target": "Strings",
        "match_method": "contains",
        "match_pattern": "string,violin,viola,cello,fiddle",
    },
    {
        "name": "Pads",
        "color": "Flirt",
        "gain_linked": False,
        "daw_target": "Pads",
        "match_method": "contains",
        "match_pattern": "pad",
    },
    {
        "name": "Brass",
        "color": "Milano Red",
        "gain_linked": False,
        "daw_target": "Brass",
        "match_method": "contains",
        "match_pattern": "brass,trumpet,trombone,sax,horn",
    },
    # Vocals
    {
        "name": "VOX",
        "color": "Dodger Blue",
        "gain_linked": False,
        "daw_target": "VOX",
        "match_method": "contains",
        "match_pattern": "vox,vocal,lead voc,main voc,voice,leadvox",
    },
    {
        "name": "BGs",
        "color": "Matisse",
        "gain_linked": False,
        "daw_target": "BGs",
        "match_method": "contains",
        "match_pattern": "bg vox,backingvox,bgv,backing,harmony,choir,bg,backingvox",
    },
    # Effects
    {
        "name": "FX",
        "color": "Lipstick",
        "gain_linked": False,
        "daw_target": "FX",
        "match_method": "contains",
        "match_pattern": "fx,sfx,effect",
    },
]
for _grp in _DEFAULT_GROUPS:
    _grp["strip_silence"] = default_group_strip_silence(str(_grp["name"]), is_new_group=False)


def normalize_group_entries(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Backfill missing ``strip_silence`` flags on legacy group entries conservatively."""
    normalized: list[dict[str, Any]] = []
    for raw in entries:
        if not isinstance(raw, dict):
            continue
        item = copy.deepcopy(raw)
        if "strip_silence" not in item:
            item["strip_silence"] = default_group_strip_silence(
                str(item.get("name", "")), is_new_group=False
            )
        else:
            item["strip_silence"] = bool(item["strip_silence"])
        normalized.append(item)
    return normalized


def _build_default_config_preset() -> dict[str, Any]:
    """Build the "Default" config preset from lib defaults + presentation."""
    preset = build_structured_defaults()
    preset["presentation"] = copy.deepcopy(_PRESENTATION_DEFAULTS)
    return preset


def build_defaults() -> dict[str, Any]:
    """Build the full default config with four top-level sections."""
    return {
        "app": copy.deepcopy(_APP_DEFAULTS),
        "colors": copy.deepcopy(PT_DEFAULT_COLORS),
        "config_presets": {
            "Default": _build_default_config_preset(),
        },
        "group_presets": {
            "Default": copy.deepcopy(_DEFAULT_GROUPS),
        },
    }


def resolve_config_preset(
    config: dict[str, Any],
    preset_name: str,
) -> dict[str, Any]:
    """Resolve a config preset by name into a structured dict.

    Returns a dict with keys ``analysis``, ``detectors``, ``processors``,
    ``daw_processors`` — the same shape that
    :func:`~sessionpreplib.config.flatten_structured_config` expects.
    Falls back to "Default", then built-in defaults.
    """
    presets = config.get("config_presets", {})
    preset = presets.get(preset_name)
    if preset is None:
        preset = presets.get("Default")
    if preset is None:
        preset = _build_default_config_preset()
    return copy.deepcopy(preset)


# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------


def config_path() -> str:
    """Return the full path to the GUI config file."""
    return os.path.join(get_app_dir(), CONFIG_FILENAME)


def normalize_scale_factor(value: Any) -> float:
    """Return a valid app scale factor, falling back to the default."""
    try:
        scale = float(value)
    except (TypeError, ValueError):
        return DEFAULT_SCALE_FACTOR
    return scale


def startup_scale_factor_from_raw_config(raw: dict[str, Any]) -> float:
    """Resolve scale factor from raw JSON before QApplication is created."""
    if not isinstance(raw, dict):
        return DEFAULT_SCALE_FACTOR
    app = raw.get("app")
    if not isinstance(app, dict):
        return DEFAULT_SCALE_FACTOR
    if _needs_scale_default_migration(app):
        return DEFAULT_SCALE_FACTOR
    return normalize_scale_factor(app.get("scale_factor"))


# ---------------------------------------------------------------------------
# Load / Save
# ---------------------------------------------------------------------------


def load_config() -> dict[str, Any]:
    """Load the four-section GUI config, creating it with defaults if needed.

    Returns a config dict with keys ``app``, ``colors``,
    ``config_presets``, ``group_presets``.

    If the file is corrupt or fails validation it is backed up as
    ``*.bak`` and recreated from defaults.
    """
    path = config_path()
    defaults = build_defaults()

    if not os.path.isfile(path):
        log.info("Config file not found — creating %s", path)
        save_config(defaults)
        return copy.deepcopy(defaults)

    # -- Read --
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError) as exc:
        log.warning("Cannot read config (%s) — recreating from defaults", exc)
        _backup_corrupt(path)
        save_config(defaults)
        return copy.deepcopy(defaults)

    if not isinstance(data, dict):
        log.warning(
            "Config root is %s, expected object — recreating", type(data).__name__
        )
        _backup_corrupt(path)
        save_config(defaults)
        return copy.deepcopy(defaults)

    # -- Migrate old flat config if needed --
    if "gui" in data or ("analysis" in data and "config_presets" not in data):
        data = _migrate_legacy_config(data)

    # -- Migrate old output_folder → phase2_output_folder --
    app_data = data.get("app", {})
    if "output_folder" in app_data and "phase2_output_folder" not in app_data:
        app_data["phase2_output_folder"] = app_data.pop("output_folder")
    if isinstance(app_data, dict):
        _migrate_scale_default(app_data)

    # -- Merge: defaults ← file overrides --
    merged = _merge_structured(defaults, data)

    # -- Validate each config preset --
    valid = True
    for name, preset in merged.get("config_presets", {}).items():
        errors = validate_structured_config(preset)
        if errors:
            msgs = "; ".join(e.message for e in errors)
            log.warning(
                "Config preset %r validation failed (%s) — resetting", name, msgs
            )
            valid = False
            break

    if not valid:
        _backup_corrupt(path)
        # Keep app settings and colors, reset presets to defaults
        defaults["app"] = copy.deepcopy(merged.get("app", _APP_DEFAULTS))
        defaults["colors"] = copy.deepcopy(merged.get("colors", PT_DEFAULT_COLORS))
        save_config(defaults)
        return copy.deepcopy(defaults)

    # Persist if merge introduced new keys (e.g. new defaults)
    if merged != data:
        save_config(merged)

    return merged


def save_config(config: dict[str, Any]) -> str:
    """Save a structured config to the user preferences file.

    Returns the path written.
    """
    path = config_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=4, ensure_ascii=False)
        f.write("\n")

    log.info("Config saved to %s", path)
    return path


_HELP_APP_KEYS = frozenset({
    "setting_help_detached",
    "setting_help_geometry",
    "detector_help_detached",
    "detector_help_geometry",
})


def sanitize_window_rect(raw: Any) -> list[int] | None:
    """Validate a persisted ``[x, y, w, h]`` window geometry list, returning ``None`` if malformed."""
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        return None
    out: list[int] = []
    for item in raw:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            return None
        fval = float(item)
        if fval != fval or abs(fval) > 100_000:  # NaN / Inf / absurd guard
            return None
        out.append(int(round(fval)))
    if out[2] <= 0 or out[3] <= 0:
        return None
    return out


def update_app_ui_preferences(updates: dict[str, Any]) -> None:
    """Orthogonally persist UI-only ``app`` keys (e.g. Help detach/geometry) to disk.

    Never overwrites unrelated unsaved Preferences edits or creates corrupt files.
    """
    filtered: dict[str, Any] = {}
    for k, v in updates.items():
        if k not in _HELP_APP_KEYS:
            continue
        if k.endswith("_detached"):
            filtered[k] = bool(v)
        else:
            filtered[k] = sanitize_window_rect(v)
    if not filtered:
        return
    path = config_path()
    try:
        data: dict[str, Any]
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as f:
                loaded = json.load(f)
            data = loaded if isinstance(loaded, dict) else build_defaults()
        else:
            data = build_defaults()
        app_section = data.setdefault("app", {})
        if not isinstance(app_section, dict):
            app_section = {}
            data["app"] = app_section
        if all(app_section.get(k) == v for k, v in filtered.items()):
            return
        app_section.update(filtered)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp_path = f"{path}.tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4, ensure_ascii=False)
            f.write("\n")
        os.replace(tmp_path, path)
    except (OSError, ValueError) as exc:
        log.warning("Could not persist Help UI preferences: %s", exc)


_EXPORT_SUM_PREF_KEYS: frozenset[str] = frozenset({
    "export_sum_last_format",
    "export_sum_last_pan_law",
})


def persist_export_sum_prefs(updates: dict[str, Any]) -> None:
    """Atomically persist last-used Export Unaltered Sum dialog preferences in ``app``."""
    filtered: dict[str, Any] = {}
    for k, v in updates.items():
        if k not in _EXPORT_SUM_PREF_KEYS:
            continue
        if k == "export_sum_last_format" and v in VALID_RAW_SUM_FORMATS:
            filtered[k] = str(v)
        elif k == "export_sum_last_pan_law" and str(v) in VALID_RAW_SUM_PAN_LAW_MODES:
            filtered[k] = str(v)
    if not filtered:
        return
    path = config_path()
    try:
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as f:
                loaded = json.load(f)
            data = loaded if isinstance(loaded, dict) else build_defaults()
        else:
            data = build_defaults()
        app_section = data.setdefault("app", {})
        if not isinstance(app_section, dict):
            app_section = {}
            data["app"] = app_section
        if all(app_section.get(k) == v for k, v in filtered.items()):
            return
        app_section.update(filtered)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp_path = f"{path}.tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4, ensure_ascii=False)
            f.write("\n")
        os.replace(tmp_path, path)
    except (OSError, ValueError) as exc:
        log.warning("Could not persist Export Sum preferences: %s", exc)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _merge_structured(
    defaults: dict[str, Any],
    overrides: dict[str, Any],
) -> dict[str, Any]:
    """Deep-merge *overrides* into *defaults* for the four-section config.

    Sections:
    - ``app``: flat dict, known keys only
    - ``colors``: replaced wholesale if present
    - ``config_presets``: per-preset, per-section merge (same as old pipeline sections)
    - ``group_presets``: replaced wholesale per preset
    """
    merged = copy.deepcopy(defaults)

    # -- app: merge known keys only --
    if "app" in overrides and isinstance(overrides["app"], dict):
        app_defaults = merged.get("app", {})
        for k, v in overrides["app"].items():
            if k in app_defaults:
                app_defaults[k] = v
        app_defaults["monitor_pan_law_db"] = format_monitor_pan_law_choice(
            app_defaults.get("monitor_pan_law_db", DEFAULT_MONITOR_PAN_LAW)
        )
        if app_defaults.get("spectrogram_freq_scale") not in VALID_FREQ_SCALES:
            app_defaults["spectrogram_freq_scale"] = DEFAULT_FREQ_SCALE
        for det_key in ("setting_help_detached", "detector_help_detached", "export_reference_sum_on_create"):
            app_defaults[det_key] = bool(app_defaults.get(det_key, False))
        for fmt_key in ("reference_sum_format", "export_sum_last_format"):
            if app_defaults.get(fmt_key) not in VALID_RAW_SUM_FORMATS:
                app_defaults[fmt_key] = "float32"
        for pan_key in ("reference_sum_pan_law", "export_sum_last_pan_law"):
            if str(app_defaults.get(pan_key)) not in VALID_RAW_SUM_PAN_LAW_MODES:
                app_defaults[pan_key] = "match_daw"
        for geom_key in ("setting_help_geometry", "detector_help_geometry"):
            app_defaults[geom_key] = sanitize_window_rect(app_defaults.get(geom_key))

    # -- colors: replace wholesale --
    if "colors" in overrides and isinstance(overrides["colors"], list):
        merged["colors"] = copy.deepcopy(overrides["colors"])

    # -- config_presets: deep merge per preset --
    if "config_presets" in overrides and isinstance(overrides["config_presets"], dict):
        default_presets = merged.get("config_presets", {})
        for preset_name, preset_data in overrides["config_presets"].items():
            if not isinstance(preset_data, dict):
                continue
            migrated_preset, _ = migrate_legacy_config(preset_data)
            if preset_name not in default_presets:
                # User-created preset — backfill any newly added default keys while preserving user values
                base = _build_default_config_preset()
                _merge_config_preset(base, migrated_preset)
                default_presets[preset_name] = base
                continue
            # Merge into default preset structure
            dp = default_presets[preset_name]
            _merge_config_preset(dp, migrated_preset)

    # -- group_presets: replace wholesale per preset, backfilling missing strip_silence --
    if "group_presets" in overrides and isinstance(overrides["group_presets"], dict):
        merged["group_presets"] = {
            pname: normalize_group_entries(plist)
            for pname, plist in overrides["group_presets"].items()
            if isinstance(plist, list)
        }

    return merged


def _needs_scale_default_migration(app_data: dict[str, Any]) -> bool:
    version = app_data.get("_scale_factor_default_version")
    if version == SCALE_FACTOR_DEFAULT_VERSION:
        return False
    try:
        scale = float(app_data.get("scale_factor", 1.0))
    except (TypeError, ValueError):
        scale = 1.0
    return scale == 1.0


def _migrate_scale_default(app_data: dict[str, Any]) -> None:
    if _needs_scale_default_migration(app_data):
        app_data["scale_factor"] = DEFAULT_SCALE_FACTOR
    else:
        app_data["scale_factor"] = normalize_scale_factor(
            app_data.get("scale_factor")
        )
    app_data["_scale_factor_default_version"] = SCALE_FACTOR_DEFAULT_VERSION


def _merge_config_preset(
    target: dict[str, Any],
    source: dict[str, Any],
) -> None:
    """Merge *source* config preset values into *target* in place.

    Handles analysis (flat), detectors/processors/daw_processors
    (two-level), and presentation (flat).
    """
    # analysis — flat merge of known keys
    if "analysis" in source and isinstance(source["analysis"], dict):
        t_analysis = target.get("analysis", {})
        for k, v in source["analysis"].items():
            if k in t_analysis:
                t_analysis[k] = v

    # detectors, processors, daw_processors — two-level merge
    for section in ("detectors", "processors", "daw_processors"):
        if section in source and isinstance(source[section], dict):
            t_section = target.get(section, {})
            for comp_id, comp_vals in source[section].items():
                if comp_id in t_section and isinstance(comp_vals, dict):
                    for k, v in comp_vals.items():
                        if k in t_section[comp_id]:
                            t_section[comp_id][k] = v
                elif isinstance(comp_vals, dict):
                    # Unknown component — keep it (user plugin)
                    t_section[comp_id] = copy.deepcopy(comp_vals)

    # presentation — flat merge
    if "presentation" in source and isinstance(source["presentation"], dict):
        t_pres = target.setdefault("presentation", {})
        for k, v in source["presentation"].items():
            t_pres[k] = v


def _migrate_legacy_config(data: dict[str, Any]) -> dict[str, Any]:
    """Convert an old flat-format config to the new four-section structure.

    Old format had top-level ``gui``, ``analysis``, ``detectors``,
    ``processors``, ``daw_processors`` keys.  The ``gui`` section contained
    app settings, colors, group presets, and presentation params mixed together.
    """
    log.info("Migrating legacy config to four-section format")
    gui = data.get("gui", {})

    # -- app settings --
    app: dict[str, Any] = {}
    for key in _APP_DEFAULTS:
        if key in gui:
            app[key] = gui[key]
    # Migrate active_group_preset from gui
    if "active_group_preset" in gui:
        app["active_group_preset"] = gui["active_group_preset"]

    # -- colors --
    colors = gui.get("colors", [])

    # -- group presets --
    group_presets = gui.get("group_presets", {})

    # -- config preset: build "Default" from old top-level sections --
    preset: dict[str, Any] = {}
    if "analysis" in data and isinstance(data["analysis"], dict):
        preset["analysis"] = data["analysis"]
    if "detectors" in data and isinstance(data["detectors"], dict):
        preset["detectors"] = data["detectors"]
    if "processors" in data and isinstance(data["processors"], dict):
        preset["processors"] = data["processors"]
    if "daw_processors" in data and isinstance(data["daw_processors"], dict):
        preset["daw_processors"] = data["daw_processors"]

    # Migrate presentation params from gui into preset
    pres: dict[str, Any] = {}
    for key in _PRESENTATION_DEFAULTS:
        if key in gui:
            pres[key] = gui[key]
    if pres:
        preset["presentation"] = pres

    result: dict[str, Any] = {}
    if app:
        result["app"] = app
    if colors:
        result["colors"] = colors
    result["config_presets"] = {"Default": preset} if preset else {}
    if group_presets:
        result["group_presets"] = group_presets

    return result


def _backup_corrupt(path: str) -> None:
    """Rename a corrupt config file to ``*.bak`` (best-effort)."""
    backup = path + ".bak"
    try:
        if os.path.isfile(backup):
            os.remove(backup)
        os.rename(path, backup)
        log.info("Backed up corrupt config to %s", backup)
    except OSError:
        pass
