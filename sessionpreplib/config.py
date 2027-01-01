from __future__ import annotations

import json
import math
import os
import re
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from .audio_utils import legacy_patterns_to_regex, migrate_legacy_override as migrate_legacy_override
from .fader_taper import (
    HEADROOM_MODE_AUTO_BALANCED as HEADROOM_MODE_AUTO_BALANCED,
    HEADROOM_MODE_AUTO_EXTRA_ROOM as HEADROOM_MODE_AUTO_EXTRA_ROOM,
    HEADROOM_MODE_AUTO_MAX_RES as HEADROOM_MODE_AUTO_MAX_RES,
    HEADROOM_MODE_CUSTOM as HEADROOM_MODE_CUSTOM,
    VALID_HEADROOM_MODES as VALID_HEADROOM_MODES,
)
from .models import (
    GAIN_STAGING_OFF,
    GAIN_STAGING_PRESERVE_MIX,
    GAIN_STAGING_UNITY,
    ConfigError as ConfigError,
    ParamSpec,
)
from .paths import (
    DEFAULT_STEREO_WINDOW_MS as DEFAULT_STEREO_WINDOW_MS,
    get_app_dir as get_app_dir,
)

PRESET_SCHEMA_VERSION = "1.0"

FADER_REBALANCE_P100 = "p100"
FADER_REBALANCE_P95 = "p95"
FADER_REBALANCE_P90 = "p90"
VALID_FADER_REBALANCE_MODES: tuple[str, ...] = (
    FADER_REBALANCE_P100,
    FADER_REBALANCE_P95,
    FADER_REBALANCE_P90,
)
REBALANCE_ONLY_CONFIG_PATHS: frozenset[str] = frozenset({
    "analysis.fader_headroom_mode",
    "analysis.fader_headroom_db",
    "analysis.fader_post_headroom_enabled",
    "analysis.fader_post_max_peak_db",
    "analysis.fader_rebalance_mode",
    "analysis.fader_outlier_headroom_db",
    "analysis.fader_rebalance_outlier_relax",
    "analysis.fader_strict_bus_relaxation",
})

# Keys that are internal/CLI-only and should not be saved in presets
_INTERNAL_KEYS = {
    "execute",
    "overwrite",
    "output_folder",
    "backup",
    "report",
    "json",
    "_source_dir",
}


@dataclass
class ConfigFieldError:
    """A single validation error for one configuration field.

    Attributes:
        key:     The config key that failed validation.
        value:   The offending value.
        message: Human-readable explanation of what is wrong.
    """

    key: str
    value: Any
    message: str


@dataclass(frozen=True)
class ConfigChangeImpact:
    """Lifecycle impact of changing one structured config preset."""

    phase1_keys: frozenset[str] = frozenset()
    phase2_keys: frozenset[str] = frozenset()
    presentation_keys: frozenset[str] = frozenset()
    daw_keys: frozenset[str] = frozenset()
    repair_keys: frozenset[str] = frozenset()

    @property
    def changed(self) -> bool:
        return bool(
            self.phase1_keys
            or self.phase2_keys
            or self.presentation_keys
            or self.daw_keys
            or self.repair_keys
        )

    @property
    def requires_phase1(self) -> bool:
        return bool(self.phase1_keys)

    @property
    def requires_phase2(self) -> bool:
        return bool(self.phase2_keys - REBALANCE_ONLY_CONFIG_PATHS)

    @property
    def rebalance_keys(self) -> frozenset[str]:
        return self.phase2_keys & REBALANCE_ONLY_CONFIG_PATHS

    @property
    def has_rebalance_change(self) -> bool:
        return bool(self.rebalance_keys)

    @property
    def presentation_only(self) -> bool:
        return self.changed and not (
            self.phase1_keys or self.phase2_keys or self.daw_keys or self.repair_keys
        )

    @property
    def daw_only(self) -> bool:
        return self.changed and not (
            self.phase1_keys or self.phase2_keys or self.presentation_keys or self.repair_keys
        )


_DEFAULT_CONFIG_TEMPLATE: dict[str, Any] | None = None


def _build_default_config_template() -> dict[str, Any]:
    from .detectors import default_detectors
    from .processors import default_processors

    cfg: dict[str, Any] = {}
    for spec in (*ANALYSIS_PARAMS, *PRESENTATION_PARAMS, *REPAIR_PARAMS):
        cfg[spec.key] = deepcopy(spec.default)
    for component in (*default_detectors(), *default_processors()):
        for spec in component.config_params():
            cfg[spec.key] = deepcopy(spec.default)
    cfg.update({
        "group": [],
        "anchor": None,
        "execute": False,
        "overwrite": False,
        "output_folder": "processed",
        "backup": "_originals",
        "report": "sessionprep.txt",
        "json": "sessionprep.json",
    })
    return cfg


def default_config() -> dict[str, Any]:
    """Returns the built-in default configuration derived from ParamSpec definitions."""
    global _DEFAULT_CONFIG_TEMPLATE
    if _DEFAULT_CONFIG_TEMPLATE is None:
        _DEFAULT_CONFIG_TEMPLATE = _build_default_config_template()
    return {
        k: (deepcopy(v) if isinstance(v, (dict, list)) else v)
        for k, v in _DEFAULT_CONFIG_TEMPLATE.items()
    }


def merge_configs(*configs: dict[str, Any]) -> dict[str, Any]:
    """Merge multiple config dicts left-to-right (later overrides earlier).

    List values (``group``) are concatenated.
    """
    _LIST_KEYS = {"group"}
    result: dict[str, Any] = {}
    for cfg in configs:
        for k, v in cfg.items():
            if (
                k in _LIST_KEYS
                and k in result
                and isinstance(result[k], list)
                and isinstance(v, list)
            ):
                result[k] = result[k] + v
            else:
                result[k] = v
    return result


_RETIRED_FLAT_KEYS = frozenset({
    "audio_classifier_enabled",
    "crest_threshold",
    "decay_lookahead_ms",
    "decay_db_threshold",
    "sparse_density_threshold",
    "force_sustained",
    "protools_gain_mode",
    "dawproject_gain_mode",
    "dawproject_insert_track_trim",
    "reaper_gain_mode",
    "reaper_insert_track_trim",
    "logic_gain_mode",
    "logic_insert_track_trim",
    "studiopro_gain_mode",
    "studiopro_insert_track_trim",
    "cubase_gain_mode",
    "cubase_insert_track_trim",
})

_DUAL_METHOD_DAWS: tuple[str, ...] = (
    "dawproject",
    "reaper",
    "logic",
    "studiopro",
    "cubase",
)

_LEGACY_GAIN_MODE_TO_TRACK_METHOD: dict[str, str] = {
    "trim_and_fader": "trim",
    "trim_unity": "trim",
    "clip_gain_and_fader": "clip_gain",
    "clip_gain_unity": "clip_gain",
    "item_gain_and_fader": "clip_gain",
    "item_gain_only": "clip_gain",
    "item_gain_unity": "clip_gain",
    "region_gain_and_fader": "clip_gain",
    "region_gain_only": "clip_gain",
    "region_gain_unity": "clip_gain",
    "event_gain_and_fader": "clip_gain",
    "event_gain_only": "clip_gain",
    "event_gain_unity": "clip_gain",
}

_VALID_TRACK_METHODS = frozenset({"clip_gain", "trim"})


def _migrate_daw_gain_bucket(
    bucket: dict[str, Any],
    daw_id: str,
    prefix: str,
    notices: list[str],
) -> None:
    """Convert legacy ``<daw>_gain_mode`` / ``<daw>_insert_track_trim`` keys in one dict."""
    legacy_mode_key = f"{daw_id}_gain_mode"
    method_key = f"{daw_id}_track_gain_method"
    if legacy_mode_key in bucket:
        raw_mode = bucket.pop(legacy_mode_key)
        mapped = _LEGACY_GAIN_MODE_TO_TRACK_METHOD.get(str(raw_mode or "").strip().lower())
        if mapped and bucket.get(method_key) not in _VALID_TRACK_METHODS:
            bucket[method_key] = mapped
            notices.append(f"Migrated legacy '{prefix}{legacy_mode_key}' to '{method_key}' = {mapped!r}.")
        else:
            notices.append(f"Removed retired key '{prefix}{legacy_mode_key}'.")
    legacy_trim_key = f"{daw_id}_insert_track_trim"
    if legacy_trim_key in bucket:
        bucket.pop(legacy_trim_key, None)
        notices.append(f"Removed retired key '{prefix}{legacy_trim_key}'.")


def _migrate_legacy_daw_gain_keys(cfg: dict[str, Any], notices: list[str]) -> None:
    """Migrate retired per-DAW gain-mode and track-trim keys without mutating session policy."""
    daw_procs = cfg.get("daw_processors")
    if isinstance(daw_procs, dict):
        pt_sec = daw_procs.get("protools")
        if isinstance(pt_sec, dict) and "protools_gain_mode" in pt_sec:
            pt_sec.pop("protools_gain_mode", None)
            notices.append("Removed retired key 'daw_processors.protools.protools_gain_mode'.")
        for daw_id in _DUAL_METHOD_DAWS:
            sec = daw_procs.get(daw_id)
            if isinstance(sec, dict):
                _migrate_daw_gain_bucket(sec, daw_id, f"daw_processors.{daw_id}.", notices)

    for daw_id in _DUAL_METHOD_DAWS:
        _migrate_daw_gain_bucket(cfg, daw_id, "", notices)


def migrate_legacy_overrides(raw_overrides: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Migrate retired dotted ``session_config_overrides`` keys without cross-DAW bleed."""
    cleaned: dict[str, Any] = {}
    notices: list[str] = []
    pending_methods: dict[str, str] = {}
    for path, val in raw_overrides.items():
        if not isinstance(path, str):
            continue
        if path.startswith("detectors.audio_classifier") or path in (
            "processors.bimodal_normalize.force_sustained",
            "force_sustained",
            "daw_processors.protools.protools_gain_mode",
            "protools_gain_mode",
        ):
            notices.append(f"Removed retired override '{path}'.")
            continue
        if path in ("processors.bimodal_normalize.force_transient", "force_transient"):
            pattern = legacy_patterns_to_regex(val)
            if pattern and not cleaned.get("processors.bimodal_normalize.force_peak"):
                cleaned["processors.bimodal_normalize.force_peak"] = pattern
            notices.append(f"Migrated legacy override '{path}' to 'processors.bimodal_normalize.force_peak'.")
            continue
        handled = False
        for daw_id in _DUAL_METHOD_DAWS:
            if path in (f"daw_processors.{daw_id}.{daw_id}_insert_track_trim", f"{daw_id}_insert_track_trim"):
                notices.append(f"Removed retired override '{path}'.")
                handled = True
                break
            if path in (f"daw_processors.{daw_id}.{daw_id}_gain_mode", f"{daw_id}_gain_mode"):
                mapped = _LEGACY_GAIN_MODE_TO_TRACK_METHOD.get(str(val or "").strip().lower())
                target = f"daw_processors.{daw_id}.{daw_id}_track_gain_method"
                if mapped:
                    pending_methods.setdefault(target, mapped)
                    notices.append(f"Migrated legacy override '{path}' to '{target}' = {mapped!r}.")
                else:
                    notices.append(f"Removed retired override '{path}'.")
                handled = True
                break
        if not handled:
            cleaned[path] = deepcopy(val)
    for target, method in pending_methods.items():
        if cleaned.get(target) not in _VALID_TRACK_METHODS:
            cleaned[target] = method
    return cleaned, notices


def migrate_legacy_config(raw: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Migrate retired classifier and per-DAW gain-mode keys in flat or structured config dicts."""
    cfg = deepcopy(raw)
    notices: list[str] = []

    if isinstance(cfg.get("detectors"), dict) and "audio_classifier" in cfg["detectors"]:
        cfg["detectors"].pop("audio_classifier", None)
        notices.append("Removed retired 'detectors.audio_classifier' configuration.")

    procs = cfg.get("processors")
    if isinstance(procs, dict) and isinstance(procs.get("bimodal_normalize"), dict):
        bn = procs["bimodal_normalize"]
        if "force_transient" in bn:
            pattern = legacy_patterns_to_regex(bn.pop("force_transient"))
            if pattern and not bn.get("force_peak"):
                bn["force_peak"] = pattern
            notices.append(f"Migrated legacy 'processors.bimodal_normalize.force_transient' to 'force_peak' = {pattern!r}.")
        for retired in ("force_sustained", "crest_threshold"):
            if retired in bn:
                bn.pop(retired, None)
                notices.append(f"Removed retired key 'processors.bimodal_normalize.{retired}'.")

    if "force_transient" in cfg:
        ft = cfg.pop("force_transient")
        pattern = legacy_patterns_to_regex(ft)
        if pattern:
            if isinstance(procs, dict):
                bn = procs.setdefault("bimodal_normalize", {})
                if isinstance(bn, dict) and not bn.get("force_peak"):
                    bn["force_peak"] = pattern
            elif not cfg.get("force_peak"):
                cfg["force_peak"] = pattern
            notices.append(f"Migrated legacy 'force_transient' to 'force_peak' = {pattern!r}.")

    _migrate_legacy_daw_gain_keys(cfg, notices)

    for key in sorted(_RETIRED_FLAT_KEYS):
        if key in cfg:
            cfg.pop(key, None)
            notices.append(f"Removed retired key '{key}'.")

    return cfg, notices


def load_preset(path: str) -> dict[str, Any]:
    """
    Load a JSON preset file. Returns a partial config dict (migrated if legacy).
    Raises ConfigError if the file cannot be read or parsed.
    """
    if not os.path.isfile(path):
        raise ConfigError(f"Preset file not found: {path}")
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError as e:
        raise ConfigError(f"Invalid JSON in preset file {path}: {e}") from e
    except OSError as e:
        raise ConfigError(f"Cannot read preset file {path}: {e}") from e

    if not isinstance(data, dict):
        raise ConfigError(
            f"Preset file must contain a JSON object, got {type(data).__name__}"
        )

    # Strip metadata keys — they are informational, not config
    preset = {
        k: v for k, v in data.items() if k not in ("schema_version", "_description")
    }
    migrated, _ = migrate_legacy_config(preset)
    return migrated


def save_preset(
    config: dict[str, Any], path: str, *, description: str | None = None
) -> None:
    """
    Save a config dict as a JSON preset file.
    Internal/CLI-only keys are excluded automatically.
    """
    preset: dict[str, Any] = {"schema_version": PRESET_SCHEMA_VERSION}
    if description:
        preset["_description"] = description

    defaults = default_config()
    for k, v in config.items():
        if k in _INTERNAL_KEYS:
            continue
        if k.startswith("_"):
            continue
        # Only save values that differ from defaults
        if k in defaults and defaults[k] == v:
            continue
        preset[k] = v

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(preset, f, indent=4, ensure_ascii=False)


# ---------------------------------------------------------------------------
# Shared parameter sections
# ---------------------------------------------------------------------------

ANALYSIS_PARAMS: list[ParamSpec] = [
    ParamSpec(
        key="window",
        type=int,
        default=400,
        min=1,
        label="RMS window size (ms)",
        description="Unweighted RMS analysis window length in milliseconds.",
    ),
    ParamSpec(
        key="stereo_mode",
        type=str,
        default="avg",
        choices=["avg", "sum"],
        label="Stereo RMS mode",
        description="How left/right channels are combined for RMS.",
    ),
    ParamSpec(
        key="rms_anchor",
        type=str,
        default="percentile",
        choices=["percentile", "max"],
        label="RMS anchor strategy",
        description=(
            "How to pick the representative RMS level from the distribution of "
            "momentary RMS windows. 'percentile' (default) takes the Nth "
            "percentile of gated windows — robust to outliers like breath pops "
            "or bleed spikes, tracks the chorus-level loudness that drives your "
            "insert processing. 'max' takes the single loudest window — useful "
            "for very short files (single hits) but fragile for longer material "
            "where one anomalous moment can skew the gain decision."
        ),
    ),
    ParamSpec(
        key="rms_percentile",
        type=(int, float),
        default=95.0,
        min=0.0,
        max=100.0,
        min_exclusive=True,
        max_exclusive=True,
        label="RMS percentile",
        description=(
            "Which percentile of the gated RMS window distribution to use as "
            "the anchor (only applies when anchor = percentile). P95 means "
            "95% of active windows are at or below the anchor — in practice, "
            "this represents 'what the loud sections typically sound like'. "
            "Lower values (e.g. 90) produce a lower anchor and more aggressive "
            "gain. Higher values approach the max window."
        ),
    ),
    ParamSpec(
        key="gate_relative_db",
        type=(int, float),
        default=40.0,
        min=0.0,
        label="Relative gate (dB)",
        description=(
            "RMS windows more than this many dB below the loudest window are "
            "excluded before computing the anchor and tail statistics. This is "
            "relative to the loudest window, not an absolute dBFS value. "
            "Critical for sparse tracks (FX hits, vocal doubles) where most "
            "windows are near-silent — without gating, the percentile anchor "
            "would be dominated by silence."
        ),
    ),
    ParamSpec(
        key="dbfs_convention",
        type=str,
        default="standard",
        choices=["standard", "aes17"],
        presentation_only=True,
        label="dBFS convention",
        description=(
            "Standard: 0 dBFS = full-scale digital. "
            "AES17: +3.01 dB offset applied to RMS readouts/targets only (sample peaks stay unshifted)."
        ),
    ),
    # -- Global processing defaults ------------------------------------------
    ParamSpec(
        key="default_gain_staging_mode",
        type=str,
        default=GAIN_STAGING_PRESERVE_MIX,
        choices=[
            GAIN_STAGING_PRESERVE_MIX,
            GAIN_STAGING_UNITY,
            GAIN_STAGING_OFF,
        ],
        choice_labels={
            GAIN_STAGING_PRESERVE_MIX: "Preserve Mix (Inverse Faders)",
            GAIN_STAGING_UNITY: "Unity (0.0 dB Faders)",
            GAIN_STAGING_OFF: "Off (0.0 dB Pre-Insert & Faders)",
        },
        presentation_only=True,
        label="Default Gain Staging",
        description=(
            "Initial session gain staging policy applied when opening a new folder with this "
            "preset. Can be changed per project in Phase 1 or Phase 2 Session Config."
        ),
    ),
    ParamSpec(
        key="fader_headroom_mode",
        type=str,
        default=HEADROOM_MODE_AUTO_BALANCED,
        choices=list(VALID_HEADROOM_MODES),
        choice_labels={
            HEADROOM_MODE_AUTO_BALANCED: "Balanced \u2014 60% Reserve",
            HEADROOM_MODE_AUTO_EXTRA_ROOM: "Extra Room \u2014 70% Reserve",
            HEADROOM_MODE_AUTO_MAX_RES: "Max Resolution \u2014 50% Reserve",
            HEADROOM_MODE_CUSTOM: "Custom (dB)",
        },
        label="Ride-Room Profile",
        description=(
            "Sets how much positive fader travel above 0 dB is reserved for rides "
            "on each DAW ceiling. Balanced reserves 60% (+2.4 dB on +6 dB DAWs, "
            "+4.0 dB on +10 dB DAWs, +4.8 dB on +12 dB DAWs; capped at +6.0 dB). "
            "Choose Custom (dB) to use a literal Custom headroom (dB) reserve."
        ),
    ),
    ParamSpec(
        key="fader_headroom_db",
        type=(int, float),
        default=8.0,
        min=0.0,
        label="Custom headroom (dB)",
        description=(
            "Literal positive fader headroom reserve (dB) used when Ride-Room Profile "
            "is set to Custom (dB). Setting Custom to 0.0 dB disables automatic cut "
            "repositioning and relaxation while keeping terminal dry-output safety."
        ),
    ),
    ParamSpec(
        key="fader_post_headroom_enabled",
        type=bool,
        default=True,
        label="Shift faders for post-fader headroom",
        description=(
            "Shifts each non-terminal fader bank symmetrically downward by the minimum "
            "amount needed so no active post-fader channel or bus peak (including P95/P90 "
            "outliers) exceeds Max post-fader peak (dBFS), while keeping pre-insert levels "
            "and 0.00 dB dry mix balance unchanged."
        ),
    ),
    ParamSpec(
        key="fader_post_max_peak_db",
        type=(int, float),
        default=-1.0,
        min=-24.0,
        max=0.0,
        label="Max post-fader peak (dBFS)",
        description=(
            "Maximum allowed post-fader sample peak (dBFS) across active tracks and "
            "intermediate buses when 'Shift faders for post-fader headroom' is enabled "
            "(default -1.0 dBFS). Does not alter Pre-Fader Targets (To Inserts)."
        ),
    ),
    ParamSpec(
        key="fader_rebalance_mode",
        type=str,
        default=FADER_REBALANCE_P95,
        choices=list(VALID_FADER_REBALANCE_MODES),
        choice_labels={
            FADER_REBALANCE_P100: "P100 \u2014 Strict (All Tracks)",
            FADER_REBALANCE_P95: "P95 \u2014 Robust (Ignore Top 5% Outliers)",
            FADER_REBALANCE_P90: "P90 \u2014 Aggressive (Ignore Top 10% Outliers)",
        },
        label="Fader rebalance mode",
        description=(
            "Controls how Preserve Mix ignores hot outlier tracks when shifting "
            "inverse faders (gain-linked groups and split-stereo L/R pairs count as "
            "one track). P95 activates at 8 or more tracks so one loud outlier "
            "cannot drag the rest of your mix faders down."
        ),
    ),
    ParamSpec(
        key="fader_outlier_headroom_db",
        type=(int, float),
        default=2.0,
        min=0.0,
        label="Outlier fader headroom (dB)",
        description=(
            "Minimum upward fader room kept below your DAW's top fader limit for "
            "outlier tracks in P95/P90 mode (default 2.0 dB, and kept within 4.0 dB "
            "above normal tracks so faders stay in their usable upper range)."
        ),
    ),
    ParamSpec(
        key="fader_rebalance_outlier_relax",
        type=bool,
        default=True,
        label="Allow bounded peak relaxation for outliers",
        description=(
            "Slightly eases clip/trim peak attenuation on outlier tracks just enough "
            "to keep them under the outlier fader limit without dragging other faders "
            "down, while enforcing strict safety caps (at or below -2.0 dBFS sample "
            "peak, -1.0 dBTP true peak, within 3.0 dB of Target RMS, and safe folder "
            "bus headroom)."
        ),
    ),
    ParamSpec(
        key="fader_strict_bus_relaxation",
        type=bool,
        default=False,
        label="Strict bus protection (no bus peak relaxation)",
        description=(
            "Sets a 0.0 dB peak-relaxation budget on every summing bus (even mixed "
            "outlier buses) while keeping track-level bounded outlier relaxation "
            "available. Kept strictly separate from phase-sensitive path alignment."
        ),
    ),
]


# ---------------------------------------------------------------------------
# Presentation parameters  (config-preset-scoped, not analysis-affecting)
# ---------------------------------------------------------------------------

PRESENTATION_PARAMS: list[ParamSpec] = [
    ParamSpec(
        key="show_clean_detectors",
        type=bool,
        default=False,
        presentation_only=True,
        label="Show clean detector results",
        description=(
            "When enabled, detectors that found no issues (OK) are "
            "shown in the file detail view and summary. Disable to "
            "reduce clutter and focus on problems, warnings, and "
            "informational findings only."
        ),
    ),
]


# ---------------------------------------------------------------------------
# Validation  (ParamSpec-driven)
# ---------------------------------------------------------------------------


def _validate_numeric_range(
    spec: ParamSpec,
    value: int | float,
) -> ConfigFieldError | None:
    if isinstance(value, float) and not math.isfinite(value):
        return ConfigFieldError(spec.key, value, f"{spec.label} must be finite.")
    if spec.min is not None:
        if spec.min_exclusive and value <= spec.min:
            return ConfigFieldError(
                spec.key, value, f"{spec.label} must be greater than {spec.min}."
            )
        if not spec.min_exclusive and value < spec.min:
            return ConfigFieldError(
                spec.key, value, f"{spec.label} must be at least {spec.min}."
            )
    if spec.max is not None:
        if spec.max_exclusive and value >= spec.max:
            return ConfigFieldError(
                spec.key, value, f"{spec.label} must be less than {spec.max}."
            )
        if not spec.max_exclusive and value > spec.max:
            return ConfigFieldError(
                spec.key, value, f"{spec.label} must be at most {spec.max}."
            )
    return None


def _validate_single_param(
    spec: ParamSpec,
    value: Any,
) -> ConfigFieldError | None:
    if value is None:
        if spec.nullable:
            return None
        return ConfigFieldError(spec.key, value, f"{spec.label} must not be empty.")

    expected = spec.type
    if expected is not bool and isinstance(value, bool):
        return ConfigFieldError(
            spec.key,
            value,
            f"{spec.label} must be {_type_label(expected)}, got boolean.",
        )
    if not isinstance(value, expected):
        return ConfigFieldError(
            spec.key,
            value,
            f"{spec.label} must be {_type_label(expected)}, got {type(value).__name__}.",
        )

    if spec.choices is not None and value not in spec.choices:
        opts = ", ".join(repr(c) for c in spec.choices)
        return ConfigFieldError(spec.key, value, f"{spec.label} must be one of {opts}.")

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        err = _validate_numeric_range(spec, value)
        if err is not None:
            return err

    if spec.item_type is not None and isinstance(value, list):
        for i, item in enumerate(value):
            if not isinstance(item, spec.item_type):
                return ConfigFieldError(
                    spec.key,
                    value,
                    f"{spec.label}[{i}] must be {spec.item_type.__name__}, "
                    f"got {type(item).__name__}.",
                )
    return None


def validate_param_values(
    params: list[ParamSpec],
    values: dict[str, Any],
) -> list[ConfigFieldError]:
    """Validate *values* against a list of :class:`ParamSpec` definitions.

    Returns a (possibly empty) list of :class:`ConfigFieldError` objects.
    Only keys present in *values* are checked; missing keys are not errors
    (they will receive their default).
    """
    errors: list[ConfigFieldError] = []
    for spec in params:
        if spec.key not in values:
            continue
        err = _validate_single_param(spec, values[spec.key])
        if err is not None:
            errors.append(err)
    return errors


REPAIR_PARAMS = [
    ParamSpec("repair_auto_dc", bool, False, "DC removal",
              "Automatically select 2 Hz DC removal when a track has a persistent DC offset."),
    ParamSpec("repair_auto_low_cut", bool, False, "Subsonic filter",
              "Automatically select the low cut for sustained infrasonic energy after DC treatment."),
    ParamSpec("repair_auto_ultrasonic", bool, False, "Ultrasonic filter",
              "Automatically select filtering for sustained ultrasonic content on high-rate sources."),
    ParamSpec("repair_low_cut_hz", (int, float), 10.0, "Low-cut cutoff (Hz)",
              "Whole-track high-pass corner for subsonic filtering.", min=5, max=40),
]


def _all_param_specs() -> list[ParamSpec]:
    """Collect every :class:`ParamSpec` from analysis, detectors,
    and processors.  Used by the flat-config validators."""
    from .daw_processors.config_specs import default_daw_config_params
    from .detectors import default_detectors
    from .processors import default_processors

    specs = [*ANALYSIS_PARAMS, *REPAIR_PARAMS]
    for det in default_detectors():
        specs.extend(det.config_params())
    for proc in default_processors():
        specs.extend(proc.config_params())
    for dp_specs in default_daw_config_params().values():
        specs.extend(dp_specs)
    return specs


def _validate_normalization_invariants(
    values: dict[str, Any],
    *,
    prefix: str = "",
) -> list[ConfigFieldError]:
    """Check cross-field Peak-Capped RMS invariants (target_rms <= target_peak, valid regex)."""
    errors: list[ConfigFieldError] = []
    t_rms = values.get("target_rms")
    t_peak = values.get("target_peak")
    if (
        isinstance(t_rms, (int, float)) and not isinstance(t_rms, bool)
        and isinstance(t_peak, (int, float)) and not isinstance(t_peak, bool)
        and math.isfinite(float(t_rms)) and math.isfinite(float(t_peak))
        and float(t_rms) > float(t_peak)
    ):
        errors.append(
            ConfigFieldError(
                f"{prefix}target_rms",
                t_rms,
                f"Target RMS ({t_rms} dBFS) must not exceed Peak ceiling ({t_peak} dBFS).",
            )
        )
    pattern = values.get("force_peak")
    if isinstance(pattern, str) and pattern.strip():
        try:
            re.compile(pattern)
        except re.error as exc:
            errors.append(
                ConfigFieldError(
                    f"{prefix}force_peak",
                    pattern,
                    f"Force peak pattern is not a valid regular expression: {exc}.",
                )
            )
    return errors


def validate_config_fields(config: dict[str, Any]) -> list[ConfigFieldError]:
    """Validate a **flat** config dict against all known :class:`ParamSpec`
    definitions (analysis + every detector + every processor).

    Returns structured errors.  Never raises.
    """
    errors = validate_param_values(_all_param_specs(), config)
    errors.extend(_validate_normalization_invariants(config))
    return errors


def validate_config(config: dict[str, Any]) -> None:
    """Validate a flat config dict.

    Raises :class:`ConfigError` listing every invalid field.
    Backward-compatible wrapper around :func:`validate_config_fields`.
    """
    errors = validate_config_fields(config)
    if errors:
        lines = [e.message for e in errors]
        raise ConfigError(
            "Configuration has invalid values:\n  • " + "\n  • ".join(lines)
        )


# ---------------------------------------------------------------------------
# Structured config  (GUI config file format)
# ---------------------------------------------------------------------------


def build_structured_defaults() -> dict[str, Any]:
    """Build a structured config dict with all defaults, organized by section.

    Returns::

        {
            "analysis": { ... },
            "detectors": {
                "<detector_id>": { ... },
                ...
            },
            "processors": {
                "<processor_id>": { ... },
                ...
            },
        }
    """
    from .detectors import default_detectors
    from .processors import default_processors
    from .daw_processors.config_specs import default_daw_config_params

    structured: dict[str, Any] = {
        "analysis": {p.key: p.default for p in ANALYSIS_PARAMS},
        "detectors": {},
        "processors": {},
        "daw_processors": {},
    }

    for det in default_detectors():
        params = det.config_params()
        if params:
            structured["detectors"][det.id] = {p.key: p.default for p in params}

    for proc in default_processors():
        params = proc.config_params()
        if params:
            structured["processors"][proc.id] = {p.key: p.default for p in params}
    structured["processors"]["corrective"] = {p.key: p.default for p in REPAIR_PARAMS}

    for daw_id, params in default_daw_config_params().items():
        if params:
            structured["daw_processors"][daw_id] = {p.key: p.default for p in params}
        structured["daw_processors"].setdefault(daw_id, {})
        structured["daw_processors"][daw_id].setdefault(f"{daw_id}_templates", [])

    return structured


def strip_presentation_keys(structured: dict[str, Any]) -> dict[str, Any]:
    """Return a deep copy of *structured* with all ``presentation_only`` keys removed.

    Used to compare configs for analysis-affecting changes only.
    Presentation-only keys (e.g. ``report_as``) are tagged via
    :attr:`ParamSpec.presentation_only`.
    """
    import copy
    from .detectors import default_detectors
    from .processors import default_processors

    # Collect presentation-only keys per (section_type, component_id)
    pres_keys: dict[tuple[str, str], set[str]] = {}
    for det in default_detectors():
        keys = {p.key for p in det.config_params() if p.presentation_only}
        if keys:
            pres_keys[("detectors", det.id)] = keys
    for proc in default_processors():
        keys = {p.key for p in proc.config_params() if p.presentation_only}
        if keys:
            pres_keys[("processors", proc.id)] = keys

    stripped = copy.deepcopy(structured)
    for spec in ANALYSIS_PARAMS:
        if spec.presentation_only and isinstance(stripped.get("analysis"), dict):
            stripped["analysis"].pop(spec.key, None)
    if isinstance(stripped.get("presentation"), dict):
        for spec in PRESENTATION_PARAMS:
            if spec.presentation_only:
                stripped["presentation"].pop(spec.key, None)
    for (section_type, comp_id), keys in pres_keys.items():
        section = stripped.get(section_type, {}).get(comp_id)
        if isinstance(section, dict):
            for k in keys:
                section.pop(k, None)
    return stripped


_FLAT_PRESET_SECTIONS = ("analysis", "presentation")
_COMPONENT_PRESET_SECTIONS = ("detectors", "processors", "daw_processors")


def _structured_config_values(config: dict[str, Any]) -> dict[str, Any]:
    """Index preset fields by the same qualified keys used for change impacts."""
    values: dict[str, Any] = {}
    for section in _FLAT_PRESET_SECTIONS:
        fields = config.get(section)
        if isinstance(fields, dict):
            values.update((f"{section}.{key}", value) for key, value in fields.items())
    for section in _COMPONENT_PRESET_SECTIONS:
        components = config.get(section)
        if isinstance(components, dict):
            for component, fields in components.items():
                if isinstance(fields, dict):
                    values.update(
                        (f"{section}.{component}.{key}", value)
                        for key, value in fields.items()
                    )
    return values


def resolve_session_config(
    preset: dict[str, Any], overrides: dict[str, Any],
) -> dict[str, Any]:
    """Combine a preset and explicit per-field overrides without sharing state."""
    effective = deepcopy(preset)
    for path, value in overrides.items():
        section, _, field = path.partition(".")
        if section in _FLAT_PRESET_SECTIONS and field:
            effective.setdefault(section, {})[field] = deepcopy(value)
        elif section in _COMPONENT_PRESET_SECTIONS:
            component, _, key = field.rpartition(".")
            if not component or not key:
                continue
            effective.setdefault(section, {}).setdefault(component, {})[key] = deepcopy(value)
    return effective


def infer_session_overrides(
    preset: dict[str, Any], saved_config: dict[str, Any] | None,
) -> dict[str, Any]:
    """Preserve saved differences when a legacy session lacks override metadata."""
    if not isinstance(saved_config, dict):
        return {}
    defaults = _structured_config_values(preset)
    return {
        path: deepcopy(value)
        for path, value in _structured_config_values(saved_config).items()
        if path not in defaults or value != defaults[path]
    }


def _known_config_impacts() -> tuple[dict[tuple[str, str | None, str], str], dict[str, str]]:
    from .daw_processors.config_specs import default_daw_config_params
    from .detectors import default_detectors
    from .models import LifecyclePhase
    from .processors import default_processors

    known: dict[tuple[str, str | None, str], str] = {}
    for spec in ANALYSIS_PARAMS:
        known[("analysis", None, spec.key)] = "presentation" if spec.presentation_only else "phase2"
    for spec in PRESENTATION_PARAMS:
        known[("presentation", None, spec.key)] = "presentation"
    for spec in REPAIR_PARAMS:
        known[("processors", "corrective", spec.key)] = "repair"

    detector_phase: dict[str, str] = {}
    for det in default_detectors():
        impact = "phase1" if getattr(det, "phase", LifecyclePhase.PHASE2) == LifecyclePhase.PHASE1 else "phase2"
        detector_phase[det.id] = impact
        for spec in det.config_params():
            known[("detectors", det.id, spec.key)] = "presentation" if spec.presentation_only else impact
    for proc in default_processors():
        for spec in proc.config_params():
            known[("processors", proc.id, spec.key)] = "presentation" if spec.presentation_only else "phase2"
    for daw_id, params in default_daw_config_params().items():
        for spec in params:
            known[("daw_processors", daw_id, spec.key)] = "presentation" if spec.presentation_only else "daw"
    return known, detector_phase


def classify_structured_config_change(
    old: dict[str, Any],
    new: dict[str, Any],
) -> ConfigChangeImpact:
    """Classify how changing one structured config preset affects analysis."""
    known, detector_phase = _known_config_impacts()

    def _impact_for(section: str, component: str | None, key: str) -> str:
        if (hit := known.get((section, component, key))) is not None:
            return hit
        if section == "presentation":
            return "presentation"
        if section == "detectors" and component:
            return detector_phase.get(component, "phase2")
        return "daw" if section == "daw_processors" else "phase2"

    changed: dict[str, set[str]] = {k: set() for k in ("phase1", "phase2", "presentation", "daw", "repair")}
    old_values = _structured_config_values(old)
    new_values = _structured_config_values(new)
    for path in old_values.keys() | new_values.keys():
        if old_values.get(path) != new_values.get(path):
            section, _, key = path.partition(".")
            component = None
            if section in _COMPONENT_PRESET_SECTIONS:
                component, _, key = key.rpartition(".")
            changed[_impact_for(section, component, key)].add(path)

    return ConfigChangeImpact(
        phase1_keys=frozenset(changed["phase1"]),
        phase2_keys=frozenset(changed["phase2"]),
        presentation_keys=frozenset(changed["presentation"]),
        daw_keys=frozenset(changed["daw"]),
        repair_keys=frozenset(changed["repair"]),
    )


def flatten_structured_config(structured: dict[str, Any]) -> dict[str, Any]:
    """Flatten a structured config into a flat key-value dict for the pipeline.

    Merges all sections into a single dict.  The pipeline, detectors, and
    processors read from this flat dict via ``config.get(key, default)``.
    """
    flat: dict[str, Any] = {}
    flat.update(structured.get("analysis", {}))
    for section in structured.get("detectors", {}).values():
        if isinstance(section, dict):
            flat.update(section)
    for section in structured.get("processors", {}).values():
        if isinstance(section, dict):
            flat.update(section)
    for section in structured.get("daw_processors", {}).values():
        if isinstance(section, dict):
            flat.update(section)
    return flat


def _validate_daw_templates(dp_id: str, section: dict[str, Any]) -> list[ConfigFieldError]:
    key = f"{dp_id}_templates"
    path = f"daw_processors.{dp_id}.{key}"
    templates = section.get(key, [])
    if not isinstance(templates, list):
        return [ConfigFieldError(path, templates, "Expected a list of templates.")]
    errors = []
    fields = ("name", "group", "ptxt_path", "path") if dp_id == "protools" else ("name", "template_path")
    for index, template in enumerate(templates):
        if not isinstance(template, dict) or any(not isinstance(template.get(f, ""), str) for f in fields):
            errors.append(ConfigFieldError(f"{path}[{index}]", template, "Invalid template row."))
            continue
        if dp_id in ("protools", "dawproject", "reaper", "logic", "studiopro", "cubase", "ardour"):
            default_ceil = 12.0 if dp_id in ("protools", "reaper") else (10.0 if dp_id == "studiopro" else 6.0)
            ceiling = template.get("fader_ceiling_db", default_ceil)
            try:
                valid = not isinstance(ceiling, bool) and math.isfinite(float(ceiling))
            except (TypeError, ValueError, OverflowError):
                valid = False
            if not valid:
                errors.append(ConfigFieldError(f"{path}[{index}].fader_ceiling_db", ceiling,
                                               "Expected a finite fader ceiling in dB."))
    return errors


def _prefix_errors(prefix: str, errs: list[ConfigFieldError]) -> list[ConfigFieldError]:
    return [ConfigFieldError(f"{prefix}.{e.key}", e.value, e.message) for e in errs]


def validate_structured_config(
    structured: dict[str, Any],
) -> list[ConfigFieldError]:
    """Validate a structured config dict section by section."""
    from .daw_processors.config_specs import default_daw_config_params
    from .detectors import default_detectors
    from .processors import default_processors

    errors: list[ConfigFieldError] = validate_param_values(
        ANALYSIS_PARAMS, structured.get("analysis", {}),
    )
    det_map = {d.id: d for d in default_detectors()}
    for det_id, section in structured.get("detectors", {}).items():
        det = det_map.get(det_id)
        if det is not None and isinstance(section, dict):
            errors.extend(_prefix_errors(f"detectors.{det_id}", validate_param_values(det.config_params(), section)))

    proc_map = {p.id: p for p in default_processors()}
    for proc_id, section in structured.get("processors", {}).items():
        if not isinstance(section, dict):
            continue
        specs = REPAIR_PARAMS if proc_id == "corrective" else (proc_map[proc_id].config_params() if proc_id in proc_map else None)
        if specs is None:
            continue
        errors.extend(_prefix_errors(f"processors.{proc_id}", validate_param_values(specs, section)))
        if proc_id == "bimodal_normalize":
            errors.extend(_validate_normalization_invariants(section, prefix="processors.bimodal_normalize."))

    dp_specs_map = default_daw_config_params()
    for dp_id, section in structured.get("daw_processors", {}).items():
        dp_specs = dp_specs_map.get(dp_id)
        if dp_specs is None or not isinstance(section, dict):
            continue
        if dp_id in ("protools", "dawproject", "reaper", "logic", "studiopro", "cubase", "ardour"):
            errors.extend(_validate_daw_templates(dp_id, section))
        errors.extend(_prefix_errors(f"daw_processors.{dp_id}", validate_param_values(dp_specs, section)))
    return errors


def _type_label(t) -> str:
    """Human-readable label for an expected type or tuple of types."""
    if isinstance(t, tuple):
        return " or ".join(x.__name__ for x in t)
    return t.__name__
