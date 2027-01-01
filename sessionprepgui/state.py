"""Explicit shared workspace state for the SessionPrep desktop GUI."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from PySide6.QtCore import QObject, Signal

from sessionpreplib.config import (
    FADER_REBALANCE_P100,
    HEADROOM_MODE_CUSTOM,
    default_config,
    resolve_session_config,
)
from sessionpreplib.models import (
    GAIN_STAGING_PRESERVE_MIX,
    GAIN_STAGING_UNITY,
    VALID_GAIN_STAGING_MODES,
    SessionContext,
    TrackContext,
)

from .settings import resolve_config_preset


def _copy_if_mutable(value: Any) -> Any:
    return deepcopy(value) if isinstance(value, (dict, list)) else value


def _apply_flat_overrides_for_section(
    flat: dict[str, Any],
    overrides: dict[str, Any],
    section_name: str,
    *,
    component_section: bool,
) -> None:
    prefix = f"{section_name}."
    for path, value in overrides.items():
        if not path.startswith(prefix):
            continue
        field = path[len(prefix):]
        if component_section:
            component, _, key = field.rpartition(".")
            if component and key:
                flat[key] = _copy_if_mutable(value)
        elif field:
            flat[field] = _copy_if_mutable(value)


def _flatten_preset_with_overrides(
    preset: dict[str, Any],
    legacy_baseline: dict[str, Any],
    overrides: dict[str, Any],
) -> dict[str, Any]:
    """Flatten *preset*, *legacy_baseline*, and *overrides* without deep-copying the whole tree."""
    flat = default_config()
    analysis = preset.get("analysis")
    if isinstance(analysis, dict):
        for k, v in analysis.items():
            flat[k] = _copy_if_mutable(v)
    if legacy_baseline:
        for k, v in legacy_baseline.items():
            flat[k] = _copy_if_mutable(v)
    if overrides:
        _apply_flat_overrides_for_section(flat, overrides, "analysis", component_section=False)
    for section_name in ("detectors", "processors", "daw_processors"):
        section_map = preset.get(section_name)
        if isinstance(section_map, dict):
            for comp_values in section_map.values():
                if isinstance(comp_values, dict):
                    for k, v in comp_values.items():
                        flat[k] = _copy_if_mutable(v)
        if overrides:
            _apply_flat_overrides_for_section(flat, overrides, section_name, component_section=True)
    return flat


class WorkspaceState(QObject):
    """Single source of truth for cross-phase desktop workspace state.

    Worker handles (``QThread`` instances) are intentionally excluded: each
    controller owns its own background workers, cancellation, and cleanup.
    """

    session_changed = Signal(object)          # SessionContext | None
    current_track_changed = Signal(object)    # TrackContext | None
    summary_changed = Signal(object)          # dict | None
    topology_changed = Signal()
    config_changed = Signal()
    groups_changed = Signal()
    daw_processor_changed = Signal(object)    # DawProcessor | None
    overlays_changed = Signal(object)         # set[str]
    preserve_balance_changed = Signal(bool)   # True=Preserve Mix, False=Unity/Off
    gain_staging_mode_changed = Signal(str)   # "preserve_mix" | "unity" | "off"

    def __init__(
        self,
        parent: QObject | None = None,
        *,
        config: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(parent)
        self._session: SessionContext | None = None
        self._session_file_path: str | None = None
        self._summary: dict[str, Any] | None = None
        self._source_dir: str | None = None
        self._topology_dir: str | None = None
        self._topo_source_tracks: list[TrackContext] = []
        self._topo_topology: Any = None
        self._recursive_scan: bool = False
        self._current_track: TrackContext | None = None
        self._selected_detector_overlays: set[str] = set()
        self._config: dict[str, Any] = config if config is not None else {}
        self._active_config_preset_name: str = self.default_config_preset_name()
        self._gain_staging_mode: str = self.default_gain_staging_mode()
        self._preserve_incoming_balance: bool = self._gain_staging_mode == GAIN_STAGING_PRESERVE_MIX
        self._active_session_preset: str = "Default"
        self._session_overrides: dict[str, Any] = {}
        self._rebalance_baseline_token: str | None = None
        self._legacy_rebalance_baseline: dict[str, Any] = {}
        self._strict_phase_groups: list[dict[str, Any]] = []
        self._dry_null_config: dict[str, Any] | None = None
        self._stem_print_taps: list[dict[str, Any]] = []
        self._session_groups: list[dict[str, Any]] = []
        self._daw_processors: list[Any] = []
        self._active_daw_processor: Any = None
        self._daw_template_bindings: dict[str, Any] = {}
        self._peak_cache: dict[str, Any] = {}

    # ── Session & selection properties ────────────────────────────────────

    @property
    def session(self) -> SessionContext | None:
        return self._session

    @session.setter
    def session(self, value: SessionContext | None) -> None:
        if self._session is not value:
            self._session = value
            self.session_changed.emit(value)

    @property
    def summary(self) -> dict[str, Any] | None:
        return self._summary

    @summary.setter
    def summary(self, value: dict[str, Any] | None) -> None:
        self._summary = value
        self.summary_changed.emit(value)

    @property
    def session_file_path(self) -> str | None:
        return self._session_file_path

    @session_file_path.setter
    def session_file_path(self, value: str | None) -> None:
        self._session_file_path = value

    @property
    def source_dir(self) -> str | None:
        return self._source_dir

    @source_dir.setter
    def source_dir(self, value: str | None) -> None:
        self._source_dir = value

    @property
    def topology_dir(self) -> str | None:
        return self._topology_dir

    @topology_dir.setter
    def topology_dir(self, value: str | None) -> None:
        self._topology_dir = value

    @property
    def topo_source_tracks(self) -> list[TrackContext]:
        return self._topo_source_tracks

    @topo_source_tracks.setter
    def topo_source_tracks(self, value: list[TrackContext]) -> None:
        self._topo_source_tracks = value

    @property
    def topo_topology(self) -> Any:
        return self._topo_topology

    @topo_topology.setter
    def topo_topology(self, value: Any) -> None:
        self._topo_topology = value
        self.topology_changed.emit()

    @property
    def recursive_scan(self) -> bool:
        return self._recursive_scan

    @recursive_scan.setter
    def recursive_scan(self, value: bool) -> None:
        self._recursive_scan = bool(value)

    @property
    def gain_staging_mode(self) -> str:
        return self._gain_staging_mode

    @gain_staging_mode.setter
    def gain_staging_mode(self, value: str) -> None:
        if value not in VALID_GAIN_STAGING_MODES:
            raise ValueError(f"Invalid gain_staging_mode: {value!r}")
        mode_changed = self._gain_staging_mode != value
        self._gain_staging_mode = value
        preserve = value == GAIN_STAGING_PRESERVE_MIX
        preserve_changed = self._preserve_incoming_balance != preserve
        self._preserve_incoming_balance = preserve
        if self._session is not None:
            self._session.set_gain_staging_mode(value)
        if mode_changed:
            self.gain_staging_mode_changed.emit(value)
        if preserve_changed:
            self.preserve_balance_changed.emit(preserve)

    @property
    def preserve_incoming_balance(self) -> bool:
        return self._preserve_incoming_balance

    @preserve_incoming_balance.setter
    def preserve_incoming_balance(self, value: bool) -> None:
        self.gain_staging_mode = GAIN_STAGING_PRESERVE_MIX if bool(value) else GAIN_STAGING_UNITY

    @property
    def current_track(self) -> TrackContext | None:
        return self._current_track

    @current_track.setter
    def current_track(self, value: TrackContext | None) -> None:
        if self._current_track is not value:
            self._current_track = value
            self.current_track_changed.emit(value)

    @property
    def selected_detector_overlays(self) -> set[str]:
        return self._selected_detector_overlays

    @selected_detector_overlays.setter
    def selected_detector_overlays(self, value: set[str]) -> None:
        self._selected_detector_overlays = set(value)
        self.overlays_changed.emit(self._selected_detector_overlays)

    # ── Config, groups & DAW processor properties ─────────────────────────

    @property
    def config(self) -> dict[str, Any]:
        return self._config

    @config.setter
    def config(self, value: dict[str, Any]) -> None:
        self._config = value
        self.config_changed.emit()

    @property
    def active_config_preset_name(self) -> str:
        return self._active_config_preset_name

    @active_config_preset_name.setter
    def active_config_preset_name(self, value: str) -> None:
        self._active_config_preset_name = value
        self.config_changed.emit()

    @property
    def active_session_preset(self) -> str:
        return self._active_session_preset

    @active_session_preset.setter
    def active_session_preset(self, value: str) -> None:
        self._active_session_preset = value

    @property
    def session_overrides(self) -> dict[str, Any]:
        return self._session_overrides

    @session_overrides.setter
    def session_overrides(self, value: dict[str, Any]) -> None:
        self._session_overrides = value
        self.config_changed.emit()

    @property
    def rebalance_baseline_token(self) -> str | None:
        return self._rebalance_baseline_token

    @property
    def legacy_rebalance_baseline(self) -> dict[str, Any]:
        return self._legacy_rebalance_baseline

    @legacy_rebalance_baseline.setter
    def legacy_rebalance_baseline(self, value: dict[str, Any]) -> None:
        self._legacy_rebalance_baseline = dict(value) if value else {}
        if not self._legacy_rebalance_baseline:
            self._rebalance_baseline_token = None
        self.config_changed.emit()

    def set_legacy_rebalance_baseline(self, token: str | None) -> None:
        """Enable/disable legacy v1-v13 recall baselines cleanly without dirtying session_overrides."""
        if token == "legacy_p100":
            self._rebalance_baseline_token = "legacy_p100"
            self._legacy_rebalance_baseline = {
                "fader_headroom_mode": HEADROOM_MODE_CUSTOM,
                "fader_post_headroom_enabled": False,
                "fader_rebalance_mode": FADER_REBALANCE_P100,
                "fader_outlier_headroom_db": 2.0,
                "fader_rebalance_outlier_relax": False,
                "fader_strict_bus_relaxation": False,
            }
        elif token == "legacy_v12":
            self._rebalance_baseline_token = "legacy_v12"
            self._legacy_rebalance_baseline = {
                "fader_headroom_mode": HEADROOM_MODE_CUSTOM,
                "fader_post_headroom_enabled": False,
                "fader_strict_bus_relaxation": False,
            }
        elif token == "legacy_v13_no_post_cap":
            self._rebalance_baseline_token = "legacy_v13_no_post_cap"
            self._legacy_rebalance_baseline = {
                "fader_post_headroom_enabled": False,
            }
        else:
            self._rebalance_baseline_token = None
            self._legacy_rebalance_baseline = {}
        self.config_changed.emit()

    def set_legacy_p100_rebalance_baseline(self, enabled: bool) -> None:
        """Enable/disable v1-v11 legacy P100 recall baseline without dirtying session_overrides."""
        self.set_legacy_rebalance_baseline("legacy_p100" if enabled else None)

    @property
    def session_groups(self) -> list[dict[str, Any]]:
        return self._session_groups

    @session_groups.setter
    def session_groups(self, value: list[dict[str, Any]]) -> None:
        self._session_groups = value
        self.groups_changed.emit()

    @property
    def strict_phase_groups(self) -> list[dict[str, Any]]:
        return self._strict_phase_groups

    @strict_phase_groups.setter
    def strict_phase_groups(self, value: list[dict[str, Any]]) -> None:
        self._strict_phase_groups = list(value) if value else []

    @property
    def dry_null_config(self) -> dict[str, Any] | None:
        return self._dry_null_config

    @dry_null_config.setter
    def dry_null_config(self, value: dict[str, Any] | None) -> None:
        self._dry_null_config = dict(value) if isinstance(value, dict) else None

    @property
    def stem_print_taps(self) -> list[dict[str, Any]]:
        return self._stem_print_taps

    @stem_print_taps.setter
    def stem_print_taps(self, value: list[dict[str, Any]]) -> None:
        self._stem_print_taps = list(value) if value else []

    @property
    def daw_processors(self) -> list[Any]:
        return self._daw_processors

    @daw_processors.setter
    def daw_processors(self, value: list[Any]) -> None:
        self._daw_processors = value

    @property
    def active_daw_processor(self) -> Any:
        return self._active_daw_processor

    @active_daw_processor.setter
    def active_daw_processor(self, value: Any) -> None:
        if self._active_daw_processor is not value:
            self._active_daw_processor = value
            self.daw_processor_changed.emit(value)

    @property
    def daw_template_bindings(self) -> dict[str, Any]:
        return self._daw_template_bindings

    @daw_template_bindings.setter
    def daw_template_bindings(self, value: dict[str, Any]) -> None:
        self._daw_template_bindings = value

    @property
    def peak_cache(self) -> dict[str, Any]:
        return self._peak_cache

    @peak_cache.setter
    def peak_cache(self, value: dict[str, Any]) -> None:
        self._peak_cache = value

    # ── Derived config helpers ────────────────────────────────────────────

    def existing_config_preset_name(self, name: str) -> str:
        if isinstance(name, str) and name in self._config.get("config_presets", {}):
            return name
        return "Default"

    def default_config_preset_name(self) -> str:
        return self.existing_config_preset_name(
            self._config.get("app", {}).get("active_config_preset", "Default")
        )

    def default_gain_staging_mode(self) -> str:
        """Return the active config preset's default session gain staging policy."""
        raw = self.active_preset().get("analysis", {}).get(
            "default_gain_staging_mode", GAIN_STAGING_PRESERVE_MIX,
        )
        return raw if raw in VALID_GAIN_STAGING_MODES else GAIN_STAGING_PRESERVE_MIX

    def active_preset(self) -> dict[str, Any]:
        """Return the active config preset's structured dict."""
        return resolve_config_preset(self._config, self._active_config_preset_name)

    def session_baseline_preset(self) -> dict[str, Any]:
        """Return the active preset merged with any legacy v1-v11 rebalance baseline."""
        base = self.active_preset()
        if not self._legacy_rebalance_baseline:
            return base
        merged = deepcopy(base)
        merged.setdefault("analysis", {}).update(self._legacy_rebalance_baseline)
        return merged

    def effective_session_config(self) -> dict[str, Any]:
        return resolve_session_config(self.session_baseline_preset(), self._session_overrides)

    def _raw_active_preset(self) -> dict[str, Any]:
        presets = self._config.get("config_presets")
        if isinstance(presets, dict):
            preset = presets.get(self._active_config_preset_name)
            if isinstance(preset, dict):
                return preset
            default_preset = presets.get("Default")
            if isinstance(default_preset, dict):
                return default_preset
        return self.active_preset()

    def flat_config(self) -> dict[str, Any]:
        """Return the flattened effective configuration for runtime consumers."""
        flat = _flatten_preset_with_overrides(
            self._raw_active_preset(),
            self._legacy_rebalance_baseline,
            self._session_overrides,
        )
        flat["_rebalance_solver_mode"] = (
            self._rebalance_baseline_token
            if self._rebalance_baseline_token in ("legacy_p100", "legacy_v12")
            else "v13"
        )
        if self._active_daw_processor is not None:
            daw_id = str(getattr(self._active_daw_processor, "id", "") or "")
            flat["_active_daw_id"] = daw_id
            flat["_fader_ceiling_db"] = float(getattr(self._active_daw_processor, "fader_ceiling_db", 12.0))
            margin_fn = getattr(self._active_daw_processor, "clip_gain_quant_margin_db", None)
            if callable(margin_fn):
                flat["_clip_gain_quant_margin_db"] = float(margin_fn(flat))
            else:
                from sessionpreplib.daw_processors.config_specs import daw_clip_gain_quant_margin_db

                flat["_clip_gain_quant_margin_db"] = daw_clip_gain_quant_margin_db(daw_id, flat)
        else:
            from sessionpreplib.daw_processors.config_specs import (
                default_active_daw_clip_gain_quant_margin_db,
                default_active_daw_fader_ceiling_db,
            )

            ceiling = default_active_daw_fader_ceiling_db(flat)
            if ceiling is not None:
                flat["_fader_ceiling_db"] = ceiling
            flat["_clip_gain_quant_margin_db"] = default_active_daw_clip_gain_quant_margin_db(flat)
        return flat

    def sync_rebalance_config_to_session(self, session: SessionContext) -> dict[str, Any]:
        """Sync active DAW ceiling, headroom, rebalance options, and anchor onto *session.config*."""
        flat = self.flat_config()
        session.config["_fader_ceiling_db"] = float(flat.get("_fader_ceiling_db", 12.0))
        session.config["_clip_gain_quant_margin_db"] = float(flat.get("_clip_gain_quant_margin_db", 0.0))
        session.config["_rebalance_solver_mode"] = str(flat.get("_rebalance_solver_mode", "v13"))
        session.config["fader_headroom_mode"] = flat.get("fader_headroom_mode", "auto_balanced")
        session.config["fader_headroom_db"] = flat.get("fader_headroom_db", 8.0)
        session.config["fader_post_headroom_enabled"] = bool(flat.get("fader_post_headroom_enabled", True))
        session.config["fader_post_max_peak_db"] = float(flat.get("fader_post_max_peak_db", -1.0))
        session.config["fader_rebalance_mode"] = flat.get("fader_rebalance_mode", "p95")
        session.config["fader_outlier_headroom_db"] = flat.get("fader_outlier_headroom_db", 2.0)
        session.config["fader_rebalance_outlier_relax"] = bool(flat.get("fader_rebalance_outlier_relax", True))
        session.config["fader_strict_bus_relaxation"] = bool(flat.get("fader_strict_bus_relaxation", False))
        session.config["anchor"] = flat.get("anchor")
        return flat

    # ── Workspace reset ───────────────────────────────────────────────────

    def reset_workspace(self, *, keep_session_config: bool = False) -> None:
        """Reset all per-project workspace fields to an empty state."""
        self.peak_cache = {}
        self.session = None
        self.session_file_path = None
        self.summary = None
        self.current_track = None
        self.selected_detector_overlays = set()
        self.topology_dir = None
        self.source_dir = None
        self.topo_source_tracks = []
        self.topo_topology = None
        self._strict_phase_groups = []
        self._dry_null_config = None
        self._stem_print_taps = []
        if not keep_session_config:
            self._session_overrides.clear()
            self._rebalance_baseline_token = None
            self._legacy_rebalance_baseline = {}
            self.active_config_preset_name = self.default_config_preset_name()
            self.gain_staging_mode = self.default_gain_staging_mode()
        self.session_groups = []
