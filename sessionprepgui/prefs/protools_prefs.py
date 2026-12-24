"""Pro Tools Preferences widgets: unified Mix Templates table and Transfer Mode / Trim wiring."""

from __future__ import annotations

from collections.abc import Callable
import os
import platform
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtGui import QStandardItemModel
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QVBoxLayout,
    QWidget,
)

from sessionpreplib.daw_processors.protools import default_protools_templates_dir
from sessionpreplib.daw_processors.protools_ptx import PROTOOLS_TRIM_PLUGIN_LABELS
from sessionpreplib.models import ParamHelp, ParamSpec
from ptxlib import AaxTrimAvailability, probe_supported_trim_plugins
from ptxlib.lowlevel import default_aax_cache_dirs, default_aax_plugin_dirs

from ..theme import COLORS
from .param_form import build_locked_param_row
from .section_card import CollapsibleSectionCard, SettingsSectionCard
from .signal_chain_preview import build_protools_signal_chain_preview
from .templates_table import DawTemplatesTableWidget, TemplateTableSpec

_DEFAULT_PROBE_TRIM_PLUGINS = probe_supported_trim_plugins
_AAX_PROBE_CACHE: tuple[tuple[Any, ...], AaxTrimAvailability] | None = None


def clear_aax_probe_cache() -> None:
    """Clear the cached Pro Tools AAX trim-plugin probe result."""
    global _AAX_PROBE_CACHE
    _AAX_PROBE_CACHE = None


def _cache_dir_signature(directory: Path) -> tuple[Any, ...]:
    norm = os.path.normcase(str(directory))
    try:
        st = os.stat(directory)
        entry_count = 0
        cache_files: list[tuple[str, int, int]] = []
        with os.scandir(directory) as it:
            for entry in it:
                entry_count += 1
                name_lc = entry.name.lower()
                if name_lc.endswith(".plugincache.txt"):
                    try:
                        est = entry.stat(follow_symlinks=True)
                        cache_files.append((name_lc, int(est.st_mtime_ns), int(est.st_size)))
                    except OSError:
                        cache_files.append((name_lc, 0, -1))
        cache_files.sort()
        return (norm, True, int(st.st_mtime_ns), entry_count, tuple(cache_files))
    except OSError:
        return (norm, False, 0, 0, ())


def _plugin_dir_signature(directory: Path) -> tuple[Any, ...]:
    norm = os.path.normcase(str(directory))
    try:
        root_st = os.stat(directory)
    except OSError:
        return (norm, False, 0, ())
    folders: list[tuple[str, int, int, tuple[str, ...]]] = []
    stack: list[tuple[str, Path]] = [("", directory)]
    while stack:
        rel, cur = stack.pop()
        try:
            cst = root_st if not rel else os.stat(cur)
            entry_count = 0
            bundles: list[str] = []
            subdirs: list[tuple[str, Path]] = []
            with os.scandir(cur) as it:
                for entry in it:
                    entry_count += 1
                    name_lc = entry.name.lower()
                    if name_lc.endswith(".aaxplugin"):
                        bundles.append(name_lc)
                    elif entry.is_dir(follow_symlinks=False):
                        sub_rel = f"{rel}/{name_lc}" if rel else name_lc
                        subdirs.append((sub_rel, Path(entry.path)))
            bundles.sort()
            folders.append((rel, int(cst.st_mtime_ns), entry_count, tuple(bundles)))
            stack.extend(subdirs)
        except OSError:
            folders.append((rel, 0, -1, ()))
    folders.sort()
    return (norm, True, int(root_st.st_mtime_ns), tuple(folders))


def _aax_dirs_stat_signature() -> tuple[Any, ...]:
    cache_sigs = tuple(_cache_dir_signature(d) for d in default_aax_cache_dirs())
    plugin_sigs = tuple(_plugin_dir_signature(d) for d in default_aax_plugin_dirs())
    return (cache_sigs, plugin_sigs)


def _probe_supported_trim_plugins_cached() -> AaxTrimAvailability:
    global _AAX_PROBE_CACHE
    if probe_supported_trim_plugins is not _DEFAULT_PROBE_TRIM_PLUGINS:
        return probe_supported_trim_plugins()
    sig = _aax_dirs_stat_signature()
    if _AAX_PROBE_CACHE is not None and _AAX_PROBE_CACHE[0] == sig:
        return _AAX_PROBE_CACHE[1]
    avail = probe_supported_trim_plugins()
    _AAX_PROBE_CACHE = (sig, avail)
    return avail

_PROTOOLS_TEMPLATES_SPEC = ParamSpec(
    key="protools_templates",
    type=list,
    default=[],
    label="Mix Templates",
    group="General & Mix Templates",
    help=ParamHelp(
        summary=(
            "Named Pro Tools mix templates (.ptxt) selectable in Phase 3, with per-template "
            "Fader Ceiling (dB) and optional Template Group."
        ),
        what_it_controls=(
            "Configures the Pro Tools mix templates offered in Phase 3 Session Assembly. "
            "Set an explicit .ptxt path, or leave Template Path empty on Windows/macOS to "
            "auto-resolve ~/Documents/Pro Tools/Session Templates/<Template Group>/<Name>.ptxt. "
            "Fader Ceiling (dB) caps leaf and bus fader staging (0.0 to +12.0 dB, default +12.0 dB)."
        ),
        when_to_adjust=(
            "Add one row for each Pro Tools mix template you routinely start sessions from.",
            "Lower Fader Ceiling (dB) below +12.0 dB if you prefer extra manual fader headroom above 0 dB.",
            "Set Template Group (Col 4) for automatic ~/Documents/Pro Tools/Session Templates resolution or PTSL.",
        ),
        interactions=(
            "Templates containing a supported gain plugin on Slot A can also act as donors "
            "during Offline .ptx creation.",
            "Enable Blank Project Choice above adds a zero-template 'Blank Pro Tools Project' target (+12.0 dB default ceiling).",
        ),
        impact_scope="phase3",
    ),
)

PTSL_ONLY_PARAM_KEYS: frozenset[str] = frozenset({
    "protools_temp_dir",
    "protools_company_name",
    "protools_application_name",
    "protools_host",
    "protools_port",
    "protools_command_delay",
    "protools_template_create_timeout",
})

STRIP_SILENCE_DEPENDENT_SUFFIXES: tuple[str, ...] = (
    "threshold_db",
    "min_duration_ms",
    "start_pad_ms",
    "end_pad_ms",
    "micro_fade_ms",
    "detection_ref",
    "all_silent_policy",
)

STRIP_SILENCE_DEPENDENT_KEYS: frozenset[str] = frozenset(
    f"protools_strip_{suffix}" for suffix in STRIP_SILENCE_DEPENDENT_SUFFIXES
)

_PROTOOLS_GROUP_TOOLTIP = (
    "Optional Pro Tools template folder name inside ~/Documents/Pro Tools/Session Templates "
    "(used for automatic .ptxt resolution on Windows/macOS and PTSL)."
)


def _protools_path_placeholder() -> str:
    if platform.system() not in ("Windows", "Darwin"):
        return "Path to .ptxt template file (required on Linux)"
    return "Optional .ptxt path (auto-resolved from Template Group on Win/macOS)"


def _protools_browse_start_dir(current_path: str, group: str) -> str:
    if current_path:
        try:
            return str(Path(current_path).expanduser())
        except (OSError, RuntimeError, ValueError):
            return current_path
    try:
        default_dir = default_protools_templates_dir()
    except (OSError, RuntimeError):
        return ""
    if default_dir is None:
        return ""
    if group:
        try:
            base_resolved = default_dir.resolve()
            group_resolved = (default_dir / group).resolve()
            if group_resolved.is_relative_to(base_resolved) and group_resolved.is_dir():
                return str(group_resolved)
        except (OSError, ValueError):
            pass
    for candidate in (default_dir, default_dir.parent, default_dir.parent.parent):
        try:
            if candidate.is_dir():
                return str(candidate)
        except (OSError, ValueError):
            continue
    return ""


def _protools_infer_template_group(chosen_path: str) -> str:
    try:
        default_dir = default_protools_templates_dir()
        if default_dir is None:
            return ""
        rel = Path(chosen_path).expanduser().resolve().relative_to(default_dir.resolve())
        if len(rel.parts) >= 2:
            return rel.parts[0]
    except (OSError, RuntimeError, ValueError):
        return ""
    return ""


class ProToolsTemplatesWidget(DawTemplatesTableWidget):
    """Unified 4-column Pro Tools Mix Templates table (Name, Template Path, Fader Ceiling, Template Group)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(
            TemplateTableSpec(
                help_spec=_PROTOOLS_TEMPLATES_SPEC,
                path_placeholder=_protools_path_placeholder(),
                file_dialog_title="Select Pro Tools Template (.ptxt)",
                file_dialog_filter="Pro Tools Templates (*.ptxt *.ptx);;All Files (*)",
                fader_min_db=0.0,
                fader_max_db=12.0,
                fader_default_db=12.0,
                path_key="ptxt_path",
                omit_empty_path_key=True,
                include_template_group=True,
                group_tooltip=_PROTOOLS_GROUP_TOOLTIP,
                start_dir_resolver=_protools_browse_start_dir,
                auto_group_resolver=_protools_infer_template_group,
            ),
            parent=parent,
        )


_PROTOOLS_TRACK_GAIN_LOCKED_SPEC = ParamSpec(
    key="protools_track_gain_method_locked",
    type=str,
    default="Clip Gain (Native)",
    label="Track Gain Method",
    group="Gain Staging & Bus Calibration",
    help=ParamHelp(
        summary="Pro Tools audio tracks always apply pre-insert gain via native Clip Gain (zero insert slots).",
        what_it_controls=(
            "Pro Tools natively supports continuous pre-insert Clip Gain directly on every audio clip "
            "before Slot A inserts. SessionPrep therefore always stages Pro Tools audio tracks via "
            "native Clip Gain and reserves Slot A AAX Trim (Pre-Insert Trim below) for mix buses."
        ),
        interactions=(
            "Fader policy (Preserve Mix vs. Unity vs. Off) is controlled by Session Gain Staging in Phase 1 / Phase 2.",
            "Mix bus pre-insert trim is configured in Pre-Insert Trim directly below.",
        ),
        impact_scope="phase3",
    ),
)


def build_protools_track_gain_locked_row(*, session_local: bool = False) -> tuple[QWidget, QWidget]:
    """Build the locked Fusion row for Pro Tools's native pre-insert Clip Gain stage."""
    return build_locked_param_row(
        _PROTOOLS_TRACK_GAIN_LOCKED_SPEC,
        daw_name="Pro Tools",
        fixed_value_text="Clip Gain (Native)",
        session_local=session_local,
    )


def _set_param_row_enabled(widget: QWidget, enabled: bool) -> None:
    widget.setEnabled(enabled)
    for companion in getattr(widget, "_param_row_widgets", ()):
        companion.setEnabled(enabled)


def _mount_protools_cards(
    page: QWidget,
    by_key: dict[str, QWidget],
    cards: dict[str, SettingsSectionCard],
    templates_widget: ProToolsTemplatesWidget,
) -> None:
    session_local = bool(getattr(page, "_session_local", False))
    extra_help: list[QWidget] = [templates_widget]

    general_card = cards.get("General & Mix Templates") or cards.get("Transfer & Templates")
    if general_card is not None:
        general_card.add_extra_widget(templates_widget)
    else:
        layout = page.layout()
        if isinstance(layout, QVBoxLayout):
            layout.insertWidget(min(3, layout.count()), templates_widget)

    gain_card = cards.get("Gain Staging & Bus Calibration")
    preview = build_protools_signal_chain_preview(list(by_key.items()))
    if gain_card is not None:
        locked_row, locked_ed = build_protools_track_gain_locked_row(session_local=session_local)
        gain_card.add_row(locked_row, index=0)
        gain_card.add_extra_widget(preview)
        extra_help.append(locked_ed)
    page._signal_chain_preview = preview  # type: ignore[attr-defined]

    routing_card = cards.get("Routing, Cleanup & Colors")
    if routing_card is not None:
        group_keys = ("protools_auto_group_folders", "protools_group_type", "protools_link_template_vcas")
        dep_rows = [
            rc for k in group_keys
            if (w := by_key.get(k)) is not None
            and isinstance((rc := getattr(w, "_param_row_container", None)), QWidget)
        ]
        if dep_rows:
            idx = routing_card.body_layout.indexOf(dep_rows[0])
            routing_card.add_subsection_divider(
                "PRO TOOLS GROUPS & VCAS",
                dependent_rows=dep_rows,
                index=idx if idx >= 0 else None,
            )
    page._extra_help_widgets = extra_help  # type: ignore[attr-defined]


_EDIT_ONLY_VCA_TOOLTIP = (
    "Disabled: Pro Tools Edit-only groups cannot link to VCA masters. "
    "Choose Mix/Edit or Mix in Pro Tools Group Type to enable VCA linking."
)


def _set_vca_row_tooltip(vca_cb: QCheckBox, tip: str) -> None:
    companions = tuple(getattr(vca_cb, "_param_row_widgets", ()))
    row_container = getattr(vca_cb, "_param_row_container", None)
    targets: list[QWidget] = [vca_cb, *(w for w in companions[:2] if isinstance(w, QWidget))]
    if isinstance(row_container, QWidget):
        targets.append(row_container)
    for target in targets:
        target.setToolTip(tip)


def install_protools_group_wiring(widgets: list[tuple[str, QWidget]]) -> Callable[[], None]:
    """Gate Pro Tools Group Type and VCA linking on Auto-group and Group Type != Edit."""
    by_key = dict(widgets)
    auto_cb = by_key.get("protools_auto_group_folders")
    type_combo = by_key.get("protools_group_type")
    vca_cb = by_key.get("protools_link_template_vcas")
    trim_combo = by_key.get("protools_trim_plugin")
    bus_cb = by_key.get("protools_stage_bus_faders")
    base_vca_tip = [vca_cb.toolTip() if isinstance(vca_cb, QCheckBox) else ""]

    def apply_state() -> None:
        auto_on = not isinstance(auto_cb, QCheckBox) or auto_cb.isChecked()
        gtype = str(type_combo.currentData() or "Mix/Edit") if isinstance(type_combo, QComboBox) else "Mix/Edit"
        is_edit_only = gtype.strip().lower() == "edit"
        if isinstance(type_combo, QComboBox):
            _set_param_row_enabled(type_combo, auto_on)
        if isinstance(vca_cb, QCheckBox):
            _set_param_row_enabled(vca_cb, auto_on and not is_edit_only)
            if auto_on and is_edit_only:
                _set_vca_row_tooltip(vca_cb, _EDIT_ONLY_VCA_TOOLTIP)
            elif base_vca_tip[0]:
                _set_vca_row_tooltip(vca_cb, base_vca_tip[0])
        if isinstance(trim_combo, QComboBox) and isinstance(bus_cb, QCheckBox):
            _set_param_row_enabled(trim_combo, bus_cb.isChecked())

    orig_set_ref = getattr(vca_cb, "_set_param_reference", None)
    if isinstance(vca_cb, QCheckBox) and callable(orig_set_ref):
        def _wrapped_vca_set_ref(*args: Any, **kwargs: Any) -> None:
            orig_set_ref(*args, **kwargs)
            base_vca_tip[0] = vca_cb.toolTip()
            apply_state()

        vca_cb._set_param_reference = _wrapped_vca_set_ref  # type: ignore[attr-defined]

    if isinstance(auto_cb, QCheckBox):
        auto_cb.toggled.connect(lambda _c: apply_state())
    if isinstance(type_combo, QComboBox):
        type_combo.currentIndexChanged.connect(lambda _i: apply_state())
    if isinstance(bus_cb, QCheckBox):
        bus_cb.toggled.connect(lambda _c: apply_state())
    apply_state()
    return apply_state


def install_protools_mode_wiring(
    page: QWidget,
    widgets: list[tuple[str, QWidget]],
    templates_widget: ProToolsTemplatesWidget,
) -> None:
    """Mount templates table, locked Track Gain row, divider, Signal Chain Preview, and PTSL wiring."""
    by_key = dict(widgets)
    cards: dict[str, SettingsSectionCard] = getattr(page, "_section_cards", {})
    _mount_protools_cards(page, by_key, cards, templates_widget)

    ptsl_card = cards.get("PTSL Connection Settings")
    page._ptsl_section_card = ptsl_card  # type: ignore[attr-defined]
    mode_combo = by_key.get("protools_transfer_backend")
    ptsl_widgets = [by_key[k] for k in PTSL_ONLY_PARAM_KEYS if k in by_key]

    def apply_mode() -> None:
        backend = mode_combo.currentData() if isinstance(mode_combo, QComboBox) else "offline_ptx"
        is_offline = str(backend or "offline_ptx") == "offline_ptx"
        for w in ptsl_widgets:
            _set_param_row_enabled(w, not is_offline)
        if isinstance(ptsl_card, CollapsibleSectionCard):
            if is_offline:
                ptsl_card.set_badge("Inactive in Offline .ptx mode", tone="muted")
                ptsl_card.set_expanded(False)
            else:
                ptsl_card.set_badge("Active in Live PTSL mode", tone="info")
                ptsl_card.set_expanded(True)

    if isinstance(mode_combo, QComboBox):
        mode_combo.currentIndexChanged.connect(lambda _idx: apply_mode())
    apply_mode()


def install_strip_silence_wiring(
    page: QWidget,
    widgets: list[tuple[str, QWidget]],
    *,
    prefix: str = "protools_strip_",
) -> Callable[[], None]:
    """Bind dynamic scope badge and dependent-row enable state for Strip Silence."""
    by_key = dict(widgets)
    scope_combo = by_key.get(f"{prefix}scope")
    dependent = [
        by_key[k]
        for suffix in STRIP_SILENCE_DEPENDENT_SUFFIXES
        if (k := f"{prefix}{suffix}") in by_key
    ]
    cards = getattr(page, "_section_cards", {})
    strip_card = cards.get("Strip Silence")

    def apply_scope() -> None:
        scope = str(scope_combo.currentData() or "group_opt_in") if isinstance(scope_combo, QComboBox) else "group_opt_in"
        is_off = scope == "off"
        for w in dependent:
            _set_param_row_enabled(w, not is_off)
        if isinstance(strip_card, SettingsSectionCard):
            if scope == "off":
                strip_card.set_badge("Off", tone="muted")
            elif scope == "all_tracks":
                strip_card.set_badge("All Tracks", tone="attention")
            else:
                strip_card.set_badge("Group Opt-In", tone="info")

    if isinstance(scope_combo, QComboBox):
        scope_combo.currentIndexChanged.connect(lambda _idx: apply_scope())
    apply_scope()
    return apply_scope


def install_protools_strip_silence_wiring(
    page: QWidget,
    widgets: list[tuple[str, QWidget]],
) -> Callable[[], None]:
    """Bind dynamic scope badge and dependent-row enable state for Pro Tools Strip Silence."""
    return install_strip_silence_wiring(page, widgets, prefix="protools_strip_")


_NO_CACHE_TOOLTIP_NOTE = (
    "Local Pro Tools AAX plugin cache not found on this machine; "
    "all supported gain plugins remain selectable."
)
_TRIM_WARNING_COMBO_STYLE = (
    f"QComboBox {{ border: 1px solid {COLORS['attention']}; color: {COLORS['attention']}; }} "
    f"QComboBox:focus {{ border: 2px solid {COLORS['information']}; color: {COLORS['attention']}; }}"
)
_TRIM_WARNING_BANNER_STYLE = (
    "QWidget#protoolsTrimWarningBanner { background-color: #2a251b; "
    f"border: 1px solid #4a3f29; border-left: 3px solid {COLORS['attention']}; border-radius: 3px; }}"
)


def _build_trim_warning_banner() -> tuple[QWidget, QLabel]:
    banner = QWidget()
    banner.setObjectName("protoolsTrimWarningBanner")
    banner.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
    banner.setStyleSheet(_TRIM_WARNING_BANNER_STYLE)
    b_lay = QHBoxLayout(banner)
    b_lay.setContentsMargins(10, 6, 10, 6)
    label = QLabel("")
    label.setWordWrap(True)
    label.setStyleSheet("border: none; background: transparent; color: #f0c060; font-size: 9pt;")
    b_lay.addWidget(label, 1)
    banner.setVisible(False)
    return banner, label


def _find_param_row_layout(page: QWidget, target: QWidget) -> QVBoxLayout | None:
    direct = getattr(target, "_param_row_layout", None)
    if isinstance(direct, QVBoxLayout):
        return direct
    outer = page.layout()
    if not isinstance(outer, QVBoxLayout):
        return None
    companions: tuple[QWidget, ...] = tuple(getattr(target, "_param_row_widgets", ()))
    sub_label = companions[1] if len(companions) >= 2 else None
    for i in range(outer.count()):
        item = outer.itemAt(i)
        sub_lay = item.layout() if item is not None else None
        if not isinstance(sub_lay, QVBoxLayout):
            continue
        if sub_label is not None and sub_lay.indexOf(sub_label) >= 0:
            return sub_lay
    return None


def _apply_aax_trim_combo_items(
    combo: QComboBox,
    avail: AaxTrimAvailability,
    base_labels: dict[str, str],
) -> None:
    model = combo.model()
    std_model = model if isinstance(model, QStandardItemModel) else None
    for idx in range(combo.count()):
        pid = str(combo.itemData(idx) or "auto").strip().lower()
        base = base_labels.get(pid, combo.itemText(idx))
        item = std_model.item(idx) if std_model is not None else None
        if not avail.cache_available or avail.is_available(pid):
            combo.setItemText(idx, base)
            if item is not None:
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsEnabled)
                if avail.cache_available and pid == "trim":
                    item.setToolTip("Avid Trim ships with Pro Tools and is always available.")
                elif avail.cache_available and pid in ("trackcontrol", "protility"):
                    item.setToolTip(f"{base} verified in local Pro Tools AAX plugin cache.")
                else:
                    item.setToolTip("")
        else:
            combo.setItemText(idx, f"{base} (not installed)")
            if item is not None:
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEnabled)
                item.setToolTip(f"{base} was not found in the local Pro Tools AAX plugin cache.")


def _install_no_cache_tooltip_hook(combo: QComboBox) -> None:
    orig_set_ref = getattr(combo, "_set_param_reference", None)

    def _append_no_cache_tip() -> None:
        tip = combo.toolTip()
        if _NO_CACHE_TOOLTIP_NOTE not in tip:
            sep = "<br/><br/>" if tip else ""
            combo.setToolTip(f"{tip}{sep}<i>{_NO_CACHE_TOOLTIP_NOTE}</i>")

    if callable(orig_set_ref):
        def _wrapped_set_ref(*args: Any, **kwargs: Any) -> None:
            orig_set_ref(*args, **kwargs)
            _append_no_cache_tip()

        combo._set_param_reference = _wrapped_set_ref  # type: ignore[attr-defined]
    _append_no_cache_tip()


def install_protools_trim_plugin_wiring(
    page: QWidget,
    widgets: list[tuple[str, QWidget]],
    *,
    availability: AaxTrimAvailability | None = None,
) -> Callable[[], None]:
    """Bind AAX cache cross-validation gating and inline recovery banner to ``protools_trim_plugin``."""
    combo = dict(widgets).get("protools_trim_plugin")
    if not isinstance(combo, QComboBox):
        return lambda: None
    avail = availability if availability is not None else _probe_supported_trim_plugins_cached()
    base_labels = {
        str(combo.itemData(i) or "auto").strip().lower(): (
            PROTOOLS_TRIM_PLUGIN_LABELS.get(str(combo.itemData(i) or "auto").strip().lower())
            or combo.itemText(i)
        )
        for i in range(combo.count())
    }
    _apply_aax_trim_combo_items(combo, avail, base_labels)
    if not avail.cache_available:
        _install_no_cache_tooltip_hook(combo)

    banner, banner_label = _build_trim_warning_banner()
    row_layout = _find_param_row_layout(page, combo)
    page_layout = page.layout()
    if row_layout is not None:
        row_layout.addWidget(banner)
    elif isinstance(page_layout, QVBoxLayout):
        page_layout.addWidget(banner)

    def sync_warning() -> None:
        pid = str(combo.currentData() or "auto").strip().lower()
        if avail.cache_available and not avail.is_available(pid):
            base = base_labels.get(pid, pid)
            banner_label.setText(
                f"\u26a0 {base} was not found in the local Pro Tools AAX plugin cache. "
                "Your saved setting is preserved; donor-free Slot A auto-insertion will be skipped "
                "unless the template provides a donor. Choose an installed plugin or click Reset to revert."
            )
            banner.setVisible(True)
            combo.setStyleSheet(_TRIM_WARNING_COMBO_STYLE)
        else:
            banner.setVisible(False)
            combo.setStyleSheet("")

    combo._trim_warning_banner = banner  # type: ignore[attr-defined]
    combo._aax_trim_availability = avail  # type: ignore[attr-defined]
    combo.currentIndexChanged.connect(lambda _idx: sync_warning())
    sync_warning()
    return sync_warning
