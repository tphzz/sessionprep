"""Deferred per-page config book shared by PreferencesDialog and SessionConfigController.

Populates the navigation tree immediately (< 2 ms) while deferring parameter widget
construction for each Config section until that page is actually shown, selected,
accessed by key, or scanned by a live ``Filter settings…`` query.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, KeysView
from dataclasses import dataclass
from typing import Any

from PySide6.QtGui import QFont
from PySide6.QtWidgets import QStackedWidget, QTreeWidget, QTreeWidgetItem, QWidget

from ..controls import settings_scroll_area
from .config_pages import (
    TemplateEditorWidget,
    _config_section_values,
    _make_section_placeholder,
    attach_daw_prefs_widgets,
    install_headroom_profile_wiring,
    install_stereo_compat_wiring,
)
from .param_form import _build_param_page


@dataclass(frozen=True)
class _LazySectionSpec:
    """Descriptor for one lazily constructed settings page."""

    section_key: str
    tree_item: QTreeWidgetItem
    stack_index: int
    params: list[Any] | None = None
    placeholder_message: str | None = None
    daw_processor_id: str | None = None
    detector_id: str | None = None


class LazyStackedWidget(QStackedWidget):
    """QStackedWidget that materializes a deferred page on show, ``setCurrentIndex``, or ``widget(i)``."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._on_materialize_index: Callable[[int], None] | None = None
        self._in_progress: set[int] = set()

    def set_materializer(self, callback: Callable[[int], None] | None) -> None:
        self._on_materialize_index = callback

    def _ensure_index(self, index: int) -> None:
        if (
            self._on_materialize_index is not None
            and 0 <= index < self.count()
            and index not in self._in_progress
        ):
            self._in_progress.add(index)
            try:
                self._on_materialize_index(index)
            finally:
                self._in_progress.discard(index)

    def showEvent(self, event: Any) -> None:
        self._ensure_index(self.currentIndex())
        super().showEvent(event)

    def widget(self, index: int) -> QWidget | None:
        self._ensure_index(index)
        return super().widget(index)

    def currentWidget(self) -> QWidget:
        self._ensure_index(self.currentIndex())
        return super().currentWidget()

    def setCurrentIndex(self, index: int) -> None:
        self._ensure_index(index)
        super().setCurrentIndex(index)

    def replace_slot(self, index: int, new_widget: QWidget) -> None:
        """Swap placeholder widget at *index* with *new_widget* while keeping indices stable."""
        was_current = self.currentIndex() == index
        old = super().widget(index)
        self.insertWidget(index, new_widget)
        if old is not None:
            self.removeWidget(old)
            old.deleteLater()
        if was_current:
            super().setCurrentIndex(index)


class LazySectionMap(dict[str, list[tuple[str, QWidget]]]):
    """Dict proxy preserving all known section keys while building widgets only on value access."""

    def __init__(self, on_materialize_section: Callable[[str], None]) -> None:
        super().__init__()
        self._on_materialize = on_materialize_section
        self._known_keys: list[str] = []
        self._known_set: set[str] = set()

    def register_key(self, key: str) -> None:
        if key not in self._known_set:
            self._known_keys.append(key)
            self._known_set.add(key)

    def store_built(self, key: str, widgets: list[tuple[str, QWidget]]) -> None:
        self.register_key(key)
        super().__setitem__(key, widgets)

    def is_built(self, key: str) -> bool:
        return super().__contains__(key)

    def built_keys(self) -> tuple[str, ...]:
        return tuple(k for k in self._known_keys if dict.__contains__(self, k))

    def built_items(self) -> list[tuple[str, list[tuple[str, QWidget]]]]:
        return [(k, dict.__getitem__(self, k)) for k in self._known_keys if dict.__contains__(self, k)]

    def built_values(self) -> list[list[tuple[str, QWidget]]]:
        return [dict.__getitem__(self, k) for k in self._known_keys if dict.__contains__(self, k)]

    def __contains__(self, key: object) -> bool:
        return (key in self._known_set) or super().__contains__(key)

    def __len__(self) -> int:
        return len(self._known_set | set(super().keys()))

    def __iter__(self) -> Iterator[str]:
        seen: set[str] = set()
        for k in self._known_keys:
            seen.add(k)
            yield k
        for k in super().keys():
            if k not in seen:
                yield k

    def keys(self) -> Any:
        return KeysView(self)

    def __getitem__(self, key: str) -> list[tuple[str, QWidget]]:
        if key in self._known_set and not super().__contains__(key):
            self._on_materialize(key)
        return super().__getitem__(key)

    def get(self, key: str, default: Any = None) -> Any:
        if key in self._known_set and not super().__contains__(key):
            self._on_materialize(key)
        return super().get(key, default)

    def items(self) -> Any:
        for k in list(self._known_keys):
            if not super().__contains__(k):
                self._on_materialize(k)
        return super().items()

    def values(self) -> Any:
        for k in list(self._known_keys):
            if not super().__contains__(k):
                self._on_materialize(k)
        return super().values()


class LazyCustomWidgetMap(dict[str, TemplateEditorWidget]):
    """Dict proxy for DAW custom template tables that materializes only the requested DAW section."""

    def __init__(self, on_materialize_section: Callable[[str], None]) -> None:
        super().__init__()
        self._on_materialize = on_materialize_section
        self._known_ids: list[str] = []
        self._known_set: set[str] = set()

    def register_processor(self, processor_id: str) -> None:
        if processor_id not in self._known_set:
            self._known_ids.append(processor_id)
            self._known_set.add(processor_id)

    def store_built(self, processor_id: str, widget: TemplateEditorWidget) -> None:
        self.register_processor(processor_id)
        super().__setitem__(processor_id, widget)

    def built_items(self) -> list[tuple[str, TemplateEditorWidget]]:
        return [(pid, dict.__getitem__(self, pid)) for pid in self._known_ids if dict.__contains__(self, pid)]

    def built_values(self) -> list[TemplateEditorWidget]:
        return [dict.__getitem__(self, pid) for pid in self._known_ids if dict.__contains__(self, pid)]

    def __contains__(self, key: object) -> bool:
        return (key in self._known_set) or super().__contains__(key)

    def __len__(self) -> int:
        return len(self._known_set | set(super().keys()))

    def __iter__(self) -> Iterator[str]:
        seen: set[str] = set()
        for pid in self._known_ids:
            seen.add(pid)
            yield pid
        for pid in super().keys():
            if pid not in seen:
                yield pid

    def keys(self) -> Any:
        return KeysView(self)

    def __getitem__(self, key: str) -> TemplateEditorWidget:
        if key in self._known_set and not super().__contains__(key):
            self._on_materialize(f"daw_processors.{key}")
        return super().__getitem__(key)

    def get(self, key: str, default: Any = None) -> Any:
        if key in self._known_set and not super().__contains__(key):
            self._on_materialize(f"daw_processors.{key}")
        return super().get(key, default)

    def items(self) -> Any:
        for pid in list(self._known_ids):
            if not super().__contains__(pid):
                self._on_materialize(f"daw_processors.{pid}")
        return super().items()

    def values(self) -> Any:
        for pid in list(self._known_ids):
            if not super().__contains__(pid):
                self._on_materialize(f"daw_processors.{pid}")
        return super().values()


class LazyConfigPageBook:
    """Populates a Config tree eagerly and constructs each section's page strictly on demand."""

    def __init__(
        self,
        tree: QTreeWidget,
        stack: LazyStackedWidget,
        *,
        preset_provider: Callable[[], dict[str, Any]],
        on_section_built: Callable[[str, QTreeWidgetItem, QWidget, list[tuple[str, QWidget]], TemplateEditorWidget | None], None],
        on_reset: Callable[[str, QWidget], None] | None = None,
        session_local: bool = False,
    ) -> None:
        self._tree = tree
        self._stack = stack
        self._preset_provider = preset_provider
        self._on_section_built = on_section_built
        self._on_reset = on_reset
        self._session_local = session_local

        self.page_index: dict[int, int] = {}
        self.items_by_key: dict[str, QTreeWidgetItem] = {}
        self.item_keys: dict[int, str] = {}
        self.widgets = LazySectionMap(self.materialize_section)
        self.daw_custom_widgets = LazyCustomWidgetMap(self.materialize_section)

        self._specs_by_key: dict[str, _LazySectionSpec] = {}
        self._specs_by_index: dict[int, _LazySectionSpec] = {}
        self._built_sections: set[str] = set()
        self._building_sections: set[str] = set()

        self._stack.set_materializer(self.materialize_index)
        self._populate_tree()

    @property
    def built_section_count(self) -> int:
        return len(self._built_sections)

    def is_section_built(self, section_key: str) -> bool:
        return section_key in self._built_sections

    def materialize_index(self, index: int) -> None:
        spec = self._specs_by_index.get(index)
        if spec is not None:
            self.materialize_section(spec.section_key)

    def materialize_item(self, item: QTreeWidgetItem | None) -> None:
        if item is None:
            return
        key = self.item_keys.get(id(item))
        if key is not None:
            self.materialize_section(key)

    def materialize_all(self) -> None:
        for key in tuple(self._specs_by_key):
            self.materialize_section(key)

    def materialize_section(self, section_key: str) -> None:
        if section_key in self._built_sections or section_key in self._building_sections:
            return
        spec = self._specs_by_key.get(section_key)
        if spec is None:
            return
        self._building_sections.add(section_key)
        try:
            page, section_widgets, custom = self._build_spec(spec)
            if spec.params is not None:
                self.widgets.store_built(section_key, section_widgets)
            if custom is not None and spec.daw_processor_id is not None:
                self.daw_custom_widgets.store_built(spec.daw_processor_id, custom)
            self._built_sections.add(section_key)
            self._stack.replace_slot(spec.stack_index, settings_scroll_area(page))
            self._on_section_built(section_key, spec.tree_item, page, section_widgets, custom)
        finally:
            self._building_sections.discard(section_key)

    # ── Tree registration & single-section construction ──────────────────

    def _add_slot(
        self,
        item: QTreeWidgetItem,
        section_key: str,
        *,
        params: list[Any] | None = None,
        placeholder_message: str | None = None,
        daw_processor_id: str | None = None,
        detector_id: str | None = None,
    ) -> None:
        slot_index = self._stack.count()
        self._stack.addWidget(QWidget())
        spec = _LazySectionSpec(
            section_key=section_key,
            tree_item=item,
            stack_index=slot_index,
            params=params,
            placeholder_message=placeholder_message,
            daw_processor_id=daw_processor_id,
            detector_id=detector_id,
        )
        self._specs_by_key[section_key] = spec
        self._specs_by_index[slot_index] = spec
        self.page_index[id(item)] = slot_index
        self.items_by_key[section_key] = item
        self.item_keys[id(item)] = section_key
        if params is not None:
            self.widgets.register_key(section_key)
        if daw_processor_id is not None:
            self.daw_custom_widgets.register_processor(daw_processor_id)

    def _populate_tree(self) -> None:
        from sessionpreplib.config import ANALYSIS_PARAMS, PRESENTATION_PARAMS, REPAIR_PARAMS
        from sessionpreplib.daw_processors.config_specs import default_daw_config_specs
        from sessionpreplib.detectors import default_detectors
        from sessionpreplib.processors import default_processors

        bold = QFont("", -1, QFont.Weight.Bold)

        analysis_item = QTreeWidgetItem(self._tree, ["Analysis"])
        analysis_item.setFont(0, bold)
        self._add_slot(analysis_item, "analysis", params=ANALYSIS_PARAMS)

        det_parent = QTreeWidgetItem(self._tree, ["Detectors"])
        det_parent.setFont(0, bold)
        self._add_slot(det_parent, "_presentation", params=PRESENTATION_PARAMS)
        for det in default_detectors():
            params = det.config_params()
            if not params:
                continue
            child = QTreeWidgetItem(det_parent, [det.name])
            self._add_slot(child, f"detectors.{det.id}", params=params, detector_id=det.id)

        proc_parent = QTreeWidgetItem(self._tree, ["Processors"])
        proc_parent.setFont(0, bold)
        self._add_slot(
            proc_parent,
            "_processors",
            placeholder_message="Select a processor from the tree to configure.",
        )
        for proc in default_processors():
            params = proc.config_params()
            if not params:
                continue
            child = QTreeWidgetItem(proc_parent, [proc.name])
            self._add_slot(child, f"processors.{proc.id}", params=params)
        repair_item = QTreeWidgetItem(proc_parent, ["Corrective processing"])
        self._add_slot(repair_item, "processors.corrective", params=REPAIR_PARAMS)

        daw_parent = QTreeWidgetItem(self._tree, ["DAW Processors"])
        daw_parent.setFont(0, bold)
        self._add_slot(
            daw_parent,
            "_daw_processors",
            placeholder_message="Select a DAW processor from the tree to configure.",
        )
        for dp_id, dp_name, params in default_daw_config_specs():
            if not params:
                continue
            child = QTreeWidgetItem(daw_parent, [dp_name])
            self._add_slot(
                child, f"daw_processors.{dp_id}", params=params, daw_processor_id=dp_id
            )

    def _build_spec(
        self, spec: _LazySectionSpec
    ) -> tuple[QWidget, list[tuple[str, QWidget]], TemplateEditorWidget | None]:
        if spec.params is None:
            return _make_section_placeholder(spec.placeholder_message or ""), [], None

        preset = self._preset_provider()
        prefix = "presentation" if spec.section_key == "_presentation" else spec.section_key
        reset_cb: Callable[[str, QWidget], None] | None = None
        if self._on_reset is not None:
            reset_fn = self._on_reset

            def _reset(key: str, widget: QWidget) -> None:
                reset_fn(f"{prefix}.{key}", widget)

            reset_cb = _reset

        collapsible = (
            frozenset({"PTSL Connection Settings"})
            if spec.section_key == "daw_processors.protools"
            else None
        )
        hidden_keys = (
            frozenset({"default_gain_staging_mode"})
            if (self._session_local and spec.section_key == "analysis")
            else None
        )
        title_overrides = (
            {"Default Gain Staging & Headroom": "DAW Mix Headroom"}
            if (self._session_local and spec.section_key == "analysis")
            else None
        )
        page, section_widgets = _build_param_page(
            spec.params,
            _config_section_values(preset, spec.section_key),
            on_reset=reset_cb,
            collapsible_groups=collapsible,
            hidden_keys=hidden_keys,
            group_title_overrides=title_overrides,
            session_local=self._session_local,
        )
        if spec.section_key == "analysis":
            install_headroom_profile_wiring(section_widgets)
        if spec.detector_id == "stereo_compat":
            install_stereo_compat_wiring(section_widgets)
        custom: TemplateEditorWidget | None = None
        if spec.daw_processor_id is not None:
            dp_cfg = preset.get("daw_processors", {}).get(spec.daw_processor_id, {})
            custom = attach_daw_prefs_widgets(spec.daw_processor_id, page, dp_cfg, section_widgets)
        return page, section_widgets, custom
