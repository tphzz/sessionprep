"""Generic PySide6 widget factory for parameter-spec-driven forms.

Uses shared desktop controls with any object satisfying the ParamSpec protocol.
"""

from __future__ import annotations

import enum
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from decimal import Decimal
from functools import partial
from html import escape
from typing import Any, Protocol, runtime_checkable

from PySide6.QtCore import QEvent, QLocale, QPoint, QRect, QSize, Qt, Signal
from PySide6.QtGui import QIcon, QPainter, QPixmap

from ..controls import FormActionButton, FormBrowseButton, FormDoubleSpinBox, FormSpinBox
from ..icons import icon
from ..theme import COLORS, CONTENT_INSET, argb_to_qcolor as _argb_to_qcolor
from sessionpreplib.param_help import (
    group_param_specs,
    resolve_choice_labels,
    resolve_param_help,
)
from .section_card import CollapsibleSectionCard, SettingsSectionCard
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QStyle,
    QStyleOptionButton,
    QStyleOptionSpinBox,
    QStylePainter,
    QVBoxLayout,
    QWidget,
)


# ---------------------------------------------------------------------------
# ParamSpec protocol  (duck-typed — sessionpreplib.config.ParamSpec satisfies it)
# ---------------------------------------------------------------------------

@runtime_checkable
class ParamSpec(Protocol):  # pylint: disable=too-few-public-methods
    key: str
    label: str
    type: type
    default: Any
    choices: list | None
    min: float | None
    max: float | None
    description: str | None
    widget_hint: str | None   # rendering hint consumed by _build_widget; never read by the library


# ---------------------------------------------------------------------------
# PathPickerMode
# ---------------------------------------------------------------------------

class PathPickerMode(enum.Enum):
    """Controls which QFileDialog variant PathPicker opens."""

    FOLDER    = "folder"      # QFileDialog.getExistingDirectory
    OPEN_FILE = "open_file"   # QFileDialog.getOpenFileName
    SAVE_FILE = "save_file"   # QFileDialog.getSaveFileName


# ---------------------------------------------------------------------------
# ARGB / color helpers
# ---------------------------------------------------------------------------


def _color_swatch_icon(argb: str, size: int = 16) -> QIcon:
    """Create a small square QIcon filled with the given ARGB color."""
    pm = QPixmap(size, size)
    pm.fill(_argb_to_qcolor(argb))
    return QIcon(pm)


# ---------------------------------------------------------------------------
# Widget factory
# ---------------------------------------------------------------------------

# String settings fields are at least this wide, so default values such as
# folder names are fully visible; longer values scroll inside the field.
LINE_EDIT_MIN_WIDTH = 200
LINE_EDIT_MAX_MIN_WIDTH = 360   # beyond this a value scrolls inside its field


def _fit_line_edit(w: QLineEdit) -> None:
    text_width = w.fontMetrics().horizontalAdvance(w.text() or w.placeholderText())
    w.setMinimumWidth(min(max(LINE_EDIT_MIN_WIDTH, text_width + 24), LINE_EDIT_MAX_MIN_WIDTH))


def _decimal_places(value: Any) -> int:
    if value is None:
        return 0
    exponent = Decimal(str(float(value))).as_tuple().exponent
    return max(0, -exponent) if isinstance(exponent, int) else 0


def _spin_decimals(spec: Any, value: Any) -> int:
    refs = (spec.default, spec.min, spec.max, value)
    return max(2, *map(_decimal_places, refs))


_PATH_HINT_MODES = {
    "path_picker_folder": PathPickerMode.FOLDER,
    "path_picker_file": PathPickerMode.OPEN_FILE,
    "path_picker_save": PathPickerMode.SAVE_FILE,
}


def _set_widget_meta(widget: QWidget, name: str, value: Any) -> None:
    """Attach internal param-form metadata to a Qt editor widget."""
    setattr(widget, name, value)


def _build_double_spin_widget(spec: Any, value: Any) -> QDoubleSpinBox:
    w = FormDoubleSpinBox()
    lo = float(spec.min) if spec.min is not None else -999999.0
    hi = float(spec.max) if spec.max is not None else 999999.0
    decimals = _spin_decimals(spec, value)
    w.setDecimals(decimals)
    w.setMinimum(lo)
    w.setMaximum(hi)
    span = hi - lo
    if decimals >= 4:
        w.setSingleStep(10 ** -decimals)
    elif span <= 5:
        w.setSingleStep(0.25)
    elif span <= 20:
        w.setSingleStep(0.5)
    elif span <= 200:
        w.setSingleStep(1.0)
    else:
        w.setSingleStep(5.0)
    w.setValue(float(value) if value is not None else float(spec.default))
    return w


class SliderSpinWidget(QWidget):
    """Inline horizontal QSlider paired with a native Fusion spinbox.

    Hides the slider automatically inside narrow panes (row width < 340 px) and
    ignores mouse-wheel events while unfocused so scrolling forms never mutates values.
    """

    valueChanged = Signal(object)
    _NARROW_HIDE_PX = 340

    def __init__(self, spec: Any, value: Any, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._param_spec = spec
        self._is_float = spec.type in ((int, float), float)
        self._lo = float(spec.min) if spec.min is not None else -100.0
        self._hi = float(spec.max) if spec.max is not None else 100.0
        self._step = self._choose_slider_step(spec)
        self._steps = max(1, int(round((self._hi - self._lo) / self._step)))
        self._syncing = False

        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)

        self.slider = QSlider(Qt.Orientation.Horizontal, self)
        self.slider.setRange(0, self._steps)
        self.slider.setMinimumWidth(84)
        self.slider.setMaximumWidth(150)
        self.slider.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.slider.installEventFilter(self)

        suffix = self._unit_suffix(spec)
        if self._is_float:
            dsb = _build_double_spin_widget(spec, value)
            dsb.setDecimals(1)
            dsb.setLocale(QLocale.c())
            if suffix:
                dsb.setSuffix(suffix)
            self.spin: QSpinBox | QDoubleSpinBox = dsb
        else:
            sb = FormSpinBox(self)
            sb.setMinimum(int(self._lo))
            sb.setMaximum(int(self._hi))
            if suffix:
                sb.setSuffix(suffix)
            sb.setValue(int(value) if value is not None else int(spec.default))
            self.spin = sb
        self.spin.setFixedWidth(92)
        self.spin.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.spin.installEventFilter(self)

        lay.addWidget(self.slider, 1)
        lay.addWidget(self.spin, 0)
        self.setValue(value if value is not None else spec.default)
        self.slider.valueChanged.connect(self._on_slider_changed)
        self.spin.valueChanged.connect(self._on_spin_changed)

    @staticmethod
    def _unit_suffix(spec: Any) -> str:
        label = str(getattr(spec, "label", "") or "")
        if "(dB)" in label:
            return " dB"
        if "(ms)" in label:
            return " ms"
        return ""

    @staticmethod
    def _choose_slider_step(spec: Any) -> float:
        key = str(getattr(spec, "key", ""))
        if "threshold" in key or "fade" in key:
            return 0.5
        if "min_duration" in key:
            return 25.0
        if "pad" in key:
            return 5.0
        hi = float(spec.max) if spec.max is not None else 100.0
        lo = float(spec.min) if spec.min is not None else 0.0
        span = hi - lo
        return 0.5 if spec.type in ((int, float), float) else max(1.0, round(span / 200.0))

    def eventFilter(self, watched: Any, event: QEvent) -> bool:
        if watched in (self.slider, self.spin):
            if event.type() == QEvent.Type.Wheel and not watched.hasFocus():
                event.ignore()
                return True
            if event.type() == QEvent.Type.ShortcutOverride and getattr(event, "key", lambda: None)() == Qt.Key.Key_Space:
                event.accept()
                return True
        if watched is self.parentWidget() and event.type() == QEvent.Type.Resize:
            self._update_narrow_visibility()
        return super().eventFilter(watched, event)

    def showEvent(self, event: Any) -> None:
        super().showEvent(event)
        parent = self.parentWidget()
        if parent is not None:
            parent.installEventFilter(self)
        self._update_narrow_visibility()

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        self._update_narrow_visibility()

    def _update_narrow_visibility(self) -> None:
        parent = self.parentWidget()
        avail = parent.width() if parent is not None and parent.width() > 0 else self.width()
        self.slider.setVisible(avail <= 0 or avail >= self._NARROW_HIDE_PX)

    def value(self) -> int | float:
        return float(self.spin.value()) if self._is_float else int(self.spin.value())

    def setValue(self, val: Any) -> None:
        self._syncing = True
        try:
            num = float(val)
            clamped = max(self._lo, min(self._hi, num))
            if isinstance(self.spin, QDoubleSpinBox):
                self.spin.setValue(clamped)
            else:
                self.spin.setValue(int(round(clamped)))
            pos = int(round((clamped - self._lo) / self._step))
            self.slider.setValue(max(0, min(self._steps, pos)))
        finally:
            self._syncing = False

    def _on_slider_changed(self, pos: int) -> None:
        if self._syncing:
            return
        val = max(self._lo, min(self._hi, self._lo + pos * self._step))
        self._syncing = True
        try:
            if isinstance(self.spin, QDoubleSpinBox):
                self.spin.setValue(round(val, 2))
            else:
                self.spin.setValue(int(round(val)))
        finally:
            self._syncing = False
        self.valueChanged.emit(self.value())

    def _on_spin_changed(self, _val: Any) -> None:
        if self._syncing:
            return
        cur = float(self.spin.value())
        pos = int(round((cur - self._lo) / self._step))
        self._syncing = True
        try:
            self.slider.setValue(max(0, min(self._steps, pos)))
        finally:
            self._syncing = False
        self.valueChanged.emit(self.value())


def _build_widget(
    spec: Any,
    value: Any,
    *,
    reset_to_preset: Callable[[QWidget], None] | None = None,
    embedded_path_picker: bool = False,
) -> QWidget:
    """Create an appropriate input widget for a ParamSpec and set its value."""
    hint = getattr(spec, "widget_hint", None)
    if hint in _PATH_HINT_MODES:
        picker = PathPicker(
            spec,
            mode=_PATH_HINT_MODES[hint],
            reset_to_preset=reset_to_preset,
            embedded_in_row=embedded_path_picker,
        )
        _set_widget_value(picker, value)
        return picker
    if hint == "slider" and spec.type in (int, float, (int, float)):
        return SliderSpinWidget(spec, value)

    if spec.choices is not None:
        combo = QComboBox()
        choice_labels = resolve_choice_labels(spec)
        for c in spec.choices:
            combo.addItem(choice_labels.get(c, str(c)), c)
        idx = combo.findData(value)
        if idx >= 0:
            combo.setCurrentIndex(idx)
        w: QWidget = combo
    elif spec.type is bool:
        chk = QCheckBox()
        chk.setChecked(bool(value))
        w = chk
    elif spec.type is int:
        sb = FormSpinBox()
        sb.setMinimum(int(spec.min) if spec.min is not None else -999999)
        sb.setMaximum(int(spec.max) if spec.max is not None else 999999)
        sb.setValue(int(value) if value is not None else int(spec.default))
        w = sb
    elif spec.type in ((int, float), float):
        w = _build_double_spin_widget(spec, value)
    elif spec.type is list:
        le = QLineEdit()
        le.setText(", ".join(str(x) for x in value) if isinstance(value, list) else (str(value) if value else ""))
        le.setPlaceholderText("comma-separated values")
        _fit_line_edit(le)
        w = le
    else:
        le = QLineEdit()
        le.setText(str(value) if value is not None else "")
        _fit_line_edit(le)
        w = le
    _set_widget_meta(w, "_param_spec", spec)
    return w


def _set_widget_value(widget: QWidget, value: Any) -> None:
    """Set a widget's value programmatically."""
    if isinstance(widget, PathPicker):   # checked before QLineEdit (PathPicker contains one)
        widget.set_value(str(value) if value is not None else "")
        return
    if isinstance(widget, SliderSpinWidget):
        widget.setValue(value)
        return
    if isinstance(widget, QComboBox):
        idx = widget.findData(value)
        if idx >= 0:
            widget.setCurrentIndex(idx)
    elif isinstance(widget, QCheckBox):
        widget.setChecked(bool(value))
    elif isinstance(widget, QSpinBox):
        widget.setValue(int(value))
    elif isinstance(widget, QDoubleSpinBox):
        widget.setDecimals(_spin_decimals(getattr(widget, "_param_spec", None), value))
        widget.setValue(float(value))
    elif isinstance(widget, QLineEdit):
        if isinstance(value, list):
            widget.setText(", ".join(str(x) for x in value))
        else:
            widget.setText(str(value) if value is not None else "")


def _read_widget(widget: QWidget) -> Any:
    """Read the current value from a widget created by _build_widget."""
    if isinstance(widget, PathPicker):   # checked before QLineEdit (PathPicker contains one)
        return widget.value()
    if isinstance(widget, SliderSpinWidget):
        return widget.value()
    spec = getattr(widget, "_param_spec", None)
    if isinstance(widget, QComboBox):
        return widget.currentData()
    if isinstance(widget, QCheckBox):
        return widget.isChecked()
    if isinstance(widget, QSpinBox):
        return widget.value()
    if isinstance(widget, QDoubleSpinBox):
        return widget.value()
    if isinstance(widget, QLineEdit):
        text = widget.text().strip()
        if spec is not None and spec.type is list:
            if not text:
                return []
            return [s.strip() for s in text.split(",") if s.strip()]
        return text
    return None


# ---------------------------------------------------------------------------
# Tooltip / subtext builders
# ---------------------------------------------------------------------------

def _type_label(t: Any) -> str:
    """Human-readable type name."""
    if isinstance(t, tuple):
        return " or ".join(x.__name__ for x in t)
    return t.__name__


_BUILT_IN = object()


def _reference(spec: Any, preset_value: Any) -> tuple[str, Any]:
    if preset_value is _BUILT_IN:
        return "Default", spec.default
    return "Preset", "(empty)" if preset_value == "" else preset_value


def _format_choice_list(spec: Any) -> str:
    labels = resolve_choice_labels(spec)
    if labels:
        return ", ".join(f"{labels[c]} ({c})" if c in labels else str(c) for c in spec.choices)
    return ", ".join(str(c) for c in spec.choices)


def _format_ref_value(spec: Any, value: Any) -> str:
    if isinstance(value, (list, tuple)):
        return "(none)" if not value else ", ".join(str(v) for v in value)
    labels = resolve_choice_labels(spec)
    if labels:
        try:
            if value in labels:
                return labels[value]
        except TypeError:
            pass
    return str(value)


def _build_tooltip(spec: Any, *, preset_value: Any = _BUILT_IN) -> str:
    """Build a concise 2-line behavioral hover tooltip with reference value."""
    help_info = resolve_param_help(spec)
    title = escape(str(spec.label or spec.key))
    summary = escape(help_info.summary)
    ref_label, ref_value = _reference(spec, preset_value)
    shown = ref_value if ref_value == "(empty)" else _format_ref_value(spec, ref_value)
    return (
        f"<b>{title}</b><br/>{summary}<br/>"
        f"<span style='color:{COLORS['metadata']};'>{ref_label}: "
        f"<b>{escape(str(shown))}</b> &nbsp;&bull;&nbsp; "
        "Click ? or press F1 for details</span>"
    )


def _build_subtext(spec: Any, *, preset_value: Any = _BUILT_IN) -> str:
    """Return empty string in Preferences (summary lives in tooltip/Help) or Preset ref in Session Config."""
    if preset_value is _BUILT_IN:
        return ""
    ref_label, ref_value = _reference(spec, preset_value)
    shown = ref_value if value_is_empty(ref_value) else _format_ref_value(spec, ref_value)
    return f"{ref_label}: {shown}"


def value_is_empty(val: Any) -> bool:
    return val == "(empty)"


class _RowHelpButton(QPushButton):
    """Compact round inline ``?`` button (TabFocus only so clicks never leave a blue ring)."""

    def __init__(self, spec: Any, parent: QWidget | None = None) -> None:
        super().__init__("?", parent)
        name = str(getattr(spec, "label", "") or getattr(spec, "key", "setting"))
        self.setObjectName("paramHelpButton")
        self.setFixedSize(22, 22)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip(f"Show help for {name} (F1)")
        self.setAccessibleName(f"Help for {name}")

    def event(self, event) -> bool:
        if event.type() == QEvent.Type.ShortcutOverride and event.key() == Qt.Key.Key_Space:
            event.accept()
            return True
        return super().event(event)

    def keyPressEvent(self, event) -> None:
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.click()
            event.accept()
            return
        super().keyPressEvent(event)


class ConfigResetButton(FormActionButton):
    """Let focused reset buttons use Space even in the playback window."""

    def event(self, event):
        if event.type() == QEvent.ShortcutOverride and event.key() == Qt.Key_Space:
            event.accept()
            return True
        return super().event(event)


class _FieldResetButton(ConfigResetButton):
    """Paint a compact face while the full button stays available to input."""

    def __init__(self, companion: QWidget):
        super().__init__()
        self._companion = companion
        self.setIcon(icon("reset"))
        self.setIconSize(QSize(16, 16))
        self.setFixedWidth(32)
        self.setMinimumHeight(32)

    def sizeHint(self) -> QSize:
        companion = self._companion
        height = companion.sizeHint().height()
        if isinstance(companion, QAbstractSpinBox):
            height -= 2 * self._spin_frame_width()
        elif isinstance(companion, QCheckBox):
            height = 24
        return QSize(32, max(self.minimumHeight(), height))

    def minimumSizeHint(self) -> QSize:
        return self.sizeHint()

    def paintEvent(self, _event):
        companion = self._companion
        top = companion.y() - self.y()
        option = QStyleOptionButton()
        self.initStyleOption(option)
        if isinstance(companion, QAbstractSpinBox):
            self._paint_spin_box_face(option, top)
            return
        if isinstance(companion, QCheckBox):
            check = QStyleOptionButton()
            companion.initStyleOption(check)
            indicator = companion.style().subElementRect(
                QStyle.SE_CheckBoxIndicator, check, companion
            )
            height = 24
            top += indicator.y() + (indicator.height() - height) // 2
        else:
            height = min(companion.height(), self.height())
            top += (companion.height() - height) // 2
        option.rect = QRect(0, top, self.width(), height)
        with QStylePainter(self) as painter:
            painter.drawControl(QStyle.ControlElement.CE_PushButton, option)

    def _paint_spin_box_face(self, option: QStyleOptionButton, top: int) -> None:
        spin_box = self._companion
        # Fusion places a locally painted spin frame on the form. Use the same
        # raster origin and truncate the logical height of the rounded pixmap.
        scale = self.devicePixelRatioF()
        surface = QPixmap(QSize(self.width(), spin_box.height()) * scale)
        surface.setDevicePixelRatio(scale)
        surface.fill(Qt.GlobalColor.transparent)

        spin_option = QStyleOptionSpinBox()
        if isinstance(spin_box, QAbstractSpinBox):
            spin_box.initStyleOption(spin_option)
        style = spin_box.style()
        frame = style.subControlRect(QStyle.ComplexControl.CC_SpinBox, spin_option, QStyle.SubControl.SC_SpinBoxFrame, spin_box)
        frame.setHeight(min(frame.height(), int(surface.deviceIndependentSize().height())))
        inset = self._spin_frame_width(spin_option)
        frame = frame.adjusted(0, inset, 0, -inset)
        height = min(frame.height(), self.height())
        option.rect = QRect(0, frame.y() + (frame.height() - height) // 2, self.width(), height)

        style_painter = QStylePainter(surface, self)
        try:
            style_painter.drawControl(QStyle.ControlElement.CE_PushButton, option)
        finally:
            style_painter.end()
        with QPainter(self) as painter:
            painter.drawPixmap(QPoint(0, top), surface)

    def _spin_frame_width(self, option=None) -> int:
        companion = self._companion
        return companion.style().pixelMetric(QStyle.PixelMetric.PM_DefaultFrameWidth, option, companion)


def _set_param_reference(
    spec: Any, editor: QWidget, label: QLabel, subtext: QLabel, reset: QPushButton,
    *, preset_value: Any = _BUILT_IN, target: QWidget | None = None,
) -> None:
    tooltip = _build_tooltip(spec, preset_value=preset_value)
    for widget in (editor, label, subtext):
        widget.setToolTip(tooltip)
    owner = target if target is not None else editor
    row_container = getattr(owner, "_param_row_container", None)
    if isinstance(row_container, QWidget):
        row_container.setToolTip(tooltip)
    sub_text = _build_subtext(spec, preset_value=preset_value)
    subtext.setText(sub_text)
    subtext.setVisible(bool(sub_text))
    ref_label, ref_value = _reference(spec, preset_value)
    _set_widget_meta(owner, "_param_ref_label", ref_label)
    _set_widget_meta(owner, "_param_ref_value", spec.default if preset_value is _BUILT_IN else preset_value)
    name = spec.label or spec.key
    if preset_value is _BUILT_IN:
        reset.setAccessibleName(f"Reset {name} to default")
        value = "empty" if spec.default == "" else _format_ref_value(spec, spec.default)
        reset.setToolTip(f"<p>Reset to default ({escape(str(value))})</p>")
    else:
        reset.setAccessibleName(f"Use preset value for {name}")
        shown = ref_value if ref_value == "(empty)" else _format_ref_value(spec, ref_value)
        reset.setToolTip(f"<p>Use preset value for {escape(name)}<br/>{escape(str(shown))}</p>")


# ---------------------------------------------------------------------------
# PathPicker — self-contained path / file picker widget
# ---------------------------------------------------------------------------

class PathPicker(QWidget):
    """Generic path/file picker row driven by a ParamSpec.

    Renders a bold label, a ``QLineEdit``, a Browse button, and a reset
    button.  When *show_recursive* is ``True`` and *mode* is ``FOLDER`` an
    "Include subfolders" checkbox is appended below the input row.  A grey
    description subtext mirrors the style of ``_build_param_page`` rows,
    making the widget a visual drop-in for any form built with this module.

    This class depends on the shared GUI icon helper, not sessionpreplib.

    Parameters
    ----------
    spec:
        ``ParamSpec`` providing *key*, *label*, *description*, and *default*.
    mode:
        Which ``QFileDialog`` variant the Browse button opens.
    file_filter:
        Qt filter string (e.g. ``"Audio (*.wav *.flac);;All (*.*)"``).
        Only meaningful for ``OPEN_FILE`` / ``SAVE_FILE`` modes.
    show_recursive:
        When ``True`` and *mode* is ``FOLDER``, adds an
        "Include subfolders" ``QCheckBox`` below the input row.
    """

    #: Emitted whenever the path text changes (browse, clear, or manual edit).
    path_changed = Signal(str)

    def __init__(
        self,
        spec: Any,
        *,
        mode: PathPickerMode = PathPickerMode.FOLDER,
        file_filter: str = "",
        show_recursive: bool = False,
        reset_to_preset: Callable[[QWidget], None] | None = None,
        embedded_in_row: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._spec = spec
        self._param_spec = spec
        self._mode = mode
        self._file_filter = file_filter
        self._show_recursive = show_recursive
        self._reset_to_preset = reset_to_preset
        self._embedded_in_row = embedded_in_row
        self._line_edit: QLineEdit
        self._browse_btn: FormBrowseButton
        self._reset_btn: _FieldResetButton
        self._recursive_cb: QCheckBox | None = None
        self._build_ui()

    # ── Public API ────────────────────────────────────────────────────

    def value(self) -> str:
        """Return the current path text (stripped)."""
        return self._line_edit.text().strip()

    def set_value(self, path: str) -> None:
        """Set the path text and emit :attr:`path_changed`."""
        self._line_edit.setText(path)
        self.path_changed.emit(path)

    def recursive(self) -> bool:
        """Return the "Include subfolders" checkbox state.

        Always returns ``False`` when *show_recursive* was not set.
        """
        return self._recursive_cb.isChecked() if self._recursive_cb else False

    def set_recursive(self, on: bool) -> None:
        """Set the "Include subfolders" checkbox state."""
        if self._recursive_cb:
            self._recursive_cb.setChecked(on)

    # ── Private ───────────────────────────────────────────────────────

    def _build_ui(self) -> None:
        spec = self._spec
        placeholder = "" if spec.default else "(system default)"

        self._line_edit = QLineEdit()
        self._line_edit.setMinimumWidth(100)
        self._line_edit.setPlaceholderText(placeholder)
        self._line_edit.textEdited.connect(self._on_text_edited)

        browse_btn = FormBrowseButton()
        browse_btn.setToolTip("Open file browser")
        browse_btn.clicked.connect(self._browse)
        self._browse_btn = browse_btn

        reset_btn = _FieldResetButton(browse_btn)
        reset_btn.clicked.connect(self._reset_path)
        self._reset_btn = reset_btn

        input_row = QHBoxLayout()
        input_row.setContentsMargins(0, 0, 0, 0)
        input_row.setSpacing(6)
        name_lbl: QLabel | None = None
        if not self._embedded_in_row:
            name_lbl = QLabel(f"<b>{escape(str(spec.label))}</b>")
            input_row.addWidget(name_lbl, 0)
        input_row.addWidget(self._line_edit, 1)
        input_row.addWidget(browse_btn)
        input_row.addWidget(reset_btn)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(3)
        outer.addLayout(input_row)

        if self._show_recursive and self._mode is PathPickerMode.FOLDER:
            self._recursive_cb = QCheckBox("Include subfolders")
            outer.addWidget(self._recursive_cb)

        self._param_row_container = self
        self._param_row_layout = outer
        if not self._embedded_in_row:
            assert name_lbl is not None
            sub = QLabel()
            sub.setObjectName("paramRowSubtext")
            sub.setTextFormat(Qt.TextFormat.PlainText)
            sub.setWordWrap(True)
            outer.addWidget(sub)
            self._set_param_reference = partial(
                _set_param_reference, spec, self._line_edit, name_lbl, sub, reset_btn, target=self)
            self._set_param_reference()

    def _reset_path(self) -> None:
        if self._reset_to_preset is None:
            self.set_value(self._spec.default)
        else:
            self._reset_to_preset(self)

    def _browse(self) -> None:
        start = self.value() or ""
        path = ""
        if self._mode is PathPickerMode.FOLDER:
            path = QFileDialog.getExistingDirectory(
                self, f"Select {self._spec.label}", start,
                QFileDialog.Option.ShowDirsOnly,
            )
        elif self._mode is PathPickerMode.OPEN_FILE:
            path, _ = QFileDialog.getOpenFileName(
                self, f"Select {self._spec.label}", start, self._file_filter,
            )
        elif self._mode is PathPickerMode.SAVE_FILE:
            path, _ = QFileDialog.getSaveFileName(
                self, f"Select {self._spec.label}", start, self._file_filter,
            )
        if path:
            self.set_value(path)

    def _on_text_edited(self, text: str) -> None:
        self.path_changed.emit(text.strip())


# ---------------------------------------------------------------------------
# Page builder
# ---------------------------------------------------------------------------

SETTINGS_PAGE_MARGIN = CONTENT_INSET


def _build_param_row(
    spec: Any,
    val: Any,
    *,
    reset_to_preset: Callable[[QWidget], None] | None = None,
) -> tuple[QWidget, QWidget]:
    """Build one compact selectable parameter row widget and return ``(row_container, editor)``."""
    w = _build_widget(spec, val, reset_to_preset=reset_to_preset, embedded_path_picker=True)
    reference = val if reset_to_preset is not None else _BUILT_IN

    row_container = QFrame()
    row_container.setObjectName("paramRowContainer")
    row_container.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
    row_container.setProperty("selectedRow", False)
    param_box = QVBoxLayout(row_container)
    param_box.setContentsMargins(6, 4, 6, 4)
    param_box.setSpacing(2)

    row = QHBoxLayout()
    row.setContentsMargins(0, 0, 0, 0)
    row.setSpacing(6)
    name_label = QLabel(f"<b>{escape(str(spec.label))}</b>", row_container)
    name_label.setObjectName("paramRowName")
    help_btn = _RowHelpButton(spec, row_container)
    row.addWidget(name_label, 0)
    row.addWidget(help_btn, 0)
    w.setParent(row_container)

    if isinstance(w, PathPicker):
        row.addWidget(w, 1)
        reset_btn: QPushButton = w._reset_btn
    else:
        row.addStretch(1)
        row.addWidget(w, 0)
        reset_companion = w.spin if isinstance(w, SliderSpinWidget) else w
        reset_btn = _FieldResetButton(reset_companion)
        reset_btn.setParent(row_container)
        reset = (
            partial(_set_widget_value, w, spec.default)
            if reset_to_preset is None
            else partial(reset_to_preset, w)
        )
        reset_btn.clicked.connect(lambda _checked=False, action=reset: action())
        row.addWidget(reset_btn, 0)
    param_box.addLayout(row)

    sub_label = QLabel(row_container)
    sub_label.setObjectName("paramRowSubtext")
    sub_label.setTextFormat(Qt.TextFormat.PlainText)
    sub_label.setWordWrap(True)
    param_box.addWidget(sub_label)

    _set_widget_meta(w, "_param_row_widgets", (name_label, sub_label, reset_btn))
    _set_widget_meta(w, "_param_row_container", row_container)
    _set_widget_meta(w, "_param_row_layout", param_box)
    _set_widget_meta(w, "_param_help_button", help_btn)
    editor_target = w._line_edit if isinstance(w, PathPicker) else w
    set_ref = partial(
        _set_param_reference, spec, editor_target, name_label, sub_label, reset_btn, target=w
    )
    _set_widget_meta(w, "_set_param_reference", set_ref)
    set_ref(preset_value=reference)
    return row_container, w


def build_locked_param_row(
    spec: Any,
    *,
    daw_name: str,
    fixed_value_text: str | None = None,
    session_local: bool = False,
) -> tuple[QWidget, QWidget]:
    """Build a Fusion-aligned row for a DAW-architecture-fixed setting with active ``?`` help."""
    row_container = QFrame()
    row_container.setObjectName("paramRowContainer")
    row_container.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
    row_container.setProperty("selectedRow", False)
    param_box = QVBoxLayout(row_container)
    param_box.setContentsMargins(6, 4, 6, 4)
    param_box.setSpacing(2)

    row = QHBoxLayout()
    row.setContentsMargins(0, 0, 0, 0)
    row.setSpacing(6)
    name_label = QLabel(f"<b>{escape(str(spec.label))}</b>", row_container)
    name_label.setObjectName("paramRowName")
    help_btn = _RowHelpButton(spec, row_container)
    fixed_badge = QLabel("Fixed", row_container)
    fixed_badge.setObjectName("paramFixedBadge")
    fixed_badge.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
    fixed_badge.setToolTip(f"Fixed by {daw_name} architecture")
    row.addWidget(name_label, 0, Qt.AlignmentFlag.AlignVCenter)
    row.addWidget(help_btn, 0, Qt.AlignmentFlag.AlignVCenter)
    row.addWidget(fixed_badge, 0, Qt.AlignmentFlag.AlignVCenter)
    row.addStretch(1)

    editor: QWidget
    if spec.type is bool:
        cb = QCheckBox(row_container)
        cb.setChecked(bool(spec.default))
        cb.setEnabled(False)
        editor = cb
    else:
        combo = QComboBox(row_container)
        combo.setProperty("lockedFixed", True)
        text = fixed_value_text if fixed_value_text is not None else str(spec.default)
        combo.addItem(text, spec.default)
        combo.setEnabled(False)
        editor = combo

    _set_widget_meta(editor, "_param_spec", spec)
    reset_btn = _FieldResetButton(editor)
    reset_btn.setParent(row_container)
    reset_btn.setEnabled(False)
    reset_btn.setToolTip(f"Fixed by {daw_name} architecture")
    row.addWidget(editor, 0)
    row.addWidget(reset_btn, 0)
    param_box.addLayout(row)

    sub_label = QLabel(row_container)
    sub_label.setObjectName("paramRowSubtext")
    sub_label.setTextFormat(Qt.TextFormat.PlainText)
    sub_label.setWordWrap(True)
    if session_local:
        sub_label.setText(f"Fixed by {daw_name}")
        sub_label.setVisible(True)
    else:
        sub_label.setVisible(False)
    param_box.addWidget(sub_label)

    tooltip = _build_tooltip(spec, preset_value=_BUILT_IN)
    for target_w in (row_container, name_label, editor, sub_label):
        target_w.setToolTip(tooltip)
    _set_widget_meta(editor, "_param_row_widgets", (name_label, sub_label, reset_btn))
    _set_widget_meta(editor, "_param_row_container", row_container)
    _set_widget_meta(editor, "_param_row_layout", param_box)
    _set_widget_meta(editor, "_param_help_button", help_btn)
    _set_widget_meta(editor, "_param_ref_label", f"Fixed by {daw_name}")
    _set_widget_meta(editor, "_param_ref_value", fixed_value_text if fixed_value_text is not None else spec.default)
    return row_container, editor


@dataclass
class HiddenParamStore:
    """Preserves ``gui_hidden`` parameter values across Preferences load/save cycles."""

    specs: tuple[Any, ...]
    values: dict[str, Any] = field(default_factory=dict)

    def load(self, section_values: Mapping[str, Any]) -> None:
        for spec in self.specs:
            self.values[spec.key] = section_values.get(spec.key, spec.default)

    def dump(self) -> dict[str, Any]:
        return {spec.key: self.values.get(spec.key, spec.default) for spec in self.specs}


def _build_param_page(
    params: list[Any],
    values: dict[str, Any],
    *,
    on_reset: Callable[[str, QWidget], None] | None = None,
    collapsible_groups: frozenset[str] | set[str] | None = None,
    hidden_keys: frozenset[str] | set[str] | None = None,
    group_title_overrides: Mapping[str, str] | None = None,
    session_local: bool = False,
) -> tuple[QWidget, list[tuple[str, QWidget]]]:
    """Build a grouped section-card form page for a list of ParamSpecs.

    Parameters with ``gui_hidden=True`` or listed in *hidden_keys* are omitted from the
    rendered UI and tracked in a :class:`HiddenParamStore` so saved preset values survive
    round-trip.  Returns ``(page_widget, [(key, widget), ...])``
    """
    page = QWidget()
    outer = QVBoxLayout(page)
    outer.setContentsMargins(
        SETTINGS_PAGE_MARGIN, SETTINGS_PAGE_MARGIN, SETTINGS_PAGE_MARGIN, SETTINGS_PAGE_MARGIN
    )
    outer.setSpacing(10)
    extra_hidden = hidden_keys or frozenset()
    visible_params = [
        p for p in params if not getattr(p, "gui_hidden", False) and p.key not in extra_hidden
    ]
    hidden_params = [
        p for p in params if getattr(p, "gui_hidden", False) or p.key in extra_hidden
    ]
    hidden_store = HiddenParamStore(tuple(hidden_params))
    hidden_store.load(values)

    widgets: list[tuple[str, QWidget]] = []
    section_cards: dict[str, SettingsSectionCard] = {}
    collapsible = collapsible_groups or ()
    title_overrides = group_title_overrides or {}

    for group_title, group_specs in group_param_specs(visible_params):
        display_title = title_overrides.get(group_title, group_title)
        card: SettingsSectionCard
        if display_title in collapsible or group_title in collapsible:
            card = CollapsibleSectionCard(display_title, expanded=True, parent=page)
        else:
            card = SettingsSectionCard(display_title, parent=page)
        for spec in group_specs:
            val = values.get(spec.key, spec.default)
            reset_to_preset = partial(on_reset, spec.key) if on_reset is not None else None
            row_container, editor = _build_param_row(spec, val, reset_to_preset=reset_to_preset)
            if hidden_params:
                _set_widget_meta(editor, "_section_hidden_store", hidden_store)
            card.add_row(row_container)
            widgets.append((spec.key, editor))
        outer.addWidget(card)
        section_cards[display_title] = card
        if display_title != group_title:
            section_cards[group_title] = card

    page._section_cards = section_cards  # type: ignore[attr-defined]
    page._hidden_param_store = hidden_store  # type: ignore[attr-defined]
    page._session_local = session_local  # type: ignore[attr-defined]
    outer.addStretch()
    return page, widgets


# ---------------------------------------------------------------------------
# Output folder validation
# ---------------------------------------------------------------------------

_WINDOWS_RESERVED = frozenset(
    ["CON", "PRN", "AUX", "NUL"]
    + [f"COM{i}" for i in range(1, 10)]
    + [f"LPT{i}" for i in range(1, 10)]
)
_ILLEGAL_CHARS = frozenset('<>:"|?*')


def sanitize_output_folder(name: str) -> str | None:
    """Validate and clean an output folder name.

    Returns the stripped name on success, or ``None`` if invalid.
    Rejects empty strings, path traversals, separators, illegal Windows
    characters, control characters, and reserved names.
    """
    name = name.strip()
    if not name:
        return None
    if ".." in name:
        return None
    if "/" in name or "\\" in name:
        return None
    if any(c in _ILLEGAL_CHARS for c in name):
        return None
    if any(ord(c) < 32 for c in name):
        return None
    if name.upper() in _WINDOWS_RESERVED:
        return None
    return name


def _set_param_row_enabled(widget: QWidget, enabled: bool) -> None:
    """Enable or disable a parameter widget together with its companion row widgets."""
    widget.setEnabled(enabled)
    for companion in getattr(widget, "_param_row_widgets", ()):
        companion.setEnabled(enabled)
