"""On-demand Right Help Dock and narrow-pane (< 900 px) floating Popover for settings."""

from __future__ import annotations

from html import escape
from typing import Any

from PySide6.QtCore import QPoint, QSize, Qt, Signal
from PySide6.QtGui import QFont, QGuiApplication, QKeySequence, QShortcut, QTextOption
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from sessionpreplib.param_help import (
    group_param_specs,
    impact_scope_label,
    resolve_choice_labels,
    resolve_impact_scope,
    resolve_param_help,
)

from ..help_window import HelpHeaderToolButton
from ..icons import icon
from ..theme import COLORS, MONO_FONT_FAMILY

HELP_DOCK_WIDTH = 340
HELP_POPOVER_WIDTH = 340
HELP_POPOVER_HEIGHT = 440

_SCOPE_PILL_STYLES: dict[str, tuple[str, str, str]] = {
    "phase1": (COLORS["attention"], "#332919", "#5c4924"),
    "phase2": (COLORS["information"], "#1e2a38", "#304f6e"),
    "phase3": (COLORS["hints"], "#1b2f31", "#2c5457"),
    "new_session": ("#b8c4d0", "#252a30", "#3e4854"),
    "display": (COLORS["metadata"], "#2b2b2b", "#454545"),
    "restart": (COLORS["attention"], "#332919", "#5c4924"),
}

_PANEL_STYLE = f"""
    QFrame#paramHelpPanel {{
        background-color: {COLORS["surface"]};
        border: 1px solid {COLORS["border"]};
        border-radius: 3px;
    }}
    QFrame#paramHelpPanel[detachedWindow="true"] {{
        border: 0;
        border-radius: 0;
    }}
    QFrame#paramHelpHeader {{
        background-color: {COLORS["surface"]};
        border: 0;
        border-bottom: 1px solid {COLORS["border"]};
    }}
    QTextBrowser#paramHelpBrowser {{
        background-color: {COLORS["surface"]};
        color: {COLORS["text"]};
        border: 0;
    }}
    QToolButton#paramHelpDetach, QToolButton#paramHelpClose {{
        background: transparent;
        border: 1px solid transparent;
        border-radius: 3px;
        padding: 0;
    }}
    QToolButton#paramHelpDetach:hover, QToolButton#paramHelpClose:hover {{
        background-color: {COLORS["accent"]};
    }}
    QToolButton#paramHelpDetach[keyboardFocus="true"]:focus,
    QToolButton#paramHelpClose[keyboardFocus="true"]:focus {{
        border-color: {COLORS["information"]};
    }}
"""


def _format_type_name(spec_type: Any) -> str:
    if isinstance(spec_type, tuple):
        return " / ".join(t.__name__ for t in spec_type)
    return getattr(spec_type, "__name__", str(spec_type))


def _format_value_display(spec: Any, value: Any) -> str:
    if value == "":
        return "(empty)"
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


_MAX_INLINE_PILLS_CHARS = 32
_MAX_NOWRAP_PILL_CHARS = 28


def _pill_cell_html(
    text: str,
    fg: str,
    bg: str,
    border: str,
    *,
    allow_wrap: bool = False,
) -> str:
    wrap_css = "white-space:normal;" if allow_wrap else "white-space:nowrap;"
    return (
        f'<td style="color:{fg}; background-color:{bg}; '
        f'border:1px solid {border}; padding:2px 7px; font-size:8.5pt; {wrap_css}">'
        f"{escape(text)}</td>"
    )


def _render_pills_row_html(pills: list[tuple[str, str, str, str]]) -> str:
    if not pills:
        return ""
    if len(pills) == 1:
        text, fg, bg, border = pills[0]
        return (
            '<table cellspacing="0" cellpadding="0" style="margin:0 0 10px 0; border-collapse:separate;">'
            f'<tr>{_pill_cell_html(text, fg, bg, border, allow_wrap=True)}</tr></table>'
        )
    total_chars = sum(len(text) for text, *_ in pills)
    max_pill = max(len(text) for text, *_ in pills)
    if total_chars <= _MAX_INLINE_PILLS_CHARS and max_pill <= _MAX_NOWRAP_PILL_CHARS:
        cells: list[str] = []
        for idx, (text, fg, bg, border) in enumerate(pills):
            if idx > 0:
                cells.append('<td width="6" style="border:none;"></td>')
            cells.append(_pill_cell_html(text, fg, bg, border, allow_wrap=False))
        return (
            '<table cellspacing="0" cellpadding="0" style="margin:0 0 10px 0; border-collapse:separate;">'
            f'<tr>{"".join(cells)}</tr></table>'
        )
    stacked: list[str] = []
    for idx, (text, fg, bg, border) in enumerate(pills):
        margin_bottom = "10px" if idx == len(pills) - 1 else "5px"
        stacked.append(
            f'<table cellspacing="0" cellpadding="0" style="margin:0 0 {margin_bottom} 0; border-collapse:separate;">'
            f'<tr>{_pill_cell_html(text, fg, bg, border, allow_wrap=True)}</tr></table>'
        )
    return "".join(stacked)


def _render_options_html(spec: Any, option_effects: dict[Any, str], current_value: Any) -> str:
    labels = resolve_choice_labels(spec)
    rows: list[str] = []
    for choice in spec.choices or []:
        if choice not in option_effects:
            continue
        label = labels.get(choice, str(choice))
        desc = option_effects[choice]
        is_active = choice == current_value
        bg = "#24303e" if is_active else "transparent"
        title_color = COLORS["information"] if is_active else COLORS["heading"]
        tag = f' <span style="color:{COLORS["information"]}; font-size:8pt;">(Active)</span>' if is_active else ""
        rows.append(
            f'<tr style="background-color:{bg};">'
            f'<td style="padding:6px 6px; border-bottom:1px solid {COLORS["accent"]};">'
            f'<div style="color:{title_color}; font-weight:600;">{escape(label)}{tag}</div>'
            f'<div style="color:{COLORS["text"]}; margin-top:2px;">{escape(desc)}</div>'
            f"</td></tr>"
        )
    if not rows:
        return ""
    return (
        f'<p style="color:{COLORS["heading"]}; font-weight:600; margin:12px 0 4px 0;">Options</p>'
        '<table width="100%" cellspacing="0" cellpadding="0" '
        'style="border-collapse:collapse; margin-top:2px;">'
        + "".join(rows)
        + "</table>"
    )


def _render_direction_scale_html(effect_low: str | None, effect_high: str | None) -> str:
    if not effect_low and not effect_high:
        return ""
    low_html = escape(effect_low or "")
    high_html = escape(effect_high or "")
    return (
        f'<p style="color:{COLORS["heading"]}; font-weight:600; margin:12px 0 6px 0;">Effect of value</p>'
        '<table width="100%" cellspacing="0" cellpadding="0" '
        f'style="border-collapse:collapse; background-color:#242424; border:1px solid #3f3f3f;">'
        "<tr>"
        '<td width="50%" valign="top" style="padding:7px 8px; border-right:1px solid #3f3f3f;">'
        f'<div style="color:{COLORS["hints"]}; font-weight:600; font-size:8.5pt;">&larr; Lower</div>'
        f'<div style="color:{COLORS["text"]}; margin-top:3px; font-size:8.5pt;">{low_html}</div>'
        "</td>"
        '<td width="50%" valign="top" style="padding:7px 8px;">'
        f'<div style="color:{COLORS["attention"]}; font-weight:600; font-size:8.5pt;">Higher &rarr;</div>'
        f'<div style="color:{COLORS["text"]}; margin-top:3px; font-size:8.5pt;">{high_html}</div>'
        "</td></tr></table>"
    )


def _render_bullets_html(heading: str, items: tuple[str, ...]) -> str:
    if not items:
        return ""
    rows = "".join(
        f'<div style="margin:0 0 4px 2px; color:{COLORS["text"]};">&bull; {escape(item)}</div>'
        for item in items
    )
    return (
        f'<p style="color:{COLORS["heading"]}; font-weight:600; margin:12px 0 4px 0;">{escape(heading)}</p>'
        f"{rows}"
    )


def _render_interactions_html(items: tuple[str, ...]) -> str:
    if not items:
        return ""
    lines = "".join(
        f'<div style="margin-bottom:4px; color:{COLORS["text"]};">&bull; {escape(item)}</div>'
        for item in items
    )
    return (
        f'<p style="color:{COLORS["heading"]}; font-weight:600; margin:12px 0 6px 0;">Interactions</p>'
        '<table width="100%" cellspacing="0" cellpadding="0" '
        f'style="border-collapse:collapse; background-color:#242b33; border-left:3px solid {COLORS["information"]};">'
        f'<tr><td style="padding:7px 9px; font-size:8.5pt;">{lines}</td></tr></table>'
    )


def _render_tech_footer_html(spec: Any) -> str:
    parts = [f"Key: <code>{escape(str(spec.key))}</code>", f"Type: {escape(_format_type_name(spec.type))}"]
    if spec.min is not None or spec.max is not None:
        min_excl = bool(getattr(spec, "min_exclusive", False))
        max_excl = bool(getattr(spec, "max_exclusive", False))
        if spec.min is not None and spec.max is None and min_excl:
            range_str = f"> {spec.min}"
        elif spec.max is not None and spec.min is None and max_excl:
            range_str = f"< {spec.max}"
        else:
            lo = f">{spec.min}" if (spec.min is not None and min_excl) else (str(spec.min) if spec.min is not None else "\u2212\u221e")
            hi = f"<{spec.max}" if (spec.max is not None and max_excl) else (str(spec.max) if spec.max is not None else "\u221e")
            range_str = f"{lo} \u2013 {hi}"
        parts.append(f"Range: {escape(range_str)}")
    return (
        f'<div style="margin-top:14px; padding-top:8px; border-top:1px solid {COLORS["accent"]}; '
        f'color:{COLORS["metadata"]}; font-size:8pt; font-family:{MONO_FONT_FAMILY};">'
        + " &nbsp;&middot;&nbsp; ".join(parts)
        + "</div>"
    )


def render_param_help_html(
    spec: Any,
    *,
    current_value: Any = None,
    ref_label: str = "Default",
    ref_value: Any = None,
) -> str:
    """Build structured HTML documentation for a single :class:`ParamSpec`."""
    help_info = resolve_param_help(spec)
    scope = resolve_impact_scope(spec)
    scope_text = impact_scope_label(scope)
    fg, bg, border = _SCOPE_PILL_STYLES.get(scope, _SCOPE_PILL_STYLES["display"])

    pills: list[tuple[str, str, str, str]] = []
    if scope_text:
        pills.append((scope_text, fg, bg, border))
    shown_ref = _format_value_display(spec, spec.default if ref_value is None else ref_value)
    pills.append((f"{ref_label}: {shown_ref}", COLORS["text"], "#242424", "#444444"))

    sections = [
        _render_pills_row_html(pills),
        f'<p style="color:{COLORS["heading"]}; font-weight:600; margin:4px 0 4px 0;">What it controls</p>',
        f'<p style="margin:0 0 6px 0; color:{COLORS["text"]};">{escape(help_info.what_it_controls)}</p>',
    ]
    if help_info.option_effects and getattr(spec, "choices", None):
        sections.append(_render_options_html(spec, help_info.option_effects, current_value))
    elif help_info.effect_low or help_info.effect_high:
        sections.append(_render_direction_scale_html(help_info.effect_low, help_info.effect_high))
    sections.append(_render_bullets_html("When to adjust", help_info.when_to_adjust))
    sections.append(_render_interactions_html(help_info.interactions))
    sections.append(_render_tech_footer_html(spec))
    return (
        f'<body style="background-color:{COLORS["surface"]}; color:{COLORS["text"]}; font-size:9.5pt;">'
        + "".join(sections)
        + "</body>"
    )


_STATIC_PAGE_HELP: dict[str, tuple[str, tuple[str, ...]]] = {
    "Colors": (
        "Defines the named color palette shared by track groups, Phase 2 track tints, "
        "DAW folder assignments, and the Pro Tools Color Picker utility.",
        (
            "Double-click any color swatch in the table to open the color picker.",
            "Click a swatch in the Palette Preview grid to jump directly to its table row.",
            "Use Add, Remove, or Reset to Defaults to customize the palette; Group color dropdowns update live.",
        ),
    ),
    "Groups": (
        "Manages named track-group presets used to auto-classify tracks by filename, "
        "apply color coding, link normalization gain across related tracks, and map tracks to DAW folders.",
        (
            "Enable Gain-Linked on stereo pairs or drum close mics so sibling tracks share one uniform gain shift.",
            "Set DAW Target to your DAW template's folder or bus name for automatic Phase 3 routing.",
            "Choose 'contains' (simple keywords) or 'regex' (advanced patterns like kick|snare|tom) in Match to auto-assign incoming tracks on folder open.",
        ),
    ),
}


def render_page_overview_html(
    page_title: str, specs: list[Any], *, is_popover: bool = False
) -> str:
    """Build overview HTML shown when Help is opened before a specific parameter is chosen."""
    if not specs and page_title in _STATIC_PAGE_HELP:
        summary, tips = _STATIC_PAGE_HELP[page_title]
        tips_html = _render_bullets_html("How to use this page", tips)
        return (
            f'<body style="background-color:{COLORS["surface"]}; color:{COLORS["text"]}; font-size:9.5pt;">'
            f'<p style="color:{COLORS["heading"]}; font-weight:600; margin:4px 0 4px 0;">What it controls</p>'
            f'<p style="margin:0 0 6px 0; color:{COLORS["text"]};">{escape(summary)}</p>'
            f"{tips_html}"
            f'<p style="margin-top:12px; color:{COLORS["metadata"]}; font-size:8.5pt;">'
            f"Press <b>Esc</b> to close this panel.</p>"
            f"</body>"
        )
    groups = group_param_specs(specs)
    group_items = "".join(
        f'<div style="margin:0 0 4px 2px;">&bull; <b>{escape(title)}</b> '
        f'<span style="color:{COLORS["metadata"]};">({len(items)})</span></div>'
        for title, items in groups
    )
    list_block = (
        f'<p style="color:{COLORS["heading"]}; font-weight:600; margin:12px 0 4px 0;">Sections on this page</p>'
        f"{group_items}"
        if group_items
        else ""
    )
    tip_text = (
        "Tip: Click the Detach button in the header to keep this Help open while browsing rows. "
        "Press <b>Esc</b> to close."
        if is_popover
        else "Tip: While this Help panel is open, selecting any row switches help automatically. "
        "Press <b>Esc</b> to close."
    )
    return (
        f'<body style="background-color:{COLORS["surface"]}; color:{COLORS["text"]}; font-size:9.5pt;">'
        f'<p style="margin:0 0 8px 0;">Select any setting row and press <b>F1</b> — or click its '
        f"<b>?</b> button — to inspect what it controls, how values affect your mix, and how it "
        f"interacts with other settings.</p>"
        f"{list_block}"
        f'<p style="margin-top:12px; color:{COLORS["metadata"]}; font-size:8.5pt;">'
        f"{tip_text}</p>"
        f"</body>"
    )


class ParamHelpBody(QFrame):
    """Shared header + independently scrolling rich body used by Dock, Popover, and Detached Window."""

    close_requested = Signal()
    detach_requested = Signal()
    reattach_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._detached = False
        self.setObjectName("paramHelpPanel")
        self.setAccessibleName("Setting help")
        self.setProperty("detachedWindow", False)
        self.setStyleSheet(_PANEL_STYLE)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self._build_header())

        self.browser = QTextBrowser(self)
        self.browser.setObjectName("paramHelpBrowser")
        self.browser.setAccessibleName("Setting explanation")
        self.browser.setOpenLinks(False)
        self.browser.setOpenExternalLinks(False)
        self.browser.setWordWrapMode(QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
        self.browser.document().setDocumentMargin(14)
        layout.addWidget(self.browser, 1)

        QWidget.setTabOrder(self.detach_button, self.close_button)
        QWidget.setTabOrder(self.close_button, self.browser)

    def _build_header(self) -> QFrame:
        header = QFrame(self)
        header.setObjectName("paramHelpHeader")
        h_lay = QHBoxLayout(header)
        h_lay.setContentsMargins(14, 10, 10, 10)
        h_lay.setSpacing(8)

        titles = QVBoxLayout()
        titles.setContentsMargins(0, 0, 0, 0)
        titles.setSpacing(2)
        kicker = QLabel("SETTING HELP", header)
        kicker.setStyleSheet(
            f"color:{COLORS['metadata']}; font-size:8pt; font-weight:600; letter-spacing:0.6px;"
        )
        self.title_label = QLabel("", header)
        self.title_label.setTextFormat(Qt.TextFormat.PlainText)
        self.title_label.setWordWrap(True)
        title_font = QFont(self.title_label.font())
        title_font.setWeight(QFont.Weight.DemiBold)
        self.title_label.setFont(title_font)
        self.title_label.setStyleSheet(f"color:{COLORS['heading']};")
        titles.addWidget(kicker)
        titles.addWidget(self.title_label)
        h_lay.addLayout(titles, 1)

        actions = QHBoxLayout()
        actions.setContentsMargins(0, 0, 0, 0)
        actions.setSpacing(4)
        self.detach_button = HelpHeaderToolButton(
            icon_name="detach",
            size=28,
            glyph_size=16,
            object_name="paramHelpDetach",
            tooltip="Detach setting help into a floating window",
            accessible_name="Detach setting help",
            parent=header,
        )
        self.detach_button.clicked.connect(self._on_detach_clicked)
        actions.addWidget(self.detach_button, 0, Qt.AlignmentFlag.AlignTop)

        self.close_button = HelpHeaderToolButton(
            icon_name="close",
            size=28,
            glyph_size=16,
            object_name="paramHelpClose",
            tooltip="Close setting help (Esc)",
            accessible_name="Close setting help",
            parent=header,
        )
        self.close_button.clicked.connect(self.close_requested.emit)
        actions.addWidget(self.close_button, 0, Qt.AlignmentFlag.AlignTop)
        h_lay.addLayout(actions, 0)
        return header

    def _on_detach_clicked(self) -> None:
        if self._detached:
            self.reattach_requested.emit()
        else:
            self.detach_requested.emit()

    def set_detached_ui(self, detached: bool, *, narrow_fallback: bool = False) -> None:
        """Toggle between Docked/Popover header ([Detach][Close]) and Detached header (symbol-only [Re-attach])."""
        self._detached = bool(detached)
        self.close_button.setVisible(not self._detached)
        if self._detached:
            self.detach_button.setIcon(icon("attach"))
            self.detach_button.setIconSize(QSize(16, 16))
            self.detach_button.setAccessibleName("Re-attach setting help")
            self.update_reattach_tooltip(narrow_fallback=narrow_fallback)
        else:
            self.detach_button.setIcon(icon("detach"))
            self.detach_button.setIconSize(QSize(16, 16))
            self.detach_button.setToolTip("Detach setting help into a floating window")
            self.detach_button.setAccessibleName("Detach setting help")
        if bool(self.property("detachedWindow")) != self._detached:
            self.setProperty("detachedWindow", self._detached)
            self.style().unpolish(self)
            self.style().polish(self)
            self.update()

    def update_reattach_tooltip(self, *, narrow_fallback: bool) -> None:
        """Update the symbol-only Re-attach tooltip to disclose narrow (< 900 px) Popover fallback."""
        if not self._detached:
            return
        self.detach_button.setToolTip(
            "Re-attach setting help (opens as popover on narrow panes)"
            if narrow_fallback
            else "Dock setting help back into panel"
        )

    def set_content(self, title: str, html: str, *, preserve_scroll: bool = False) -> None:
        scroll = self.browser.verticalScrollBar().value() if preserve_scroll else 0
        self.title_label.setText(title)
        self.browser.setAccessibleName(f"Help for {title}")
        self.browser.setHtml(html)
        self.browser.verticalScrollBar().setValue(scroll)


class ParamHelpDock(QWidget):
    """Right-side 340 px on-demand Help Dock (hidden by default)."""

    close_requested = Signal()
    detach_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._active_key: str | None = None
        self.setMinimumWidth(280)
        self.setMaximumWidth(360)
        self.setFixedWidth(HELP_DOCK_WIDTH)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 0, 0, 6)
        layout.setSpacing(0)
        self.panel = ParamHelpBody(self)
        self.panel.close_requested.connect(self.close_requested.emit)
        self.panel.detach_requested.connect(self.detach_requested.emit)
        layout.addWidget(self.panel, 1)
        self.hide()

    def keyPressEvent(self, event: Any) -> None:
        if event.key() == Qt.Key.Key_Escape:
            self.close_requested.emit()
            event.accept()
            return
        super().keyPressEvent(event)

    @property
    def active_key(self) -> str | None:
        return self._active_key

    def show_param(
        self,
        spec: Any,
        *,
        current_value: Any = None,
        ref_label: str = "Default",
        ref_value: Any = None,
        preserve_scroll: bool = False,
    ) -> None:
        same_key = self._active_key == str(spec.key)
        self._active_key = str(spec.key)
        html = render_param_help_html(
            spec,
            current_value=current_value,
            ref_label=ref_label,
            ref_value=ref_value,
        )
        self.panel.set_content(
            str(spec.label or spec.key), html, preserve_scroll=(preserve_scroll and same_key)
        )
        self.show()

    def show_overview(self, page_title: str, specs: list[Any]) -> None:
        self._active_key = None
        self.panel.set_content(page_title, render_page_overview_html(page_title, specs))
        self.show()


class ParamHelpPopover(QFrame):
    """Floating screen-clamped Help Popover used automatically on narrow (< 900 px) panes."""

    closed = Signal()
    detach_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent, Qt.WindowType.Popup | Qt.WindowType.FramelessWindowHint)
        self._active_key: str | None = None
        self.setFixedSize(HELP_POPOVER_WIDTH, HELP_POPOVER_HEIGHT)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.panel = ParamHelpBody(self)
        self.panel.close_requested.connect(self.close)
        self.panel.detach_requested.connect(self.detach_requested.emit)
        layout.addWidget(self.panel, 1)

        self._esc = QShortcut(QKeySequence(Qt.Key.Key_Escape), self)
        self._esc.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self._esc.activated.connect(self.close)

    @property
    def active_key(self) -> str | None:
        return self._active_key

    def show_param_near(
        self,
        anchor: QWidget,
        spec: Any,
        *,
        current_value: Any = None,
        ref_label: str = "Default",
        ref_value: Any = None,
    ) -> None:
        self._active_key = str(spec.key)
        html = render_param_help_html(
            spec,
            current_value=current_value,
            ref_label=ref_label,
            ref_value=ref_value,
        )
        self.panel.set_content(str(spec.label or spec.key), html)
        self._position_near(anchor)
        self.show()

    def show_overview_near(self, anchor: QWidget, page_title: str, specs: list[Any]) -> None:
        self._active_key = None
        self.panel.set_content(
            page_title, render_page_overview_html(page_title, specs, is_popover=True)
        )
        self._position_near(anchor)
        self.show()

    def _position_near(self, anchor: QWidget) -> None:
        global_pos = anchor.mapToGlobal(QPoint(0, anchor.height() + 4))
        screen = QGuiApplication.screenAt(global_pos) or QGuiApplication.primaryScreen()
        if screen is not None:
            avail = screen.availableGeometry()
            x = max(avail.left() + 8, min(global_pos.x(), avail.right() - self.width() - 8))
            y = global_pos.y()
            if y + self.height() > avail.bottom() - 8:
                y = max(avail.top() + 8, anchor.mapToGlobal(QPoint(0, 0)).y() - self.height() - 4)
            self.move(x, y)
        else:
            self.move(global_pos)

    def hideEvent(self, event) -> None:
        super().hideEvent(event)
        self.closed.emit()
