"""Grouped section cards and collapsible drawers for Preferences and Session Config."""

from __future__ import annotations

from collections.abc import Sequence

from PySide6.QtCore import QEvent, Qt, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..theme import COLORS

_BADGE_STYLES: dict[str, str] = {
    "muted": (
        f"color: {COLORS['metadata']}; background-color: #323232; "
        "border: 1px solid #484848; border-radius: 3px; padding: 1px 6px; font-size: 8.5pt;"
    ),
    "info": (
        f"color: {COLORS['information']}; background-color: #1f2b38; "
        "border: 1px solid #2e4b66; border-radius: 3px; padding: 1px 6px; font-size: 8.5pt;"
    ),
    "attention": (
        f"color: {COLORS['attention']}; background-color: #302819; "
        "border: 1px solid #594624; border-radius: 3px; padding: 1px 6px; font-size: 8.5pt;"
    ),
}


class SettingsSectionCard(QFrame):
    """Visual card grouping related configuration parameters under one semantic header."""

    def __init__(self, title: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._title = title
        self._row_widgets: list[QWidget] = []
        self._extra_widgets: list[QWidget] = []
        self._subsection_dividers: list[tuple[QWidget, tuple[QWidget, ...]]] = []
        self.setObjectName("settingsSectionCard")

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        self._header = self._build_header(title)
        outer.addWidget(self._header)

        self.body = QWidget(self)
        self.body.setObjectName("settingsSectionBody")
        self.body_layout = QVBoxLayout(self.body)
        self.body_layout.setContentsMargins(6, 6, 6, 8)
        self.body_layout.setSpacing(4)
        outer.addWidget(self.body)

    def _build_header(self, title: str) -> QFrame:
        header = QFrame(self)
        header.setObjectName("settingsSectionHeader")
        h_lay = QHBoxLayout(header)
        h_lay.setContentsMargins(12, 7, 12, 7)
        h_lay.setSpacing(8)

        self._title_label = QLabel(title, header)
        self._title_label.setObjectName("settingsSectionTitle")
        font = QFont(self._title_label.font())
        font.setWeight(QFont.Weight.DemiBold)
        self._title_label.setFont(font)
        h_lay.addWidget(self._title_label, 1)

        self._badge_label = QLabel("", header)
        self._badge_label.setVisible(False)
        h_lay.addWidget(self._badge_label, 0)
        return header

    @property
    def section_title(self) -> str:
        return self._title

    @property
    def row_widgets(self) -> list[QWidget]:
        return list(self._row_widgets)

    @property
    def extra_widgets(self) -> list[QWidget]:
        return list(self._extra_widgets)

    def set_badge(self, text: str, *, tone: str = "muted") -> None:
        """Display or clear a compact pill badge on the right side of the card header."""
        cleaned = text.strip()
        self._badge_label.setText(cleaned)
        self._badge_label.setVisible(bool(cleaned))
        if cleaned:
            badge_css = _BADGE_STYLES.get(tone, _BADGE_STYLES["muted"])
            if self._badge_label.styleSheet() != badge_css:
                self._badge_label.setStyleSheet(badge_css)

    def add_row(self, row_widget: QWidget, *, index: int | None = None) -> None:
        """Append or insert a parameter row widget inside the card body."""
        if index is None or index < 0 or index >= self.body_layout.count():
            self._row_widgets.append(row_widget)
            self.body_layout.addWidget(row_widget)
        else:
            self._row_widgets.insert(min(index, len(self._row_widgets)), row_widget)
            self.body_layout.insertWidget(index, row_widget)

    def add_subsection_divider(
        self,
        label: str,
        *,
        dependent_rows: Sequence[QWidget] = (),
        index: int | None = None,
    ) -> QWidget:
        """Insert a subtle 1 px divider + uppercase micro-header between common and DAW-specific rows."""
        divider = QWidget(self.body)
        divider.setObjectName("settingsSubsectionDivider")
        lay = QVBoxLayout(divider)
        lay.setContentsMargins(6, 4, 6, 2)
        lay.setSpacing(5)

        line = QFrame(divider)
        line.setObjectName("settingsSubsectionLine")
        line.setFixedHeight(1)
        lay.addWidget(line)

        hdr = QLabel(label.strip().upper(), divider)
        hdr.setObjectName("settingsSubsectionLabel")
        lay.addWidget(hdr)

        self._subsection_dividers.append((divider, tuple(dependent_rows)))
        if index is None or index < 0 or index >= self.body_layout.count():
            self.body_layout.addWidget(divider)
        else:
            self.body_layout.insertWidget(index, divider)
        return divider

    def add_extra_widget(self, widget: QWidget, *, index: int | None = None) -> None:
        """Mount a companion widget (e.g. templates table or signal chain preview) inside the card."""
        self._extra_widgets.append(widget)
        if index is None or index < 0 or index >= self.body_layout.count():
            self.body_layout.addWidget(widget)
        else:
            self.body_layout.insertWidget(index, widget)

    def _sync_subsection_dividers(self, *, filter_active: bool) -> None:
        for divider, dep_rows in self._subsection_dividers:
            if not filter_active:
                divider.setVisible(True)
                continue
            if dep_rows:
                divider.setVisible(any(not r.isHidden() for r in dep_rows))
            else:
                idx = self.body_layout.indexOf(divider)
                following = [
                    w for i in range(idx + 1, self.body_layout.count())
                    if (li := self.body_layout.itemAt(i)) is not None
                    and (w := li.widget()) is not None
                    and w in self._row_widgets
                ]
                divider.setVisible(any(not r.isHidden() for r in following))

    def update_filter_visibility(self, *, filter_active: bool) -> bool:
        """Hide card when filtering leaves zero matching parameter rows."""
        self._sync_subsection_dividers(filter_active=filter_active)
        if not filter_active:
            for extra in self._extra_widgets:
                extra.setVisible(True)
            self.setVisible(True)
            return True
        any_row_visible = any(not row.isHidden() for row in self._row_widgets)
        any_spec_extra = any(
            hasattr(extra, "_param_spec") and not extra.isHidden()
            for extra in self._extra_widgets
        )
        card_visible = any_row_visible or any_spec_extra
        for extra in self._extra_widgets:
            if not hasattr(extra, "_param_spec"):
                extra.setVisible(any_row_visible)
        self.setVisible(card_visible)
        return card_visible


class _SectionToggleButton(QPushButton):
    """Accessible header button activating cleanly on Space (even in MainWindow) and Enter."""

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


class CollapsibleSectionCard(SettingsSectionCard):
    """Section card whose body expands or collapses via an accessible header toggle."""

    toggled = Signal(bool)

    def __init__(
        self,
        title: str,
        *,
        expanded: bool = True,
        subtitle_count: int | None = None,
        parent: QWidget | None = None,
    ) -> None:
        self._expanded = expanded
        self._subtitle_count = subtitle_count
        super().__init__(title, parent=parent)
        self._apply_expanded_state()

    def _build_header(self, title: str) -> QFrame:
        header = QFrame(self)
        header.setObjectName("settingsSectionHeader")
        h_lay = QHBoxLayout(header)
        h_lay.setContentsMargins(8, 5, 12, 5)
        h_lay.setSpacing(8)

        self._toggle_btn = _SectionToggleButton(header)
        self._toggle_btn.setObjectName("sectionCollapseToggle")
        self._toggle_btn.setFlat(True)
        self._toggle_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._toggle_btn.clicked.connect(self._on_toggle_clicked)
        h_lay.addWidget(self._toggle_btn, 1)

        self._badge_label = QLabel("", header)
        self._badge_label.setVisible(False)
        h_lay.addWidget(self._badge_label, 0)
        self._refresh_toggle_text()
        return header

    def _refresh_toggle_text(self) -> None:
        chevron = "\u25be" if self._expanded else "\u25b8"
        count = self._subtitle_count if self._subtitle_count is not None else len(self._row_widgets)
        suffix = f" ({count} parameters)" if count > 0 else ""
        self._toggle_btn.setText(f"{chevron}  {self._title}{suffix}")
        self._toggle_btn.setAccessibleName(
            f"{'Collapse' if self._expanded else 'Expand'} {self._title}"
        )

    def add_row(self, row_widget: QWidget, *, index: int | None = None) -> None:
        super().add_row(row_widget, index=index)
        self._refresh_toggle_text()

    def is_expanded(self) -> bool:
        return self._expanded

    def set_expanded(self, expanded: bool) -> None:
        if self._expanded == expanded:
            self._apply_expanded_state()
            return
        self._expanded = expanded
        self._apply_expanded_state()
        self.toggled.emit(self._expanded)

    def _apply_expanded_state(self) -> None:
        self.body.setVisible(self._expanded)
        self._header.setProperty("collapsed", not self._expanded)
        self._header.style().unpolish(self._header)
        self._header.style().polish(self._header)
        self._refresh_toggle_text()

    def _on_toggle_clicked(self) -> None:
        self.set_expanded(not self._expanded)
