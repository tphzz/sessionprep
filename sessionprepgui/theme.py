"""Color palette, constants, and dark-theme application."""

from __future__ import annotations

from dataclasses import dataclass
import html
import re
import sys
import shiboken6
from PySide6.QtCore import QEvent, QObject, QPoint, QRect, Qt
from PySide6.QtGui import QColor, QFocusEvent, QKeyEvent, QPalette
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QComboBox,
    QLabel,
    QProxyStyle,
    QPushButton,
    QStyle,
    QStyleOptionSlider,
    QToolButton,
    QWidget,
)
from .icons import icon_path


# ---------------------------------------------------------------------------
# Color palette (matching CLI categories)
# ---------------------------------------------------------------------------

COLORS = {
    "metadata": "#aaaaaa",
    "problems": "#ff4444",
    "attention": "#ffaa00",
    "information": "#4499ff",
    "clean": "#44cc44",
    "hints": "#44cccc",
    "dim": "#888888",
    "text": "#dddddd",
    "heading": "#ffffff",
    "bg": "#1e1e1e",
    "surface": "#2d2d2d",
    "border": "#555555",
    "bg_alt": "#252525",
    "accent": "#3a3a3a",
    "alt_row": "#2c2c2c",  # alternating (zebra) table/tree rows; subtle on bg_alt
}

# Logical-pixel margins measured from the content's own pane or window.
CONTENT_INSET = 6
REPORT_INSET = 12
WINDOW_MARGIN = CONTENT_INSET

# OS-native concrete font families (avoid CSS generic fallback names on Windows/macOS,
# which trigger synchronous full system font-database scans in Qt 6).
MONO_FONT_FAMILY = (
    "Consolas"
    if sys.platform == "win32"
    else "Menlo"
    if sys.platform == "darwin"
    else "monospace"
)
UI_SANS_FONT_FAMILY = (
    "'Segoe UI'"
    if sys.platform == "win32"
    else "'Helvetica Neue'"
    if sys.platform == "darwin"
    else "sans-serif"
)

_SCROLLBAR_TRACK = QColor("#2d2d2d")
_SCROLLBAR_THUMB = QColor("#7d7d7d")
_SCROLLBAR_HOVER = QColor("#909090")
_SCROLLBAR_DRAG = QColor("#9e9e9e")
_SCROLLBAR_DISABLED = QColor("#555555")

# File list item colors by status
FILE_COLOR_OK = QColor("#cccccc")
UNASSIGNED_INPUT_TEXT = QColor("#e0e0e0")
FILE_COLOR_ERROR = QColor("#ff4444")
FILE_COLOR_WARNING = QColor(COLORS["attention"])
FILE_COLOR_SILENT = QColor("#888888")
FILE_COLOR_PEAK_CAPPED = QColor("#cc77ff")
FILE_COLOR_RMS_TARGET = QColor("#44cccc")

# Translucent violet full-row drop-target highlight shared by Phase 1 & Phase 3 trees
DROP_TARGET_BG = QColor(120, 80, 180, 100)

# ---------------------------------------------------------------------------
# Default color palette (69 colors, ARGB format)
# ---------------------------------------------------------------------------
# Organized in three saturation tiers (bright → medium → dark) with hue
# rotation within each tier.  Names are descriptive for human readability.

PT_DEFAULT_COLORS: list[dict[str, str]] = [
    # ── Bright tier (indices 0–22) ─────────────────────────────────────────
    {"name": "Blue Dark",                   "argb": "#ff2c00fc"},
    {"name": "Electric Violet Dark",        "argb": "#ff5600fc"},
    {"name": "Electric Violet",             "argb": "#ff8800fc"},
    {"name": "Electric Violet Lightest",    "argb": "#ffbf00fc"},
    {"name": "Electric Violet Light",       "argb": "#ffbe00c0"},
    {"name": "Flirt",                       "argb": "#ffbd0088"},
    {"name": "Lipstick",                    "argb": "#ffbd0054"},
    {"name": "Guardsman Red",               "argb": "#ffbc000d"},
    {"name": "Milano Red",                  "argb": "#ffbd1e0d"},
    {"name": "Tia Maria",                   "argb": "#ffbd520e"},
    {"name": "Pizza",                       "argb": "#ffbe8911"},
    {"name": "La Rioja",                    "argb": "#ffc0c514"},
    {"name": "Lima Light",                  "argb": "#ff89c511"},
    {"name": "Lima",                        "argb": "#ff57c610"},
    {"name": "Christi",                     "argb": "#ff2ec60f"},
    {"name": "Malachite",                   "argb": "#ff1cc60e"},
    {"name": "Mountain Meadow",             "argb": "#ff1ec654"},
    {"name": "Mountain Meadow Light",       "argb": "#ff20c488"},
    {"name": "Java",                        "argb": "#ff23c3c1"},
    {"name": "Dodger Blue Light",           "argb": "#ff27c1fd"},
    {"name": "Dodger Blue",                 "argb": "#ff2184fc"},
    {"name": "Blue Ribbon",                 "argb": "#ff1c4afc"},
    {"name": "Blue Light",                  "argb": "#ff1900fc"},
    # ── Medium tier (indices 23–45) ────────────────────────────────────────
    {"name": "Navy Blue",                   "argb": "#ff1e00a3"},
    {"name": "Pigment Indigo",              "argb": "#ff3700a3"},
    {"name": "Purple Dark",                 "argb": "#ff5500a3"},
    {"name": "Purple",                      "argb": "#ff7400a4"},
    {"name": "Purple Light",                "argb": "#ff7c0089"},
    {"name": "Cardinal Pink",               "argb": "#ff7b0066"},
    {"name": "Siren",                       "argb": "#ff7a0046"},
    {"name": "Japanese Maple",              "argb": "#ff7a000b"},
    {"name": "Dark Burgundy",               "argb": "#ff7a120b"},
    {"name": "Cafe Royale Dark",            "argb": "#ff7a310c"},
    {"name": "Cafe Royale",                 "argb": "#ff7b510d"},
    {"name": "Corn Harvest",                "argb": "#ff898010"},
    {"name": "Olivetone",                   "argb": "#ff66800e"},
    {"name": "Green Leaf",                  "argb": "#ff48800d"},
    {"name": "Bilbao",                      "argb": "#ff2d800c"},
    {"name": "Japanese Laurel",             "argb": "#ff18800c"},
    {"name": "Jewel Dark",                  "argb": "#ff158033"},
    {"name": "Jewel",                       "argb": "#ff167f51"},
    {"name": "Elm",                         "argb": "#ff1a8c7e"},
    {"name": "Eastern Blue",                "argb": "#ff1d8da4"},
    {"name": "Matisse",                     "argb": "#ff1969a4"},
    {"name": "Tory Blue",                   "argb": "#ff1646a3"},
    {"name": "Torea Bay",                   "argb": "#ff1423a3"},
    # ── Dark tier (indices 46–65) ──────────────────────────────────────────
    {"name": "Paua Dark",                   "argb": "#ff14005f"},
    {"name": "Paua",                        "argb": "#ff21005f"},
    {"name": "Ripe Plum Dark",              "argb": "#ff31005f"},
    {"name": "Ripe Plum",                   "argb": "#ff41005f"},
    {"name": "Ripe Plum Light",             "argb": "#ff4b0057"},
    {"name": "Blackberry",                  "argb": "#ff470042"},
    {"name": "Barossa",                     "argb": "#ff470031"},
    {"name": "Temptress",                   "argb": "#ff47000b"},
    {"name": "Van Cleef Dark",              "argb": "#ff470c0b"},
    {"name": "Van Cleef",                   "argb": "#ff471c0b"},
    {"name": "Bronze",                      "argb": "#ff472c0c"},
    {"name": "Saratoga",                    "argb": "#ff574d0f"},
    {"name": "Bronze Olive",                "argb": "#ff424a0c"},
    {"name": "Green House Dark",            "argb": "#ff324a0c"},
    {"name": "Green House",                 "argb": "#ff234a0c"},
    {"name": "Dark Fern",                   "argb": "#ff154b0b"},
    {"name": "Parsley",                     "argb": "#ff0f4a1d"},
    {"name": "Bottle Green",                "argb": "#ff0f4a2c"},
    {"name": "Eden Darkest",                "argb": "#ff14594c"},
    {"name": "Eden Light",                  "argb": "#ff16595f"},
    {"name": "Eden",                        "argb": "#ff14475f"},
    {"name": "Blue Zodiac Light",           "argb": "#ff13355f"},
    {"name": "Blue Zodiac",                 "argb": "#ff11225f"},
]


PT_COLOR_NAME_ALIASES = {
    "Cafe Royale Light": "Cafe Royale",
    "Caafe Royale Light": "Cafe Royale",
    "Lima Dark": "Lima",
    "Dodger Blue Dark": "Dodger Blue",
}


def argb_to_qcolor(argb: str) -> QColor:
    """Parse a ``#AARRGGBB`` hex string into a QColor."""
    s = argb.lstrip("#")
    if len(s) == 8:
        a, r, g, b = int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16), int(s[6:8], 16)
        return QColor(r, g, b, a)
    return QColor(argb)


def normalize_color_name(
    name: str,
    colors: list[dict[str, str]] | None = None,
) -> str:
    """Return a known color name, resolving legacy names and falling back."""
    palette = colors or PT_DEFAULT_COLORS
    names = [c.get("name", "") for c in palette if c.get("name")]
    if name in names:
        return name
    alias = PT_COLOR_NAME_ALIASES.get(name, name)
    if alias in names:
        return alias
    return names[0] if names else ""


# ---------------------------------------------------------------------------
# Dark theme
# ---------------------------------------------------------------------------

STYLESHEET = """
    QMainWindow, QDialog { background-color: #1e1e1e; }
    QMainWindow::separator { background-color: #555; width: 1px; height: 1px; }
    QMenuBar { background-color: #252525; color: #dddddd; }
    QMenuBar::item:selected { background-color: #3a3a3a; }
    QMenu { background-color: #2d2d2d; color: #dddddd; border: 1px solid #555; }
    QMenu::item:selected { background-color: #2a6db5; }
    QToolBar { background-color: #2d2d2d; border-bottom: 1px solid #555; spacing: 6px; padding: 2px 16px 2px 2px; }
    QToolBar::separator { background-color: #888888; width: 1px; margin: 5px 6px; }
    QToolBar QToolButton { color: #dddddd; padding: 4px 8px; background: transparent; border: none; }
    QToolBar QToolButton:hover { background-color: #3a3a3a; }
    QToolBar QToolButton:disabled { color: #aaaaaa; }
    QToolBar QPushButton { color: #dddddd; padding: 4px 8px; background: transparent; border: none; border-radius: 0; }
    QToolBar QPushButton:hover { background-color: #3a3a3a; }
    QToolBar QPushButton:disabled { color: #aaaaaa; background: transparent; }
    QToolBar QToolButton[primaryAction="true"] {
        color: #4499ff; background: transparent; padding: 0 6px;
        border: 2px solid transparent;
    }
    QToolBar QToolButton[primaryAction="true"]:hover:enabled {
        color: #ffffff; background: #3a3a3a;
    }
    QToolBar QToolButton[primaryAction="true"]:disabled { color: #aaaaaa; }
    QToolBar QToolButton[primaryAction="true"][primaryBusy="true"]:disabled { color: #4499ff; }
    QToolBar QToolButton[primaryAction="true"][keyboardFocus="true"]:focus { border-color: #4499ff; }
    QComboBox {
        combobox-popup: 0;
        color: #dddddd; background: #3a3a3a; border: 1px solid #555;
        border-radius: 2px; padding: 2px 0 2px 8px;
    }
    QComboBox QAbstractItemView {
        background-color: #2d2d2d;
        color: #dddddd;
        border: 1px solid #555;
        selection-background-color: #2a6db5;
        selection-color: #ffffff;
        outline: 0;
        padding: 2px 0;
    }
    QComboBox QAbstractItemView::item {
        min-height: 22px;
        padding: 2px 8px;
    }
    QComboBox QAbstractItemView::item:disabled {
        color: #666666;
    }
    QFrame#searchableComboPopup {
        background-color: #2d2d2d;
        border: 1px solid #555555;
        border-radius: 2px;
    }
    QWidget#searchableComboSearchBar {
        background-color: #2d2d2d;
        border-bottom: 1px solid #3a3a3a;
    }
    QFrame#searchableComboPopup QLineEdit#searchableComboFilter {
        background-color: #252525;
        color: #dddddd;
        border: 1px solid #555555;
        border-radius: 2px;
        padding: 3px 6px;
        selection-background-color: #2a6db5;
        selection-color: #ffffff;
    }
    QFrame#searchableComboPopup QLineEdit#searchableComboFilter:focus {
        border-color: #4499ff;
    }
    QFrame#searchableComboPopup QLineEdit#searchableComboFilter QToolButton {
        background: transparent;
        border: none;
        padding: 0;
        color: #aaaaaa;
    }
    QFrame#searchableComboPopup QListView#searchableComboList {
        background-color: #2d2d2d;
        color: #dddddd;
        border: none;
        outline: 0;
        padding: 2px 0;
    }
    QFrame#searchableComboPopup QListView#searchableComboList::item {
        min-height: 22px;
        padding: 2px 8px;
    }
    QFrame#searchableComboPopup QListView#searchableComboList::item:selected,
    QFrame#searchableComboPopup QListView#searchableComboList::item:selected:!active {
        background-color: #2a6db5;
        color: #ffffff;
    }
    QFrame#searchableComboPopup QLabel#searchableComboEmpty {
        color: #888888;
        background: transparent;
        padding: 10px 8px;
    }
    QComboBox:disabled { color: #aaaaaa; background: #2d2d2d; }
    QComboBox[lockedFixed="true"] {
        color: #aaaaaa; background: #2d2d2d; border: 1px solid #444444;
        border-radius: 2px; padding: 2px 8px;
    }
    QComboBox[lockedFixed="true"]::drop-down { width: 0px; border: none; padding: 0; }
    QComboBox[lockedFixed="true"]::down-arrow { image: none; width: 0px; height: 0px; }
    QComboBox:focus { border-color: #4499ff; }
    QDoubleSpinBox[tableNumericEditor="true"] {
        color: #dddddd; background: #3a3a3a; border: 1px solid #555;
        border-radius: 2px;
    }
    QDoubleSpinBox[tableNumericEditor="true"]:focus { border-color: #4499ff; }
    QDoubleSpinBox[tableNumericEditor="true"]:disabled {
        color: #aaaaaa; background: #2d2d2d;
    }
    QDoubleSpinBox[tableNumericEditor="true"]::up-button,
    QDoubleSpinBox[tableNumericEditor="true"]::down-button {
        border: none; background: transparent;
    }
    QDoubleSpinBox[tableNumericEditor="true"]::up-button:hover:enabled,
    QDoubleSpinBox[tableNumericEditor="true"]::down-button:hover:enabled {
        background: #4a4a4a;
    }
    QDoubleSpinBox[tableNumericEditor="true"]::up-button:pressed,
    QDoubleSpinBox[tableNumericEditor="true"]::down-button:pressed {
        background: #2a6db5;
    }
    QDoubleSpinBox[tableNumericEditor="true"]::up-arrow {
        image: url("@UI_SPIN_UP@"); width: 10px; height: 10px;
    }
    QDoubleSpinBox[tableNumericEditor="true"]::down-arrow {
        image: url("@UI_SPIN_DOWN@"); width: 10px; height: 10px;
    }
    QComboBox::drop-down { subcontrol-origin: padding; subcontrol-position: right center;
                          width: 16px; border: none; padding: 0 8px; }
    QComboBox::down-arrow { image: url("@UI_ARROW@"); width: 16px; height: 16px; }
    QToolButton[compactMenu="true"] {
        color: #dddddd; background: #3a3a3a; border: 1px solid #555;
        border-radius: 2px; padding: 2px 32px 2px 8px;
    }
    QToolButton[compactMenu="true"]::menu-indicator {
        image: url("@UI_ARROW@"); width: 16px; height: 16px;
        subcontrol-position: right center; right: 8px;
    }
    QToolButton[compactMenu="true"][keyboardFocus="true"]:focus { border-color: #4499ff; }
    QSplitter::handle { background-color: #555; }
    QTableWidget { background-color: #252525; border: none; outline: none; gridline-color: #3a3a3a; }
    QTableWidget::item { padding: 2px 6px; }
    QTableWidget[formCellEditors="true"]::item { padding-top: 0; padding-bottom: 0; }
    QTreeWidget { background-color: #252525; border: none; outline: none; }
    QTreeWidget::item { padding: 3px 4px; }
    QHeaderView::section { background-color: #2d2d2d; color: #dddddd; border: none; border-bottom: 1px solid #555; padding: 4px 6px; }
    QTextBrowser { background-color: #1e1e1e; border: none; }
    QPushButton { background-color: #3a3a3a; color: #dddddd; border: 1px solid #555; padding: 4px 12px; border-radius: 2px; }
    QPushButton[formRowAction="true"] { padding-top: 3px; padding-bottom: 3px; }
    QPushButton:hover { background-color: #4a4a4a; }
    QPushButton:pressed { background-color: #2a6db5; }
    QPushButton:disabled { color: #666666; background-color: #2d2d2d; }
    QStatusBar { background-color: #1e1e1e; color: #888888; border-top: 1px solid #444; }
    QStatusBar::item { border: none; }
    QWidget#statusBarPrompt[statusPrompt="warning"] {
        background-color: #2a251b;
        border-top: 1px solid #ffaa00;
        border-left: 3px solid #ffaa00;
    }
    QWidget#statusBarPrompt QLabel#statusBarPromptMessage {
        color: #dddddd;
        background: transparent;
    }
    QWidget#statusBarPrompt QPushButton {
        background-color: #3a3a3a;
        color: #dddddd;
        border: 1px solid #555555;
        border-radius: 2px;
        padding: 2px 12px;
    }
    QWidget#statusBarPrompt QPushButton:hover { background-color: #4a4a4a; }
    QWidget#statusBarPrompt QPushButton:pressed { background-color: #2a6db5; }
    QWidget#statusBarPrompt QPushButton[promptAction="caution"] {
        border: 1px solid #ffaa00;
    }
    QWidget#statusBarPrompt QPushButton[promptAction="caution"]:hover {
        background-color: #4d4026;
        border-color: #ffbb33;
    }
    QWidget#statusBarPrompt QPushButton[promptAction="caution"]:pressed {
        background-color: #6b531f;
        border-color: #ffaa00;
    }
    QWidget#statusBarPrompt QPushButton[keyboardFocus="true"]:focus,
    QWidget#statusBarPrompt QPushButton[promptAction="caution"][keyboardFocus="true"]:focus {
        border: 2px solid #4499ff;
        padding: 1px 11px;
    }
    QTabWidget::pane { border-top: 1px solid #555; background-color: #1e1e1e; }
    QTabBar { background-color: #2d2d2d; qproperty-drawBase: 0; }
    QTabBar::tab {
        background-color: #2d2d2d; color: #aaaaaa;
        border: none; border-bottom: 2px solid transparent;
        padding: 6px 16px; margin-right: 2px;
    }
    QTabBar::tab:selected { color: #dddddd; border-bottom: 2px solid #4499ff; }
    QTabBar::tab:hover:!selected { color: #cccccc; background-color: #353535; }
    QTabBar::tab:disabled { color: #555555; }
    /* Top-level phase tabs (documentMode stretches tab bar to full width) */
    QTabWidget#phaseTabs > QTabBar {
        background-color: #343434;
        border: none;
        qproperty-drawBase: 0;
    }
    QTabWidget#phaseTabs > QTabBar::tab {
        background-color: #343434; color: #aaaaaa;
        padding: 8px 24px; font-size: 10pt;
        border: none; border-bottom: 2px solid transparent;
    }
    QTabWidget#phaseTabs > QTabBar::tab:selected {
        color: #dddddd; border-bottom: 2px solid #4499ff;
    }
    QTabWidget#phaseTabs > QTabBar::tab:hover:!selected {
        color: #cccccc; background-color: #3d3d3d;
    }
    QProgressBar {
        background-color: #2d2d2d; border: 1px solid #555; border-radius: 4px;
        text-align: center; color: #dddddd; height: 20px;
    }
    QProgressBar::chunk { background-color: #2a6db5; border-radius: 3px; }
""" + f"""
    QFrame#settingsSectionCard {{
        background-color: #242424;
        border: 1px solid #383838;
        border-radius: 4px;
    }}
    QFrame#settingsSectionHeader {{
        background-color: #292929;
        border: none;
        border-bottom: 1px solid #383838;
        border-top-left-radius: 3px;
        border-top-right-radius: 3px;
    }}
    QFrame#settingsSectionHeader[collapsed="true"] {{
        border-bottom: none;
        border-bottom-left-radius: 3px;
        border-bottom-right-radius: 3px;
    }}
    QLabel#settingsSectionTitle {{
        color: {COLORS["heading"]};
        background: transparent;
    }}
    QPushButton#sectionCollapseToggle {{
        background: transparent;
        border: 2px solid transparent;
        border-radius: 2px;
        color: {COLORS["heading"]};
        text-align: left;
        padding: 2px 4px;
        font-weight: 600;
    }}
    QPushButton#sectionCollapseToggle:hover {{
        background-color: #343434;
    }}
    QPushButton#sectionCollapseToggle[keyboardFocus="true"]:focus {{
        border: 2px solid {COLORS["information"]};
    }}
    QFrame#paramRowContainer {{
        background-color: transparent;
        border: none;
        border-left: 3px solid transparent;
        border-radius: 3px;
    }}
    QFrame#paramRowContainer:hover {{
        background-color: #2a2a2a;
    }}
    QFrame#paramRowContainer[selectedRow="true"] {{
        background-color: #262e39;
        border-left: 3px solid {COLORS["information"]};
    }}
    QLabel#paramRowName {{
        background: transparent;
    }}
    QLabel#paramRowSubtext {{
        color: {COLORS["metadata"]};
        font-size: 8.5pt;
        background: transparent;
    }}
    QLabel#paramFixedBadge {{
        color: #a8b4c2;
        background-color: #2b2f35;
        border: 1px solid #434b56;
        border-radius: 3px;
        padding: 0px 6px;
        font-size: 8pt;
        font-weight: 600;
    }}
    QWidget#settingsSubsectionDivider {{
        background: transparent;
    }}
    QFrame#settingsSubsectionLine {{
        background-color: #3a3a3a;
        border: none;
    }}
    QLabel#settingsSubsectionLabel {{
        color: {COLORS["metadata"]};
        font-size: 7.5pt;
        font-weight: 600;
        letter-spacing: 0.5px;
        background: transparent;
    }}
    QPushButton#paramHelpButton {{
        background-color: #2f2f2f;
        color: {COLORS["metadata"]};
        border: 1px solid #484848;
        border-radius: 11px;
        padding: 0;
        font-size: 8.5pt;
        font-weight: 600;
    }}
    QPushButton#paramHelpButton:hover {{
        background-color: #3f3f3f;
        color: {COLORS["heading"]};
        border-color: {COLORS["information"]};
    }}
    QPushButton#paramHelpButton[keyboardFocus="true"]:focus {{
        border: 2px solid {COLORS["information"]};
    }}
    QPushButton#settingsHelpToggle {{
        background-color: #2f2f2f;
        color: {COLORS["metadata"]};
        border: 1px solid #484848;
        border-radius: 13px;
        padding: 0;
        font-size: 9.5pt;
        font-weight: 600;
    }}
    QPushButton#settingsHelpToggle:hover {{
        background-color: #3f3f3f;
        color: {COLORS["heading"]};
        border-color: {COLORS["information"]};
    }}
    QPushButton#settingsHelpToggle:checked {{
        background-color: #223447;
        color: {COLORS["heading"]};
        border: 1px solid {COLORS["information"]};
    }}
    QPushButton#settingsHelpToggle[keyboardFocus="true"]:focus {{
        border: 2px solid {COLORS["information"]};
    }}
"""

STYLESHEET = (STYLESHEET
              .replace("@UI_ARROW@", icon_path("chevron-down").as_posix())
              .replace("@UI_SPIN_UP@", icon_path("spin-up").as_posix())
              .replace("@UI_SPIN_DOWN@", icon_path("spin-down").as_posix()))


def tune_toolbar_checkbox(checkbox) -> None:
    """Match toolbar checkbox label size without styling the native indicator."""
    font = checkbox.font()
    font.setPointSize(10)
    checkbox.setFont(font)


class _DesktopStyle(QProxyStyle):
    def styleHint(self, hint, option=None, widget=None, returnData=None):
        # Match QComboBox { combobox-popup: 0; } before first QSS polish so Qt6
        # never locks combo list views to ScrollBarAlwaysOff on initial open.
        if hint == QStyle.StyleHint.SH_ComboBox_Popup:
            return 0
        return super().styleHint(hint, option, widget, returnData)

    def drawComplexControl(self, control, option, painter, widget=None):
        super().drawComplexControl(control, option, painter, widget)
        if control != QStyle.CC_ScrollBar or not isinstance(option, QStyleOptionSlider):
            return

        # Paint inside the native rail, retaining Fusion's frame and step buttons.
        inset = (0, 1, 0, -1) if option.orientation == Qt.Orientation.Horizontal else (1, 0, -1, 0)
        if option.subControls & QStyle.SC_ScrollBarGroove:
            groove = self.subControlRect(control, option, QStyle.SC_ScrollBarGroove, widget)
            painter.fillRect(groove.adjusted(*inset), _SCROLLBAR_TRACK)
        if option.subControls & QStyle.SC_ScrollBarSlider:
            thumb = self.subControlRect(control, option, QStyle.SC_ScrollBarSlider, widget)
            color = _SCROLLBAR_THUMB
            if not option.state & QStyle.State_Enabled or option.minimum == option.maximum:
                color = _SCROLLBAR_DISABLED
            elif option.activeSubControls & QStyle.SC_ScrollBarSlider:
                if option.state & QStyle.State_Sunken:
                    color = _SCROLLBAR_DRAG
                elif option.state & QStyle.State_MouseOver:
                    color = _SCROLLBAR_HOVER
            painter.fillRect(thumb.adjusted(*inset), color)


_desktop_style: _DesktopStyle | None = None
_ui_polish_filter: _AppUiPolishFilter | None = None

_TOOLTIP_WRAP_THRESHOLD = 55
_TOOLTIP_MAX_WIDTH = 360
_TOOLTIP_RICH_MAX_WIDTH = 400
_RICH_TEXT_TAG_RE = re.compile(r"</?[a-zA-Z][a-zA-Z0-9]*(?:\s[^>]*)?/?>")
_KEYBOARD_FOCUS_REASONS = (
    Qt.FocusReason.TabFocusReason,
    Qt.FocusReason.BacktabFocusReason,
    Qt.FocusReason.ShortcutFocusReason,
)
_KEYBOARD_FOCUS_KEYS = frozenset({
    Qt.Key.Key_Tab,
    Qt.Key.Key_Backtab,
    Qt.Key.Key_Return,
    Qt.Key.Key_Enter,
    Qt.Key.Key_Space,
    Qt.Key.Key_Left,
    Qt.Key.Key_Right,
    Qt.Key.Key_Up,
    Qt.Key.Key_Down,
    Qt.Key.Key_Home,
    Qt.Key.Key_End,
})
_BUTTON_FOCUS_EVENTS = frozenset({
    QEvent.Type.FocusIn,
    QEvent.Type.FocusOut,
    QEvent.Type.MouseButtonPress,
    QEvent.Type.KeyPress,
})
_SHOW_OR_LAYOUT_EVENTS = frozenset({
    QEvent.Type.Show,
    QEvent.Type.LayoutRequest,
})
_POLISH_EVENTS = _SHOW_OR_LAYOUT_EVENTS | _BUTTON_FOCUS_EVENTS


def _clamp_tooltip_to_screen(label: QLabel) -> None:
    """Keep an expanded QTipLabel inside the available screen geometry."""
    screen = label.screen() or QApplication.screenAt(label.pos()) or QApplication.primaryScreen()
    if screen is None:
        return
    avail = screen.availableGeometry()
    geo = label.frameGeometry()
    x, y = geo.x(), geo.y()
    if geo.right() > avail.right():
        x = max(avail.left(), avail.right() - geo.width() + 1)
    if geo.bottom() > avail.bottom():
        y = max(avail.top(), avail.bottom() - geo.height() + 1)
    if x != geo.x() or y != geo.y():
        label.move(x, y)


def _format_tooltip_label(label: QLabel) -> None:
    """Wrap long plain-text QTipLabel tooltips to a readable width."""
    txt = label.text()
    if not txt or label.property("_sp_fmt_txt") == txt:
        return
    if _RICH_TEXT_TAG_RE.search(txt):
        label.setProperty("_sp_fmt_txt", txt)
        label.setWordWrap(True)
        label.setMaximumWidth(_TOOLTIP_RICH_MAX_WIDTH)
        label.adjustSize()
        _clamp_tooltip_to_screen(label)
        return
    if any(len(line) > _TOOLTIP_WRAP_THRESHOLD for line in txt.splitlines()):
        escaped = html.escape(txt).replace("\n", "<br>")
        formatted = f'<div style="margin:0;">{escaped}</div>'
        label.setProperty("_sp_fmt_txt", formatted)
        label.setText(formatted)
        label.setWordWrap(True)
        label.setMaximumWidth(_TOOLTIP_MAX_WIDTH)
        label.adjustSize()
        _clamp_tooltip_to_screen(label)
    else:
        label.setProperty("_sp_fmt_txt", txt)
        label.setWordWrap(False)
        if label.maximumWidth() != 16777215:
            label.setMaximumWidth(16777215)
            label.adjustSize()


_COMBO_POPUP_SCREEN_MARGIN = 12


@dataclass(frozen=True)
class _ComboPopupMetrics:
    """Measured inputs for screen-bounded list-mode QComboBox popup geometry."""

    anchor: QRect
    avail: QRect
    row_heights: tuple[int, ...]
    total_count: int
    widest_item_w: int
    scrollbar_w: int
    chrome_w: int
    chrome_h: int
    margin: int = _COMBO_POPUP_SCREEN_MARGIN


def _compute_combobox_popup_rect(m: _ComboPopupMetrics) -> tuple[QRect, bool]:
    """Compute screen-bounded popup rect (snapped to whole rows on overflow) and vscroll flag."""
    eff_margin = m.margin if m.avail.height() > 2 * m.margin else 0
    max_total_h = max(1, m.avail.height() - 2 * eff_margin)
    space_below = min(max_total_h, max(0, m.avail.bottom() - eff_margin - m.anchor.bottom() + 1))
    space_above = min(max_total_h, max(0, m.anchor.top() - (m.avail.top() + eff_margin) + 1))

    all_measured = len(m.row_heights) == m.total_count
    full_h = sum(m.row_heights) + m.chrome_h
    open_below = (all_measured and full_h <= space_below) or (space_below >= space_above)
    side_space = space_below if open_below else space_above
    max_content_h = max(0, side_space - m.chrome_h)

    used_h = 0
    shown = 0
    for rh in m.row_heights:
        if used_h + rh <= max_content_h:
            used_h += rh
            shown += 1
        else:
            break

    first_h = m.row_heights[0] if m.row_heights else 24
    if shown > 0:
        height = used_h + m.chrome_h
    else:
        height = min(max(1, side_space), first_h + m.chrome_h)
    height = min(height, max_total_h)
    needs_vscroll = shown < m.total_count or not all_measured or height < full_h

    raw_y = m.anchor.bottom() if open_below else (m.anchor.top() - height + 1)
    min_y = m.avail.top() + eff_margin
    max_y = max(min_y, m.avail.bottom() - eff_margin - height + 1)
    y = max(min_y, min(raw_y, max_y))

    sb_w = m.scrollbar_w if needs_vscroll else 0
    max_w = max(m.anchor.width(), m.avail.width() - 16)
    width = min(max(m.anchor.width(), m.widest_item_w + sb_w + m.chrome_w), max_w)
    x = m.anchor.left()
    if x + width > m.avail.right() + 1:
        x = max(m.avail.left(), m.avail.right() - width + 1)
    elif x < m.avail.left():
        x = m.avail.left()
    return QRect(x, y, width, height), needs_vscroll


def _measure_combobox_row_heights(
    view: QAbstractItemView, count: int, max_content_limit: int,
) -> tuple[int, ...]:
    """Measure combo popup row heights up to the largest available screen side."""
    fallback = max(20, view.sizeHintForRow(0)) if count > 0 else 24
    heights: list[int] = []
    acc = 0
    for row in range(count):
        rh = view.sizeHintForRow(row)
        rh = rh if rh > 0 else fallback
        heights.append(rh)
        acc += rh
        if acc > max_content_limit + fallback:
            break
    return tuple(heights)


def _fit_combobox_popup(container: QWidget) -> None:
    """Size a list-mode QComboBox popup to available screen space with a working vertical scrollbar."""
    combo = container.parent()
    if not isinstance(combo, QComboBox) or combo.count() == 0:
        return
    view = combo.view()
    if view is None:
        return
    if view.verticalScrollBarPolicy() == Qt.ScrollBarPolicy.ScrollBarAlwaysOff:
        view.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
    col_w = view.sizeHintForColumn(0)
    if col_w <= 0:
        return
    sb = view.verticalScrollBar()
    sb_w = sb.sizeHint().width() if sb is not None else 0
    cm = container.contentsMargins()
    vm = view.contentsMargins()
    chrome_w = cm.left() + cm.right() + view.frameWidth() * 2 + 4
    chrome_h = cm.top() + cm.bottom() + max(vm.top() + vm.bottom(), view.frameWidth() * 2)
    anchor = QRect(combo.mapToGlobal(QPoint(0, 0)), combo.size())
    screen = QApplication.screenAt(anchor.center()) or combo.screen() or QApplication.primaryScreen()
    if screen is None:
        wanted = max(combo.width(), col_w + (sb_w if combo.count() > combo.maxVisibleItems() else 0) + chrome_w)
        if wanted > container.width():
            container.resize(wanted, container.height())
        return
    avail = screen.availableGeometry()
    max_side_h = max(avail.height(), container.height())
    row_heights = _measure_combobox_row_heights(view, combo.count(), max_side_h)
    rect, needs_vscroll = _compute_combobox_popup_rect(
        _ComboPopupMetrics(
            anchor=anchor,
            avail=avail,
            row_heights=row_heights,
            total_count=combo.count(),
            widest_item_w=col_w,
            scrollbar_w=sb_w,
            chrome_w=chrome_w,
            chrome_h=chrome_h,
        )
    )
    if container.geometry() != rect:
        container.setGeometry(rect)
    if needs_vscroll and combo.currentIndex() >= 0:
        view.scrollTo(view.currentIndex(), QAbstractItemView.ScrollHint.EnsureVisible)


class _AppUiPolishFilter(QObject):
    """App-wide readable tooltip wrapping, popup width fit, and keyboard-only button focus tracking."""

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:
        etype = event.type()
        if etype not in _POLISH_EVENTS:
            return False
        if etype in _SHOW_OR_LAYOUT_EVENTS:
            if isinstance(obj, QLabel) and obj.inherits("QTipLabel"):
                _format_tooltip_label(obj)
            elif etype == QEvent.Type.Show and isinstance(obj, QWidget) and obj.inherits("QComboBoxPrivateContainer"):
                _fit_combobox_popup(obj)
            return False
        if isinstance(obj, (QPushButton, QToolButton)) and obj.objectName() != "waveformPreviewDisclosure":
            if etype == QEvent.Type.FocusIn and isinstance(event, QFocusEvent):
                self._set_kb_focus(obj, event.reason() in _KEYBOARD_FOCUS_REASONS)
            elif etype in (QEvent.Type.FocusOut, QEvent.Type.MouseButtonPress):
                self._set_kb_focus(obj, False)
            elif etype == QEvent.Type.KeyPress and isinstance(event, QKeyEvent):
                if obj.hasFocus() and event.key() in _KEYBOARD_FOCUS_KEYS:
                    self._set_kb_focus(obj, True)
        return False

    @staticmethod
    def _set_kb_focus(widget: QWidget, enabled: bool) -> None:
        if bool(widget.property("keyboardFocus")) == enabled:
            return
        widget.setProperty("keyboardFocus", enabled)
        style = widget.style()
        if style is not None:
            style.unpolish(widget)
            style.polish(widget)
        widget.update()


def _has_desktop_style(app: QApplication) -> bool:
    """Return True when _DesktopStyle is active, even under a QStyleSheetStyle wrapper."""
    current = app.style()
    if isinstance(current, _DesktopStyle):
        return True
    return bool(
        app.styleSheet()
        and _desktop_style is not None
        and shiboken6.isValid(_desktop_style)
        and _desktop_style.parent() is current
    )


def install_ui_polish_filter() -> None:
    """Install the app-wide UI polish event filter (tooltips, popups, keyboard focus)."""
    global _ui_polish_filter
    app = QApplication.instance()
    if not isinstance(app, QApplication):
        return
    if _ui_polish_filter is None or not shiboken6.isValid(_ui_polish_filter):
        _ui_polish_filter = _AppUiPolishFilter(app)
        app.installEventFilter(_ui_polish_filter)


def apply_dark_app_style(*, install_event_filter: bool = True) -> None:
    """Install the dark Fusion proxy style and palette on the QApplication."""
    global _desktop_style
    app = QApplication.instance()
    if not isinstance(app, QApplication):
        return

    palette = QPalette()
    bg = QColor(COLORS["bg"])
    bg_alt = QColor(COLORS["bg_alt"])
    accent = QColor(COLORS["accent"])
    text = QColor(COLORS["text"])
    highlight = QColor("#2a6db5")

    palette.setColor(QPalette.ColorRole.Window, bg)
    palette.setColor(QPalette.ColorRole.WindowText, text)
    palette.setColor(QPalette.ColorRole.Base, bg_alt)
    palette.setColor(QPalette.ColorRole.AlternateBase, QColor(COLORS["alt_row"]))
    palette.setColor(QPalette.ColorRole.ToolTipBase, bg_alt)
    palette.setColor(QPalette.ColorRole.ToolTipText, text)
    palette.setColor(QPalette.ColorRole.Text, text)
    palette.setColor(QPalette.ColorRole.Button, accent)
    palette.setColor(QPalette.ColorRole.ButtonText, text)
    palette.setColor(QPalette.ColorRole.BrightText, QColor("#ffffff"))
    palette.setColor(QPalette.ColorRole.Link, QColor(COLORS["information"]))
    palette.setColor(QPalette.ColorRole.Highlight, highlight)
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor("#ffffff"))

    # Disabled state
    palette.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text, QColor("#666666"))
    palette.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.ButtonText, QColor("#666666"))

    if not _has_desktop_style(app):
        for _ in range(2):
            app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        if not _has_desktop_style(app):
            style = _DesktopStyle("Fusion")
            app.setStyle(style)
            _desktop_style = style
    if install_event_filter:
        install_ui_polish_filter()
    app.setPalette(palette)


def apply_dark_theme(window: QWidget) -> None:
    """Apply the dark palette and stylesheet to the application and window."""
    if isinstance(window, QApplication):
        raise TypeError("apply_dark_theme() expects a QWidget, not QApplication")
    apply_dark_app_style()
    window.setStyleSheet(STYLESHEET)
