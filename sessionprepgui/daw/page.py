"""Phase 3 (Session Assembly) page widget layout."""

from __future__ import annotations

from collections.abc import Sequence

from PySide6.QtCore import QEvent, QSize, Qt, QTimer
from PySide6.QtGui import QAction, QKeyEvent
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMenu,
    QSizePolicy,
    QStackedWidget,
    QTableWidget,
    QTabWidget,
    QToolBar,
    QToolButton,
    QTreeWidget,
    QVBoxLayout,
    QWidget,
)

from ..change_marker import install_tab_marker, use_marker_tab_bar
from ..controls import ElidingBannerLabel, FormActionButton, bind_primary_action, content_splitter
from ..theme import COLORS, CONTENT_INSET
from ..tracks.table_widgets import (
    _SETUP_RIGHT_PLACEHOLDER,
    _FolderDropTree,
    _SetupDragTable,
)
from ..waveform import WaveformPanel
from .banners import CollapsibleAuditBanner, SpaceSafeLinkButton
from .gap_mode_selector import StrippedGapsModeSelector
from .capabilities import capabilities_for_mode
from .signal_flow_panel import SignalFlowPanel
from .strip_bar import StripSilenceSubBar

_SETUP_TABLE_EXTRA_WIDTH = 30
_SETUP_RIGHT_MIN_WIDTH = 360
_SETUP_TRACK_NAME_MIN_WIDTH = 110

_FETCH_BUTTON_STYLE = """
QToolButton#fetchSplitButton {
    color: #dddddd;
    padding: 4px 18px 4px 8px;
    background: transparent;
    border: none;
}
QToolButton#fetchSplitButton:hover {
    background-color: #3a3a3a;
}
QToolButton#fetchSplitButton:pressed {
    background-color: #2a6db5;
}
QToolButton#fetchSplitButton:disabled {
    color: #aaaaaa;
    background: transparent;
}
QToolButton#fetchSplitButton::menu-button {
    width: 14px;
    border: none;
    background: transparent;
    subcontrol-origin: padding;
    subcontrol-position: right center;
}
QToolButton#fetchSplitButton::menu-button:hover {
    background-color: #3a3a3a;
}
"""


class _SpaceSafeToolButton(QToolButton):
    """Accept Space ShortcutOverride while focused so global playback Space never steals activation."""

    def event(self, event: QEvent) -> bool:
        if (
            event.type() == QEvent.Type.ShortcutOverride
            and isinstance(event, QKeyEvent)
            and event.key() == Qt.Key.Key_Space
        ):
            event.accept()
            return True
        return super().event(event)


class SessionAssemblyPage(QWidget):
    """Pure UI container for Phase 3 (Session Assembly)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.main_layout = QVBoxLayout(self)
        self.main_layout.setContentsMargins(0, 0, 0, 0)
        self.main_layout.setSpacing(0)

        self.toolbar = self._build_toolbar()
        self.main_layout.addWidget(self.toolbar)

        self.splitter = content_splitter()
        self.setup_table = self._build_setup_table()
        self.left_pane = self._build_left_pane()
        self.right_stack = self._build_right_stack()
        self.right_pane = self._build_right_pane()
        self.splitter.addWidget(self.left_pane)
        self.splitter.addWidget(self.right_pane)
        self.splitter.setStretchFactor(0, 1)
        self.splitter.setStretchFactor(1, 1)
        self.schedule_splitter_fit()

        self.wf_panel = self._build_waveform_panel()
        self.wf_toggle = self.wf_panel.disclosure_button

        self.v_splitter = content_splitter(Qt.Orientation.Vertical)
        self.v_splitter.addWidget(self.splitter)
        self.v_splitter.addWidget(self.wf_panel)
        self.v_splitter.setCollapsible(1, False)
        self.v_splitter.setSizes([680, 320])
        self.wf_panel.set_expanded(False)
        self.main_layout.addWidget(self.v_splitter, 1)

    def _build_waveform_panel(self) -> WaveformPanel:
        panel = WaveformPanel(analysis_mode=False)

        self.strip_toggle_btn = _SpaceSafeToolButton(panel)
        self.strip_toggle_btn.setText("\u2713 Strip Silence")
        self.strip_toggle_btn.setCheckable(True)
        self.strip_toggle_btn.setChecked(True)
        self.strip_toggle_btn.setToolTip("Show or hide live Strip Silence preview overlay and sliders")
        self.strip_toggle_btn.toggled.connect(
            lambda checked: self.strip_toggle_btn.setText("\u2713 Strip Silence" if checked else "Strip Silence")
        )
        self.strip_toggle_btn.setStyleSheet(
            "QToolButton { padding: 0 8px; border: 2px solid transparent; border-radius: 3px; }"
            "QToolButton:checked { background-color: #1b4146; color: #5ae6e6; border: 1px solid #389499; }"
            f'QToolButton[keyboardFocus="true"]:focus, QToolButton:checked[keyboardFocus="true"]:focus {{ border: 2px solid {COLORS["information"]}; }}'
        )
        panel.add_header_tool_button(self.strip_toggle_btn)

        self.strip_badge_label = QLabel("", panel)
        self.strip_badge_label.setObjectName("stripSummaryBadge")
        self.strip_badge_label.setProperty("wantedVisible", False)
        self.strip_badge_label.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self.strip_badge_label.setStyleSheet(
            "QLabel#stripSummaryBadge { background-color: #252e36; color: #a6e0e6; "
            "border: 1px solid #3d5a66; border-radius: 10px; padding: 2px 9px; margin-right: 6px; font-size: 8.5pt; }"
        )
        panel.set_header_status_badge(self.strip_badge_label)

        self.strip_bar = StripSilenceSubBar(panel)
        panel.insert_body_banner(self.strip_bar)

        self.gap_mode_selector = StrippedGapsModeSelector(panel)
        panel.add_transport_control(self.gap_mode_selector)
        return panel

    def _build_toolbar(self) -> QToolBar:
        toolbar = QToolBar("Session Setup")
        toolbar.setIconSize(QSize(16, 16))
        toolbar.setMovable(False)
        toolbar.setFloatable(False)

        self.daw_combo = QComboBox()
        self.daw_combo.setMinimumWidth(140)
        self.daw_combo.setMaximumWidth(300)
        toolbar.addWidget(self.daw_combo)

        self.daw_check_label = QLabel("")
        self.daw_check_label.setContentsMargins(6, 0, 0, 0)
        self.daw_check_label.setMaximumWidth(260)
        toolbar.addWidget(self.daw_check_label)

        self.reset_manifest_action = QAction("Reset DAW Track List", self)
        self.reset_manifest_action.setToolTip(
            "Remove duplicate DAW tracks and restore default DAW track names"
        )
        self.reset_manifest_action.setEnabled(False)

        toolbar.addSeparator()
        toolbar.addAction(self.reset_manifest_action)

        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        toolbar.addWidget(spacer)

        self._build_fetch_buttons(toolbar)

        self.auto_assign_action = QAction("Auto-Assign", self)
        self.auto_assign_action.setEnabled(False)
        toolbar.addAction(self.auto_assign_action)

        self.unassign_all_action = QAction("Unassign All", self)
        self.unassign_all_action.setToolTip("Clear all local DAW folder assignments")
        self.unassign_all_action.setEnabled(False)
        toolbar.addAction(self.unassign_all_action)

        self.transfer_action = QAction("Create", self)
        self.transfer_action.setEnabled(False)
        toolbar.addAction(self.transfer_action)
        bind_primary_action(toolbar, self.transfer_action)
        return toolbar

    def _build_fetch_buttons(self, toolbar: QToolBar) -> None:
        self.fetch_action = QToolButton(self)
        self.fetch_action.setObjectName("fetchSplitButton")
        self.fetch_action.setText("Fetch")
        self.fetch_action.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        self.fetch_action.setPopupMode(QToolButton.ToolButtonPopupMode.MenuButtonPopup)
        self.fetch_action.setStyleSheet(_FETCH_BUTTON_STYLE)
        self.fetch_action.setEnabled(False)

        fetch_menu = QMenu(self.fetch_action)
        self.fetch_cached_action = fetch_menu.addAction("Fetch (cached)")
        self.fetch_ignore_cache_action = fetch_menu.addAction("Fetch (ignore cache)")

        self.fetch_menu_button = QToolButton(self)
        self.fetch_menu_button.setText("v")
        self.fetch_menu_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        self.fetch_menu_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.fetch_menu_button.setMenu(fetch_menu)
        self.fetch_menu_button.setFixedWidth(14)
        self.fetch_menu_button.setEnabled(False)
        self.fetch_menu_button.hide()

        self.fetch_action.setMenu(fetch_menu)
        toolbar.addWidget(self.fetch_action)

    def _build_setup_table(self) -> _SetupDragTable:
        table = _SetupDragTable()
        table.setColumnCount(8)
        table.setHorizontalHeaderLabels(
            ["Track Name", "\u2713", "File", "Ch", "Clip Gain", "Fader Gain", "Group", "Strip"]
        )
        table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        table.setSelectionMode(QTableWidget.SelectionMode.ExtendedSelection)
        table.setEditTriggers(QTableWidget.EditTrigger.DoubleClicked)
        table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        table.verticalHeader().setDefaultSectionSize(24)
        table.verticalHeader().setVisible(False)
        table.setMinimumWidth(300)
        table.setShowGrid(True)
        table.setAlternatingRowColors(True)
        table.setSortingEnabled(True)

        sh = table.horizontalHeader()
        sh.setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        sh.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        sh.setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)
        sh.resizeSection(1, 24)
        sh.setSectionResizeMode(2, QHeaderView.ResizeMode.Interactive)
        sh.setSectionResizeMode(3, QHeaderView.ResizeMode.Fixed)
        sh.setSectionResizeMode(4, QHeaderView.ResizeMode.Interactive)
        sh.setSectionResizeMode(5, QHeaderView.ResizeMode.Interactive)
        sh.setSectionResizeMode(6, QHeaderView.ResizeMode.Interactive)
        sh.setSectionResizeMode(7, QHeaderView.ResizeMode.Interactive)
        sh.resizeSection(2, 170)
        sh.resizeSection(3, 30)
        sh.resizeSection(4, 86)
        sh.resizeSection(5, 86)
        sh.resizeSection(6, 100)
        sh.resizeSection(7, 124)
        return table

    def _build_left_pane(self) -> QWidget:
        pane = QWidget()
        lay = QVBoxLayout(pane)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(self.setup_table, 1)
        self.setup_footer_label = QLabel("")
        self.setup_footer_label.setObjectName("setupLeafBalanceFooter")
        self.setup_footer_label.setStyleSheet(
            f"QLabel#setupLeafBalanceFooter {{ background-color: {COLORS['surface']}; "
            f"border-top: 1px solid {COLORS['accent']}; color: {COLORS['metadata']}; padding: 4px 8px; }}"
        )
        self.setup_footer_label.setWordWrap(True)
        self.setup_footer_label.hide()
        lay.addWidget(self.setup_footer_label)
        return pane

    def set_leaf_balance_summary(self, text: str, *, shifted: bool = False) -> None:
        if not text:
            self.setup_footer_label.hide()
            self.setup_footer_label.setText("")
            return
        col = COLORS["information"] if shifted else COLORS["metadata"]
        self.setup_footer_label.setStyleSheet(
            f"QLabel#setupLeafBalanceFooter {{ background-color: {COLORS['surface']}; "
            f"border-top: 1px solid {COLORS['accent']}; color: {col}; padding: 4px 8px; }}"
        )
        self.setup_footer_label.setText(text)
        self.setup_footer_label.show()

    def _build_right_stack(self) -> QStackedWidget:
        stack = QStackedWidget()

        placeholder = QWidget()
        p_layout = QVBoxLayout(placeholder)
        p_layout.setContentsMargins(*(CONTENT_INSET,) * 4)
        p_layout.addStretch(2)
        p_label = QLabel("Connect to a DAW to configure routing")
        p_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        p_label.setStyleSheet(f"color: {COLORS['dim']}; font-size: 13pt;")
        p_layout.addWidget(p_label)
        p_layout.addStretch(3)
        stack.addWidget(placeholder)

        tree_page = QWidget()
        t_layout = QVBoxLayout(tree_page)
        t_layout.setContentsMargins(*(CONTENT_INSET,) * 4)
        t_layout.setSpacing(CONTENT_INSET)

        proj_row = QWidget()
        proj_layout = QHBoxLayout(proj_row)
        proj_layout.setContentsMargins(0, 0, 0, 0)
        proj_layout.setSpacing(8)
        proj_layout.addWidget(QLabel("<b>Project Name:</b>"))
        self.project_name_edit = QLineEdit()
        self.project_name_edit.setPlaceholderText("Enter project name...")
        proj_layout.addWidget(self.project_name_edit, 1)
        self.open_project_btn = FormActionButton("Open Project Folder")
        proj_layout.addWidget(self.open_project_btn)
        t_layout.addWidget(proj_row)

        self.rollback_banner = self._build_rollback_banner()
        t_layout.addWidget(self.rollback_banner)

        self.right_tabs = QTabWidget()
        self.right_tabs.setStyleSheet("QTabWidget::pane { border: none; margin: 0; padding: 0; }")
        use_marker_tab_bar(self.right_tabs)
        self.right_tabs.setDocumentMode(True)

        routing_tab = self._build_routing_tab()
        self.signal_flow_panel = SignalFlowPanel()
        self.right_tabs.addTab(routing_tab, "Routing && Folders")
        self.right_tabs.addTab(self.signal_flow_panel, "Signal Flow")
        install_tab_marker(self.right_tabs, 1)
        self.right_tabs.setTabEnabled(1, False)
        self.right_tabs.tabBar().hide()
        t_layout.addWidget(self.right_tabs, 1)

        stack.addWidget(tree_page)
        stack.setCurrentIndex(_SETUP_RIGHT_PLACEHOLDER)
        return stack

    def _build_right_pane(self) -> QWidget:
        pane = QWidget()
        lay = QVBoxLayout(pane)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self.offline_not_ready_banner = self._build_offline_not_ready_banner()
        lay.addWidget(self.offline_not_ready_banner)
        lay.addWidget(self.right_stack, 1)
        return pane

    def _build_offline_not_ready_banner(self) -> QWidget:
        wrapper = QWidget()
        w_lay = QVBoxLayout(wrapper)
        w_lay.setContentsMargins(CONTENT_INSET, CONTENT_INSET, CONTENT_INSET, 0)
        w_lay.setSpacing(0)

        banner = QWidget()
        banner.setObjectName("offlineNotReadyBanner")
        banner.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        banner.setStyleSheet(
            "QWidget#offlineNotReadyBanner { background-color: #2a251b; "
            "border: 1px solid #5c4a26; border-left: 3px solid #e6a23c; border-radius: 2px; }"
        )
        lay = QHBoxLayout(banner)
        lay.setContentsMargins(10, 6, 10, 6)
        lay.setSpacing(10)
        self.offline_not_ready_label = QLabel("")
        self.offline_not_ready_label.setWordWrap(True)
        self.offline_not_ready_label.setStyleSheet("border: none; background: transparent; color: #eed9b8;")
        lay.addWidget(self.offline_not_ready_label, 1)
        self.open_pt_settings_btn = FormActionButton("Open Pro Tools Settings\u2026")
        self.open_pt_settings_btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.open_pt_settings_btn.setStyleSheet(
            f'QPushButton[keyboardFocus="true"]:focus {{ border: 2px solid {COLORS["information"]}; }}'
        )
        lay.addWidget(self.open_pt_settings_btn)
        w_lay.addWidget(banner)
        wrapper.hide()
        return wrapper

    def _build_rollback_banner(self) -> QWidget:
        banner = QWidget()
        banner.setObjectName("rollbackBanner")
        banner.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        banner.setStyleSheet(
            f"QWidget#rollbackBanner {{ background-color: #2e1a1a; border: 1px solid #6e3030; "
            f"border-left: 3px solid {COLORS['problems']}; border-radius: 2px; }}"
        )
        r_lay = QHBoxLayout(banner)
        r_lay.setContentsMargins(8, 6, 8, 6)
        r_lay.setSpacing(8)
        self.rollback_label = QLabel("")
        self.rollback_label.setWordWrap(True)
        self.rollback_label.setStyleSheet(f"border: none; background: transparent; color: {COLORS['text']};")
        r_lay.addWidget(self.rollback_label, 1)
        self.open_log_btn = FormActionButton("Open Log Viewer")
        self.open_log_btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.open_log_btn.setStyleSheet(
            f'QPushButton[keyboardFocus="true"]:focus {{ border: 2px solid {COLORS["information"]}; }}'
        )
        r_lay.addWidget(self.open_log_btn)
        banner.hide()
        return banner

    @staticmethod
    def _build_amber_notice_banner(object_name: str) -> tuple[QWidget, ElidingBannerLabel]:
        banner = QWidget()
        banner.setObjectName(object_name)
        banner.setFixedHeight(28)
        banner.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        banner.setStyleSheet(
            f"QWidget#{object_name} {{ background-color: rgba(230, 162, 60, 26); "
            f"border: 1px solid rgba(230, 162, 60, 115); "
            f"border-left: 3px solid {COLORS['attention']}; border-radius: 2px; }}"
        )
        lay = QHBoxLayout(banner)
        lay.setContentsMargins(8, 0, 8, 0)
        lay.setSpacing(6)
        label = ElidingBannerLabel("", banner)
        label.setStyleSheet(f"border: none; background: transparent; color: {COLORS['attention']};")
        lay.addWidget(label, 1)
        banner.hide()
        return banner, label

    def _build_routing_tab(self) -> QWidget:
        tab = QWidget()
        self._routing_tab_layout = QVBoxLayout(tab)
        self._routing_tab_layout.setContentsMargins(0, 0, 0, 0)
        self._routing_tab_layout.setSpacing(6)

        self.ptx_summary_bar = QWidget()
        self.ptx_summary_bar.setObjectName("ptxSummaryBar")
        self.ptx_summary_bar.setFixedHeight(28)
        self.ptx_summary_bar.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.ptx_summary_bar.setStyleSheet(
            f"QWidget#ptxSummaryBar {{ background-color: {COLORS['surface']}; "
            f"border: 1px solid {COLORS['accent']}; border-radius: 2px; }}"
        )
        s_lay = QHBoxLayout(self.ptx_summary_bar)
        s_lay.setContentsMargins(8, 0, 8, 0)
        s_lay.setSpacing(8)
        self.ptx_summary_label = ElidingBannerLabel("", self.ptx_summary_bar)
        self.ptx_summary_label.setStyleSheet(f"border: none; background: transparent; color: {COLORS['metadata']};")
        s_lay.addWidget(self.ptx_summary_label, 1)
        self.edit_config_btn = SpaceSafeLinkButton("Edit in Session Config", parent=self.ptx_summary_bar)
        s_lay.addWidget(self.edit_config_btn, 0)
        self.ptx_summary_bar.hide()
        self._routing_tab_layout.addWidget(self.ptx_summary_bar)

        self.no_donor_banner = CollapsibleAuditBanner("dawNoDonorBanner", tab)
        self.no_donor_label = self.no_donor_banner.summary_label
        self._routing_tab_layout.addWidget(self.no_donor_banner)

        self.gain_staging_warning_banner, self.gain_staging_warning_label = self._build_amber_notice_banner(
            "dawGainStagingWarningBanner"
        )
        self._routing_tab_layout.addWidget(self.gain_staging_warning_banner)

        self.folder_tree = _FolderDropTree()
        self.folder_tree.setHeaderLabels(["Folder / Track"])
        self.folder_tree.setSelectionMode(QTreeWidget.SelectionMode.ExtendedSelection)
        self.folder_tree.setAlternatingRowColors(True)
        self.folder_tree.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.folder_tree.setStyleSheet(
            "QTreeWidget::item:selected { background-color: rgba(42, 109, 181, 128); }"
        )
        self._routing_tab_layout.addWidget(self.folder_tree, 1)
        return tab

    def set_daw_mode(self, mode: str, *, is_blank_project: bool = False) -> None:
        """Toggle right-pane tabs, summary bar, setup Column 4 header, and enriched folder tree."""
        caps = capabilities_for_mode(mode)
        enriched = caps.enriched_tree
        self.right_tabs.setTabEnabled(1, caps.supports_signal_flow)
        self.right_tabs.tabBar().setVisible(enriched)
        self.ptx_summary_bar.setVisible(enriched)
        self.no_donor_banner.collapse()
        if mode not in ("dawproject", "reaper", "logic", "studiopro", "cubase"):
            self.no_donor_banner.hide()
        if mode != "protools":
            self.rollback_banner.hide()
        if not enriched:
            self.offline_not_ready_banner.hide()
        strip_supported = caps.supports_strip_silence
        self.setup_table.setColumnHidden(7, not strip_supported)
        self.wf_panel.set_header_control_wanted(self.strip_toggle_btn, strip_supported)
        self.wf_panel.set_transport_control_visible(self.gap_mode_selector, strip_supported)
        if not strip_supported:
            self.strip_bar.hide()
            self.strip_badge_label.setProperty("wantedVisible", False)
            self.strip_badge_label.hide()
            self.wf_panel.waveform.clear_strip_silence_overlay()
        else:
            self.strip_bar.setVisible(self.strip_toggle_btn.isChecked())
        pane_border = f"1px solid {COLORS['border']}" if enriched else "none"
        self.right_tabs.setStyleSheet(
            f"QTabWidget::pane {{ border: none; border-top: {pane_border}; margin: 0; padding: 0; }}"
        )
        self._routing_tab_layout.setContentsMargins(0, 6 if enriched else 0, 0, 0)

        hdr_item = self.setup_table.horizontalHeaderItem(4)
        if hdr_item is not None:
            hdr_item.setText(caps.default_gain_col_label)

        if not enriched:
            self.right_tabs.setCurrentIndex(0)
            self.rollback_banner.hide()
            self.folder_tree.setColumnCount(1)
            self.folder_tree.setHeaderLabels(["Folder / Track"])
            self.folder_tree.header().setStretchLastSection(True)
            return
        self.folder_tree.setColumnCount(4)
        labels = caps.folder_tree_headers(is_blank_project=is_blank_project)
        if mode == "cubase":
            widths = (185, 165, 185, 260)
        elif mode in ("dawproject", "reaper", "logic", "studiopro"):
            widths = (210, 110, 270, 220)
        else:
            widths = (220, 115, 195, 210)
        self.folder_tree.setHeaderLabels(labels)
        hdr = self.folder_tree.header()
        for col, width in enumerate(widths):
            hdr.setSectionResizeMode(col, QHeaderView.ResizeMode.Interactive)
            self.folder_tree.setColumnWidth(col, width)
        hdr.setStretchLastSection(True)

    def set_setup_gain_column_label(self, label: str) -> None:
        """Update Setup Table column 4 header text (e.g., ``Slot 1 Trim`` vs. ``Clip Gain``)."""
        hdr_item = self.setup_table.horizontalHeaderItem(4)
        if hdr_item is not None:
            hdr_item.setText(label)

    def set_protools_mode(self, enabled: bool) -> None:
        """Backward-compatible wrapper for toggling Pro Tools enriched mode."""
        self.set_daw_mode("protools" if enabled else "basic")

    def set_summary_text(self, text: str, tooltip: str | None = None) -> None:
        """Update the single-line Phase 3 configuration strip and its structured hover tooltip."""
        self.ptx_summary_label.setText(text)
        tip = tooltip if tooltip is not None else text
        self.ptx_summary_label.setToolTip(tip)
        self.ptx_summary_bar.setToolTip(tip)

    def set_audit_warnings(self, warnings: Sequence[str], *, is_blank_project: bool = False) -> None:
        """Show or hide the collapsible amber template/blank audit banner."""
        self.no_donor_banner.set_audit_warnings(warnings, is_blank_project=is_blank_project)

    def set_dawproject_donor_warning(self, message: str, *, is_blank_project: bool = False) -> None:
        """Show or hide the amber DAWproject donor / audit inline notice."""
        self.no_donor_banner.set_plain_warning(message, is_blank_project=is_blank_project)

    def set_gain_staging_warning(self, message: str, *, tooltip: str | None = None) -> None:
        """Show or hide the single-line amber gain-staging notice (e.g. fader_only + Unity)."""
        if message:
            self.gain_staging_warning_label.setText(f"\u26a0  {message}")
            tip = tooltip if tooltip is not None else message
            self.gain_staging_warning_label.setToolTip(tip)
            self.gain_staging_warning_banner.setToolTip(tip)
            self.gain_staging_warning_banner.show()
        else:
            self.gain_staging_warning_label.setText("")
            self.gain_staging_warning_label.setToolTip("")
            self.gain_staging_warning_banner.setToolTip("")
            self.gain_staging_warning_banner.hide()

    def show_rollback_notice(self, detail: str) -> None:
        self.rollback_label.setText(f"\u2715  {detail}")
        self.rollback_banner.show()

    def clear_rollback_notice(self) -> None:
        self.rollback_banner.hide()

    def set_offline_not_ready_notice(
        self, message: str, *, button_text: str | None = None
    ) -> None:
        """Show or hide the amber offline-template not-ready recovery banner."""
        if message:
            self.open_pt_settings_btn.setText(button_text or "Open Pro Tools Settings\u2026")
            self.offline_not_ready_label.setText(message)
            self.offline_not_ready_banner.show()
        else:
            self.offline_not_ready_label.setText("")
            self.offline_not_ready_banner.hide()

    def apply_table_column_modes(self) -> None:
        """Restore the intended setup-table resize behavior after auto-fit."""
        header = self.setup_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)
        header.resizeSection(1, 24)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Interactive)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.Fixed)
        for col in range(4, self.setup_table.columnCount()):
            header.setSectionResizeMode(col, QHeaderView.ResizeMode.Interactive)

    def table_content_width(self) -> int:
        header = self.setup_table.horizontalHeader()
        for col in range(self.setup_table.columnCount()):
            if not self.setup_table.isColumnHidden(col):
                header.setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
        self.setup_table.resizeColumnsToContents()
        col0_w = max(_SETUP_TRACK_NAME_MIN_WIDTH, header.sectionSize(0))
        width = col0_w + sum(
            header.sectionSize(col)
            for col in range(1, self.setup_table.columnCount())
            if not self.setup_table.isColumnHidden(col)
        )
        self.apply_table_column_modes()
        return width + self.setup_table.verticalHeader().width() + _SETUP_TABLE_EXTRA_WIDTH

    def fit_splitter_to_table(self) -> None:
        total_width = self.splitter.width() - self.splitter.handleWidth()
        if total_width <= 0:
            return
        table_width = self.table_content_width()
        min_left = self.setup_table.minimumWidth()
        max_left = max(min_left, total_width - _SETUP_RIGHT_MIN_WIDTH - 2 * CONTENT_INSET)
        left_width = min(max(table_width, min_left), max_left)
        self.splitter.setSizes([left_width, max(0, total_width - left_width)])

    def schedule_splitter_fit(self) -> None:
        QTimer.singleShot(0, self.fit_splitter_to_table)
