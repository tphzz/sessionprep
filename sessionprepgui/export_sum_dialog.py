"""Modal dialog for on-demand pure unaltered stereo sum WAV export."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from sessionpreplib.raw_sum import (
    RawSumFormat,
    RawSumOptions,
    RawSumTrackSource,
    RawSumValidation,
    ResolvedPanLaw,
    parse_pan_law_mode,
    validate_output_sum_path,
    validate_raw_sum_sources,
)

from .theme import COLORS

_DIALOG_WIDTH = 600
_PAN_LAW_FIXED_CHOICES: tuple[tuple[str, str], ...] = (
    ("0.0", "0.0 dB \u2014 Pure unweighted sum"),
    ("-2.5", "\u22122.5 dB"),
    ("-3.0", "\u22123.0 dB \u2014 Equal Power"),
    ("-4.5", "\u22124.5 dB"),
    ("-6.0", "\u22126.0 dB \u2014 Linear"),
)
_FORMAT_CHOICES: tuple[tuple[RawSumFormat, str], ...] = (
    ("float32", "32-bit Float WAV (Recommended \u2014 no clipping)"),
    ("float64", "64-bit Float WAV"),
    ("pcm24", "24-bit PCM WAV (clips above 0 dBFS)"),
)


@dataclass(frozen=True, slots=True)
class ExportSumDialogContext:
    """Inputs pre-populating :class:`ExportUnalteredSumDialog`."""

    default_output_path: str
    all_sources: tuple[RawSumTrackSource, ...]
    assigned_sources: tuple[RawSumTrackSource, ...] = ()
    default_assigned_only: bool = False
    active_daw_pan_law: ResolvedPanLaw | None = None
    initial_format: RawSumFormat = "float32"
    initial_pan_law_mode: str = "match_daw"


@dataclass(frozen=True, slots=True)
class ExportSumDialogResult:
    """Validated user selections returned when the dialog is accepted."""

    output_path: str
    sources: tuple[RawSumTrackSource, ...]
    options: RawSumOptions
    selected_format: RawSumFormat
    selected_pan_law_mode: str


def _format_duration_mmss(frames: int, samplerate: int | None) -> str:
    if not samplerate or samplerate <= 0 or frames <= 0:
        return "00:00"
    total_sec = int(round(frames / float(samplerate)))
    mins, secs = divmod(total_sec, 60)
    return f"{mins:02d}:{secs:02d}"


def _format_sr_label(samplerate: int | None) -> str:
    if not samplerate or samplerate <= 0:
        return "mixed rates"
    khz = samplerate / 1000.0
    return f"{khz:.1f} kHz" if abs(khz - round(khz)) > 1e-6 else f"{int(round(khz))} kHz"


def _build_banner(object_name: str, bg: str, border: str, rail: str, title_color: str) -> tuple[QFrame, QLabel, QLabel]:
    frame = QFrame()
    frame.setObjectName(object_name)
    frame.setStyleSheet(
        f"QFrame#{object_name} {{"
        f" background-color: {bg}; border: 1px solid {border};"
        f" border-left: 3px solid {rail}; border-radius: 3px;"
        "}"
    )
    lay = QVBoxLayout(frame)
    lay.setContentsMargins(10, 8, 10, 8)
    lay.setSpacing(2)
    title_lbl = QLabel("")
    title_lbl.setWordWrap(True)
    title_lbl.setStyleSheet(f"color: {title_color}; font-weight: bold; font-size: 9pt; background: transparent;")
    body_lbl = QLabel("")
    body_lbl.setWordWrap(True)
    body_lbl.setStyleSheet(f"color: {COLORS['text']}; font-size: 8.5pt; background: transparent;")
    lay.addWidget(title_lbl)
    lay.addWidget(body_lbl)
    frame.setVisible(False)
    return frame, title_lbl, body_lbl


class ExportUnalteredSumDialog(QDialog):
    """Compact dark Fusion modal for configuring an unaltered stereo sum WAV export."""

    def __init__(self, ctx: ExportSumDialogContext, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._ctx = ctx
        self._validation_cache: dict[bool, RawSumValidation] = {}
        self._confirmed_browse_path: str = ""
        self._result: ExportSumDialogResult | None = None
        self.setObjectName("exportUnalteredSumDialog")
        self.setWindowTitle("Export Unaltered Sum")
        self.setModal(True)
        self.setFixedWidth(_DIALOG_WIDTH)
        self._build_ui()
        self._apply_initial_selections()
        self._refresh_state()

    def result_config(self) -> ExportSumDialogResult | None:
        """Return the accepted export configuration, or ``None`` if cancelled."""
        return self._result

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 16)
        root.setSpacing(12)

        title = QLabel("Export Unaltered Sum")
        title.setStyleSheet(f"color: {COLORS['text']}; font-size: 13pt; font-weight: bold;")
        root.addWidget(title)

        subtitle = QLabel(
            "Write a pure, unaltered stereo WAV sum of the raw source tracks for DAW null "
            "testing or rough-mix referencing."
        )
        subtitle.setWordWrap(True)
        subtitle.setStyleSheet(f"color: {COLORS['dim']}; font-size: 9pt;")
        root.addWidget(subtitle)

        form = QGridLayout()
        form.setHorizontalSpacing(12)
        form.setVerticalSpacing(8)
        form.setColumnMinimumWidth(0, 108)
        form.setColumnStretch(1, 1)

        self._build_output_row(form, 0)
        self._build_tracks_row(form, 1)
        self._build_pan_law_row(form, 3)
        self._build_format_row(form, 5)
        root.addLayout(form)

        # Inline banners mounted strictly below Format so form controls never shift under cursor.
        self._blocking_banner, self._blocking_title, self._blocking_body = _build_banner(
            "exportSumBlockingBanner", "#2e1a1a", "#6b2e2e", "#ff4444", "#ff9494",
        )
        root.addWidget(self._blocking_banner)

        self._warning_banner, self._warning_title, self._warning_body = _build_banner(
            "exportSumWarningBanner", "#2a251b", "#6b5428", "#ffaa00", "#ffd080",
        )
        self._warning_title.setText("24-bit PCM clips above 0 dBFS")
        self._warning_body.setText(
            "Unaltered sums frequently exceed 0 dBFS; choose 32-bit Float WAV for lossless null testing."
        )
        root.addWidget(self._warning_banner)

        guarantee = QFrame()
        guarantee.setObjectName("exportSumGuaranteeStrip")
        guarantee.setStyleSheet(
            "QFrame#exportSumGuaranteeStrip {"
            " background-color: #242424; border: 1px solid #383838; border-radius: 4px;"
            "}"
        )
        g_lay = QHBoxLayout(guarantee)
        g_lay.setContentsMargins(10, 7, 10, 7)
        g_lbl = QLabel(
            "Raw unaltered audio \u00b7 0.0 dB gain \u00b7 no repairs \u00b7 no Strip Silence "
            "\u00b7 sample-0 aligned."
        )
        g_lbl.setWordWrap(True)
        g_lbl.setStyleSheet("color: #b0b0b0; font-size: 8.5pt; background: transparent;")
        g_lay.addWidget(g_lbl)
        root.addWidget(guarantee)

        self._build_footer(root)

    def _make_row_label(self, text: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setStyleSheet(f"color: {COLORS['text']}; font-size: 9pt;")
        lbl.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        return lbl

    def _build_output_row(self, form: QGridLayout, row: int) -> None:
        form.addWidget(self._make_row_label("Output file:"), row, 0)
        box = QHBoxLayout()
        box.setSpacing(6)
        self._path_edit = QLineEdit(self._ctx.default_output_path)
        self._path_edit.setObjectName("exportSumPathEdit")
        self._path_edit.textChanged.connect(self._on_path_changed)
        box.addWidget(self._path_edit, 1)
        self._browse_btn = QPushButton("Browse\u2026")
        self._browse_btn.setObjectName("exportSumBrowseButton")
        self._browse_btn.clicked.connect(self._on_browse)
        box.addWidget(self._browse_btn, 0)
        form.addLayout(box, row, 1)

    def _build_tracks_row(self, form: QGridLayout, row: int) -> None:
        form.addWidget(self._make_row_label("Tracks:"), row, 0)
        has_split_scope = 0 < len(self._ctx.assigned_sources) < len(self._ctx.all_sources)
        self._scope_combo: QComboBox | None = None
        if has_split_scope:
            combo = QComboBox()
            combo.setObjectName("exportSumTracksCombo")
            n_ass = len(self._ctx.assigned_sources)
            n_all = len(self._ctx.all_sources)
            combo.addItem(f"Phase 3 assigned tracks ({n_ass} of {n_all})", True)
            combo.addItem(f"All session tracks ({n_all})", False)
            combo.currentIndexChanged.connect(lambda _idx: self._refresh_state())
            self._scope_combo = combo
            form.addWidget(combo, row, 1)
        else:
            n_all = len(self._ctx.all_sources)
            summary = QLabel(f"All session tracks ({n_all})")
            summary.setObjectName("exportSumTracksSummary")
            summary.setStyleSheet(f"color: {COLORS['text']}; font-size: 9pt;")
            form.addWidget(summary, row, 1)

        self._tracks_caption = QLabel("")
        self._tracks_caption.setObjectName("exportSumTracksCaption")
        self._tracks_caption.setStyleSheet(f"color: {COLORS['dim']}; font-size: 8.5pt;")
        form.addWidget(self._tracks_caption, row + 1, 1)

    def _build_pan_law_row(self, form: QGridLayout, row: int) -> None:
        form.addWidget(self._make_row_label("Mono pan law:"), row, 0)
        self._pan_combo = QComboBox()
        self._pan_combo.setObjectName("exportSumPanLawCombo")
        daw = self._ctx.active_daw_pan_law
        if daw is not None:
            self._pan_combo.addItem(
                f"Match active DAW \u2014 {daw.source_label} ({daw.format_badge()})",
                "match_daw",
            )
        for mode_id, label in _PAN_LAW_FIXED_CHOICES:
            self._pan_combo.addItem(label, mode_id)
        self._pan_combo.currentIndexChanged.connect(lambda _idx: self._refresh_state())
        form.addWidget(self._pan_combo, row, 1)

        self._pan_caption = QLabel("")
        self._pan_caption.setObjectName("exportSumPanLawCaption")
        self._pan_caption.setWordWrap(True)
        self._pan_caption.setStyleSheet(f"color: {COLORS['dim']}; font-size: 8.5pt;")
        form.addWidget(self._pan_caption, row + 1, 1)

    def _build_format_row(self, form: QGridLayout, row: int) -> None:
        form.addWidget(self._make_row_label("Format:"), row, 0)
        self._format_combo = QComboBox()
        self._format_combo.setObjectName("exportSumFormatCombo")
        for fmt_id, label in _FORMAT_CHOICES:
            self._format_combo.addItem(label, fmt_id)
        self._format_combo.currentIndexChanged.connect(lambda _idx: self._refresh_state())
        form.addWidget(self._format_combo, row, 1)

    def _build_footer(self, root: QVBoxLayout) -> None:
        row = QHBoxLayout()
        row.setSpacing(8)
        row.addStretch(1)
        self._cancel_btn = QPushButton("Cancel")
        self._cancel_btn.setObjectName("exportSumCancelButton")
        self._cancel_btn.clicked.connect(self.reject)
        row.addWidget(self._cancel_btn)

        self._export_btn = QPushButton("Export")
        self._export_btn.setObjectName("exportSumExportButton")
        self._export_btn.setDefault(True)
        self._export_btn.setStyleSheet(
            "QPushButton {"
            " background-color: #2a6db5; border: 1px solid #3c82cc; border-radius: 3px;"
            " color: #ffffff; font-weight: bold; padding: 5px 18px;"
            "}"
            "QPushButton:hover { background-color: #327bc7; }"
            "QPushButton:pressed { background-color: #235c9a; }"
            "QPushButton:disabled { background-color: #303030; border-color: #444444; color: #7a7a7a; }"
            'QPushButton[keyboardFocus="true"]:focus { border: 2px solid #4499ff; }'
        )
        self._export_btn.clicked.connect(self._on_accept)
        row.addWidget(self._export_btn)
        root.addLayout(row)

    def _apply_initial_selections(self) -> None:
        if self._scope_combo is not None:
            want_assigned = bool(self._ctx.default_assigned_only)
            idx = self._scope_combo.findData(want_assigned)
            if idx >= 0:
                self._scope_combo.setCurrentIndex(idx)

        target_pan = self._ctx.initial_pan_law_mode or "match_daw"
        if target_pan == "match_daw" and self._ctx.active_daw_pan_law is None:
            target_pan = "0.0"
        pan_idx = self._pan_combo.findData(target_pan)
        if pan_idx >= 0:
            self._pan_combo.setCurrentIndex(pan_idx)

        fmt_idx = self._format_combo.findData(self._ctx.initial_format)
        if fmt_idx >= 0:
            self._format_combo.setCurrentIndex(fmt_idx)

    def _is_assigned_scope(self) -> bool:
        if self._scope_combo is None:
            return False
        return bool(self._scope_combo.currentData())

    def _current_sources(self) -> tuple[RawSumTrackSource, ...]:
        return self._ctx.assigned_sources if self._is_assigned_scope() else self._ctx.all_sources

    def _current_validation(self) -> RawSumValidation:
        assigned = self._is_assigned_scope()
        cached = self._validation_cache.get(assigned)
        if cached is None:
            cached = validate_raw_sum_sources(self._current_sources())
            self._validation_cache[assigned] = cached
        return cached

    def _on_path_changed(self, text: str) -> None:
        if os.path.normcase(os.path.normpath(text.strip())) != self._confirmed_browse_path:
            self._confirmed_browse_path = ""
        self._refresh_state()

    def _on_browse(self) -> None:
        start = self._path_edit.text().strip() or self._ctx.default_output_path
        chosen, _ = QFileDialog.getSaveFileName(
            self,
            "Export Unaltered Sum WAV",
            start,
            "WAV Audio (*.wav);;All Files (*)",
        )
        if not chosen:
            return
        already_wav = chosen.lower().endswith(".wav")
        if not already_wav:
            chosen = f"{chosen}.wav"
        self._confirmed_browse_path = os.path.normcase(os.path.normpath(chosen)) if already_wav else ""
        self._path_edit.setText(chosen)

    def _pan_caption_text(self, val: RawSumValidation) -> str:
        if val.track_count > 0 and val.mono_count == 0 and not val.multichannel_tracks:
            return "All tracks are stereo \u2014 mono pan law has no effect."
        mode = str(self._pan_combo.currentData() or "0.0")
        daw = self._ctx.active_daw_pan_law
        if mode == "match_daw" and daw is not None:
            unity = " \u00b7 0.0 dB center unity" if daw.compensated else ""
            if daw.template_name:
                return (
                    f"Auto-matched to active Phase 3 template: {daw.template_name} "
                    f"({daw.source_label}, {daw.format_badge()}{unity})."
                )
            return f"Auto-matched to active Phase 3 target: {daw.source_label} ({daw.format_badge()}{unity})."
        pan_db, comp = parse_pan_law_mode(mode, daw)
        if abs(pan_db) < 1e-6 or comp:
            return "Mono tracks centered at 0.0 dB per channel (pure unweighted sum)."
        return f"Mono tracks centered at \u2212{abs(pan_db):.1f} dB per channel; stereo tracks stay at 0.0 dB."

    def _refresh_state(self) -> None:
        val = self._current_validation()
        sources = self._current_sources()
        all_stereo = val.track_count > 0 and val.mono_count == 0 and not val.multichannel_tracks

        if val.track_count > 0:
            sr_txt = _format_sr_label(val.samplerate)
            dur_suffix = (
                f" \u00b7 {_format_duration_mmss(val.max_frames, val.samplerate)}"
                if val.samplerate
                else ""
            )
            self._tracks_caption.setText(
                f"{val.track_count} tracks ({val.mono_count} mono, {val.stereo_count} stereo) "
                f"\u00b7 {sr_txt}{dur_suffix}"
            )
        else:
            self._tracks_caption.setText("No readable tracks in selected scope.")

        self._pan_combo.setEnabled(not all_stereo)
        self._pan_caption.setText(self._pan_caption_text(val))

        path_err = validate_output_sum_path(self._path_edit.text(), sources)
        if not val.is_valid:
            self._blocking_title.setText(val.blocking_title or "Cannot export unaltered sum")
            self._blocking_body.setText(val.blocking_reason)
            self._blocking_banner.setVisible(True)
            self._warning_banner.setVisible(False)
            self._export_btn.setEnabled(False)
        elif path_err is not None:
            self._blocking_title.setText("Invalid output file path")
            self._blocking_body.setText(path_err)
            self._blocking_banner.setVisible(True)
            self._warning_banner.setVisible(False)
            self._export_btn.setEnabled(False)
        else:
            self._blocking_banner.setVisible(False)
            fmt = str(self._format_combo.currentData() or "float32")
            self._warning_banner.setVisible(fmt == "pcm24")
            self._export_btn.setEnabled(True)
        self.adjustSize()

    def _on_accept(self) -> None:
        val = self._current_validation()
        sources = self._current_sources()
        out_path = self._path_edit.text().strip()
        if not val.is_valid or validate_output_sum_path(out_path, sources) is not None:
            self._refresh_state()
            return
        norm_out = os.path.normcase(os.path.normpath(out_path))
        if Path(out_path).exists() and norm_out != self._confirmed_browse_path:
            reply = QMessageBox.question(
                self,
                "Overwrite Existing File?",
                f"The file already exists:\n\n{out_path}\n\nReplace it?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                return

        fmt: RawSumFormat = self._format_combo.currentData() or "float32"
        pan_mode = str(self._pan_combo.currentData() or "0.0")
        pan_db, comp = parse_pan_law_mode(pan_mode, self._ctx.active_daw_pan_law)
        persisted_pan_mode = pan_mode
        if not self._pan_combo.isEnabled() or (
            self._ctx.initial_pan_law_mode == "match_daw"
            and self._ctx.active_daw_pan_law is None
            and pan_mode == "0.0"
        ):
            persisted_pan_mode = self._ctx.initial_pan_law_mode
        self._result = ExportSumDialogResult(
            output_path=out_path,
            sources=sources,
            options=RawSumOptions(
                pan_law_db=pan_db,
                pan_law_compensated=comp,
                output_format=fmt,
            ),
            selected_format=fmt,
            selected_pan_law_mode=persisted_pan_mode,
        )
        self.accept()
