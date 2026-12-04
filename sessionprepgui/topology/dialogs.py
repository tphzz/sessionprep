"""Dialogs specifically for the Track Layout tab."""

from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel,
    QLineEdit, QDialogButtonBox, QInputDialog
)
from ..controls import FormSpinBox
from ..theme import COLORS, CONTENT_INSET


def output_name_dialog(parent, title: str, label: str, name: str = "") -> QInputDialog:
    """Build the standard Qt filename prompt with the content inset."""
    dialog = QInputDialog(parent)
    dialog.setWindowTitle(title)
    dialog.setLabelText(label)
    dialog.setTextValue(name)
    dialog.sizeHint()  # Create Qt's lazy layout before setting its margins.
    layout = dialog.layout()
    if layout is not None:
        layout.setContentsMargins(*(CONTENT_INSET,) * 4)
    return dialog


def _split_track_stem_ext(raw_name: str) -> tuple[str, str]:
    dot = raw_name.rfind(".")
    return (raw_name[:dot], raw_name[dot:]) if dot > 0 else (raw_name, ".wav")


def _build_output_tracks_row(lbl_style: str) -> tuple[QHBoxLayout, FormSpinBox, FormSpinBox, QLineEdit]:
    row = QHBoxLayout()
    row.setSpacing(6)
    for text in ("Create",):
        lbl = QLabel(text)
        lbl.setStyleSheet(lbl_style)
        row.addWidget(lbl)

    count_spin = FormSpinBox()
    count_spin.setRange(1, 99)
    count_spin.setValue(1)
    count_spin.setFixedWidth(52)
    row.addWidget(count_spin)

    new_lbl = QLabel("new")
    new_lbl.setStyleSheet(lbl_style)
    row.addWidget(new_lbl)

    ch_spin = FormSpinBox()
    ch_spin.setRange(1, 64)
    ch_spin.setValue(2)
    ch_spin.setFixedWidth(52)
    row.addWidget(ch_spin)

    ch_lbl = QLabel("-ch track(s)")
    ch_lbl.setStyleSheet(lbl_style)
    row.addWidget(ch_lbl)
    row.addSpacing(12)

    name_lbl = QLabel("Name:")
    name_lbl.setStyleSheet(lbl_style)
    row.addWidget(name_lbl)

    name_edit = QLineEdit("new_track.wav")
    name_edit.selectAll()
    name_edit.setMinimumWidth(160)
    row.addWidget(name_edit, 1)
    return row, count_spin, ch_spin, name_edit


def add_output_tracks_dialog(parent, topology, colors=None) -> list[tuple[str, int]]:
    """Show a dialog to add one or more output tracks."""
    if colors is None:
        colors = COLORS

    dlg = QDialog(parent)
    dlg.setWindowTitle("Add Output Track(s)")
    dlg.setMinimumWidth(520)
    outer = QVBoxLayout(dlg)
    outer.setSpacing(8)
    outer.setContentsMargins(*(CONTENT_INSET,) * 4)

    row, count_spin, ch_spin, name_edit = _build_output_tracks_row(f"color: {colors['dim']};")
    outer.addLayout(row)

    preview = QLabel()
    preview.setStyleSheet(
        f"color: {colors['dim']}; font-style: italic; font-size: 11px; padding: 2px 0;"
    )
    preview.setWordWrap(True)
    outer.addWidget(preview)

    def _update_preview() -> None:
        s, e = _split_track_stem_ext(name_edit.text().strip() or "new_track.wav")
        n, ch = count_spin.value(), ch_spin.value()
        if n == 1:
            preview.setText(f"\u2192 {s}{e}  ({ch} ch)")
        else:
            names = ", ".join(f"{s}_{i + 1}{e}" for i in range(min(n, 3)))
            if n > 3:
                names += f", \u2026 ({n} total)"
            preview.setText(f"\u2192 {names}  ({ch} ch each)")

    name_edit.textChanged.connect(lambda *_: _update_preview())
    count_spin.valueChanged.connect(lambda *_: _update_preview())
    ch_spin.valueChanged.connect(lambda *_: _update_preview())
    _update_preview()

    buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
    buttons.accepted.connect(dlg.accept)
    buttons.rejected.connect(dlg.reject)
    outer.addWidget(buttons)
    name_edit.setFocus()

    if dlg.exec() != QDialog.DialogCode.Accepted:
        return []
    base_name = name_edit.text().strip()
    if not base_name:
        return []
    stem, ext = _split_track_stem_ext(base_name)
    n_tracks, n_channels = count_spin.value(), ch_spin.value()
    return [(f"{stem}{f'_{i + 1}' if n_tracks > 1 else ''}{ext}", n_channels) for i in range(n_tracks)]
