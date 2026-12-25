"""Preferences subpackage."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .config_pages import (
        build_config_pages as build_config_pages,
        load_config_widgets as load_config_widgets,
        read_config_widgets as read_config_widgets,
    )
    from .dialog import PreferencesDialog as PreferencesDialog
    from .param_form import (
        PathPicker as PathPicker,
        PathPickerMode as PathPickerMode,
        _argb_to_qcolor as _argb_to_qcolor,
    )

__all__ = [
    "PreferencesDialog",
    "PathPicker",
    "PathPickerMode",
    "_argb_to_qcolor",
    "build_config_pages",
    "load_config_widgets",
    "read_config_widgets",
]

_PARAM_FORM_EXPORTS = frozenset({"PathPicker", "PathPickerMode", "_argb_to_qcolor"})
_CONFIG_PAGE_EXPORTS = frozenset({"build_config_pages", "load_config_widgets", "read_config_widgets"})


def __getattr__(name: str) -> Any:
    if name == "PreferencesDialog":
        from .dialog import PreferencesDialog

        globals()[name] = PreferencesDialog
        return PreferencesDialog
    if name in _PARAM_FORM_EXPORTS:
        from . import param_form as _param_form

        value = getattr(_param_form, name)
        globals()[name] = value
        return value
    if name in _CONFIG_PAGE_EXPORTS:
        from . import config_pages as _config_pages

        value = getattr(_config_pages, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
