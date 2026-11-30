"""High-level typed ``PtxSession`` facade unifying ``PtxBuffer``, ``PtxPatchBuilder``, and ``PtxSessionEditor`` (L5)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import cast

from ._document import PtxBuffer as _BasePtxBuffer
from .aax_catalog import AaxPluginCatalog
from .diagnostics import relink_check as _relink_check
from .editor import PtxSessionEditor as _BasePtxSessionEditor
from .models import PtxRelinkReport
from .parser import PtxSession as _BasePtxSession
from .patch_builder import PatchSummary, PtxPatchBuilder as _BasePtxPatchBuilder
from .tfx_presets import AaxPresetLibrary


class PtxSession(_BasePtxSession):
    """Decoded Pro Tools ``.ptx``/``.ptxt`` session with statically typed ``edit()`` and ``relink_check()``."""

    def edit(
        self,
        *,
        save_to: str | Path | None = None,
        catalog: AaxPluginCatalog | None = None,
        preset_library: AaxPresetLibrary | None = None,
    ) -> PtxSessionEditor:
        """Return a transactional :class:`PtxSessionEditor` for surgical edits on this session."""
        return PtxSessionEditor(
            self, save_to=save_to, catalog=catalog, preset_library=preset_library,
        )

    def relink_check(
        self,
        search_dir: str | Path | None = None,
        *,
        search_dirs: Sequence[str | Path] = (),
        allow_external_paths: bool = False,
    ) -> PtxRelinkReport:
        """Audit referenced audio files on disk for presence, format match, and clip-bound validity."""
        return _relink_check(
            self,
            search_dir,
            search_dirs=search_dirs,
            allow_external_paths=allow_external_paths,
        )


class PtxBuffer(_BasePtxBuffer):
    """Mutable decrypted ``.ptx`` buffer whose ``.session`` is always the public :class:`PtxSession`."""

    _default_session_cls = PtxSession

    @property
    def session(self) -> PtxSession:
        """Return a lazily parsed public :class:`PtxSession` view of the current decrypted buffer."""
        return cast(PtxSession, super().session)


class PtxPatchBuilder(_BasePtxPatchBuilder):
    """Transactional batch patcher whose ``build_buffer()`` returns the unified :class:`PtxBuffer`."""

    _buffer_cls = PtxBuffer

    def build_buffer(self, *, validate: bool = True) -> tuple[PtxBuffer, PatchSummary]:
        """Execute queued steps on a single decrypted :class:`PtxBuffer` and return ``(buffer, summary)``."""
        buf, summary = super().build_buffer(validate=validate)
        return cast(PtxBuffer, buf), summary


class PtxSessionEditor(_BasePtxSessionEditor):
    """Transactional fluent editor whose ``.session`` and ``build_buffer().session`` are :class:`PtxSession`."""

    _session_cls = PtxSession
    _patch_builder_cls = PtxPatchBuilder

    @property
    def session(self) -> PtxSession:
        """Return the base parsed public :class:`PtxSession` opened by this editor."""
        return cast(PtxSession, super().session)

    def build_buffer(self) -> PtxBuffer:
        """Execute queued edits, validate structure, and return the decrypted :class:`PtxBuffer`."""
        return cast(PtxBuffer, super().build_buffer())
