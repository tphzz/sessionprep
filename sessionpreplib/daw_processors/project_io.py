"""Shared destination validation, staging, and atomic directory publish helpers for DAW processors."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
import logging
import os
from pathlib import Path
import shutil
import stat
import tempfile
from typing import TYPE_CHECKING, Any
import uuid

if TYPE_CHECKING:
    from ..models import SessionContext

log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class DestinationCheckSpec:
    """Immutable parameters for validating a DAW project output destination."""

    output_path: Path
    project_root: Path
    output_kind: str
    daw_label: str
    template_path: str = ""
    is_blank_project: bool = False
    replace_existing: bool = True
    forbid_inside_template_parent: bool = False
    session: SessionContext | None = None


def path_is_same_or_inside(child: Path, parent: Path) -> bool:
    """Return True when *child* resolves to *parent* or any descendant inside *parent*."""
    c = Path(os.path.normcase(os.path.realpath(str(child))))
    p = Path(os.path.normcase(os.path.realpath(str(parent))))
    return c == p or c.is_relative_to(p)


def is_link_or_junction(path: Path) -> bool:
    """Return True when *path* is a symbolic link or Windows NTFS directory junction."""
    return os.path.islink(path) or (hasattr(path, "is_junction") and path.is_junction())


def path_lexists(path: Path) -> bool:
    """Return True when *path* exists as any entry, including dangling symlinks or NTFS junctions."""
    return os.path.lexists(path) or is_link_or_junction(path)


def canonical_project_path(dest_dir: Path, *rel_parts: str) -> Path:
    """Resolve *dest_dir*'s parent without traversing a symlink or junction at *dest_dir* itself."""
    base = dest_dir.parent.resolve(strict=False) / dest_dir.name
    return base.joinpath(*rel_parts) if rel_parts else base


def _on_rmtree_error(func: Any, path: str, _exc: BaseException) -> None:
    try:
        os.chmod(path, stat.S_IWRITE | stat.S_IREAD)
        func(path)
    except OSError:
        pass


def cleanup_dir_safe(path: Path) -> None:
    """Remove a file, symlink/junction, or directory tree without ever following links."""
    if is_link_or_junction(path):
        path.unlink(missing_ok=True)
        return
    if path.is_file():
        try:
            os.chmod(path, stat.S_IWRITE | stat.S_IREAD)
        except OSError:
            pass
        path.unlink(missing_ok=True)
        return
    if path.exists():
        shutil.rmtree(path, onexc=_on_rmtree_error)


def _validate_file_destination(spec: DestinationCheckSpec) -> str | None:
    dest_file = spec.output_path
    if dest_file.is_dir() or (hasattr(dest_file, "is_junction") and dest_file.is_junction()):
        return f"Output {spec.daw_label} file path is an existing directory: {dest_file}"
    if not spec.is_blank_project and spec.template_path:
        tpl_path = Path(spec.template_path)
        if path_is_same_or_inside(tpl_path, dest_file) or path_is_same_or_inside(dest_file, tpl_path):
            return f"Choose a different output path to preserve the {spec.daw_label} template."
    if not spec.replace_existing and path_lexists(dest_file):
        return f"Output {spec.daw_label} project already exists: {dest_file}"
    return None


def _source_audio_inside_root(session: SessionContext, dest_root: Path) -> bool:
    for tc in (*session.output_tracks, *session.tracks):
        for raw_p in (tc.filepath, tc.processed_filepath):
            if raw_p and path_is_same_or_inside(Path(raw_p), dest_root):
                return True
    src_dir = str((session.config or {}).get("_source_dir") or "").strip()
    if src_dir and path_is_same_or_inside(Path(src_dir), dest_root):
        return True
    return False


def _validate_folder_destination(spec: DestinationCheckSpec) -> str | None:
    dest_root = spec.project_root
    dest_res = dest_root.resolve(strict=False)
    if dest_res == dest_res.parent:
        return f"Choose a project subfolder (not a filesystem root) for the {spec.daw_label} project."
    if dest_root.is_file() and not is_link_or_junction(dest_root):
        return f"Output {spec.daw_label} project folder path is an existing file: {dest_root}"
    if not spec.is_blank_project and spec.template_path:
        tpl_path = Path(spec.template_path)
        if (
            path_is_same_or_inside(tpl_path, spec.output_path)
            or path_is_same_or_inside(tpl_path, dest_root)
            or path_is_same_or_inside(dest_root, tpl_path)
            or (spec.forbid_inside_template_parent and path_is_same_or_inside(dest_root, tpl_path.parent))
        ):
            return (
                f"Choose a different output path outside the template directory to "
                f"preserve the {spec.daw_label} template."
            )
    if spec.session is not None and _source_audio_inside_root(spec.session, dest_root):
        return (
            f"Choose an output {spec.daw_label} project folder outside the source audio directory "
            "so source files are never overwritten or deleted."
        )
    if not spec.replace_existing and path_lexists(dest_root):
        return f"Output {spec.daw_label} project already exists: {dest_root}"
    return None


def validate_project_destination(spec: DestinationCheckSpec) -> str | None:
    """Validate destination safety (root, file/dir type, template, source audio, Batch lock)."""
    if spec.output_kind == "file":
        return _validate_file_destination(spec)
    return _validate_folder_destination(spec)


@contextmanager
def staged_project_dir(dest_root: Path) -> Iterator[Path]:
    """Yield a fresh sibling staging directory on the same filesystem as *dest_root*."""
    dest_root.parent.mkdir(parents=True, exist_ok=True)
    tmp_root = Path(tempfile.mkdtemp(prefix=f".{dest_root.name}.sp_stage_", dir=str(dest_root.parent)))
    try:
        yield tmp_root / dest_root.name
    finally:
        cleanup_dir_safe(tmp_root)


def commit_project_dir_atomic(
    staged_dir: Path,
    dest_dir: Path,
    *,
    replace_existing: bool = True,
    daw_label: str = "DAW",
    file_collision_error: type[Exception] = FileExistsError,
) -> None:
    """Atomically publish *staged_dir* to *dest_dir* with backup swap and rollback on error."""
    dest_res = dest_dir.resolve(strict=False)
    staged_res = staged_dir.resolve(strict=False)
    if dest_res == dest_res.parent:
        raise ValueError(f"Refusing to publish {daw_label} project to filesystem root: {dest_dir}")
    if dest_dir.is_file() and not is_link_or_junction(dest_dir):
        raise file_collision_error(
            f"Refusing to overwrite non-directory file with {daw_label} project folder: {dest_dir}"
        )
    if staged_res == dest_res or staged_res.is_relative_to(dest_res) or dest_res.is_relative_to(staged_res):
        raise ValueError(f"Invalid staging/destination overlap: {staged_dir} vs {dest_dir}")
    dest_dir.parent.mkdir(parents=True, exist_ok=True)

    backup_dir: Path | None = None
    if path_lexists(dest_dir):
        if not replace_existing:
            raise FileExistsError(f"Output {daw_label} project already exists: {dest_dir}")
        backup_dir = dest_dir.with_name(f".{dest_dir.name}.sp_old_{os.getpid()}_{uuid.uuid4().hex[:6]}")
        cleanup_dir_safe(backup_dir)
        try:
            os.replace(dest_dir, backup_dir)
        except PermissionError as exc:
            raise PermissionError(
                f"Cannot replace existing {daw_label} project folder '{dest_dir}' because one or more "
                "files inside it are open in another application (such as your DAW). "
                "Close the project and try again."
            ) from exc

    try:
        if not replace_existing and backup_dir is None and os.name == "nt":
            os.rename(staged_dir, dest_dir)
        else:
            os.replace(staged_dir, dest_dir)
    except BaseException:
        if backup_dir is not None and path_lexists(backup_dir):
            if path_lexists(dest_dir):
                try:
                    cleanup_dir_safe(dest_dir)
                except OSError:
                    pass
            if not path_lexists(dest_dir):
                try:
                    os.replace(backup_dir, dest_dir)
                except OSError:
                    pass
        raise

    if backup_dir is not None and path_lexists(backup_dir):
        try:
            cleanup_dir_safe(backup_dir)
        except OSError as exc:
            log.warning("Published %s project to %s, but could not remove old backup %s: %s", daw_label, dest_dir, backup_dir, exc)
