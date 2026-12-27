"""Pro Tools DAW processor (PTSL-based)."""

from __future__ import annotations


from contextlib import ExitStack
from dataclasses import dataclass
import math
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from ..daw_processor import DawProcessor, StageProgress
from ..models import DawCommand, DawCommandResult, ParamSpec, ProToolsDawState, SessionContext, TrackContext
from ..log import dbg
from ptxlib.lowlevel import atomic_write_bytes
from ptxlib.patch_builder import PatchSummary, empty_patch_summary
from ..ptx import OfflineFadeRequest, PtxSession
from ..strip_silence import (
    STRIP_SCOPE_GROUP_OPT_IN,
    StripPeakEnvelope,
    StripSilenceParams,
    StripSilenceResult,
    compute_peak_envelopes_parallel,
    compute_strip_regions_for_file,
    compute_strip_regions_from_envelope,
)
from . import ptsl_helpers as ptslh
from .config_specs import (
    PROTOOLS_PTSL_UI_ENABLED as PROTOOLS_PTSL_UI_ENABLED,
    protools_all_config_params,
    protools_ptsl_connection_params,
)
from .project_io import DestinationCheckSpec, validate_project_destination
from .protools_blank import (
    BLANK_PROTOOLS_DISPLAY_NAME,
    BLANK_PROTOOLS_INSTANCE_ID,
    build_blank_protools_folders,
    write_blank_protools_ptxt,
)
from .protools_ptx import (
    GAIN_MODE_CLIP_AND_FADER,
    ProToolsTrackStaging,
    execute_empty_folder_cleanup,
    execute_folder_output_routing,
    is_patchable_ptx_candidate,
    is_valid_ptx_file,
    resolve_protools_track_staging,
    resolve_protools_track_strip,
    run_post_close_ptx_enhancement,
)
from .protools_ptx_media import validate_session_name
from .protools_ptx_offline import execute_offline_ptx_creation
from .protools_ptx_plan import build_protools_creation_plan
from .protools_ptx_preview import read_template_folders_from_ptxt
from .ptsl_connection import (
    ProToolsConnectionSettings,
    check_connectivity as check_ptsl_connectivity,
    create_ptsl_engine,
)

import logging

log = logging.getLogger(__name__)

# Re-export color helpers from ptsl_helpers (private aliases for
# backward compatibility within this module).
_parse_argb = ptslh.parse_argb
_srgb_to_linear = ptslh.srgb_to_linear
_rgb_to_lab = ptslh.rgb_to_lab
_closest_palette_index = ptslh.closest_palette_index


@dataclass(frozen=True, slots=True)
class _LiveSpotItem:
    created_name: str
    track_id: str
    track: TrackContext
    clip_ids: list[str]
    file_ids: list[str]


@dataclass(frozen=True, slots=True)
class _LiveImportBundle:
    clip_id_map: dict[str, Any]
    file_id_map: dict[str, Any]
    import_failures: dict[str, str]


@dataclass(frozen=True, slots=True)
class _LiveProToolsOptions:
    auto_route_folders: bool
    trim_plugin: str
    auto_group_folders: bool
    link_template_vcas: bool
    group_type: str
    stage_bus_faders: bool
    pan_law_db: float
    remove_unused_aux_tracks: bool
    apply_track_colors: bool
    strip_scope: str
    strip_params: StripSilenceParams


def _sanitize_pt_ceiling(value: Any, *, default: float = 12.0) -> float:
    """Coerce *value* to a finite Pro Tools fader ceiling within ``0.0..12.0 dB``."""
    if isinstance(value, bool):
        return default
    try:
        fval = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    if not math.isfinite(fval):
        return default
    return max(0.0, min(12.0, fval))


def default_protools_templates_dir() -> Path | None:
    """Return the default Pro Tools Session Templates directory on Windows/macOS, else ``None``."""
    if sys.platform not in ("win32", "darwin"):
        return None
    return Path.home() / "Documents" / "Pro Tools" / "Session Templates"


def _ptsl_connection_params() -> list[ParamSpec]:
    return protools_ptsl_connection_params(ptsl_ui_enabled=PROTOOLS_PTSL_UI_ENABLED)


class ProToolsDawProcessor(DawProcessor):
    """DAW processor for Avid Pro Tools via the PTSL scripting SDK.

    Communicates with Pro Tools over a gRPC connection specified by
    host and port.  The company_name and application_name are sent
    during the PTSL handshake to identify the client.
    """

    id = "protools"
    name = "Pro Tools"
    fader_ceiling_db: float = 12.0
    output_kind: str = "folder"
    output_dialog_title: str = "Select Parent Folder for Pro Tools Session"

    def __init__(
        self,
        *,
        instance_index: int | None = None,
        instance_group: str = "",
        instance_name: str = "",
        instance_ptxt_path: str = "",
        fader_ceiling_db: float = 12.0,
        is_blank_project: bool = False,
    ):
        self._instance_index = instance_index
        self._is_blank_project = bool(is_blank_project)
        self._instance_group = "" if self._is_blank_project else instance_group
        self._instance_ptxt_path = "" if self._is_blank_project else instance_ptxt_path.strip()
        self._project_dir: str = ""
        self.fader_ceiling_db = _sanitize_pt_ceiling(fader_ceiling_db)
        if self._is_blank_project:
            self.id = BLANK_PROTOOLS_INSTANCE_ID
            self._instance_name = BLANK_PROTOOLS_DISPLAY_NAME
            self.name = f"Pro Tools \u2013 {BLANK_PROTOOLS_DISPLAY_NAME}"
        else:
            self._instance_name = (
                instance_name.strip()
                or (os.path.splitext(os.path.basename(self._instance_ptxt_path))[0] if self._instance_ptxt_path else "")
            )
            if instance_index is not None:
                self.id = f"protools_{instance_index}"
                if instance_group:
                    self.name = f"Pro Tools \u2013 {instance_group} / {self._instance_name}"
                else:
                    self.name = f"Pro Tools \u2013 {self._instance_name}"

    @property
    def is_blank_project(self) -> bool:
        """Return True when this instance synthesizes a zero-template blank Pro Tools session."""
        return self._is_blank_project

    @classmethod
    def create_instances(
        cls,
        flat_config: dict[str, Any],
    ) -> list[ProToolsDawProcessor]:
        """Create one processor instance per configured template plus optional Blank Pro Tools Project."""
        templates = flat_config.get("protools_templates", [])
        instances: list[ProToolsDawProcessor] = []
        if isinstance(templates, list):
            for idx, tpl in enumerate(templates):
                if not isinstance(tpl, dict):
                    continue
                group = str(tpl.get("group", "") or "").strip()
                name = str(tpl.get("name", "") or "").strip()
                ptxt_path = str(tpl.get("ptxt_path") or tpl.get("path") or "").strip()
                if not name and ptxt_path:
                    name = os.path.splitext(os.path.basename(ptxt_path))[0]
                if not name or (not group and not ptxt_path):
                    continue
                ceiling = _sanitize_pt_ceiling(tpl.get("fader_ceiling_db", 12.0))
                instances.append(
                    cls(
                        instance_index=idx,
                        instance_group=group,
                        instance_name=name,
                        instance_ptxt_path=ptxt_path,
                        fader_ceiling_db=ceiling,
                    )
                )
        if flat_config.get("protools_enable_blank_project", True):
            instances.append(cls(is_blank_project=True, fader_ceiling_db=12.0))
        return instances

    @classmethod
    def config_params(cls) -> list[ParamSpec]:
        return protools_all_config_params(ptsl_ui_enabled=PROTOOLS_PTSL_UI_ENABLED)

    def configure(self, config: dict[str, Any]) -> None:
        saved = config.get(f"{self.id}_enabled")
        if saved is None:
            config[f"{self.id}_enabled"] = config.get("protools_enabled", True)
        super().configure(config)
        self._project_dir = str(config.get("protools_project_dir", "") or "")
        self._temp_dir: str = config.get("protools_temp_dir", "")
        self._company_name: str = config.get("protools_company_name", "github.com")
        self._application_name: str = config.get(
            "protools_application_name", "sessionprep"
        )
        self._host: str = config.get("protools_host", "localhost")
        self._port: int = config.get("protools_port", 31416)
        self._command_delay: float = config.get("protools_command_delay", 0.5)
        self._template_create_timeout: float = config.get(
            "protools_template_create_timeout", 60.0
        )
        self._auto_route_folders: bool = bool(config.get("protools_auto_route_folders", True))
        self._gain_mode: str = GAIN_MODE_CLIP_AND_FADER
        self._trim_plugin: str = str(config.get("protools_trim_plugin", "auto") or "auto").strip().lower()
        self._auto_group_folders: bool = bool(config.get("protools_auto_group_folders", True))
        self._link_template_vcas: bool = bool(config.get("protools_link_template_vcas", True))
        self._group_type: str = str(config.get("protools_group_type", "Mix/Edit"))
        self._stage_bus_faders: bool = bool(config.get("protools_stage_bus_faders", True))
        self._pan_law_db: float = float(config.get("protools_pan_law_db", -3.0))
        self._remove_unused_aux_tracks: bool = bool(config.get("protools_remove_unused_aux_tracks", True))
        self._apply_track_colors: bool = bool(config.get("protools_apply_track_colors", True))
        self._strip_scope: str = str(config.get("protools_strip_scope", STRIP_SCOPE_GROUP_OPT_IN) or STRIP_SCOPE_GROUP_OPT_IN)
        self._strip_params: StripSilenceParams = StripSilenceParams.from_mapping(config, prefix="protools_strip_")
        raw_backend = config.get("protools_transfer_backend")
        self._transfer_backend: str = (str(raw_backend).strip().lower() if raw_backend else "offline_ptx")
        self._connection_settings = ProToolsConnectionSettings.from_config(config)

    def _live_ptx_options(self, session: SessionContext) -> _LiveProToolsOptions:
        """Resolve live ``session.config`` overrides with fallback to configured defaults."""
        cfg = session.config or {}
        base_strip = getattr(self, "_strip_params", StripSilenceParams())
        merged_strip = {f"protools_strip_{k}": v for k, v in base_strip.to_dict().items()}
        for key, val in cfg.items():
            if isinstance(key, str) and key.startswith("protools_strip_"):
                merged_strip[key] = val
        return _LiveProToolsOptions(
            auto_route_folders=bool(cfg.get("protools_auto_route_folders", getattr(self, "_auto_route_folders", True))),
            trim_plugin=str(cfg.get("protools_trim_plugin", getattr(self, "_trim_plugin", "auto")) or "auto").strip().lower(),
            auto_group_folders=bool(cfg.get("protools_auto_group_folders", getattr(self, "_auto_group_folders", True))),
            link_template_vcas=bool(cfg.get("protools_link_template_vcas", getattr(self, "_link_template_vcas", True))),
            group_type=str(cfg.get("protools_group_type", getattr(self, "_group_type", "Mix/Edit"))),
            stage_bus_faders=bool(cfg.get("protools_stage_bus_faders", getattr(self, "_stage_bus_faders", True))),
            pan_law_db=float(cfg.get("protools_pan_law_db", getattr(self, "_pan_law_db", -3.0))),
            remove_unused_aux_tracks=bool(
                cfg.get("protools_remove_unused_aux_tracks", getattr(self, "_remove_unused_aux_tracks", True))
            ),
            apply_track_colors=bool(
                cfg.get("protools_apply_track_colors", getattr(self, "_apply_track_colors", True))
            ),
            strip_scope=str(
                cfg.get("protools_strip_scope", getattr(self, "_strip_scope", STRIP_SCOPE_GROUP_OPT_IN))
                or STRIP_SCOPE_GROUP_OPT_IN
            ),
            strip_params=StripSilenceParams.from_mapping(merged_strip, prefix="protools_strip_"),
        )

    def check_connectivity(self) -> tuple[bool, str]:
        if self._is_blank_project:
            if self._project_dir.strip() and not os.path.isdir(self._project_dir.strip()):
                self._connected = False
                return False, f"Pro Tools 'Project directory' does not exist: {self._project_dir.strip()}"
            self._connected = True
            return True, "Blank Pro Tools Project ready"
        if self._transfer_backend == "offline_ptx":
            template_file, _mtime = self._template_file_and_mtime()
            if template_file is None or not is_valid_ptx_file(template_file):
                self._connected = False
                return False, f"Pro Tools template file not found or invalid: {template_file or self._instance_name}"
            if self._project_dir.strip() and not os.path.isdir(self._project_dir.strip()):
                self._connected = False
                return False, f"Pro Tools 'Project directory' does not exist: {self._project_dir.strip()}"
            self._connected = True
            return True, f"Offline .ptx ready ({template_file.name})"
        if self._transfer_backend != "ptsl_hybrid":
            self._connected = False
            return False, f"Unknown Pro Tools transfer backend: {self._transfer_backend!r}"
        ok, message = check_ptsl_connectivity(
            self._connection_settings,
            ready_timeout=25.0,
        )
        self._connected = ok
        return ok, message

    @property
    def transfer_backend(self) -> str:
        """Return the configured Pro Tools transfer backend (``'offline_ptx'`` or ``'ptsl_hybrid'``)."""
        return getattr(self, "_transfer_backend", "offline_ptx")

    @property
    def template_identity(self) -> tuple[str, ...]:
        if self._is_blank_project:
            return ("protools", "__blank__")
        if self._instance_ptxt_path:
            return ("protools", self._instance_group, self._instance_name, self._instance_ptxt_path)
        return ("protools", self._instance_group, self._instance_name)

    def _track_list_with_retry(self, engine, *, timeout: float, sleep_time: float):
        """Return the Pro Tools track list, retrying while a new session settles."""
        start_time = time.time()
        attempt = 0
        last_error: Exception | None = None
        while time.time() - start_time < timeout:
            attempt += 1
            try:
                dbg(f"PTSL track_list attempt {attempt}")
                tracks = engine.track_list()
                dbg(
                    "PTSL track_list succeeded: "
                    f"attempt={attempt} elapsed={time.time() - start_time:.1f}s "
                    f"tracks={len(tracks)}"
                )
                return tracks
            except Exception as exc:
                last_error = exc
                dbg(
                    "PTSL track_list not ready: "
                    f"attempt={attempt} elapsed={time.time() - start_time:.1f}s "
                    f"error={exc}"
                )
                time.sleep(sleep_time)

        msg = (
            "Pro Tools created the temporary session, but did not provide the "
            f"track list within {timeout:.1f} seconds."
        )
        if last_error is not None:
            msg = f"{msg} Last error: {last_error}"
        raise RuntimeError(msg)

    def resolve_template_ptxt_path(self):
        """Return the local ``.ptxt`` template path if supported on this OS, else ``None``."""
        template_file, _mtime = self._template_file_and_mtime()
        return template_file

    def _template_file_and_mtime(self):
        if self._is_blank_project:
            return None, None
        if self._instance_ptxt_path:
            explicit = Path(self._instance_ptxt_path).expanduser()
            try:
                return explicit, (explicit.stat().st_mtime if explicit.is_file() else None)
            except OSError:
                return explicit, None
        templates_dir = default_protools_templates_dir()
        if templates_dir is None:
            return None, None
        template_file = templates_dir / self._instance_group / f"{self._instance_name}.ptxt"
        try:
            return template_file, (template_file.stat().st_mtime if template_file.is_file() else None)
        except OSError:
            return template_file, None

    def _load_template_cache(self):
        import json
        from pathlib import Path
        from ..paths import get_app_dir

        cache_file = Path(get_app_dir()) / "pt_template_cache.json"
        if not cache_file.is_file():
            return cache_file, {}
        try:
            with open(cache_file, encoding="utf-8") as f:
                return cache_file, json.load(f)
        except Exception:
            return cache_file, {}

    def _apply_fetched_folders(self, session: SessionContext, folders: list[dict[str, Any]]) -> None:
        pt_state = session.daw_state.get(self.id, {})
        old_assignments: dict[str, str] = pt_state.get("assignments", {})
        valid_ids = {f["id"] for f in folders}
        assignments = {fname: fid for fname, fid in old_assignments.items() if fid in valid_ids}
        new_state: ProToolsDawState = {"folders": folders, "assignments": assignments}
        old_overrides = pt_state.get("bus_fader_overrides")
        if isinstance(old_overrides, dict) and old_overrides:
            new_state["bus_fader_overrides"] = dict(old_overrides)
        old_bus_out = pt_state.get("bus_outlier_overrides")
        if isinstance(old_bus_out, dict) and old_bus_out:
            new_state["bus_outlier_overrides"] = dict(old_bus_out)
        old_order = pt_state.get("track_order")
        if isinstance(old_order, dict) and old_order:
            pruned_order = {fid: list(order) for fid, order in old_order.items() if fid in valid_ids and isinstance(order, list)}
            if pruned_order:
                new_state["track_order"] = pruned_order
        old_strip = pt_state.get("strip_overrides")
        if isinstance(old_strip, dict) and old_strip:
            new_state["strip_overrides"] = dict(old_strip)
        session.daw_state[self.id] = dict(new_state)

    def _delete_temp_session_folder(self, temp_session_name: str, temp_session_path: str) -> None:
        import shutil

        target_dir = os.path.join(self._temp_dir, temp_session_name)
        if not (
            os.path.isdir(target_dir)
            and os.path.dirname(os.path.abspath(target_dir)) == os.path.abspath(self._temp_dir)
            and not os.path.islink(target_dir)
            and os.path.isfile(temp_session_path)
        ):
            return
        for _ in range(10):
            try:
                dbg(f"Deleting temporary Pro Tools session folder: {target_dir!r}")
                shutil.rmtree(target_dir, ignore_errors=True)
                if not os.path.exists(target_dir):
                    dbg(f"Deleted temporary Pro Tools session folder: {target_dir!r}")
                    break
            except Exception:
                pass
            time.sleep(0.5)

    def _read_template_folders_from_engine(self, engine, temp_session_path: str, pt) -> list[dict[str, Any]]:
        if not ptslh.session_matches_path(engine, temp_session_path):
            raise RuntimeError("Pro Tools switched sessions before SessionPrep could read the template folders.")
        all_tracks = self._track_list_with_retry(
            engine, timeout=self._template_create_timeout, sleep_time=self._command_delay,
        )
        if not ptslh.session_matches_path(engine, temp_session_path):
            raise RuntimeError("Pro Tools switched sessions while SessionPrep was reading the template folders.")
        folders: list[dict[str, Any]] = []
        for track in all_tracks:
            if track.type in (pt.TrackType.RoutingFolder, pt.TrackType.BasicFolder):
                folders.append({
                    "id": track.id,
                    "name": track.name,
                    "folder_type": "routing" if track.type == pt.TrackType.RoutingFolder else "basic",
                    "index": track.index,
                    "parent_id": track.parent_folder_id or None,
                })
        dbg(f"Read Pro Tools folder structure: folders={len(folders)}")
        return folders

    def _close_temp_fetch_session(self, engine, temp_session_name: str, temp_session_path: str) -> tuple[bool, Exception | None]:
        try:
            if not ptslh.session_matches_path(engine, temp_session_path):
                raise RuntimeError("Pro Tools switched sessions before Fetch could close its temporary project.")
            dbg(f"Closing temporary Pro Tools session: {temp_session_name!r}")
            ptslh.close_session(engine)
            if ptslh.is_session_open(engine):
                raise RuntimeError("Pro Tools still reports an open session after CloseSession.")
            return True, None
        except Exception as exc:
            log.debug(f"Failed to close temp session: {exc}")
            dbg(f"Failed to close temporary Pro Tools session: {exc}")
            return False, exc

    def _fetch_folders_live(self, progress_cb) -> list[dict[str, Any]]:
        import uuid

        try:
            from ptsl import PTSL_pb2 as pt
        except ImportError as exc:
            raise RuntimeError("Pro Tools Fetch requires py-ptsl.") from exc

        engine = None
        temp_session_name = None
        temp_session_path = None
        temp_closed = False
        close_error = None
        try:
            if progress_cb:
                progress_cb(10, 100, "Connecting to Pro Tools...")
            engine = self._open_engine()
            if progress_cb:
                progress_cb(15, 100, "Waiting for Pro Tools to become ready...")
            if not ptslh.wait_for_host_ready(engine, timeout=25.0, sleep_time=self._command_delay):
                raise RuntimeError("Pro Tools is busy or not ready. Please bring its window to the front to wake it.")
            if ptslh.is_session_open(engine):
                raise RuntimeError("PRO_TOOLS_SESSION_OPEN")

            temp_session_name = f"SessionPrep_Temp_{uuid.uuid4().hex[:8]}"
            project_folder = os.path.join(self._temp_dir, temp_session_name)
            if os.path.lexists(project_folder):
                raise FileExistsError(f"The temporary project folder already exists: {project_folder}")
            if progress_cb:
                progress_cb(30, 100, f"Creating temporary session from template '{self._instance_group} / {self._instance_name}'...")
            ptslh.create_session_from_template(
                engine, temp_session_name, self._temp_dir,
                self._instance_group, self._instance_name, timeout=self._template_create_timeout,
            )
            temp_session_path = os.path.join(project_folder, f"{temp_session_name}.ptx")
            if progress_cb:
                progress_cb(65, 100, "Waiting for Pro Tools session to become ready...")
            if not ptslh.wait_for_host_ready(engine, timeout=self._template_create_timeout, sleep_time=self._command_delay):
                raise RuntimeError(
                    f"Pro Tools created the temporary session, but did not become ready within {self._template_create_timeout:.1f} seconds."
                )
            if progress_cb:
                progress_cb(70, 100, "Reading track folder structure...")
            folders = self._read_template_folders_from_engine(engine, temp_session_path, pt)
            if progress_cb:
                progress_cb(90, 100, "Cleaning up temporary session...")
        finally:
            if engine is not None:
                if temp_session_path and temp_session_name:
                    temp_closed, close_error = self._close_temp_fetch_session(engine, temp_session_name, temp_session_path)
                try:
                    engine.close()
                except Exception:
                    pass
            if temp_closed and temp_session_name and temp_session_path:
                self._delete_temp_session_folder(temp_session_name, temp_session_path)

        if close_error is not None:
            raise RuntimeError(f"Failed to close the temporary Pro Tools session: {close_error}") from close_error
        return folders

    def _save_template_cache(self, cache_file, cache_data: dict[str, Any], cache_key: str, mtime: float, folders: list[dict[str, Any]]) -> None:
        import json

        cache_data[cache_key] = {"mtime": mtime, "folders": folders}
        try:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            with open(cache_file, "w", encoding="utf-8") as f:
                json.dump(cache_data, f, indent=2, ensure_ascii=False)
            dbg(f"Wrote Pro Tools template cache: {str(cache_file)!r}")
        except Exception as e:
            log.debug(f"Failed to write template cache: {e}")
            dbg(f"Failed to write Pro Tools template cache: {e}")

    def _try_fetch_folders_offline(self, template_file, progress_cb) -> list[dict[str, Any]] | None:
        host_low = self._host.strip().lower()
        local_allowed = (
            self._transfer_backend == "offline_ptx"
            or bool(self._instance_ptxt_path)
            or host_low in ("", "localhost", "127.0.0.1", "::1")
        )
        if not local_allowed or template_file is None or not is_valid_ptx_file(template_file):
            return None
        try:
            folders = read_template_folders_from_ptxt(template_file)
            if progress_cb:
                progress_cb(80, 100, f"Read template '{self._instance_name}' offline.")
            dbg(f"Read Pro Tools template folders offline from {str(template_file)!r}: folders={len(folders)}")
            return folders
        except Exception as exc:
            log.warning("Offline .ptxt template fetch failed for %s (%s); falling back to PTSL.", template_file, exc)
            return None

    def fetch(
        self,
        session: SessionContext,
        progress_cb=None,
        ignore_cache: bool = False,
    ) -> SessionContext:
        if self._is_blank_project:
            folders = build_blank_protools_folders(session)
            self._apply_fetched_folders(session, folders)
            if progress_cb:
                progress_cb(100, 100, "Auto-created blank Pro Tools folders")
            return session
        template_file, current_mtime = self._template_file_and_mtime()
        if self._instance_ptxt_path:
            norm_path = os.path.normcase(os.path.normpath(os.path.expanduser(self._instance_ptxt_path)))
            cache_key = f"{self._instance_group}/{self._instance_name}|{norm_path}"
        else:
            cache_key = f"{self._instance_group}/{self._instance_name}"
        dbg(f"Pro Tools template fetch requested: key={cache_key} ignore_cache={ignore_cache}")

        offline_folders = self._try_fetch_folders_offline(template_file, progress_cb) if current_mtime is not None else None
        if offline_folders is not None:
            self._apply_fetched_folders(session, offline_folders)
            if progress_cb:
                progress_cb(100, 100, "Fetch complete")
            return session
        if self._transfer_backend == "offline_ptx" or (self._instance_ptxt_path and not self._instance_group):
            raise RuntimeError(
                f"Pro Tools template file not found or invalid for offline fetch: {template_file or self._instance_name}"
            )
        cache_file, cache_data = self._load_template_cache()
        if not ignore_cache and current_mtime is not None and cache_key in cache_data:
            entry = cache_data[cache_key]
            if entry.get("mtime") == current_mtime:
                dbg(f"Pro Tools template cache hit: key={cache_key!r} mtime={current_mtime}")
                if progress_cb:
                    progress_cb(100, 100, f"Loaded structure for '{self._instance_name}' from cache.")
                self._apply_fetched_folders(session, entry.get("folders", []))
                return session
            folders = self._fetch_folders_live_validated(template_file, cache_key, current_mtime, progress_cb)
        else:
            folders = self._fetch_folders_live_validated(template_file, cache_key, current_mtime, progress_cb)
        self._apply_fetched_folders(session, folders)
        if current_mtime is not None:
            self._save_template_cache(cache_file, cache_data, cache_key, current_mtime, folders)
        if progress_cb:
            progress_cb(100, 100, "Fetch complete")
        return session

    def _fetch_folders_live_validated(self, template_file, cache_key: str, current_mtime, progress_cb) -> list[dict[str, Any]]:
        if not self._temp_dir:
            raise RuntimeError("The 'Temporary project directory' is not configured in Preferences.")
        if not os.path.isdir(self._temp_dir):
            raise RuntimeError(f"The configured temporary project directory does not exist: {self._temp_dir}")
        dbg(
            f"Pro Tools template cache miss: key={cache_key!r} "
            f"template_file={str(template_file) if template_file else None!r} mtime={current_mtime}"
        )
        return self._fetch_folders_live(progress_cb)

    def _resolve_group_color(
        self,
        group_name: str | None,
        session: SessionContext,
    ) -> str | None:
        """Return the ARGB hex for *group_name*, or ``None``."""
        if not group_name:
            return None
        groups = session.config.get("gui", {}).get("groups", [])
        color_name: str | None = None
        for g in groups:
            if g.get("name") == group_name:
                color_name = g.get("color")
                break
        if not color_name:
            return None
        colors = session.config.get("gui", {}).get("colors", [])
        for c in colors:
            if c.get("name") == color_name:
                return c.get("argb")
        return None

    def _open_engine(self):
        """Create and return a connected PTSL Engine."""
        return create_ptsl_engine(self._connection_settings)

    def _get_optimal_session_specs(self, session: SessionContext) -> tuple[str, str]:
        """Determine most common sample rate and bit depth from output tracks.

        Returns (sample_rate_enum, bit_depth_enum).
        """
        from collections import Counter

        rates = [t.samplerate for t in session.output_tracks if t.samplerate > 0]
        # bitdepth is string, e.g. "PCM_24". Try to extract numeric part.
        depths = []
        for t in session.output_tracks:
            bd = str(t.bitdepth).upper()
            st = str(getattr(t, "subtype", "") or "").upper()
            if "32" in bd or "64" in bd or "FLOAT" in bd or "DOUBLE" in bd or st in ("FLOAT", "DOUBLE"):
                depths.append(32)
            elif "24" in bd:
                depths.append(24)
            elif "16" in bd:
                depths.append(16)

        # Default fallback: pick highest bit depth so 32-bit float repaired tracks never clip.
        common_rate = Counter(rates).most_common(1)[0][0] if rates else 48000
        common_depth = max(depths) if depths else 24

        rate_map = {
            44100: "SR_44100",
            48000: "SR_48000",
            88200: "SR_88200",
            96000: "SR_96000",
            176400: "SR_176400",
            192000: "SR_192000",
        }
        depth_map = {16: "Bit16", 24: "Bit24", 32: "Bit32Float"}

        return (
            rate_map.get(common_rate, "SR_48000"),
            depth_map.get(common_depth, "Bit24"),
        )

    def _ordered_transfer_work(
        self, session: SessionContext, pt_state: dict[str, Any], record,
    ) -> tuple[dict[str, Any], list[tuple[str, ProToolsTrackStaging, str, TrackContext]]]:
        assignments: dict[str, str] = pt_state.get("assignments", {})
        folder_map = {f["id"]: f for f in pt_state.get("folders", [])}
        track_order = pt_state.get("track_order", {})
        manifest_map = {e.entry_id: e for e in session.transfer_manifest}
        out_track_map = {t.filename: t for t in session.output_tracks}

        work: list[tuple[str, str]] = []
        seen: set[str] = set()
        for fid, ordered_names in track_order.items():
            for eid in ordered_names:
                if eid in assignments and assignments[eid] == fid:
                    work.append((eid, fid))
                    seen.add(eid)
        for eid, fid in sorted(assignments.items()):
            if eid not in seen:
                work.append((eid, fid))

        valid_work: list[tuple[str, ProToolsTrackStaging, str, TrackContext]] = []
        for entry_id, folder_id in work:
            entry = manifest_map.get(entry_id)
            if entry is None:
                record("validate_track", entry_id, error="The assigned track is missing from the transfer list.")
                continue
            if folder_id not in folder_map:
                record("validate_track", entry.daw_track_name,
                       error="The assigned Pro Tools folder is missing. Fetch and assign this track again.")
                continue
            track = out_track_map.get(entry.output_filename)
            if track is None:
                record("validate_track", entry.daw_track_name, error="The output track is missing.")
                continue
            try:
                staging = resolve_protools_track_staging(
                    session, track, self._gain_mode, fader_ceiling_db=self.fader_ceiling_db,
                )
            except ValueError as exc:
                record("validate_track", entry.daw_track_name, error=str(exc))
                continue
            valid_work.append((folder_id, staging, os.path.splitext(entry.daw_track_name)[0], track))
        return folder_map, valid_work

    def output_path_in_dir(self, parent_dir: str, session: SessionContext) -> str:
        """Return ``<parent_dir>/<ProjectName>/<ProjectName>.ptx`` inside *parent_dir*."""
        base = parent_dir.strip()
        name = (session.project_name or "").strip()
        if base and name:
            return os.path.join(base, name, f"{name}.ptx")
        return base

    @property
    def supports_overwrite(self) -> bool:
        """Offline ``.ptx`` supports atomic folder replacement; Live PTSL cannot overwrite."""
        return self._is_blank_project or getattr(self, "_transfer_backend", "offline_ptx") == "offline_ptx"

    def project_root_for_output_path(self, output_path: str) -> str:
        clean = (output_path or "").strip()
        if not clean:
            return ""
        if clean.lower().endswith(".ptx") and not os.path.isdir(clean):
            target = Path(clean)
            has_parent = bool(target.anchor) or len(target.parts) > 1
            return str(target.parent) if has_parent else clean
        return clean

    def validate_output_destination(
        self,
        session: SessionContext,
        output_path: str,
        *,
        replace_existing: bool = True,
    ) -> str | None:
        name = (session.project_name or "").strip()
        if name:
            try:
                name = validate_session_name(name)
            except ValueError as exc:
                return str(exc)
        project_dir = self._resolve_target_project_dir(output_path)
        if not project_dir or not name:
            return None
        dest_root = Path(project_dir) / name
        dest_ptx = dest_root / f"{name}.ptx"
        tpl_file = None if self._is_blank_project else self._template_file_and_mtime()[0]
        return validate_project_destination(DestinationCheckSpec(
            output_path=dest_ptx,
            project_root=dest_root,
            output_kind="folder",
            daw_label="Pro Tools",
            template_path=str(tpl_file) if tpl_file is not None else "",
            is_blank_project=self._is_blank_project,
            replace_existing=replace_existing,
            session=session,
        ))

    def default_output_path(self, session: SessionContext) -> str:
        """Return ``<project_dir>/<ProjectName>/<ProjectName>.ptx`` when configured, else ``""``."""
        base = (self._project_dir or "").strip()
        return self.output_path_in_dir(base, session) if base else ""

    def preview_destination_path(self, parent_dir: str, session: SessionContext) -> str:
        """Return ``<parent_dir>/<ProjectName>/<ProjectName>.ptx`` for tooltip previews."""
        base = parent_dir.strip()
        name = (session.project_name or "").strip() or "<ProjectName>"
        return os.path.join(base, name, f"{name}.ptx") if base else f"{name}.ptx"

    def _resolve_target_project_dir(self, output_path: str) -> str:
        raw = (output_path or "").strip()
        if raw:
            if raw.lower().endswith(".ptx") and not os.path.isdir(raw):
                return os.path.dirname(os.path.dirname(os.path.abspath(raw)))
            return raw
        return (self._project_dir or "").strip()

    def _create_transfer_session(
        self,
        engine,
        session: SessionContext,
        progress_cb,
        record,
        *,
        target_project_dir: str | None = None,
    ) -> str:
        project_dir = (
            target_project_dir if target_project_dir is not None else self._project_dir
        ).strip()
        if not project_dir:
            raise RuntimeError("Pro Tools 'Project directory' is not configured.")
        if not os.path.isdir(project_dir):
            raise RuntimeError(f"Pro Tools 'Project directory' does not exist: {project_dir}")
        if not session.project_name:
            raise RuntimeError("Project name is empty.")
        if ptslh.is_session_open(engine):
            raise RuntimeError("A Pro Tools session is currently open. Save and close it in Pro Tools, then try again.")
        if progress_cb:
            progress_cb(5, 100, "Calculating audio specifications...")
        rate_enum, depth_enum = self._get_optimal_session_specs(session)
        if progress_cb:
            progress_cb(10, 100, f"Creating session '{session.project_name}'...")
        ptslh.create_session_from_template(
            engine, session.project_name, project_dir,
            self._instance_group, self._instance_name,
            sample_rate=rate_enum, bit_depth=depth_enum, timeout=self._template_create_timeout,
        )
        created_path = os.path.join(project_dir, session.project_name, f"{session.project_name}.ptx")
        record("create_session", session.project_name)
        if not ptslh.wait_for_host_ready(engine, timeout=self._template_create_timeout, sleep_time=self._command_delay):
            raise RuntimeError(
                f"Pro Tools did not become ready within {self._template_create_timeout:g} seconds after creating the session."
            )
        if not ptslh.session_matches_path(engine, created_path):
            raise RuntimeError("Pro Tools is no longer in the session created for this transfer.")
        return created_path

    def _build_group_palette(self, engine, session: SessionContext) -> dict[str, int]:
        pt_palette = ptslh.get_color_palette(engine)
        group_palette_idx: dict[str, int] = {}
        if not pt_palette:
            return group_palette_idx
        for entry in session.transfer_manifest:
            if entry.group and entry.group not in group_palette_idx:
                argb = self._resolve_group_color(entry.group, session)
                if argb:
                    idx = _closest_palette_index(argb, pt_palette)
                    if idx is not None:
                        group_palette_idx[entry.group] = idx
        return group_palette_idx

    def _import_transfer_audio(self, engine, valid_work, batch_job_id, record):
        all_filepaths = list(dict.fromkeys(media.filepath for _, media, _, _ in valid_work))
        clip_id_map: dict[str, list[str]] = {}
        file_id_map: dict[str, list[str]] = {}
        import_failures: dict[str, str] = {}
        try:
            import_resp = ptslh.batch_import_audio(engine, all_filepaths, batch_job_id=batch_job_id, progress=25)
            time.sleep(self._command_delay)
            if import_resp:
                for entry in import_resp.get("file_list", []):
                    orig = entry.get("original_input_path", "")
                    dest_list = entry.get("destination_file_list", [])
                    if dest_list and dest_list[0].get("clip_id_list"):
                        norm = os.path.normcase(orig)
                        clip_id_map[norm] = list(dest_list[0]["clip_id_list"])
                        fids = [str(d["file_id"]) for d in dest_list if d.get("file_id")]
                        if fids:
                            file_id_map[norm] = fids
                for fail in import_resp.get("failure_list", []):
                    fail_path = fail.get("file_path") or fail.get("original_input_path", "")
                    import_failures[os.path.normcase(fail_path)] = (
                        fail.get("failure_message") or "Pro Tools rejected the audio file."
                    )
        except Exception as exc:
            record("batch_import", error=str(exc))
            return None, None, None
        return clip_id_map, file_id_map, import_failures

    def _compute_live_strip_result(
        self, session: SessionContext, entry_id: str | None, group_label: str,
        staging: ProToolsTrackStaging, *, src_sr: int, session_sr: int,
        envelopes: dict[str, StripPeakEnvelope] | None = None,
    ) -> StripSilenceResult | None:
        opts = self._live_ptx_options(session)
        pt_state = session.daw_state.get(self.id, {})
        overrides = pt_state.get("strip_overrides")
        dec = resolve_protools_track_strip(
            session, entry_id or "", group_label,
            scope=opts.strip_scope, base_params=opts.strip_params,
            strip_overrides=overrides if isinstance(overrides, dict) else None,
        )
        if not dec.enabled:
            return None
        env = envelopes.get(staging.filepath) if envelopes is not None else None
        if env is not None:
            res = compute_strip_regions_from_envelope(env, dec.params, gain_db=staging.clip_gain_db)
        else:
            res = compute_strip_regions_for_file(staging.filepath, dec.params, gain_db=staging.clip_gain_db)
        return _rescale_strip_result(res, src_sr, session_sr)

    def _spot_one_live_track(
        self, engine, item: _LiveSpotItem,
        strip_res: StripSilenceResult | None, batch_job_id, pct: int,
        strip_fades: list[OfflineFadeRequest],
    ) -> None:
        created_name, tid, track, clip_ids, file_ids = (
            item.created_name, item.track_id, item.track, item.clip_ids, item.file_ids,
        )
        if strip_res is None:
            ptslh.spot_clips(engine, clip_ids, tid, batch_job_id=batch_job_id, progress=pct)
            return
        if strip_res.all_below_threshold and strip_res.kept_whole_fallback:
            log.warning("Strip Silence: '%s' is entirely below threshold; keeping whole clip untouched.", created_name)
        if not strip_res.regions:
            return
        whole = (
            len(strip_res.regions) == 1
            and strip_res.regions[0].start_sample == 0
            and strip_res.regions[0].end_sample == strip_res.total_samples
        )
        if whole:
            ptslh.spot_clips(engine, clip_ids, tid, batch_job_id=batch_job_id, progress=pct)
            return
        region_pairs = [(r.start_sample, r.end_sample) for r in strip_res.regions]
        spotted_via_subclips = False
        if file_ids:
            try:
                created_ids = ptslh.create_audio_clips(
                    engine, file_ids, region_pairs, base_name=created_name,
                    channels=track.channels, batch_job_id=batch_job_id, progress=pct,
                )
                if len(created_ids) == len(strip_res.regions) and all(created_ids):
                    for sub_ids, reg in zip(created_ids, strip_res.regions):
                        ptslh.spot_clips(
                            engine, sub_ids, tid, batch_job_id=batch_job_id,
                            progress=pct, start_sample=reg.start_sample,
                        )
                    spotted_via_subclips = True
            except Exception as exc:
                log.info("CreateAudioClips unavailable for %r (%s); falling back to Clear gaps.", created_name, exc)
        if not spotted_via_subclips:
            ptslh.spot_clips(engine, clip_ids, tid, batch_job_id=batch_job_id, progress=pct)
            try:
                ptslh.clear_silent_gaps_fallback(
                    engine, created_name, region_pairs, strip_res.total_samples,
                    batch_job_id=batch_job_id, progress=pct,
                )
            except Exception as exc:
                log.warning("Strip Silence Clear fallback failed for %r (%s); whole clip preserved.", created_name, exc)
                return
        for reg in strip_res.regions:
            if reg.fade_in_samples > 0:
                strip_fades.append(OfflineFadeRequest(created_name, "in", reg.start_sample, reg.fade_in_samples))
            if reg.fade_out_samples > 0:
                strip_fades.append(
                    OfflineFadeRequest(created_name, "out", reg.end_sample - reg.fade_out_samples, reg.fade_out_samples)
                )

    def _precompute_live_strip_envelopes(
        self,
        session: SessionContext,
        work_by_folder: dict[str, list[tuple[str, TrackContext, list[str], list[str], ProToolsTrackStaging]]],
        entry_by_file_name: dict[tuple[str, str], Any],
    ) -> dict[str, StripPeakEnvelope]:
        opts = self._live_ptx_options(session)
        pt_state = session.daw_state.get(self.id, {})
        strip_overrides = pt_state.get("strip_overrides")
        strip_paths: list[str] = []
        for folder_items in work_by_folder.values():
            for name, track, _cids, _fids, staging in folder_items:
                man_entry = entry_by_file_name.get((name, track.filename))
                grp = (man_entry.group if man_entry else None) or track.group or ""
                dec = resolve_protools_track_strip(
                    session, man_entry.entry_id if man_entry else "", grp,
                    scope=opts.strip_scope, base_params=opts.strip_params,
                    strip_overrides=strip_overrides if isinstance(strip_overrides, dict) else None,
                )
                if dec.enabled and staging.filepath and os.path.isfile(staging.filepath):
                    strip_paths.append(staging.filepath)
        return compute_peak_envelopes_parallel(strip_paths, ignore_errors=True) if strip_paths else {}

    def _spot_transfer_tracks(
        self, engine, session: SessionContext, valid_work, folder_map,
        import_bundle: _LiveImportBundle,
        group_palette_idx, batch_job_id, progress_cb, record,
    ):
        clip_id_map = import_bundle.clip_id_map
        file_id_map = import_bundle.file_id_map
        import_failures = import_bundle.import_failures
        entry_by_file_name = {
            (os.path.splitext(e.daw_track_name)[0], e.output_filename): e
            for e in session.transfer_manifest
        }
        work_by_folder: dict[str, list[tuple[str, TrackContext, list[str], list[str], ProToolsTrackStaging]]] = {}
        rate_enum, _ = self._get_optimal_session_specs(session)
        try:
            session_sr = int(rate_enum.split("_", 1)[1])
        except (IndexError, ValueError):
            session_sr = 48000
        for folder_id, staging, name, track in valid_work:
            key = os.path.normcase(staging.filepath)
            clip_ids = clip_id_map.get(key)
            if not clip_ids or key in import_failures:
                record("import_audio", name, error=import_failures.get(
                    key, f"Pro Tools returned no clips for '{staging.filepath}'."))
                continue
            raw_fids = file_id_map.get(key, [])
            fids = [raw_fids] if isinstance(raw_fids, str) else list(raw_fids)
            work_by_folder.setdefault(folder_id, []).append((name, track, clip_ids, fids, staging))

        total_spot = sum(len(items) for items in work_by_folder.values())
        if total_spot == len(valid_work):
            record("batch_import")

        envelopes = self._precompute_live_strip_envelopes(session, work_by_folder, entry_by_file_name)

        color_groups: dict[int, list[str]] = {}
        created_tracks: list[tuple[str, str, ProToolsTrackStaging, TrackContext]] = []
        strip_fades: list[OfflineFadeRequest] = []
        attempted = 0
        for fid, folder_items in work_by_folder.items():
            folder_name = folder_map[fid]["name"]
            for name, track, clip_ids, file_ids, staging in reversed(folder_items):
                attempted += 1
                pct = 30 + int(50 * attempted / total_spot)
                track_format = "TF_Mono" if track.channels == 1 else "TF_Stereo"
                man_entry = entry_by_file_name.get((name, track.filename))
                group_label = (man_entry.group if man_entry else None) or track.group or ""
                try:
                    strip_res = self._compute_live_strip_result(
                        session, man_entry.entry_id if man_entry else None, group_label,
                        staging, src_sr=track.samplerate or session_sr, session_sr=session_sr,
                        envelopes=envelopes,
                    )
                    tid, created_name = ptslh.create_track_with_name(
                        engine, name, track_format,
                        insertion_point_track_name=folder_name, insertion_point_position="TIPoint_First",
                        batch_job_id=batch_job_id, progress=pct,
                    )
                    self._spot_one_live_track(
                        engine, _LiveSpotItem(created_name, tid, track, clip_ids, file_ids),
                        strip_res, batch_job_id, pct, strip_fades,
                    )
                    record("spot_clip", created_name)
                    created_tracks.append((created_name, tid, staging, track))
                    if track.group in group_palette_idx:
                        color_groups.setdefault(group_palette_idx[track.group], []).append(created_name)
                except Exception as exc:
                    record("spot_clip", name, error=str(exc))
                if progress_cb:
                    progress_cb(pct, 100, f"Transferred {len(created_tracks)}/{total_spot} tracks")
        return color_groups, created_tracks, strip_fades

    def _apply_transfer_colors_and_faders(self, engine, color_groups, created_tracks, batch_job_id, record) -> None:
        for cidx, names in color_groups.items():
            try:
                ptslh.colorize_tracks(engine, names, cidx, batch_job_id=batch_job_id, progress=90)
                record("colorize_tracks", ", ".join(names))
            except Exception as exc:
                record("colorize_tracks", ", ".join(names), error=str(exc))

        if not ptslh.VOLUME_AUTOMATION_ENABLED:
            return
        for name, t_id, staging, _track in created_tracks:
            fader_db = staging.legacy_ptsl_fader_db
            if fader_db == 0.0:
                continue
            try:
                ptslh.set_track_volume(engine, t_id, fader_db, batch_job_id=batch_job_id, progress=95)
                record("set_fader", name, fader_db=fader_db)
            except Exception as exc:
                detail = str(exc)
                error = f"Could not write volume automation at sample 0. {detail}"
                command_error = detail.casefold()
                unavailable = (
                    "private api has not been enabled in this session" in command_error
                    or "pt_unsupportedcommand" in command_error
                )
                if unavailable:
                    error += " SessionPrep stopped volume automation writes for this transfer."
                record("set_fader", name, fader_db=fader_db, error=error)
                if unavailable:
                    break

    def _apply_folder_output_routing(
        self, engine, created_session_path: str, created_tracks, progress_cb, record,
        *, auto_route_folders: bool | None = None,
    ) -> None:
        eff_auto_route = self._auto_route_folders if auto_route_folders is None else auto_route_folders
        if not eff_auto_route or not created_tracks or not is_valid_ptx_file(created_session_path):
            return
        if not hasattr(engine, "track_list"):
            return
        try:
            if not ptslh.session_matches_path(engine, created_session_path):
                raise RuntimeError("Pro Tools switched sessions before SessionPrep could route track outputs.")
            if progress_cb:
                progress_cb(92, 100, "Routing tracks to parent folder busses...")
            ptslh.save_session(engine)
            ptx = PtxSession.from_file(created_session_path)
            live_tracks = engine.track_list()
            created_ids = {tid for _, tid, _, _ in created_tracks}
            routed, route_errors, warnings = execute_folder_output_routing(engine, ptx, live_tracks, created_ids)
            for warn in warnings:
                log.warning("Pro Tools routing: %s", warn)
            for entry in routed:
                record("route_output", entry.track_name, bus=entry.target_bus_name, signalpath_id=entry.target_signalpath_id)
            for target_label, err in route_errors:
                record("route_output", target_label, error=err)
        except Exception as exc:
            record("route_output", "", error=str(exc))

    def _remove_empty_folders_and_vcas(
        self, engine, created_session_path: str, created_tracks, progress_cb, record,
        *, remove_unused_aux_tracks: bool | None = None,
    ) -> None:
        eff_cleanup = self._remove_unused_aux_tracks if remove_unused_aux_tracks is None else remove_unused_aux_tracks
        if not eff_cleanup or not created_tracks or not is_valid_ptx_file(created_session_path):
            return
        if not hasattr(engine, "track_list"):
            return
        try:
            if not ptslh.session_matches_path(engine, created_session_path):
                raise RuntimeError("Pro Tools switched sessions before SessionPrep could remove empty folders.")
            if progress_cb:
                progress_cb(94, 100, "Removing empty folders, unused VCAs, and orphaned Auxes...")
            ptslh.save_session(engine)
            ptx = PtxSession.from_file(created_session_path)
            live_tracks = engine.track_list()
            del_folders, del_vcas, del_auxes, del_errors = execute_empty_folder_cleanup(
                engine, ptx, live_tracks, remove_unused_aux_tracks=True,
            )
            for fname in del_folders:
                record("remove_empty_folder", fname)
            for vname in del_vcas:
                record("remove_unused_vca", vname)
            for aname in del_auxes:
                record("remove_unused_aux", aname)
            for op, target_label, err in del_errors:
                record(op, target_label, error=err)
        except Exception as exc:
            record("remove_empty_folder", "", error=str(exc))

    def _rollback_and_reopen(
        self, engine, session_name: str, created_session_path: str, orig_bytes: bytes | None, exc: Exception, record,
    ) -> None:
        if orig_bytes is None:
            record("reopen_session", session_name, error=f"Could not reopen session: {exc}")
            return
        try:
            atomic_write_bytes(created_session_path, orig_bytes)
        except Exception as rb_exc:
            record(
                "reopen_session", session_name,
                error=f"Reopen failed ({exc}); rollback of original .ptx also failed: {rb_exc}",
            )
            return
        try:
            ptslh.open_session(engine, created_session_path)
        except Exception as reopen_exc:
            log.warning("Reopen of rolled-back .ptx also failed: %s", reopen_exc)
        record("reopen_session", session_name, error=f"Reopen failed after .ptx patch; rolled back: {exc}")

    def _apply_post_close_ptx_pass(
        self, engine, session: SessionContext, created_session_path: str, created_tracks,
        close_when_done: bool, progress_cb, record,
        strip_fades: list[OfflineFadeRequest] | None = None,
    ) -> None:
        if progress_cb:
            progress_cb(96, 100, "Applying Clip Gain, VCA groups, and bus staging...")
        orig_bytes: bytes | None = None
        meta: PatchSummary = empty_patch_summary()
        graph = None
        opts = self._live_ptx_options(session)
        pt_state = session.daw_state.get(self.id, {})
        overrides = pt_state.get("bus_fader_overrides")
        bus_out_ovr = pt_state.get("bus_outlier_overrides")
        try:
            orig_bytes, meta, graph = run_post_close_ptx_enhancement(
                created_session_path, session, created_tracks,
                gain_mode=self._gain_mode,
                trim_plugin=opts.trim_plugin,
                auto_group_folders=opts.auto_group_folders,
                link_template_vcas=opts.link_template_vcas,
                group_type=opts.group_type,
                stage_bus_faders=opts.stage_bus_faders,
                pan_law_db=opts.pan_law_db,
                fader_ceiling_db=self.fader_ceiling_db,
                bus_fader_overrides=overrides if isinstance(overrides, dict) else None,
                bus_outlier_overrides=bus_out_ovr if isinstance(bus_out_ovr, dict) else None,
                fades=strip_fades,
            )
        except Exception as exc:
            record("patch_ptx", session.project_name, error=str(exc))
            if not close_when_done:
                try:
                    ptslh.open_session(engine, created_session_path)
                except Exception as reopen_exc:
                    record("reopen_session", session.project_name, error=f"Could not reopen session after patch failure: {reopen_exc}")
            return
        sf_dict: dict[str, Any] | None = None
        if graph is not None:
            sf_dict = graph.to_dict()
            from .export_readback import attach_export_readback_to_signal_flow

            attach_export_readback_to_signal_flow(
                "protools", created_session_path, sf_dict, leaf_uses_trim=False,
            )
        if not close_when_done:
            try:
                ptslh.open_session(engine, created_session_path)
            except Exception as exc:
                self._rollback_and_reopen(engine, session.project_name, created_session_path, orig_bytes, exc, record)
                return
        if sf_dict is not None:
            session.daw_state.setdefault(self.id, {})["signal_flow"] = sf_dict
        for tname, info in (meta.get("cleared_inputs") or {}).items():
            if info.get("cleared"):
                record("clear_input", tname, previous_input=info.get("previous_input"))
        for tname, info in meta["clip_gains"].items():
            if info.get("clip_count", 1) > 0:
                record("set_clip_gain", tname, clip_gain_db=info["target_db"])
        for tname, info in (meta.get("slot_a_trims") or {}).items():
            record(
                "set_slot_a_trim", tname,
                plugin=info.get("plugin"), trim_db=info.get("target_db"),
                activated=info.get("activated"), auto_inserted=info.get("auto_inserted", False),
            )
        for tname, info in meta["volumes"].items():
            record("set_fader_ptx", tname, fader_db=info["target_db"])
        for grp in meta["groups"]:
            record("set_group", grp["name"], vca_track=grp.get("vca_track"), members=grp.get("member_tracks", []))

    def _needs_post_close_ptx_pass(self, created_session_path: str, created_tracks) -> bool:
        return bool(created_tracks and is_patchable_ptx_candidate(created_session_path))

    def _finalize_transfer_session(
        self, engine, session: SessionContext, created_session_path: str, created_tracks,
        close_when_done: bool, progress_cb, record,
        strip_fades: list[OfflineFadeRequest] | None = None,
    ) -> None:
        needs_ptx_pass = self._needs_post_close_ptx_pass(created_session_path, created_tracks)
        operation = "close_session" if close_when_done else "save_session"
        try:
            if progress_cb:
                msg = "Saving and closing session..." if close_when_done else "Saving session..."
                progress_cb(98, 100, msg)
            if not ptslh.session_matches_path(engine, created_session_path):
                raise RuntimeError("Pro Tools switched sessions before SessionPrep could save this project.")
            try:
                ptslh.deselect_all_tracks(engine)
            except Exception as exc:
                log.debug("Could not deselect all tracks via PTSL before save: %s", exc)
            if close_when_done or needs_ptx_pass:
                ptslh.close_session(engine, save_on_close=True, delay=self._command_delay)
                if needs_ptx_pass and ptslh.is_session_open(engine):
                    raise RuntimeError("Pro Tools still reports an open session after CloseSession.")
            else:
                ptslh.save_session(engine)
            record(operation, session.project_name)
        except Exception as exc:
            record(operation, session.project_name, error=str(exc))
            return
        if needs_ptx_pass:
            if is_valid_ptx_file(created_session_path):
                self._apply_post_close_ptx_pass(
                    engine, session, created_session_path, created_tracks, close_when_done, progress_cb, record,
                    strip_fades=strip_fades,
                )
            elif not close_when_done:
                try:
                    ptslh.open_session(engine, created_session_path)
                except Exception as exc:
                    record("reopen_session", session.project_name, error=str(exc))

    def _preflight_ptsl_destination(
        self,
        session: SessionContext,
        target_project_dir: str | None,
        record,
    ) -> bool:
        project_dir = (target_project_dir if target_project_dir is not None else self._project_dir).strip()
        if project_dir and session.project_name:
            dest_hint = self.output_path_in_dir(project_dir, session)
            dest_err = self.validate_output_destination(session, dest_hint, replace_existing=False)
            if dest_err:
                record("create_session", session.project_name, error=dest_err)
                return False
        return True

    def _execute_transfer_ptsl_hybrid(
        self,
        session: SessionContext,
        folder_map: dict[str, Any],
        valid_work: list[tuple[str, ProToolsTrackStaging, str, TrackContext]],
        progress_cb,
        close_when_done: bool,
        record,
        target_project_dir: str | None = None,
    ) -> None:
        if not self._preflight_ptsl_destination(session, target_project_dir, record):
            return
        engine = None
        batch_job_id: str | None = None
        created_session_path: str | None = None
        created_tracks: list[tuple[str, str, ProToolsTrackStaging, TrackContext]] = []
        strip_fades: list[OfflineFadeRequest] = []
        try:
            if progress_cb:
                progress_cb(0, 100, "Connecting to Pro Tools...")
            engine = self._open_engine()
            if progress_cb:
                progress_cb(2, 100, "Waiting for Pro Tools to become ready...")
            if not ptslh.wait_for_host_ready(engine, timeout=25.0, sleep_time=self._command_delay):
                raise RuntimeError("Pro Tools is busy or not ready. Please bring its window to the front to wake it.")

            created_session_path = self._create_transfer_session(
                engine, session, progress_cb, record, target_project_dir=target_project_dir,
            )
            opts = self._live_ptx_options(session)
            group_palette_idx = self._build_group_palette(engine, session) if opts.apply_track_colors else {}
            batch_job_id = ptslh.create_batch_job(engine, "SessionPrep Create", f"Importing {len(valid_work)} tracks")
            if progress_cb:
                progress_cb(20, 100, "Importing audio to clip list...")

            imported = self._import_transfer_audio(engine, valid_work, batch_job_id, record)
            if len(imported) == 3:
                clip_id_map, file_id_map, import_failures = imported
            else:
                clip_id_map, import_failures = imported
                file_id_map = {}
            if clip_id_map is None:
                return
            color_groups, created_tracks, strip_fades = self._spot_transfer_tracks(
                engine, session, valid_work, folder_map,
                _LiveImportBundle(clip_id_map, file_id_map or {}, import_failures),
                group_palette_idx, batch_job_id, progress_cb, record,
            )
            self._apply_transfer_colors_and_faders(engine, color_groups, created_tracks, batch_job_id, record)
            if batch_job_id:
                try:
                    ptslh.complete_batch_job(engine, batch_job_id)
                    batch_job_id = None
                except Exception as exc:
                    record("complete_batch", error=str(exc))
            opts = self._live_ptx_options(session)
            self._apply_folder_output_routing(
                engine, created_session_path, created_tracks, progress_cb, record,
                auto_route_folders=opts.auto_route_folders,
            )
            self._remove_empty_folders_and_vcas(
                engine, created_session_path, created_tracks, progress_cb, record,
                remove_unused_aux_tracks=opts.remove_unused_aux_tracks,
            )
        except Exception as exc:
            record("transfer" if created_session_path else "create_session", session.project_name, error=str(exc))
        finally:
            if engine is not None:
                if batch_job_id:
                    ptslh.cancel_batch_job(engine, batch_job_id)
                if created_session_path:
                    self._finalize_transfer_session(
                        engine, session, created_session_path, created_tracks, close_when_done, progress_cb, record,
                        strip_fades=strip_fades,
                    )
                engine.close()

    def _record_offline_write_results(self, session: SessionContext, output, record) -> None:
        plan, staged, res = output.plan, output.staged, output.write_result
        record("create_session", plan.session_name, path=str(staged.ptx_path))
        for sf in staged.staged_files:
            record("stage_audio", sf.filename, converted=sf.converted, sample_rate=sf.sample_rate, bit_depth=sf.bit_depth)
        for pt in plan.tracks:
            record("create_track", pt.track_name, folder=pt.parent_folder_name, bus=pt.output_bus_name)
        for ftrk in plan.cleanup_plan.empty_folders:
            record("remove_empty_folder", ftrk.name)
        for vtrk in plan.cleanup_plan.unused_vcas:
            record("remove_unused_vca", vtrk.name)
        for atrk in plan.cleanup_plan.orphaned_auxes:
            record("remove_unused_aux", atrk.name)
        meta = res.patch_summary
        for tname, info in (meta.get("clip_gains") or {}).items():
            record("set_clip_gain", tname, clip_gain_db=info["target_db"])
        for tname, info in (meta.get("slot_a_trims") or {}).items():
            record(
                "set_slot_a_trim", tname, plugin=info.get("plugin"),
                trim_db=info.get("target_db"), activated=info.get("activated"),
                auto_inserted=info.get("auto_inserted", False),
            )
        for tname, info in (meta.get("volumes") or {}).items():
            record("set_fader_ptx", tname, fader_db=info["target_db"])
        for grp in meta.get("groups") or ():
            record("set_group", grp["name"], vca_track=grp.get("vca_track"), members=grp.get("member_tracks", []))
        if plan.signal_flow is not None:
            sf_dict = plan.signal_flow.to_dict()
            from .export_readback import attach_export_readback_to_signal_flow

            attach_export_readback_to_signal_flow("protools", str(staged.ptx_path), sf_dict, leaf_uses_trim=False)
            session.daw_state.setdefault(self.id, {})["signal_flow"] = sf_dict

    def _resolve_offline_template_file(
        self,
        stack: ExitStack,
        session: SessionContext,
        pt_state: dict[str, Any],
        record,
        *,
        pan_law_db: float | None = None,
        apply_track_colors: bool = True,
    ) -> Path | None:
        if self._is_blank_project:
            tmp_dir = stack.enter_context(tempfile.TemporaryDirectory(prefix="sp_pt_blank_"))
            return write_blank_protools_ptxt(
                session,
                Path(tmp_dir) / "blank_template.ptxt",
                folders=list(pt_state.get("folders") or ()),
                pan_law_db=self._pan_law_db if pan_law_db is None else pan_law_db,
                apply_track_colors=apply_track_colors,
            )
        template_file, _mtime = self._template_file_and_mtime()
        if template_file is None or not is_valid_ptx_file(template_file):
            record(
                "create_session", session.project_name,
                error=f"Pro Tools template file not found or invalid: {template_file or self._instance_name}",
            )
            return None
        return template_file

    def _build_offline_creation_plan(
        self,
        template_file: Path,
        session: SessionContext,
        pt_state: dict[str, Any],
        opts: Any,
        progress: StageProgress,
    ):
        overrides = pt_state.get("bus_fader_overrides")
        bus_out_ovr = pt_state.get("bus_outlier_overrides")
        strip_overrides = pt_state.get("strip_overrides")
        return build_protools_creation_plan(
            template_file, session,
            pt_state.get("assignments") or {},
            list(pt_state.get("folders") or ()),
            track_order=pt_state.get("track_order"),
            auto_route=opts.auto_route_folders,
            gain_mode=self._gain_mode,
            trim_plugin=opts.trim_plugin,
            auto_group_folders=opts.auto_group_folders,
            link_template_vcas=opts.link_template_vcas,
            group_type=opts.group_type,
            stage_bus_faders=opts.stage_bus_faders,
            pan_law_db=opts.pan_law_db,
            fader_ceiling_db=self.fader_ceiling_db,
            remove_unused_aux_tracks=opts.remove_unused_aux_tracks,
            apply_track_colors=opts.apply_track_colors,
            bus_fader_overrides=overrides if isinstance(overrides, dict) else None,
            bus_outlier_overrides=bus_out_ovr if isinstance(bus_out_ovr, dict) else None,
            strip_scope=opts.strip_scope,
            strip_params=opts.strip_params,
            strip_overrides=strip_overrides if isinstance(strip_overrides, dict) else None,
            progress_cb=progress.sub_callback(0.05, 0.35, prefix="Computing Signal Flow: "),
        )

    def _execute_transfer_offline_ptx(
        self,
        session: SessionContext,
        folder_map: dict[str, Any],
        valid_work: list[tuple[str, ProToolsTrackStaging, str, TrackContext]],
        progress_cb,
        record,
        target_project_dir: str | None = None,
    ) -> None:
        del folder_map, valid_work
        project_dir = (target_project_dir if target_project_dir is not None else self._project_dir).strip()
        if not project_dir or not os.path.isdir(project_dir):
            record(
                "create_session", session.project_name,
                error="Pro Tools 'Project directory' is not configured or does not exist.",
            )
            return
        replace_existing = not session.config.get("_batch_transfer", False)
        dest_hint = self.output_path_in_dir(project_dir, session)
        dest_err = self.validate_output_destination(session, dest_hint, replace_existing=replace_existing)
        if dest_err:
            record("create_session", session.project_name, error=dest_err)
            return
        opts = self._live_ptx_options(session)
        pt_state = session.daw_state.get(self.id, {})
        try:
            with ExitStack() as stack:
                template_file = self._resolve_offline_template_file(
                    stack, session, pt_state, record,
                    pan_law_db=opts.pan_law_db,
                    apply_track_colors=opts.apply_track_colors,
                )
                if template_file is None:
                    return
                progress = StageProgress(progress_cb)
                progress.emit(0.02, "Planning offline Pro Tools session\u2026")
                plan = self._build_offline_creation_plan(template_file, session, pt_state, opts, progress)
                for fname, reason in plan.excluded_tracks.items():
                    record("plan_track", fname, error=reason)
                for warn in plan.warnings:
                    log.warning("Offline Pro Tools planning: %s", warn)
                if not plan.tracks:
                    record(
                        "create_session", session.project_name,
                        error="No valid audio tracks remained to create after offline Pro Tools planning.",
                    )
                    return
                output = execute_offline_ptx_creation(
                    plan, project_dir,
                    replace_existing=replace_existing,
                    progress_cb=progress.sub_callback(0.35, 0.98),
                )
                for warn in output.strip_warnings:
                    log.warning(warn)
                self._record_offline_write_results(session, output, record)
        except Exception as exc:
            record("create_session", session.project_name, error=str(exc))

    def transfer(
        self,
        session: SessionContext,
        output_path: str,
        progress_cb=None,
        close_when_done: bool = True,
    ) -> list[DawCommandResult]:
        """Create a new Pro Tools session from a template or blank synthesis, import audio, route, and stage gains."""
        effective_backend = "offline_ptx" if self._is_blank_project else self._transfer_backend
        log.debug("transfer() called (backend=%s, blank=%s)", effective_backend, self._is_blank_project)
        if effective_backend not in ("ptsl_hybrid", "offline_ptx"):
            return [
                DawCommandResult(
                    DawCommand("transfer", session.project_name, {}),
                    False,
                    f"Unknown Pro Tools transfer backend: {effective_backend!r}",
                )
            ]
        if effective_backend != "offline_ptx":
            try:
                from ptsl import PTSL_pb2 as pt  # noqa: F401 – validates install
            except ImportError:
                log.debug("py-ptsl not installed")
                return [DawCommandResult(DawCommand("transfer", "", {}), False, "py-ptsl package not installed")]

        pt_state = session.daw_state.get(self.id, {})
        if not pt_state.get("assignments"):
            log.debug("No assignments, returning early")
            return []

        results: list[DawCommandResult] = []

        def record(operation: str, target: str = "", *, error: str | None = None, **params: Any) -> None:
            results.append(DawCommandResult(DawCommand(operation, target, params), error is None, error))

        folder_map, valid_work = self._ordered_transfer_work(session, pt_state, record)
        if not valid_work:
            return results

        target_project_dir = self._resolve_target_project_dir(output_path)
        if effective_backend == "offline_ptx":
            self._execute_transfer_offline_ptx(
                session, folder_map, valid_work, progress_cb, record, target_project_dir,
            )
        else:
            self._execute_transfer_ptsl_hybrid(
                session, folder_map, valid_work, progress_cb, close_when_done, record, target_project_dir,
            )

        if progress_cb and all(result.success for result in results):
            progress_cb(100, 100, "Project creation complete")
        return results

    def sync(self, session: SessionContext) -> list[DawCommandResult]:
        return []

    def execute_commands(
        self,
        session: SessionContext,
        commands: list[DawCommand],
    ) -> list[DawCommandResult]:
        return []


def _rescale_strip_result(
    res: StripSilenceResult, src_sr: int, dst_sr: int
) -> StripSilenceResult:
    """Rescale Strip Silence sample boundaries when *src_sr* differs from Pro Tools session *dst_sr*."""
    if src_sr <= 0 or dst_sr <= 0 or src_sr == dst_sr:
        return res
    from sessionpreplib.strip_silence import StripRegion

    scale = dst_sr / float(src_sr)
    new_total = max(0, int(round(res.total_samples * scale)))
    scaled: list[StripRegion] = []
    prev_end = 0
    for reg in res.regions:
        s = max(prev_end, min(new_total, int(round(reg.start_sample * scale))))
        e = max(s, min(new_total, int(round(reg.end_sample * scale))))
        if e <= s:
            continue
        length = e - s
        half = length // 2
        f_in = 0 if (reg.fade_in_samples <= 0 or s == 0) else min(half, max(1, int(round(reg.fade_in_samples * scale))))
        f_out = 0 if (reg.fade_out_samples <= 0 or e == new_total) else min(half, max(1, int(round(reg.fade_out_samples * scale))))
        scaled.append(StripRegion(s, e, fade_in_samples=f_in, fade_out_samples=f_out))
        prev_end = e
    kept = sum(r.length_samples for r in scaled)
    ratio = max(0.0, min(1.0, 1.0 - (kept / float(new_total)))) if new_total > 0 else 0.0
    return StripSilenceResult(
        tuple(scaled), new_total, kept, ratio, res.all_below_threshold, res.kept_whole_fallback,
    )
