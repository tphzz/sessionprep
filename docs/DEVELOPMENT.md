# SessionPrep — Architecture & Development Guide

This document describes the architecture, development setup, packaging, and engineering conventions of SessionPrep.

Core detection, analysis, gain-staging, repair, and DAW export logic lives in `sessionpreplib` so the CLI (`sessionprep.py`), desktop GUI (`sessionprepgui`), and automated tests share one implementation without duplication.

---

## Table of Contents

1. [Development Setup](#1-development-setup)
2. [Building & Distribution](#2-building--distribution)
3. [Package Layout](#3-package-layout)
4. [Core Models](#4-core-models)
5. [Audio Utilities](#5-audio-utilities)
6. [Detectors](#6-detectors)
7. [Audio Processors](#7-audio-processors)
8. [DAW Processors](#8-daw-processors)
9. [Pipeline](#9-pipeline)
10. [Session Queue](#10-session-queue)
11. [Configuration & Presets](#11-configuration--presets)
12. [Event System](#12-event-system)
13. [Rendering & Summary Aggregation](#13-rendering--summary-aggregation)
14. [Schema Versioning](#14-schema-versioning)
15. [Error Isolation Strategy](#15-error-isolation-strategy)
16. [Validation Layer](#16-validation-layer)
17. [CLI App (`sessionprep.py`)](#17-cli-app-sessionpreppy)
18. [GUI App (`sessionprep-gui.py` / `sessionprepgui/`)](#18-gui-app-sessionprep-guipy--sessionprepgui)
19. [Layer Overview](#19-layer-overview)
20. [Code Quality & Automated Architecture Guardrails](#20-code-quality--automated-architecture-guardrails)

---

## 1. Development Setup

This project uses [uv](https://docs.astral.sh/uv/) for dependency management,
virtual environments, and Python version management. All configuration lives in
`pyproject.toml` (PEP 621).

### 1.1 Prerequisites

- Python 3.13 (uv can install this for you)
- uv — install via:
  ```
  # Windows (PowerShell)
  powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

  # macOS / Linux
  curl -LsSf https://astral.sh/uv/install.sh | sh
  ```

### 1.2 Setting Up the Environment

```bash
# Clone the repository
git clone https://github.com/tphzz/sessionprep.git
cd sessionprep

# Create virtual environment and install all dependencies (core + CLI/GUI extras + dev)
uv sync --all-extras
```

`uv sync --all-extras` reads `pyproject.toml`, creates `.venv/`, and installs core runtime dependencies, optional CLI and GUI extras, and the `dev` group from `uv.lock`. Running `uv sync` without `--all-extras` installs only core + dev dependencies (GUI tests require the `gui` extra).

### 1.3 Running from Source (GUI & CLI)

For CLI flags, examples, and Python automation snippets, see [CLI.md](CLI.md).

```bash
# Desktop GUI (via uv)
uv run --extra gui python sessionprep-gui.py

# CLI (via uv)
uv run --extra cli python sessionprep.py <directory> [options]

# Or activate the venv after `uv sync --all-extras` and run directly
# Windows:
.venv\Scripts\activate
python sessionprep-gui.py
python sessionprep.py <directory> [options]

# macOS/Linux:
source .venv/bin/activate
python sessionprep-gui.py
python sessionprep.py <directory> [options]
```

### 1.4 Running Tests & Static Checks

```bash
uv run pytest
uv run pytest -m "not ptsl_live"      # offline unit + integration tests
uv run pytest --cov=sessionpreplib    # with coverage
uv run ruff check sessionpreplib sessionprepgui sessionprep.py sessionprep-gui.py packaging build_conf.py build_nuitka.py
uv run mypy
```

Test-writing notes:
- GUI tests that own a main window or Preferences dialog should call `dispose_window` from `tests/unit/qt_helpers.py` at teardown, because closing a Qt window can leave children alive for later style changes.
- Platform-dependent unit tests must select the platform they exercise explicitly so Windows, macOS, and Linux behaviors remain verifiable on any host.

### 1.5 Adding Dependencies

```bash
# Add a runtime dependency
uv add <package>

# Add a dev-only dependency
uv add --group dev <package>
```

This updates `pyproject.toml` and `uv.lock` automatically.

### 1.6 Upgrading Dependencies

```bash
# Re-resolve all dependencies to their latest compatible versions
uv lock --upgrade

# Install the updated versions into .venv/
uv sync
```

### 1.7 Updating uv Itself

```bash
uv self update
```

### 1.8 Managing Python Versions

```bash
# Install Python 3.13
uv python install 3.13

# Pin the project to Python 3.13
uv python pin 3.13
```

### 1.9 Logging

SessionPrep uses Python's standard `logging` module with a rotating log file
and optional stderr output. Logging is configured once at startup via
`sessionpreplib.logging_setup.setup_logging()`.

Log file location — `sessionprep.log` in the OS-specific config directory:

| Platform | Path                                                              |
|----------|-------------------------------------------------------------------|
| Windows  | `%APPDATA%\sessionprep\sessionprep.log`                           |
| macOS    | `~/Library/Application Support/sessionprep/sessionprep.log`       |
| Linux    | `$XDG_CONFIG_HOME/sessionprep/sessionprep.log` (default `~/.config/`) |

The log file uses a `RotatingFileHandler` (1 MB max, 5 backups) and always
appends across sessions. A stderr handler is added automatically when a
terminal is attached.

Log level is controlled via the `SP_LOG_LEVEL` environment variable:

| Value      | Effect                              |
|------------|-------------------------------------|
| `DEBUG`    | Verbose output (timings, internals) |
| `INFO`     | Normal operation (default)          |
| `WARNING`  | Warnings and errors only            |
| `ERROR`    | Errors only                         |
| `CRITICAL` | Critical errors only                |
| `NONE`     | Disable logging entirely            |

Example:

```bash
# Enable debug logging for a single run
SP_LOG_LEVEL=DEBUG uv run python sessionprep-gui.py

# Windows (PowerShell)
$env:SP_LOG_LEVEL = "DEBUG"; uv run python sessionprep-gui.py
```

---

## 2. Building & Distribution

SessionPrep uses Nuitka for creating standalone executables.
The build metadata is centralized in `build_conf.py`.

### 2.1 Centralized Metadata (`build_conf.py`)

All build metadata—target entry points, asset paths, platform-specific names,
and library exclusion rules—is defined in `build_conf.py`. This keeps target
configuration consistent and maintains strict dependency hygiene, for example
ensuring `rich` is never bundled with the GUI.

### 2.2 Nuitka Build

The `build_nuitka.py` script uses Nuitka to transpile the desktop GUI Python
code into C and compile it to a native machine-code binary. This results in
faster startup times and better performance, at the cost of longer compilation
times. (Standalone executables ship the desktop GUI only; run the CLI from
source via `uv run --extra cli python sessionprep.py` or `pip install ".[cli]"`.)

```bash
# Build the standalone GUI (`all` is kept as an alias for `gui`)
uv run python build_nuitka.py gui

# Clean cache before building
uv run python build_nuitka.py --clean gui

# Optional flags: debug symbols/reports, low-memory mode, explicit compiler jobs
uv run python build_nuitka.py gui --debug
uv run python build_nuitka.py gui --low-memory --jobs 4
```

Output goes to `dist_nuitka/`.

Platform notes:
- `--debug` retains native symbols and build reports and attaches Windows GUI console diagnostics.
- `--low-memory` reduces peak C compiler memory usage (defaulting to 1 job unless overridden with `--jobs N`).
- On Windows ARM64, `build_conf.py` retains `scipy.integrate._lebedev` as embedded Python bytecode (`--noinclude-custom-mode=scipy.integrate._lebedev:bytecode`) to avoid MSVC heap exhaustion on that generated C unit while keeping SciPy signal processing and native extensions compiled normally.

### 2.3 Platform Suffixes

Each GUI executable name includes a platform and architecture suffix generated
automatically by `build_conf.py`:

| Platform      | GUI output filename             |
|---------------|---------------------------------|
| Windows x64   | `sessionprep-gui-win-x64.exe`   |
| Windows ARM64 | `sessionprep-gui-win-arm64.exe` |
| macOS ARM     | `sessionprep-gui-macos-arm64`   |
| macOS Intel   | `sessionprep-gui-macos-x64`     |
| Linux x64     | `sessionprep-gui-linux-x64`     |
| Linux ARM64   | `sessionprep-gui-linux-arm64`   |

Note on macOS: GUI builds always use `onedir` mode (producing a `.app`
bundle) rather than `--onefile` for macOS GUI apps. The build/packaging
helpers package the `.app` bundle as a DMG (or zip archive) for distribution.

Prerequisites for GUI builds: GUI dependencies must be installed:
`uv sync --extra gui`.

### 2.4 Python Package (pip-installable)

The project remains installable as a standard Python package:

```bash
# Install from local source
pip install .

# Build a wheel
uv build
```

After installation, the CLI is available as `sessionprep`.

### 2.5 Version Management

The version number is derived from Git; do not edit a hard-coded version in
the codebase.

- For local source checkouts, a valid exact tag supplies the normalized
  PEP 440 version.
- Version-named branches retain their base and append a development suffix,
  for example `0.3.5.dev0+gb2f7cf6`. Other branches use the nearest reachable
  valid version tag, commit distance and hash, or base `0.0.0` without an ancestor.
- Source archives can use generated metadata. Compiled/frozen apps use generated
  or installed metadata and never invoke Git at runtime.

Everything else reads from this computed source:

| Consumer               | How it reads the version                                           |
|------------------------|--------------------------------------------------------------------|
| `pyproject.toml`       | `dynamic = ["version"]`; `setup.py` computes it from Git           |
| `sessionpreplib`       | `from ._version import __version__` (re-exported in `__init__.py`) |
| CLI (`sessionprep.py`) | `from sessionpreplib import __version__` (powers `--version` flag) |
| GUI About dialog       | `from sessionpreplib import __version__`                           |
| Frozen builds          | Build scripts generate `sessionpreplib/_build_version.py`          |

For installer/package metadata, pass the same computed version to the external
packager, e.g. Inno Setup `APP_VERSION` or nfpm `VERSION`. Keep installer
identity stable across releases: Windows Inno Setup `AppName`, `AppVerName`,
`UninstallDisplayName`, and `AppId` must not include the generated version;
Linux package `name` stays `sessionprep`; macOS app bundle name stays
`SessionPrep.app`. Put versions in version metadata and artifact filenames.

### 2.6 Linux Build Requirements

To build on Linux (especially with Nuitka), you need a few system libraries
installed:

```bash
# Debian / Ubuntu
sudo apt install gcc patchelf ccache libatomic1 libportaudio2

# Fedora
sudo dnf install gcc patchelf ccache libatomic-static portaudio
```

- `gcc`: The C compiler.
- `patchelf`: Required by Nuitka to modify RPATHs in standalone binaries.
- `ccache`: Optional compiler cache that speeds up local Nuitka rebuilds.
- `libatomic`: Required for linking NumPy extensions statically on some architectures/compilers.
- PortAudio runtime: Required by `sounddevice` when importing the GUI and
  running GUI unit tests (`libportaudio2` on Ubuntu/Debian, `portaudio` on Fedora);
  Python package installation alone does not supply it on Linux.

### 2.7 Project Structure for Packaging

| File                   | Purpose                                                     |
|------------------------|-------------------------------------------------------------|
| `pyproject.toml`       | Package metadata, dependencies, build config, entry points  |
| `uv.lock`              | Lockfile for reproducible dependency resolution             |
| `build_conf.py`        | Shared build metadata and isolation rules (Source of Truth) |
| `build_nuitka.py`      | Nuitka automation (optimized builds)                        |
| `sessionprep.py`       | Thin CLI entry point                                        |
| `sessionprep-gui.py`   | Thin GUI entry point                                        |

### 2.8 Dependencies

| Package       | Type           | Used by                                                                                                     |
|---------------|----------------|-------------------------------------------------------------------------------------------------------------|
| `numpy`       | Runtime        | `sessionpreplib` (DSP, array ops)                                                                           |
| `packaging`   | Runtime        | `sessionpreplib/_version.py` (version parsing)                                                              |
| `soundfile`   | Runtime        | `sessionpreplib/audio.py` (WAV/AIFF I/O, bundles libsndfile)                                                |
| `scipy`       | Runtime        | `sessionpreplib` (lazy-loaded for subsonic/ultrasonic filtering, STFT/FFT spectra, resampling)              |
| `rich`        | Optional (cli) / Dev | `sessionprep.py` (CLI rendering: tables, panels, progress; also included in `dev`)                           |
| `PySide6`     | Optional (gui) | `sessionprepgui` (Qt widgets, main window, waveform)                                                        |
| `sounddevice` | Optional (gui) | `sessionprepgui/detail/playback.py` (audio playback via PortAudio)                                          |
| `dawproject`  | Optional (gui) | `sessionpreplib/daw_processors/dawproject.py` (DAWproject file format library)                              |
| `py-ptsl`     | Optional (gui) | `sessionprepgui/daw_tools/protools/` (Pro Tools Utils PTSL companion connection; omitted on Windows ARM64) |
| `pytest`      | Dev            | Test runner                                                                                                 |
| `pytest-cov`  | Dev            | Coverage reporting                                                                                          |
| `ruff`        | Dev            | Static linting                                                                                              |
| `mypy`        | Dev            | Package-wide static type checking                                                                           |
| `pylint`      | Dev            | Legacy linter (optional)                                                                                    |
| `nuitka`      | Dev            | Standalone executable compilation                                                                           |
| `zstandard`   | Dev            | Nuitka compression support                                                                                  |
| `patchelf`    | Dev (non-Win)  | Linux/macOS binary RPATH patching during Nuitka builds                                                      |
| `pyyaml`      | Dev            | YAML parsing for packaging and test utilities                                                               |

Core runtime dependencies (`numpy`, `packaging`, `soundfile`, `scipy`) are declared in
`[project].dependencies`. CLI (`rich`) and GUI (`PySide6`, `sounddevice`, `dawproject`,
`py-ptsl`) extras are declared under `[project.optional-dependencies]`.

SoundFile 0.14.0 or newer is required for its Windows ARM64 wheel, which includes
`_soundfile_data/libsndfile_arm64.dll`. Earlier pure-Python ARM64 installs require
a separate native libsndfile installation. The frozen lockfile includes native
SoundFile wheels for all six build targets; use it rather than installing an
older version globally. Nuitka's built-in `_soundfile_data` rule includes the
bundled library. See the [SoundFile 0.14.0 release](https://github.com/bastibe/python-soundfile/releases/tag/0.14.0).
Install GUI extras with `pip install ".[gui]"` or `uv sync --extra gui` (or
`uv sync --all-extras` to install both CLI and GUI extras alongside the dev
dependency group).

---

## 3. Package Layout

```
sessionpreplib/
    __init__.py                  # Lazy PEP 562 public API surface (re-exports __version__)
    _version.py                  # Single source of truth for version resolution
    models.py                    # Dataclasses, TypedDict payloads, enums (incl. IssueLocation)
    config.py                    # Preset load/save/merge + ParamSpec config validation
    param_help.py                # Structured help metadata for preferences and Session Config
    audio.py / audio_utils.py    # Audio I/O + cached DSP utilities (lazy scipy imports)
    audition.py                  # Sample-aligned Original/Corrected repair audition
    monitor.py / mix_bands.py    # Real-time monitor playback, fades, common pad & 8-band LR8 Mix Bands
    chunks.py                    # WAV/AIFF metadata chunk I/O
    file_io.py                   # Atomic writes, backup receipts, and file signature helpers
    fader_taper.py               # Pure-Python Huber-derived asymmetric fader centering, Ride-Room Profiles & coupled KKT solver
    fader_grid.py                # Exact per-DAW HostControlGrid quantization, linked-group rounding & path interval checks
    gain_staging.py              # Group levelling, fader offsets, headroom rebalancing, Taper Health summary & anchors
    layout_files.py              # Transactional Track Layout staging and directory locking
    paths.py                     # Path normalization and safe output path helpers
    utils.py                     # Keyword matching, group assignment, sort key
    events.py                    # Thread-safe EventBus
    detector.py                  # TrackDetector / SessionDetector ABCs
    processor.py                 # AudioProcessor ABC + priority bands
    daw_processor.py             # DawProcessor ABC, StageProgress & lifecycle contract
    pipeline.py                  # Multi-phase orchestrator (analyze_phase1/2, plan, prepare, execute)
    log.py / logging_setup.py    # Centralized logging config (RotatingFileHandler, SP_LOG_LEVEL)
    queue.py                     # SessionQueue / SessionJob
    repairs.py                   # DC removal, subsonic HPF, ultrasonic FIR rendering & band evidence
    repair_plan.py               # Pre-normalization repair planning and recipe resolution
    repair_verification.py       # Post-repair detector re-verification and comparison models (schema v9)
    spectrum.py                  # Peak-preserving full and low/high inspection spectrograms
    strip_silence.py             # Streaming 1 ms peak envelope and vectorized subclip interval DSP
    summary.py / triage.py       # Diagnostic summary aggregation and per-finding triage state/punch-list helpers
    rendering.py                 # Plain-text diagnostic summary rendering facade
    reports.py                   # Text (`sessionprep.txt`) and JSON (`sessionprep.json` v3.0) reports
    topology.py                  # Channel topology model, validation, and transfer manifest builders
    detectors/
        __init__.py              # Exports all detectors; provides default_detectors()
        silence.py               # SilenceDetector
        clipping.py              # ClippingDetector
        dc_offset.py             # DCOffsetDetector
        stereo_compat.py         # StereoCompatDetector (whole-file + windowed correlation & mono folddown)
        stereo_spectral.py       # 1/3-octave STFT localized stereo-cancellation analyzer
        dual_mono.py             # DualMonoDetector
        one_sided_silence.py     # OneSidedSilenceDetector
        subsonic.py              # SubsonicDetector
        ultrasonic.py            # UltrasonicDetector (eligible at >= 50 kHz)
        tail_exceedance.py       # TailExceedanceDetector (depends on silence)
        format_consistency.py    # FormatConsistencyDetector (session-level)
        length_consistency.py    # LengthConsistencyDetector (session-level)
    processors/
        __init__.py              # Exports all processors; provides default_processors()
        peak_capped_rms.py       # PeakCappedRmsProcessor (Peak-Capped RMS, persisted id="bimodal_normalize")
    daw_processors/
        __init__.py              # Exports all 7 DAW processors; provides default_daw_processors()
        config_specs.py          # Shared ParamSpec definitions, fader-ceiling resolution & GUI runtime coercion
        audio_src.py / project_io.py # Shared polyphase SRC and unified atomic project staging/overwrite guards
        template_audit_cache.py  # Stat-keyed bounded LRU snapshot cache for offline DAW template audits/topology
        template_topology.py / daw_topology_extractors.py # Unified 7-DAW folder/bus/VCA export-fate topology engine
        protools.py / protools_blank.py # ProToolsDawProcessor — offline .ptxt templates & Blank Project mode
        protools_ptx.py          # Pro Tools routing, folder/VCA/Aux cleanup, and session update helpers
        protools_ptx_media.py    # Pro Tools session folder & BWF/UMID WAV staging (copy/SRC, validation, rollback)
        protools_ptx_offline.py  # Offline Pro Tools creation runner bridging plan, media stager, and writer
        protools_ptx_plan.py     # Declarative ProToolsCreationPlan builder (tracks, routing, colors, signal flow)
        protools_ptx_preview.py  # Offline .ptxt template folder/topology inspection & Signal Flow preview engine
        ptsl_connection.py / ptsl_helpers.py  # Live PTSL client/helpers used by the optional Pro Tools Utils window
        dawproject.py / dawproject_blank.py # DawProjectDawProcessor — .dawproject templates & Blank Project mode
        dawproject_vst3.py       # Pure-Python VST3 .vstpreset codec, donor selection & Slot 1 Trim XML helper
        dawproject_signal_flow.py # DAWproject XML->MixerSession adapter, audit, preview, bus patching & pruning
        cubase.py / cubase_audit.py / cubase_writer.py / cubase_signal_flow.py # Cubase / Nuendo .cpr processor
        logic.py / logic_audit.py / logic_colors.py / logic_writer.py / logic_signal_flow.py # Logic Pro .logicx processor
        reaper.py / reaper_audit.py / reaper_rpp.py / reaper_trim.py / reaper_signal_flow.py # REAPER .rpp processor
        studiopro.py / studiopro_audit.py / studiopro_writer.py / studiopro_signal_flow.py # Fender Studio Pro .song processor
        ardour.py / ardour_audit.py / ardour_xml.py / ardour_writer.py / ardour_signal_flow.py # Ardour .ardour processor
        export_readback.py       # Serialized DAW project export readback verification across all 7 DAW formats
    signal_flow/
        __init__.py              # DAW-agnostic signal-flow DAG, staging-math & Trim-codec exports
        models.py                # HostGainLimits, MixerSession/Track/Insert/Send, TrimPluginInfo, SignalFlowGraph
        trim_codecs.py / trim_policy.py # Format-agnostic TrackControl & Protility trim codecs & unified Slot 1 policy
        math.py                  # Pan law, float64 buffer normalization/measurement, bus gain math & staging solver helpers
        analysis.py              # Balance validation, pre-fader send caveats, path tracing & semantic-tier DAG layout
        solver.py                # DAW-agnostic DAG reconstruction, float64 summing & multi-stage bus staging
        dag_placement.py         # Active subgraph cut decomposition, single-pass DAG fader placement, post-fader headroom & rail fallback
        v13_runner.py            # Single-pass solver bridge, outlier classification & Taper Health aggregation
        cache.py                 # Thread-safe bounded solver-input LRU cache for SignalFlowGraph (v14.0)
        streaming.py             # Bounded-memory block-streamed DAG analyzer, stateful BS.1770 true-peak & RMS meters
        dry_null.py              # Strict phase-sensitive groups, Dry Null residual verifier & stem-print checks
    ptx/
        __init__.py              # Compatibility facade re-exporting ptxlib plus SessionPrep Signal Flow adapters
        signal_flow.py / signal_flow_analysis.py          # Pro Tools adapter over sessionpreplib.signal_flow
                                                          # (core .ptx/.ptxt codec, parser, editor, patcher, writer,
                                                          #  AAX/TFX/trim helpers & routing graph exports live in ptxlib)

sessionprepgui/                  # GUI package (PySide6)
    __init__.py                  # Exports main()
    log.py / log_viewer.py       # Debug logging wrapper & in-app Log Viewer window
    res/                         # Application icons (SVG, PNG, ICO)
    settings.py                  # Persistent config (load/save/validate, OS paths)
    theme.py                     # Colors, FILE_COLOR_* constants, split dark app style + stylesheet
    helpers.py                   # esc(), track_analysis_label() (severity counts), fmt_time(), severity maps
    widgets.py                   # BatchEditTableWidget, BatchComboBox, BatchToolButton, TableCellDoubleSpinBox, ColorGridPanel
    searchable_combo.py          # SearchableBatchComboBox — viewport-aware live-filtered Phase 2 Group dropdown
    help_window.py               # DetachedHelpWindow & HelpWindowStore — persistent detachable floating Help windows
    controls.py / change_marker.py / icons.py / status_prompt.py / window_geometry.py
                                 # Shared primary actions, change dots, packaged SVGs, startup geometry
    state.py                     # WorkspaceState — shared cross-phase session, config, topology, DAW & peak state
    shell.py                     # MainWindowShell Protocol — narrow shell surface for controllers
    progress.py                  # ProgressCoordinator — per-phase ProgressPanel widgets & active ownership
    mainwindow.py                # SessionPrepWindow (QMainWindow) + main() — thin composition shell (zero mixins)
    analysis/
        config_controller.py     # SessionConfigController — Phase 2 Config tab, overrides, presets, impact routing
        analysis_controller.py   # AnalysisPrepareController — Phase 1/2 analysis, repair planning, Prepare, gain recovery
        persistence_controller.py # SessionPersistenceController — open/save/save-as/load .spsession, clear, peak cache builds
        session_load_worker.py   # Background .spsession I/O + peak hydration worker for responsive session loading
        worker.py                # QThread workers (Phase1/2 analysis, repair plan, Prepare, Topology Apply, DAW workers)
    batch/
        controller.py            # BatchQueueController — owns BatchManager, BatchQueueDock, .spbatch I/O & close deferral
        manager.py               # BatchManager — queued Session Assembly execution and session rehydration
        panel.py                 # BatchQueueDock & BatchItem — batch queue dock UI and data model
    daw/
        page.py                  # SessionAssemblyPage — Phase 3 Session Assembly widgets (Routing & Folders, Signal Flow, Strip Silence)
        controller.py            # SessionAssemblyController — DAW selection, fetch, assembly, folder tree, assignments
        banners.py / capabilities.py # Inline Phase 3 status/recovery banners & DAW capability/staleness fingerprinting
        folder_tree_presenter.py # Unified 7-DAW Routing & Folders + collapsible Downstream Buses & Auxes presenter
        template_audit_controller.py # Async offline template audit & topology pre-warming controller
        signal_flow_panel.py     # SignalFlowPanel & BusFaderSpinBox — [Table | Graph] toggle, Cut/Outlier columns, balance pill & overrides
        signal_flow_leaf.py      # Shared TIER 0 leaf metadata, cut badges & post-fader headroom accounting text helpers
        signal_flow_node_popover.py # Debounced 400 ms hover explanation popover across all Signal Flow node roles
        signal_flow_graph_view.py # SignalFlowGraphView — auto-routed QGraphicsView DAG renderer with Cut legend & path tracing
        signal_flow_controller.py # SignalFlowController & SignalFlowWorker — async offline preview & debounced overrides
        strip_bar.py / strip_controller.py / strip_multi.py / gap_mode_selector.py
                                 # Phase 3 Strip Silence controls, live preview, multi-track overlays & 3-way gap playback toggle
    daw_tools/
        protools/                # Pro Tools Utils window (live PTSL connection, Color Picker, Track Heights presets)
    detail/
        controller.py            # TrackDetailController — file detail view, waveform display, overlays, playback
        browser.py / help_panel.py / file_review.py / multi_waveform.py
                                 # ReportBrowser, detachable FileReportPane Help, File review & multi-track waveform helpers
        repair_editor.py / repair_options.py / repair_preview.py / verification.py
                                 # Track repairs editor, Original/Corrected audition & verification state
        playback.py              # PlaybackController (sounddevice lifecycle + signals)
        report.py / report_cards.py / report_normalization.py / report_triage.py / report_style.py / triage_widgets.py
                                 # HTML report rendering, Finding Cards, collapsible Peak-Capped RMS card & 3+1 triage UI
    prefs/
        __init__.py              # Exports PreferencesDialog, PathPicker, PathPickerMode, build_config_pages
        param_form.py / preset_panel.py / templates_table.py / groups_table_layout.py
                                 # Portable ParamSpec widget factory, NamedPresetPanel CRUD & unified DAW/Group tables
        section_card.py / help_dock.py / help_controller.py / signal_chain_preview.py / lazy_pages.py
                                 # Semantic cards, detachable ?/F1 Help dock, live filter, 7-DAW Signal Chain Preview & lazy pages
        config_pages.py / protools_prefs.py / reaper_prefs.py / logic_prefs.py / studiopro_prefs.py / cubase_prefs.py / ardour_prefs.py
                                 # 5-root Preset pages, per-DAW template/wiring builders & AAX trim availability gating
        page_general.py / page_colors.py / page_groups.py # Global General, Colors & Groups pages
        dialog.py / param_widgets.py                      # PreferencesDialog orchestrator & re-export shim
    topology/
        page.py / controller.py / dialogs.py              # Phase 1 Track Layout widgets, controller & dialogs
        input_tree.py / output_tree.py / operations.py    # Drag-and-drop source/output channel trees & mutations
    session/
        io.py                    # Session save/load (.spsession JSON, v14) — serialises analysis, recall baselines & DAW state
    tracks/
        group_utils.py           # Pure stateless helpers for group colors, row tinting, normalization & lookup maps
        phase2_page.py           # Phase2Page — Phase 2 toolbar, track table, detail tabs, review & waveform container
        table_controller.py / table_layout.py / table_widgets.py
                                 # Phase 2 & Phase 3 track tables, cell widgets, sorting & Alt+Shift batch edits
        groups_tab.py / groups_controller.py              # Phase 2 Groups tab, auto-group, linked gains & preset sync
    waveform/
        __init__.py              # Re-exports WaveformWidget, WaveformLoadWorker, SPECTROGRAM_COLORMAPS
        compute.py / constants.py / peakcache.py # Colormaps, spectral workers & binary SPK1 .peaks mipmap cache
        renderer.py / spectrogram.py / overlay.py / loop_state.py / loop_overlay.py / mix_band_strip.py
                                 # Waveform, spectrogram, Cycle/Locator loop, Mix-Band Gutter/strip & detector overlays
        panel.py / widget.py / detach.py / source_selector.py
                                 # Composite WaveformPanel, detachable floating window & Original/Corrected selector

sessionprep.py                   # Thin CLI: argparse + lazy Rich/sessionpreplib loading
sessionprep-gui.py               # Thin GUI entry point (delegates to sessionprepgui)
```

---

## 4. Core Models

All data models live in `sessionpreplib/models.py`.

### 4.1 Severity

```python
class Severity(Enum):
    CLEAN     = "clean"
    INFO      = "info"
    ATTENTION = "attention"
    PROBLEM   = "problem"
```

Maps 1:1 to the diagnostic categories (CLEAN / INFORMATION / ATTENTION /
PROBLEMS).

### 4.2 IssueLocation

Represents a detected issue at a specific position or region in the waveform.
Used by the GUI to render issue overlays and tooltips on the waveform widget.

```python
@dataclass
class IssueLocation:
    sample_start: int            # Start sample position (inclusive)
    sample_end: int | None       # End sample position (inclusive), None for point issues
    channel: int | None          # Channel index (0=L, 1=R, …), None = all channels
    severity: Severity
    label: str                   # Machine-readable tag, e.g. "clipping"
    description: str             # Human-readable text for tooltips / overlays
    freq_min_hz: float | None = None  # Optional frequency lower bound (Hz)
    freq_max_hz: float | None = None  # Optional frequency upper bound (Hz)
```

When `freq_min_hz` and `freq_max_hz` are set, the GUI renders frequency-bounded
rectangles in spectrogram mode (mapped via mel scale).  Without frequency bounds
the overlay spans the full frequency range.

### 4.3 DetectorResult

Universal output of every detector. Serves three audiences:

- Machine readers (processors, JSON export) read `data`.
- Human readers (CLI, GUI, text report) read `summary`, `detail_lines`,
  `hint`.
- Categorization logic (diagnostic summary) reads `severity`.
- GUI waveform reads `issues` for visual overlays.

```python
@dataclass
class DetectorResult:
    detector_id: str
    severity: Severity
    summary: str
    data: dict[str, Any]
    detail_lines: list[str] = field(default_factory=list)
    hint: str | None = None
    error: str | None = None
    issues: list[IssueLocation] = field(default_factory=list)
    applicable: bool = True
```

Each detector documents its `data` keys. Processors that depend on a detector
reference these keys explicitly. See [Section 6](#6-detectors) for per-detector
`data` schemas.

Detectors populate `issues` with `IssueLocation` objects to mark specific
positions or regions in the waveform. Per-channel issues (e.g., clipping on
channel 0) set `channel` to the channel index; whole-file issues (e.g., DC
offset) set `channel` to `None`.

### 4.4 ParamSpec

Declarative specification for a configuration parameter.  Lives in
`config.py`.  Used by detectors, processors, and the shared analysis /
session sections to describe their parameters.

```python
@dataclass(frozen=True)
class ParamSpec:
    key: str                         # config key name
    type: type | tuple               # expected Python type(s)
    default: Any
    label: str                       # short UI label
    description: str = ""            # tooltip / help text
    min: float | int | None = None   # inclusive lower bound
    max: float | int | None = None   # inclusive upper bound
    min_exclusive: bool = False
    max_exclusive: bool = False
    choices: list | None = None      # allowed string values
    item_type: type | None = None    # element type for list fields
    nullable: bool = False           # True if None is valid
    presentation_only: bool = False  # True → changing this key never requires re-analysis
    widget_hint: str | None = None   # rendering hint for the GUI widget factory (never read by the library)
    choice_labels: dict[str, str] | None = None  # optional display labels for choice keys
    group: str | None = None         # semantic Preferences / Session Config card group
    help: ParamHelp | None = None    # structured Setting Help dock metadata
```

`presentation_only` marks keys whose changes never affect analysis results (e.g.
`report_as`), allowing the GUI to skip re-analysis on save.

`widget_hint` is an *optional* rendering hint consumed exclusively by
`sessionprepgui/prefs/param_form.py`'s `_build_widget()`.  The library itself
never reads it.  Supported values:

| Value                  | Widget produced                                             |
|------------------------|-------------------------------------------------------------|
| `"path_picker_folder"` | `PathPicker(mode=FOLDER)` — line edit + Browse dir dialog   |
| `"path_picker_file"`   | `PathPicker(mode=OPEN_FILE)` — line edit + Open file dialog |
| `"path_picker_save"`   | `PathPicker(mode=SAVE_FILE)` — line edit + Save file dialog |
| `"slider"`             | Paired slider + numeric spinbox (used for Strip Silence)    |
| `None` (default)       | Standard widget derived from `type` and `choices`           |

Every detector and processor exposes its parameters via a
`config_params()` classmethod that returns `list[ParamSpec]`.  Shared
analysis parameters and global processing defaults are in
`ANALYSIS_PARAMS` (in `config.py`).

### 4.5 ProcessorResult

```python
@dataclass
class ProcessorResult:
    processor_id: str
    gain_db: float
    classification: str
    method: str
    data: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    measurement_key: RmsMeasurementKey | None = None
```

### 4.6 DawCommand / DawCommandResult

Plain data objects representing DAW operations and their outcomes.
`DawCommand` is created by a `DawProcessor`, executed by the same processor
via internal dispatch (plain command payloads executed by the owning processor).

```python
@dataclass
class DawCommand:
    """A single operation to perform against a DAW.

    Plain data object — the DawProcessor that created it is responsible
    for execution.  undo_params captures the state needed to reverse
    the operation (e.g. the previous fader value).
    """
    command_type: str                            # e.g. "set_clip_gain", "set_fader", "set_color"
    target: str                                  # e.g. track name, folder path
    params: dict[str, Any] = field(default_factory=dict)
    source: str = ""                             # processor id that produced this
    undo_params: dict[str, Any] | None = None    # for future rollback

@dataclass
class DawCommandResult:
    """Outcome of executing a single DawCommand."""
    command: DawCommand
    success: bool
    error: str | None = None
    timestamp: datetime = field(default_factory=datetime.now)
```

### 4.7 TrackContext

Per-file state object. Created once per track, passed through all phases.

```python
@dataclass
class TrackContext:
    filename: str
    filepath: str
    audio_data: np.ndarray | None
    samplerate: int
    channels: int
    total_samples: int
    bitdepth: str
    subtype: str
    duration_sec: float
    status: str = "OK"
    detector_results: dict[str, DetectorResult] = field(default_factory=dict)
    processor_results: dict[str, ProcessorResult] = field(default_factory=dict)
    group: str | None = None
    classification_override: str | None = None
    rms_anchor_override: str | None = None
    chunk_ids: list[str] = field(default_factory=list)
    _cache: dict[str, Any] = field(default_factory=dict, repr=False)
    # File-based processing & repair state
    processed_filepath: str | None = None
    applied_processors: list[str] = field(default_factory=list)
    processor_skip: set[str] = field(default_factory=set)
    repair_overrides: dict[str, bool | float] = field(default_factory=dict)
    repair_recipe: RepairRecipe = field(default_factory=RepairRecipe)
    repair_measurements: dict[str, Any] = field(default_factory=dict)
    manual_gain_db: float | None = None
    prepared_fader_db: float | None = None
    corrected_analysis: CorrectedAnalysis | None = None
    # Plus file signature, revision, and sample-digest tracking fields
```

- `filename` — when recursive folder scanning is active, stores a
  forward-slash–separated relative path (e.g. `"drums/01_Kick.wav"`)
  instead of a bare filename. This relative key propagates through topology
  entries, transfer manifest, and all UI tables. `filepath` always remains
  the absolute path on disk.
- `processed_filepath` — absolute path to the processed output file (set by
  `Pipeline.prepare()`), or `None` if not yet prepared.
- `applied_processors` — list of processor IDs that were applied during the
  last `prepare()` run.
- `processor_skip` — set of processor IDs to skip for this track. Populated
  in two ways: (1) automatically at the end of `plan()` for any processor
  where `default=False`; (2) manually when the user toggles a processor in the
  Processing column. "Default" in the UI means the current selection matches
  each processor's configured `default` value (not necessarily "all active").

### 4.8 SessionContext

```python
@dataclass
class SessionContext:
    tracks: list[TrackContext]
    config: dict[str, Any]
    groups: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    detectors: list = field(default_factory=list)
    processors: list = field(default_factory=list)
    daw_state: dict[str, Any] = field(default_factory=dict)
    daw_command_log: list[DawCommandResult] = field(default_factory=list)
    prepare_state: str = "none"
    topology: Any = None  # TopologyMapping | None
    output_tracks: list[TrackContext] = field(default_factory=list)
    transfer_manifest: list[TransferEntry] = field(default_factory=list)
    base_transfer_manifest: list[TransferEntry] = field(default_factory=list)
    project_name: str = ""
    session_detector_results: dict[str, list[DetectorResult]] = field(default_factory=dict)
    format_consensus: FormatConsensus = field(default_factory=FormatConsensus)
    gain_staging: dict[str, GainStagingSummary] = field(default_factory=dict)
    execution_receipts: ExecutionReceipts = field(default_factory=ExecutionReceipts)
```

- `daw_state` — namespaced per DAW processor id. Each processor stores fetched
  data and last-transfer snapshots here (e.g.
  `session.daw_state["protools"]["folders"]`).
- `daw_command_log` — flat, append-only list of all executed DAW commands across
  all transfer/sync/execute_commands calls.
- `prepare_state` — tracks the state of the file-based Prepare step. Values:
  `"none"` (never prepared), `"ready"` (prepared and up-to-date), `"stale"`
  (prepared but invalidated by changes to gain, classification, RMS anchor,
  processor selection, or re-analysis).
- `topology` — the channel topology mapping (`TopologyMapping`), or `None` if
  not yet configured. Defines how input tracks are routed to output files.
- `output_tracks` — `TrackContext` objects for the topology-resolved output
  files (populated after Phase 1 Apply).
- `transfer_manifest` — list of `TransferEntry` objects representing logical
  DAW tracks. Multiple entries can reference the same output file (for
  duplication scenarios). Rebuilt from the topology on Apply.

### 4.9 TransferEntry

Represents a logical DAW track in the transfer manifest. Multiple entries can
reference the same output file, enabling N:1 mapping from DAW tracks to
physical output files (e.g. guitar doubling with the same clip on multiple
tracks).

```python
@dataclass
class TransferEntry:
    entry_id: str              # unique identifier (output_filename for originals, filename:uuid for duplicates)
    output_filename: str       # references a TopologyEntry.output_filename
    daw_track_name: str        # name shown in DAW (defaults to output filename)
    group: str | None = None   # group for DAW folder assignment (inherits from source)
```

- `entry_id` — primary key for assignments and drag-drop. For original entries
  it equals `output_filename`; for user-created duplicates it is
  `output_filename:hex8`.
- `daw_track_name` — the name used for track creation in the DAW. Always
  the basename stem (e.g. `"01_Kick"` even when `output_filename` is
  `"drums/01_Kick.wav"`). Editable inline in the Phase 3 setup table
  (Track Name column). On duplication, the original is renamed to
  `stem-[1]` and the new entry gets `stem-[2]`; subsequent duplications
  increment the suffix.
- Both DAW processors (`protools.py`, `dawproject.py`) use
  `entry.daw_track_name` (stem, without extension) as the track name.

### 4.10 SessionResult / SessionJob / JobStatus

Used by the queue layer.

```python
@dataclass
class SessionResult:
    session: SessionContext
    daw_commands: list[DawCommand] = field(default_factory=list)
    diagnostic_summary: dict[str, Any] = field(default_factory=dict)

class JobStatus(Enum):
    PENDING / RUNNING / COMPLETED / FAILED / CANCELLED

@dataclass
class SessionJob:
    job_id: str
    source_dir: str
    config: dict[str, Any]
    status: JobStatus = JobStatus.PENDING
    priority: int = 0
    result: SessionResult | None = None
    error: str | None = None
    created_at: datetime = field(default_factory=datetime.now)
    completed_at: datetime | None = None
```

---

## 5. Audio Utilities

### 5.1 `sessionpreplib/audio.py`

Contains audio I/O, cached DSP helpers, and stateless DSP functions.

Cached helpers (store results on `TrackContext._cache`):

- `get_peak(track) -> float` — peak linear amplitude
- `get_peak_db(track) -> float`
- `is_silent(track) -> bool` — peak == 0
- `get_rms_window_means(track, window_ms, stereo_mode) -> ndarray`
- `get_window_samples(track, window_ms) -> int`
- `get_gated_rms_data(track, window_ms, stereo_mode, gate_relative_db) -> dict`
  Returns `{"active_means", "active_mask", "all_means", "max_mean", "rms_max_db"}`
- `stereo_layout_levels(track)` measures every stereo frame in bounded blocks and caches three scalars (peak absolute L/R difference, left DC-removed RMS, right DC-removed RMS). Phase 1 uses these readings for channel extraction.
- `get_stereo_channels_subsampled(track)` and `get_stereo_channels_dc_removed(track)` return sampled L/R arrays and their stride for approximate analysis.
- `get_stereo_rms(track)` returns the two sampled linear RMS readings followed by their dB values. Each stereo helper returns `None` for inapplicable input.

Stateless DSP functions:

- `detect_clipping_ranges(data, threshold_count, max_ranges, *, subtype=None)` returns a count and inclusive `(start, end, channel)` ranges. Pass the encoding of the measured signal to recognize the positive 8-bit PCM rail.
- `subsonic_stft_analysis` returns a whole-record AC band ratio in dB and optional local Hann-window readings for one channel. The global DFT uses the original sample count. For long, narrow-band transforms on awkward lengths, block transforms accumulate complex values on that same frequency grid. The detector requests local readings only for flagged channels.
- `windowed_stereo_correlation` measures whole-file Pearson correlation and mono fold-down loss over every real sample. Optional local windows are separately centered and gated. Correlation is unavailable when either channel has no AC energy. Infinite loss denotes complete AC cancellation.
- `linear_to_db(linear) -> float`
- `db_to_linear(db) -> float`
- `format_duration(samples, samplerate) -> str`

File discovery:

- `discover_track(filepath) -> TrackContext` — reads audio file metadata (channels, samplerate, bitdepth, duration) without loading audio data. Sets `filename = os.path.basename(filepath)` — callers override with relative paths when recursive scanning is active.
- `discover_audio_files(root_dir, recursive=False, skip_folders=None) -> list[str]` — returns a sorted list of audio file paths relative to *root_dir*. When `recursive=False`, returns bare filenames (flat `os.listdir`). When `True`, walks subdirectories via `os.walk(followlinks=False)` and returns forward-slash–separated relative paths (e.g. `"drums/01_Kick.wav"`). Directories whose name appears in `skip_folders` are pruned (e.g. `{"sp_01_tracklayout", "sp_02_prepared", "sp_peaks"}`). Results sorted by `protools_sort_key`.

File I/O:

- `load_track(filepath) -> TrackContext` — reads WAV via soundfile, returns populated TrackContext. Sets `filename = os.path.basename(filepath)` — callers override with relative paths when recursive scanning is active.
- `write_track(track, output_path) -> None` — writes audio_data preserving original subtype

### 5.2 `sessionpreplib/utils.py`

- `protools_sort_key(filename) -> str` — sort key matching Pro Tools behavior
- `matches_keywords(filename, keywords) -> bool` — substring, glob, exact (`$` suffix) matching
- `parse_group_specs(group_args) -> list[dict]` — parses `Name:pattern1,pattern2` syntax (mandatory `Name:` prefix; raises `ValueError` on invalid input)
- `assign_groups(filenames, group_specs) -> (dict, list[str])` — first-match-wins assignment; returns `(filename→group_name, warnings)`

---

## 6. Detectors

### 6.1 Abstract Base Classes

Defined in `sessionpreplib/detector.py`.

```python
class TrackDetector(ABC):
    id: str
    name: str
    depends_on: list[str] = []

    def configure(self, config: dict[str, Any]) -> None: ...
    @abstractmethod
    def analyze(self, track: TrackContext) -> DetectorResult: ...
    def clean_message(self) -> str | None: ...

class SessionDetector(ABC):
    id: str
    name: str

    def configure(self, config: dict[str, Any]) -> None: ...
    @abstractmethod
    def analyze(self, session: SessionContext) -> list[DetectorResult]: ...
    def clean_message(self) -> str | None: ...
```

### 6.2 Dependency Declaration

Detectors declare `depends_on` — a list of detector IDs that must run first.
The pipeline topologically sorts track detectors by this field (Kahn's
algorithm). Validates at startup that all dependencies exist and there are no
cycles.

### 6.3 Detector Catalog

#### 6.3.1 SilenceDetector (`silence.py`)

- ID: `silence` | Depends on: (none)
- Data: `{"is_silent": bool, "topology_action": "drop"}`
- Issues: Whole-file `IssueLocation` (all channels) when track is silent
- Severity: `ATTENTION` if silent, `CLEAN` otherwise
- Clean message: `"No silent files detected"`

#### 6.3.2 ClippingDetector (`clipping.py`)

- ID: `clipping` | Depends on: `["silence"]`
- Config: `clip_consecutive`, `clip_report_max_ranges`
- Data: `{"is_clipped": bool, "runs": int, "ranges": list[tuple[int, int, int|None]], "float_over_0dbfs": bool, "float_over_runs": int, "float_over_ranges": list[tuple[int, int, int|None]], "float_over_peak_db": float, "affected_channels": list[int]}` — each range is `(start, end, channel)`
- Issues: Per-channel `IssueLocation` for each flat-topped clipping range (or unclipped float `> 0 dBFS` excursion when `is_clipped` is `False`)
- Severity: `PROBLEM` if flat-topped digital clipping is detected, `INFO` if only unclipped float peaks above `0 dBFS` are detected, `CLEAN` otherwise
- Hint: `"request reprint / check limiting"` (for `PROBLEM`), or `"Unclipped float headroom — recovered losslessly by negative Clip Gain / Peak-Capped RMS"` (for `INFO`)

#### 6.3.3 DCOffsetDetector (`dc_offset.py`)

- ID: `dc_offset` | Depends on: `["silence"]`
- Config: `dc_offset_warn_db`
- Data: `{"dc_db": float, "dc_warn": bool}`
- Issues: Whole-file `IssueLocation` (all channels) when DC offset detected
- Severity: `ATTENTION` if exceeds threshold, `CLEAN` otherwise
- Hint: `"consider DC removal"`

#### 6.3.4 StereoCompatDetector (`stereo_compat.py`)

- ID: `stereo_compat` | Depends on: `["silence"]`
- Config: `corr_warn`, `mono_loss_warn_db`, `corr_windowed`, `corr_window_ms` (default 250 ms), `corr_max_regions`
- Data: `{"lr_corr": float | None, "mono_loss_db": float | None, "corr_warn": bool, "mono_warn": bool, "windowed_regions": list}`
- Severity: `ATTENTION` if windowed regions exceed threshold, `INFO` if whole-file only, `CLEAN` otherwise
- Windowed analysis: per-window Pearson correlation + mono folddown loss, merged into regions with `IssueLocation` overlays

#### 6.3.5 DualMonoDetector (`dual_mono.py`)

- ID: `dual_mono` | Depends on: `["silence"]`
- Config: `dual_mono_eps`
- Data: `{"dual_mono": bool, "topology_action": "extract_channel", "topology_channel": 0}`
- Severity: `INFO` if dual-mono, `CLEAN` otherwise

#### 6.3.6 OneSidedSilenceDetector (`one_sided_silence.py`)

- ID: `one_sided_silence` | Depends on: `["silence"]`
- Config: `one_sided_silence_db`
- Data: `{"one_sided_silence": bool, "one_sided_silence_side": str | None, "l_rms_db": float, "r_rms_db": float, "topology_action": "extract_channel", "topology_channel": int | None}`
- Issues: Per-channel `IssueLocation` spanning the entire file for the silent channel
- Severity: `ATTENTION` if detected, `CLEAN` otherwise
- Hint: `"check stereo export / channel routing"`

#### 6.3.7 SubsonicDetector (`subsonic.py`)

- ID: `subsonic` | Depends on: `["silence"]`
- Config: `subsonic_hz`, `subsonic_warn_ratio_db`, `subsonic_windowed` (default `True`), `subsonic_window_ms`, `subsonic_max_regions`
- Data: `{"subsonic_ratio_db": float, "subsonic_warn": bool, "per_channel": {ch: {"ratio_db", "warn"}}, "windowed_regions"?: list[dict]}`
- Per-channel analysis. Subtract the stationary channel mean. Sum positive DFT-bin energy through the inclusive cutoff and divide by total AC energy. The combined reading is the highest channel ratio. Whole-record RMS below the silence gate yields no measurable ratio.
- Windowed analysis. With `subsonic_windowed` enabled, local STFT windows on each flagged channel yield frequency-bounded `IssueLocation` regions with inclusive sample bounds. `subsonic_max_regions` caps the number displayed.
  1. Absolute subsonic power gate: Each window's absolute subsonic energy level is checked (`window_rms_db + ratio_db`). Windows where this is below −40 dBFS are suppressed — their subsonic content is too quiet to matter regardless of the ratio. Prevents amp hum/noise in quiet gaps from producing false positives.
  2. Threshold relaxation: The windowed threshold is relaxed by 6 dB below the configured threshold. Short windows have less frequency resolution, so borderline subsonic content that triggers the whole-file check may not reach the same threshold per-window.
  3. Active-signal fallback. If no windows qualify on a flagged channel, mark windows within 20 dB of its loudest AC window. These locations carry an activity description with no measured local band ratio.
  4. Whole-file fallback. A finding without local regions receives a whole-file location.
- Issues: Per-region `IssueLocation` (with frequency bounds) in windowed mode; falls back to active-signal regions or whole-file span
- Severity: `INFO` if a channel meets the threshold, `CLEAN` otherwise.
- Hint: `"consider HPF ~{cutoff_hz} Hz"`

#### 6.3.8 UltrasonicDetector (`ultrasonic.py`)

- ID: `ultrasonic` | Depends on: (none)
- Eligibility: Sources with sample rate `>= 50 kHz` (returns `applicable=False` below 50 kHz)
- Data: `{"eligible": bool, "regions": list[tuple[int, int, int]], ...}`
- Algorithm: Evaluates each channel separately from `24.1 kHz` to Nyquist using 100 ms windows with 50% overlap; five consecutive windows must exceed both `-60 dBFS` RMS and `-35 dB` relative to program energy.
- Issues: Frequency-bounded per-channel `IssueLocation` regions (`24.1 kHz` to Nyquist)
- Severity: `INFO` if regions found, `CLEAN` otherwise
- Hint: `"review ultrasonic filtering"`

#### 6.3.9 TailExceedanceDetector (`tail_exceedance.py`)

- ID: `tail_exceedance` | Depends on: `["silence"]` (no separate audio classifier; `AudioClassifierDetector` was retired in the Peak-Capped RMS rework)
- Config: `window`, `stereo_mode`, `rms_anchor`, `rms_percentile`, `gate_relative_db`, `tail_min_exceed_db`, `tail_max_regions`, `tail_hop_ms`
- Data: `{"tail_regions": list[dict], "tail_summary": {"regions", "total_duration_sec", "max_exceed_db", "anchor_db", "anchor_label"}, "rms_anchor_label": str}`
- Algorithm: Uses `resolve_rms_anchor()` over cancellation-free `block_window_sums()` windows and peak-preserving max-pooling (`np.maximum.reduceat`) per hop with boundary-hop refinement so mid-hop bursts are never missed. `is_relevant()` checks `bimodal_normalize` `rms_anchor_active` and `processor_skip`.
- Issues: Per-region `IssueLocation` (all channels) for each exceedance region
- Severity: `ATTENTION` if regions found, `CLEAN` otherwise

#### 6.3.10 FormatConsistencyDetector (`format_consistency.py`)

- Type: SessionDetector | ID: `format_consistency`
- Data (per mismatch): `{"filename", "expected_sr", "expected_bd", "actual_sr", "actual_bd", "mismatch_reasons"}`
- Stores dominant format consensus on `session.format_consensus` (`most_common_sr`, `most_common_bd`).
- Severity: `PROBLEM` per mismatched file

#### 6.3.11 LengthConsistencyDetector (`length_consistency.py`)

- Type: SessionDetector | ID: `length_consistency`
- Data (per mismatch): `{"filename", "expected_samples", "expected_duration_fmt", "actual_samples", "actual_duration_fmt"}`
- Stores dominant length consensus on `session.format_consensus` (`most_common_len`, `most_common_len_fmt`).
- Severity: `INFO` per mismatched file

### 6.4 Registration

```python
def default_detectors() -> list[TrackDetector | SessionDetector]:
    return [
        SilenceDetector(), ClippingDetector(), DCOffsetDetector(),
        StereoCompatDetector(), DualMonoDetector(),
        OneSidedSilenceDetector(), SubsonicDetector(), UltrasonicDetector(),
        TailExceedanceDetector(), FormatConsistencyDetector(), LengthConsistencyDetector(),
    ]
```

---

## 7. Audio Processors

Whole-track repairs form a pre-normalization stage. `repair_plan.plan_repairs` combines numeric evidence with preset defaults and sparse per-track choices. The immutable `RepairRecipe` and `repairs.render_corrected` are shared by planning, print and audition. `RepairVerification` pairs the original results with enabled signal-detector measurements on the corrected samples. Normalization reuses the corrected peak and RMS measurements. Original evidence is reusable across repair choices when its source and detector settings match. File, repair review and the plots read the saved results. GUI workers validate source revisions and publish only to the track and repair request that initiated the work.

`audition.RepairAudition` holds the sample-aligned source and correction. `monitor.MonitorPlayback` applies their common pad, channel routing and 10 ms fades using buffers allocated before the device opens. Device callbacks advance their own cursor. The GUI requests source changes and releases, and closes or reopens the device after the release drains. The same monitor handles direct file playback.

`spectrum.full_spectrogram` and `inspection_spectrogram` measure peak amplitude in overlapping windows. Full uses a mel display grid. Low and High expose the native frequency labels for the inspection window. Both sources share the same axes and reference. The widget retains measured peaks when more than one time or frequency cell maps to a display pixel.

`Pipeline.prepare` validates routed output samples and replaces each file atomically. The prepared track records its actual fader offset, routed source path and file signatures. DAW adapters resolve the media and fader together through `resolve_transfer_audio`. CLI text and JSON reports derive delivered gain from the current execution's successful write receipts.

Track Layout stages the complete set of files before publishing them. Its directory receipt identifies the last published file contents across project opens. Apply checks existing targets and coordinates publication with a directory lock. The next analysis uses the committed layout's filenames. Prepare publishes per output and marks an interrupted or partial batch stale. Ordinary cleanup requires a matching revision before retiring a prior render.

### 7.1 Abstract Base Class

Defined in `sessionpreplib/processor.py`.

```python
PRIORITY_CLEANUP   = 0
PRIORITY_NORMALIZE = 100
PRIORITY_POST      = 200
PRIORITY_FINALIZE  = 900

class AudioProcessor(ABC):
    id: str
    name: str
    shorthand: str   # compact abbreviation for UI labels, e.g. "BN"
    priority: int

    def config_params(cls) -> list[ParamSpec]: ...   # base: {id}_enabled + {id}_default toggles
    def configure(self, config: dict[str, Any]) -> None: ...
    @property
    def enabled(self) -> bool: ...
    @property
    def default(self) -> bool: ...   # whether pre-selected when a folder opens
    @abstractmethod
    def process(self, track: TrackContext) -> ProcessorResult: ...
    @abstractmethod
    def apply(self, track: TrackContext, result: ProcessorResult) -> np.ndarray: ...
```

The base `config_params()` returns two `ParamSpec` entries:
- `{id}_enabled` (bool, default `True`) — whether the processor is available at
  all. Disabled processors are excluded from the pipeline entirely.
- `{id}_default` (bool, default `True`, `presentation_only=True`) — whether the
  processor is pre-selected for each track when a folder is opened. When `False`,
  the processor's ID is added to `track.processor_skip` automatically at the end
  of `plan()`, but users can still enable it per-track in the Processing column.

Subclasses extend via `super().config_params() + [...]`. The base `configure()`
reads `self._enabled` and `self._default` from the config. The Pipeline
configures all processors first, then filters to only enabled ones before
sorting by priority.

### 7.2 process() vs apply() Split

- `process()` — pure analysis, decides gain/classification/method. Runs in
  both dry-run and execute mode. GUI can call this to preview without modifying
  audio.
- `apply()` — performs the audio transformation. Only called in execute mode.

### 7.3 PeakCappedRmsProcessor (`peak_capped_rms.py` — Peak-Capped RMS)

- ID: `bimodal_normalize` (retained for backward compatibility) | Name: `"Peak-Capped RMS"` | Shorthand: `BN` | Priority: `PRIORITY_NORMALIZE` (100)
- Shared leaf helpers (`sessionpreplib/audio.py`): `block_window_sums()`, `resolve_rms_anchor()`, `find_governing_and_next_peak(exclusion_ms=100.0)`, `measure_true_peak_db()` (bounded-memory overlap-save `resample_poly`, `4× <= 48k`, `2× < 192k`, `1× >= 192k`), `compute_peak_capped_gain()`, `INACTIVE_NORMALIZATION_CLASSIFICATIONS`, `NOISE_FLOOR_PEAK_DB = -70.0`, `AES17_OFFSET = 10 * log10(2)`.
- Config: `target_rms` (`-18.0`), `target_peak` (`-6.0`, validated `target_rms <= target_peak`), `max_gain_db` (`24.0`, `0..36`), `force_peak` (regex string).
- Logic:
  - `Silent` / `Skip` / `Noise Floor` (`peak <= -70.0 dBFS`) → `0.0 dB` bit-exact passthrough
  - `Auto` → `min(target_rms - rms_anchor, target_peak - peak, max_gain_db)` (`1e-9` tie-break to `Peak`)
  - `Peak` (override or `force_peak` match) → `min(target_peak - peak, max_gain_db)`
  - `RMS` (override) → `min(target_rms - rms_anchor, max_gain_db)` with lazy `dBTP` warnings above `-5.5 dBFS`
- Verification: `RepairVerification` evidence schema version `9` (`dbfs_convention` marked `presentation_only=True`); headless DSP matrix M1–M13 in `tests/unit/test_peak_capped_rms_dsp.py` and GUI/CLI/v7→v8 migration tests in `tests/unit/test_peak_capped_rms_gui.py`.

### 7.4 Group Levelling

After individual plans finish, `sessionpreplib.gain_staging.apply_group_gains()`
assigns the minimum eligible individual gain to each member of a linked group.
Library planning and desktop group edits both call it. The individual gains
remain available when a member leaves the group or the group is unlinked.

### 7.5 Fader Offsets & DAW-Aware Rebalancing

In `Preserve Mix` mode, `apply_group_gains()` computes balanced inverse fader
offsets in `ProcessorResult.data["fader_offset"]` (while `Unity` and `Off` leave
all faders at `0.0 dB`). Bypassed, failed, noise-floor, and silent results are
excluded from group minima, headroom balancing, and anchor selection.

- **DAW-Aware Ride-Room Profiles & Huber-Derived Centering (`fader_taper.py`):**
  `fader_headroom_mode` (`auto_balanced` default, `auto_extra_room`,
  `auto_max_res`, `custom` using `fader_headroom_db`) adapts the bulk fader
  target to `_fader_ceiling_db` (`+6`, `+10`, or `+12 dB`). Eligible logical
  gain units (1 per linked group or ungrouped track) are centered bidirectionally
  around `0 dB` via a 4-segment asymmetric C¹ Huber-derived loss.
- **Outlier Handling & Bounded Peak Relaxation:** `fader_rebalance_mode`
  (`p95` default, `p90`, `p100`) and per-track/bus outlier overrides allow
  extreme hot units to sit in an upper outlier cushion (`fader_outlier_headroom_db`)
  and, when `fader_rebalance_outlier_relax` is enabled on non-destructive DAW
  staging, ease pre-insert attenuation within strict peak/true-peak/RMS guardrails.
- **Post-Fader Headroom Shift:** When `fader_post_headroom_enabled` is enabled
  (default `True`), active non-terminal cuts (including outliers) are capped so
  no active post-fader sample peak exceeds `fader_post_max_peak_db` (`-1.0 dBFS`
  default), preserving Pre-Fader Targets and `0.00 dB` dry relative balance while
  downstream bus pre-insert trims absorb upstream cut shifts (with graceful
  per-cut rail-conflict fallback and disclosure when a downstream trim rail or
  fader floor binds).
- **Single-Pass Multi-Cut Placement (`dag_placement.py`, `fader_grid.py`):**
  Phase 3 extends this solver across the active template routing DAG, snapping
  controls onto exact per-DAW `HostControlGrid` steps while preserving `0.00 dB`
  dry balance. A named `anchor` track bypasses percentile rebalance, post-fader
  headroom shifting, and relaxation to pin its first matching track at `0.0 dB`.
  Applied shifts and Taper Health summaries are recorded on
  `session.gain_staging` and logged at `SP_LOG_LEVEL=DEBUG`.

### 7.6 Registration

```python
def default_processors() -> list[AudioProcessor]:
    return [PeakCappedRmsProcessor()]
```

---

## 8. DAW Processors

### 8.1 Overview

Defined in `sessionpreplib/daw_processor.py`. DAW processors handle offline
session creation, template auditing, topology extraction, and Signal Flow
preview for external DAWs. Each concrete subclass handles one DAW format across
all seven supported targets: `ProToolsDawProcessor` (`.ptx`/`.ptxt`),
`DawProjectDawProcessor` (`.dawproject`), `ReaperDawProcessor` (`.rpp`),
`LogicDawProcessor` (`.logicx`), `StudioProDawProcessor` (`.song`),
`CubaseDawProcessor` (`.cpr`), and `ArdourDawProcessor` (`.ardour`/`.template`).

Key design decisions:

- One processor per DAW — a single processor encapsulates template auditing
  (cached via `template_audit_cache.py`), topology extraction
  (`template_topology.py`), gain staging, routing, VCA linking, Strip Silence,
  unused-branch cleanup, and atomic project publishing (`project_io.py`).
- One active at a time — selected via the Phase 3 GUI toolbar dropdown (each
  DAW supports user Mix Templates plus a built-in Blank Project mode).
- Outside the Pipeline — the GUI orchestrates DAW operations directly with
  weighted `StageProgress` reporting; `Pipeline` stays focused on audio
  analysis, planning, and preparation.
- Command model — `DawCommand` is a plain dataclass carrying structured
  parameters, and the owning `DawProcessor` dispatches execution and logs
  `DawCommandResult` entries.

### 8.2 Abstract Base Class

```python
class DawProcessor(ABC):
    id: str
    name: str

    def config_params(cls) -> list[ParamSpec]: ...   # base: enabled toggle
    def configure(self, config) -> None: ...
    @property
    def enabled(self) -> bool: ...

    # Lifecycle
    def check_connectivity(self) -> tuple[bool, str]: ...
    def fetch(self, session) -> SessionContext: ...
    def transfer(self, session) -> list[DawCommandResult]: ...
    def sync(self, session) -> list[DawCommandResult]: ...

    # Ad-hoc commands
    def execute_commands(self, session, commands) -> list[DawCommandResult]: ...
```

### 8.3 Lifecycle

Called by the GUI, not by the Pipeline:

1. `configure(config)` — read `ParamSpec` values (including `enabled`)
2. `check_connectivity()` — verify template/destination readiness and
   return `(ok, message)`.
3. `fetch(session)` — read template folder hierarchy into
   `session.daw_state[self.id]["folders"]` for Phase 3 track assignment.
4. `transfer(session)` — create the target DAW session/archive from the
   configured template, execute staging and cleanup steps, append results to
   `session.daw_command_log`, and record transfer output metadata.
5. `sync(session)` — incremental update hook (currently returns an empty
   list for offline file-based session creation).

### 8.4 Execution & Undo Model

```
transfer(session):
    commands = self._build_commands(session)    # list[DawCommand]
    results = []
    for cmd in commands:
        result = self._execute_command(cmd)     # processor-internal dispatch
        results.append(result)
        session.daw_command_log.append(result)
    return results
```

Each `DawCommand` also carries an `undo_params` field reserved for future
rollback support.

### 8.5 Configuration & Registration

Base class provides an `{id}_enabled` `ParamSpec` (bool, default `True`).
Subclasses extend via `super().config_params() + [...]`:

```json
{
    "daw_processors": {
        "protools": { "protools_enabled": true, ... },
        "dawproject": { "dawproject_enabled": true, ... }
    }
}
```

```python
def default_daw_processors() -> list[DawProcessor]:
    return [
        ProToolsDawProcessor(),
        DawProjectDawProcessor(),
        ReaperDawProcessor(),
        LogicDawProcessor(),
        StudioProDawProcessor(),
        CubaseDawProcessor(),
        ArdourDawProcessor(),
    ]
    # Per-template and Blank Project instances are created dynamically via create_instances().
```

### 8.6 ProToolsDawProcessor (`protools.py`)

Concrete `DawProcessor` for Avid Pro Tools mix templates (`.ptxt`/`.ptx`),
reading templates and writing complete Pro Tools sessions directly on disk.

- ID: `protools` (base); per-template instances via `create_instances()`
- Key modules: `protools_ptx_preview.py` (offline template inspection &
  Signal Flow preview), `protools_ptx_plan.py` (declarative creation plan),
  `protools_ptx_media.py` (BWF/UMID WAV staging, streaming copy/SRC, rollback),
  `protools_ptx_offline.py` (offline creation runner), `protools_ptx.py`
  (routing, cleanup, gain/group/VCA helpers), `ptxlib` (standalone `.ptx`
  reader/patcher/writer library), and `sessionpreplib/ptx/` (compatibility
  facade & Signal Flow adapter).
- Lifecycle:
  - `check_connectivity()`: Validates local template path and destination
    readiness offline.
  - `fetch(session)`: Reads the `.ptxt` template's folder tree and routing
    metadata directly from disk into `session.daw_state[processor.id]`.
  - `transfer(session)`: Stages audio into `<project_dir>/<session_name>/Audio Files/`
    and writes a new `.ptx` session with folder placement, automatic Routing
    Folder output routing, `No Input` clearing, CIE L\*a\*b\* perceptual color
    matching against the Pro Tools palette, native track views, two-level Clip
    Gain + Track Fader staging, recursive Signal Flow bus staging with Slot A
    Trim plugins (Avid Trim, DMG Audio TrackControl, Process.Audio Protility),
    non-destructive Strip Silence subclips + micro-fades, per-folder Mix/Edit
    groups with template VCA linking, and empty folder/VCA/orphaned Aux cleanup.

### 8.7 DawProjectDawProcessor (`dawproject.py`)

File-based `DawProcessor` that generates self-contained `.dawproject` ZIP
archives from an existing mix template.

- ID: `dawproject` (base); `dawproject_0`, `dawproject_1`, … (per-template instances)
- Config: `dawproject_templates` (list of `{name, template_path, fader_ceiling_db}`),
  `dawproject_enable_blank_project` (default `true`),
  `dawproject_track_gain_method` (`trim` default or `clip_gain`; Session Gain
  Staging governs `Preserve Mix` / `Unity` / `Off`), `dawproject_trim_plugin`
  (`auto`, `trackcontrol`, `protility`), `dawproject_apply_trim_gain` (default
  `true`), `dawproject_stage_bus_faders`, `dawproject_pan_law_db`,
  `dawproject_remove_unused_buses`, `dawproject_apply_track_colors`, and
  `dawproject_strip_*`.
- Key modules: `dawproject.py`, `dawproject_blank.py`, `dawproject_vst3.py`
  (VST3 `.vstpreset` codec and Slot 1 Trim XML helper), and
  `dawproject_signal_flow.py` (template audit, XML→`MixerSession` adapter,
  Signal Flow preview, bus patching, and empty folder/bus pruning).
- Lifecycle:
  - `check_connectivity()`: Validates the template archive and runs the offline
    template audit (XML integrity, Master channel, sample-rate checks, external
    references, VST3 trim donors, host caveats).
  - `fetch(session)`: Loads the template's folder hierarchy and routing graph
    into `session.daw_state`.
  - `transfer(session)`: Writes a new `.dawproject` archive atomically while
    preserving the template untouched, normalizing XML into DAWproject 1.0
    schema order, embedding audio, applying Slot 1 VST3 Trim (or optional Clip
    Gain lanes), inverse track/bus faders, recursive multi-stage bus staging,
    non-destructive nested Strip Silence subclips with micro-fades, and empty
    folder/bus pruning.

### 8.8 Additional Offline DAW Processors (`REAPER`, `Logic Pro`, `Fender Studio Pro`, `Cubase / Nuendo`, `Ardour`)

All five additional DAW processors implement the same `DawProcessor` lifecycle,
unified atomic overwrite/destination safety (`project_io.py`), shared polyphase
SRC (`audio_src.py`), stat-keyed audit/topology caching, `StageProgress`,
non-destructive Strip Silence, Blank Project synthesis, and single-pass Signal
Flow staging:

| Processor | Format & Blank Mode | Key Modules | Native Track Gain / Bus Trim |
|---|---|---|---|
| `ReaperDawProcessor` | `.rpp` + `Media/` (Blank `ISBUS` folders) | `reaper.py`, `reaper_audit.py`, `reaper_rpp.py`, `reaper_trim.py`, `reaper_signal_flow.py` | Item Gain (`VOLPAN`) / JSFX `utility/volume` (or VST3) |
| `LogicDawProcessor` | `.logicx` bundle + `Media/Audio Files/` (Blank Summing Stacks) | `logic.py`, `logic_audit.py`, `logic_colors.py`, `logic_writer.py`, `logic_signal_flow.py` | Region Gain (`0.1 dB` steps) / Apple `Utility → Gain` |
| `StudioProDawProcessor` | `.song` + `Media/` (zero-donor Blank Bus Folders via `songlib`) | `studiopro.py`, `studiopro_audit.py`, `studiopro_writer.py`, `studiopro_signal_flow.py` | Clip Gain (`volumeCurve`) / `InputFX` Input Trim or `Mixtool` |
| `CubaseDawProcessor` | `.cpr` + `Audio/` (zero-donor Blank Folder+Group via `cprlib`) | `cubase.py`, `cubase_audit.py`, `cubase_writer.py`, `cubase_signal_flow.py` | Event Volume Clip Gain / Channel Strip Pre-Gain (`±48 dB`) |
| `ArdourDawProcessor` | `.ardour`/`.template` + `interchange/` (zero-donor Blank XML) | `ardour.py`, `ardour_audit.py`, `ardour_xml.py`, `ardour_writer.py`, `ardour_signal_flow.py` | Region Gain / Built-in Input Trim (`±20 dB`) |

Config refresh: Both transfer and Prepare paths in the GUI refresh
`session.config` from the live session config widgets before starting the
worker so post-analysis edits take effect immediately.

---

## 9. Pipeline

### 9.1 Overview

Defined in `sessionpreplib/pipeline.py`. Four implemented phases:

```
analyze_phase1() -> Run Phase 1 layout detectors (silence, dual-mono, one-sided silence)
analyze_phase2() -> Run Phase 2 signal & session detectors (clipping, DC, stereo, subsonic, ultrasonic, tail, format/length)
plan()           -> Plan repairs, run audio processors + group equalization + fader offsets
                    + populate processor_skip for default=False processors
prepare()        -> Apply repairs & processors per track, write prepared WAVs to output dir
execute()        -> Apply repairs & gains, backup originals, write processed files (CLI)
```

### 9.2 Phase Usage by Mode

| Mode              | Phases executed                                      |
|-------------------|------------------------------------------------------|
| Dry-run (default) | `analyze_phase1` → `analyze_phase2` → `plan`         |
| GUI with Prepare  | `analyze_phase1` → `analyze_phase2` → `plan` → `prepare` |
| Execute (CLI)     | `analyze_phase1` → `analyze_phase2` → `plan` → `execute` |

### 9.3 Pipeline Class

```python
class Pipeline:
    def __init__(self, detectors, audio_processors, config, event_bus,
                 max_workers=None): ...
    def analyze_phase1(self, session: SessionContext) -> SessionContext: ...
    def analyze_phase2(self, session: SessionContext) -> SessionContext: ...
    def plan(self, session: SessionContext, ...) -> SessionContext: ...
    def prepare(self, session, output_dir, ...) -> SessionContext: ...
    def execute(self, session, output_dir, backup_dir, is_overwriting) -> SessionContext: ...
```

### 9.4 Prepare Phase

`prepare()` renders unity-gain repaired audio files into a dedicated output
folder (`sp_02_prepared/`) for tracks with active Phase 2 corrective repairs
without overwriting originals or baking Peak-Capped RMS loudness into the WAVs.

Behaviour:

1. Remove stale *audio* files from `output_dir` recursively (via
   `os.walk`), preserving non-audio artefacts. Empty subdirectories are pruned
   afterwards.
2. For each OK track with active corrective repairs, render the unity-gain
   repaired audio (`bake_gain=False` in GUI Prepare) and automatically promote
   fixed-point `.wav`/`.aif`/`.aiff` filter overshoot (`> 0 dBFS`) losslessly
   to 32-bit float (`FLOAT`) instead of clipping. Untouched passthrough tracks
   skip disk writes and transfer directly from their routed source WAVs.
3. Write the repaired audio atomically to `output_dir/filename`, update
   `track.processed_filepath` and `track.applied_processors`, and synchronize
   routed output gain state.
4. Set `session.prepare_state = "ready"`.

Staleness: The GUI transitions `prepare_state` from `"ready"` to `"stale"`
whenever corrective repair selections, source files, or re-analysis invalidate
previously rendered repaired WAVs. Phase 3 automatically routes ready repaired
WAVs (displaying `[R]` badges and failing loudly if repairs are stale or
un-Prepared).

### 9.5 Profiling & Debugging

When `SP_LOG_LEVEL` is set to `DEBUG`, library modules emit per-component
timings and transfer decisions via standard `logging.getLogger(__name__)`
(`log.debug(...)`, with `sessionpreplib/log.py` also providing the `dbg()`
helper). Output goes to `sessionprep.log` and stderr when a terminal is
attached.

Instrumented phases:

- `analyze_phase1` / `analyze_phase2`: per-detector per-track timing,
  per-track totals, and phase totals with per-track averages.
- `plan`: per-processor per-track timing, phase totals, and the fader
  rebalance shift when applied.
- `transfer` (all 7 DAW processors): per-track media resolution, trim,
  and fader traces (e.g. `file=... -> ..., trim=..., fader=...`).

### 9.6 Parallel Execution

All three parallelizable stages use `concurrent.futures.ThreadPoolExecutor`:

1. File loading (`load_session`): audio files are read from disk in
   parallel. I/O-bound — threading gives significant speedup.
2. Track analysis (`analyze_phase1` / `analyze_phase2`): per-track detector
   chains run in parallel across files. Within a single track, detectors still
   run sequentially (topological order from `depends_on`). Session-level
   detectors run after all tracks complete (barrier).
3. Track planning (`plan`): per-track processor chains run in parallel.
   Group equalization and fader offsets run after all tracks complete.

Why threads, not processes: Detector/processor compute is dominated by
numpy FFT/RMS operations which release the GIL, giving real parallelism
without the serialization overhead of multiprocessing (audio data arrays are
large).

Thread safety:
- `EventBus` is protected by `threading.Lock` (safe to emit from pool threads).
- Detector/processor instances are shared across threads but are read-only
  after `configure()` — `analyze()`/`process()` methods only read `self` and
  write to the per-track `TrackContext` (unique per thread).
- Progress counter in `AnalyzeWorker` uses `threading.Lock` for atomic
  increment + emit.

Worker count: `max_workers` defaults to `min(os.cpu_count(), 8)`, capped
at the number of tracks.

`plan()` calls `apply_group_gains()` for group minima, inverse gains,
headroom rebalancing and the optional named anchor.

### 9.7 `load_session()` Helper

```python
def load_session(source_dir, config, event_bus=None, recursive=False) -> SessionContext
```

Loads all audio files from `source_dir` in parallel using
`discover_audio_files()`, assigns groups (named, first-match-wins),
appends overlap warnings to `session.warnings`. When `recursive=True`,
subdirectories are scanned and `TrackContext.filename` stores
forward-slash–separated relative paths (e.g. `"drums/01_Kick.wav"`).

### 9.8 Topological Sort

`_topo_sort_detectors()` uses Kahn's algorithm. Raises `ConfigError` on
cycles or missing dependencies.

---

## 10. Session Queue

Defined in `sessionpreplib/queue.py`. Manages multiple `SessionJob` instances,
processes them sequentially in priority order.

```python
class SessionQueue:
    def add(self, source_dir, config, priority, label) -> SessionJob
    def remove(self, job_id) -> bool
    def reorder(self, job_id, new_priority) -> None
    def cancel(self, job_id) -> None
    def pending() -> list[SessionJob]
    def completed() -> list[SessionJob]
    def all_jobs() -> list[SessionJob]
    def run_next(self, pipeline_factory, event_bus) -> SessionJob | None
    def run_all(self, pipeline_factory, event_bus, on_complete) -> list[SessionJob]
```

Each job captures its configuration when added. `run_next()` creates a fresh
pipeline from that configuration, loads the audio, analyzes both phases, plans
and optionally executes. It emits `job.start` and `job.complete`. A track,
detector or write failure marks the job failed. Its `SessionResult` retains
the per-track outcomes, and `run_all()` continues with the next pending job.

---

## 11. Configuration & Presets

Defined in `sessionpreplib/config.py`.

### 11.1 Merge Order

```
built-in defaults  ->  preset file  ->  CLI args / GUI overrides
```

### 11.2 Functions

- `default_config() -> dict` — all built-in defaults
- `merge_configs(*configs) -> dict` — left-to-right merge; list keys (`group`) are concatenated
- `validate_config(config) -> None` — raises `ConfigError` on invalid values (including `target_rms > target_peak` and invalid `force_peak` regex)
- `load_preset(path) -> dict` — loads a JSON preset, strips `schema_version` and `_description` metadata, and migrates legacy 3-metric keys automatically
- `save_preset(config, path, *, description=None) -> None` — saves non-default, non-internal keys with `schema_version`

Internal/CLI-only keys (`execute`, `overwrite`, `output_folder`, `backup`,
`report`, `json`) are excluded from presets automatically.

### 11.3 Preset File Format

JSON with `schema_version`. Only non-default values are saved.

Example `metal_session.json`:

```json
{
    "schema_version": "1.0",
    "_description": "Metal session preset",
    "target_rms": -16.0,
    "target_peak": -3.0,
    "max_gain_db": 24.0,
    "force_peak": "kick|snare|tom"
}
```

### 11.4 Default Config Keys

`default_config()` collects defaults from `ANALYSIS_PARAMS`, `REPAIR_PARAMS`,
`PRESENTATION_PARAMS`, every default detector and audio processor (`*_report_as`
severity overrides, detector thresholds/window settings,
`bimodal_normalize_enabled`/`default`, `repair_auto_*`, `repair_low_cut_hz`,
and `show_clean_detectors`), plus session and CLI defaults. Core analysis,
normalization, repair, and CLI keys include:

```python
{
    # Analysis & RMS anchoring
    "window": 400,                 "stereo_mode": "avg",
    "rms_anchor": "percentile",    "rms_percentile": 95.0,
    "gate_relative_db": 40.0,      "dbfs_convention": "standard",
    # Peak-Capped RMS normalization & faders
    "bimodal_normalize_enabled": True, "bimodal_normalize_default": True,
    "target_rms": -18.0,           "target_peak": -6.0,
    "max_gain_db": 24.0,           "force_peak": "",
    "group": [],                   "anchor": None,
    "default_gain_staging_mode": "preserve_mix",
    "fader_headroom_mode": "auto_balanced",
    "fader_headroom_db": 8.0,
    "fader_post_headroom_enabled": True,
    "fader_post_max_peak_db": -1.0,
    "fader_rebalance_mode": "p95",
    "fader_outlier_headroom_db": 2.0,
    "fader_rebalance_outlier_relax": True,
    "fader_strict_bus_relaxation": False,
    # Corrective processing defaults
    "repair_auto_dc": False,       "repair_auto_low_cut": False,
    "repair_auto_ultrasonic": False, "repair_low_cut_hz": 10.0,
    # Detector thresholds & windowing (+ per-detector *_report_as: "default")
    "clip_consecutive": 3,         "clip_report_max_ranges": 10,
    "dc_offset_warn_db": -40.0,    "dual_mono_eps": 1e-5,
    "corr_warn": -0.3,             "mono_loss_warn_db": 6.0,
    "corr_windowed": True,         "corr_window_ms": 250,
    "corr_max_regions": 20,        "corr_low_end_enabled": True,
    "corr_low_end_hz": 150.0,      "corr_low_end_warn": 0.0,
    "corr_low_end_mono_loss_db": 4.0, "one_sided_silence_db": -80.0,
    "subsonic_hz": 30.0,           "subsonic_warn_ratio_db": -20.0,
    "subsonic_windowed": True,     "subsonic_window_ms": 500,
    "subsonic_max_regions": 20,    "tail_max_regions": 20,
    "tail_min_exceed_db": 3.0,     "tail_hop_ms": 10,
    # Presentation & CLI options
    "show_clean_detectors": False, "execute": False,
    "overwrite": False,            "output_folder": "processed",
    "backup": "_originals",        "report": "sessionprep.txt",
    "json": "sessionprep.json",
}
```

---

## 12. Event System

Defined in `sessionpreplib/events.py`. Lightweight publish/subscribe bus.

```python
class EventBus:
    def subscribe(self, event_type, handler) -> None
    def unsubscribe(self, event_type, handler) -> None
    def emit(self, event_type, **data) -> None
```

### Implemented Event Types

| Event                          | Emitted by     | Data                                  |
|--------------------------------|----------------|---------------------------------------|
| `track.load`                   | `load_session` | `filename`, `index`, `total`          |
| `track.analyze_start`          | Pipeline       | `filename`, `index`, `total`          |
| `track.analyze_complete`       | Pipeline       | `filename`, `index`, `total`          |
| `detector.start`               | Pipeline       | `detector_id`, `filename`             |
| `detector.complete`            | Pipeline       | `detector_id`, `filename`, `severity` |
| `session_detector.start`       | Pipeline       | `detector_id`                         |
| `session_detector.complete`    | Pipeline       | `detector_id`                         |
| `track.repair_complete`        | Pipeline       | `filename`, `index`, `total`          |
| `track.plan_start`             | Pipeline       | `filename`, `index`, `total`          |
| `processor.start`              | Pipeline       | `processor_id`, `filename`            |
| `processor.complete`           | Pipeline       | `processor_id`, `filename`            |
| `track.plan_complete`          | Pipeline       | `filename`, `index`, `total`          |
| `session.group_gains_start`    | Pipeline       | *(none)*                              |
| `session.group_gains_complete` | Pipeline       | *(none)*                              |
| `track.prepared`               | Pipeline       | `filename`, `index`, `total`          |
| `prepare.error`                | Pipeline       | `filename`, `error`                   |
| `track.write_start`            | Pipeline       | `filename`, `index`, `total`          |
| `track.write_complete`         | Pipeline       | `filename`, `index`, `total`          |
| `write.error`                  | Pipeline       | `filename`, `error`                   |
| `job.start`                    | Queue          | `job_id`                              |
| `job.complete`                 | Queue          | `job_id`, `status`                    |

No EventBus = no overhead. All emissions are guarded with `if self.event_bus`.

---

## 13. Rendering & Summary Aggregation

Summary aggregation lives in `sessionpreplib/summary.py` and plain-text
rendering lives in `sessionpreplib/rendering.py` (which re-exports
`build_diagnostic_summary` alongside `render_diagnostic_summary_text`).

### 13.1 `build_diagnostic_summary(session, track_detectors, session_detectors) -> dict`

Aggregates detector results into the four-category summary structure:

```python
{
    "problems": [{"title", "hint", "items", "standalone"}, ...],
    "attention": [...],
    "information": [...],
    "clean": [...],
    "clean_count": int,
    "total_ok": int,
    "overview": {...},
}
```

Handles: file errors, format/length mismatches, clipping, DC offset, stereo
compatibility (correlation + mono folddown combined), dual-mono, silence,
one-sided silence, subsonic, ultrasonic, tail exceedance, grouping overlaps,
clean summaries, and overview statistics.

### 13.2 `render_diagnostic_summary_text(summary) -> str`

Renders the summary dict as plain text with category headers. Used for both
console output (via `sessionprep.py`) and the `sessionprep.txt` report.

### 13.3 CLI Rendering

Rich-based rendering (progress bars, tables, panels) lives in `sessionprep.py`,
not the library. `rich` is an optional CLI-only dependency (`[cli]` extra).

---

## 14. Schema Versioning

Serialized outputs carry an explicit version field:

- `sessionprep.json` (analysis/automation report export): `"schema_version": "3.0"`
- Preset files (via `save_preset()`): `"schema_version": "1.0"`
- GUI session files (`.spsession` via `sessionprepgui/session/io.py`): `"version": 14` (with automatic forward migrations from older versions and `legacy_p100` / `legacy_v12` / `legacy_v13_no_post_cap` recall baselines)

---

## 15. Error Isolation Strategy

### 15.1 Principles

- Partial results are always better than a crash.
- Errors are isolated per-track, per-detector, and per-processor.
- Configuration errors abort early (before any work starts).

### 15.2 Error Handling Table

| Failure                                | Policy                                                                                 |
|----------------------------------------|----------------------------------------------------------------------------------------|
| One detector throws on one track       | Store `DetectorResult` with `Severity.PROBLEM`, `error` field set; continue        |
| One track file cannot be read          | Mark `TrackContext.status = "Error: ..."`, skip all detectors/processors; continue |
| An audio processor throws on one track | Store `ProcessorResult` with `error` field set; skip audio write; continue         |
| Config validation fails at startup     | Abort with descriptive error                                                       |
| Cyclic detector dependency             | Abort at pipeline construction                                                     |

### 15.3 Implementation

Every `analyze()`, `process()`, and `apply()` call is wrapped in try/except
by the pipeline. Components do not need to handle unexpected exceptions.

---

## 16. Validation Layer

### 16.1 Pipeline Validation

Called at pipeline construction:

1. All `depends_on` references point to existing detector IDs
2. No circular dependencies among detectors
3. No duplicate IDs across detectors and processors

### 16.2 Config Validation

Validation is ParamSpec-driven: each detector and processor declares
its own parameters via `config_params() -> list[ParamSpec]`. Shared
analysis, repair, and presentation parameters live in `ANALYSIS_PARAMS`,
`REPAIR_PARAMS`, and `PRESENTATION_PARAMS` in `config.py`. See
[Section 4.4](#44-paramspec) for the `ParamSpec` dataclass.

Validation entry points:

| Function                                 | Input                        | Output                   | Use case                                                  |
|------------------------------------------|------------------------------|--------------------------|-----------------------------------------------------------|
| `validate_param_values(params, values)`  | `list[ParamSpec]`, flat dict | `list[ConfigFieldError]` | Validate any subset of params                             |
| `validate_config_fields(config)`         | flat dict                    | `list[ConfigFieldError]` | Validate all known params (auto-collects from components) |
| `validate_structured_config(structured)` | structured dict              | `list[ConfigFieldError]` | Validate the GUI config file section by section           |
| `validate_config(config)`                | flat dict                    | raises `ConfigError`     | Backward-compatible wrapper (CLI)                         |

Checks performed per field (in order):

1. Null check — rejects `None` unless `nullable` is set
2. Type check — validates Python type (with `bool ⊄ int` enforcement)
3. Enum check — validates value against `choices` list
4. Range check — validates numeric bounds (inclusive/exclusive)
5. List item check — validates element types in list fields

Errors from `validate_structured_config` prefix the key with the section
path (e.g. `detectors.clipping.clip_consecutive`) for UI disambiguation.

---

## 17. CLI App (`sessionprep.py`)

A thin shell (~680 lines) that delegates all analysis and processing to `sessionpreplib` (see [CLI.md](CLI.md) for user-facing flags and examples):

1. argparse & lazy runtime loading — parses CLI arguments first and defers importing Rich and `sessionpreplib` runtime modules until needed so `--help` and `--version` exit quickly without loading DSP dependencies.
2. Config conversion — merges parsed arguments with `default_config()` and validates fields.
3. Pipeline construction — `default_detectors()` + `default_processors()`.
4. Rich rendering — progress bars, panels, diagnostic summary, and fader table.
5. Report/JSON writing — `generate_report()` and `save_json()` (schema `3.0`).
6. Backup handling — backs up originals with receipt verification when `--overwrite` is used.

The CLI contains zero analysis, detection, processing, or DSP logic.

---

## 18. GUI App (`sessionprep-gui.py` / `sessionprepgui/`)

The GUI is a PySide6 application split across the `sessionprepgui/` package.
`sessionprep-gui.py` is a thin entry point that delegates to the package.

### 18.1 Running the GUI

```bash
uv run python sessionprep-gui.py
```

When PySide6 or sounddevice is missing, the source launcher invokes uv again
once with the `gui` extra in the selected environment. You can also install
that extra explicitly with `uv sync --extra gui`.

### Shared Desktop Controls and Reports

`controls.py` binds the existing phase `QAction` objects to borderless primary
buttons. Worker ownership controls eligibility; a separate busy property keeps
running actions disabled and restores their prior label/icon without enabling
them. Busy feedback uses text-only Applying/Preparing/Creating labels alongside
the existing progress display; no static loading symbol is assigned. Busy
transitions notify action bindings even when text and icon are unchanged. `icons.py` loads packaged SVG resources independently of the current
working directory. Native application fonts remain unchanged.

`detail/browser.py` presents cached `prepare_track_report()` data and owns
per-session/file/detector disclosure. `detail/help_panel.py` wraps the original
browser in `FileReportPane`, with one contextual right-side Help panel and an
independently scrolling `QTextBrowser` body. Its header and Close control stay
fixed. Opening Help focuses its reading browser, with Close reachable through
Tab/Backtab and an explicit keyboard focus outline. The local 16px Close SVG is
centered in its 32px target. Opening/switching Help uses prepared detector content; it does not reread
metadata, analyze or reload audio. Repeat activation preserves Help scroll;
switching starts the new explanation at the top. Close and scoped Escape restore
report width, reading anchor and caller focus. File/session replacement,
clear/loading/error, or removal/suppression of the active finding closes Help
and releases stale references. Details remain independent.

Finding rows put severity before the disclosure. Their native text role follows
the application font, while explicit custom HTML pixel/point sizes, faces and
emphasis remain intact. The File report has three layouts chosen by
`ReportBrowser._wanted_layout()`: wide; compact (viewport below 850 px, or the
wide header would scroll), which places location/guidance below the title and
stacks actions; and narrow (viewport below 460 px, left again only at 476 px so
a scroll bar appearing after the switch cannot flip it back, or the compact
header would scroll), which stacks each finding in one column with inline
actions. The Help panel prefers 360 logical pixels (minimum 140) with an 8 px
gap and keeps `REPORT_INSET` from the File pane's top, right and bottom
edges; it gives space back to the report when needed, and below a 240 px body
its simple two-column Help tables stack (`stack_two_column_rows`). Detector Help
HTML is normalised centrally by `normalize_help_tables` (no blank line around
tables, 8 px above/below, body-size text, a 1 px separator under each row; one
separator per stacked pair). The Phase 2 track table's File column is
Fixed and auto-filled by `_DraggableTrackTable.fit_file_column` to
max(160 px, free width); long names elide in the middle and the table scrolls
horizontally when the pane is too narrow. String settings fields are at least
`param_form.LINE_EDIT_MIN_WIDTH` (200 px) or their value's width.
`theme.CONTENT_INSET` sets the 6 logical px margin on inset content. It
starts at the owning pane edge. `controls.content_splitter()` and the dock
style reserve 1 logical px for the painted separator and keep Qt's wider drag
target. Both Track Layout panes and the area beside the Batch Queue dock use
6 px on each side of their divider. In Phase 2 the track table and detail tab
bar start directly below the command bar and fill their pane widths. The
left pane keeps its bounds while reanalysis hides the table. Summary and File
apply `theme.REPORT_INSET` (12 logical px) to every report document's root
frame. The waveform plot spans the pane, and its controls and transport use
a 6 px side inset. In Phase 3 the track table fills the left pane. The Project
Name row, folder tree and offline view use 6 px in the right pane.

Navigation splitters use `controls.fit_navigation_pane()` for the capped
tree width. The settings scroll area adds a 6 px gap between form content
and a visible scroll rail. The outer pane provides its edge inset. The
Preferences tab strip fills the top of the client area, and its pages and
Save/Cancel footer own their 6 px insets. Pro Tools tool pages add 6 px
below the tab header, with the tool
window providing the sides and bottom. Status lines are visible while they
hold a message and keep the existing preferred window height.

A measurement of the cached stock header
(its narrow variant, the narrowest layout), keyed by content and font, protects
normalization values at larger scales without suppressing legitimate
horizontal scrolling in custom result HTML.

Report rows use 4 px vertical cell padding; single-line File cells are 32 px
high. The report title uses the `x-large` CSS keyword and processor sections
and "Detector findings" share `REPORT_SECTION_HEADING` (`medium`, semibold);
Qt ignores `em` sizes, and keyword-sized text is excluded from the finding body
font, which starts at the first processor body (`report-processors`).
`AudioProcessor.render_html()` accepts `compact=True` and `narrow=True`;
`prepare_track_report()` caches `header`, `header_compact` and `header_narrow`.
Overrides written without a keyword keep working: a missing `narrow` falls back
to the compact fragment, a missing `compact` to the wide one.

Modified pages, tabs and Save Preferences use `sessionprepgui/change_marker.py`:
a vector dot painted at the device-pixel ratio (white on selected/pressed
backgrounds), `MarkerTabBar` widening a marked tab by a 4 px gap plus the 7 px
dot after its label (unmarked tabs keep their normal width; markability is tab
data, so it moves with the tab), Save Preferences widening the same way while
keeping its own stylesheet, a 24 px tree marker column and tooltip/accessible
descriptions. Zebra rows use the `alt_row` palette role (`#2c2c2c`,
`QPalette.AlternateBase`), a subtle step from the `#252525` base.

Structured summary `item_refs` provide file identities alongside unchanged
legacy item strings, so Review file does not parse filenames. Qt may move focus
to a table cell while its tab bar already points at the destination but its page
stack still contains the outgoing view. `TrackTableController` ignores navigation
from that transient current-cell event and restores the previous valid cell under
`QSignalBlocker`, preserving single and multiple row selections. This prevents
reentrant tab changes from leaving the File label over Summary content. Stable
table mouse/keyboard navigation and explicit Review file activation retain their
normal behavior. Navigation tests assert actual page/visibility and table/report
identity, including return through the File tab. Semantic reading
anchors and cached link positions retain report context through resize, font
changes and document replacement. Focused dock/layout/typography tests cover
independent scrolling, keyboard operation, stale state and custom formatting.

`WaveformPanel` keeps one waveform instance and a persistent preview header.
In both phases the view controls sit in that header row after the disclosure
(`_ViewControlRow`): the panel marks which controls are wanted (display mode,
analysis mode) through `set_wanted()`, and the row shows the leading wanted
controls that fit and moves the rest into a "»" (More view controls) menu,
where dropdowns appear as submenus and toggles as checkable items that click the
real button. Do not call `setVisible()` on the view controls directly. Tab order
follows the row: disclosure, view controls, », zoom/scale buttons. The transport
keeps the playback-mode combo at least 120 px wide; when Play, Stop, the combo and
the time readout do not fit, Play and Stop become 32 px icon-only buttons
(tooltips and accessible names kept) and return to labels only with 8 px of
spare room. The waveform placeholders are painted at the current size rather
than from the cached background.
Collapsing hides its body, explicitly allocates only the 32px header at the
bottom of its splitter, and remembers expanded sizes. Reopening restores those
sizes proportionally against the current splitter extent. It retains requests,
selection and viewport. Existing context changes still govern data
invalidation. Its disclosure uses an upward opening and downward closing chevron.
The disclosure and view menus use the same 16 px chevron artwork on a shared
optical centerline in the preview row. Qt retains the menu actions and focus order.
A local input-origin property suppresses only pointer-focus painting; native
focus, checked state, Tab/Backtab and Space activation remain intact. Keyboard
activation after a mouse click restores the outline. Other header controls keep
their existing focus styling. Table editor sizing uses polished font metrics plus the actual
cell inset, and selection styling follows model layout changes after sorting.
Track table row height comes from current font and editor size hints. The vertical
header minimum is an output of auto-fit and must not be used as its next input;
otherwise padding accumulates on every refresh. Repeated fitting is idempotent,
and remeasurement can shrink previously oversized rows or follow font changes.

`TableCellDoubleSpinBox` marks table Gain editors with `tableNumericEditor`.
The theme scopes their gray surface, focus border and disabled appearance to
that role. Generic form spin boxes and the global Base palette keep their
existing treatment. Full table population and incremental planning use the
same role without local color overrides. Selected marked editors receive the
white foreground only while enabled, so disabling/re-enabling a selected Gain
cell retains the correct state. Existing group tint caching/restoration and
wheel handling remain unchanged.

Styled spin-box frames need explicit stepper glyphs. The role skin uses the
packaged `ui-spin-up.svg` / `ui-spin-down.svg` artwork in 10px slots, with
borderless stepper surfaces and existing hover/pressed palette colors. The
native `QDoubleSpinBox` still owns hit targets, limits, keyboard/mouse stepping,
locale formatting, suffixes and value signals. No fixed editor or row geometry
is introduced.

The application-wide Fusion style paints both scrollbar axes with a `#2d2d2d`
track and a `#7d7d7d` idle thumb. Native scrollbar subcontrols retain their
geometry, hit testing and arrow buttons. The style also supplies the 1 px dock
separator.

### 18.2 Package Architecture

| Module                    | Responsibility                                                                                                                                                                                                                                                                                                                                                                                |
|---------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `__init__.py`             | Exports `main()`                                                                                                                                                                                                                                                                                                                                                                              |
| `settings.py`             | `load_config()`, `save_config()`, `config_path()` — persistent GUI preferences                                                                                                                                                                                                                                                                                                                |
| `theme.py`                | `COLORS` dict, `FILE_COLOR_*` constants, dark palette + stylesheet                                                                                                                                                                                                                                                                                                                            |
| `helpers.py`              | `esc()`, `track_analysis_label(track, detectors=None)` (filters via `is_relevant()`), `fmt_time()`, severity maps                                                                                                                                                                                                                                                                             |
| `widgets.py`              | `BatchEditTableWidget`, `BatchComboBox`, `BatchToolButton`, `TableCellDoubleSpinBox`, `ColorGridPanel` — reusable batch-edit and palette base classes (zero app imports) |
| `searchable_combo.py`     | `SearchableBatchComboBox` — viewport-aware live-filtered dropdown (subclasses `BatchComboBox`, upward flip, `Alt+Shift` batch support) used in Phase 2 Group column |
| `help_window.py`          | `DetachedHelpWindow` & `HelpWindowStore` — dark-themed floating tool window and persistent geometry/detach state shared by Detector Help and Setting Help |
| `controls.py` / `change_marker.py` | Shared primary action buttons, form spinboxes/buttons, content splitters, and HiDPI vector change-marker dots / `MarkerTabBar` |
| `log.py` / `log_viewer.py`| Re-exports `dbg()` from `sessionpreplib/log.py` and provides the in-app `LogViewerWindow` (`Tools → Log Viewer`) |
| `state.py`                | `WorkspaceState` — shared cross-phase desktop state (session, summary, active `session_file_path`, source/topology paths, config/presets/overrides, groups, DAW bindings, peak cache) |
| `shell.py`                | `MainWindowShell` — typing `Protocol` exposing the narrow shell surface (status bar, progress panel, phase tabs, dialog parent, batch mode) to controllers |
| `progress.py`             | `ProgressCoordinator` — per-phase `ProgressPanel` coordinator and foreground/background progress ownership |
| `batch/controller.py`     | `BatchQueueController` — owns `BatchManager`, `BatchQueueDock`, `.spbatch` save/load, and batch shutdown deferral |
| `analysis/config_controller.py` | `SessionConfigController` — Phase 2 Config tab, preset switching, session overrides, dirty markers, and `ConfigChangeImpact` routing |
| `analysis/analysis_controller.py` | `AnalysisPrepareController` — Phase 1/2 analysis workers, repair-plan coalescing, Prepare execution, and output-gain recovery dialog |
| `analysis/persistence_controller.py` | `SessionPersistenceController` — folder opening, in-place `Save Session` (`Ctrl+S`), `Save Session As…` (`Ctrl+Shift+S`), async `.spsession` load/restore, workspace reset, and background peak-cache builds |
| `analysis/session_load_worker.py` | `SessionLoadWorker` — off-thread `.spsession` deserialization and cached peak pre-loading for responsive UI hydration |
| `analysis/worker.py` | Background workers for analysis, per-track and batch repair planning, Prepare, DAW connectivity, folder discovery, and session assembly. |
| `daw/page.py`             | `SessionAssemblyPage` — Phase 3 Session Assembly toolbar, 6-column setup table, Routing & Folders, Signal Flow, and Strip Silence controls |
| `daw/controller.py`       | `SessionAssemblyController` — DAW processor selection, readiness/fetch/assembly, folder tree, drag-and-drop track assignment, Track Name inline editing, duplication with `-[N]` naming |
| `daw/folder_tree_presenter.py` | Unified 7-DAW 4-column `Routing & Folders` tree and collapsible read-only `Downstream Buses & Auxes` presenter |
| `daw/template_audit_controller.py` | `TemplateAuditController` — async offline template audit and stat-keyed snapshot pre-warming |
| `daw/signal_flow_*.py`    | `SignalFlowPanel`, `SignalFlowGraphView`, `SignalFlowNodePopover`, and `SignalFlowController` — async offline bus preview, `[Table | Graph]` view, Cut legend, post-fader headroom attribution, balance pill, and manual bus/outlier overrides |
| `daw/strip_*.py` / `daw/gap_mode_selector.py` | `StripSilenceSubBar`, `StripSilencePreviewController`, multi-track Strip Silence overlays, and 3-way `Play | Stop | Skip` stripped-gap playback selector |
| `daw_tools/protools/`     | Pro Tools Utils standalone companion window (live PTSL worker, Color Picker, Track Heights presets) |
| `topology/page.py`        | `TopologyPage` — Phase 1 Track Layout toolbar, input/output trees, and preview panel |
| `topology/controller.py`  | `TopologyController` — Phase 1 Channel Topology UI, "Scan subfolders" checkbox (recursive discovery), Apply worker, collapsible waveform preview |
| `topology/input_tree.py`  | `InputTree` — QTreeWidget for source tracks, drag-out of channels via custom MIME |
| `topology/output_tree.py` | `OutputTree` — QTreeWidget for output tracks, drag-in from input tree, internal channel reorder with insert-position line, cross-file channel moves |
| `topology/operations.py`  | Topology mutation functions: add/remove/reorder/move/wire channels, rename/remove outputs |
| `detail/controller.py`    | `TrackDetailController` — file detail view, waveform display, detector overlay panel, playback toolbar wiring |
| `detail/browser.py` / `detail/help_panel.py` / `detail/repair_editor.py` | `ReportBrowser`, detachable right-side `FileReportPane` Help panel, and inline Track Repairs editor |
| `detail/repair_preview.py`| `RepairPreview` — async original/corrected audition and waveform/spectrogram preview lifecycle |
| `detail/playback.py`      | `PlaybackController` — sounddevice OutputStream lifecycle, QTimer cursor updates, signal-based API |
| `detail/report.py`        | HTML rendering (`render_summary_html()`, `render_track_detail_html()`) coordinated with `report_cards.py`, `report_normalization.py`, and `report_triage.py` |
| `session/io.py`           | Session save/load — serialises full analysis and DAW state (detector + processor results, triage notes, user edits, `recursive_scan` flag, recall baselines) to `.spsession` JSON without re-running analysis. Versioned format (`v14`) with forward-compatible migrations. |
| `tracks/group_utils.py`   | Pure stateless helpers for session group colors, row tinting, normalization, and gain-link/rank lookup maps |
| `tracks/phase2_page.py`   | `Phase2Page` — Phase 2 toolbar, track table, detail tabs, file review, and waveform panel container |
| `tracks/table_controller.py` | `TrackTableController` — Phase 2 & Phase 3 track tables, cell editors, sorting, and `Alt+Shift` batch edits |
| `tracks/groups_tab.py`    | `GroupsTabWidget` — Phase 2 Groups tab preset selector, rule table, and buttons |
| `tracks/groups_controller.py` | `GroupsController` — group rules, auto-group matching, linked gains, dirty markers, and preset sync |
| `tracks/table_widgets.py` | `TrackCol` enum and track table widget classes (custom cell widgets, batch-edit base classes) |
| `waveform/__init__.py`    | Re-exports `WaveformWidget`, `WaveformLoadWorker`, `SPECTROGRAM_COLORMAPS`                                                                                                                                                                                                                                                                                                                    |
| `waveform/compute.py`     | Colormaps (magma/viridis/grayscale LUTs), spectral view preparation, `WaveformLoadWorker` QThread, `PeakBuildWorker` (batch peak cache builder using thread pool)                                                                                                                                                                                                                      |
| `waveform/peakcache.py`   | Pre-computed peak mipmap cache: `PeakData`, `MipLevel`, `build_peaks()`, `save_peaks()`, `load_peaks()`, `query_peaks_fast()`. Binary `.peaks` file format (`SPK1`) with staleness detection via source file mtime                                                                                                                                                                            |
| `waveform/renderer.py`    | `WaveformRenderer` — vectorised NumPy peak/RMS downsampling, waveform drawing, RMS L/R and AVG envelopes, dB scale, peak/RMS markers. Uses mip-level peak queries when `PeakData` is available for near-instant rendering                                                                                                                                                                      |
| `waveform/spectrogram.py` | `SpectrogramRenderer` — peak-preserving spectrogram QImage, frequency scale, freq zoom/pan, background recompute worker                                                                                                                                                                                                                                            |
| `waveform/overlay.py`     | Stateless overlay drawing functions — detector issue overlays (with optional frequency bounds), horizontal time scale                                                                                                                                                                                                                                                                         |
| `waveform/panel.py` / `waveform/detach.py` | `WaveformPanel` (persistent header, `_ViewControlRow`, `WaveformWidget`, transport bar) and detachable floating window controller reused across Phases 1–3 |
| `waveform/widget.py`      | `WaveformWidget` — thin orchestrator coordinating `WaveformRenderer` and `SpectrogramRenderer`; paintEvent, mouse/keyboard event handlers, zoom/pan API, public setters                                                                                                                                                                                                                       |
| `prefs/section_card.py`   | `SettingsSectionCard` and keyboard-accessible `CollapsibleSectionCard` grouping parameters under semantic headers with optional status badges. |
| `prefs/help_dock.py`      | `ParamHelpDock` (`340 px` right-side dock) and `ParamHelpPopover` (`< 900 px` floating fallback) rendering structured `ParamHelp` HTML (impact/reference pills, active option tables, `Lower ← → Higher` scales, interactions, and monospace key/range footers). |
| `prefs/help_controller.py` | `SettingsHelpController` owning `? Help` toggle, per-row `?` triggers, `F1`, 3-step `Esc` cascade, focus-follow, `< 900 px` responsive switching, and live `Filter settings…` across rows, cards, and navigation trees. |
| `prefs/signal_chain_preview.py` | Read-only `SignalChainPreviewWidget` showing live 5-stage gain-staging signal paths across all 7 DAW Processor Gain Staging cards. |
| `prefs/lazy_pages.py`     | Lazy page-materialization helpers deferring heavy DAW/Detector Preferences pages until first visited. |
| `prefs/param_form.py`     | Generic widget factory — `ParamSpec` protocol, `PathPickerMode`, `PathPicker`, `_RowHelpButton`, `_build_widget`, `_build_param_row`, grouped `_build_param_page`, `_set_widget_value`, `_read_widget`, concise tooltip/subtext builders, `sanitize_output_folder`. |
| `prefs/preset_panel.py`   | Portable `NamedPresetPanel` — reusable CRUD widget for named presets with add/duplicate/rename/delete signals. |
| `prefs/config_pages.py`   | SessionPrep-specific builders: `GroupsTableWidget`, `DawProjectTemplatesWidget`, `build_config_pages`, `load_config_widgets`, `read_config_widgets`, `install_dawproject_trim_wiring`. |
| `prefs/protools_prefs.py` | `ProToolsTemplatesWidget`, live Signal Chain Preview wiring, and `install_protools_trim_plugin_wiring` (AAX cache gating + inline recovery banner). |
| `prefs/page_general.py`   | `GeneralPage` — app-level settings (`_APP_PARAMS` list drives `_build_param_page`; `widget_hint="path_picker_folder"` on `default_project_dir` auto-generates a `PathPicker`).                                                                                                                                                                                                                |
| `prefs/page_colors.py`    | `ColorsPage` — editable color palette table with `load`/`commit`/`color_provider` interface.                                                                                                                                                                                                                                                                                                  |
| `prefs/page_groups.py`    | `GroupsPage` — named group presets using `NamedPresetPanel` + `GroupsTableWidget` with `load`/`commit` interface.                                                                                                                                                                                                                                                                             |
| `prefs/dialog.py`         | `PreferencesDialog` — orchestrator wiring Global & Config Presets pages, `NamedPresetPanel`, Setting Help dock, live filter, and save validation. |
| `prefs/param_widgets.py`  | Backward-compatible re-export shim — all public names forward to `param_form.py` / `config_pages.py`.                                                                                                                                                                                                                                                                                         |
| `mainwindow.py`           | `SessionPrepWindow` (`QMainWindow`, zero mixins) — thin composition shell owning menus, phase tabs, Preferences/Tools launchers, `WorkspaceState`, `ProgressCoordinator`, `Phase2Page`, and the 9 focused controllers wired via Qt signals |

### 18.3 Dependency Direction

```
settings (leaf) <--  state / mainwindow
theme (leaf)  <--  helpers  <--  detail/report  <--  detail/controller <-- mainwindow
widgets (leaf) <--  tracks/ (group_utils, phase2_page, ...) <---------------+
shell (Protocol) <-- controllers (topology, daw, detail, tracks, analysis,  |
                                  batch, progress) -------------------------+
                     waveform/    <-----------------------------------------+
                     session/     <-----------------------------------------+
                     prefs/       <-----------------------------------------+
```

No circular imports. `settings`, `theme`, `helpers`, `widgets`, `state`, and `shell` are decoupled foundations. `prefs/` reads `ParamSpec` metadata from detectors and processors.
`SessionPrepWindow` composes `WorkspaceState`, `ProgressCoordinator`, `Phase2Page`, and the focused `QObject` controllers (`TopologyController`, `SessionAssemblyController`, `TrackDetailController`, `TrackTableController`, `GroupsController`, `SessionConfigController`, `AnalysisPrepareController`, `SessionPersistenceController`, `BatchQueueController`) with zero mixin inheritance and centralized Qt signal wiring.

### 18.4 Key Design Decisions

- BatchEditTableWidget (`widgets.py`) is a generic `QTableWidget` subclass
  that preserves multi-row selection when a persistent-editor cell widget (e.g.
  a `QComboBox`) receives focus.  The core mechanism is a `selectionCommand()`
  override that returns `NoUpdate` when Qt's internal
  `checkPersistentEditorFocus()` would otherwise `ClearAndSelect`.  This
  replicates the behaviour found in Pro Tools, where Shift-selecting multiple
  tracks and Alt-clicking a control (send, insert, etc.) applies the change to
  all selected tracks.  The modifier key combination is Alt+Shift.
  `BatchComboBox` detects this modifier on `mousePressEvent` and sets a
  `batch_mode` flag that the changed-slot inspects.  Combo signals should use
  `textActivated` (not `currentTextChanged`) so that re-selecting the same
  value still triggers the batch path.  `batch_selected_keys(key_column)` and
  `restore_selection(keys, key_column)` accept a configurable identifier
  column (default 0) so the pattern works regardless of table layout.
  `_batch_apply_combo` submits the selected tracks to the same `RepairPlanWorker`
  used for individual repair edits. An RMS anchor edit also refreshes original
  classification and its dependent findings. Older worker results are discarded
  when a newer choice exists or the user opens another project.
- PlaybackController encapsulates all `sounddevice` state with a
  signal-based API (`cursor_updated`, `playback_finished`, `error`).
  `mainwindow.py` has zero direct `sd` usage.
- WaveformWidget supports two display modes: waveform (default) and
  spectrogram. Issue overlays from `IssueLocation` objects are rendered in
  both modes. Per-channel regions are drawn in the corresponding channel lane;
  whole-file issues span all channels. Issues with `freq_min_hz`/`freq_max_hz`
  render as frequency-bounded rectangles in spectrogram mode (mapped via mel
  scale); without frequency bounds the overlay spans the full frequency range.
  Tooltips use a 5-pixel hit tolerance for narrow markers. Overlays and tooltips
  are filtered by `_enabled_overlays` — only detectors checked in the Detector
  Overlays dropdown are painted/hoverable.
  Additional features:
  - Persistent preview header (`_ViewControlRow`) — in all phases, view
    controls sit in the persistent preview header row after the disclosure
    (with `"»"` overflow when narrow), alongside Fit, Zoom In/Out, Scale
    Up/Down, and Detach/Re-attach icon buttons:
    - `Waveform / Spectrogram ▾` switches display mode (`QActionGroup`).
    - `Full range ▾` (`band_btn`, Phase 2 spectrogram mode) switches between
      `Full range`, `0–100 Hz`, and `20 kHz–Nyquist`.
    - `Display ▾` adapts to the active mode: in Waveform mode (`wf_settings_btn`)
      it controls Anti-Aliased Lines and Line Thickness; in Spectrogram mode
      it controls FFT Size, Window, Color Theme, dB Floor (−120..−20), and
      dB Ceiling (−30..0).
    - Waveform-only toggles (`Peak / RMS Max`, `RMS L/R`, `RMS AVG`) are hidden
      in spectrogram mode.
    - `Detector Overlays ▾` is a `QToolButton` with checkable actions per
      detector that produced issues for the current track (unchecked by default;
      detectors suppressed by `is_relevant()` are excluded; label shows the
      active count such as `"Detector Overlays (2)"`).
  - Spectrogram mode — mel spectrogram (256 mel bins) computed via
    `sessionpreplib.spectrum` in a background thread (`WaveformLoadWorker`).
    Configurable FFT size, window type, dB floor/ceiling, and colormap.
    Colormap registry (`SPECTROGRAM_COLORMAPS`): magma, viridis, grayscale
    (256-entry RGBA LUTs). Frequency axis with mel-spaced ticks at 50, 100,
    200, 500, 1k, 2k, 5k, 10k, 20k Hz. Cached `QImage` keyed by view
    params for efficient repainting.
  - Horizontal time scale — time axis at the bottom of the waveform area.
  - dB measurement scale (waveform mode) — left/right margins (30 px)
    with dBFS tick labels (0, −3, −6, −12, −18, −24, −36, −48, −60), tick
    marks, and faint connector lines spanning the waveform area. Adaptive
    spacing (min 18 px between ticks, lane-edge padding to prevent
    cross-channel overlap). Scale adjusts dynamically with vertical resize
    and `_vscale`.
  - Peak marker ("P") — dark violet solid vertical line at the sample
    with the highest absolute amplitude across all channels. A small
    horizontal crosshair is drawn at the peak amplitude on the owning
    channel only. Hovering shows "Peak: X.X dBFS" tooltip. Controlled
    by the "Peak / RMS Max" toggle (default: off).
  - Max RMS marker ("R") — dark teal-blue solid vertical line at the
    centre of the loudest momentary RMS window (combined across channels).
    Horizontal crosshair on the positive side of each channel lane.
    Hovering shows "Max RMS: X.X dBFS" tooltip. Controlled by the same
    "Peak / RMS Max" toggle.
  - RMS L/R overlay — per-channel RMS envelope curve (yellow), toggled
    via the "RMS L/R" toolbar button.
  - RMS AVG overlay — combined (average) RMS envelope curve (orange),
    toggled via the "RMS AVG" toolbar button.
  - Mouse guide — a thin grey dashed crosshair follows the mouse cursor.
    In waveform mode, the corresponding dBFS value is shown at the scale
    margins. In spectrogram mode, the corresponding frequency (Hz) is shown.
    The guide disappears when the mouse leaves the widget.
  - Mouse navigation — Ctrl+wheel for horizontal zoom, Ctrl+Shift+wheel
    for vertical zoom (amplitude in waveform, frequency range in spectrogram),
    Shift+Alt+wheel for frequency panning (spectrogram only), Shift+wheel
    for horizontal scroll.
- `detail/report.py` contains pure HTML-building functions (no widget references),
  making them independently testable.
- `prefs/` subpackage implements a layered, portable preferences framework:
  - Portable layer (`param_form.py`, `preset_panel.py`) has zero
    sessionpreplib dependency and can be copied to any PySide6 project.
  - App-specific layer (`config_pages.py`, `page_*.py`, `dialog.py`)
    contains SessionPrep-specific builders, page classes, and the
    orchestrator dialog.
  - Widget factory (`_build_widget`) resolves widgets in priority order:
    (1) `widget_hint` override → `PathPicker` or future custom widgets,
    (2) `choices` → `QComboBox`, (3) `type` → spinbox/checkbox/line-edit.
    Adding a new custom widget type requires only a new branch in
    `_build_widget` and a `widget_hint=` on the relevant `ParamSpec`.
  - `PathPicker` is a self-contained folder/file picker widget (label +
    `QLineEdit` + Browse + reset button + optional recursive checkbox).
    Activated by `widget_hint="path_picker_folder"` / `"path_picker_file"` /
    `"path_picker_save"`.
  - Use `FormSpinBox` and `FormDoubleSpinBox` from `sessionprepgui.controls`
    for numeric form fields. Use `FormActionButton` and `FormBrowseButton` for
    paired actions. The shared theme matches their painted height to dropdowns
    and text fields at the current font size. Numeric fields retain Qt steppers.
    DAWproject template rows size to these editors' preferred heights.
  - Field Reset paints 16 px artwork within a target of at least 32 × 32 px.
    Its face follows the painted height of the companion field or Browse
    button. A checkbox row centers a 24 px face on the indicator.
  - Page interface — every page class (`GeneralPage`, `ColorsPage`,
    `GroupsPage`) implements `load(config)`, `commit(config)`, and
    `validate() → str | None`. All read/write goes through `_set_widget_value`
    / `_read_widget`, which dispatch uniformly across all widget types
    including `PathPicker`.
  - `PreferencesDialog` orchestrates the two-tab layout:
    - Global tab — General, Colors, Groups pages in a tree + stacked widget.
    - Config Presets tab — `NamedPresetPanel` CRUD + 5-root tree (`Analysis`,
      `Gain Staging`, `Detectors`, `Corrective Processing`, `DAW Processors`).
  - Each parameter gets a rich hover tooltip, a `?` Setting Help trigger
    (docked or detached into `DetachedHelpWindow` via `HelpWindowStore`), and a
    `_FieldResetButton` with packaged SVG reset artwork (`icon("reset")`).
- Toolbar config preset chooser — the analysis toolbar includes a
  "Config:" combo that shows available config presets. Switching presets
  with an active session warns the user, then resets session config and
  triggers re-analysis while preserving group assignments.
- Session Config tab — a per-session config override editor (tree +
  stacked widget) that mirrors the 5-root Config Presets layout, paired with
  an inline `Gain Staging: [ Preserve Mix | Unity | Off ]` header switch.
  Initialised from the active global config preset on first analysis. Edits
  take effect immediately via `WorkspaceState.flat_config()` without needing
  to save. A "Revert to Preset" button restores the selected preset values.
- HiDPI scaling is applied via `QT_SCALE_FACTOR` environment variable,
  read directly from the JSON config file before `QApplication` is created
  (bypassing the validate-and-merge path to avoid side effects).
- Searchable Phase 2 Group dropdown (`searchable_combo.py`) — `TrackCol.GROUP`
  uses `SearchableBatchComboBox` (subclassing `BatchComboBox`) with a lazily
  allocated viewport-aware popup, live multi-token `"Filter groups…"` search
  field, upward flip near screen edges, stationary-cursor hover guard, and full
  `Alt+Shift` batch support.
- In-place `Save Session` (`Ctrl+S`) & `Save Session As…` (`Ctrl+Shift+S`) —
  `WorkspaceState.session_file_path` binds after a successful save or session
  restore (cleared on workspace reset, folder open, topology reanalysis, or
  Batch Queue recall). `Ctrl+S` atomically overwrites the active `.spsession`
  with status-bar confirmation and opens a dialog only when unbound or the
  target parent directory is unavailable; `Ctrl+Shift+S` always prompts.
- Unity-gain repaired-WAV Prepare & automatic Phase 3 routing — controlled by
  two UI surfaces:
  - Prepare button (analysis toolbar, right-aligned) — triggers
    `PrepareWorker` → `Pipeline.prepare(bake_gain=False)` rendering unity-gain
    repaired WAVs into `sp_02_prepared/` (promoting fixed-point filter
    overshoot losslessly to 32-bit float). Text reflects staleness state:
    "Prepare" (never run), "Prepare ✓" (ready), "Prepare (!)" (stale).
  - Processing column (analysis table, column 7) — per-track multiselect
    `BatchToolButton` listing corrective PCM repairs (`DC removal`, `Subsonic
    filter`, `Ultrasonic filter`) plus `Configure & A/B in File pane…`
    (supporting `Alt+Shift` batch toggling). Toggling repairs marks Prepare
    stale; Phase 3 automatically routes ready repaired WAVs (`[R]` badge in
    Setup table, `(repaired WAV)` in `Routing & Folders`, failing loudly if
    repairs are stale or un-Prepared) while sourcing untouched tracks directly
    from their routed source files.
  - Output directory — `config["app"]["phase2_output_folder"]` defaults
    to `sp_02_prepared`, relative to the session source directory.
- Recursive folder scanning — the Phase 1 toolbar includes a "Scan
  subfolders" checkbox (`QCheckBox`) that enables recursive audio file
  discovery via `discover_audio_files()`. When enabled:
  - Subdirectories are walked via `os.walk(followlinks=False)`.
  - Configured output folder names (`phase1_output_folder`,
    `phase2_output_folder`) are skipped during scanning.
  - `TrackContext.filename` stores forward-slash–separated relative paths
    (e.g. `"drums/01_Kick.wav"`) instead of bare filenames.
  - Output directories mirror the subfolder structure (`os.makedirs`
    before writing).
  - Stale file cleanup walks the output tree recursively and prunes empty
    subdirectories afterwards.
  - `daw_track_name` in `TransferEntry` always uses the basename stem
    (not the full relative path).
  - The setting is persisted in `config["app"]["recursive_scan"]` and
    saved/restored in `.spsession` files.
  - `AnalyzeWorker` and `load_session()` both accept a `recursive`
    parameter so Phase 2 analysis also discovers files in subfolders.
- DAW integration — the Phase 3 (Session Assembly) tab provides a toolbar with
  Fetch, Auto-Assign, Unassign All, and Create actions plus a
  combo box selecting the active DAW template or Blank Project target across
  all 7 supported DAWs. The left side shows a pure 6-column Template Assignment
  Sources table (`Track Name` inline-editable, `✓` assigned, `File` with `[R]`
  repaired-WAV badges, `Ch`, `Group`, and `Strip`). The right side shows
  `Routing & Folders` (unified 4-column drag-and-drop folder tree + collapsible
  `Downstream Buses & Auxes` preview) and the `Signal Flow` tab (`Table` and
  `Graph` DAG inspector holding `TIER 0` track gain/fader/cut/outlier controls
  alongside bus staging, post-fader headroom shift & downstream trim
  compensation attribution, and manual per-bus fader overrides). The "Duplicate
  for DAW" context menu action creates additional manifest entries sharing the
  same output file with `-[N]` suffixed track names. Session assembly runs
  asynchronously via `SessionAssemblyWorker`, with weighted stage progress that
  auto-hides after completion.
- Waveform worker cancellation & multi-track preview — `WaveformLoadWorker`
  and `SpectrogramRecomputeWorker` carry a `threading.Event` cancellation flag
  checked between expensive phases so switching tracks avoids stale work.
  In Phase 1, selecting multiple tracks shows an immediate peak preview across
  scrollable lanes (`40 px` minimum lane height) while full audio loads in the
  background, queues Spacebar playback (`pending_play`) if pressed before audio
  is ready, and mixes mono/multichannel tracks using the configured
  `monitor_pan_law_db` (`-3 dB`, `0 dB`, or `-6 dB`) with a uniform `-1.0 dBFS`
  peak trim. `WaveformPanel` can also be detached into a floating window
  (`waveform/detach.py`) that follows the active phase tab across Phases 1–3.
- Auto-Group — the analysis toolbar includes an "Auto-Group" button
  (right-aligned, next to Prepare). When clicked, it reassigns all OK tracks
  to groups based on the active group preset's keyword matching rules (using
  `matches_keywords()` from `utils.py`). Tracks are matched against each
  group's patterns in order; unmatched tracks are unassigned. A confirmation
  dialog shows the track count before proceeding. After assignment, the
  analysis table, setup table, and group combos are refreshed. The fader
  table in the report is also rebuilt to reflect the new groupings.
- DAW readiness & error handling — when template validation or transfer
  fails (for example, a missing template file or destination error), the GUI
  surfaces an inline recovery banner / dialog with the actionable error while
  keeping toolbar controls available for retry.
- Config refresh before assembly/prepare — `SessionAssemblyController._do_transfer`
  and `AnalysisPrepareController.prepare` refresh `session.config` from
  `self._state.flat_config()` before starting the worker, ensuring that
  processor or DAW setting changes made in the session Config tab after
  analysis take effect immediately.
- The GUI contains zero analysis, detection, processing, or DSP logic —
  all analysis runs through `sessionpreplib` via `AnalyzeWorker`.

### 18.5 Persistent Configuration (`sessionprep.config.json`)

The GUI stores all settings in a JSON config file in the OS-specific user
preferences directory:

| OS      | Path                                                                              |
|---------|-----------------------------------------------------------------------------------|
| Windows | `%APPDATA%\sessionprep\sessionprep.config.json`                                   |
| macOS   | `~/Library/Application Support/sessionprep/sessionprep.config.json`               |
| Linux   | `$XDG_CONFIG_HOME/sessionprep/sessionprep.config.json` (defaults to `~/.config/`) |

Four-section format — separates global settings from named presets:

```json
{
    "app": {
        "scale_factor": 1.15,
        "_scale_factor_default_version": 2,
        "report_verbosity": "normal",
        "phase1_output_folder": "sp_01_tracklayout",
        "phase2_output_folder": "sp_02_prepared",
        "peak_cache_folder": "sp_peaks",
        "monitor_pan_law_db": "-3",
        "spectrogram_colormap": "magma",
        "spectrogram_freq_scale": "log",
        "invert_scroll": "default",
        "setting_help_detached": false,
        "detector_help_detached": false,
        "default_project_dir": "",
        "active_config_preset": "Default",
        "active_group_preset": "Default"
    },
    "colors": [
        { "name": "Guardsman Red", "argb": "#ffcc0000" },
        { "name": "Dodger Blue Light", "argb": "#ff3399ff" },
        "..."
    ],
    "config_presets": {
        "Default": {
            "analysis": { "window": 400, "stereo_mode": "avg", "..." : "..." },
            "detectors": {
                "clipping": { "clip_consecutive": 3 },
                "dc_offset": { "dc_offset_warn_db": -40.0 },
                "...": "..."
            },
            "processors": {
                "bimodal_normalize": { "target_rms": -18.0, "target_peak": -6.0, "max_gain_db": 24.0, "force_peak": "" }
            },
            "daw_processors": {
                "protools": { "protools_enabled": true },
                "...": "..."
            },
            "presentation": {
                "show_clean_detectors": false
            }
        }
    },
    "group_presets": {
        "Default": [
            { "name": "Kick", "color": "Guardsman Red", "gain_linked": true, "strip_silence": true, "daw_target": "Kick" },
            { "name": "Snare", "color": "Dodger Blue Light", "gain_linked": true, "strip_silence": true, "daw_target": "Snare" },
            "..."
        ]
    }
}
```

- `app` — global application settings (HiDPI scale, colormap, monitor pan law,
  scroll direction, default project directory, active preset names, Phase 1/2
  output folder names, peak cache folder, Pro Tools Track Heights presets); not
  consumed by the analysis pipeline
- `colors` — global color palette (name + ARGB hex pairs), referenced
  by group presets
- `config_presets` — named config presets, each containing five
  sub-sections: `analysis`, `detectors`, `processors`, `daw_processors`,
  `presentation`. `app.active_config_preset` selects the initial preset
  for new projects. Each open project has its own selection under Phase 2
  Config.
- `group_presets` — named group presets (lists of track group dicts
  with name, color, gain-linked, strip-silence opt-in, and daw-target).
  Managed via the Preferences dialog (Global → Groups) and the Phase 2 Groups tab.

Session-specific values (`group`, `anchor`) are not stored in the config file — they are per-session and saved in session project files.

Config presets vs. session config:

Config presets define the defaults for analysis parameters, detector
thresholds, processor targets, and DAW processor settings. A session stores
the selected preset name and explicit overrides keyed by field, such as
`daw_processors.protools.protools_project_dir`. `resolve_session_config()`
overlays those values on the current preset. The GUI renders the effective
fields, and `WorkspaceState.flat_config()` flattens that model for workers. An edit that
equals the preset still records an override. A generated field reset in
Phase 2 removes that override and reloads the value from the selected preset.
It uses the same effective-change routing as a field edit. The per-field
reference text, tooltip, and change markers draw on the selected preset.
Global Preferences field resets use the built-in defaults.

Session files store `session_config_overrides` as optional metadata alongside
the resolved `session_config` snapshot. Interactive reopen resolves inherited
fields again. When reading a legacy snapshot, saved values that differ from
the selected preset become overrides. Queued transfers use the resolved
snapshot captured at enqueue time. Loading a saved batch validates the entire
list before replacing or appending items. A transfer saved while running
reopens as Failed with an interruption message and can be retried. File
exports check for an existing destination before starting a queued transfer.

Lifecycle:

1. On first launch, `build_defaults()` creates the file with all built-in
   defaults from every component's `config_params()`. A "Default" config
   preset and "Default" group preset are created.
2. On subsequent launches, the file is deep-merged with current defaults
   (forward-compatible for new keys/detectors). Legacy flat-format configs
   are migrated to the four-section structure by `_migrate_legacy_config()`.
3. If the file is corrupt, it is backed up as `*.bak` and reset to defaults.
4. `resolve_config_preset(config, name)` retrieves a named preset, merged
   with defaults. `flatten_structured_config()` converts a preset into a
   flat key-value dict for the pipeline and `AnalyzeWorker`.
5. The Preferences dialog provides a two-tab UI for editing all settings.
   Saving refreshes the active project's inherited fields. Effective DAW
   changes rebuild the Phase 3 processors, and display changes refresh the
   reports. Analysis changes take effect on the relevant rerun. An in-flight
   Create uses the settings selected and validated when it started.

The CLI is not affected by this file — it continues to use its own
`default_config()` + command-line arguments.

### 18.6 Waveform Peak Cache

Waveform rendering uses a pre-computed peak mipmap cache (similar to
Cubase/Reaper `.peaks` files) to avoid raw-sample downsampling on
every paint. The cache is built eagerly in the background and persisted to disk
as binary `.peaks` files in `sp_peaks/by-source/`. A digest of the relative
audio path, including its extension, distinguishes equal basenames while
allowing a project folder to move. Older stem-only entries are rebuilt on demand.

Architecture:

![Waveform Peak Cache](diagrams/waveform-peak-cache.png)

File format (`SPK1`):

| Field          | Size    | Description                           |
|----------------|---------|---------------------------------------|
| Magic          | 4 bytes | `SPK1`                                |
| Version        | 2 bytes | Format version (currently 1)          |
| Channels       | 2 bytes | Number of audio channels              |
| Samplerate     | 4 bytes | Source file sample rate                |
| Total samples  | 8 bytes | Source file total sample count         |
| Source mtime    | 8 bytes | Source file modification time (epoch)  |
| Num levels     | 2 bytes | Number of mip levels                  |
| *(per level)*  |         |                                       |
| Samples/bin    | 4 bytes | Resolution of this mip level          |
| Num bins       | 4 bytes | Number of bins in this level          |
| Data           | varies  | `float32[n_bins × channels × 2]` (min/max) |

Four mip levels at 256, 1024, 4096, and 16384 samples/bin. A 5-minute stereo
48 kHz file produces ~1.2 MB of peak data total.

Integration points:

- `settings.py` — `peak_cache_folder` default (`"sp_peaks"`), added to
  `skip_folders` so the cache directory is not scanned as audio content.
- `analysis/persistence_controller.py` — `start_peak_build()` triggered via
  `AnalysisPrepareController.peak_build_requested` after Phase 1/2 completion
  and during session restore. Maintains `state.peak_cache` dict
  (normalized absolute source path → `PeakData`). Reopening queues original
  inputs and routed files in one job. Queued deliveries identify their job
  explicitly. Worker cleanup runs in `clear_workspace()`.
- `topology/controller.py` — injects `PeakData` into the Phase 1 waveform display
  via `set_peak_data()` after `set_precomputed()` (supporting single-track and
  multi-track selections). Passes `peaks_dir` to `TopologyApplyWorker` so output
  files get cached during Apply.
- `detail/controller.py` — injects `PeakData` into the Phase 2 waveform display
  after `set_precomputed()`.
- `analysis/worker.py` — `TopologyApplyWorker` builds and saves `.peaks` files
  immediately after writing each output file.
- `waveform/renderer.py` — `_build_peaks()` uses vectorized `query_peaks_fast()`
  when `PeakData` is available, falling back to raw-sample downsampling otherwise.

Staleness: Each `.peaks` file stores the source file's `mtime`. On load,
`load_peaks()` compares the stored mtime against the current source file; stale
caches return `None` and are silently rebuilt.

Instant Preview Mode (`set_preview_mode`):
To avoid visual delay while large audio files load from disk, the UI uses an
Instant Preview Mode. When a track (or multi-track selection in Phase 1) has a
valid `.peaks` cache, `WaveformWidget` initializes placeholder channels and
renders the cached peak mipmaps right away. In parallel, background workers load
the full audio data and replace the placeholders once ready to enable
spectrograms, RMS envelopes, and audio playback. If a peak cache finishes
building while audio is still loading, the cache is pushed immediately so the
waveform renders without waiting.

### 18.7 Strip Silence Engine & Phase 3 Live Preview

Non-destructive Strip Silence is shared across all 7 offline DAW processors (Pro Tools, Cubase / Nuendo, Fender Studio Pro, Logic Pro, REAPER, Ardour, and DAWproject), layered cleanly across library DSP, DAW writers, and a dedicated Phase 3 preview controller (zero Strip Silence UI in Phase 2):

- Pure DSP (`sessionpreplib/strip_silence.py`): Computes a compact 1 ms channel-linked `StripPeakEnvelope` in bounded streaming chunks (`compute_peak_envelope`, `compute_peak_envelope_for_file`) and vectorized subclip intervals (`compute_strip_regions_from_envelope`), plus `resolve_track_strip_decision` and `default_group_strip_silence`.
- Cross-DAW non-destructive export (`daw_processors/*.py`): Each DAW processor emits native non-destructive subclips with boundary micro-fades referencing a single staged/deduplicated source WAV (Pro Tools parent/child clips via `ptxlib`, Cubase audio events via `cprlib`, Studio Pro `AudioEvent` subclips via `songlib`, Logic Pro subclip regions, REAPER `<ITEM>` subclips, Ardour `<Region>` subclips, and DAWproject nested `<Clips><Clip>` subclips).
- Phase 3 Preview & Preferences GUI (`sessionprepgui/daw/strip_bar.py`, `strip_controller.py`, `strip_multi.py`, `gap_mode_selector.py`, `waveform/widget.py`, `waveform/panel.py`): `StripSilencePreviewController` manages a bounded LRU envelope cache (`OrderedDict`, max 64, keyed by `(filepath, st_mtime_ns)`), generation-guarded background workers (`_StripEnvelopeWorker`, `_Phase3AudioWorker`, `WaveformLoadWorker`), live single- and multi-track `WaveformWidget` overlays (`set_strip_silence_overlay`), 3-way stripped-gap playback (`Play | Stop | Skip` via `next_kept_playback_sample`), and dotted `session_overrides` defaults without mutating global Preferences.

### 18.8 Pro Tools Utils (PTSL Companion Window) & Report Actions

- Pro Tools Utils (`sessionprepgui/daw_tools/protools/`): A standalone utility window (`Tools → Pro Tools Utils…`) that manages an isolated PTSL worker process (`worker_client.py` / `worker_process.py`) to connect to a running Pro Tools session. It hosts the Color Picker tab (`color_tool.py`, applying SessionPrep palette colors via CIE L\*a\*b\* perceptual matching) and the Track Heights tab (`track_height_tool.py`, named presets stored under `app.protools_track_height_presets`). At first show, Pro Tools Utils uses `0.82 * 2 / 3` of available width when the full monitor aspect ratio is at least 2:1, and `0.82` on standard displays; centering, resizing, and content-fitted height are preserved.
- Detector finding Actions (`Visualize` / `Help`): Prepared once with each File report (`Visualize` is offered only for valid in-bounds `IssueLocation` samples/channels and nonempty labels; `Help` stays independent). `ReportBrowser.visualizeRequested` dispatches cached links, `TrackDetailController` revalidates session/track/generation/relevance before applying the detector's overlays, expanding the panel, and fitting the timeline without altering RMS/marker toggles or Help. Worker-identity guards discard stale waveform/audio callbacks, and missing/read-error previews clear loading with a status-bar retry hint.

---

## 19. Layer Overview

![Architecture Layers](diagrams/architecture-layers.png)

```
SessionQueue                          manages N jobs, priority-ordered
  +-- SessionJob                      one session dir + config + status
       +-- Pipeline                   configured per-job via factory
            |-- analyze_phase1/2()    -> TrackDetectors (topo-sorted)
            |                         -> SessionDetectors
            |-- plan()                -> AudioProcessors (priority-sorted)
            |                         -> Group levelling + fader offsets
            |-- prepare()             -> Apply per-track repairs/processors, write to output dir
            |                         -> Respects processor_skip, sets prepare_state
            +-- execute()             -> AudioProcessors.apply() + file write (CLI)

DawProcessor (orchestrated by GUI, outside Pipeline)
  |-- check_connectivity()            -> verify template & destination readiness
  |-- fetch(session)                  -> read template folder/routing state into session.daw_state
  |-- transfer(session)               -> write new DAW project across all 7 offline targets
  |                                   -> auto-routes ready unity-gain repaired WAVs when active
  |-- sync(session)                   -> incremental delta hook
  +-- execute_commands(session, cmds) -> ad-hoc command dispatch
```

### 19.1 Offline Documentation Diagrams

Documentation diagrams live as Mermaid sources in `docs/diagrams/*.mmd` alongside committed high-DPI PNGs rendered offline via `@mermaid-js/mermaid-cli` (`mmdc`, discovered locally or via `npx`):

```bash
# Re-render all docs/diagrams/*.mmd -> *.png
uv run python scripts/generate_diagrams.py

# Verify every .mmd file has a non-empty .png companion
uv run python scripts/generate_diagrams.py --check
```

---

## 20. Code Quality & Automated Architecture Guardrails

The unit test suite (`tests/unit/test_architecture_boundaries.py`) and static
tools (`ruff`, `mypy`) enforce the following engineering invariants on every
change:

1. Function size and parameter plumbing: Production functions/methods in
   `sessionpreplib/`, `sessionprepgui/`, `sessionprep.py`, and
   `sessionprep-gui.py` must stay at ≤ 80 physical lines (target ≤ 60), and
   internal helpers (`_*`, non-dunder) must take ≤ 9 parameters (target ≤ 8,
   excluding `self`/`cls`). Bundle shared helper context/options into small
   frozen dataclasses instead of threading wide parameter lists across call
   layers.
2. Package-wide static typing & structured payloads: `[tool.mypy] files` in
   `pyproject.toml` covers entire package roots (`sessionpreplib`,
   `sessionprepgui`, `sessionprep.py`) with zero per-file allowlists and zero
   errors. Cross-module payloads use typed dataclasses or `TypedDict` contracts
   (such as `RmsMeasurementKey`, `NormalizationData`, `ProToolsDawState`,
   `DawprojectDawState`, and `PatchSummary`) rather than ad-hoc string-keyed
   dictionaries or `getattr()` on known models.
3. Domain naming alignment: Internal modules, classes, and theme tokens
   track the active domain design (`PeakCappedRmsProcessor` in
   `peak_capped_rms.py`, `FILE_COLOR_PEAK_CAPPED` / `FILE_COLOR_RMS_TARGET`),
   while backward compatibility for persisted config/session/JSON IDs (such as
   `"bimodal_normalize"`) is isolated strictly to ID constants and migration /
   deserialization boundaries.
4. Focused, behavior-named unit tests: Unit test functions in
   `tests/unit/test_*.py` must stay ≤ 120 lines, be named after the
   behavior or invariant verified (never review rounds), and reserve mocks for
   true external boundaries (Pro Tools Utils PTSL IPC, audio devices, Qt modals,
   filesystem fault injection) rather than lightweight internal models.
5. Layering & acyclicity: `sessionpreplib` has zero GUI/CLI imports and an
   acyclic internal import graph; `sessionpreplib.ptx` stays a thin facade and
   Signal Flow adapter over `ptxlib` (whose own internal layering is enforced
   in `ptxlib`); `SessionPrepWindow` composes controllers without mixins; and
   `QThread` subclasses never shadow `QThread.finished`.
