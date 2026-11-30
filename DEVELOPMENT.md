# SessionPrep — Architecture

This document describes the implemented architecture of the SessionPrep library.
It serves as the authoritative reference for the codebase.

The goal is to extract all detection, analysis, and processing logic from the
monolithic `sessionprep.py` into a reusable library (`sessionpreplib`) that can
be consumed by a CLI app, a GUI app, or any other frontend without code
duplication.

> **Note:** The `ptsl/` folder is not part of this architecture and should be
> disregarded.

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
13. [Rendering](#13-rendering)
14. [Schema Versioning](#14-schema-versioning)
15. [Error Isolation Strategy](#15-error-isolation-strategy)
16. [Validation Layer](#16-validation-layer)
17. [CLI App (`sessionprep.py`)](#17-cli-app-sessionpreppy)
18. [GUI App (`sessionprep-gui.py` / `sessionprepgui/`)](#18-gui-app-sessionprep-guipy--sessionprepgui)
19. [Migration Notes](#19-migration-notes)

---

## 1. Development Setup

This project uses [uv](https://docs.astral.sh/uv/) for dependency management,
virtual environments, and Python version management. All configuration lives in
`pyproject.toml` (PEP 621).

### 1.1 Prerequisites

- **Python 3.13** (uv can install this for you)
- **uv** — install via:
  ```
  # Windows (PowerShell)
  powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

  # macOS / Linux
  curl -LsSf https://astral.sh/uv/install.sh | sh
  ```

### 1.2 Setting Up the Environment

```bash
# Clone the repository
git clone <repo-url>
cd sessionprep

# Create virtual environment and install all dependencies (core + dev)
uv sync
```

`uv sync` reads `pyproject.toml`, creates `.venv/`, installs all dependencies
(including the dev group), and generates `uv.lock` for reproducible installs.

### 1.3 Running the CLI

```bash
# Via uv (recommended during development)
uv run python sessionprep.py <directory> [options]

# Or activate the venv and run directly
# Windows:
.venv\Scripts\activate
python sessionprep.py <directory> [options]

# macOS/Linux:
source .venv/bin/activate
python sessionprep.py <directory> [options]
```

### 1.4 Running Tests

```bash
uv run pytest
uv run pytest --cov=sessionpreplib    # with coverage
```

Pro Tools volume automation is temporarily disabled through
`ptsl_helpers.VOLUME_AUTOMATION_ENABLED`. The opt-in test can verify the
retained sample-zero write when the feature is enabled and the host permits
the command. Run it with Pro Tools open and all sessions closed.

```bash
uv run pytest -q -ra tests/integration/test_ptsl_live.py --ptsl-live -k sample_zero
```

The test skips before connecting while the feature is disabled. On an enabled
build, it also skips if the host rejects access. If the write succeeds and
readback is restricted, run with
`--basetemp` set to a fresh scratch directory. Reopen the saved test `.ptx`
from that directory, show the `Sample Zero` track's Volume automation lane in
the Edit window, and check the point at sample 0. Set the track to Read and
play from sample 0 to verify −6.0 dB on its fader in the Mix window. [Pro Tools Reference Guide](https://resources.avid.com/SupportFiles/PT/Pro_Tools_Reference_Guide_2026.11.pdf)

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
# Install a specific Python version
uv python install 3.12

# Pin the project to a version
uv python pin 3.12
```

### 1.9 Logging

SessionPrep uses Python's standard `logging` module with a rotating log file
and optional stderr output. Logging is configured once at startup via
`sessionpreplib.logging_setup.setup_logging()`.

**Log file location** — `sessionprep.log` in the OS-specific config directory:

| Platform | Path                                                              |
|----------|-------------------------------------------------------------------|
| Windows  | `%APPDATA%\sessionprep\sessionprep.log`                           |
| macOS    | `~/Library/Application Support/sessionprep/sessionprep.log`       |
| Linux    | `$XDG_CONFIG_HOME/sessionprep/sessionprep.log` (default `~/.config/`) |

The log file uses a `RotatingFileHandler` (5 MB max, 3 backups) and always
appends across sessions. A stderr handler is added automatically when a
terminal is attached.

**Log level** is controlled via the `SP_LOG_LEVEL` environment variable:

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

SessionPrep uses **Nuitka** for creating standalone executables.
The build metadata is centralized in `build_conf.py`.

### Manual self-hosted CI

Nuitka is the only supported executable builder. The Actions page offers
`00 Full - All Platforms`, individual Windows/Linux architecture workflows, and
macOS with an architecture selector. Every build is manually triggered.
All Platforms alone creates unpublished tag-release or per-branch preview drafts;
Debug builds and individual platforms attach artifacts only to their run.
Notarization is an optional checkbox, default off even for tags.
The release step logs asset filenames and retries transient uploads on the
provisional draft. It retires the previous draft after verifying the full set.

See [the build workflow guide](packaging/github/README.sessionprep.md) for the
hardware dependency lanes, runner prerequisites, adaptive Windows installer,
persistent macOS signing, artifact validation and conditional release credentials.

`uv run python build_nuitka.py all --debug` retains native symbols and build
reports and attaches Windows GUI console diagnostics. It does not enable Nuitka's
compiler-internal self-check mode. `--build-version` supplies the validated common
CI version to both targets; normal local builds retain automatic Git resolution.
The central version helper supports arbitrary branch names using the nearest
reachable version tag and commit identity, ignoring technical preview tags.

Windows CI enables Nuitka's `--low-memory` mode for both CLI and GUI, in Debug and
Release builds. It limits C compilation to one job and reduces peak memory use
at the cost of longer builds; Windows x64 overrides the job count with `--jobs 4`
(`WINDOWS_PARALLEL_JOBS` in `packaging/github/build.py`) because warm-cache builds
are dominated by clcache lookups. Native CI builds use stable per-platform build
and environment folders so ccache/clcache hit across runs; see
`packaging/github/README.sessionprep.md`. Local builds can opt in with
`uv run python build_nuitka.py all --low-memory [--jobs N]`. See
[Nuitka's memory guidance](https://nuitka.net/user-documentation/common-issue-solutions.html#memory-issues-and-compiler-bugs).

Windows ARM64 builds retain `scipy.integrate._lebedev` as embedded Python bytecode
using Nuitka's `--noinclude-custom-mode=scipy.integrate._lebedev:bytecode` option.
Native ARM64 MSVC can exhaust its heap compiling this module's large generated
C file even with one compiler job. The policy lives in `build_conf.py` and applies
to CLI and GUI, Debug and Release, including local builds. The module remains
available; SciPy signal processing and its native extensions remain included.
Other platforms retain their normal compilation policy.

macOS helpers use uv-managed CPython 3.13 for each selected architecture,
validating the executable before signing or dependency setup. ARM64 and Intel
builds remain sequential and use separate virtual environments. Python setup
uses the runner account's cache rather than a privileged installer. Preinstalled
interpreters can be selected per architecture; see
[macOS Python setup](packaging/macos/README.md#ci-python-interpreters).

Windows helpers honor an explicit `CI_PYTHON` and reject an invalid override.
Otherwise they check each `python.exe` on PATH, then standard CPython 3.13
machine/per-user installer locations (including `Python313-arm64`). Selection
requires Python 3.13 with the matching interpreter platform before MSVC activation
and dependency setup. For custom locations, set `CI_PYTHON` to the executable;
restart the runner service after changing its environment. Artifact suffixes
also follow the interpreter architecture, including x64 Python on ARM64.
Windows cleanup runs through PowerShell even after native validation fails;
it can use the existing Python from PATH without requiring Git Bash setup.

Installer packaging supports Inno Setup 6 and 7. Prefer `ISCC_PATH` with the
full compiler path (for example, `C:\Program Files\Inno Setup 7\ISCC.exe`).
The legacy `ISCC` variable, PATH, and standard machine/per-user locations are
also supported. An invalid explicit path fails immediately. Run
`python packaging/windows/build_installer.py check` to verify the compiler
available to the current account before building.

The dev-only PyYAML dependency supports semantic workflow tests. Before any
platform starts building, the checks job runs the non-live suite, including
offline integration tests, and reports skips and the 15 slowest test phases.
Reproduce it with `uv run --frozen --all-extras pytest -m "not ptsl_live" --durations=15 -rs`.
Each platform also exercises the compiled executables after packaging and before upload.
The manual **Check fresh installs and DSP performance** job tests isolated
wheel and source installs and records timing and work counts separately.
GUI tests that own a main window or Preferences dialog use
`dispose_window` from `tests/unit/qt_helpers.py` at teardown. Closing a Qt
window can leave its children alive for later application-wide style changes.

`actionlint` uses `.github/actionlint.yaml`
for existing custom runner labels; its narrow queue-property exception covers
GitHub's newer `queue: max`, which is independently checked by workflow tests.
Native installer fixture tests compile all three Inno variants when Inno Setup
is available; they never install or execute their payloads. Live runner, signing,
notarization and installation/upgrade validation require manually initiated runs.

Platform-dependent unit tests must select the platform they exercise explicitly.
The Pro Tools template-cache tests run the same cache assertions for Windows and
macOS on any test host, plus a Linux case for bypassing native template caches.
They use fake PTSL engines and do not require Pro Tools to be running.

### 2.1 Centralized Metadata (`build_conf.py`)

All build metadata—target entry points, asset paths, platform-specific names,
and library exclusion rules—is defined in `build_conf.py`. This keeps target
configuration consistent and maintains strict dependency hygiene, for example
ensuring `rich` is never bundled with the GUI.

### 2.2 Nuitka Build

The `build_nuitka.py` script uses Nuitka to transpile the Python code into C
and compile it to a native machine-code binary. This results in faster startup
times and better performance, at the cost of significantly longer compilation
times.

```bash
# Build both CLI and GUI
uv run python build_nuitka.py all

# Build CLI only
uv run python build_nuitka.py cli

# Build GUI only
uv run python build_nuitka.py gui

# Clean cache before building
uv run python build_nuitka.py --clean all
```

Output goes to `dist_nuitka/`.

### 2.3 Platform Suffixes

Each executable name includes a platform and architecture suffix generated
automatically by `build_conf.py`:

| Platform    | CLI output filename       | GUI output filename           |
|-------------|---------------------------|-------------------------------|
| Windows x64 | `sessionprep-win-x64.exe` | `sessionprep-gui-win-x64.exe` |
| macOS ARM   | `sessionprep-macos-arm64` | `sessionprep-gui-macos-arm64` |
| macOS Intel | `sessionprep-macos-x64`   | `sessionprep-gui-macos-x64`   |
| Linux x64   | `sessionprep-linux-x64`   | `sessionprep-gui-linux-x64`   |
| Linux ARM64 | `sessionprep-linux-arm64` | `sessionprep-gui-linux-arm64` |

**Note on macOS:** GUI builds always use `onedir` mode (producing a `.app`
bundle) because `--onefile` + `--windowed` is deprecated in both engines for
macOS GUI apps. The scripts automatically zip the `.app` bundle for
distribution.

**Prerequisites for GUI builds:** GUI dependencies must be installed:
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

- In GitHub Actions source checkouts, the resolver uses the built-in
  `GITHUB_REF_TYPE` and `GITHUB_REF_NAME` after matching the full `GITHUB_SHA`
  against the checkout. A tag must also resolve locally to that commit.
  This works during the first isolated package installation in a detached
  checkout, before the build-metadata command has run. Invalid CI identity
  fails rather than reusing stale generated or installed metadata.
- For local source checkouts, a valid exact tag supplies the normalized
  PEP 440 version.
- Version-named branches retain their base and append a development suffix,
  for example `0.3.5.dev0+gb2f7cf6`. Other branches use the nearest reachable
  valid version tag, commit distance and hash, or base `0.0.0` without an ancestor.
- Source archives can use generated metadata. Compiled/frozen apps use generated
  or installed metadata and never invoke Git, including in a CI environment.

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
sudo dnf install gcc patchelf ccache libatomic-static
```

- **`gcc`**: The C compiler.
- **`patchelf`**: Required by Nuitka to modify RPATHs in standalone binaries.
- **`ccache`**: Speeds up recompilation. Optional for local Nuitka builds;
  required by the self-hosted CI helpers to retain compiler caching.
- **`libatomic`**: Required for linking NumPy extensions statically on some architectures/compilers.
- **PortAudio runtime**: Required by `sounddevice` when importing the GUI and
  running GUI unit tests. On Ubuntu/Debian install `libportaudio2`; Python package
  installation alone does not supply it on Linux. Provision it in each Linux
  runner image, then rebuild/recreate the containers; no audio device is needed
  for the build-helper library-load preflight.

The Linux CI helper checks `gcc`, `ccache`, `patchelf` and `nfpm` together and
reports all missing commands before starting Nuitka. Install nFPM separately
using [its official guide](https://nfpm.goreleaser.com/docs/install/); the Ubuntu
package list above does not provide it. The [workflow guide](packaging/github/README.sessionprep.md#runner-prerequisites)
contains the runner-image package list and image-build validation command.

### 2.7 Project Structure for Packaging

| File                   | Purpose                                                     |
|------------------------|-------------------------------------------------------------|
| `pyproject.toml`       | Package metadata, dependencies, build config, entry points  |
| `uv.lock`              | Lockfile for reproducible dependency resolution             |
| `build_conf.py`        | Shared build metadata and isolation rules (Source of Truth) |
| `build_nuitka.py`      | Nuitka automation (optimized builds)                        |
| `sessionprep.py`       | Thin CLI entry point                                        |
| `sessionprep-gui.py`   | Thin GUI entry point                                        |

### 2.5 Dependencies

| Package       | Type           | Used by                                                                                                    |
|---------------|----------------|------------------------------------------------------------------------------------------------------------|
| `numpy`       | Runtime        | `sessionpreplib` (DSP, array ops)                                                                          |
| `soundfile`   | Runtime        | `sessionpreplib/audio.py` (WAV I/O, bundles libsndfile)                                                    |
| `scipy`       | Runtime        | `sessionpreplib/audio.py` (subsonic STFT analysis), `sessionpreplib/spectrum.py` (preview spectra) |
| `rich`        | Runtime        | `sessionprep.py` (CLI rendering: tables, panels, progress)                                                 |
| `PySide6`     | Optional (gui) | `sessionprepgui` (Qt widgets, main window, waveform)                                                       |
| `sounddevice` | Optional (gui) | `sessionprepgui/detail/playback.py` (audio playback via PortAudio)                                         |
| `py-ptsl`     | Optional (gui) | `sessionpreplib/daw_processors/protools.py` (Pro Tools Scripting SDK gRPC client)                          |
| `dawproject`  | Optional (gui) | `sessionpreplib/daw_processors/dawproject.py` (DAWproject file format library)                             |
| `pytest`      | Dev            | Test runner                                                                                                |
| `pytest-cov`  | Dev            | Coverage reporting                                                                                         |

Core runtime dependencies (`numpy`, `soundfile`, `scipy`) are declared in
`[project].dependencies`. GUI-only dependencies (`PySide6`, `sounddevice`)
are declared as optional under `[project.optional-dependencies].gui`.

SoundFile 0.14.0 or newer is required for its Windows ARM64 wheel, which includes
`_soundfile_data/libsndfile_arm64.dll`. Earlier pure-Python ARM64 installs require
a separate native libsndfile installation. The frozen lockfile includes native
SoundFile wheels for all six build targets; use it rather than installing an
older version globally. Nuitka's built-in `_soundfile_data` rule includes the
bundled library. See the [SoundFile 0.14.0 release](https://github.com/bastibe/python-soundfile/releases/tag/0.14.0).
Install with `pip install .[gui]` or `uv sync` (which installs all groups
by default).

---

## 3. Package Layout

```
sessionpreplib/
    __init__.py                  # Public API surface (re-exports __version__)
    _version.py                  # Single source of truth for version number
    models.py                    # All dataclasses + enums (incl. IssueLocation)
    config.py                    # Preset load/save/merge + config validation
    audio.py                     # Audio I/O + cached DSP utilities
    chunks.py                    # WAV/AIFF chunk I/O (read, write, remove, identify)
    utils.py                     # Keyword matching, group assignment, sort key
    events.py                    # EventBus
    detector.py                  # TrackDetector / SessionDetector ABCs
    processor.py                 # AudioProcessor ABC + priority bands
    pipeline.py                  # 3-phase orchestrator + validation
    logging_setup.py             # Centralized logging config (RotatingFileHandler, SP_LOG_LEVEL)
    queue.py                     # SessionQueue / SessionJob
    rendering.py                 # Diagnostic summary builder + PlainText renderer
    topology.py                  # TopologyMapping, TopologyEntry, TopologySource, ChannelRoute,
                                 #   build_default_topology(), rebuild_transfer_manifest(), validate_topology()
    detectors/
        __init__.py              # Exports all detectors; provides default_detectors()
        silence.py               # SilenceDetector
        clipping.py              # ClippingDetector
        dc_offset.py             # DCOffsetDetector
        stereo_compat.py         # StereoCompatDetector (correlation + mono folddown)
        dual_mono.py             # DualMonoDetector
        one_sided_silence.py     # OneSidedSilenceDetector
        subsonic.py              # SubsonicDetector
        tail_exceedance.py       # TailExceedanceDetector (depends on silence)
        format_consistency.py    # FormatConsistencyDetector (session-level)
        length_consistency.py    # LengthConsistencyDetector (session-level)
    processors/
        __init__.py              # Exports all processors; provides default_processors()
        peak_capped_rms.py       # PeakCappedRmsProcessor (Peak-Capped RMS, persisted id="bimodal_normalize")
        mono_downmix.py          # MonoDownmixProcessor (stub)
    daw_processors/
        __init__.py              # Exports all DAW processors; provides default_daw_processors()
        protools.py              # ProToolsDawProcessor — Pro Tools offline Fetch + PTSL/offline backend dispatch
        protools_ptx.py          # Pro Tools .ptx routing, cleanup (folders/VCAs/orphaned Auxes), & post-close patching
        protools_ptx_media.py    # Offline Pro Tools session folder & Audio Files/ BWF/UMID WAV staging (streaming copy/SRC, RIFF validation, rollback)
        protools_ptx_offline.py  # Offline Pro Tools creation runner bridging ProToolsCreationPlan, media stager & .ptx writer
        protools_ptx_plan.py     # Declarative backend-agnostic ProToolsCreationPlan builder (tracks, routing, colors, signal flow)
        protools_ptx_preview.py  # Offline .ptxt template folder/topology inspection & Signal Flow preview engine
        ptsl_connection.py       # PTSL engine connection & host-readiness helpers
        ptsl_helpers.py          # PTSL command wrappers, signalpath calibration & track/batch utilities
        dawproject.py            # DawProjectDawProcessor — self-contained .dawproject archive generation & staging
        dawproject_vst3.py       # Pure-Python VST3 .vstpreset codec, donor selection & XSD Slot 1 Trim XML helper
        dawproject_signal_flow.py # DAWproject XML->MixerSession adapter, offline preview, bus patching & submix pruning
    signal_flow/
        __init__.py              # Public DAW-agnostic signal-flow DAG, staging-math & Trim-codec exports
        models.py                # HostGainLimits, MixerSession/Track/Insert/Send, TrimPluginInfo, SignalFlowGraph
        trim_codecs.py           # Format-agnostic TrackControl DGCT JSON & Protility VC2! XML codecs + donor selection
        math.py                  # Pan law, float64 buffer normalization/measurement, bus gain math & resolve_track_staging()
        analysis.py              # Balance validation, pre-fader send caveats, path tracing & semantic-tier DAG layout
        solver.py                # DAW-agnostic DAG reconstruction, float64 summing & recursive multi-stage bus staging
    ptx/
        __init__.py              # Crisp public .ptx parser, 5-layer API, typed patchers, offline writer & signal-flow exports
        lowlevel.py              # Low-level Z-chunk serializers, binary mutators, blueprints & 0x0002 index AST primitives
        codec.py                 # Vectorized 4 KB rolling-XOR decrypt/encrypt, Z-chunk traversal, 0x46 control curves, zero-copy 0x0002 validation/shifting
        models.py                # Dataclasses, PtxError/PtxNotFoundError hierarchy, typed patch models, automation evaluators, protocols & constants
        _document.py             # Shared decrypted PtxBuffer, mixer strip iteration, static 0x260A patching, chunk assembly & pair validation
        timeline.py              # PtxTimeline & PtxBarBeat (samples/seconds/ticks/bars|beats/timecode, tempo/meter/marker queries)
        arrangement.py           # ResolvedAudioEvent/MidiEvent/VideoEvent joiners (fades, compounds, loops, overlap trimming)
        queries.py               # Track/folder/group/VCA/insert/audio-file queries, effective mix-state evaluation & PtxSessionAudit
        plugin_controls.py       # Avid stock AAX parameter decoders (EQ3 7-Band/1-Band, Dyn3 Comp/De-Esser/ExpGate) & automation tapers
        parser.py                # Unified PtxSession v10+ binary reader facade & high-level delegation methods
        parser_mixer.py          # Mixer strips, automation lanes, 0x2015 metadata, AAX plugin states/automation & ARA2 parsers
        parser_timeline.py       # Session start TC, tempo/meter/markers, audio trees, clips/warp/fades/compounds, MIDI & video parsers
        plugin_trim.py           # Validated AAX Slot A trim reader/patcher & 0x2625->0x2616 auto-insert (delegates payload codecs to signal_flow)
        patcher.py               # Core .ptx patchers (No Input, 0x2637 Clip Gain, faders, groups/VCAs, Slot A trims, atomic file helper)
        patch_session.py         # Session-level patchers (0x1028/0x204D/UI settings via PtxSessionSettings, 0x2030 markers add/delete)
        patch_tracks.py          # Track-level patchers (track states/timebase via PtxTrackStatePatch, UUID-matched track renames)
        patch_clips.py           # Clip/fade patchers (0x262A clip renames, 0x104F clip attributes via PtxClipAttributesPatch, 0x2630 fades)
        patch_builder.py         # Single-pass PtxBuffer transactional PtxPatchBuilder (from_bytes/from_file/from_buffer, build_result/build/commit)
        writer_primitives.py     # Low-level Z-chunk/control-curve serializers & byte-exact 0x0002 chunk-offset index codec/mutators
        writer_chunks.py         # Verified Pro Tools chunk serializers (0x1028, 0x204D, session UI state, 0x2077, 0x103a, 0x1001, 0x104f/1052, 0x1014, 0x2628, 0x262f)
        writer_index.py          # Deterministic 0x0002 chunk-offset index structural rebuilder (0x2587 sibling shifts, 3/4-step 0x2624 racks, 0x1058 & inserted chunks)
        writer_blueprints.py     # Blob-free structured Z-chunk builders for all 8 track types (Audio/Aux/RoutingFolder/Master/Vca/BasicFolder/Midi/Instrument, Mono–7.1.4)
        writer_track_mutations.py # Track/layout binary mutators (0x2519, 0x2107, 0x210C, 0x2587, 0x2624, 0x202B, 0x2030, multi-playlist MIDI remapping)
        writer_media_mutations.py # Media/clip/playlist/MIDI binary mutators (0x0F3D, 0x1004, 0x262A, 0x1015, 0x1054, 0x1058, survival compaction)
        writer_specs.py          # Declarative offline write request/result dataclasses (OfflineClipSpec, OfflinePtxWriteRequest) & upfront validators
        writer.py                # Pure offline Pro Tools .ptx session writer (build_offline_ptx_bytes, write_offline_ptx_session) with single-pass PtxBuffer execution
        signal_flow.py           # Thin Pro Tools adapter (ptx_to_mixer_session, build_annotated_signal_flow) over signal_flow
        signal_flow_analysis.py  # Backward-compatible re-exports of signal_flow.analysis

sessionprepgui/                  # GUI package (PySide6)
    __init__.py                  # Exports main()
    log.py                       # Convenience dbg() wrapper over standard logging
    res/                         # Application icons (SVG, PNG, ICO)
    settings.py                  # Persistent config (load/save/validate, OS paths)
    theme.py                     # Colors, FILE_COLOR_* constants, dark theme
    helpers.py                   # esc(), track_analysis_label() (severity counts), fmt_time(), severity maps
    state.py                     # WorkspaceState — shared cross-phase session, config, topology, DAW & peak state
    shell.py                     # MainWindowShell Protocol — narrow shell surface for controllers
    progress.py                  # ProgressCoordinator — per-phase ProgressPanel widgets & active ownership
    mainwindow.py                # SessionPrepWindow (QMainWindow) + main() — thin composition shell (zero mixins)
    analysis/
        config_controller.py     # SessionConfigController — Phase 2 Config tab, overrides, presets, impact routing
        analysis_controller.py   # AnalysisPrepareController — Phase 1/2 analysis, repair planning, Prepare, gain recovery
        persistence_controller.py # SessionPersistenceController — open/save/load .spsession, clear, peak cache builds
        worker.py                # QThread workers: Phase1AnalyzeWorker, AnalyzeWorker, RepairPlanWorker, PrepareWorker,
                                 #   TopologyApplyWorker, DawCheckWorker, DawFetchWorker, DawTransferWorker
    batch/
        controller.py            # BatchQueueController — owns BatchManager, BatchQueueDock, .spbatch I/O & close deferral
        manager.py               # BatchManager — queued DAW transfer execution and session rehydration
        panel.py                 # BatchQueueDock & BatchItem — batch queue dock UI and data model
    daw/
        page.py                  # DawSetupPage — Phase 3 DAW Transfer widgets (incl. Pro Tools Routing & Signal Flow tabs)
        controller.py            # DawTransferController — DAW selection, fetch, transfer, folder tree, assignments
        signal_flow_panel.py     # SignalFlowPanel & BusFaderSpinBox — [Table | Graph] toggle, balance banner & overrides
        signal_flow_graph_view.py # SignalFlowGraphView — auto-routed QGraphicsView DAG renderer with path tracing
        signal_flow_controller.py # SignalFlowController & SignalFlowWorker — async offline preview & debounced overrides
    detail/
        controller.py            # TrackDetailController — file detail view, waveform display, overlays, playback
        repair_preview.py        # RepairPreview — async original/corrected audition & preview coordinator
        playback.py              # PlaybackController (sounddevice lifecycle + signals)
        report.py                # HTML rendering: render_summary_html(), render_fader_table_html(),
                                 #   render_track_detail_html()
    prefs/
        __init__.py              # Exports PreferencesDialog, PathPicker, PathPickerMode, build_config_pages
        param_form.py            # Portable widget factory: ParamSpec protocol, PathPickerMode, PathPicker,
                                 #   _build_widget, _build_param_page, tooltip builders, sanitize_output_folder
        preset_panel.py          # Portable NamedPresetPanel — reusable named-preset CRUD widget
        config_pages.py          # SessionPrep-specific: GroupsTableWidget, DawProjectTemplatesWidget,
                                 #   build/load/read_config_pages (re-exports ProToolsTemplatesWidget)
        protools_prefs.py        # 3-column ProToolsTemplatesWidget (.ptxt path) & Transfer Mode PTSL wiring
        page_general.py          # GeneralPage — app settings (widget_hint drives PathPicker for dir field)
        page_colors.py           # ColorsPage — editable color palette table
        page_groups.py           # GroupsPage — named group presets via NamedPresetPanel
        dialog.py                # PreferencesDialog — thin ~270-line orchestrator
        param_widgets.py         # Backward-compatible re-export shim → param_form + config_pages
    topology/
        page.py                  # TopologyPage — Phase 1 Track Layout widgets
        controller.py            # TopologyController — Phase 1 Channel Topology UI, Apply worker, waveform preview
        input_tree.py            # InputTree — QTreeWidget for source tracks with drag-out support
        output_tree.py           # OutputTree — QTreeWidget for output tracks with drag-in, reorder,
                                 #   cross-file channel moves, insert-position indicator
        operations.py            # Topology mutation functions: add/remove/reorder/move/wire channels,
                                 #   rename/remove outputs, move_channel (cross-file)
    session/
        io.py                    # Session save/load (.spsession JSON) — serialises analysis state
    tracks/
        group_utils.py           # Pure stateless helpers for group colors, row tinting, normalization & lookup maps
        phase2_page.py           # Phase2Page — Phase 2 toolbar, track table, detail tabs, review & waveform container
        table_controller.py      # TrackTableController — Phase 2 & Phase 3 track tables, cell widgets, batch edits
        groups_tab.py            # GroupsTabWidget — Phase 2 Groups tab widget
        groups_controller.py     # GroupsController — group rules, auto-group, linked gains, preset sync
        table_widgets.py         # TrackCol enum and track table widget classes
    waveform/
        __init__.py              # Re-exports WaveformWidget, WaveformLoadWorker, SPECTROGRAM_COLORMAPS
        compute.py               # Colormaps, spectral view preparation, QThread workers
                                 #   (WaveformLoadWorker, SpectrogramWorker, PeakBuildWorker)
        peakcache.py             # Pre-computed peak mipmap cache: build, save, load, query
                                 #   Binary .peaks format for fast waveform rendering
        renderer.py              # WaveformRenderer — peaks, waveform drawing, RMS overlay, dB scale, markers
        spectrogram.py           # SpectrogramRenderer — mel image, frequency scale, freq zoom/pan
        overlay.py               # Stateless overlay drawing functions (issue overlays, time scale)
        panel.py                 # WaveformPanel — composite widget: persistent header + view settings + WaveformWidget + transport bar
        widget.py                # WaveformWidget — thin orchestrator coordinating WaveformRenderer
                                 #   and SpectrogramRenderer

sessionprep.py                   # Thin CLI: argparse + Rich rendering + glue
sessionprep-gui.py               # Thin GUI entry point (delegates to sessionprepgui)
sessionprep_original.py          # Backup of the monolithic original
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

- **Machine readers** (processors, JSON export) read `data`.
- **Human readers** (CLI, GUI, text report) read `summary`, `detail_lines`,
  `hint`.
- **Categorization logic** (diagnostic summary) reads `severity`.
- **GUI waveform** reads `issues` for visual overlays.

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
```

### 4.6 DawCommand / DawCommandResult

Plain data objects representing DAW operations and their outcomes.
`DawCommand` is created by a `DawProcessor`, executed by the same processor
via internal dispatch (Option B — dumb data, smart processor).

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
    # File-based processing pipeline
    processed_filepath: str | None = None
    applied_processors: list[str] = field(default_factory=list)
    processor_skip: set[str] = field(default_factory=set)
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

**Cached helpers** (store results on `TrackContext._cache`):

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

**Stateless DSP functions:**

- `detect_clipping_ranges(data, threshold_count, max_ranges, *, subtype=None)` returns a count and inclusive `(start, end, channel)` ranges. Pass the encoding of the measured signal to recognize the positive 8-bit PCM rail.
- `subsonic_stft_analysis` returns a whole-record AC band ratio in dB and optional local Hann-window readings for one channel. The global DFT uses the original sample count. For long, narrow-band transforms on awkward lengths, block transforms accumulate complex values on that same frequency grid. The detector requests local readings only for flagged channels.
- `windowed_stereo_correlation` measures whole-file Pearson correlation and mono fold-down loss over every real sample. Optional local windows are separately centered and gated. Correlation is unavailable when either channel has no AC energy. Infinite loss denotes complete AC cancellation.
- `linear_to_db(linear) -> float`
- `db_to_linear(db) -> float`
- `format_duration(samples, samplerate) -> str`

**File discovery:**

- `discover_track(filepath) -> TrackContext` — reads audio file metadata (channels, samplerate, bitdepth, duration) without loading audio data. Sets `filename = os.path.basename(filepath)` — callers override with relative paths when recursive scanning is active.
- `discover_audio_files(root_dir, recursive=False, skip_folders=None) -> list[str]` — returns a sorted list of audio file paths relative to *root_dir*. When `recursive=False`, returns bare filenames (flat `os.listdir`). When `True`, walks subdirectories via `os.walk(followlinks=False)` and returns forward-slash–separated relative paths (e.g. `"drums/01_Kick.wav"`). Directories whose name appears in `skip_folders` are pruned (e.g. `{"sp_01_tracklayout", "sp_02_prepared", "sp_peaks"}`). Results sorted by `protools_sort_key`.

**File I/O:**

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

- **ID:** `silence` | **Depends on:** (none)
- **Data:** `{"is_silent": bool, "topology_action": "drop"}`
- **Issues:** Whole-file `IssueLocation` (all channels) when track is silent
- **Severity:** `ATTENTION` if silent, `CLEAN` otherwise
- **Clean message:** `"No silent files detected"`

#### 6.3.2 ClippingDetector (`clipping.py`)

- **ID:** `clipping` | **Depends on:** `["silence"]`
- **Config:** `clip_consecutive`, `clip_report_max_ranges`
- **Data:** `{"is_clipped": bool, "runs": int, "ranges": list[tuple[int, int, int|None]]}` — each range is `(start, end, channel)`
- **Issues:** Per-channel `IssueLocation` for each clipping range
- **Severity:** `PROBLEM` if clipped, `CLEAN` otherwise
- **Hint:** `"request reprint / check limiting"`

#### 6.3.3 DCOffsetDetector (`dc_offset.py`)

- **ID:** `dc_offset` | **Depends on:** `["silence"]`
- **Config:** `dc_offset_warn_db`
- **Data:** `{"dc_db": float, "dc_warn": bool}`
- **Issues:** Whole-file `IssueLocation` (all channels) when DC offset detected
- **Severity:** `ATTENTION` if exceeds threshold, `CLEAN` otherwise
- **Hint:** `"consider DC removal"`

#### 6.3.4 StereoCompatDetector (`stereo_compat.py`)

- **ID:** `stereo_compat` | **Depends on:** `["silence"]`
- **Config:** `corr_warn`, `mono_loss_warn_db`, `corr_windowed`, `corr_window_ms` (default 250 ms), `corr_max_regions`
- **Data:** `{"lr_corr": float | None, "mono_loss_db": float | None, "corr_warn": bool, "mono_warn": bool, "windowed_regions": list}`
- **Severity:** `ATTENTION` if windowed regions exceed threshold, `INFO` if whole-file only, `CLEAN` otherwise
- **Windowed analysis:** per-window Pearson correlation + mono folddown loss, merged into regions with `IssueLocation` overlays

#### 6.3.5 DualMonoDetector (`dual_mono.py`)

- **ID:** `dual_mono` | **Depends on:** `["silence"]`
- **Config:** `dual_mono_eps`
- **Data:** `{"dual_mono": bool, "topology_action": "extract_channel", "topology_channel": 0}`
- **Severity:** `INFO` if dual-mono, `CLEAN` otherwise

#### 6.3.6 *(removed — merged into StereoCompatDetector)*

#### 6.3.7 OneSidedSilenceDetector (`one_sided_silence.py`)

- **ID:** `one_sided_silence` | **Depends on:** `["silence"]`
- **Config:** `one_sided_silence_db`
- **Data:** `{"one_sided_silence": bool, "one_sided_silence_side": str | None, "l_rms_db": float, "r_rms_db": float, "topology_action": "extract_channel", "topology_channel": int | None}`
- **Issues:** Per-channel `IssueLocation` spanning the entire file for the silent channel
- **Severity:** `ATTENTION` if detected, `CLEAN` otherwise
- **Hint:** `"check stereo export / channel routing"`

#### 6.3.8 SubsonicDetector (`subsonic.py`)

- **ID:** `subsonic` | **Depends on:** `["silence"]`
- **Config:** `subsonic_hz`, `subsonic_warn_ratio_db`, `subsonic_windowed` (default `True`), `subsonic_window_ms`, `subsonic_max_regions`
- **Data:** `{"subsonic_ratio_db": float, "subsonic_warn": bool, "per_channel": {ch: {"ratio_db", "warn"}}, "windowed_regions"?: list[dict]}`
- **Per-channel analysis.** Subtract the stationary channel mean. Sum positive DFT-bin energy through the inclusive cutoff and divide by total AC energy. The combined reading is the highest channel ratio. Whole-record RMS below the silence gate yields no measurable ratio.
- **Windowed analysis.** With `subsonic_windowed` enabled, local STFT windows on each flagged channel yield frequency-bounded `IssueLocation` regions with inclusive sample bounds. `subsonic_max_regions` caps the number displayed.
  1. **Absolute subsonic power gate:** Each window's absolute subsonic energy level is checked (`window_rms_db + ratio_db`). Windows where this is below −40 dBFS are suppressed — their subsonic content is too quiet to matter regardless of the ratio. Prevents amp hum/noise in quiet gaps from producing false positives.
  2. **Threshold relaxation:** The windowed threshold is relaxed by 6 dB below the configured threshold. Short windows have less frequency resolution, so borderline subsonic content that triggers the whole-file check may not reach the same threshold per-window.
  3. **Active-signal fallback.** If no windows qualify on a flagged channel, mark windows within 20 dB of its loudest AC window. These locations carry an activity description with no measured local band ratio.
  4. **Whole-file fallback.** A finding without local regions receives a whole-file location.
- **Issues:** Per-region `IssueLocation` (with frequency bounds) in windowed mode; falls back to active-signal regions or whole-file span
- **Severity:** `INFO` if a channel meets the threshold, `CLEAN` otherwise.
- **Hint:** `"consider HPF ~{cutoff_hz} Hz"`

#### 6.3.9 TailExceedanceDetector (`tail_exceedance.py`)

- **ID:** `tail_exceedance` | **Depends on:** `["silence"]` (no separate audio classifier; `AudioClassifierDetector` was retired in the Peak-Capped RMS rework)
- **Config:** `window`, `stereo_mode`, `rms_anchor`, `rms_percentile`, `gate_relative_db`, `tail_min_exceed_db`, `tail_max_regions`, `tail_hop_ms`
- **Data:** `{"tail_regions": list[dict], "tail_summary": {"regions", "total_duration_sec", "max_exceed_db", "anchor_db", "anchor_label"}, "rms_anchor_label": str}`
- **Algorithm:** Uses `resolve_rms_anchor()` over cancellation-free `block_window_sums()` windows and peak-preserving max-pooling (`np.maximum.reduceat`) per hop with boundary-hop refinement so mid-hop bursts are never missed. `is_relevant()` checks `bimodal_normalize` `rms_anchor_active` and `processor_skip`.
- **Issues:** Per-region `IssueLocation` (all channels) for each exceedance region
- **Severity:** `ATTENTION` if regions found, `CLEAN` otherwise

#### 6.3.10 FormatConsistencyDetector (`format_consistency.py`)

- **Type:** SessionDetector | **ID:** `format_consistency`
- **Data (per mismatch):** `{"filename", "expected_sr", "expected_bd", "actual_sr", "actual_bd", "mismatch_reasons"}`
- Stores `_most_common_sr` and `_most_common_bd` on `session.config`.
- **Severity:** `PROBLEM` per mismatched file

#### 6.3.11 LengthConsistencyDetector (`length_consistency.py`)

- **Type:** SessionDetector | **ID:** `length_consistency`
- **Data (per mismatch):** `{"filename", "expected_samples", "expected_duration_fmt", "actual_samples", "actual_duration_fmt"}`
- Stores `_most_common_len` and `_most_common_len_fmt` on `session.config`.
- **Severity:** `PROBLEM` per mismatched file

### 6.4 Registration

```python
def default_detectors() -> list[TrackDetector | SessionDetector]:
    return [
        SilenceDetector(), ClippingDetector(), DCOffsetDetector(),
        StereoCompatDetector(), DualMonoDetector(),
        OneSidedSilenceDetector(), SubsonicDetector(),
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

- **`process()`** — pure analysis, decides gain/classification/method. Runs in
  both dry-run and execute mode. GUI can call this to preview without modifying
  audio.
- **`apply()`** — performs the audio transformation. Only called in execute mode.

### 7.3 PeakCappedRmsProcessor (`peak_capped_rms.py` — Peak-Capped RMS)

- **ID:** `bimodal_normalize` (retained for backward compatibility) | **Name:** `"Peak-Capped RMS"` | **Shorthand:** `BN` | **Priority:** `PRIORITY_NORMALIZE` (100)
- **Shared leaf helpers (`sessionpreplib/audio.py`):** `block_window_sums()`, `resolve_rms_anchor()`, `find_governing_and_next_peak(exclusion_ms=100.0)`, `measure_true_peak_db()` (bounded-memory overlap-save `resample_poly`, `4× <= 48k`, `2× < 192k`, `1× >= 192k`), `compute_peak_capped_gain()`, `INACTIVE_NORMALIZATION_CLASSIFICATIONS`, `NOISE_FLOOR_PEAK_DB = -70.0`, `AES17_OFFSET = 10 * log10(2)`.
- **Config:** `target_rms` (`-18.0`), `target_peak` (`-6.0`, validated `target_rms <= target_peak`), `max_gain_db` (`24.0`, `0..36`), `force_peak` (regex string).
- **Logic:**
  - `Silent` / `Skip` / `Noise Floor` (`peak <= -70.0 dBFS`) → `0.0 dB` bit-exact passthrough
  - `Auto` → `min(target_rms - rms_anchor, target_peak - peak, max_gain_db)` (`1e-9` tie-break to `Peak`)
  - `Peak` (override or `force_peak` match) → `min(target_peak - peak, max_gain_db)`
  - `RMS` (override) → `min(target_rms - rms_anchor, max_gain_db)` with lazy `dBTP` warnings above `-5.5 dBFS`
- **Verification:** `RepairVerification` evidence schema version `7` (`dbfs_convention` marked `presentation_only=True`); headless DSP matrix M1–M13 in `tests/unit/test_peak_capped_rms_dsp.py` and GUI/CLI/v7→v8 migration tests in `tests/unit/test_peak_capped_rms_gui.py`.

### 7.4 MonoDownmixProcessor (`mono_downmix.py`)

- **ID:** `mono_downmix` | **Shorthand:** `MD` | **Priority:** `PRIORITY_POST` (200)
- **Status:** Stub — `apply()` returns audio unchanged. A real implementation
  would sum/average channels and return a mono array.
- **Logic:**
  - Mono files → classification "Mono", method "pass-through (already mono)"
  - Multi-channel files → classification "Stereo", method "downmix Nch → 1ch (stub)"
  - Gain is always 0.0 dB (no-op)

### 7.5 Group Levelling

After individual plans finish, `sessionpreplib.gain_staging.apply_group_gains()`
assigns the minimum eligible individual gain to each member of a linked group.
Library planning and desktop group edits both call it. The individual gains
remain available when a member leaves the group or the group is unlinked.

### 7.6 Fader Offsets

The same calculation records each eligible inverse gain in
`ProcessorResult.data["fader_offset"]`. Bypassed, failed and silent results
are excluded from the group minimum, headroom calculation and anchor selection.

**Headroom rebalancing:** Ensures no fader exceeds `ceiling - headroom`.
The ceiling is set per-DAW processor via `_fader_ceiling_db` (e.g. +6 dB for
DAWproject, +12 dB for Pro Tools). The headroom margin is configured via
`fader_headroom_db` (default 8 dB). If the highest fader offset exceeds
`ceiling - headroom`, all fader offsets are shifted down uniformly by the
excess amount. The shift is stored in `ProcessorResult.data["fader_rebalance_shift"]`
and logged when `SP_LOG_LEVEL=DEBUG` is active. A named anchor then shifts
all eligible faders together to put its first matching track at 0 dB.
This final adjustment can place another track above the host's fader ceiling.

### 7.7 Registration

```python
def default_processors() -> list[AudioProcessor]:
    return [PeakCappedRmsProcessor(), MonoDownmixProcessor()]
```

---

## 8. DAW Processors

### 8.1 Overview

Defined in `sessionpreplib/daw_processor.py`. DAW processors handle integration
with external DAWs (Digital Audio Workstations). Each concrete subclass handles
one DAW — e.g. `ProToolsProcessor` (PTSL), `DAWProjectProcessor` (.dawproject
files).

**Key design decisions:**

- **One processor per DAW** — not split per-function. A single
  `ProToolsProcessor` handles faders, routing, colors, etc. internally.
- **One active at a time** — selected via GUI toolbar dropdown.
- **Outside the Pipeline** — GUI/CLI orchestrates DAW operations directly.
  The Pipeline stays `analyze → plan → execute` for audio processing only.
- **Command model (Option B)** — `DawCommand` is a plain dataclass (just data).
  The concrete `DawProcessor` owns all execution logic — it builds commands,
  dispatches them internally, and returns `DawCommandResult` objects.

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

    # Ad-hoc commands (GUI tools)
    def execute_commands(self, session, commands) -> list[DawCommandResult]: ...
```

### 8.3 Lifecycle

Called by the GUI/CLI, **not** by the Pipeline:

1. **`configure(config)`** — read `ParamSpec` values (including `enabled`)
2. **`check_connectivity()`** — verify the DAW is reachable. Returns
   `(ok, message)`. Socket-based for Pro Tools PTSL, path validation for
   file-based processors.
3. **`fetch(session)`** — pull external state into
   `session.daw_state[self.id]` (routing folders, track list, colors, etc.)
4. **`transfer(session)`** — initial full push to the DAW. Internally builds
   `DawCommand` objects, executes each via processor-private dispatch, appends
   results to `session.daw_command_log`, and snapshots the transferred state
   for future `sync()` diffs.
5. **`sync(session)`** — incremental delta push. Compares current session state
   against the snapshot stored by `transfer()` and sends only the changes.

### 8.4 Ad-hoc Commands

`execute_commands(session, commands)` accepts externally-built `DawCommand`
objects — e.g. from a GUI color picker or rename tool — and routes them through
the same internal dispatch as `transfer()`/`sync()`. Results are appended to
`session.daw_command_log`.

### 8.5 Execution Model (Option B)

Commands are **plain data**; the processor is the **executor**.

```
transfer(session):
    commands = self._build_commands(session)    # list[DawCommand]
    results = []
    for cmd in commands:
        result = self._execute_command(cmd)     # processor-internal dispatch
        results.append(result)
        session.daw_command_log.append(result)
    return results

_execute_command(cmd):
    match cmd.command_type:
        case "set_clip_gain":  ...  # e.g. PTSL call
        case "set_fader":      ...
        case "set_color":      ...
    → DawCommandResult(cmd, success, error, timestamp)
```

`_build_commands` and `_execute_command` are processor-private — the ABC does
not define them. Each concrete processor implements its own dispatch.

### 8.6 Undo Infrastructure

Each `DawCommand` carries an `undo_params` field (e.g. `{"previous_value": -3.2}`)
capturing the state needed to reverse the operation. Undo = processor replays the
command log in reverse using `undo_params`. Implementation deferred; data model
ready from day one.

### 8.7 Configuration

Base class provides an `{id}_enabled` `ParamSpec` (bool, default `True`).
Subclasses extend via `super().config_params() + [...]`. The `daw_processors`
section in the structured config follows the same pattern as detectors and
processors:

```json
{
    "daw_processors": {
        "protools": { "protools_enabled": true, ... },
        "dawproject": { "dawproject_enabled": true, ... }
    }
}
```

### 8.8 Registration

```python
def default_daw_processors() -> list[DawProcessor]:
    return [ProToolsDawProcessor()]
    # DawProjectDawProcessor instances are created dynamically
    # via create_instances() based on configured templates.
```

### 8.9 ProToolsDawProcessor (`protools.py`)

Concrete `DawProcessor` for Avid Pro Tools, communicating via the
[Pro Tools Scripting SDK (PTSL)](https://developer.avid.com/) gRPC interface
through the `py-ptsl` Python client.

- **ID:** `protools`
- **Config:** `protools_enabled` (bool, default `True`),
  `protools_command_delay` (float, default `1.0` s — delay between Pro Tools
  commands to allow the DAW to settle)

**Lifecycle implementation:**

| Method | Behaviour |
|--------|-----------|
| `check_connectivity()` | Opens a `ptsl.Engine` and reports the connection result. The GUI shows the error if the connection fails. |
| `fetch(session)` | Retrieves the folder hierarchy from the template cache or from a disposable Pro Tools session. Stores the result in `session.daw_state[processor.id]["folders"]` for track assignment. |
| `transfer(session, output_path)` | Creates the project, batch-imports audio, creates and spots tracks in folder order, and applies group colors. Returns `DawCommandResult` entries for transfer operations, including individual failures. Saves the created session and closes it when running in the batch queue. |
| `sync(session)` | Currently returns an empty list. |

**Batch import optimisation:** All audio files are imported to the Pro Tools
clip list in a single `CId_ImportAudioToClipList` call (instead of one per track),
significantly reducing round-trip overhead on large sessions.

`VOLUME_AUTOMATION_ENABLED` gates the Pro Tools volume automation code. Gain
planning calculates offsets and the GUI displays them. The retained write uses
`CId_SetTrackControlBreakpoints` to place a single
main-output volume point at sample 0 for playback. If enabled, an explicit
capability rejection stops further volume writes for that transfer and records
the PTSL error in the transfer result.

**Color matching:**

The `transfer()` method assigns colors to newly imported tracks based on their
group. The matching pipeline is:

1. Fetch the Pro Tools color palette via `CId_GetColorPalette`.
2. For each session group, resolve the group's configured color name to an
   ARGB hex string (from `session.config["gui"]`).
3. Convert both the group ARGB and each palette entry to CIE L\*a\*b\* color
   space (via linearised sRGB → XYZ D65 → L\*a\*b\*).
4. Find the palette index with the smallest Euclidean distance in L\*a\*b\*
   (perceptual matching).
5. Apply `CId_SetTrackColor` with the matched palette index.

Tracks with no group assignment skip colorization.

### 8.10 DawProjectDawProcessor (`dawproject.py`)

File-based `DawProcessor` that generates `.dawproject` interchange files from
a template. Unlike Pro Tools, this processor does not communicate with a
running DAW — it reads/writes `.dawproject` ZIP archives directly.

- **ID:** `dawproject` (base); `dawproject_0`, `dawproject_1`, … (per-template instances)
- **Config:** `dawproject_templates` — list of template dicts, each with
  `name`, `template_path`, and optional `fader_ceiling_db` (default 6.0 dB)

**Template-based instantiation:** The session Config tab includes a Mix
Templates widget where users configure one or more `.dawproject` template
files. Each template produces a separate `DawProjectDawProcessor` instance
(via `create_instances()`), which appears as its own entry in the DAW
processor dropdown (e.g. "DAWproject – MyTemplate").

**Lifecycle implementation:**

| Method                 | Behaviour                                                                                                                                                                                                                                                                                                                                                                                            |
|------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `check_connectivity()` | Validates template file exists and is a valid ZIP; returns `(True, "Template OK")` or failure message.                                                                                                                                                                                                                                                                                               |
| `fetch(session)`       | Loads the template's folder track hierarchy into `session.daw_state`. Populates the GUI folder tree for drag-and-drop assignment.                                                                                                                                                                                                                                                                    |
| `transfer(session)` | Adds assigned audio tracks and sample-zero clips to the template. Streams embedded resources into the destination archive and rebases relative external references. |

The optional GUI extra installs the DAWproject model library from its pinned source archive. The adapter uses the original template XML for existing tracks, routing and metadata. It serializes new tracks and lanes with the model library and publishes the complete ZIP atomically. An export from the batch queue requires a new output path at publication time.

Original audio uses unity channel volume. Prepared audio references the rendered file and uses the fader frozen with that file, converted from dB to linear gain. The audio clip starts at zero and runs for the recorded duration in seconds.

**Config refresh:** Both `_do_daw_transfer` and `_on_prepare` in the GUI
refresh `session.config` from the live session config widgets before starting
the worker, ensuring that processor enabled/disabled changes made after
analysis are reflected.

---

## 9. Pipeline

### 9.1 Overview

Defined in `sessionpreplib/pipeline.py`. Four implemented phases:

```
analyze()   -> Run all detectors (track-level + session-level)
plan()      -> Run audio processors + group equalization + fader offsets
              + populate processor_skip for default=False processors
prepare()   -> Apply processors per track, write processed files to output dir
execute()   -> Apply gains, backup originals, write processed files (CLI legacy)
```

### 9.2 Phase Usage by Mode

| Mode                 | Phases executed                |
|----------------------|--------------------------------|
| Dry-run (default)    | `analyze` → `plan`             |
| GUI with Prepare     | `analyze` → `plan` → `prepare` |
| Execute (CLI legacy) | `analyze` → `plan` → `execute` |

### 9.3 Pipeline Class

```python
class Pipeline:
    def __init__(self, detectors, audio_processors, config, event_bus,
                 max_workers=None): ...
    def analyze(self, session: SessionContext) -> SessionContext: ...
    def plan(self, session: SessionContext) -> SessionContext: ...
    def prepare(self, session, output_dir, progress_cb=None) -> SessionContext: ...
    def execute(self, session, output_dir, backup_dir, is_overwriting) -> SessionContext: ...
```

### 9.4 Prepare Phase

`prepare()` generates processed audio files into a dedicated output folder,
enabling the GUI to offer processed files for DAW transfer without overwriting
originals.

**Behaviour:**

1. Remove stale *audio* files from `output_dir` recursively (via
   `os.walk`), preserving non-audio artefacts (e.g. `.dawproject` files
   written by DAW transfer). Empty subdirectories are pruned afterwards.
2. For each OK track, determine applicable processors: all enabled processors
   whose ID is **not** in `track.processor_skip`.
3. Filter to processors with a valid (non-error) `ProcessorResult`.
4. Deep-copy `audio_data`, chain `apply()` calls in priority order.
5. Write the processed audio to `output_dir/filename` (preserving original
   subtype via `write_track()`).
6. Update `track.processed_filepath` and `track.applied_processors`.
7. Set `session.prepare_state = "ready"`.

Tracks with no applicable processors are skipped (no file written,
`processed_filepath` set to `None`).

**Staleness:** The GUI transitions `prepare_state` from `"ready"` to `"stale"`
whenever gain, classification, RMS anchor, per-track processor selection, or
re-analysis changes occur. The Prepare button and Use Processed toggle reflect
the current state.

### 9.5 Profiling & Debugging

When the `SP_LOG_LEVEL` environment variable is set to `DEBUG`, the pipeline
emits per-component timing via `dbg()` (from `sessionprepgui/log.py`).
Output goes to stderr with timestamps and caller class names.

**Instrumented phases:**

- **analyze:** per-detector per-track timing, per-track total, phase total
  with per-track average
- **plan:** per-processor per-track timing, per-track total, phase total
  with per-track average and the fader rebalance shift when applied
- **transfer (DAWproject):** per-track gain decision trace (`bn_enabled`,
  `actually_processed`, `has_pr`, `classification`, `skip`, `gain_db`,
  `fader_offset` → final `fader_db`, `clip_gain_db`)

Example output:
```
[22:29:05.304 Pipeline] detector tail_exceedance on 01_KickTrigger.wav: 18.4 ms
[22:29:05.304 Pipeline] all detectors on 01_KickTrigger.wav: 142.7 ms
[22:29:05.304 Pipeline] analyze phase (track detectors): 27 tracks in 1840.2 ms (68.2 ms/track avg)
```

### 9.6 Parallel Execution

All three parallelizable stages use `concurrent.futures.ThreadPoolExecutor`:

1. **File loading** (`load_session`): WAV files are read from disk in parallel.
   I/O-bound — threading gives significant speedup.
2. **Track analysis** (`analyze`): Per-track detector chains run in parallel
   across files.  Within a single track, detectors still run sequentially
   (topological order from `depends_on`).  Session-level detectors run after
   all tracks complete (barrier).
3. **Track planning** (`plan`): Per-track processor chains run in parallel.
   Group equalization and fader offsets run after all tracks complete.

**Why threads, not processes:** Detector/processor compute is dominated by
numpy FFT/RMS operations which release the GIL, giving real parallelism
without the serialization overhead of multiprocessing (audio data arrays are
large).

**Thread safety:**
- `EventBus` is protected by `threading.Lock` (safe to emit from pool threads).
- Detector/processor instances are shared across threads but are read-only
  after `configure()` — `analyze()`/`process()` methods only read `self` and
  write to the per-track `TrackContext` (unique per thread).
- Progress counter in `AnalyzeWorker` uses `threading.Lock` for atomic
  increment + emit.

**Worker count:** `max_workers` defaults to `min(os.cpu_count(), 8)`, capped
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

```python
{
    "target_rms": -18.0,           "target_peak": -6.0,
    "max_gain_db": 24.0,           "force_peak": "",
    "clip_consecutive": 3,         "clip_report_max_ranges": 10,
    "dc_offset_warn_db": -40.0,    "corr_warn": -0.3,
    "dual_mono_eps": 1e-5,         "mono_loss_warn_db": 6.0,
    "one_sided_silence_db": -80.0, "subsonic_hz": 30.0,
    "subsonic_warn_ratio_db": -20.0, "window": 400,
    "stereo_mode": "avg",          "rms_anchor": "percentile",
    "rms_percentile": 95.0,        "gate_relative_db": 40.0,
    "dbfs_convention": "standard", "tail_max_regions": 20,
    "tail_min_exceed_db": 3.0,     "tail_hop_ms": 10,
    "group": [],                   "anchor": None,
    "fader_headroom_db": 8.0,      "execute": False,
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

| Event                       | Emitted by     | Data                                  |
|-----------------------------|----------------|---------------------------------------|
| `track.load`                | `load_session` | `filename`, `index`, `total`          |
| `track.analyze_start`       | Pipeline       | `filename`, `index`, `total`          |
| `track.analyze_complete`    | Pipeline       | `filename`, `index`, `total`          |
| `detector.start`            | Pipeline       | `detector_id`, `filename`             |
| `detector.complete`         | Pipeline       | `detector_id`, `filename`, `severity` |
| `session_detector.start`    | Pipeline       | `detector_id`                         |
| `session_detector.complete` | Pipeline       | `detector_id`                         |
| `track.plan_start`          | Pipeline       | `filename`, `index`, `total`          |
| `processor.start`           | Pipeline       | `processor_id`, `filename`            |
| `processor.complete`        | Pipeline       | `processor_id`, `filename`            |
| `track.plan_complete`       | Pipeline       | `filename`, `index`, `total`          |
| `track.write_start`         | Pipeline       | `filename`, `index`, `total`          |
| `track.write_complete`      | Pipeline       | `filename`, `index`, `total`          |
| `prepare.start`             | Pipeline       | `filename`                            |
| `prepare.complete`          | Pipeline       | `filename`                            |
| `prepare.error`             | Pipeline       | `filename`, `error`                   |
| `job.start`                 | Queue          | `job_id`                              |
| `job.complete`              | Queue          | `job_id`, `status`                    |

No EventBus = no overhead. All emissions are guarded with `if self.event_bus`.

---

## 13. Rendering

Defined in `sessionpreplib/rendering.py`. Two standalone functions (not wrapped
in an ABC — see TODO.md for future Renderer abstraction).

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
one-sided silence, subsonic, tail exceedance, grouping overlaps, clean
summaries, and overview statistics.

### 13.2 `render_diagnostic_summary_text(summary) -> str`

Renders the summary dict as plain text with emoji category headers. Used for
both console output (via `sessionprep.py`) and the `sessionprep.txt` report.

### 13.3 CLI Rendering

Rich-based rendering (progress bars, tables, panels) lives in `sessionprep.py`,
not the library. `rich` is a CLI-only dependency.

---

## 14. Schema Versioning

All serialized outputs include a version field:

```json
{
    "schema_version": "1.0",
    ...
}
```

Currently applies to:
- `sessionprep.json` (the analysis/automation export)
- Preset files (via `save_preset()`)

---

## 15. Error Isolation Strategy

### 15.1 Principles

- **Partial results are always better than a crash.**
- Errors are isolated per-track, per-detector, and per-processor.
- Configuration errors abort early (before any work starts).

### 15.2 Error Handling Table

| Failure                                | Policy                                                                                 |
|----------------------------------------|----------------------------------------------------------------------------------------|
| One detector throws on one track       | Store `DetectorResult` with `Severity.PROBLEM`, `error` field set; **continue**        |
| One track file cannot be read          | Mark `TrackContext.status = "Error: ..."`, skip all detectors/processors; **continue** |
| An audio processor throws on one track | Store `ProcessorResult` with `error` field set; skip audio write; **continue**         |
| Config validation fails at startup     | **Abort** with descriptive error                                                       |
| Cyclic detector dependency             | **Abort** at pipeline construction                                                     |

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

Validation is **ParamSpec-driven**: each detector and processor declares
its own parameters via `config_params() -> list[ParamSpec]`.  Shared
analysis parameters live in `ANALYSIS_PARAMS`, session-level parameters
in `SESSION_PARAMS` (both in `config.py`).  See [Section 4.4](#44-paramspec)
for the `ParamSpec` dataclass.

**Validation entry points:**

| Function                                 | Input                        | Output                   | Use case                                                  |
|------------------------------------------|------------------------------|--------------------------|-----------------------------------------------------------|
| `validate_param_values(params, values)`  | `list[ParamSpec]`, flat dict | `list[ConfigFieldError]` | Validate any subset of params                             |
| `validate_config_fields(config)`         | flat dict                    | `list[ConfigFieldError]` | Validate all known params (auto-collects from components) |
| `validate_structured_config(structured)` | structured dict              | `list[ConfigFieldError]` | Validate the GUI config file section by section           |
| `validate_config(config)`                | flat dict                    | raises `ConfigError`     | Backward-compatible wrapper (CLI)                         |

**Checks performed per field (in order):**

1. **Null check** — rejects `None` unless `nullable` is set
2. **Type check** — validates Python type (with `bool ⊄ int` enforcement)
3. **Enum check** — validates value against `choices` list
4. **Range check** — validates numeric bounds (inclusive/exclusive)
5. **List item check** — validates element types in list fields

Errors from `validate_structured_config` prefix the key with the section
path (e.g. `detectors.clipping.clip_consecutive`) for UI disambiguation.

---

## 17. CLI App (`sessionprep.py`)

A thin shell (~770 lines) that imports everything from `sessionpreplib`:

1. **argparse** — defines all CLI arguments (same flags as original script)
2. **Config conversion** — `vars(args)` merged with `default_config()`
3. **Pipeline construction** — `default_detectors()` + `default_processors()`
4. **Rich rendering** — progress bars, panels, diagnostic summary, fader table
5. **Report/JSON writing** — `generate_report()` and `save_json()` for file outputs
6. **Backup handling** — backs up originals when overwriting

The CLI contains **zero** analysis, detection, processing, or DSP logic.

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
`Processor.render_html()` accepts `compact=True` and `narrow=True`;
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
| `widgets.py`              | `BatchEditTableWidget`, `BatchComboBox` — reusable batch-edit base classes preserving multi-row selection across cell-widget clicks (zero app imports)                                                                                                                                                                                                                                        |
| `log.py`                  | `dbg(msg)` — lightweight debug logging to stderr, gated by `SP_LOG_LEVEL=DEBUG`. Timestamped output with caller class name. Used by `pipeline.py`, `dawproject.py`, and other modules via conditional import.                                                                                                                                                                                   |
| `state.py`                | `WorkspaceState` — shared cross-phase desktop state (session, summary, source/topology paths, config/presets/overrides, groups, DAW bindings, peak cache) |
| `shell.py`                | `MainWindowShell` — typing `Protocol` exposing the narrow shell surface (status bar, progress panel, phase tabs, dialog parent, batch mode) to controllers |
| `progress.py`             | `ProgressCoordinator` — per-phase `ProgressPanel` coordinator and foreground/background progress ownership |
| `batch/controller.py`     | `BatchQueueController` — owns `BatchManager`, `BatchQueueDock`, `.spbatch` save/load, and batch shutdown deferral |
| `analysis/config_controller.py` | `SessionConfigController` — Phase 2 Config tab, preset switching, session overrides, dirty markers, and `ConfigChangeImpact` routing |
| `analysis/analysis_controller.py` | `AnalysisPrepareController` — Phase 1/2 analysis workers, repair-plan coalescing, Prepare execution, and output-gain recovery dialog |
| `analysis/persistence_controller.py` | `SessionPersistenceController` — folder opening, `.spsession` save/load/restore, workspace reset, and background peak-cache builds |
| `analysis/worker.py` | Background workers for analysis, per-track and batch repair planning, Prepare, DAW connectivity, folder discovery and transfer. |
| `daw/page.py`             | `DawSetupPage` — Phase 3 DAW Transfer toolbar, setup table, folder tree, and project name controls |
| `daw/controller.py`       | `DawTransferController` — DAW processor selection, check/fetch/transfer/sync, folder tree, drag-and-drop track assignment, Track Name inline editing, duplication with `-[N]` naming |
| `topology/page.py`        | `TopologyPage` — Phase 1 Track Layout toolbar, input/output trees, and preview panel |
| `topology/controller.py`  | `TopologyController` — Phase 1 Channel Topology UI, "Scan subfolders" checkbox (recursive discovery), Apply worker, collapsible waveform preview |
| `topology/input_tree.py`  | `InputTree` — QTreeWidget for source tracks, drag-out of channels via custom MIME |
| `topology/output_tree.py` | `OutputTree` — QTreeWidget for output tracks, drag-in from input tree, internal channel reorder with insert-position line, cross-file channel moves |
| `topology/operations.py`  | Topology mutation functions: add/remove/reorder/move/wire channels, rename/remove outputs |
| `detail/controller.py`    | `TrackDetailController` — file detail view, waveform display, detector overlay panel, playback toolbar wiring |
| `detail/repair_preview.py`| `RepairPreview` — async original/corrected audition and waveform/spectrogram preview lifecycle |
| `detail/playback.py`      | `PlaybackController` — sounddevice OutputStream lifecycle, QTimer cursor updates, signal-based API |
| `detail/report.py`        | HTML rendering: `render_summary_html()`, `render_fader_table_html()`, `render_track_detail_html()` |
| `session/io.py`           | Session save/load — serialises full analysis state (detector + processor results, user edits, recursive_scan flag) to `.spsession` JSON without re-running analysis. Versioned format (v4) with forward-compatible migrations. |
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
| `waveform/panel.py`       | `WaveformPanel` — composite widget: persistent preview header + view settings + `WaveformWidget` + transport bar. Reused in Phase 1 (topology preview) and Phase 2 (file detail)                                                                                                                                                                                                                                       |
| `waveform/widget.py`      | `WaveformWidget` — thin orchestrator coordinating `WaveformRenderer` and `SpectrogramRenderer`; paintEvent, mouse/keyboard event handlers, zoom/pan API, public setters                                                                                                                                                                                                                       |
| `prefs/section_card.py`   | `SettingsSectionCard` and keyboard-accessible `CollapsibleSectionCard` grouping parameters under semantic headers with optional status badges. |
| `prefs/help_dock.py`      | `ParamHelpDock` (`340 px` right-side dock) and `ParamHelpPopover` (`< 900 px` floating fallback) rendering structured `ParamHelp` HTML (impact/reference pills, active option tables, `Lower ← → Higher` scales, interactions, and monospace key/range footers). |
| `prefs/help_controller.py` | `SettingsHelpController` owning `? Help` toggle, per-row `?` triggers, `F1`, 3-step `Esc` cascade, focus-follow, `< 900 px` responsive switching, and live `Filter settings…` across rows, cards, and navigation trees. |
| `prefs/signal_chain_preview.py` | Read-only `SignalChainPreviewWidget` showing live Pro Tools and DAWproject gain-staging signal paths inside their Gain Staging cards. |
| `prefs/param_form.py`     | Generic widget factory — `ParamSpec` protocol, `PathPickerMode`, `PathPicker`, `_RowHelpButton`, `_build_widget`, `_build_param_row`, grouped `_build_param_page`, `_set_widget_value`, `_read_widget`, concise tooltip/subtext builders, `sanitize_output_folder`. |
| `prefs/preset_panel.py`   | **Portable** `NamedPresetPanel` — reusable CRUD widget for named presets with add/duplicate/rename/delete signals. |
| `prefs/config_pages.py`   | SessionPrep-specific builders: `GroupsTableWidget`, `DawProjectTemplatesWidget`, `build_config_pages`, `load_config_widgets`, `read_config_widgets`, `install_dawproject_trim_wiring`. |
| `prefs/protools_prefs.py` | `ProToolsTemplatesWidget`, `install_protools_mode_wiring` (collapsible PTSL drawer + live Signal Chain Preview), and `install_protools_trim_plugin_wiring` (AAX cache gating + inline recovery banner). |
| `prefs/page_general.py`   | `GeneralPage` — app-level settings (`_APP_PARAMS` list drives `_build_param_page`; `widget_hint="path_picker_folder"` on `default_project_dir` auto-generates a `PathPicker`).                                                                                                                                                                                                                |
| `prefs/page_colors.py`    | `ColorsPage` — editable color palette table with `load`/`commit`/`color_provider` interface.                                                                                                                                                                                                                                                                                                  |
| `prefs/page_groups.py`    | `GroupsPage` — named group presets using `NamedPresetPanel` + `GroupsTableWidget` with `load`/`commit` interface.                                                                                                                                                                                                                                                                             |
| `prefs/dialog.py`         | `PreferencesDialog` — thin ~270-line orchestrator wiring all pages, managing config presets via `NamedPresetPanel`, and handling save with validation.                                                                                                                                                                                                                                        |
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
`SessionPrepWindow` composes `WorkspaceState`, `ProgressCoordinator`, `Phase2Page`, and the focused `QObject` controllers (`TopologyController`, `DawTransferController`, `TrackDetailController`, `TrackTableController`, `GroupsController`, `SessionConfigController`, `AnalysisPrepareController`, `SessionPersistenceController`, `BatchQueueController`) with zero mixin inheritance and centralized Qt signal wiring.

### 18.4 Key Design Decisions

- **BatchEditTableWidget** (`widgets.py`) is a generic `QTableWidget` subclass
  that preserves multi-row selection when a persistent-editor cell widget (e.g.
  a `QComboBox`) receives focus.  The core mechanism is a `selectionCommand()`
  override that returns `NoUpdate` when Qt's internal
  `checkPersistentEditorFocus()` would otherwise `ClearAndSelect`.  This
  replicates the behaviour found in Pro Tools, where Shift-selecting multiple
  tracks and Alt-clicking a control (send, insert, etc.) applies the change to
  all selected tracks.  The modifier key combination is **Alt+Shift**.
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
- **PlaybackController** encapsulates all `sounddevice` state with a
  signal-based API (`cursor_updated`, `playback_finished`, `error`).
  `mainwindow.py` has zero direct `sd` usage.
- **WaveformWidget** supports two display modes: **waveform** (default) and
  **spectrogram**. Issue overlays from `IssueLocation` objects are rendered in
  both modes. Per-channel regions are drawn in the corresponding channel lane;
  whole-file issues span all channels. Issues with `freq_min_hz`/`freq_max_hz`
  render as frequency-bounded rectangles in spectrogram mode (mapped via mel
  scale); without frequency bounds the overlay spans the full frequency range.
  Tooltips use a 5-pixel hit tolerance for narrow markers. Overlays and tooltips
  are filtered by `_enabled_overlays` — only detectors checked in the Detector
  Overlays dropdown are painted/hoverable.
  Additional features:
  - **Persistent preview header** — local disclosure plus Fit, Zoom In/Out and
    Scale Up/Down icon buttons. Phase 1 also places its mode/display menus here.
    Expanded File detail keeps its mode/display/overlay and RMS controls in the
    view-settings row:
    `[▾ Waveform/Spectrogram] [▾ Display] [▾ Detector Overlays] [Peak / RMS Max] [RMS L/R] [RMS AVG]`
    The Display Mode dropdown (leftmost) uses a `QActionGroup` for mutual
    exclusivity between waveform and spectrogram. The Display dropdown
    contains spectrogram-specific settings (FFT Size, Window, Color Theme,
    dB Floor with presets −120..−20, dB Ceiling with presets −30..0) and is
    only visible in spectrogram mode. Waveform-only controls (Peak/RMS Max,
    RMS L/R, RMS AVG) are hidden in spectrogram mode. The Detector Overlays
    dropdown is a `QToolButton` with a `QMenu` of checkable actions, one per
    detector that produced issues for the current track (visible in both
    modes). All unchecked by default. Detectors suppressed by `is_relevant()`
    are excluded. The button label shows a count when items are checked
    (e.g. "Detector Overlays (2)"). Menu is rebuilt on track selection and
    on classification override changes.
  - **Spectrogram mode** — mel spectrogram (256 mel bins) computed via
    `sessionpreplib.spectrum` in a background thread (`WaveformLoadWorker`).
    Configurable FFT size, window type, dB floor/ceiling, and colormap.
    Colormap registry (`SPECTROGRAM_COLORMAPS`): magma, viridis, grayscale
    (256-entry RGBA LUTs). Frequency axis with mel-spaced ticks at 50, 100,
    200, 500, 1k, 2k, 5k, 10k, 20k Hz. Cached `QImage` keyed by view
    params for efficient repainting.
  - **Horizontal time scale** — time axis at the bottom of the waveform area.
  - **dB measurement scale** (waveform mode) — left/right margins (30 px)
    with dBFS tick labels (0, −3, −6, −12, −18, −24, −36, −48, −60), tick
    marks, and faint connector lines spanning the waveform area. Adaptive
    spacing (min 18 px between ticks, lane-edge padding to prevent
    cross-channel overlap). Scale adjusts dynamically with vertical resize
    and `_vscale`.
  - **Peak marker ("P")** — dark violet solid vertical line at the sample
    with the highest absolute amplitude across all channels. A small
    horizontal crosshair is drawn at the peak amplitude on the owning
    channel only. Hovering shows "Peak: X.X dBFS" tooltip. Controlled
    by the "Peak / RMS Max" toggle (default: on).
  - **Max RMS marker ("R")** — dark teal-blue solid vertical line at the
    centre of the loudest momentary RMS window (combined across channels).
    Horizontal crosshair on the positive side of each channel lane.
    Hovering shows "Max RMS: X.X dBFS" tooltip. Controlled by the same
    "Peak / RMS Max" toggle.
  - **RMS L/R overlay** — per-channel RMS envelope curve (yellow), toggled
    via the "RMS L/R" toolbar button.
  - **RMS AVG overlay** — combined (average) RMS envelope curve (orange),
    toggled via the "RMS AVG" toolbar button.
  - **Mouse guide** — a thin grey dashed crosshair follows the mouse cursor.
    In waveform mode, the corresponding dBFS value is shown at the scale
    margins. In spectrogram mode, the corresponding frequency (Hz) is shown.
    The guide disappears when the mouse leaves the widget.
  - **Mouse navigation** — Ctrl+wheel for horizontal zoom, Ctrl+Shift+wheel
    for vertical zoom (amplitude in waveform, frequency range in spectrogram),
    Shift+Alt+wheel for frequency panning (spectrogram only), Shift+wheel
    for horizontal scroll.
- **`detail/report.py`** contains pure HTML-building functions (no widget references),
  making them independently testable.
- **`prefs/` subpackage** implements a layered, portable preferences framework:
  - **Portable layer** (`param_form.py`, `preset_panel.py`) has zero
    sessionpreplib dependency and can be copied to any PySide6 project.
  - **App-specific layer** (`config_pages.py`, `page_*.py`, `dialog.py`)
    contains SessionPrep-specific builders, page classes, and the
    orchestrator dialog.
  - **Widget factory** (`_build_widget`) resolves widgets in priority order:
    (1) `widget_hint` override → `PathPicker` or future custom widgets,
    (2) `choices` → `QComboBox`, (3) `type` → spinbox/checkbox/line-edit.
    Adding a new custom widget type requires only a new branch in
    `_build_widget` and a `widget_hint=` on the relevant `ParamSpec`.
  - **`PathPicker`** is a self-contained folder/file picker widget (label +
    `QLineEdit` + Browse + reset button + optional recursive checkbox).
    Activated by `widget_hint="path_picker_folder"` / `"path_picker_file"` /
    `"path_picker_save"`.
  - Use `FormSpinBox` and `FormDoubleSpinBox` from `sessionprepgui.controls`
    for numeric form fields. Use `FormActionButton` and `FormBrowseButton` for
    paired actions. The shared theme matches their painted height to dropdowns
    and text fields at the current font size. Numeric fields retain Qt steppers.
    DAWproject template rows size to these editors' preferred heights.
  - **Field Reset** paints 16 px artwork within a target of at least 32 × 32 px.
    Its face follows the painted height of the companion field or Browse
    button. A checkbox row centers a 24 px face on the indicator.
  - **Page interface** — every page class (`GeneralPage`, `ColorsPage`,
    `GroupsPage`) implements `load(config)`, `commit(config)`, and
    `validate() → str | None`. All read/write goes through `_set_widget_value`
    / `_read_widget`, which dispatch uniformly across all widget types
    including `PathPicker`.
  - **`PreferencesDialog`** is a ~270-line thin orchestrator. Two-tab layout:
    - **Global** tab — General, Colors, Groups pages in a tree + stacked widget.
    - **Config Presets** tab — `NamedPresetPanel` CRUD + Analysis, Detectors,
      Processors, DAW Processors pages.
  - Each parameter gets a visible description subtext, a rich tooltip (key
    name, default, range), and a reset-to-default button (`SP_BrowserReload`).
- **Toolbar config preset chooser** — the analysis toolbar includes a
  "Config:" combo that shows available config presets. Switching presets
  with an active session warns the user, then resets session config and
  triggers re-analysis while preserving group assignments.
- **Session Config tab** — a per-session config override editor (tree +
  stacked widget) that mirrors the Config Presets layout. Initialised from
  the active global config preset on first analysis. Edits take effect
  immediately via `_flat_config()` without needing to save. A "Reset to
  Preset Defaults" button restores the global preset values.
- **HiDPI scaling** is applied via `QT_SCALE_FACTOR` environment variable,
  read directly from the JSON config file before `QApplication` is created
  (bypassing the validate-and-merge path to avoid side effects).
- **File-based processing pipeline** — an opt-in, non-destructive workflow
  for generating processed audio files. The pipeline is controlled by three
  UI elements:
  - **Prepare button** (analysis toolbar, right-aligned) — triggers
    `PrepareWorker` → `Pipeline.prepare()`. Text reflects staleness state:
    "Prepare" (never run), "Prepare ✓" (ready), "Prepare (!)" (stale).
    Enabled after analysis completes.
  - **Processing column** (analysis table, column 7) — per-track multiselect
    `QToolButton` with a checkable `QMenu` listing all enabled
    `AudioProcessor` instances. Label shows "Default" (current selection
    matches each processor's configured `default` value), "None" (all
    skipped), or comma-separated shorthands (e.g. `BN, MD`) for a
    non-default partial selection. Active corrections give the button the
    label "Repairs". The **Track repairs…** action is also available with
    normalization disabled. Toggling a processor adds/removes its ID from
    `track.processor_skip` and marks the Prepare state as stale. Editable
    only in the analysis phase.
  - **Use Processed toggle** (setup toolbar) — checkable `QAction` that
    sets `session.config["_use_processed"]`. Label shows "Use Processed:
    On/Off" with "(!) " appended when `prepare_state == "stale"`. Enabled
    only when `prepare_state` is `"ready"` or `"stale"`. Both DAW adapters
    verify the selected file revision. Processed transfer requires a current
    Prepare and uses the fader offset recorded with the output. Original
    transfer uses the routed source at zero fader compensation.
  - **Staleness triggers** — changing gain, classification, RMS anchor,
    per-track processor or repair selection, or re-analyzing transitions
    `prepare_state` from `"ready"` to `"stale"`, updating both the Prepare
    button and Use Processed toggle labels. Prepare takes a snapshot of its
    inputs. An edit during writing makes that output stale until the next Prepare.
  - **Output directory** — `config["app"]["phase2_output_folder"]` defaults
    to `sp_02_prepared`, relative to the session source directory.
- **Recursive folder scanning** — the Phase 1 toolbar includes a "Scan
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
- **DAW integration** — the Phase 3 (DAW Transfer) tab provides a toolbar with
  Connect/Check, Fetch, Auto-Assign, Transfer, and Sync actions. A combo box
  selects the active DAW processor. The left side shows a setup table with
  columns: checkmark (assigned?), File, **Track Name** (inline-editable),
  Ch, Clip Gain, Fader Gain, Group. The Track Name column displays
  `TransferEntry.daw_track_name` and is editable via double-click; changes
  are committed to the model and reflected in the folder tree. The right side
  shows a folder tree (from `_FolderDropTree`) that supports drag-and-drop
  assignment of tracks to folders. Assigned tracks display both the
  `daw_track_name` and `output_filename` (as `"track_name ← filename"`)
  when they differ. The "Duplicate for DAW" context menu action creates new
  manifest entries sharing the same output file with `-[N]` suffixed track
  names (first duplication renames the original to `-[1]`, new entry gets
  `-[2]`, subsequent duplications increment). Transfer runs asynchronously
  via `DawTransferWorker`, with a progress panel (label + `QProgressBar`)
  below the tree that auto-hides 2 seconds after completion.
- **Waveform worker cancellation** — `WaveformLoadWorker` and
  `SpectrogramRecomputeWorker` carry a `threading.Event` cancellation flag.
  When the user switches tracks, the old worker is cancelled (flag set)
  before a new one starts. The `run()` method checks the flag between every
  expensive phase (channel split, peak finding, per-channel RMS cumsum,
  spectrogram) and exits early if set, preventing CPU pileup from stacked
  background threads.
- **Auto-Group** — the analysis toolbar includes an "Auto-Group" button
  (right-aligned, next to Prepare). When clicked, it reassigns all OK tracks
  to groups based on the active group preset's keyword matching rules (using
  `matches_keywords()` from `utils.py`). Tracks are matched against each
  group's patterns in order; unmatched tracks are unassigned. A confirmation
  dialog shows the track count before proceeding. After assignment, the
  analysis table, setup table, and group combos are refreshed. The fader
  table in the report is also rebuilt to reflect the new groupings.
- **DAW connection error handling** — when `check_connectivity()` fails
  (e.g. Pro Tools not running), the GUI shows a `QMessageBox.warning` dialog
  with the error message, constrains the status label width to prevent
  toolbar overflow, and keeps all toolbar buttons functional for retry.
- **Config refresh before transfer/prepare** — both `_do_daw_transfer` and
  `_on_prepare` call `self._session.config.update(self._flat_config())`
  before starting the worker, ensuring that processor enabled/disabled
  changes made in the session Config tab after analysis take effect in the
  Pipeline (which re-configures and re-filters processors from `session.config`
  in its constructor).
- The GUI contains **zero** analysis, detection, processing, or DSP logic —
  all analysis runs through `sessionpreplib` via `AnalyzeWorker`.

### 18.5 Persistent Configuration (`sessionprep.config.json`)

The GUI stores all settings in a JSON config file in the OS-specific user
preferences directory:

| OS      | Path                                                                              |
|---------|-----------------------------------------------------------------------------------|
| Windows | `%APPDATA%\sessionprep\sessionprep.config.json`                                   |
| macOS   | `~/Library/Application Support/sessionprep/sessionprep.config.json`               |
| Linux   | `$XDG_CONFIG_HOME/sessionprep/sessionprep.config.json` (defaults to `~/.config/`) |

**Four-section format** — separates global settings from named presets:

```json
{
    "app": {
        "scale_factor": 1.15,
        "_scale_factor_default_version": 2,
        "report_verbosity": "normal",
        "output_folder": "",
        "phase1_output_folder": "sp_01_tracklayout",
        "phase2_output_folder": "sp_02_prepared",
        "recursive_scan": false,
        "spectrogram_colormap": "magma",
        "invert_scroll": "default",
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
            { "name": "Kick", "color": "Guardsman Red", "gain_linked": true, "daw_target": "Kick" },
            { "name": "Snare", "color": "Dodger Blue Light", "gain_linked": true, "daw_target": "Snare" },
            "..."
        ]
    }
}
```

- **`app`** — global application settings (HiDPI scale, colormap, scroll
  direction, default project directory, active preset names, Phase 1/2
  output folder names, recursive scan toggle); not consumed by the
  analysis pipeline
- **`colors`** — global color palette (name + ARGB hex pairs), referenced
  by group presets
- **`config_presets`** — named config presets, each containing five
  sub-sections: `analysis`, `detectors`, `processors`, `daw_processors`,
  `presentation`. `app.active_config_preset` selects the initial preset
  for new projects. Each open project has its own selection under Phase 2
  Config.
- **`group_presets`** — named group presets (lists of track group dicts
  with name, color, gain-linked, daw-target). Managed via the Preferences
  dialog (Global → Groups) and the toolbar "Group:" combo.

Session-specific values (`group`, `anchor`) are **not** stored in the config file — they are per-session and saved in session project files.

**Config presets vs. session config:**

Config presets define the defaults for analysis parameters, detector
thresholds, processor targets, and DAW processor settings. A session stores
the selected preset name and explicit overrides keyed by field, such as
`daw_processors.protools.protools_temp_dir`. `resolve_session_config()`
overlays those values on the current preset. The GUI renders the effective
fields, and `_flat_config()` flattens that model for workers. An edit that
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

**Lifecycle:**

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
5. The **Preferences dialog** provides a two-tab UI for editing all settings.
   Saving refreshes the active project's inherited fields. Effective DAW
   changes rebuild the Phase 3 processors, and display changes refresh the
   reports. Analysis changes take effect on the relevant rerun. An in-flight
   Create uses the settings selected and validated when it started.

The CLI is **not** affected by this file — it continues to use its own
`default_config()` + command-line arguments.

### 18.5 Waveform Peak Cache

Waveform rendering uses a **pre-computed peak mipmap cache** (similar to
Cubase/Reaper `.peaks` files) to avoid expensive raw-sample downsampling on
every paint. The cache is built eagerly in the background and persisted to disk
as binary `.peaks` files in `sp_peaks/by-source/`. A digest of the relative
audio path, including its extension, distinguishes equal basenames while
allowing a project folder to move. Older stem-only entries are rebuilt on demand.

**Architecture:**

```mermaid
graph LR
    A[Folder Open] --> B["_on_phase1_done()"]
    B --> C["PeakBuildWorker (bg thread pool)"]
    C --> D["sp_peaks/by-source/*.peaks files"]
    C --> E["In-memory _peak_cache dict"]
    E --> F["WaveformRenderer.set_peak_data()"]
    F --> G["query_peaks_fast() → instant paint"]
```

**File format (`SPK1`):**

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

**Integration points:**

- `settings.py` — `peak_cache_folder` default (`"sp_peaks"`), added to
  `skip_folders` so the cache directory is not scanned as audio content.
- `analysis/persistence_controller.py` — `start_peak_build()` triggered via
  `AnalysisPrepareController.peak_build_requested` after Phase 1/2 completion
  and during session restore. Maintains `state.peak_cache` dict
  (normalized absolute source path → `PeakData`). Reopening queues original
  inputs and routed files in one job. Queued deliveries identify their job
  explicitly. Worker cleanup runs in `clear_workspace()`.
- `topology/controller.py` — injects `PeakData` into the Phase 1 waveform display
  via `set_peak_data()` after `set_precomputed()`. Passes `peaks_dir` to
  `TopologyApplyWorker` so output files get cached during Apply.
- `detail/controller.py` — injects `PeakData` into the Phase 2 waveform display
  after `set_precomputed()`.
- `analysis/worker.py` — `TopologyApplyWorker` builds and saves `.peaks` files
  immediately after writing each output file.
- `waveform/renderer.py` — `_build_peaks()` uses `query_peaks_fast()` when
  `PeakData` is available, falling back to raw-sample downsampling otherwise.

**Staleness:** Each `.peaks` file stores the source file's `mtime`. On load,
`load_peaks()` compares the stored mtime against the current source file; stale
caches return `None` and are silently rebuilt.

**Instant Preview Mode (`set_preview_mode`):**
To eliminate visual latency caused by heavy audio file disk I/O, the UI supports
an **Instant Preview Mode**. If a track is selected and its `.peaks` cache exists,
the GUI initializes the `WaveformWidget` with dummy empty channels and applies the
peak cache immediately. This renders the perfect waveform visualization instantaneously
(zero disk I/O, zero CPU). Asynchronously, `AudioLoadWorker` and `WaveformLoadWorker`
load the full audio data in the background. When they complete, they seamlessly replace
the dummy channels to enable the Mel Spectrogram, RMS envelope, and audio playback.
If a peak cache finishes building *while* the UI is blocked loading audio, the UI
aggressively pushes the new peak cache to instantly resolve the loading state.

### 18.6 Pro Tools Strip Silence Engine & Phase 3 Live Preview

Non-destructive Strip Silence is layered strictly across library DSP, `.ptx`/PTSL backends, and a dedicated Phase 3 preview controller (zero Strip Silence UI in Phase 2):

- **Pure DSP (`sessionpreplib/strip_silence.py`):** Computes a compact 1 ms channel-linked `StripPeakEnvelope` in bounded streaming chunks (`compute_peak_envelope`, `compute_peak_envelope_for_file`) and vectorized subclip intervals (`compute_strip_regions_from_envelope` in `< 1 ms` typical), plus `resolve_track_strip_decision` and `default_group_strip_silence`.
- **Offline `.ptx` & Live PTSL (`sessionpreplib/ptx/writer.py`, `writer_media_mutations.py`, `patch_clips.py`, `daw_processors/protools_ptx*.py`, `ptsl_helpers.py`, `protools.py`):** `OfflineAudioTrackRequest.clips` emits unplaced parent clips + sorted non-overlapping child subclips across `0x262A`/`0x1054`/`0x2637`; `patch_add_fades_on_buffer` / `PtxPatchBuilder.add_fades` writes all micro-fades in one O(F) pass; Live PTSL rescales mixed-SR coordinates and uses `CId_CreateAudioClips` (`127`) + `CId_SpotClipsByID` (`124`) with a `< 2025.06` Samples-counter `SetTimelineSelection` + `Clear` fallback.
- **Phase 3 Preview & Preferences GUI (`sessionprepgui/daw/strip_bar.py`, `strip_controller.py`, `prefs/param_form.py`, `prefs/protools_prefs.py`, `waveform/widget.py`, `waveform/panel.py`):** `StripSilencePreviewController` manages a bounded LRU envelope cache (`OrderedDict`, max 64, keyed by `(filepath, st_mtime_ns)`), generation-guarded background workers (`_StripEnvelopeWorker`, `_Phase3AudioWorker`, `WaveformLoadWorker`), immediate read-only `WaveformWidget` overlays (`set_strip_silence_overlay`), `Skip stripped gaps` playback cursor jumping (`next_kept_playback_sample`), and dotted `session_overrides` defaults without mutating global Preferences or adding state to `SessionPrepWindow` mixins.

---

## 19. Migration Notes

### 19.1 Mapping from Original Code to Library

| Original (`sessionprep.py`)                               | Library location                                                |
|-----------------------------------------------------------|-----------------------------------------------------------------|
| `parse_arguments()`                                       | `sessionprep.py` (CLI only)                                     |
| `analyze_audio()`                                         | `audio.py` (DSP) + individual detectors                         |
| `check_clipping()` / `detect_clipping_ranges()`           | `audio.py` + `detectors/clipping.py`                            |
| `subsonic_ratio_db()`                                     | `audio.py` (`subsonic_stft_analysis`) + `detectors/subsonic.py` |
| `calculate_gain()`                                        | `processors/peak_capped_rms.py`                                 |
| `matches_keywords()`                                      | `utils.py`                                                      |
| `parse_group_specs()` / `assign_groups()`                 | `utils.py`                                                      |
| `build_session_overview()`                                | Session-level detectors + `rendering.py`                        |
| `build_diagnostic_summary()`                              | `rendering.py`                                                  |
| `render_diagnostic_summary_text()`                        | `rendering.py`                                                  |
| `print_diagnostic_summary()`                              | `sessionprep.py` (Rich)                                         |
| `generate_report()` / `save_json()`                       | `sessionprep.py`                                                |
| `process_files()`                                         | `pipeline.py` + `sessionprep.py`                                |
| `protools_sort_key()`                                     | `utils.py`                                                      |
| `db_to_linear()` / `linear_to_db()` / `format_duration()` | `audio.py`                                                      |

### 19.2 Dependencies

| Package       | Used by                                                                                                             |
|---------------|---------------------------------------------------------------------------------------------------------------------|
| `numpy`       | `sessionpreplib` (core dependency)                                                                                  |
| `soundfile`   | `sessionpreplib/audio.py` (audio I/O)                                                                               |
| `scipy`       | `sessionpreplib/audio.py` (subsonic STFT), `sessionpreplib/spectrum.py` (preview spectra) — core dependency |
| `rich`        | `sessionprep.py` only — **not** a library dependency                                                                |
| `PySide6`     | `sessionprepgui` only — optional GUI dependency                                                                     |
| `sounddevice` | `sessionprepgui/detail/playback.py` only — optional GUI dependency                                                  |

### 19.3 Layer Cake

```
SessionQueue                          manages N jobs, priority-ordered
  +-- SessionJob                      one session dir + config + status
       +-- Pipeline                   configured per-job via factory
            |-- analyze()             -> TrackDetectors (topo-sorted)
            |                         -> SessionDetectors
            |-- plan()                -> AudioProcessors (priority-sorted)
            |                         -> Group levelling + fader offsets
            |-- prepare()             -> Apply per-track processors, write to output dir
            |                         -> Respects processor_skip, sets prepare_state
            +-- execute()             -> AudioProcessors.apply() + file write (CLI legacy)

DawProcessor (orchestrated by GUI/CLI, outside Pipeline)
  |-- check_connectivity()            -> verify DAW is reachable
  |-- fetch(session)                  -> pull DAW state into session.daw_state
  |-- transfer(session)               -> full push (builds + executes DawCommands)
  |                                   -> uses processed files when _use_processed is on
  |-- sync(session)                   -> incremental delta push
  +-- execute_commands(session, cmds)  -> ad-hoc commands from GUI tools
```


Detector finding Actions are prepared once with the report: Visualize is offered
only for valid in-bounds `IssueLocation` samples/channels and nonempty labels;
Help stays independent. `ReportBrowser.visualizeRequested` dispatches cached
links, including keyboard activation. `TrackDetailController` revalidates the current
session, track identity, report generation, detector relevance and suppression
before selecting the detector's actual issue labels. Both presentation and
incremental file refresh use the same validated overlay list. Session detectors
without `is_relevant` are supported.

Visualize replaces detector-overlay memory and menu/count, expands the shared
panel and fits the complete timeline without changing RMS/marker flags, Help or
disclosure. A pending request is scoped to the report generation and only the
latest is fitted when preview/full data becomes ready. Manual overlay selection
cancels a pending automatic fit. Worker-identity guards reject stale waveform
and audio callbacks even for the same track. A terminal missing/read-error
preview clears loading and rejects Visualize with a status-bar retry instruction;
a subsequent file reload clears that terminal state. No playback or analysis is
triggered by report navigation.

Pro Tools Utils applies `0.82 * 2 / 3` of available width at first show only when
the full monitor geometry has an aspect ratio of at least 2:1. Normal displays
retain `0.82`; existing minimum sizes, margins, centering, user resizing and
content-dependent height remain. Focused detector action, Help, shared splitter
and monitor-geometry tests cover these contracts.

---

## 20. Code Quality & Automated Architecture Guardrails

The unit test suite (`tests/unit/test_architecture_boundaries.py`) and static
tools (`ruff`, `mypy`) enforce the following engineering invariants on every
change:

1. **Function size and parameter plumbing:** Production functions/methods in
   `sessionpreplib/`, `sessionprepgui/`, `sessionprep.py`, and
   `sessionprep-gui.py` must stay at **≤ 80 physical lines** (target ≤ 60), and
   internal helpers (`_*`, non-dunder) must take **≤ 9 parameters** (target ≤ 8,
   excluding `self`/`cls`). Bundle shared helper context/options into small
   frozen dataclasses instead of threading wide parameter lists across call
   layers.
2. **Package-wide static typing & structured payloads:** `[tool.mypy] files` in
   `pyproject.toml` covers entire package roots (`sessionpreplib`,
   `sessionprepgui`, `sessionprep.py`) with zero per-file allowlists and zero
   errors. Cross-module payloads use typed dataclasses or `TypedDict` contracts
   (such as `RmsMeasurementKey`, `NormalizationData`, `ProToolsDawState`,
   `DawprojectDawState`, and `PatchSummary`) rather than ad-hoc string-keyed
   dictionaries or `getattr()` on known models.
3. **Domain naming alignment:** Internal modules, classes, and theme tokens
   track the active domain design (`PeakCappedRmsProcessor` in
   `peak_capped_rms.py`, `FILE_COLOR_PEAK_CAPPED` / `FILE_COLOR_RMS_TARGET`),
   while backward compatibility for persisted config/session/JSON IDs (such as
   `"bimodal_normalize"`) is isolated strictly to ID constants and migration /
   deserialization boundaries.
4. **Focused, behavior-named unit tests:** Unit test functions in
   `tests/unit/test_*.py` must stay **≤ 120 lines**, be named after the
   behavior or invariant verified (never review rounds), and reserve mocks for
   true external boundaries (DAW/PTSL IPC, audio devices, Qt modals, filesystem
   fault injection) rather than lightweight internal models.
5. **Layering & acyclicity:** `sessionpreplib` has zero GUI/CLI imports and an
   acyclic internal import graph; `sessionpreplib.ptx` enforces strict L0–L5
   layering; `SessionPrepWindow` composes controllers without mixins; and
   `QThread` subclasses never shadow `QThread.finished`.
