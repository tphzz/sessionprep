# SessionPrep — CLI & Python Automation Guide

SessionPrep's core analysis, corrective repair, and gain-staging logic lives in `sessionpreplib`. Alongside the desktop GUI, it can be driven from the `sessionprep` command-line tool or batch-automated directly from Python scripts.

The CLI covers Phase 2 workflows: batch diagnostics, optional whole-track corrective repairs, Peak-Capped RMS gain staging, gain-linked grouping, prepared WAV export, and text/JSON reports. Interactive Track Layout (Phase 1), Session Assembly (Phase 3), and Pro Tools Utils live in the desktop GUI (see [README.md](../README.md) and [REFERENCE.md](REFERENCE.md)).

---

## Table of Contents

1. [Installation & Running](#1-installation--running)
2. [Usage Examples](#2-usage-examples)
3. [Output Files & Backup Safety](#3-output-files--backup-safety)
4. [Command-Line Flags](#4-command-line-flags)
5. [Python Batch Automation (`sessionpreplib`)](#5-python-batch-automation-sessionpreplib)

---

## 1. Installation & Running

Standalone downloads on the GitHub Releases page ship the desktop GUI. To use the `sessionprep` CLI, run directly from a repository checkout or install the Python package:

### From source / Python package

```bash
git clone https://github.com/tphzz/sessionprep.git
cd sessionprep
uv run --extra cli python sessionprep.py /path/to/tracks
```

Or install into an existing Python 3.13 environment:

```bash
pip install ".[cli]"
sessionprep /path/to/tracks
```

Check the installed version with `sessionprep --version`. Adjust log verbosity via `SP_LOG_LEVEL` (`DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL`, or `NONE`).

---

## 2. Usage Examples

### Basic analysis (dry-run, read-only)

```bash
sessionprep /path/to/tracks
```

Runs all enabled detectors and computes planned gains and inverse fader offsets without writing any audio files.

### Execute processing (writes to `processed/`)

```bash
sessionprep /path/to/tracks -x
```

### Apply corrective repairs to matching tracks

```bash
sessionprep /path/to/tracks --fix dc --fix subsonic --low-cut-hz 10 --execute
```

Omit `--execute` to preview which tracks qualify before rendering. Add `--fix ultrasonic` for eligible sources at 50 kHz or higher.

### Force peak targeting by track name & cap maximum boost

```bash
sessionprep /path/to/tracks -x --force_peak "kick|snare|tom" --max_gain_db 18
```

### Hotter calibration (modern plugins)

```bash
sessionprep /path/to/tracks -x --target_rms -16
```

### Safety-first RMS anchor (strict max window)

```bash
sessionprep /path/to/tracks -x --rms_anchor max
```

### Tune the relative gate (sparse tracks)

```bash
sessionprep /path/to/tracks -x --gate_relative_db 30
```

### Anchor track (keep one fader at 0 dB)

```bash
sessionprep /path/to/tracks -x --anchor "Kick"
```

### Raw / unmixed multitracks (unity faders)

```bash
sessionprep /path/to/tracks -x --unity-faders
```

Applies full Peak-Capped RMS gain staging and linked group gains while leaving all planned faders at `0.0 dB` unity (alias: `--ignore-balance`). Without `--unity-faders` or `--gain-staging-off`, standalone CLI runs default to `preserve_mix` (inverse faders).

### Diagnostics & repairs only (bypass gain staging)

```bash
sessionprep /path/to/tracks -x --gain-staging-off --fix dc --fix subsonic
```

Bypasses Peak-Capped RMS gain staging (`0.0 dB` gain and `0.0 dB` faders) while still running all diagnostic detectors and applying requested corrective repairs (alias: `--no-gain-staging`). Any fixed-point `.wav`/`.aif`/`.aiff` filter overshoot above `0 dBFS` is promoted losslessly to 32-bit float.

### Custom report filenames

```bash
sessionprep /path/to/tracks -x --report my_report.txt --json my_report.json
```

### Group related tracks (identical gain)

```bash
sessionprep /path/to/tracks -x --group Kick:kick,kick_sub --group OH:overhead,oh --group Toms:tom
```

Groups use `Name:pattern1,pattern2` syntax. Patterns support substring, glob (`*`/`?`), or exact match (suffix `$`). First match wins; overlapping matches emit a warning.

---

## 3. Output Files & Backup Safety

- Dry-run (default, without `-x`/`--execute`): prints the diagnostic summary and track table to the terminal without modifying files or creating output folders.
- Execute mode (`-x`/`--execute`): writes gain-adjusted (and optionally repaired) audio copies plus `sessionprep.txt` and `sessionprep.json` (schema v3.0) into `<directory>/processed/` (customizable via `--output_folder`). Source files are left untouched.
- In-place mode (`--overwrite`): copies originals into `<directory>/_originals/` (customizable via `--backup`) with an adjacent `.sessionprep-backup.json` receipt file before replacing source files. Keep each backup WAV paired with its receipt so later runs can verify the first-generation copy.
- Headroom protection: if a rendered track would clip its destination PCM encoding after repairs and gain, the CLI stops and reports the required gain reduction in `0.1 dB` steps instead of writing clipped audio.

---

## 4. Command-Line Flags

Run `sessionprep --help` for the live flag list. For detailed explanations of every detector, metric, and repair gate, see [REFERENCE.md](REFERENCE.md).

### Execution & output

| Flag | Default | Description |
|---|---|---|
| `directory` | required | Source folder containing audio tracks (`.wav`, `.aif`, `.aiff`) |
| `-x`, `--execute` | off | Write processed audio and reports (default is read-only analysis) |
| `--output_folder` | `processed` | Output subfolder for processed files and reports |
| `--overwrite` | off | Overwrite source files in place (creates verified backups first) |
| `--backup` | `_originals` | Backup folder name used with `--overwrite` |
| `--report` | `sessionprep.txt` | Text report filename |
| `--json` | `sessionprep.json` | JSON report filename (schema v3.0) |
| `--version` | — | Print `sessionprep <version>` and exit |

### Peak-Capped RMS gain staging & grouping

| Flag | Default | Description |
|---|---|---|
| `--target_rms` | `-18.0` | Target unweighted RMS level in dBFS (`target_rms <= target_peak`) |
| `--target_peak` | `-6.0` | Sample-peak ceiling / Peak-target level in dBFS |
| `--max_gain_db` | `24.0` | Maximum automatic boost cap in dB (`0.0` to `36.0`) |
| `--force_peak` | `""` | Case-insensitive regex forcing Peak-target mode on matching filenames |
| `--window` | `400` | Momentary RMS analysis window in ms |
| `--stereo_mode` | `avg` | Stereo RMS power mode (`avg` or `sum`) |
| `--rms_anchor` | `percentile` | Momentary RMS anchor strategy (`percentile` or `max`) |
| `--rms_percentile` | `95.0` | Percentile used when `--rms_anchor percentile` (`0`–`100` exclusive) |
| `--gate_relative_db` | `40.0` | Relative gate span below the loudest RMS window in dB |
| `--fader_headroom_mode` | `auto_balanced` | DAW-aware Ride-Room Profile in Preserve Mix (`auto_balanced` default, `auto_extra_room`, `auto_max_res`, `custom`). Passing `--fader_headroom_db` without `--fader_headroom_mode` automatically selects `custom`; combining `--fader_headroom_db` with an explicit `--fader_headroom_mode auto_*` raises a validation error |
| `--fader_headroom_db` | `8.0` | Explicit minimum dB of headroom at top of fader range when `--fader_headroom_mode custom` (`0` disables) |
| `--post-fader-headroom` / `--no-post-fader-headroom` | on | Symmetrically shift faders downward in Preserve Mix whenever needed so no active track or non-terminal bus exceeds `--post-fader-max-peak-db` post-fader while keeping pre-insert targets and dry mix balance unchanged |
| `--post-fader-max-peak-db` | `-1.0` | Maximum allowed post-fader sample peak in dBFS (`-24.0` to `0.0`) when `--post-fader-headroom` is enabled |
| `--fader_rebalance_mode` | `p95` | Outlier rebalance mode in Preserve Mix (`p100` strict — all tracks, `p95` ignore top 5% outliers at 8+ tracks, `p90` ignore top 10% at 5+ tracks) |
| `--fader_outlier_headroom_db` | `2.0` | Minimum upward fader room kept below the DAW fader ceiling for outlier tracks and eligible buses (`>= 0.0 dB`, also capped within `4.0 dB` above normal tracks) |
| `--outlier-relax` / `--no-outlier-relax` | off | Opt into bounded peak relaxation on outlier tracks (sample peak `<= min(-2.0, target_peak + 4.0) dBFS`, true peak `<= -1.0 dBTP`, RMS within `3.0 dB` of `target_rms`). Defaults to `off` in CLI (both dry-run and `-x`) so rendered WAVs strictly obey `target_peak`; pass `--outlier-relax` to opt in. In the GUI, non-destructive DAW staging defaults to `on`. |
| `--strict-bus-relaxation` / `--no-strict-bus-relaxation` | off | Lock bounded peak relaxation to `0 dB` on intermediate mixed buses while keeping outlier relaxation active on audio tracks |
| `--anchor` | none | Anchor track filename kept at `0.0 dB` fader offset (bypasses percentile rebalance & relaxation) |
| `--unity-faders`, `--ignore-balance` | off | Ignore incoming mix balance: apply technical Peak-Capped RMS gain (and linked groups) only and leave all faders at `0.0 dB` unity |
| `--gain-staging-off`, `--no-gain-staging` | off | Bypass Peak-Capped RMS gain staging (`0.0 dB` gain and faders) while keeping diagnostics and `--fix` corrective repairs active |
| `--group` | none | Repeatable `Name:pattern1,pattern2` gain-linked group specification |

Deprecated compatibility flags `--force_transient` (mapped to `--force_peak`), `--force_sustained`, and `--crest_threshold` are still accepted with deprecation warnings to stderr.

### Corrective repairs

| Flag | Default | Description |
|---|---|---|
| `--fix` | none | Repeatable repair selector: `dc`, `subsonic`, or `ultrasonic` |
| `--low-cut-hz` | `10.0` | Subsonic high-pass corner frequency in Hz (`5`–`40`) |

### Diagnostic thresholds

| Flag | Default | Description |
|---|---|---|
| `--clip_consecutive` | `3` | Minimum consecutive flat-topped full-scale samples to flag clipping |
| `--clip_report_max_ranges` | `10` | Maximum clipped sample ranges reported per file |
| `--dc_offset_warn_db` | `-40.0` | DC offset warning threshold in dBFS |
| `--corr_warn` | `-0.3` | Stereo L/R correlation warning threshold |
| `--mono_loss_warn_db` | `6.0` | Mono fold-down loss warning threshold in dB |
| `--dual_mono_eps` | `1e-5` | Maximum `|L - R|` sample difference for dual-mono detection |
| `--one_sided_silence_db` | `-80.0` | Quiet-channel RMS threshold in dBFS for one-sided silence |
| `--subsonic_hz` | `30.0` | Subsonic detector cutoff frequency in Hz |
| `--subsonic_warn_ratio_db` | `-20.0` | Subsonic-to-full-band power ratio threshold in dB |
| `--tail_min_exceed_db` | `3.0` | Minimum dB above anchor to report a tail exceedance region |
| `--tail_hop_ms` | `10` | Hop size in ms for tail-region pooling |
| `--tail_max_regions` | `20` | Maximum tail regions reported per file |

---

## 5. Python Batch Automation (`sessionpreplib`)

All analysis, repair, normalization, and reporting logic resides in `sessionpreplib` with no dependency on PySide6 or Rich. You can automate multi-folder audits or custom pipelines directly in Python:

```python
from sessionpreplib.config import default_config
from sessionpreplib.detectors import default_detectors
from sessionpreplib.pipeline import Pipeline, load_session
from sessionpreplib.processors import default_processors
from sessionpreplib.rendering import build_diagnostic_summary, render_diagnostic_summary_text

cfg = default_config()
cfg["target_rms"] = -18.0
cfg["target_peak"] = -6.0

session = load_session("/path/to/tracks", cfg)
pipeline = Pipeline(default_detectors(), default_processors(), cfg)
pipeline.analyze_phase1(session)
pipeline.analyze_phase2(session)
pipeline.plan(session)

summary = build_diagnostic_summary(session)
print(render_diagnostic_summary_text(summary))

for track in session.tracks:
    res = track.processor_results.get("bimodal_normalize")
    if res:
        print(f"{track.filename}: gain={res.gain_db:+.1f} dB ({res.classification})")
```

Call `pipeline.execute(session, output_dir="/path/to/tracks/processed")` to write processed WAV copies, or use `SessionQueue` for multi-session batch runs. See [DEVELOPMENT.md](DEVELOPMENT.md) for the complete `sessionpreplib` architecture, data models, `EventBus`, and DAW processor APIs.
