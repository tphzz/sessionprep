# SessionPrep

Free, open-source, offline audio preparation tool for macOS, Windows, and Linux.

Every engineer prepares mix sessions a little differently. SessionPrep offers one structured, adjustable workflow across three phases: organizing track layout, running technical diagnostics and optional repairs, and creating a gain-staged, color-coded, routed session for Pro Tools or DAWproject.

It checks raw multitracks (`.wav`, `.aif`, `.aiff`) for common technical issues, brings track levels into a consistent starting range for analog-modeled plugins or hardware inserts while preserving the incoming file-level balance (matching the rough mix whenever multitracks were printed post-fader), and extends that same static compensation recursively across subgroup, stem, and mix busses in your Pro Tools or DAWproject mix template.

Think of it like delay compensation for static gain structure: each track and insert-bearing bus gets a pre-insert trim paired with an inverse post-insert fader, so parallel branches of different bus depths accumulate the same net linear gain.

> SessionPrep is a deterministic preflight and starting-point tool, not a real-time auto-leveler, AI mixer, or non-linear plugin simulator. Bus trims are initial linear estimates computed from incoming file levels assuming unity pass-through for active inserts and initial fader positions; once your EQs, compressors, fader moves, or post-fader sends kick in, downstream levels will naturally move.

![Recursive Multi-Stage Peak-Capped RMS Gain Staging](docs/diagrams/multi-stage-gain-staging.png)

- Each insert chain (`Kick`, `Vocal`, `cKIK`, `cVOX`, `ALLDRM`, `MIX 1`) starts in its Peak-Capped RMS target range (`-18 dBFS` RMS capped at `-6 dBFS` peak by default, initial linear estimate), while `MIX 1` stays below pre-fader overload with its fader at `0.0 dB`.
- Every track arrives at `Master` shifted by the same `-11.8 dB` (`-4.0 dB` shared leaf headroom shift plus `-7.8 dB` `MIX 1` trim, `0.0 dB` relative incoming-balance shift), even when `Kick` runs through more bus stages than `Vocal`.

## Screenshots

<table>
  <tr>
    <td width="33%">
      <a href="https://github.com/user-attachments/assets/5cc16b4a-a43b-44c8-8716-ecd771a61972">
        <img width="1600" height="982" alt="image" src="https://github.com/user-attachments/assets/5cc16b4a-a43b-44c8-8716-ecd771a61972" />
      <a href="https://github.com/user-attachments/assets/173c8c58-76dc-4373-bf55-8841afa1d1a7">
        <img width="1920" height="1080" alt="01-phase1-tracklayout" src="https://github.com/user-attachments/assets/173c8c58-76dc-4373-bf55-8841afa1d1a7" />
      </a>
    </td>
    <td width="33%">
      <a href="https://github.com/user-attachments/assets/87af84e9-b704-418a-9258-ff3f4d8ca38a">
        <img width="1602" height="979" alt="image" src="https://github.com/user-attachments/assets/87af84e9-b704-418a-9258-ff3f4d8ca38a" />
      <a href="https://github.com/user-attachments/assets/2ab93e57-187f-43e5-bea4-5426f6983f94">
        <img width="1920" height="1080" alt="02-phase2-analysis_and_prep" src="https://github.com/user-attachments/assets/2ab93e57-187f-43e5-bea4-5426f6983f94" />
      </a>
    </td>
    <td width="33%">
      <a href="https://github.com/user-attachments/assets/f6632479-fc35-4b0d-9098-edc937e2767e">
        <img width="1599" height="975" alt="image" src="https://github.com/user-attachments/assets/f6632479-fc35-4b0d-9098-edc937e2767e" />
      <a href="https://github.com/user-attachments/assets/36e3f6b3-8a22-4f7a-9a62-6d6c10218e26">
        <img width="1920" height="1080" alt="03-phase2-spectogram" src="https://github.com/user-attachments/assets/36e3f6b3-8a22-4f7a-9a62-6d6c10218e26" />
      </a>
    </td>
  </tr>
  <tr>
    <td width="33%">
      <a href="https://github.com/user-attachments/assets/690c7a0c-0943-4d3c-8bac-e4329a392fdb">
        <img width="1602" height="982" alt="image" src="https://github.com/user-attachments/assets/690c7a0c-0943-4d3c-8bac-e4329a392fdb" />
      <a href="https://github.com/user-attachments/assets/bf869946-53ed-4318-982e-12dcf1439414">
        <img width="1920" height="1080" alt="04-phase2-config" src="https://github.com/user-attachments/assets/bf869946-53ed-4318-982e-12dcf1439414" />
      </a>
    </td>
    <td width="33%">
      <a href="https://github.com/user-attachments/assets/b629009f-1b9e-4650-8036-2940be348a1c">
        <img width="1601" height="981" alt="image" src="https://github.com/user-attachments/assets/b629009f-1b9e-4650-8036-2940be348a1c" />
      <a href="https://github.com/user-attachments/assets/b83e00fa-baf9-4c0a-8ee4-f0d084c6f67d">
        <img width="1920" height="1080" alt="05-daw-transfer-template-assignment" src="https://github.com/user-attachments/assets/b83e00fa-baf9-4c0a-8ee4-f0d084c6f67d" />
      </a>
    </td>
    <td width="33%">
      <a href="https://github.com/user-attachments/assets/54a0bcaf-4241-4d65-a661-168c96b9dcb8">
        <img width="1147" height="732" alt="image" src="https://github.com/user-attachments/assets/54a0bcaf-4241-4d65-a661-168c96b9dcb8" />
      <a href="https://github.com/user-attachments/assets/9b9602bd-aad3-467c-a561-43dcf4671ff6">
        <img width="1920" height="1080" alt="06-daw-transfer-signalflow-table" src="https://github.com/user-attachments/assets/9b9602bd-aad3-467c-a561-43dcf4671ff6" />
      </a>
    </td>
  </tr>
  <tr>
    <td width="33%">
      <a href="https://github.com/user-attachments/assets/4e72a121-6f52-4c52-b869-a320f3e0d009">
        <img width="1920" height="1080" alt="07-daw-transfer-signalflow-graph" src="https://github.com/user-attachments/assets/4e72a121-6f52-4c52-b869-a320f3e0d009" />
      </a>
    </td>
    <td width="33%">
      <a href="https://github.com/user-attachments/assets/5caf9310-98a5-4f4e-957a-00e8a32c6fbd">
        <img width="1920" height="1080" alt="08-preferences-01" src="https://github.com/user-attachments/assets/5caf9310-98a5-4f4e-957a-00e8a32c6fbd" />
      </a>
    </td>
    <td width="33%">
      <a href="https://github.com/user-attachments/assets/590c1135-597e-48b9-97bf-39b36ce3a9b5">
        <img width="1920" height="1080" alt="09-preferences-02" src="https://github.com/user-attachments/assets/590c1135-597e-48b9-97bf-39b36ce3a9b5" />
      </a>
    </td>
  </tr>
  <tr>
    <td width="33%">
      <a href="https://github.com/user-attachments/assets/744d0003-3538-4630-83b1-db0bd18c744b">
        <img width="1920" height="1080" alt="10-preferences-03" src="https://github.com/user-attachments/assets/744d0003-3538-4630-83b1-db0bd18c744b" />
      </a>
    </td>
    <td width="33%">
      <a href="https://github.com/user-attachments/assets/fbef5178-84c3-4461-826a-1f06979bd892">
        <img width="1920" height="1080" alt="11-protools-utils-01" src="https://github.com/user-attachments/assets/fbef5178-84c3-4461-826a-1f06979bd892" />
      </a>
    </td>
    <td width="33%">
      <a href="https://github.com/user-attachments/assets/2155452f-47ea-4ca3-a4bc-7679305e3c30">
        <img width="1920" height="1080" alt="12-protools-utils-02" src="https://github.com/user-attachments/assets/2155452f-47ea-4ca3-a4bc-7679305e3c30" />
      </a>
    </td>
  </tr>
</table>

---

## How It Works

SessionPrep is organized into three phases:

| Phase | Name | What happens | Where |
|---|---|---|---|
| 1 | Track Layout | Compare input and output layouts side by side before analysis runs: drop silent exports, collapse dual-mono stereo bounces or one-sided silent files to mono, split stereo to mono, rejoin split L/R files, merge paired mono tracks into stereo, and reorder channels via drag-and-drop. Supports recursive subfolder scanning, instant multi-track peak preview, and calibrated multi-track audition. Writes routed outputs to `sp_01_tracklayout/` and peak caches to `sp_peaks/`. | GUI Phase 1 |
| 2 | Analysis & Preparation | Runs format and length checks, digital clipping, DC offset, stereo compatibility, silence, dual-mono, one-sided silence, subsonic/ultrasonic energy, RMS anchor, governing/next-highest peak, and tail exceedance checks. Includes optional whole-track corrective repairs (DC, subsonic, ultrasonic) with Original vs. Corrected audition, Auto-Group color/gain-linking rules, Peak-Capped RMS gain staging, and optional prepared WAV export to `sp_02_prepared/`. | GUI Phase 2 / CLI |
| 3 | DAW Transfer | Creates a new Pro Tools `.ptx` session or self-contained `.dawproject` archive directly from your template (leaving templates and original files untouched). Handles track naming, track duplication, folder assignment, automatic routing, empty-branch cleanup, two-level gain staging, recursive multi-stage bus staging with an offline Signal Flow inspector, optional non-destructive Strip Silence with live waveform preview, and unattended batch queueing (`.spbatch`). | GUI Phase 3 |

### Diagnostics, waveform inspection & corrective repairs

Findings are grouped into four categories: PROBLEMS (file errors, clipping, format mismatches), ATTENTION (DC offset, localized stereo compatibility issues, silence, one-sided silence, tail exceedances, grouping overlaps), INFORMATION (length mismatches, whole-file stereo compatibility, dual-mono, subsonic/ultrasonic content), and CLEAN.

- Waveform and spectrogram inspection: Switch between waveform and spectrogram views (`Full`, `Low 0–100 Hz`, and `High 20 kHz–Nyquist`), toggle per-detector overlays (with frequency bounds in spectrogram mode), view scrollable multi-channel lanes, or detach the live preview into a floating window that follows you across Phases 1–3.
- Optional Track repairs: In Phase 2, Track repairs lets you enable whole-track DC removal, a subsonic low-cut filter (5–40 Hz, default 10 Hz), or an ultrasonic filter (for sources at 50 kHz and above), audition Original against Corrected audio with a 10 ms crossfade before gain is applied, and verify that the rechecked finding clears.

For every detector and GUI control detail, see [docs/REFERENCE.md](docs/REFERENCE.md).

### Track-level Peak-Capped RMS normalization

SessionPrep applies a single volume change — no compression, limiting, or saturation — using one continuous rule:

```text
gain = min(target_rms - rms_anchor, target_peak - sample_peak, max_gain_db)
```

- Target RMS (`--target_rms`, default `-18 dBFS`): Anchored by default to P95 of gated 400 ms unweighted RMS windows (40 dB relative gate), setting the level from loud chorus sections rather than silence or one isolated shout.
- Peak ceiling (`--target_peak`, default `-6 dBFS`): Automatically caps sharp transients whenever effective crest exceeds `target_peak - target_rms` (`12 dB` at default targets), leaving clean headroom for hardware inserts and level-sensitive plugins.
- Safety guards: Tracks at or below `-70.0 dBFS` peak stay at `0.0 dB` (Noise Floor hold), and automatic boost is capped by `--max_gain_db` (default `+24.0 dB`, range `0–36 dB`).
- Per-track overrides & grouping: Override any track to Auto, Peak (or via `--force_peak <regex>`), RMS (bypassing the peak ceiling, with lazy oversampled `dBTP` headroom warnings above `-5.5 dBFS`), or Skip. Gain-linked groups (such as multi-mic drums) share the most conservative gain in the group so internal kit balance stays intact.

Each gain adjustment is paired with an inverse fader offset (plus an optional uniform headroom shift or named anchor track at `0 dB`) so the incoming file-level balance is preserved.

### Recursive multi-stage bus gain staging (Pro Tools & DAWproject)

Adjusting track clip gain and counter-adjusting track faders puts incoming balance back into your busses — which means summed subgroups, stems, and the mix bus can still arrive too hot or too quiet.

When preparing a Pro Tools or DAWproject mix template, SessionPrep reads the template's routing tree (`Audio → Routing Folders → Subgroup/Stem Busses → Mix Bus → Master`), sums your time-aligned, gain-adjusted audio offline in `float64` topological order (accounting for pan law, mono/stereo adaptation, mutes, and VCAs), and evaluates the same Peak-Capped RMS rule at each summing stage:

- Pure summing folders (no inserts) stay at `0.0 dB` unity.
- Intermediate insert-bearing busses receive a pre-insert trim plugin in Slot A (Pro Tools) or Slot 1 (DAWproject) paired with an inverse post-insert bus fader offset, keeping parallel branches of unequal depth balanced.
- The terminal Mix Bus receives a single attenuate-only pre-insert trim with its fader left at unity (`0.0 dB`), leaving downstream mastering/metering busses and `Master` untouched.
- Configurable gain-trim plugins & safety checks: Choose your preferred gain plugin in Preferences or Session Config — Avid Trim, DMG Audio TrackControl, or Process.Audio Protility for Pro Tools (third-party choices are cross-checked against the local AAX plugin cache on Windows/macOS), and DMG Audio TrackControl or Process.Audio Protility (VST3) for DAWproject (calibrated `.vstpreset` gain patching is enabled by default, with a unity `0.0 dB` option). Existing validated Slot A / Slot 1 trims are patched in place and never overwritten; if Slot A / Slot 1 is occupied by another plugin, SessionPrep stops and reports it instead of guessing.
- Direct offline session creation: For Pro Tools, SessionPrep reads `.ptxt` templates directly (auto-resolved from `~/Documents/Pro Tools/Session Templates/` on Windows/macOS, or via an explicit `.ptxt` path on any OS) and writes a new `.ptx` session with BWF/UMID-linked `Audio Files/` directly on disk — Pro Tools does not need to be open. It also automates folder output routing, `No Input` clearing, empty folder/VCA/orphaned Aux cleanup, per-folder Mix/Edit groups, and template VCA linking. For DAWproject (Fender Studio Pro, Cubase, Bitwig Studio, and other compatible hosts), it audits the template offline, normalizes the XML to the DAWproject 1.0 schema, embeds audio, prunes empty folders, and supports Slot 1 VST3 trim or optional Clip Gain lanes.
- Non-destructive Strip Silence (Pro Tools & DAWproject): Opt-in per group (defaulting on for spot-mic and intermittent groups such as `Kick`, `Snare`, `Toms`, `VOX`, `BGs`, and `FX`, and off for sustained/ambient groups) with per-track overrides (`Follow Group`, `Force On`, `Force Off`, `Custom Parameters`). Phase 3 includes an expandable live waveform preview with threshold/duration/pad/micro-fade sliders, real-time overlays, a 3-way stripped-gap playback toggle (`Play | Stop | Skip`), group apply, and all-silent guards. Both Pro Tools and DAWproject exports preserve the complete underlying audio file non-destructively so clip edges can always be dragged back out.
- Signal Flow inspector & model boundaries: Phase 3's Signal Flow tab lets you inspect the calculated bus tree as a Table or an auto-routed Graph, trace per-track path equations, check balance verification (including unsimulated active inserts and pre-fader send caveats), and set manual per-bus fader overrides. Remember that bus trims are initial linear estimates before mix-time plugin gain changes, fader moves, or post-fader sends — level-match when comparing against the client's rough mix.

#### Why this runs offline instead of as a plugin

1. Plugins only see their own track buffer — standard AAX/VST3/AU plugins cannot inspect your template's bus routing tree or write native DAW clip gain, track faders, and bus faders.
2. Multi-stage bus sums depend on actual waveform overlap across the whole song and cannot settle in a single real-time pass.
3. Working offline on the source audio and template files lets SessionPrep compute, verify, and write the complete starting session before you press Play.

For the engineering background, see [docs/TECHNICAL.md](docs/TECHNICAL.md). For complete transfer and parameter details, see [docs/REFERENCE.md §9](docs/REFERENCE.md#9-daw-transfer-pro-tools--dawproject).

### Pro Tools Utils (optional companion window)

Under `Tools → Pro Tools Utils…`, SessionPrep includes a small standalone companion window that connects to a running Pro Tools session over PTSL (with an optional Always on Top toggle):

- Color Picker: Apply colors from your SessionPrep palette directly to selected tracks in Pro Tools (perceptually matched to the Pro Tools palette).
- Track Heights: Save and apply named track-height presets across all tracks, visible tracks, or selected tracks — either uniformly or per track type.

See [docs/REFERENCE.md §8](docs/REFERENCE.md#8-pro-tools-utils-window) for details.

---

## Installation & Quick Start

### 1. Download standalone executables (recommended, no Python required)

Download `sessionprep-gui` (GUI) or `sessionprep` (CLI) from the GitHub Releases page.

| Executable | Description |
|---|---|
| `sessionprep-gui` | Desktop GUI (track layout, diagnostics, waveform/spectrogram, repairs, DAW transfer, Pro Tools Utils) |
| `sessionprep` | Command-line tool (scripting, batch analysis/processing, JSON/text reports) |

Releases include a unified Windows installer (x64/ARM64), separate macOS Apple Silicon and Intel DMGs, and Linux packages (`.tar.gz`, `.deb`, `.rpm`) for x64 and ARM64. See [packaging/github/README.sessionprep.md](packaging/github/README.sessionprep.md) for build details.

### 2. Run from source (optional)

```bash
git clone https://github.com/tphzz/sessionprep.git
cd sessionprep
uv run --extra gui python sessionprep-gui.py             # run the GUI
uv run --extra cli python sessionprep.py /path/to/tracks # run the CLI
```

See [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) for development setup, testing, and building standalone binaries.

### 3. Typical GUI workflow

1. Open a multitrack folder (`File → Open Folder…`, `Ctrl+O`) or reload a saved `.spsession` (`Ctrl+Shift+O`).
2. Phase 1 (Track Layout): Review layout recommendations (silent drops, dual-mono or one-sided silence cleanups), adjust channel routing if needed, audition tracks, and click Apply to write routed copies.
3. Phase 2 (Analysis & Preparation): Check Summary and per-track File findings (using Visualize, Help, Track repairs, or `Alt+Shift` batch edits across selected rows), run Auto-Group to organize and color-code tracks, and optionally click Prepare to export repaired or gain-baked WAVs.
4. Phase 3 (DAW Transfer): Pick a Pro Tools or DAWproject template, assign tracks to template folders (manually or with Auto-Assign), review the Signal Flow table/graph and optional Strip Silence preview, and click Create (or queue multiple sessions via `File → Batch Processing Mode`).

### Configuration, sessions & logging

- Preferences (`File → Preferences`, `Ctrl+,`): Saved in `sessionprep.config.json` in your user config directory (`Global` tab for HiDPI scale, pan law, project directory, colors, and group presets; `Config Presets` tab for named Analysis, Detector, Processor, and DAW presets). Includes a live Filter settings search box, live Signal Chain Preview strips, and an on-demand Setting Help dock (`?` or `F1`, `Esc` to close).
- Session overrides & `.spsession` files: Phase 2 Config inherits from the active preset and marks per-session overrides with blue dots; individual reset buttons or Revert to Preset restore preset values. Sessions can be saved and reopened (`.spsession`) without re-running analysis.
- Logging: A rotating log file (`sessionprep.log`) is stored in your user config directory and can be inspected via `Tools → Log Viewer`. Set `SP_LOG_LEVEL` to `DEBUG`, `INFO` (default), `WARNING`, or `NONE` to adjust verbosity.

---

## Usage Examples (CLI)

### Basic analysis (dry-run, read-only)
```bash
sessionprep /path/to/tracks
```

### Execute processing (writes to `processed/`)
```bash
sessionprep /path/to/tracks -x
```

### Apply corrective repairs to matching tracks
```bash
sessionprep /path/to/tracks --fix dc --fix subsonic --low-cut-hz 10 --execute
```

Omit `--execute` to preview selections first. Add `--fix ultrasonic` for eligible files at 50 kHz or higher.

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

## Documentation

| Document | Contents |
|---|---|
| [README.md](README.md) | Overview, workflow, installation, quick start, CLI usage |
| [docs/REFERENCE.md](docs/REFERENCE.md) | Detectors, metrics, GUI controls, Pro Tools Utils, DAW transfer reference |
| [docs/TECHNICAL.md](docs/TECHNICAL.md) | Audio engineering background, Peak-Capped RMS & multi-stage gain-staging theory |
| [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) | Development setup, building, library & GUI architecture |

---

## License

LGPL-3.0-or-later. See [LICENSE](LICENSE) and [docs/THIRD_PARTY_NOTICES.md](docs/THIRD_PARTY_NOTICES.md).
