# SessionPrep — Analysis & Processing Reference

Detailed reference for every detector, analysis metric, corrective repair, GUI control, and Session Assembly option in SessionPrep.

- Desktop GUI overview & quick start: [README.md](../README.md)
- CLI flags, examples & Python automation: [CLI.md](CLI.md)
- Audio engineering rationale & gain-staging theory: [TECHNICAL.md](TECHNICAL.md)

---

## Table of Contents

1. [Diagnostic Categories](#1-diagnostic-categories)
2. [Detectors](#2-detectors)
3. [Analysis Metrics (Stage B)](#3-analysis-metrics-stage-b)
4. [Processing (Stage C)](#4-processing-stage-c)
5. [Fader Restoration (Stage D)](#5-fader-restoration-stage-d)
6. [GUI Waveform Controls](#6-gui-waveform-controls)
7. [GUI Track Table Controls](#7-gui-track-table-controls)
8. [Pro Tools Utils Window](#8-pro-tools-utils-window)
9. [Session Assembly (Pro Tools, Cubase / Nuendo, Logic Pro, REAPER, Fender Studio Pro, Ardour & DAWproject)](#9-session-assembly-pro-tools-cubase--nuendo-logic-pro-reaper-fender-studio-pro-ardour--dawproject)
10. [Preferences, Sessions, Workspace Folders & Logging](#10-preferences-sessions-workspace-folders--logging)

---

## 1. Diagnostic Categories

Findings in the GUI, terminal output, and `sessionprep.txt` are grouped into four categories:

| Category | Meaning |
|---|---|
| **PROBLEMS** | Technical faults that typically require fixing before mixing (file errors, digital clipping, format mismatches). |
| **ATTENTION** | Conditions that may be intentional, but are worth checking (DC offset, localized stereo issues, silence, one-sided silence, tail exceedances, grouping overlaps). |
| **INFORMATION** | Useful context that generally does not require client re-exports or change gain decisions (length mismatches, whole-file stereo stats, dual-mono, subsonic/ultrasonic content). |
| **CLEAN** | Explicit `"No ... detected"` confirmation lines when checks pass. |

A detector is included only if it catches something hard to hear, saves time before it surfaces late in a mix, identifies something the client should re-export, or changes a processing decision.

---

## 2. Detectors

Every built-in detector supports a severity override (`<detector_id>_report_as`, default `default`, choices `default | problem | attention | info | skip`) in Preferences and Phase 2 Config. Per-track clean rows are hidden by default (`show_clean_detectors = false`).

### At a Glance

| # | Detector | Phase | Flagged Severity | Default Threshold / Gate | Action |
|---|---|---|---|---|---|
| [2.1](#21-file-errors) | File errors | Load | **PROBLEMS** | Read / decode failure | — |
| [2.2](#22-session-format-consistency) | Session format consistency | Phase 1 (session) | **PROBLEMS** | Differs from session mode SR / bit depth | — |
| [2.3](#23-file-length-consistency) | File length consistency | Phase 2 (session) | **INFORMATION** | Differs from session mode duration | — |
| [2.4](#24-digital-clipping) | Digital clipping | Phase 2 | **PROBLEMS** (clip) / **INFORMATION** (float > 0 dBFS) | `≥ 3` consecutive flat-topped full-scale samples | — |
| [2.5](#25-dc-offset) | DC offset | Phase 2 | **ATTENTION** | `> -40.0 dBFS` | Track repairs: DC removal |
| [2.6](#26-stereo-compatibility) | Stereo compatibility | Phase 2 | **ATTENTION** (local) / **INFORMATION** (whole) | Corr `< -0.3` or mono loss `> 6.0 dB` | Visualize / Help |
| [2.7](#27-dual-mono-identical-lr) | Dual-mono (identical L/R) | Phase 1 | **INFORMATION** | `max \|L - R\| ≤ 1e-5` | Track Layout: collapse to mono |
| [2.8](#28-silent-files) | Silent files | Phase 1 | **ATTENTION** | Exact zeros (`peak == 0.0`) or 0 frames | Track Layout: drop |
| [2.9](#29-one-sided-silence) | One-sided silence | Phase 1 | **ATTENTION** | One channel `≤ -80.0 dBFS` AC RMS | Track Layout: extract channel |
| [2.10](#210-subsonic-content) | Subsonic content | Phase 2 | **INFORMATION** | `≤ 30.0 Hz` ratio `> -20.0 dB` | Track repairs: Subsonic HPF |
| [2.11](#211-tail-regions-exceeded-anchor) | Tail regions exceeded anchor | Phase 2 | **ATTENTION** | `> +3.0 dB` above P95 anchor (RMS tracks) | Manual clip-gain ride hint |
| [2.12](#212-grouping-overlaps) | Grouping overlaps | Phase 2 | **ATTENTION** | Track matches multiple group rules | First match wins |
| [2.13](#213-ultrasonic-content) | Ultrasonic content | Phase 2 | **INFORMATION** | `≥ 50 kHz`, `24.1 kHz–Nyquist` (`> -60 dBFS` & `> -35 dB` rel.) | Track repairs: Ultrasonic FIR |

---

### 2.1 File errors

Flags any audio file that could not be opened, decoded, or analyzed, which would leave the session incomplete or block transfer.

| Property | Value |
|---|---|
| **Phase** | File load |
| **Flagged severity** | **PROBLEMS** |
| **Parameters** | None |

---

### 2.2 Session format consistency

Checks whether all analyzed files share the same sample rate and bit depth, preventing unexpected SRC or alignment surprises on DAW import.

| Property | Value |
|---|---|
| **Detector ID / Phase** | `format_consistency` · Phase 1 (session-level) |
| **Flagged severity** | **PROBLEMS** (`Format mismatches`, showing the most common format in the header) |
| **Clean message** | **CLEAN** (`No inconsistent session formats`) |
| **Parameters** | `format_consistency_report_as` (default `default`) |

---

### 2.3 File length consistency

Checks whether all analyzed files share the same timeline length (normalized to the most common sample rate), catching truncated prints, missing tails, or wrong start bars.

| Property | Value |
|---|---|
| **Detector ID / Phase** | `length_consistency` · Phase 2 (session-level) |
| **Flagged severity** | **INFORMATION** (`Length mismatches`) |
| **Clean message** | **CLEAN** (`No inconsistent file lengths`, including reference samples and `mm:ss`) |
| **Parameters** | `length_consistency_report_as` (default `default`) |

---

### 2.4 Digital clipping

Detects flat-topped digital rail clipping runs at or above full scale (`≥ 0.9999`, or exact `+127/128` / `-1` rails for 8-bit PCM) independently per channel and polarity, using subtype-calibrated flatness tolerances (handling TPDF-dithered integer PCM and pre-clipped floating-point files) and parabolic smooth-crest discrimination so smooth, unclipped low-frequency waveforms normalized to `0 dBFS` do not false-trigger.

Smooth, unclipped 32-bit/64-bit floating-point peaks above `0 dBFS` (`> 1.0001`) are reported separately as **INFORMATION** (`Float peaks above 0 dBFS`) rather than digital clipping, because floating-point headroom is recovered losslessly by negative Clip Gain / Peak-Capped RMS normalization. Repaired audio is checked on floating-point samples prior to output encoding; linear corrective filters (`DC removal`, `Subsonic filter`, `Ultrasonic filter`) preserve permanent source hard-clipping findings rather than clearing or downgrading them.

| Property | Value |
|---|---|
| **Detector ID / Phase** | `clipping` · Phase 2 |
| **Flagged severity** | **PROBLEMS** (`Digital clipping`) for flat-topped rail clipping; **INFORMATION** (`Float peaks above 0 dBFS`) for unclipped floating-point headroom above `0 dBFS` |
| **Clean message** | **CLEAN** (`No digital clipping detected`) |

| Parameter | CLI Flag | Default | Range | Description |
|---|---|---|---|---|
| `clip_consecutive` | `--clip_consecutive` | `3` | `≥ 1` | Minimum consecutive flat-topped full-scale samples required to flag clipping (`1` also flags isolated full-scale rail touches) |
| `clip_report_max_ranges` | `--clip_report_max_ranges` | `10` | `≥ 1` | Maximum clipped or float-over sample ranges reported per file |

---

### 2.5 DC offset

Flags files with a measurable whole-file DC bias, which eats headroom, biases dynamics/saturation, and skews metering.

| Property | Value |
|---|---|
| **Detector ID / Phase** | `dc_offset` · Phase 2 |
| **Flagged severity** | **ATTENTION** (`DC offset`) |
| **Clean message** | **CLEAN** (`No DC offset issues detected`) |
| **Repair action** | Optional DC removal HPF (see [§4](#optional-corrective-processing)) |

| Parameter | CLI Flag | Default | Range | Description |
|---|---|---|---|---|
| `dc_offset_warn_db` | `--dc_offset_warn_db` | `-40.0 dBFS` | `≤ 0.0` | Whole-file DC offset warning threshold |

---

### 2.6 Stereo compatibility

Checks stereo files for low/negative L/R Pearson correlation and excessive mono fold-down loss, catching phase cancellation on mono playback systems — both broadband across the whole file and localized in time and IEC 61260-1 base-2 1/3-octave frequency bands on the Spectrogram.

| Property | Value |
|---|---|
| **Detector ID / Phase** | `stereo_compat` · Phase 2 |
| **Flagged severity** | **ATTENTION** (localized time/frequency regions found) · **INFORMATION** (whole-file threshold exceeded only) |
| **Clean display** | Per-track File detail when `show_clean_detectors = true` (no Summary clean line) |

| Parameter | CLI Flag | Default | Range | Description |
|---|---|---|---|---|
| `corr_warn` | `--corr_warn` | `-0.3` | `-1.0` to `1.0` | Minimum L/R Pearson correlation before warning (whole-file and mid/high bands) |
| `mono_loss_warn_db` | `--mono_loss_warn_db` | `6.0 dB` | `> 0.0` | Maximum mono fold-down level loss before warning (whole-file and mid/high bands) |
| `corr_windowed` | *(config / GUI)* | `true` | bool | Enable localized time × 1/3-octave frequency overlays |
| `corr_window_ms` | *(config / GUI)* | `250 ms` | `100–5000` | Analysis window length for localized regions |
| `corr_max_regions` | *(config / GUI)* | `20` | `1–200` | Maximum merged stereo-issue regions per file |
| `corr_low_end_enabled` | *(config / GUI)* | `true` | bool | Apply stricter correlation and mono-loss thresholds below `corr_low_end_hz` |
| `corr_low_end_hz` | *(config / GUI)* | `150.0 Hz` | `40–500` | Crossover frequency below which low-end 1/3-octave bands use stricter thresholds |
| `corr_low_end_warn` | *(config / GUI)* | `0.0` | `-1.0` to `1.0` | Minimum L/R correlation below `corr_low_end_hz` |
| `corr_low_end_mono_loss_db` | *(config / GUI)* | `4.0 dB` | `> 0.0–20.0` | Maximum mono fold-down loss below `corr_low_end_hz` (`> 3.01 dB` avoids hard-pan false alarms) |

- **Whole-file vs. spectral localization:** Whole-file readings use all frames with channel means removed and stay unchanged if localization is adjusted or disabled. When `corr_windowed = true`, a 1/3-octave STFT pass localizes cancelling frequency bands (`20 Hz` to `min(20 kHz, 0.45 × fs)`) with absolute (`-60 dBFS`), relative frame (`-24 dB`), relative track (`-36 dB`), and L/R balance (`20 dB`) false-positive guards, rendering tight 2D boxes on the Spectrogram (`Full` and `Low` views) and tailoring DAW advice for low-end crossovers vs. mid/high stereo widening.
- **Edge cases:** A silent/DC-only channel makes correlation unavailable. Hard-panned mono reads `3.01 dB` mono loss. Complete cancellation reports `∞ dB` (`mono_fully_cancelled: true`, `mono_loss_db: null` in JSON). Short clips (`< N_fft`) or pure Nyquist signals fall back cleanly to broadband windowed regions.

---

### 2.7 Dual-mono (identical L/R)

Checks every frame of a stereo file for identical left and right channels (`max |L - R| ≤ tolerance`). Collapsing to mono saves track count and mixer slots; two separate mono files remain separate inputs.

| Property | Value |
|---|---|
| **Detector ID / Phase** | `dual_mono` · Phase 1 |
| **Flagged severity** | **INFORMATION** (`Dual-mono (identical L/R)`) |
| **Track Layout action** | Recommends keeping the left channel as mono (completely silent files follow [§2.8](#28-silent-files)) |

| Parameter | CLI Flag | Default | Range | Description |
|---|---|---|---|---|
| `dual_mono_eps` | `--dual_mono_eps` | `1e-5` (`0.00001`) | `≥ 0.0` | Max absolute L/R sample difference (full scale); channels with different gains exceed this |

---

### 2.8 Silent files

Flags files consisting strictly of exact digital zeros (`peak == 0.0`) or zero frames.

| Property | Value |
|---|---|
| **Detector ID / Phase** | `silence` · Phase 1 |
| **Flagged severity** | **ATTENTION** (`Silent files`) |
| **Clean message** | **CLEAN** (`No silent files detected`) |
| **Track Layout action** | Recommends dropping the file (`topology_action: drop`) |
| **Parameters** | `silence_report_as` (default `default`) |

> **Note:** Files containing low-level dither or room noise below `-70.0 dBFS` are not flagged as Silent files — they are held at `0.0 dB` by Peak-Capped RMS's Noise Floor hold instead.

---

### 2.9 One-sided silence

Flags stereo files where exactly one channel's whole-file AC RMS (mean removed) sits at or below the threshold while the other channel is active — typically a cabling, routing, or bounce mistake.

| Property | Value |
|---|---|
| **Detector ID / Phase** | `one_sided_silence` · Phase 1 |
| **Flagged severity** | **ATTENTION** (`One-sided silence`) |
| **Clean message** | **CLEAN** (`No one-sided silent stereo files detected`) |
| **Track Layout action** | Recommends extracting the active channel to mono (`topology_action: extract_channel`) |

| Parameter | CLI Flag | Default | Range | Description |
|---|---|---|---|---|
| `one_sided_silence_db` | `--one_sided_silence_db` | `-80.0 dBFS` | `≤ 0.0` | Maximum AC RMS level on the quiet channel |

---

### 2.10 Subsonic content

Flags significant AC energy at or below the subsonic cutoff frequency, which consumes headroom, triggers dynamics early, and translates poorly on small speakers.

| Property | Value |
|---|---|
| **Detector ID / Phase** | `subsonic` · Phase 2 |
| **Flagged severity** | **INFORMATION** (`Subsonic content` — consider an HPF) |
| **Clean message** | **CLEAN** (`No significant subsonic content detected`) |
| **Repair action** | Optional subsonic high-pass filter (see [§4](#optional-corrective-processing)) |

| Parameter | CLI Flag | Default | Range | Description |
|---|---|---|---|---|
| `subsonic_hz` | `--subsonic_hz` | `30.0 Hz` | `> 0.0` | Subsonic cutoff frequency |
| `subsonic_warn_ratio_db` | `--subsonic_warn_ratio_db` | `-20.0 dB` | `≤ 0.0` | Minimum subsonic-to-full-band AC power ratio (`-20 dB` = 1%) |
| `subsonic_windowed` | *(config / GUI)* | `true` | bool | Enable localized windowed overlays (frequency-bounded `0`–cutoff Hz) |
| `subsonic_window_ms` | *(config / GUI)* | `500 ms` | `100–5000` | Localization window length |
| `subsonic_max_regions` | *(config / GUI)* | `20` | `1–200` | Maximum merged regions per file |

- **Whole-file & multi-channel:** Each channel's mean is subtracted first (pure DC never triggers this detector) and each channel is analyzed independently; the worst (maximum) ratio is reported to avoid mono-sum cancellation masking. When all channels exceed threshold, per-channel windowed regions are emitted if `subsonic_windowed` is on, or a single whole-file issue when windowed localization is off or yields no regions.
- **Windowed gating & fallback:** Local windows apply an absolute subsonic floor of `-40.0 dBFS` (suppressing quiet-gap hum) and a `6.0 dB` relaxed threshold to locate concentrated passages on borderline tracks. If diffuse energy crosses no local window, the detector falls back to active-signal windows (within `20.0 dB` of the loudest AC window), and finally to a whole-file overlay.

---

### 2.11 Tail regions exceeded anchor

Flags passages where momentary RMS rises significantly above the track's P95 anchor — highlighting tracks that are quiet overall with occasional loud spikes worth riding with clip gain.

| Property | Value |
|---|---|
| **Detector ID / Phase** | `tail_exceedance` · Phase 2 |
| **Flagged severity** | **ATTENTION** (`Tail regions exceeded anchor`) |
| **Applicability** | Percentile anchoring (`rms_anchor != "max"`) on RMS-governed tracks only (suppressed for `Auto (Peak)`, `Peak`, `Skip`, and `Group-limited` tracks) |

| Parameter | CLI Flag | Default | Range | Description |
|---|---|---|---|---|
| `tail_min_exceed_db` | `--tail_min_exceed_db` | `3.0 dB` | `≥ 0.0` | Minimum dB above the anchor required to report a region |
| `tail_hop_ms` | `--tail_hop_ms` | `10 ms` | `≥ 1` | Hop bin width for max-pooling 400 ms sliding RMS windows |
| `tail_max_regions` | `--tail_max_regions` | `20` | `≥ 1` | Maximum tail regions reported per file |

Each region merges consecutive exceeding `tail_hop_ms` hop bins and refines boundaries to the first and last exceeding window inside the boundary hops; gated-out intervals separate adjacent passages.

---

### 2.12 Grouping overlaps

Flags any file matching more than one `--group` rule so ambiguous patterns can be tightened.

| Property | Value |
|---|---|
| **Phase** | Phase 2 (group assignment) |
| **Flagged severity** | **ATTENTION** (`Grouping overlaps`) |
| **Controls** | `--group Name:pattern1,pattern2` (first match wins; overlaps emit a warning) |

---

### 2.13 Ultrasonic content

Flags sustained energy from `24.1 kHz` to Nyquist on high-sample-rate sources, where converter or synth artifacts can interact with non-linear plugins or waste headroom.

| Property | Value |
|---|---|
| **Detector ID / Phase** | `ultrasonic` · Phase 2 |
| **Eligibility** | Sources sampled at `≥ 50 kHz` |
| **Qualification gate** | 5 consecutive `100 ms` windows (50% overlap) on one channel exceeding both `-60 dBFS` RMS and `-35 dB` relative to program energy |
| **Flagged severity** | **INFORMATION** (`Ultrasonic content`, frequency-bounded `24.1 kHz–Nyquist`) |
| **Clean display** | Per-track File detail when `show_clean_detectors = true` (no Summary clean line) |
| **Repair action** | Optional ultrasonic linear-phase FIR filter (see [§4](#optional-corrective-processing)) |
| **Parameters** | `ultrasonic_report_as` (default `default`) |

Clips shorter than `100 ms` still show a local meter reading, but only full windows qualify for an automatic suggestion.

---

## 3. Analysis Metrics (Stage B)

Stage B measures level and dynamics over sliding short-time windows so long silences, intros, or isolated spikes do not distort gain decisions.

### Shared Analysis Parameters

| Parameter | CLI Flag | Default | Range / Choices | Description |
|---|---|---|---|---|
| `window` | `--window` | `400 ms` | `≥ 1` | Sliding unweighted RMS window duration |
| `stereo_mode` | `--stereo_mode` | `avg` | `avg`, `sum` | Stereo RMS channel power mode (`avg` = mean across channels, `sum` = sum) |
| `rms_anchor` | `--rms_anchor` | `percentile` | `percentile`, `max` | Anchor selection strategy over gated active windows |
| `rms_percentile` | `--rms_percentile` | `95.0` | `0.0–100.0` (excl.) | Percentile used when `rms_anchor = percentile` |
| `gate_relative_db` | `--gate_relative_db` | `40.0 dB` | `≥ 0.0` | Relative gate span below loudest RMS window |
| `dbfs_convention` | *(config / GUI)* | `standard` | `standard`, `aes17` | RMS display scale (`aes17` adds `+3.0103 dB` to RMS readouts/targets only; never alters gain) |
| `default_gain_staging_mode` | *(config / GUI)* | `preserve_mix` | `preserve_mix`, `unity`, `off` | **Default Gain Staging:** Initial session gain-staging policy when opening a new folder (`Preserve Mix`, `Unity`, or `Off`; configured in `Preferences › Config Presets › Gain Staging`) |
| `fader_headroom_mode` | `--fader_headroom_mode` | `auto_balanced` | `auto_balanced`, `auto_extra_room`, `auto_max_res`, `custom` | **Ride-Room Profile:** Adapts target bulk upward fader room automatically to the active DAW's fader ceiling (`+6` / `+10` / `+12 dB`). `Balanced — 60% Reserve` *(default)* reserves `3.6 / 6.0 / 7.2 dB`, `Extra Room — 70% Reserve` reserves `4.2 / 7.0 / 8.4 dB`, `Max Resolution — 50% Reserve` reserves `3.0 / 5.0 / 6.0 dB` (all capping `T_bulk <= +6.0 dB`), and `Custom (dB)` uses `Custom headroom (dB)` (`fader_headroom_db`) |
| `fader_headroom_db` | `--fader_headroom_db` | `8.0 dB` | `≥ 0.0` | **Custom headroom (dB):** Explicit upward fader room reserved below your DAW's fader ceiling when `fader_headroom_mode = custom` (`0` disables) |
| `fader_post_headroom_enabled` | `--post-fader-headroom` / `--no-post-fader-headroom` | `true` | bool | **Shift faders for post-fader headroom:** Symmetrically shifts non-terminal fader banks downward in `Preserve Mix` whenever needed so no active track or intermediate bus (including outliers) exceeds `fader_post_max_peak_db` post-fader, while keeping Pre-Fader Targets and dry mix balance intact |
| `fader_post_max_peak_db` | `--post-fader-max-peak-db` | `-1.0 dBFS` | `-24.0` to `0.0` | **Max post-fader peak (dBFS):** Maximum allowed post-fader sample peak across active non-terminal tracks and buses when `fader_post_headroom_enabled` is on |
| `fader_rebalance_mode` | `--fader_rebalance_mode` | `p95` | `p100`, `p95`, `p90` | Outlier rebalance mode (`p100` = strict / all tracks, `p95` = ignore top 5% outliers at `≥ 8` tracks or linked groups, `p90` = ignore top 10% at `≥ 5` tracks or linked groups) |
| `fader_outlier_headroom_db` | `--fader_outlier_headroom_db` | `2.0 dB` | `≥ 0.0 dB` | Minimum upward fader room reserved below the DAW fader ceiling for outlier tracks and eligible outlier buses (also capped within `4.0 dB` above normal tracks) |
| `fader_rebalance_outlier_relax` | `--outlier-relax` / `--no-outlier-relax` | `true` (GUI) / `false` (CLI) | bool | Eases peak attenuation on outlier tracks and eligible buses just enough to fit under the outlier fader limit while staying strictly within two-tier safety caps (unrestricted outlier tracks, pure-outlier buses, and insert-free mixed summing buses: sample peak `≤ min(-2.0, target_peak + 4.0) dBFS`, RMS `≤ target_rms + 3.0 dB`, max `+4.0 dB`; protected mixed buses with active non-trim inserts: sample peak `≤ min(-3.0, target_peak + 3.0) dBFS`, RMS `≤ target_rms + 1.5 dB`, max `+1.5 dB`; verified true peak `≤ -1.0 dBTP`); defaults to `false` in CLI (`--outlier-relax` opts in) |
| `fader_strict_bus_relaxation` | `--strict-bus-relaxation` / `--no-strict-bus-relaxation` | `false` | bool | **Strict bus protection (no bus peak relaxation):** Locks bounded peak relaxation to `0 dB` on intermediate mixed buses while keeping outlier relaxation active on individual audio tracks (dimmed when `fader_rebalance_outlier_relax` is off) |

### 3.1 Peak amplitude (dBFS)

Maximum absolute sample value converted to dBFS (sample peak), showing how close a track comes to full scale before entering DAW inserts.

### 3.2 Momentary RMS windows (short-time energy)

Unweighted RMS computed over sliding windows (default `400 ms`), tracking the working level that drives compressors, saturators, and channel strips.

### 3.3 Anchor selection (percentile vs. max)

After relative gating removes near-silent windows (see [§3.4](#34-relative-gating-for-sparse-tracks)), SessionPrep chooses one representative **anchor** value from the active window distribution:

| Strategy | Flag | Behavior | Best for |
|---|---|---|---|
| **Percentile** *(default)* | `--rms_anchor percentile` (`--rms_percentile 95`) | 95th percentile of gated active windows | General multitracks — tracks loud chorus sections without letting one isolated shout or bleed spike hold the whole track down |
| **Max** | `--rms_anchor max` | Single loudest gated window | Very short hits, SFX, or safety-first workflows where the single loudest window must dictate gain |

**Example:** On a vocal with a `-20 dBFS` verse, `-16 dBFS` chorus, and one isolated `-12 dBFS` shout, `max` anchors at `-12 dBFS` (leaving the chorus 4 dB quiet), while `P95` anchors near `-16 dBFS` (setting gain for the chorus and flagging the shout as a tail exceedance for manual clip gain).

#### How P95 works step by step

1. Compute momentary mean-square power for each `400 ms` sliding window across the file.
2. **Gate:** Discard windows more than `gate_relative_db` (default `40.0 dB`) below the loudest window.
3. Sort the remaining active windows by window mean-square power.
4. Pick the 95th percentile value from that sorted list.
5. Take the square root and convert to dBFS → `rms_anchor_db`.

Lowering `rms_percentile` (e.g., `90`) runs tracks slightly hotter; raising it or switching to `max` runs them more conservatively.

### 3.4 Relative gating for sparse tracks

Quiet gaps are ignored before computing anchor and tail statistics via:

```text
threshold_db = max_window_db - gate_relative_db
```

`gate_relative_db = 40.0` keeps windows within `40 dB` of that track's loudest RMS window — it is a relative span, not an absolute `-40 dBFS` floor.

### 3.5 Peak-Capped RMS Normalization & Governing Constraint

Every non-silent track above the `-70.0 dBFS` Noise Floor hold uses one continuous rule:

```text
gain = min(target_rms - rms_anchor, target_peak - sample_peak, max_gain_db)
```

| Parameter | CLI Flag | Default | Range | Role |
|---|---|---|---|---|
| `target_rms` | `--target_rms` | `-18.0 dBFS` | `-80.0` to `0.0` | Operating unweighted RMS target (`target_rms <= target_peak`) |
| `target_peak` | `--target_peak` | `-6.0 dBFS` | `-80.0` to `0.0` | Sample-peak ceiling (`12.0 dB` effective-crest crossover at defaults) |
| `max_gain_db` | `--max_gain_db` | `+24.0 dB` | `0.0` to `36.0` | Automatic boost cap |
| `force_peak` | `--force_peak` | `""` | regex | Forces Peak-target mode on matching filenames |
| *(fixed)* Noise Floor hold | — | `-70.0 dBFS` | fixed | Tracks at or below `-70.0 dBFS` peak hold at `0.0 dB` (`Noise Floor`) |

- **Governing mode:** At defaults, effective crest `≥ 12.0 dB` is Peak-governed (`Auto (Peak)`); effective crest `< 12.0 dB` is RMS-governed (`Auto (RMS)`).
- **Governing & Next-Highest Peak:** Reports the clickable timestamp of the global sample peak alongside the next-highest distinct peak outside a stereo-linked `±100 ms` exclusion window (`—` when no non-zero sample falls outside `±100 ms`).
- **Eager True-Peak Measurement & Headroom Warnings:** During Phase 2 analysis, SessionPrep caches oversampled true peak (`dBTP`) on attenuated tracks (`gain_db < 0` or `peak_db > target_peak`) so live `P100`/`P95`/`P90` and `Outlier` switching requires zero disk or DSP I/O. Whenever post-gain sample peak exceeds `-5.5 dBFS`, SessionPrep verifies oversampled true peak (`dBTP`) and flags **Amber** (`> -1.0 dBFS/dBTP`) or **Red** (`> 0.0 dBFS/dBTP`).
- **DAW-Aware Fader Balancing, Post-Fader Headroom Shift, Ride-Room Profiles (`Balanced` / `Extra Room` / `Max Resolution` / `Custom`) & Bounded Outlier Relaxation:** In `Preserve Mix`, fader balancing counts each gain-linked group and split-stereo pair as one logical unit and uses **bidirectional Huber-derived centering** around `0 dB` (paired with DAW-aware `fader_headroom_mode` Ride-Room Profiles adapting to `+6`, `+10`, and `+12 dB` DAW ceilings, and `P95` default outlier handling at `≥ 8` units; `P90` at `≥ 5`). When **Shift faders for post-fader headroom** (`fader_post_headroom_enabled`, default `True`) is active, every active non-terminal cut (`C0` tracks and intermediate buses, including auto and manual outliers) is additionally shifted symmetrically downward if needed so no active post-fader sample peak exceeds **Max post-fader peak** (`fader_post_max_peak_db`, default `-1.0 dBFS`, range `-24.0` to `0.0 dBFS`) — leaving Pre-Fader Targets (`target_rms`, `target_peak`) and `0.00 dB` dry relative mix balance unchanged while downstream bus pre-insert trims automatically absorb the upstream cut shift (and relaxing only a conflicting cut's post-fader shift gracefully with disclosure if a physical trim boost rail or fader floor prevents full downward shifting). Outliers sit inside a reserved upper outlier band (leaving at least `fader_outlier_headroom_db` below the DAW's fader ceiling, and capped within `4.0 dB` above bulk tracks). When enabled for non-destructive DAW staging, bounded peak relaxation eases clip/trim attenuation on outlier tracks (and eligible mixed buses unless `fader_strict_bus_relaxation` is enabled) just enough to fit while enforcing strict safety caps: unrestricted outlier tracks, pure-outlier buses, and insert-free mixed summing buses (`≤ min(-2.0, target_peak + 4.0) dBFS`, RMS `≤ target_rms + 3.0 dB`, max `+4.0 dB`), protected mixed buses with active non-trim inserts (`≤ min(-3.0, target_peak + 3.0) dBFS`, RMS `≤ target_rms + 1.5 dB`, max `+1.5 dB`), verified true peaks `≤ -1.0 dBTP` (failing closed to `≤ -5.5 dBFS` if unverified), cuts never turned into boosts, and dry Master/Stereo Out outputs bounded below `-2.0 dBFS` / `-1.0 dBTP`. Named `anchor` tracks bypass percentile rebalance, post-fader headroom shifting, and relaxation. Destructive WAV rendering (`-x` / `bake_gain=True`) automatically disables outlier relaxation by default (unless `--outlier-relax` / `bake_outlier_relax=True` is set) so rendered WAVs strictly obey `target_peak`. Saved `.spsession` files persist schema `v14`: archived `v1–v13` sessions recall their original saved faders with zero false dirty-config markers and upgrade cleanly if you edit headroom settings or click **Revert to Preset**.
- **Legacy compatibility:** Deprecated CLI flags `--force_transient` (mapped to `--force_peak`), `--crest_threshold`, and `--force_sustained` remain accepted with stderr warnings. Older `.spsession` (v7 → v8) and preset files migrate automatically (`Transient → Peak`, `Sustained → Auto`, `Skip → Skip`; prepared outputs with auto-shifted tracks are marked stale).

### 3.6 Tail exceedance report (significant regions above anchor)

Under percentile anchoring on RMS-governed tracks, lists contiguous regions exceeding the anchor by more than `tail_min_exceed_db` (`3.0 dB`), giving exact timestamps for manual clip-gain rides or automation.

---

## 4. Processing (Stage C)

In CLI execute mode (`-x` / `--execute`), SessionPrep writes gain-adjusted copies to `processed/` without altering originals. In the GUI, Phase 2 `Prepare` writes prepared WAVs to `sp_02_prepared/`.

> **In-place backups (`--overwrite`):** Keep each backup WAV together with its adjacent `.sessionprep-backup.json` receipt file so later runs can verify the first-generation copy against the current source. An older byte-identical backup can be adopted; if files differ without a receipt, pick a fresh backup folder to preserve both versions.

### Optional corrective processing

All three corrective filters run **before** gain calculation and preserve sample count and channel layout. Automatic selection defaults are off (`repair_auto_dc = false`, `repair_auto_low_cut = false`, `repair_auto_ultrasonic = false`):

| Filter | Config Key & Default | Topology & Slope | Auto-Selection Gate | Notes & Trade-offs |
|---|---|---|---|---|
| **DC removal** | `repair_auto_dc` (`false`) | Causal minimum-phase 1st-order Butterworth IIR (`6 dB/oct` at `2 Hz`) | 3 consecutive `0.5 s` same-sign windows `> dc_offset_warn_db` (`-40.0 dBFS`) | Selecting both DC removal and Subsonic filter applies the stronger high-pass once. |
| **Subsonic filter** | `repair_auto_low_cut` (`false`), `repair_low_cut_hz` (`10.0 Hz`, range `5–40 Hz`) | Causal minimum-phase 2nd-order Butterworth IIR (`12 dB/oct`) | After any DC removal: 3 consecutive `1 s` windows (50% overlap) up to `min(20 Hz, subsonic_hz)` exceeding both `-50 dBFS` absolute RMS and `subsonic_warn_ratio_db` (`-20.0 dB`) | Minimum-phase IIR introduces low-end phase shift near cutoff — avoid enabling asymmetrically on only one mic of a phase-locked pair (e.g., Kick In without Kick Out). |
| **Ultrasonic filter** | `repair_auto_ultrasonic` (`false`) | Zero-phase (delay-compensated linear-phase) Kaiser-windowed FIR (passband `≤ 20 kHz`, `≥ 80 dB` stopband `≥ 24 kHz`; eligible at `≥ 50 kHz`) | Same 5 × `100 ms` (50% overlap) gate as [§2.13](#213-ultrasonic-content) | No passband phase shift; introduces symmetric pre- and post-ringing at sharp transients or edit boundaries. |

For automatic low-cut selection, the local meter subtracts each frame mean before applying a Hann window. Stationary tones inside a band edge contribute full windowed RMS (including zero-bin taper energy), while overlapping edge components qualify only when confidently in-band.

#### Reviewing & verifying repairs in the GUI

- **Defaults & per-track Processing menu:** Set automatic selection defaults in `Preferences → Config Presets → Corrective Processing`, override per project in Phase 2 `Config`, or toggle `DC removal`, `Subsonic filter`, and `Ultrasonic filter` directly per track (or across multi-selected rows via `Alt+Shift`) from the Phase 2 **`Processing`** dropdown (which tags detector-flagged items `· recommended`, disables `Ultrasonic filter` on `< 50 kHz` tracks, and includes **`Configure & A/B in File pane…`** to open the 3-row Track Repairs editor on any readable track). If DC removal also clears Subsonic Content, both findings point to DC removal while remaining local rumble still offers the subsonic filter. `Use preset` clears a track override.
- **Post-repair verification:** Phase 2 rechecks enabled signal detectors on the repaired audio before normalization. `✓ Correction applied` confirms a flagged detector now passes; `New after repair` highlights a newly triggered finding. The Analysis column and Summary reflect remaining findings for the active audition source.
- **Before/after tables & navigation:** `Review repair` compares `Original` and `Corrected` side by side (`—` when unavailable; note a whole-track subsonic check can pass while local rumble regions remain). Waveform and Spectrogram track the selected source (`Show original locations` returns to source evidence at the current zoom/playhead). `Back to findings` (`Alt+Left`) restores expanded findings, scroll position, open Help, and keyboard focus. Completed checks are saved in `.spsession` files.

#### Unity-gain Prepare, headroom promotion & boundary settling

- **Unity-gain repaired WAVs:** Phase 2 `Prepare` renders **only** tracks with active corrective repairs (or topology channel rerouting) at **unity gain** into `sp_02_prepared/`, without baking Peak-Capped RMS loudness into the files. Untouched passthrough tracks skip disk writes and transfer directly from their original WAVs; disabling repairs on a previously prepared track cleanly retires its obsolete file on the next `Prepare`.
- **Automatic 32-bit float overshoot promotion:** If a unity-gain corrective filter causes transient peak overshoot (`> 0 dBFS`) on a fixed-point `.wav`, `.aif`, or `.aiff` file, `Prepare` automatically promotes that repaired output losslessly to 32-bit float (`FLOAT`) instead of clipping or forcing manual gain reduction. Non-WAV/AIFF containers (e.g., `.flac`) and non-finite / out-of-range inputs fail closed without replacing previously valid outputs. When baking gain in CLI execute mode, fixed-point PCM limits still report the exact required reduction in `0.1 dB` steps.
- **Boundary settling:** When a filter rings into an edit gap (channels with `≥ 100 ms` of exact source silence), SessionPrep reports the first and last affected sample and peak level whenever ringing exceeds `-120 dBFS` before gain (included in both text and JSON reports).

---

## 5. Session Gain Staging Modes & Fader Restoration (Stage D)

SessionPrep separates gain staging into two clean axes:

1. **Session Gain Staging Policy (`Preserve Mix` | `Unity` | `Off`):** Owned by the active session via the Phase 1 toolbar switch **Gain Staging: `Preserve Mix` | `Unity` | `Off`** and mirrored live in the **Phase 2 › Session Config** header (also switchable from Phase 2 Summary/File reports without reanalyzing audio, or via `--unity-faders` / `--gain-staging-off` in the CLI). New unsaved GUI folders initialize from `default_gain_staging_mode` (`Default Gain Staging`) in `Preferences › Config Presets › Gain Staging`; switching presets or clicking `Revert to Preset` inside an already-open session preserves the project's active policy. Standalone CLI runs default to `Preserve Mix` unless `--unity-faders` or `--gain-staging-off` is passed.
2. **Per-DAW Track Gain Method (`<daw>_track_gain_method`):** Selects *how* each DAW applies pre-insert `+g` track gain when Session Gain Staging is `Preserve Mix` or `Unity` (Pro Tools always uses native Clip Gain; DAWproject, REAPER, Logic Pro, Fender Studio Pro, and Cubase / Nuendo each expose a 2-choice `Track Gain Method` dropdown). Audio-track trim/Pre-Gain insertion is derived automatically from `Track Gain Method` and suppressed in native Clip/Item/Region Gain and `Gain Staging: Off` modes.

- **Preserve Mix *(default)*:** Calculates inverse fader offsets matching the gain applied in Stage C, keeping incoming file-level balance intact (matching the rough mix whenever multitracks were exported post-fader).
- **Unity:** Keeps full Peak-Capped RMS pre-insert gain (Stage C) and linked multi-mic group gains intact, skips headroom rebalancing and named fader anchors, and leaves all track and bus faders at `0.0 dB` unity — ideal for raw pre-fader or unmixed multitracks where auditioning in Phase 1 reveals no rough balance worth preserving.
- **Off:** Bypasses Peak-Capped RMS gain staging session-wide (`0.0 dB` pre-insert gain and `0.0 dB` track & bus faders). Phase 2 disables the **Gain Mode**, **Gain**, and **RMS Anchor** cells (while preserving your overrides if you switch back) and keeps the **Processing** corrective repairs menu, Strip Silence, and DAW session creation fully active.

| Stage | Example: quiet synth pad |
|---|---|
| **Input** | `-24 dBFS` RMS |
| **Pre-insert gain (Stage C)** | `+6.0 dB` (`Preserve Mix` / `Unity`) · `0.0 dB` (`Off`) |
| **Post-insert fader (`Preserve Mix`)** | `-6.0 dB` (restores incoming balance) |
| **Post-insert fader (`Unity` / `Off`)** | `0.0 dB` (unity fader start) |

- **Grouping, headroom & anchors:** Linked tracks always share the lowest individual gain among active members in `Preserve Mix` and `Unity`. In `Preserve Mix`, DAW-aware fader centering (`fader_headroom_mode`, defaulting to `auto_balanced` — `Balanced — 60% Reserve`, or `custom` using `fader_headroom_db`) bidirectionally centers eligible logical units around `0 dB` while preserving upward ride room and handling hot outliers under `fader_rebalance_mode` (`p95` default); a named anchor instead shifts the bank together so the first matching active track reads `0.0 dB` (taking priority over the headroom target, which can push another track above the DAW ceiling if a large upward shift is needed). In `Unity` and `Off`, headroom shifting and named anchors are bypassed and every track fader stays at `0.0 dB`. Display convention toggles (`standard` vs. `aes17`) shift readouts and targets together without changing applied audio gain.
- **Session-led DAW resolution:** Session Gain Staging (`Preserve Mix` | `Unity` | `Off`) always governs fader offsets and bypass behavior across all 7 DAWs without altering saved presets: in `Preserve Mix`, pre-insert `+g` (via each DAW's selected `Track Gain Method`) pairs with balanced inverse `-g` faders; in `Unity`, pre-insert `+g` pairs with `0.0 dB` track & bus faders; in `Off`, all pre-insert track gain, track/bus trim insertion, and bus staging resolve cleanly to `0.0 dB`. Legacy presets containing `<daw>_gain_mode` or `<daw>_insert_track_trim` migrate automatically on load.
- **Pro Tools:** Phase 3 writes a new `.ptx` session with static Clip Gain, Track/Bus Faders, and Slot A Trim settings directly on disk (see [§9](#9-session-assembly-pro-tools-cubase--nuendo-logic-pro-reaper-fender-studio-pro-ardour--dawproject)).
- **REAPER:** Phase 3 writes a new `.rpp` project (from a mix template or built-in Blank Project mode) with native Item Gain (`VOLPAN`), inverse track faders, Slot 1 JSFX `utility/volume` (or optional template VST3) bus trims, and `<ProjectDir>/Media/` WAV staging.
- **DAWproject:** Phase 3 writes Slot 1 VST3 Trim (or optional Clip Gain lanes) and fader volumes directly into the `.dawproject` archive.
- **CLI & JSON reports:** CLI execute mode writes `sessionprep.txt` and `sessionprep.json` (schema `3.0`, including `session.config.gain_staging_mode`). For delivery automation, consume only tracks where `processing.status == "written"` (planned and failed tracks have `null` applied values; `--gain-staging-off` writes `0.0 dB` gain and `0.0 dB` fader offsets).

---

## 6. GUI Waveform Controls

### 6.1 Mouse

| Action | Effect |
|---|---|
| `Click` | Set playback cursor position (without clearing an active or bypassed loop region) |
| `Drag` (`>= 4 px`) | Define a DAW Cycle/Locator loop region (`>= 50 ms`), enable `Loop`, and snap/seek the playhead to `loop_start` |
| `Drag left / right edge` | Resize the loop start or end locator (`±5 px` hit zone, horizontal resize cursor) |
| `Drag top locator bar` | Slide the loop region across time while preserving its exact duration (`10 px` top grip bar) |
| `Double-click overlay` | Quick-loop any highlighted 1D/2D detector finding with `±250 ms` context padding, enable `Loop`, and snap playhead to `loop_start` |
| `Hover` | Crosshair guide with dBFS readout (waveform) or frequency readout (spectrogram) |
| `Wheel` (unmodified) | Scroll vertically through channel lanes when multi-channel overflow is active |
| `Ctrl + wheel` | Horizontal zoom (centered on pointer) |
| `Ctrl + Shift + wheel` | Vertical zoom (amplitude in waveform, frequency range in spectrogram) |
| `Shift + Alt + wheel` | Scroll up / down (frequency pan in spectrogram mode) |
| `Shift + wheel` | Scroll left / right |

### 6.2 Keyboard Shortcuts

| Key | Effect |
|---|---|
| `R` | Zoom in (centered on mouse guide, or cursor if not hovering) |
| `T` | Zoom out (centered on mouse guide, or cursor if not hovering) |
| `L` | Toggle loop playback on/off (preserves dimmed locator bounds when off; if no region exists yet, loops the visible zoomed viewport or full track; suppressed in text/numeric/combo inputs) |
| `Esc` | Clear the current loop region when the waveform plot has keyboard focus |

> Click the waveform first to give it keyboard focus before using `R`, `T`, or `Esc` shortcuts. `Space` and `L` work across the waveform panel and focused detached waveform window without stealing input from text or numeric fields.

### 6.3 Preview Header and View Settings

#### Original vs. Corrected audition (Phase 2)

`Original` and `Corrected` switch between the routed source and its repaired audio before normalization and output gain (filled segment = active source; `Left`/`Right` switch at the current sample, `Space` activates focus). Every switch applies a `10 ms` crossfade, and starting, stopping, and seeking use short fades. A common monitor pad keeps device samples within full scale across both sources (Phase 1 direct playback also attenuates over-range samples).

#### Spectrogram scales, streaming & precision

`Full range`, `Low (0–100 Hz)`, and `High (20 kHz–Nyquist)` share a sine-peak dBFS color scale calibrated across both band edges (including pull-up/pull-down sample rates). Near DC and Nyquist, adjacent frames confirm stationary tones spanning less than one window cycle when reliable. Each screen cell preserves its strongest measured event across zoom/resize, and the RMS peak marker and curve share exact sample positions (using available samples on clips shorter than one RMS window). Full-range and inspection spectrograms render across channels in parallel with left-to-right progressive streaming and session-scoped cross-track caching so revisiting tracks renders immediately.

#### Collapsible & detached preview

Waveform preview is a local disclosure drawer in Track Layout (expanded by default for immediate multi-track auditioning), File detail, and Phase 3 Session Assembly. Reopening restores waveform, cursor, zoom, and proportional splitter height.

When many channels are active in Waveform mode, each lane keeps a `40 px` minimum height with per-lane labels, a pinned bottom time axis, and vertical scrolling (static per-lane dB ticks auto-hide below `48 px` lane height while hover dBFS readouts stay active). Detaching pops the live panel into a floating window that follows the active phase tab without reloading playback, zoom, scroll, or overlays.

#### Header & View Buttons

| Button | Effect |
|---|---|
| `Waveform / Spectrogram ▾` | Switch between Waveform and Spectrogram display modes |
| `Full range ▾` | Select spectrogram frequency band (`Full range`, `0–100 Hz`, `20 kHz–Nyquist`; Phase 2) |
| `Display ▾` | Waveform: Anti-Aliased Lines, Line Thickness; Spectrogram: Frequency Scale (**Logarithmic `20 Hz–20 kHz`** default or **Mel**, persisted across phases), FFT Size, Window, Color Theme, dB Floor, dB Ceiling |
| `Detector Overlays ▾` | Toggle visibility of individual detector overlays (both modes; 2D spectrogram regions display high-contrast cased borders, centered interior pills on wide boxes, severity-prioritized non-overlapping floating loss pills above narrow boxes, and detailed hover tooltips) |
| `Peak / RMS Max` | Toggle peak (`P`) and max-RMS (`R`) markers (waveform mode, off by default) |
| `RMS L/R` | Toggle per-channel RMS envelope (yellow, waveform mode) |
| `RMS AVG` | Toggle combined RMS envelope (orange, waveform mode) |
| `Fit waveform` | Reset zoom to show the entire file |
| `Zoom in / out at cursor` | Step horizontal zoom around the playback cursor |
| `Scale up / down` | Adjust vertical amplitude scale (waveform) or frequency range (spectrogram) |
| `Detach / Re-attach` | Pop the live waveform preview into a floating window (or dock it back) across Phases 1–3 |

### 6.4 Playback Controls

| Control | Effect |
|---|---|
| `▶ Play` | Start playback from cursor position (when `Loop` is on and cursor is at or past `loop_end`, playback starts cleanly from `loop_start`; when cursor is before `loop_start`, playback pre-rolls linearly into the loop and then wraps) |
| `■ Stop` | Stop playback and return cursor to start position |
| `⇄ Loop` | Enable or bypass click-free DAW Cycle/Locator loop playback (`L`). Uses `10 ms` C2 Blackman crossfades upstream of Mix Bands for exact-period zero-drift wrapping and smooth live handle edits. Turning `Loop` off dims and preserves the locator bounds; clicking `Loop` with no region loops the visible zoomed viewport or full track. Loop bounds persist in seconds across track switches within the same session (non-destructively clamping effective end on slightly shorter tracks and auto-clearing on session reset or incompatible short tracks). In Phase 3 Strip Silence, `Skip` wraps to the first kept region inside the loop while `Stop` stops at the active clip boundary without jumping outside the loop |
| `⇄ MM:SS.d–MM:SS.d (X.Xs) ×` | Loop span readout chip (compacts to `X.Xs ×` at medium widths). Click the span to zoom horizontally to the loop region with `10%` context padding; click `×` to clear the loop |
| `All channels ▾` | Stereo/multichannel audition or per-channel solo (`Ch 0 (L)`, `Ch 1 (R)`, …) |
| `◎ Mono` | Orthogonal live click-free mono fold-down (`(L+R)/2` stereo, equal-weight multichannel sum, or unity centering on a soloed channel; disabled on 1-ch tracks) |
| `Mix Bands` | Toggle monitoring-only **8-band 48 dB/oct LR8 Mix-Band Solo/Mute** (`SUB <60`, `BASS 60–125`, `UPPER BASS 125–250`, `LOW MIDS 250–500`, `MIDS 500–2k`, `UPPER MIDS 2–4k`, `TREBLE 4–8k`, `UPPER TREBLE >8k`; Mute overrides Solo; dims unheard bands; auto-resets to bit-exact neutral bypass on track switch; never alters exported audio). In unzoomed full-range Logarithmic Spectrogram with sufficient height and width, band controls render directly inside an interactive right-hand Mix-Band Gutter (`S`/`M` buttons, Hz hover tooltips, and `Reset bands` below); Waveform, Mel, zoomed, linear inspection, and compact views automatically switch to the horizontal bottom Mix-Band strip with zero duplication |
| `Space` | Toggle play/stop in both the main window and a focused detached waveform window without stealing `Space` from buttons or text fields (in Phase 1, pressing `Space` while audio finishes loading from peak preview queues playback automatically) |

**Phase 1 multi-track audition:** Selecting multiple tracks sums them live with mono tracks centered via `Preferences › Global › General › Waveform & Reports › Multi-track mono pan law` (`-3 dB (Equal Power)` default, `0 dB (Unity / Reaper)`, or `-6 dB (Linear)`), symmetric surround folding to stereo, and a uniform sample-peak trim targeting `-1.0 dBFS` (up to `+12 dB` boost on quiet sums, gated off below `-60 dBFS`).

---

## 7. GUI Track Table Controls

- **Summary vs. File view:** `Summary` separates file health counts from finding counts and provides `Review file` links that track rows even after table sorting. In `File`, track metadata condenses onto a single line (`sample rate / bit depth / channels · MM:SS.d`, with optional `Chunks`/`Origin` metadata below), followed by a compact, default-collapsed **Peak-Capped RMS** disclosure card (`mode · gain · post-peak · post-RMS`, plus compact `Group` delta on grouped tracks) so **Detector findings** sit immediately above the fold. Clicking the card header or `Details` / `Hide` (or pressing `Enter` / `Space` when focused) toggles the full 5-column breakdown, clickable governing-peak timestamp with exact sample count, and Gain Staging mode switch links; the open/closed preference persists across track switches within the session and resets on new sessions. Tracks with active **Red** (`> 0.0 dBFS/dBTP`) or **Amber** (`> -1.0 dBFS/dBTP`) headroom warnings auto-expand automatically without changing your session toggle preference, and keep their colored left stripe and inline warning callout visible even if manually collapsed. `Gain Staging: Off` remains collapsible for Peak jump and mode-switch links, while pure inactive states (`Noise Floor Hold`, `Skip`, `Silent`, `Error`) render as non-collapsible single-line cards with exact sample counts retained on the metadata line. Below the normalization card, findings appear as flat, single-view **Detector Finding Cards** with aligned severity/status badges, human-readable scope pills (timecodes, counts, or frequency ranges), inline 3+1 triage toggles, aligned actions (`Review repair`, `Visualize`, `Help`), and inline `Original → Corrected` comparison strips on repaired tracks.
- **Visualize:** Offered when a finding has waveform locations; selects only that detector's overlays, expands the preview, and fits the whole file without altering RMS curves, markers, or open Help. Manual choices in `Detector Overlays` still allow combining multiple detectors.
- **Help panel:** Opens the full explanation in a right-side scrolling pane with a sticky title, symbol-only **Detach / Re-attach** button (to pop Detector Help into a persistent floating tool window and reclaim full File report width), and `X` close button (`Esc` or `X` restores report width and focus). Changing files/sessions or removing the active finding closes Help automatically. Presentation-only — never alters audio or analysis.

### 7.1 Analysis Column & Detection Triage

Shows remaining-open color-coded severity counts alongside per-track triage progress (only **Problem** and **Attention** findings count toward completion; **Information** findings remain optional):

| Display | Meaning |
|---|---|
| `1P 1A` | 1 open Problem (red), 1 open Attention (amber), none triaged yet |
| `1P 2/3` | 1 Problem still open; 2 of 3 trackable findings already triaged |
| `✓ 2/2` | All trackable findings triaged (green), none flagged for DAW Work |
| `✓ 2/2 1 DAW` | All trackable findings triaged, with 1 item flagged for follow-up in the DAW |
| `1I` | Optional Information finding(s) only |
| `OK` | All detectors clean (green) |
| `Error` | File could not be read (red) |

Sorting the `Analysis` column orders unresolved work first: `Error` → Open Problems (untouched, then partial) → Open Attention (untouched, then partial) → Complete with DAW Work → Complete → Info-only → `OK`.

Each finding in **File** and **Summary** includes an inline strip of three single-click status toggle buttons plus a **Note** button (hover any button for its tooltip; click an active status again to toggle back to `Open`; click the **Note** button or `Edit` to open the note popover, `Ctrl+Enter` to save, `Esc` to cancel):

| Button / Status | Meaning |
|---|---|
| *(all muted)* `Open` | Default unreviewed finding |
| Checkmark · `Accepted` / `Accepted (auto)` | Reviewed and accepted or resolved (`Accepted (auto)` displays a green corner dot when a SessionPrep repair verifies clean, and reverts to `Open` if the repair is later disabled unless manually overridden) |
| Sliders · `DAW Work` | Needs follow-up inside the DAW (e.g., manual de-clipping, editing, or EQ); collected into the **Summary → DAW Work** punch list with one-click **Copy punch list** |
| Cross `×` · `False Detection` | Reviewed and dismissed as a false positive |
| Note icon | Add or edit an optional note (highlighted blue when a note is present) |

Triage statuses and notes are preserved across `Reanalyze`, pruned cleanly on save when findings no longer exist, and persisted in `.spsession` files (legacy saved `"fixed"` entries migrate automatically to `"accepted"` on load).

Edit `Gain` directly or via up/down buttons in `0.1 dB` steps (disabled values such as `Skip` remain muted; mouse wheel scrolls the table without changing values).

### 7.2 Selection

| Action | Effect |
|---|---|
| `Click` | Select single row |
| `Shift + click` | Extend selection to contiguous range |
| `Ctrl + click` | Toggle individual rows (non-adjacent selection) |

### 7.3 Batch Editing

Hold `Alt+Shift` and click a supported control in any selected row to apply that value to every selected row (preserving selection while menus open, allowing re-selection of the current value, and restoring selection after async re-analysis and re-sorting):

| Control | Column | Effect |
|---|---|---|
| **Mode** | 3 | Override per-track normalization mode (`Auto`, `Peak`, `RMS`, `Skip`) |
| **RMS Anchor** | 5 | Override per-track RMS anchor (triggers full detector + processor re-analysis) |
| **Group** | 6 | Assign selected tracks to a group via the searchable, viewport-aware dropdown (expands to available screen height, flips upward near the bottom edge, supports live multi-token `"Filter groups…"` filtering, and updates linked gains and row tinting) |
| **Processing** | 7 | Toggle processor inclusion across selected tracks |

### 7.4 RMS Anchor Override

Per-track dropdown overriding the session's `rms_anchor` setting (re-runs detectors and processors for affected tracks):

| Label | Override Value | Meaning |
|---|---|---|
| `Default` | *(none)* | Inherit the session's effective RMS anchor |
| `Max` | `max` | Loudest gated RMS window |
| `P99` / `P95` / `P90` / `P85` | `p99` / `p95` / `p90` / `p85` | Nth percentile of gated RMS windows (`P95` is the global default) |

### 7.5 Mode Override (`Auto`, `Peak`, `RMS`, `Skip`)

Per-track Mode dropdown (manual overrides show a blue dot; group-limited siblings show `Auto (Grp)`, `Peak (Grp)`, or `RMS (Grp)` with a tooltip naming the governing track). Re-runs processors only and clears prior manual gain edits on that track:

| Label | Effect |
|---|---|
| `Auto` | Peak-Capped RMS (`Auto (RMS)`, `Auto (Peak)`, or `Noise Floor` at `≤ -70.0 dBFS`) |
| `Peak` | Ignore `target_rms`; normalize directly to `target_peak` (capped by `max_gain_db`) |
| `RMS` | Ignore `target_peak`; normalize to `target_rms` (capped by `max_gain_db`, with lazy `dBTP` warnings) |
| `Skip` | Exclude track from normalization (`0.0 dB` gain, `0.0 dB` fader offset) |

### 7.6 Groups and Config Tabs

- **Groups tab:** Manage session group rules (keywords, color, Gain Linked, Strip Silence opt-in, DAW target folder), switch group presets, or run `Auto-Group`.
- **Config tab:** Override analysis, detector, processor, DAW, and presentation parameters for the current session without altering global Preferences. Overridden fields show a blue dot, support per-field reset or `Revert to Preset`, and include the live `Filter settings` search box and `?` / `F1` Setting Help dock.

---

## 8. Pro Tools Utils Window

Available under `Tools → Pro Tools Utils…`, this optional companion window connects to a running Pro Tools session via PTSL (Pro Tools Scripting Library) and is independent of Phase 3 offline `.ptx` session creation.

- **Connection & window:** Click the status button (`Pro Tools: Offline`) to connect or check PTSL settings (`protools_host = localhost`, `protools_port = 31416`); check `Always on Top` to float above Pro Tools. On ultrawide displays (`≥ 2:1` aspect ratio), the window opens with a narrower initial width, centered and resizable with height fitted to the active tab.
- **Color Picker tab:** Shows your SessionPrep palette; clicking any swatch applies it to the currently selected Pro Tools tracks, perceptually matched in CIE L\*a\*b\* space to the active Pro Tools palette.
- **Track Heights tab:** Save, edit, and apply named track-height presets (persisted in `sessionprep.config.json`) across `All tracks`, `All visible tracks`, or `Selected tracks` — either uniformly (`All`) or per `Track Type` (Audio, Aux, Instrument, MIDI, Master, VCA, Basic Folder, Routing Folder, Video, Comp Lane, and ruler lanes: Tempo, Markers, Meter, Key Signature, Chord Symbols).

---

## 9. Session Assembly (Pro Tools, Cubase / Nuendo, Logic Pro, REAPER, Fender Studio Pro, Ardour & DAWproject)

Phase 3 creates a fresh Pro Tools `.ptx` session (from a mix template or built-in Blank Pro Tools Project mode), Cubase / Nuendo `.cpr` project (from a mix template or built-in Blank Cubase / Nuendo Project mode), Logic Pro `.logicx` package (from a mix template or built-in Blank Logic Pro Project mode), REAPER `.rpp` project (from a mix template or built-in Blank REAPER Project mode), Fender Studio Pro `.song` project (from a mix template or built-in Blank Fender Studio Pro Project mode), Ardour `.ardour` project (from a `.ardour`/`.template` mix template or built-in Blank Ardour Project mode), or self-contained `.dawproject` archive (from a mix template or built-in Blank DAWproject mode) directly offline, leaving templates and original audio files untouched.

### 9.1 Common Phase 3 Controls

- **Setup table** (`Track Name`, `✓`, `File`, `Ch`, `Group`, `Strip`): Pure template assignment sources table (track gains, inverse faders, topological cuts, and outlier controls live together with bus staging inside the **Signal Flow** tab as one single source of truth). Double-click any Track Name to rename it for the DAW without renaming the file on disk. Right-click tracks for `Duplicate for DAW` (creates extra manifest entries sharing one audio file with `-[1]`, `-[2]`, … suffixes).
- **Routing & Folders & Downstream Buses Preview:** Click `Fetch` to read the template's folder tree offline, drag tracks into folders, or click `Auto-Assign` (from group DAW targets) and `Unassign All`. Across all 7 DAWs, the 4-column tree displays full untruncated routing chains (`→ Bus → … → Master`), deterministic export fates (`Active (parallel)`, `Preserved (FX)`, `Pruned (empty)`, `Pruned (orphan)`, `Hidden & powered off`, `Kept (mixer-only)`, `Kept (cleanup off)`), structured hover tooltips, and a collapsible read-only **`Downstream Buses & Auxes`** section (collapsed by default) showing every downstream submix bus, Aux, and FX return. The summary strip reports live cleanup counts (`Prune: NF · NB · NV` or `Hide: N stacks` for Logic Pro) that update immediately as tracks are assigned or cleanup settings change.
- **Unified destination & save behavior:** Every DAW target shares the same `Project directory` rule in both normal mode (`Create`) and Batch Mode (`Enqueue >>`; hovering the button previews the resolved destination):
  - **Configured `Project directory`:** Writes directly with no file/folder dialog — `<project_dir>/<ProjectName>/<ProjectName>.ptx` (+ `Audio Files/`) for Pro Tools, `<project_dir>/<ProjectName>/<ProjectName>.cpr` (+ `Audio/`) for Cubase / Nuendo, `<project_dir>/<ProjectName>.logicx` for Logic Pro, `<project_dir>/<ProjectName>/<ProjectName>.rpp` (+ `Media/`) for REAPER, `<project_dir>/<ProjectName>/<ProjectName>.song` (+ `Media/`) for Fender Studio Pro, `<project_dir>/<ProjectName>/<ProjectName>.ardour` (+ `interchange/`) for Ardour, and `<project_dir>/<ProjectName>.dawproject` for DAWproject. Across all 7 offline DAW targets, any pre-existing destination path (including an empty project folder) asks for explicit confirmation in normal mode before atomically replacing the entire project folder/bundle (or single `.dawproject` archive) with rollback safety, blocks overwriting a destination that contains your template or source audio files, and is always refused in Batch Mode without modifying existing targets.
  - **Empty `Project directory` (free placement):** Opens a picker starting at `Preferences › Global › Default project directory` (falling back to the current session folder): a parent-folder chooser for folder-based DAWs (Pro Tools, Cubase / Nuendo, Logic Pro, REAPER, Fender Studio Pro & Ardour, automatically creating `<ChosenFolder>/<ProjectName>/`) and a native Save dialog for single-file DAWproject exports. In Batch Mode, this prompt runs once on `Enqueue >>` to lock in the destination so `Run Batch` executes unattended with zero dialogs.
- **Automatic repaired-WAV routing:** Phase 3 automatically routes unity-gain repaired WAVs from `sp_02_prepared/` for tracks with active Phase 2 corrective repairs (marking them with `[R]` and a repair tooltip in the Setup table, `(repaired WAV)` in `Routing & Folders`, and `Repaired WAVs: X/Y auto-routed` in the summary bar, and failing loudly if repairs are stale or un-Prepared) while sourcing untouched tracks directly from their original WAVs — always applying Peak-Capped RMS gain staging non-destructively (or `0.0 dB` when Phase 1 `Gain Staging` is `Off`). Strip Silence preview automatically reads the repaired WAV when ready.
- **Batch Processing Mode** (`File → Batch Processing Mode`): Queue multiple prepared sessions in the Batch Queue dock (with `.spbatch` save/load) and assemble all sessions sequentially.

### 9.2 Pro Tools Offline `.ptx` Assembly (Mix Templates & Blank Project Mode)

#### Template resolution, Blank Pro Tools Project & offline creation

Each **Mix Templates** entry configures a `Name`, `.ptxt` `Template Path`, per-template `Fader Ceiling (dB)` (`0.0` to `+12.0 dB`, default `+12.0 dB`), and an inline-editable `Template Group` (auto-resolving `~/Documents/Pro Tools/Session Templates/<group>/<name>.ptxt` on Windows/macOS when no explicit path is given; explicit `.ptxt` paths work on Windows, macOS, and Linux). The built-in **Blank Pro Tools Project** target (`protools_enable_blank_project`, `"Enable Blank Project Choice"`, default `true`) requires no template and automatically creates top-level Routing Folders from active SessionPrep groups (plus an `"Ungrouped"` fallback when mixed ungrouped tracks exist, or `"Tracks"` when no groups are assigned). `Fetch` (for templates), `Signal Flow` preview, and `Create` work directly on disk — Pro Tools does not need to be open.

Creating a session stages BWF/UMID-linked WAVs into `<project_dir>/<session_name>/Audio Files/` (converting sample rate or bit depth when needed) and writes a complete `.ptx` preserving pre-existing template tracks, clips, playlists, and native Edit window views (`waveform` for Audio, `notes`/`clips` for MIDI/Instrument, `volume` for Aux/Folder/VCA/Master).

#### Two-level gain staging (Native Clip Gain + Session Gain Staging Policy)

Pro Tools always applies pre-insert track gain using native **Clip Gain** (`-144.0` to `+36.0 dB`, zero insert slots consumed on audio tracks), paired with Track Faders (`-144.0` to per-template `fader_ceiling_db`, `0.0` to `+12.0 dB`, default `+12.0 dB`) governed directly by the active Session Gain Staging policy:

| Session Gain Staging | Pre-Insert Clip Gain | Track Fader Offset | Notes |
|---|---|---|---|
| `Preserve Mix` *(default)* | `+gain_db` (non-destructive on raw & unity-gain repaired WAVs) | Inverse `fader_offset` | Preserves incoming file-level balance; symmetrically pulls back Clip Gain if an inverse fader would exceed `fader_ceiling_db` |
| `Unity` | `+gain_db` | `0.0 dB` (unity) | Calibrates track inserts & buses; ignores incoming fader balance |
| `Off` | `0.0 dB` | `0.0 dB` | Bypasses track & bus gain staging cleanly |

Legacy gain-baked WAVs keep Clip Gain at `0.0 dB` (avoiding double-gain) and carry their baked inverse fader offset under `Preserve Mix`.

#### Gain insert plugin (`protools_trim_plugin`, default `auto`)

| Plugin Option | Gain Range | Selection Behavior |
|---|---|---|
| `auto` (`Auto (Template / Avid Trim)`) | Depends on donor | Prefers cleanest matching-format template donor (`TrackControl > Trim > Protility`), falling back to stock Avid Trim |
| `trim` (`Avid Trim`, `+6 dB` mode) | `-144.0` to `+6.0 dB` | Always available; uses template donor or clean stock instance |
| `trackcontrol` (`DMG Audio TrackControl`) | `-200.0` to `+18.0 dB` | Uses template donor or clean AAX instance |
| `protility` (`Process.Audio Protility`) | `-60.0` to `+24.0 dB` | Uses template donor or clean AAX instance |

On Windows/macOS with a local Pro Tools AAX plugin cache, missing third-party plugins are marked `(not installed)` in Preferences (preserving any previously saved choice with an inline recovery banner). Existing validated Slot A trims are patched in place and never overwritten. If a bus needs more gain than its trim plugin supports (e.g., `> +6.0 dB` on Avid Trim), the trim clamps at the plugin ceiling while the inverse fader tracks the clamped value so balance stays intact.

#### Routing, cleanup, colors, groups & VCAs

| Parameter | Default | Choices / Range | Description |
|---|---|---|---|
| `protools_auto_route_folders` | `true` | bool | Routes new audio tracks to parent Routing Folder's input bus (walking up nested Basic Folders) and sets hardware input to `No Input` |
| `protools_remove_unused_aux_tracks` | `true` | bool | **Clean Up Unused Template Tracks:** Removes empty folders, cascading orphaned downstream Aux buses with zero surviving feeders, and unused template VCAs (incl. cascading super-VCAs) while keeping FX returns, parallel auxes, hardware-input auxes, active bus folders, and the Mix Bus chain |
| `protools_apply_track_colors` | `true` | bool | **Apply Track Colors from SessionPrep Groups:** Maps SessionPrep group colors to the nearest Pro Tools track color on created audio tracks and Blank Project routing folders |
| `protools_auto_group_folders` | `true` | bool | Creates or updates a group per populated folder (left deselected by default); disabling also disables `protools_group_type` and `protools_link_template_vcas` |
| `protools_group_type` | `Mix/Edit` | `Mix/Edit`, `Mix`, `Edit` | Group type created for populated folders (`Edit`-only groups cannot link to VCA masters, automatically disabling `protools_link_template_vcas`) |
| `protools_link_template_vcas` | `true` | bool | Links each folder group to its matching template VCA master (active when `protools_auto_group_folders` is enabled and `protools_group_type` is `Mix/Edit` or `Mix`) |

### 9.3 Signal-Flow Bus Gain Staging & Phase 3 Inspector (Pro Tools, Cubase / Nuendo, Logic Pro, REAPER, Fender Studio Pro, Ardour & DAWproject)

#### Offline summing

| Parameter | Default | Range | Description |
|---|---|---|---|
| `protools_stage_bus_faders` / `cubase_stage_bus_faders` / `logic_stage_bus_faders` / `reaper_stage_bus_faders` / `studiopro_stage_bus_faders` / `ardour_stage_bus_faders` / `dawproject_stage_bus_faders` | `true` | bool | **Stage Mix Buses (Signal Flow):** Enable offline multi-stage bus calibration |
| `dawproject_pan_law_db` *(GUI & CLI)*; `protools_pan_law_db` / `logic_pan_law_db` / `reaper_pan_law_db` *(CLI fallback only)* | `-3.0 dB` (`0.0 dB` REAPER) | `-6.0` to `0.0` | Mono-to-stereo pan law used during offline summing. Pro Tools `.ptx`/`.ptxt`, Cubase / Nuendo `.cpr`, REAPER `.rpp` (including gain-compensated `PANLAW > 1.0` & per-track overrides), Logic Pro `.logicx`, Fender Studio Pro `.song` (`-3.0 dB` fixed), and Ardour `.ardour`/`.template` (`-3.0 dB` fixed equal-power) read their project Pan Law automatically; DAWproject exposes `Signal-Flow Pan Law (dB)` in Preferences because `.dawproject` files do not declare a pan law |

Reconstructs the template's audio routing DAG, sums time-aligned, gain-adjusted audio in topological order (**mono and stereo** tracks/busses; `>2ch` tracks use channels 1–2 only), and computes summed Peak dBFS, active RMS dBFS, and the governing Peak-Capped RMS constraint (`Governs`: `Peak` or `RMS` on staged busses; `—` on unstaged summing folders and `Master`).

#### Recursive staging rules

- **Pure summing folders** (zero active non-trim inserts, empty Slot A / Slot 1): Stay at `0.0 dB` unity unless they act as the terminal convergence bus.
- **Intermediate staged busses (Routing Folders & Auxes):** Automatic pre-insert trim staging applies uniformly to **both intermediate insert-bearing Routing Folders and intermediate insert-bearing Aux busses**, as well as any active non-post-terminal bus already carrying a supported trim plugin and the **terminal Mix Bus**. Under **Gain Staging: Preserve Mix**, SessionPrep solves all active topological cuts in a **single pass** (decomposing the active leaf-routed DAG into independent cuts `C0`, `C1`, … or bypass-coupled locked cuts `C1·Lock`, centering each cut bidirectionally around `0 dB` for your DAW's fader ceiling and Ride-Room Profile, activating/unbypassing existing Slot A / Slot 1 trims while preserving non-gain parameters, snapping onto your DAW's real control grid, and propagating rounding residuals downstream so unequal bus depths verify to exact dry balance). Under **Gain Staging: Unity**, every staged bus receives its full pre-insert trim while keeping its bus fader at `0.0 dB` unity. Under **Gain Staging: Off**, bus staging is bypassed (`0.0 dB`).
- **Terminal Mix Bus & Master:** Under **Gain Staging: Preserve Mix**, the terminal Mix Bus applies an attenuate-only headroom trim (capped at its active template trim, `0.0 dB` on unity templates) while keeping its template fader untouched (`0.0 dB` on unity templates). Under **Gain Staging: Unity**, sparse Mix Bus sums can also be boosted via pre-insert trim while keeping the Mix Bus fader at unity. Post-terminal serial Mix Busses and `Master` stay untouched.

#### Unified Pre-Insert Trim policy & occupied-slot safety

All seven DAW processors share one uniform pre-insert trim contract:

- **Native pre-Slot-1 DAWs (`Cubase / Nuendo Channel Pre-Gain`, `Fender Studio Pro Channel Input Trim (InputFX)`, `Ardour Input Trim (±20 dB)`):** Stage pre-insert gain before Slot 1; Slot 1 plugins are untouched and never block staging.
- **Slot A / Slot 1 plugin DAWs (`Pro Tools`, `DAWproject`, `REAPER`, `Logic Pro`, `Fender Studio Pro Mixtool`):**
  - **`Auto` mode:** Keeps any supported trim plugin already in Slot A / Slot 1 (activating, unbypassing, and patching gain in place while preserving non-gain settings); inserts a matching template donor or the DAW's built-in/default fallback (`Avid Trim`, `TrackControl`, `JSFX utility/volume`, `Utility -> Gain`, or `Mixtool`) when empty.
  - **Explicit plugin selected:** Patches matching Slot A / Slot 1 trims in place (activating, unbypassing, and preserving non-gain settings), **replaces** other supported trim plugins in Slot A / Slot 1 with the configured plugin, and instantiates donor-free when Slot A / Slot 1 is empty.
  - **Unrelated plugin in Slot A / Slot 1 (conflict):** Never overwritten and never downgraded to half-compensated `fader_only` staging. Signal Flow preview highlights every conflicted bus in red (`SLOT A BLOCKED` / `SLOT 1 BLOCKED`) with exact fix guidance, and `Create` refuses export until Slot A / Slot 1 is cleared or `Stage Mix Buses (Signal Flow)` is disabled.
- **Legacy fader-only staging:** Used only when pre-insert trim gain is disabled (or on zero-insert non-terminal single-track folders without downstream trim).

#### Linear-estimate boundaries & inspector

Bus levels and trims are **initial linear estimates** computed assuming unity pass-through for unsimulated active inserts, initial fader positions, and excluded sends (both post-fader FX sends and pre-fader sends).

Phase 3's **Signal Flow** tab provides an 11-column **Table** (`Node`, `Cut`, `Governs`, `In (Pk / RMS)`, dynamic `Pre-Gain / Trim` header, `To Inserts`, `Fader`, `Out (Pk / RMS)`, `Net Δ (dB)`, `Outlier`, `Feeders / Notes`) with collapsible `TIER 0 · AUDIO TRACKS` rows, an inline `Rebalance: [P100 | P95 | P90]` override toggle, and interactive **`Outlier`** checkboxes on both audio tracks and eligible non-locked `TIER 1`/`TIER 2` buses (with right-click Reset to Auto), paired with an auto-routed **Graph** view featuring an interactive **`Topological Cuts:`** legend strip (hover or click any cut pill to highlight every member node across tiers), per-node cut pills, a high-contrast yellow active/selected node highlight, debounced `400 ms` math-explanation hover popovers across all node roles, and path-equation tracing. Whenever **Post-Fader Headroom Shift** adjusts a cut, TIER 0 / `AUDIO TRACKS` subtitles, Cut Legend chips, Bus Notes, the status pill popover, and Table/Graph hover popovers disclose both the upstream post-fader headroom shift (or rail-limited reason) and the exact downstream bus Slot A / Slot 1 / Pre-Gain incoming-shift compensation. The status pill and popover (`● Dry Balance Verified · K Cuts · 0.00 dB ⓘ`, `Ride Room Reduced`, `True Peak Unverified`, or `Dry Output Limit Exceeded`) report per-cut shifts, **Taper Health** metrics over eligible logical units (`Med`, `Mean |f|`, `% in -6.0..+T_bulk dB`, plus active outlier count), pre-fader send caveats, unsimulated active insert counts, and the explicit linear dry-output scope note, alongside manual per-bus fader overrides (`Reset Overrides` or per-row reset). The annotated graph is also exported under `daw_signal_flow` in JSON reports.

### 9.4 Non-Destructive Strip Silence (Pro Tools, Cubase / Nuendo, Logic Pro, REAPER, Fender Studio Pro, Ardour & DAWproject)

Shared across Pro Tools (`protools_strip_*`), Cubase / Nuendo (`cubase_strip_*`), Logic Pro (`logic_strip_*`), REAPER (`reaper_strip_*`), Fender Studio Pro (`studiopro_strip_*`), Ardour (`ardour_strip_*`), and DAWproject (`dawproject_strip_*`):

| Parameter | Default | Range / Choices | Role |
|---|---|---|---|
| `scope` | `group_opt_in` | `off`, `group_opt_in`, `all_tracks` | Which tracks participate automatically |
| `threshold_db` | `-60.0 dBFS` | `-96.0` to `-6.0` | 1 ms peak-envelope silence threshold |
| `min_duration_ms` | `1500 ms` | `10–10000` | Minimum silent gap duration required before stripping |
| `start_pad_ms` | `25 ms` | `0–2000` | Pre-roll kept ahead of each non-silent region |
| `end_pad_ms` | `100 ms` | `0–5000` | Tail pad kept after each non-silent region |
| `micro_fade_ms` | `3.0 ms` | `0.0–50.0` | Linear fade-in / fade-out applied at subclip boundaries |
| `detection_ref` | `raw` | `raw`, `post_gain` | Analyze pre-gain or post-gain audio |
| `all_silent_policy` | `keep_whole_warn` | `keep_whole_warn`, `skip_empty` | Safety fallback when an entire track falls below threshold |

- **Group opt-in:** Under `group_opt_in`, only groups checked in `Preferences › Global › Groups › Strip Silence` (built-in `Kick`, `Snare`, `Toms`, `VOX`, `BGs`, `FX`; newly added groups default on) are stripped while sustained/ambient groups stay whole.
- **Phase 3 live preview & overrides:** The setup table `Strip` column displays status (`Auto (On) · N`, `Auto (Off)`, `Force On · N`, `Force Off`, `Custom (...) · N`, or `⚠ All below thr`) with per-track overrides (`Follow Group`, `Force On`, `Force Off`, `Custom Parameters`). Entering Phase 3 expands the Waveform preview once per session when any track has Strip Silence active, providing live parameter sliders, real-time overlays, a 3-way `Stripped gaps` transport toggle (`Play`, `Stop`, or `Skip`, default `Skip`), `Apply to <Group> Group` (skipping `Force Off` tracks), session-local `Save as Session Default`, and an amber all-silent recovery banner (`Lower Threshold (-6 dB)` / `Force Off`).
- **Non-destructive output:** Pro Tools exports emit the full whole-file parent clip alongside channel-linked child subclips with uniform Clip Gain and micro-fades; Cubase / Nuendo exports emit non-destructive audio event subclips with uniform Event Volume Clip Gain and linear Fade In / Fade Out referencing a single deduplicated WAV in `Audio/`; Logic Pro exports emit non-destructive subclip regions with Region Gain and boundary fades; REAPER exports emit non-destructive `<ITEM>` subclips with `POSITION`, `LENGTH`, `SOFFS`, uniform Item Gain (`VOLPAN`), and `FADEIN`/`FADEOUT` referencing a single staged WAV in `Media/`; Fender Studio Pro exports emit non-destructive `AudioEvent` subclips with `volumeCurve` Clip Gain and Fade In / Fade Out referencing a single deduplicated `<AudioClip>` in `Media/`; Ardour exports emit non-destructive `<Region>` subclips with exact superclock boundaries, uniform Region Gain, and `<FadeIn>`/`<FadeOut>` envelopes referencing the staged WAV in `interchange/`; DAWproject exports emit cross-DAW 2-level nested `<Clips><Clip>` subclips referencing one embedded WAV per track. Clip edges can always be dragged back out in the DAW.

### 9.5 DAWproject (Mix Templates & Blank Project Mode)

Configured via `dawproject_templates` (`Name`, `.dawproject` `Template Path`, and `Fader Ceiling (dB)`, default `+6.0 dB`) plus the built-in **Blank DAWproject** target (`dawproject_enable_blank_project`, `"Enable Blank Project Choice"`, default `true`), which requires no template and synthesizes a DAWproject 1.0 archive with top-level Submix Folder tracks routed to `Master` from active SessionPrep groups (plus an `"Ungrouped"` fallback when mixed ungrouped tracks exist, or `"Tracks"` when no groups are assigned). In `Slot 1 VST3 Trim (cross-DAW)` mode, `Auto (Template / TrackControl)` automatically synthesizes calibrated `DMG Audio TrackControl` `.vstpreset` blobs on Blank DAWproject and donorless templates.

#### Track Gain Method & VST3 Slot 1 trim (`dawproject_track_gain_method`, `dawproject_trim_plugin`)

Session Gain Staging (`Preserve Mix` / `Unity` / `Off`) controls fader offsets and bypass; `dawproject_track_gain_method` selects how pre-insert `+g` track gain is applied:

| Method | Track Pre-Insert Gain | Track Fader (`Preserve Mix` / `Unity` / `Off`) | Ceiling / Notes |
|---|---|---|---|
| `trim` *(default)* | Slot 1 VST3 Trim (`+g`, auto-inserted on audio tracks) | Inverse (`-g`) / `0.0 dB` / `0.0 dB` | Capped to VST3 trim ceiling (e.g., `+18.0 dB` TrackControl, `+24.0 dB` Protility); zero audio-track plugins in `Off` |
| `clip_gain` | DAWproject clip-gain lane (`+g`, zero audio-track plugins) | Inverse (`-g`) / `0.0 dB` / `0.0 dB` | Capped at `-144.0` to `+24.0 dB`; for hosts like Bitwig Studio (emits an audit notice on Cubase/Nuendo templates) |

| Parameter | Default | Choices | Description |
|---|---|---|---|
| `dawproject_track_gain_method` | `trim` | `trim`, `clip_gain` | Per-DAW pre-insert track gain mechanism (`Pre-Insert Trim (VST3 · Cross-DAW)` vs. `Clip Gain (Native · Bitwig / Spec)`) |
| `dawproject_trim_plugin` | `auto` | `auto`, `trackcontrol`, `protility` | **Pre-Insert Trim** VST3 plugin (`Auto (Template / TrackControl)`, DMG Audio TrackControl `-200.0` to `+18.0 dB`, Process.Audio Protility `-60.0` to `+24.0 dB`; VST2 excluded). `auto` keeps existing supported Slot 1 trims, prefers template donors, and falls back to calibrated TrackControl synthesis; explicit choices patch matching trims, replace other supported Slot 1 trims, and clone or synthesize `.vstpreset` blobs |
| `dawproject_apply_trim_gain` *(CLI/config only)* | `true` | bool | Write calibrated `.vstpreset` gain values (always enabled in GUI; configurable via CLI/config) |
| `dawproject_remove_unused_buses` | `true` | bool | **Clean Up Unused Template Tracks:** Prunes empty folders, cascading orphaned submix buses with zero surviving feeders, and unused VCAs while preserving FX returns and active parallel buses |
| `dawproject_apply_track_colors` | `true` | bool | **Apply Track Colors from SessionPrep Groups:** Writes SessionPrep group `#rrggbb` colors onto created tracks, channels, clips, and Blank Project submix folders |

#### Template audit, schema normalization & cleanup

- **Offline audit:** Writes atomically from an existing `.dawproject` template without modifying it, normalizes `<Channel>`, `<Send>`, and built-in device child sequences into DAWproject 1.0 schema order, and excludes Cubase's empty top-level `Input/Output` folder from assignable folders. Audits archive/XML integrity, Master channels, sample-rate mismatches, external asset references, VST3 Trim donors, Cubase/Nuendo Clip Gain caveats, and `>2ch` tracks — surfacing `● Template ready`, non-blocking `▲ Template audit (N)`, or blocking `▲ Template not ready`.
- **Track naming & pruning:** Preserves dotted track names (stripping only known audio extensions), deduplicates against pre-existing template tracks, sets `metadata.xml` `<Title>` from the project name when absent, prunes empty template folders (and optionally unused busses) while keeping pre-populated folders and standalone submix/master channels, and logs every action.

### 9.6 REAPER Offline `.rpp` Projects (Mix Templates & Blank Project Mode)

Configured via `reaper_templates` (name, `.rpp` template path, and `fader_ceiling_db`, default `+12.0 dB`) plus the built-in **Blank REAPER Project** target (`reaper_enable_blank_project`, default `true`), which requires no template and automatically creates top-level `ISBUS` folder tracks from active SessionPrep groups (applying group `PEAKCOL` colors and omitting empty groups).

#### Track Gain Method & Slot 1 JSFX / VST3 trim (`reaper_track_gain_method`, `reaper_trim_plugin`)

REAPER host limits: Item Gain `-144.0` to `+24.0 dB`, Track/Bus Fader `-144.0` to per-template `fader_ceiling_db` (default `+12.0 dB`). Session Gain Staging (`Preserve Mix` / `Unity` / `Off`) governs fader offsets and bypass:

| Method | Track Pre-Insert Gain | Track Fader (`Preserve Mix` / `Unity` / `Off`) | Notes |
|---|---|---|---|
| `clip_gain` *(default)* | Native Item Gain (`<ITEM>` `VOLPAN`, `+g`) | Inverse (`-g`) / `0.0 dB` / `0.0 dB` | Zero plugins on audio tracks |
| `trim` | Slot 1 Trim (`+g`, JSFX or template VST3, auto-inserted) | Inverse (`-g`) / `0.0 dB` / `0.0 dB` | Zero audio-track plugins in `Off` |

| Parameter | Default | Choices | Description |
|---|---|---|---|
| `reaper_enable_blank_project` | `true` | bool | Expose built-in `Blank REAPER Project` target with auto-created SessionPrep group folders |
| `reaper_track_gain_method` | `clip_gain` | `clip_gain`, `trim` | Per-DAW pre-insert track gain mechanism (`Item Gain (Native)` vs. `Pre-Insert Trim (JSFX / VST3)`) |
| `reaper_trim_plugin` | `jsfx_volume` | `jsfx_volume`, `auto`, `trackcontrol`, `protility` | Slot 1 Trim plugin for buses (and audio tracks when `reaper_track_gain_method = "trim"`). Built-in JSFX `utility/volume` (`-150.0` to `+24.0 dB`, ceiling set to `150.0 dB`, exact `2^(s/6)` pre-compensation) works in every REAPER install; `auto` keeps existing supported trims, prefers template VST3 donors, and falls back to JSFX; explicit `trackcontrol`/`protility` clones template donors or synthesizes calibrated REAPER VST3 chunks donor-free |
| `reaper_apply_trim_gain` *(CLI/config only)* | `true` | bool | Write calibrated gain into Pre-Insert Trim (always enabled in GUI; configurable via CLI/config) |
| `reaper_remove_empty_folders` | `true` | bool | Prune unassigned template folder subtrees, orphaned receive-only buses, dead leaf/cascading VCA control tracks, and orphaned `GROUP_NAME` entries while preserving balanced `ISBUS` nesting and remapped `AUXRECV` indices |
| `reaper_apply_track_colors` | `true` | bool | Write SessionPrep group colors onto created tracks and Blank Project folders via `PEAKCOL` (`0x01BBGGRR`) |
| `reaper_link_template_vcas` | `true` | bool | **Link Tracks to Template VCAs:** Link newly inserted audio tracks to their assigned folder's unlinked template leaf VCA master via REAPER Track Groups (automatically skipping any VCA already controlling the folder bus or a downstream bus) |

#### Media staging, lossless `.rpp` editing & template audit

- **Portable `<ProjectDir>/Media/` staging & atomic folder publish:** Stages resolved source and unity-gain repaired WAVs into `<ProjectDir>/Media/` inside a sibling staging directory (verifying file size) and writes `<ProjectName>.rpp` referencing relative `FILE "Media/<filename>.wav"` paths with `RECORD_PATH "Media" ""`, then publishes the entire `<ProjectDir>/` folder atomically with rollback safety (removing stale files on interactive overwrite and refusing existing folders in Batch Mode).
- **Lossless template preservation & native 64-group VCA linking:** Parses and serializes `.rpp` templates without altering unknown chunks, plugin states, tempo/markers, or automation envelopes; balances `ISBUS` folder trees; remaps `AUXRECV` track indices; filters MIDI-only and sidechain (ch 3/4+) receives; structurally pairs each active template folder with its leaf VCA control track (without relying on track names) across all 64 REAPER Track Groups (`GROUP_FLAGS` `0..31` and `GROUP_FLAGS_HIGH` `32..63`, plus `GROUP_NAME`), wiring VCA/Mute/Solo Lead & Follow onto newly placed audio tracks while preserving upstream section/master VCA cascades and avoiding double attenuation when a folder already follows a VCA directly; propagates multi-tier cascading VCA lead fader offsets and mutes into Signal Flow; and never patches offline, bypassed, or non-clean Slot 1 plugins in-place.
- **Offline audit:** Checks `.rpp` syntax and balanced `ISBUS` hierarchy, sample-rate mismatches against assigned tracks, and missing explicit VST3 donors (honoring declared project `PANLAW` automatically) — surfacing `● Template ready`, `● Blank project ready`, non-blocking `▲ Template audit (N)`, or blocking `▲ Template not ready`.

### 9.7 Logic Pro Offline `.logicx` Projects (Mix Templates & Blank Project Mode)

Configured via `logic_templates` (name, `.logicx` template bundle path, and `fader_ceiling_db`, default `+6.0 dB`) plus the built-in **Blank Logic Pro Project** target (`logic_enable_blank_project`, default `true`), which requires no user template and automatically creates Summing Track Stacks from active SessionPrep groups using SessionPrep's bundled blank `.logicx` seed. Saves directly as `<project_dir>/<ProjectName>.logicx` with audio staged inside `<ProjectName>.logicx/Media/Audio Files/`.

#### Track Gain Method & built-in Apple `Utility → Gain` (`logic_track_gain_method`)

Logic Pro host limits: Native Region Gain `-30` to `+30 dB` (integer 1 dB steps), Track/Bus Fader `-96.0` to per-template `fader_ceiling_db` (default `+6.0 dB`), built-in Apple `Utility → Gain` `-96.0` to `+24.0 dB` (continuous float, Mono & Stereo). Session Gain Staging (`Preserve Mix` / `Unity` / `Off`) governs fader offsets and bypass:

| Method | Track Pre-Insert Gain | Track Fader (`Preserve Mix` / `Unity` / `Off`) | Notes |
|---|---|---|---|
| `clip_gain` *(default)* | Native Region Gain (rounded integer dB) | Exact inverse (`-int_gain`) / `0.0 dB` / `0.0 dB` | Zero plugins on audio tracks; `0.00 dB` mix balance drift |
| `trim` | Slot 1 Apple `Utility → Gain` (`+g`, float, auto-inserted) | Inverse (`-g`) / `0.0 dB` / `0.0 dB` | Continuous float track calibration; zero audio-track plugins in `Off` |

| Parameter | Default | Choices | Description |
|---|---|---|---|
| `logic_enable_blank_project` | `true` | bool | Expose built-in `Blank Logic Pro Project` target with auto-created Summing Track Stacks from SessionPrep groups |
| `logic_track_gain_method` | `clip_gain` | `clip_gain`, `trim` | Per-DAW pre-insert track gain mechanism (`Region Gain (Native · 1 dB Steps)` vs. `Pre-Insert Trim (Utility → Gain)`) |
| `logic_apply_trim_gain` *(CLI/config only)* | `true` | bool | Write calibrated gain into Slot 1 `Utility → Gain` on Summing Stacks / Auxes and tracks (always enabled in GUI; configurable via CLI/config) |
| `logic_stage_bus_faders` | `true` | bool | **Stage Mix Buses (Signal Flow):** Compute and apply Signal Flow staging to active Summing Stacks and Aux buses (respecting `+6.0 dB` ceiling) |
| `logic_pan_law_db` *(CLI/config fallback)* | `-3.0` | `-6.0` to `0.0` | Fallback Signal Flow mono-to-stereo pan law when a template's binary Pan Law cannot be decoded (otherwise SessionPrep automatically honors the project's declared Pan Law, including compensated modes) |
| `logic_hide_unused_stacks` | `true` | bool | **Clean Up Unused Template Tracks:** Hide and power off unassigned template Track Stacks, extra empty placeholders, and unused arrange Auxes while preserving mixer-only routing |
| `logic_apply_track_colors` | `true` | bool | Map SessionPrep group colors to Logic Pro's calibrated 96-swatch track and region palette |

#### Media staging, placeholder reuse, Strip Silence & template audit

- **Automatic sample-rate matching, `Media/Audio Files/` staging & polyphase SRC:** When creating from Blank Project Mode or a Mix Template with zero pre-existing audio regions, SessionPrep automatically sets the exported `.logicx` project's sample rate (`44.1 / 48 / 88.2 / 96 / 176.4 / 192 kHz`, highest rate wins ties) to match the session's dominant track sample rate so single-rate sessions copy WAVs bit-identically with zero resampling. Mixed-rate outlier tracks and templates containing pre-existing audio regions are polyphase-resampled into `<ProjectName>.logicx/Media/Audio Files/`. Writes atomically via same-filesystem staging and preserves existing projects in Batch Mode.
- **Placeholder reuse & unused stack cleanup:** In populated template Summing Stacks, clean empty placeholder audio tracks (zero regions, automation, inserts, and sends) are automatically reused for Track #1; additional tracks are appended as stack members (`member=True`). Unused template Track Stacks and their placeholders are hidden and powered off when `logic_hide_unused_stacks` is enabled.
- **Non-destructive Strip Silence (`logic_strip_*`):** Slices quiet gaps into non-destructive Logic Pro audio regions with draggable handles, boundary Fade In / Fade Out (`ms`), and uniform Region Gain.
- **Offline audit:** Validates `.logicx` bundle structure, Logic Pro format compatibility (`12.3.1+` / `13.0+`), binary `ProjectData` integrity, active alternative, declared project Pan Law, and mixed/locked sample-rate resampling notices — surfacing `● Template ready`, `● Blank project ready`, non-blocking `▲ Template audit (N)`, or blocking `▲ Template not ready`.

### 9.8 Fender Studio Pro Offline `.song` Projects (Mix Templates & Blank Project Mode)

Configured via `studiopro_templates` (name, `.song` template path, and `fader_ceiling_db`, default `+10.0 dB`) plus the built-in zero-donor **Blank Fender Studio Pro Project** target (`studiopro_enable_blank_project`, default `true`), which synthesizes a complete Fender Studio Pro 8 `.song` archive from scratch with Bus Folders auto-created from active SessionPrep groups. Saves to `<project_dir>/<ProjectName>/<ProjectName>.song` with staged WAVs in `<ProjectName>/Media/`.

#### Track Gain Method & built-in pre-insert trim (`studiopro_track_gain_method`, `studiopro_trim_plugin`)

Fender Studio Pro host limits: Native Clip Gain (`AudioEvent` `volumeCurve`) `-96.0` to `+24.0 dB` (continuous float), Track/Bus Fader `-144.0` to per-template `fader_ceiling_db` (up to `+10.0 dB`), built-in Channel Input Trim (`InputFX`) and stock PreSonus `Mixtool` `-24.0` to `+24.0 dB`, fixed `-3.0 dB` stereo pan law. Session Gain Staging (`Preserve Mix` / `Unity` / `Off`) governs fader offsets and bypass:

| Method | Track Pre-Insert Gain | Track Fader (`Preserve Mix` / `Unity` / `Off`) | Notes |
|---|---|---|---|
| `clip_gain` *(default)* | Native Clip Gain (`volumeCurve`, float) | Exact inverse (`-g`) / `0.0 dB` / `0.0 dB` | Zero plugins on audio tracks |
| `trim` | Channel Input Trim (`InputFX`) or Slot 1 `Mixtool` (`+g`) | Inverse (`-g`) / `0.0 dB` / `0.0 dB` | Pre-insert trim auto-applied on audio tracks unless Session Gain Staging is `Off` |

| Parameter | Default | Choices | Description |
|---|---|---|---|
| `studiopro_enable_blank_project` | `true` | bool | Expose built-in zero-donor `Blank Fender Studio Pro Project` target with auto-created Bus Folders from SessionPrep groups |
| `studiopro_track_gain_method` | `clip_gain` | `clip_gain`, `trim` | Per-DAW pre-insert track gain mechanism (`Clip Gain (Native)` vs. `Pre-Insert Trim (Input Trim / Mixtool)`) |
| `studiopro_trim_plugin` | `input_fx` | `input_fx`, `mixtool` | Built-in pre-insert trim mechanism for staged buses (and audio tracks when `studiopro_track_gain_method = "trim"`): native Console Channel Input Trim (`InputFX/@gain`, zero insert slots consumed and never blocked by Slot 1 plugins) or stock PreSonus `Mixtool` in Slot 1 (`FX01`) |
| `studiopro_apply_trim_gain` *(CLI/config only)* | `true` | bool | Write calibrated Signal Flow trim gain into bus and track pre-insert trim (always enabled in GUI; configurable via CLI/config) |
| `studiopro_stage_bus_faders` | `true` | bool | Compute and apply Signal Flow gain staging across Bus Folders, Group buses, and VCA chains in the main summing tree (fixed `-3.0 dB` pan law, up to `+10.0 dB` fader ceiling; FX sends are excluded from linear main summing) |
| `studiopro_auto_route_folders` | `true` | bool | Route added audio tracks to their assigned Bus Folder (or nearest enclosing Bus Folder for nested plain subfolders) |
| `studiopro_remove_empty_folders` | `true` | bool | **Clean Up Unused Template Tracks:** Prunes unassigned template Folder Tracks, linked Bus Channels, cascading orphaned downstream Group buses with zero surviving feeders, and orphaned VCA masters while preserving FX returns and active parallel buses |
| `studiopro_apply_track_colors` | `true` | bool | Write SessionPrep group RGB colors (converted to Studio Pro `AABBGGRR`) onto created tracks and Blank Project Bus Folders |
| `studiopro_link_template_vcas` | `true` | bool | **Link Tracks to Template VCAs:** Link newly inserted audio tracks to their assigned folder's unlinked template leaf VCA channel (automatically skipping any VCA already controlling the folder bus or a downstream bus) |

#### Media staging, Strip Silence, view reset & template audit

- **Automatic sample-rate / bit-depth matching, `Media/` staging & polyphase SRC:** In Blank Project Mode or on clean Mix Templates containing zero pre-existing audio events, SessionPrep automatically sets the song's sample rate (`44.1 / 48 / 88.2 / 96 / 176.4 / 192 kHz`) and bit depth (`16 / 24 / 32 / 64`) to match incoming stems so standard PCM/float WAVs copy bit-identically into `<ProjectName>/Media/` with zero resampling. Mixed-rate outliers and populated templates preserve the template sample rate and polyphase-resample mismatched tracks via SessionPrep's shared Kaiser resampler. Audio tracks are written with `No Input`, unstretched `tempoFollow="0"`, `timeFormat="0"` clip lengths, and final `documentPath` anchoring.
- **Non-destructive Strip Silence (`studiopro_strip_*`):** Slices quiet stretches into non-destructive `AudioEvent` subclips sharing one deduplicated `<AudioClip>` in `Song/mediapool.xml`, complete with `volumeCurve` clip gain and boundary Fade In / Fade Out (`ms`).
- **Clean Arrange view & atomic commit:** Resets `Workspace/perspective.xml`, `Song/editor.xml`, and `Devices/transportdevice.xml` so exported songs open in Arrange view at Track #1 / Bar 1 with Console closed. Stages everything into a sibling temp directory, verifies ZIP archive integrity, and publishes atomically (preserving existing projects in Batch Mode).
- **Offline audit:** Validates `.song` ZIP integrity, `Main` output channel, assignable folders/buses, sample-rate mismatches, `>2 ch` tracks, and Slot 1 insert conflicts when `Mixtool` mode is selected — surfacing `● Template ready`, `● Blank project ready`, non-blocking `▲ Template audit (N)`, or blocking `▲ Template not ready`.

### 9.9 Cubase / Nuendo Offline `.cpr` Projects (Mix Templates & Blank Project Mode)

Configured via `cubase_templates` (name, Cubase / Nuendo 12+ `.cpr` template path, and `fader_ceiling_db`, default `+6.0 dB`, range `0.0` to `+12.0 dB`) plus the built-in zero-donor **Blank Cubase / Nuendo Project** target (`cubase_enable_blank_project`, default `true`), which synthesizes a complete 64-bit `.cpr` project from scratch with linked Folder + Group Channel pairs auto-created from active SessionPrep groups. Saves to `<project_dir>/<ProjectName>/<ProjectName>.cpr` with staged WAVs in `<ProjectName>/Audio/`.

#### Track Gain Method & built-in Channel Strip Pre-Gain (`cubase_track_gain_method`)

Cubase / Nuendo host limits: Native Event Volume Clip Gain `-96.0` to `+24.0 dB` (continuous float), Track/Bus Fader `-144.0` to per-template `fader_ceiling_db` (up to `+12.0 dB`, `+6.0 dB` default), built-in Channel Strip Pre-Gain `-48.0` to `+48.0 dB` (pre-Slot 1, zero insert slots consumed), and automatic project Pan Law (`-6.0` / `-3.0` Equal Power / `0.0 dB`). Session Gain Staging (`Preserve Mix` / `Unity` / `Off`) governs fader offsets and bypass:

| Method | Track Pre-Insert Gain | Track Fader (`Preserve Mix` / `Unity` / `Off`) | Notes |
|---|---|---|---|
| `clip_gain` *(default)* | Native Event Volume Clip Gain (`+g`, float) | Exact inverse (`-g`) / `0.0 dB` / `0.0 dB` | Zero plugins on audio tracks |
| `trim` | Built-in Channel Strip Pre-Gain (`+g`, pre-Slot 1) | Inverse (`-g`) / `0.0 dB` / `0.0 dB` | Uses native Pre-Gain (`±48.0 dB`) without occupying Insert Slot 1 |

| Parameter | Default | Choices | Description |
|---|---|---|---|
| `cubase_enable_blank_project` | `true` | bool | Expose built-in zero-donor `Blank Cubase / Nuendo Project` target with auto-created linked Folder + Group Channel pairs from SessionPrep groups |
| `cubase_track_gain_method` | `clip_gain` | `clip_gain`, `trim` | Per-DAW pre-insert track gain mechanism (`Clip Gain (Native)` vs. `Pre-Insert Trim (Channel Strip)`) |
| `cubase_apply_trim_gain` *(CLI/config only)* | `true` | bool | Write calibrated Signal Flow gain into Channel Strip Pre-Gain on active Group Channels and tracks (always enabled in GUI; configurable via CLI/config) |
| `cubase_stage_bus_faders` | `true` | bool | Compute and apply Signal Flow gain staging across active Group Channels and VCA / MixConsole Link Group chains using the project's declared Pan Law and Channel Strip Pre-Gain + inverse bus faders (FX sends and parallel Direct Routing destinations are excluded from linear main summing) |
| `cubase_auto_route_folders` | `true` | bool | Automatically route added audio tracks to their assigned folder's linked Group Channel (or nearest enclosing linked Group Channel for nested plain subfolders) |
| `cubase_remove_empty_folders` | `true` | bool | Prune unassigned template Folder Tracks, their linked Group Channels, cascading downstream Group buses left with zero surviving feeders, and unused VCA faders on export while preserving FX return folders and active routing |
| `cubase_apply_track_colors` | `true` | bool | Map SessionPrep group RGB colors to the nearest `UColorSet` palette slot in Mix Template mode, or write exact RGB `UColorSet` entries in Blank Project mode |
| `cubase_link_template_vcas` | `true` | bool | **Link Tracks to Template VCAs:** Link newly inserted audio tracks to their assigned folder's unlinked template leaf VCA fader (automatically skipping any VCA already controlling the folder's Group Channel or a downstream bus) |

#### Media staging, routing, Strip Silence, view reset & template audit

- **Automatic sample-rate / bit-depth matching, `Audio/` staging & polyphase SRC:** In Blank Project Mode or on clean integer WAVE Mix Templates containing zero pre-existing audio events, SessionPrep automatically sets the project sample rate (`44.1 / 48 / 88.2 / 96 / 176.4 / 192 / 352.8 / 384 kHz`) and integer bit depth (`16 / 24 / 32`) to match incoming stems so standard WAVs copy bit-identically into `<ProjectName>/Audio/` with zero resampling. Existing `32-bit float` / `64-bit float` templates are preserved untouched. Mixed-rate outliers and templates containing existing audio preserve the template sample rate, copy existing template `Audio/` files, and polyphase-resample mismatched tracks via SessionPrep's shared Kaiser resampler (keeping floating-point sources in 32-bit `FLOAT` so `> 0 dBFS` overs never clip).
- **Linked Folder + Group routing, Signal Flow & orphan pruning (`cubase_remove_empty_folders`):** Resolves Cubase linked Folder + Group Channel pairs (including differently named linked groups, sole direct-child Group Channels, and nested plain subfolders inheriting their enclosing linked Group Channel), standalone Group Channels, and flat templates (`Top Level (No Folder)`). Signal Flow honors VCA / MixConsole Link Group chains, primary-output Direct Routing fallbacks, and the project's declared Pan Law; because Channel Strip Pre-Gain sits ahead of Insert Slot 1, existing Slot 1 VST3 plugins on buses never block bus staging. In Mix Template mode, `cubase_remove_empty_folders` (enabled by default) prunes unassigned template folders, their linked Group Channels, cascading downstream Group buses with zero surviving feeders, and unused VCAs (plus orphaned MixConsole Link Groups and layout entries) while preserving FX return folders and any bus targeted by active outputs, sends, or Direct Routing; uncheck it to preserve unused template routing untouched.
- **Non-destructive Strip Silence (`cubase_strip_*`):** Splits quiet gaps into non-destructive audio event subclips sharing one deduplicated WAV pool clip in `Audio/`, with uniform Event Volume Clip Gain and editable linear Fade In / Fade Out (`ms`).
- **Clean Project Window view & atomic commit:** Resets Project Window scroll and zoom to Track #1 / Bar 1 (best-effort on templates containing `WindowLayouts`) with tracks deselected, validates container framing and full session parseability, and publishes `<ProjectName>/` atomically with rollback safety and Batch Mode non-overwrite protection.
- **Offline audit:** Rejects legacy pre-Cubase 12 32-bit RIFF `.cpr` files, corrupt containers, and templates without an output bus; surfaces non-blocking warnings for sample-rate mismatches, `>2 ch` tracks/buses, active Direct Routing Summing Mode, folder naming issues (`/` or duplicate paths), and flat templates without folders/groups.

### 9.10 Ardour 7 / 8 / 9 Offline `.ardour` / `.template` Projects (Mix Templates & Blank Project Mode)

Configured via `ardour_templates` (name, Ardour 7 / 8 / 9 `.ardour` session or `.template` session template path, and `fader_ceiling_db`, default `+6.0 dB`, range `0.0` to `+12.0 dB`) plus the built-in zero-donor **Blank Ardour Project** target (`ardour_enable_blank_project`, default `true`), which synthesizes a valid Ardour 7/8/9 XML session from scratch with `AudioBus + RouteGroup` pairs auto-created from active SessionPrep groups. Saves to `<project_dir>/<ProjectName>/<ProjectName>.ardour` with staged WAVs in `<ProjectName>/interchange/<ProjectName>/audiofiles/`.

#### Track Gain Method & built-in Input Trim (`ardour_track_gain_method`)

Ardour host limits: Native Region Gain `-96.0` to `+24.0 dB` (continuous float), Track/Bus Fader `-144.0` to per-template `fader_ceiling_db` (up to `+12.0 dB`, `+6.0 dB` default), built-in pre-Slot 1 Input Trim `-20.0` to `+20.0 dB` (zero third-party plugins, never blocked by Slot 1 LV2/VST3/AU/CLAP inserts), and Ardour's fixed `-3.0 dB` equal-power pan law. Session Gain Staging (`Preserve Mix` / `Unity` / `Off`) governs fader offsets and bypass:

| Method | Track Pre-Insert Gain | Track Fader (`Preserve Mix` / `Unity` / `Off`) | Notes |
|---|---|---|---|
| `clip_gain` *(default)* | Native Region Gain (`+g`, float) | Exact inverse (`-g`) / `0.0 dB` / `0.0 dB` | Zero plugins on audio tracks |
| `trim` | Built-in Input Trim (`+g`, pre-Slot 1) | Inverse (`-g`) / `0.0 dB` / `0.0 dB` | Uses Ardour's built-in Input Trim (`±20.0 dB`) ahead of Slot 1 inserts |

| Parameter | Default | Choices | Description |
|---|---|---|---|
| `ardour_enable_blank_project` | `true` | bool | Expose built-in zero-donor `Blank Ardour Project` target with auto-created `AudioBus` + `RouteGroup` pairs from SessionPrep groups |
| `ardour_track_gain_method` | `clip_gain` | `clip_gain`, `trim` | Per-DAW pre-insert track gain mechanism (`Region Gain (Native)` vs. `Pre-Insert Trim (Built-in)`) |
| `ardour_apply_trim_gain` *(CLI/config only)* | `true` | bool | Write calibrated Signal Flow gain into built-in Input Trim on active AudioBuses and tracks (always enabled in GUI; configurable via CLI/config) |
| `ardour_stage_bus_faders` | `true` | bool | Compute and apply Signal Flow gain staging across active `AudioBus` chains and cascading VCAs using Ardour's `-3.0 dB` pan law (`Mono to Stereo`, `Equal Power Stereo`, `Stereo Balance`) and built-in Input Trim + inverse bus faders |
| `ardour_auto_route_folders` | `true` | bool | Automatically route added audio tracks to their assigned `RouteGroup`'s subgroup `AudioBus` or directly assigned `AudioBus` |
| `ardour_remove_empty_folders` | `true` | bool | Prune unassigned template `AudioBus`es, empty `RouteGroup`s, and unused VCAs on export while preserving FX return buses, existing track/MIDI feeders, and active routing |
| `ardour_apply_track_colors` | `true` | bool | Write SessionPrep group RGB colors onto created audio tracks and Blank Project `AudioBus` / `RouteGroup` pairs |
| `ardour_link_template_vcas` | `true` | bool | **Link Tracks to Template VCAs:** Link newly inserted audio tracks to their assigned group's unlinked template leaf VCA master (automatically skipping any VCA already controlling the subgroup bus or a downstream bus; clears unslaved `RouteGroup` master references when disabled) |

#### Media staging, routing, Strip Silence & template audit

- **Automatic sample-rate / bit-depth matching, `interchange/` staging & polyphase SRC:** In Blank Project Mode or on clean Mix Templates containing zero pre-existing audio regions, SessionPrep automatically sets the session sample rate (`44.1 / 48 / 88.2 / 96 / 176.4 / 192 kHz`) and native audio format (`16-bit`, `24-bit`, or `32-bit float`) to match incoming stems so standard WAVs copy bit-identically into `<ProjectName>/interchange/<ProjectName>/audiofiles/` with zero resampling. Mixed-rate outliers and templates containing existing audio preserve the template sample rate, copy template `interchange/` and `plugins/` sidecars, and polyphase-resample mismatched tracks via SessionPrep's shared Kaiser resampler (keeping floating-point sources in 32-bit `FLOAT`).
- **RouteGroup / AudioBus routing, cascading VCAs & orphan pruning (`ardour_remove_empty_folders`):** Resolves `RouteGroup`s (with or without linked `subgroup-bus`), primary `AudioBus`es, cascading VCA chains (preventing double VCA attenuation when a bus chain already shares a VCA with its `RouteGroup` and syncing VCA `val-ctrl` snapshots on patched bus faders), and flat templates (`Top Level (Master)`). In Mix Template mode, `ardour_remove_empty_folders` (enabled by default) prunes unassigned buses, empty `RouteGroup`s, and unused VCAs while preserving FX return buses and active routing.
- **Non-destructive Strip Silence (`ardour_strip_*`):** Slices quiet gaps into non-destructive `<Region>` subclips sharing the staged source WAV in `interchange/`, complete with exact superclock boundaries, uniform Region Gain, and `<FadeIn>` / `<FadeOut>` automation envelopes.
- **Offline audit:** Supports Ardour 7, 8, and 9 (`version >= 7000`); cleanly rejects legacy Ardour `<= 6` (`version < 7000`), Harrison Mixbus sessions/templates, corrupt XML, and templates missing a `Master` bus (`MasterOut`). Surfaces non-blocking warnings for sample-rate resampling, `>2 ch` tracks/buses, duplicate casefolded `AudioBus` or `RouteGroup` names, flat 0-bus/0-group templates, and `.template` `plugins/` sidecars.

---

## 10. Preferences, Sessions, Workspace Folders & Logging

### 10.1 Phase 1 Track Layout & Workspace Folders

Before Phase 2 analysis runs, Phase 1 (**Track Layout**) lets you compare incoming source files and planned output tracks side by side: drop flagged silent exports, collapse dual-mono stereo bounces or one-sided silent files to mono, split stereo to mono, rejoin split L/R files, merge paired mono tracks into stereo, and reorder channels via drag-and-drop (with recursive subfolder scanning, instant peak preview, and calibrated multi-track audition). The toolbar also provides the session-level **Gain Staging: `Preserve Mix` | `Unity` | `Off`** switch (mirrored live in Phase 2 › Session Config) so you can decide per project — without editing your saved DAW presets — whether Phases 2 and 3 preserve incoming balance, start with unity `0.0 dB` faders, or bypass gain staging altogether. New unsaved folders initialize from `Default Gain Staging` in `Preferences › Config Presets › Gain Staging`.

SessionPrep leaves original source files untouched and writes working outputs into dedicated subfolders inside the session directory:

| Folder / File | Purpose |
|---|---|
| `sp_01_tracklayout/` | Routed/reorganized audio files written by Phase 1 **Apply** |
| `sp_02_prepared/` | Optional repaired and/or gain-baked WAV copies written by Phase 2 **Prepare** |
| `sp_peaks/` | Binary waveform peak caches (`SPK1`) for fast multi-track waveform display |
| `processed/` | Default output folder for CLI execute mode (`-x`) |
| `*.spsession` | Saved interactive GUI session state (reopens without re-running analysis) |
| `*.spbatch` | Saved Phase 3 Batch Processing queue |

### 10.2 Preferences & Session Overrides

- **Global Preferences** (`File → Preferences`, `Ctrl+,`): Persisted in `sessionprep.config.json` inside your OS user config directory. Organized into **Global** (HiDPI scale, multi-track mono pan law, default project directory, color palette, group presets) and **Config Presets** (`Analysis` for loudness/metering, `Gain Staging` for Pre-Fader Targets, Post-Fader Placement & Headroom, and Outlier Handling & Peak Relaxation, `Detectors`, `Corrective Processing`, and `DAW Processors`). All 7 DAW Processor pages follow an identical 4-card layout (`General & Mix Templates`, `Gain Staging & Bus Calibration`, `Routing, Cleanup & Colors`, `Strip Silence`) with shared top-row ordering, locked `Fixed` badges for DAW-architecture-fixed stages, live 5-stage **Signal Chain Preview** strips, a live **Filter settings** search box, and an on-demand detachable **Setting Help** dock (`?` or `F1`, `Esc` to close).
- **Per-session overrides:** Phase 2's **Config** tab inherits from the active preset and marks per-session overrides with blue dots; individual reset buttons or **Revert to Preset** restore preset defaults.
- **Opening & saving sessions:** Open a multitrack folder (`File → Open Folder…`, `Ctrl+O`), reload a saved `.spsession` (`Ctrl+Shift+O`), save in place (`File → Save Session`, `Ctrl+S` — prompts only when unsaved), or save under a new filename (`File → Save Session As…`, `Ctrl+Shift+S`).
- **Exporting an Unaltered Sum WAV (`File → Export Unaltered Sum…`, `Ctrl+Shift+E`):** Streams raw, unrepaired, `0.0 dB` source stems in `float64` (zero-padded from sample 0, automatic `RF64` above `3.9 GB`, failing closed on mixed sample rates or `> 2 ch` tracks) to write a stereo reference WAV (`32-bit Float WAV` recommended, `64-bit Float WAV`, or `24-bit PCM WAV`). Automatically preselects your active Phase 3 DAW/template mono pan law (including compensated laws such as Logic Pro `-3.0 dB compensated` → `0.0 dB` center unity) and lets you choose between Phase 3 assigned tracks or all session tracks. Enable **`Export unaltered reference sum on Phase 3 Create`** under `Preferences › Global › General › Reference Sum Export` (`export_reference_sum_on_create`, `reference_sum_format`, `reference_sum_pan_law`) to write `<ProjectName>_Unaltered_Sum.wav` automatically alongside every interactive Phase 3 or Batch Mode DAW project.

### 10.3 Logging

SessionPrep writes a rotating log file (`sessionprep.log`, `1 MB` max, 5 backups) in your user config directory, viewable inside the app via `Tools → Log Viewer`. Control verbosity with the `SP_LOG_LEVEL` environment variable: `DEBUG`, `INFO` (default), `WARNING`, `ERROR`, `CRITICAL`, or `NONE`.
