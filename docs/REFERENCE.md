# SessionPrep — Analysis & Processing Reference

This document is the detailed reference for every detector, analysis metric,
processing stage, GUI control, and DAW transfer option in SessionPrep.

For the technical rationale, see [TECHNICAL.md](TECHNICAL.md).
For desktop GUI quick start, see [README.md](../README.md).
For CLI flags, examples, and Python automation, see [CLI.md](CLI.md).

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
9. [DAW Transfer (Pro Tools & DAWproject)](#9-daw-transfer-pro-tools--dawproject)

---

## 1. Diagnostic Categories

The terminal output and `sessionprep.txt` are organized into four high-level
categories:

- PROBLEMS: typically require fixing before mixing.
- ATTENTION: may be intentional, but worth checking.
- INFORMATION: useful context that generally does not require client fixes and typically does not change processing decisions.
- CLEAN: explicit "No ... detected" lines when checks pass.

### What makes a detector worth having?

A detector earns its place if it meets at least one of these criteria:

- Catches something you can't easily hear
- Catches something that wastes significant time if discovered late
- Catches something the client/label needs to fix
- Changes your processing decisions

---

## 2. Detectors

### 2.1 File errors

- What it means: a file could not be read or analyzed.
- Why it matters: missing or unreadable files break prep and leave the session overview incomplete.
- Categorization:
  - PROBLEMS: any file errors were encountered.

### 2.2 Session format consistency

- What it means: whether all analyzed files share the same sample rate and bit depth.
- Why it matters: inconsistent session formats create import problems, SRC surprises, and alignment risk.
- Categorization:
  - CLEAN: `No inconsistent session formats` (all files match the most common format).
  - PROBLEMS: per-file `Format mismatches` when any file differs from the most common format (the header includes the most common/reference format summary).

### 2.3 File length consistency

- What it means: whether all analyzed files have the same timeline length (normalized to the most common sample rate).
- Why it matters: mismatched track lengths can indicate missing tails, truncated prints, or export alignment mistakes.
- Categorization:
  - CLEAN: `No inconsistent file lengths` (includes the most common length in samples and minutes:seconds).
  - INFORMATION: per-file `Length mismatches` when any file differs from the most common length (the header includes the most common/reference length summary).

### 2.4 Digital clipping

- What it means: consecutive samples reach a decoded magnitude of 0.9999 or higher on the same channel. For signed or unsigned 8-bit PCM, the positive rail is 127/128 and the negative rail is −1. Corrected audio is checked before output encoding.
- Why it matters: clipped prints are often unrecoverable and can distort downstream processing.
- Controls: `--clip_consecutive` (default `3`), `--clip_report_max_ranges` (default `10`; the report threshold is the run length: how many consecutive near-full-scale samples are required to count as clipping).
- Categorization:
  - CLEAN: `No digital clipping detected`.
  - PROBLEMS: `Digital clipping` with per-file details.

### 2.5 DC offset

- What it means: the file has a measurable DC component above `--dc_offset_warn_db`.
- Why it matters: DC can reduce headroom, bias compressors/saturators, and skew metering.
- Controls: `--dc_offset_warn_db` (default `-40.0 dBFS`)
- Categorization:
  - CLEAN: `No DC offset issues detected`.
  - ATTENTION: `DC offset` with per-file details.

### 2.6 Stereo compatibility

- What it means: one or more stereo-compatibility warnings were detected:
  - correlation below `--corr_warn` and/or
  - mono fold-down loss above `--mono_loss_warn_db`
- Why it matters: low or negative correlation indicates phase differences between channels that cause level loss or cancellation in mono playback (phone speakers, mono PA systems).
- Controls: `--corr_warn` (default `-0.3`), `--mono_loss_warn_db` (default `6.0 dB`), plus config/GUI settings `corr_windowed` (default on), `corr_window_ms` (default `250 ms`), `corr_max_regions` (default `20`).
- Windowed analysis: when enabled, per-window Pearson correlation and mono fold-down loss are computed. Contiguous windows exceeding either threshold are merged into regions with waveform overlays.
- Whole-file readings use all frames with the channel means removed over the entire track. Changing the local window or disabling localization preserves those readings. A channel with no AC signal makes correlation unavailable. A hard-panned signal still has a measurable 3.01 dB mono loss.
- Complete cancellation in mono is reported as `∞ dB` loss. The JSON export records `mono_fully_cancelled: true` and `mono_loss_db: null` for this case. Finite losses keep their numeric dB value.
- Categorization:
  - ATTENTION: localized regions with poor stereo compatibility detected.
  - INFORMATION: whole-file correlation or mono loss exceeds threshold (no localized regions).
  - CLEAN: clean tracks show as passed in per-track File detail when `show_clean_detectors` is enabled (no separate Summary clean line).

### 2.7 Dual-mono (identical L/R)

- What it means: the largest absolute difference between corresponding left and right samples in one stereo file is at or below the configured tolerance. Every frame is checked. A pair of separate mono files remains two inputs.
- Why it matters: usually a valid delivery choice and often intentional, though collapsing to mono saves track count and mixer slots.
- Controls: `--dual_mono_eps` defaults to `0.00001` of full scale. Even perfectly correlated channels can differ by more than this if one has a different gain.
- Track Layout: recommends keeping the left channel as a mono output. A completely silent file follows the Silent Files rule.
- Categorization:
  - INFORMATION: `Dual-mono (identical L/R)` with per-file details.

### 2.8 Silent files

- What it means: the file consists strictly of exact digital zeros (`peak == 0.0`) or has zero frames. Files containing low-level dither or room noise below `-70.0 dBFS` are not flagged here; they are instead held at `0.0 dB` by Peak-Capped RMS's Noise Floor hold.
- Why it matters: may be intentional (placeholder) but is often an export issue.
- Track Layout: triggers a layout recommendation (`topology_action: drop`) to omit the file from the session layout outputs.
- Categorization:
  - CLEAN: `No silent files detected`.
  - ATTENTION: `Silent files` with per-file details.

### 2.9 One-sided silence

- What it means: exactly one channel's RMS is at or below the configured level after subtracting that channel's mean. Both RMS readings use the entire file.
- Why it matters: often an export, cabling, or routing mistake; importing it as stereo can cause unexpected balance issues.
- Controls: `--one_sided_silence_db` (default `-80.0 dBFS`)
- Track Layout: triggers a layout recommendation (`topology_action: extract_channel`) to extract the active, non-silent channel into a mono output track.
- Categorization:
  - CLEAN: `No one-sided silent stereo files detected`.
  - ATTENTION: `One-sided silence` with per-file details.

### 2.10 Subsonic content

- What it means: the file has significant energy below a cutoff frequency (default `30 Hz`).
- Why it matters: subsonic rumble can eat headroom, trigger compressors/limiters, and cause translation issues on smaller speakers.
- Controls: `--subsonic_hz`, `--subsonic_warn_ratio_db`, plus config/GUI settings `subsonic_windowed`, `subsonic_window_ms`, `subsonic_max_regions`.
- Categorization:
  - CLEAN: `No significant subsonic content detected`.
  - INFORMATION: `Subsonic content` with per-file details (consider an HPF).

#### How detection works

The detector subtracts each channel's whole-file mean before Hann windowing, padding, or gating. The whole-file ratio compares energy in positive Fourier bins at or below the cutoff with total AC energy. Bin spacing is the inverse of the recording duration. A constant offset alone cannot trigger the advisory. A ratio of −20 dB means 1% of the signal's AC energy is subsonic, the default threshold for an Information finding. Local Hann windows locate evidence on flagged channels; changing their length leaves the whole-file ratio intact.

#### Per-channel analysis (multi-channel files)

For multi-channel files, each channel is analyzed independently. The combined ratio is the maximum (worst) of all per-channel ratios — avoiding the masking that a mono downmix can cause when subsonic content cancels across channels. If only one channel exceeds the threshold, the issue is reported for that specific channel; if all channels exceed it, per-channel windowed regions are reported when `subsonic_windowed` is enabled, and a single whole-file issue is reported when windowed localization is disabled or yields no regions.

Subsonic issues carry frequency bounds (`freq_min_hz=0`, `freq_max_hz=cutoff`) for frequency-bounded overlays in spectrogram mode.

#### Windowed analysis (default: on)

When `subsonic_windowed` is enabled, the detector also splits each channel into short windows (default 500 ms via `subsonic_window_ms`) and computes the subsonic ratio per window. Contiguous windows exceeding the threshold are merged into regions with precise sample ranges, visible as waveform overlays.

This serves two purposes:
1. Localization — shows where subsonic content is concentrated (bass drops, HVAC bleed in quiet sections) instead of painting the entire file.
2. Absolute subsonic power gate — each window's absolute subsonic energy level is checked (`window_rms_db + ratio_db`). Windows below −40 dBFS are suppressed so amp hum or noise in quiet gaps does not trigger false positives.

#### Threshold relaxation & fallback for diffuse subsonic content

Individual 500 ms windows have less frequency resolution than a full-track FFT. When the whole-file ratio is borderline (for example −18 dB vs. a −20 dB threshold), no single window may cross the same threshold even though the aggregate clearly does. Windowed analysis therefore uses a 6 dB relaxed threshold to surface regions where subsonic energy is concentrated.

If no windows cross the relaxed threshold (subsonic energy is spread evenly across the file), the detector falls back to marking active-signal regions — windows whose RMS is within 20 dB of the loudest AC window on the flagged channel. Only measured band locations report a local subsonic ratio. If even active-signal detection yields no regions, a whole-file overlay is shown so an Information finding always has a visible location.

### 2.11 Tail regions exceeded anchor

- What it means: contiguous regions where momentary RMS exceeds the file's anchor by more than `--tail_min_exceed_db`. Only applies when percentile anchoring (`rms_anchor != "max"`) is active and the track is RMS-governed (suppressed for `Auto (Peak)`, `Peak`, `Skip`, and `Group-limited` tracks).
- Why it matters: highlights tracks that are quiet overall but occasionally much louder and may benefit from manual clip-gain rides.
- Controls: `--tail_min_exceed_db` (default `3.0 dB`), `--tail_hop_ms` (default `10 ms`), `--tail_max_regions` (default `20`)
- Each marked region merges consecutive `tail_hop_ms` (default `10 ms`) max-pooled hop bins whose 400 ms sliding RMS windows exceed the anchor threshold, then refines edges to the first and last exceeding window inside the boundary hops. A gated-out interval separates passages on either side of it.
- Categorization:
  - ATTENTION: `Tail regions exceeded anchor` with per-file details.

### 2.12 Grouping overlaps

- What it means: a file matched multiple `--group` specs.
- Why it matters: indicates ambiguous patterns; grouping may not apply as intended.
- Controls: `--group Name:pattern1,pattern2` (first match wins; overlaps produce a warning).
- Categorization:
  - ATTENTION: `Grouping overlaps` with overlap details.

### 2.13 Ultrasonic content

- What it means: sustained energy in the band from `24.1 kHz` to Nyquist on sources with a sample rate of `50 kHz` or higher. Five consecutive 100 ms windows with 50% overlap must exceed both `−60 dBFS` RMS and `−35 dB` relative to program energy. Each channel is evaluated separately.
- Why it matters: high-frequency noise or DAC/ADC ultrasonic artifacts can interact with non-linear plugins or waste headroom.
- Notes: the local meter uses the available samples on clips shorter than 100 ms, while only full windows count toward a suggestion. Reported spans cover the qualifying windows. Manually enabling the ultrasonic filter provides both original and corrected readings.
- Categorization:
  - INFORMATION: `Ultrasonic content` with qualifying frequency-bounded regions.
  - CLEAN: clean or ineligible (`< 50 kHz`) tracks appear in per-track File detail when `show_clean_detectors` is enabled (no separate Summary clean line).

---

## 3. Analysis Metrics (Stage B)

Stage B extracts level and dynamic measurements from each file using windowed statistics. This is more representative than a single whole-file average, especially for tracks with long intros, dropouts, and sparse events.

### 3.1 Peak amplitude (dBFS)

- What it is: the maximum absolute sample value converted to dBFS (sample peak).
- Why it matters: a quick check for headroom and accidental full-scale content, showing how hot a track feeds DAW inserts.
- Relevance for mix engineers: reveals tracks that are too hot to mix comfortably even if perceived loudness is low.

### 3.2 Momentary RMS windows (short-time energy)

- What it is: RMS computed over sliding windows (default `--window 400` ms) across the file, creating a distribution of momentary levels.
- Why it matters: windowing avoids being dominated by long silences or a single isolated spike.
- Relevance for mix engineers: tracks the working level that drives compressors, saturators, and channel strips.

### 3.3 Anchor selection (percentile vs. max)

#### What it is

RMS analysis produces many short-time RMS values — one per window (default 400 ms). After relative gating removes near-silent windows (see §3.4), the remaining distribution represents the active parts of the track. The anchor is the single representative value chosen from this distribution for gain decisions and tail exceedance reporting.

Two strategies are available:

- `percentile` (default, `--rms_anchor percentile`): takes the Nth percentile of the gated window distribution (default P95 via `--rms_percentile 95`). 95% of active windows sit at or below the anchor, approximating what the loud sections of the track typically feel like.
- `max`: takes the single loudest gated window.

#### Why percentile is usually preferred over max

Consider a vocal track with a consistent verse at −20 dBFS RMS, a loud chorus at −16 dBFS, and one isolated shout hitting −12 dBFS for a single 400 ms window:

- Max anchor = −12 dBFS. Gain is set against that single shout, leaving the verse and chorus quieter than intended.
- P95 anchor ≈ −16 dBFS (roughly the chorus level). Gain is set against the chorus, and the isolated shout is flagged as a tail exceedance for manual clip gain or automation.

In general, `max` is sensitive to single outliers (a breath pop, drum bleed spike, or momentary ring), while `percentile` tracks loud musical sections consistently.

#### When max is useful

- Very short, punchy files (a single hit or sound effect) where every window matters equally.
- Workflows where you specifically want gain anchored to the single loudest RMS window in the file.

#### How P95 works step by step

1. Compute momentary RMS for each 400 ms window across the file.
2. Gate: discard windows more than `--gate_relative_db` (default 40 dB) below the loudest window.
3. Sort the remaining active windows by window mean-square power.
4. Pick the 95th percentile value from that sorted list.
5. Take the square root and convert to dBFS → `rms_anchor_db`.

The anchor is then used to:
- Compute the RMS-target gain candidate: `target_rms − anchor` (then capped by `target_peak − peak` and `max_gain_db`).
- Identify tail exceedances: windows exceeding the anchor by more than `--tail_min_exceed_db`.

#### Relevance for mix engineers

- Percentile anchoring tracks the loud sections that actually drive your insert processing rather than an isolated outlier.
- If tracks feel slightly quieter than you expect, lower the percentile (for example `--rms_percentile 90`).
- If tracks run hotter than you expect, raise the percentile or switch to `--rms_anchor max`.

### 3.4 Relative gating for sparse tracks

- What it is: before anchor and tail statistics are computed, windows far below the loudest window are ignored via `threshold_db = max_window_db - gate_relative_db`.
- Why it matters: sparse tracks (mostly silence with occasional hits or phrases) would otherwise pull a percentile anchor down toward silence.
- Parameter intuition: `--gate_relative_db 40` means "keep windows within 40 dB of the loudest RMS window." It is a relative span, not an absolute `-40 dBFS` threshold.

### 3.5 Peak-Capped RMS Normalization & Governing Constraint

- Every non-silent track above the `−70.0 dBFS` noise-floor hold is normalized with one continuous rule:
  `gain = min(target_rms - rms_anchor, target_peak - sample_peak, max_gain_db)`.
- At default targets (`−18.0 dBFS` unweighted RMS / `−6.0 dBFS` Peak ceiling), tracks with effective crest `≥ 12.0 dB` are governed by Peak (`Auto (Peak)`), while tracks with effective crest `< 12.0 dB` (sustained sources and compressed drum loops) are governed by RMS (`Auto (RMS)`).
- Tracks at or below `−70.0 dBFS` peak hold at `0.0 dB` (`Noise Floor`) so room tone or dither never winds up. Automatic boost is capped by `--max_gain_db` (default `+24.0 dB`, range `0–36 dB`).
- Governing & Next-Highest Peak: reports the clickable timestamp of the global sample peak alongside the next-highest distinct peak outside a stereo-linked `±100 ms` exclusion window (`—` when no non-zero sample lies outside `±100 ms`).
- Lazy True-Peak Headroom Warnings: when post-gain sample peak exceeds `−5.5 dBFS` (for example under an `RMS` override or manual gain edit), SessionPrep computes oversampled true peak (`dBTP`) on the post-repair audio and flags Amber (`> −1.0 dBFS/dBTP`) or Red (`> 0.0 dBFS/dBTP`).
- CLI flags & legacy compatibility:
  - `--target_rms` (default `-18.0`), `--target_peak` (default `-6.0`, must satisfy `target_rms <= target_peak`), `--max_gain_db` (default `24.0`), `--force_peak <regex>` (force Peak mode on matching filenames).
  - Deprecated flags `--force_transient` (mapped to `--force_peak`), `--crest_threshold`, and `--force_sustained` are accepted with deprecation warnings to stderr. Older `.spsession` (v7 → v8) and preset files migrate automatically (`Transient → Peak`, `Sustained → Auto`, `Skip → Skip`; prepared outputs with auto-shifted tracks are marked stale).

### 3.6 Tail exceedance report (significant regions above anchor)

- What it is: under percentile anchoring, contiguous regions where momentary RMS exceeds the anchor by more than `--tail_min_exceed_db`.
- Why it matters: flags tracks that are quiet overall with occasional loud passages that can affect gain staging and compression.
- Relevance for mix engineers: points to exact timestamps that may need manual clip-gain rides or automation.

---

## 4. Processing (Stage C)

In execute mode (`-x/--execute`), SessionPrep writes a copy of your audio to a `processed/` folder without altering originals.

With `--overwrite` and a backup directory, keep each backup WAV together with its adjacent `.sessionprep-backup.json` receipt file. The receipt lets later runs verify the first-generation copy and the current source. An older backup with identical bytes can be adopted; if the files differ without a receipt, choose a fresh backup directory to preserve both versions.

Normalization applies a static gain calculated by the Peak-Capped RMS rule (default `--target_rms -18` capped by `--target_peak -6`), bringing tracks into a consistent starting range before your first insert.

### Optional corrective processing

DC removal uses a causal minimum-phase first-order Butterworth IIR high-pass (`6 dB/oct` at `2 Hz`). Subsonic filter uses a causal minimum-phase second-order Butterworth IIR high-pass (`12 dB/oct`, `10 Hz` default, `5–40 Hz` range). Selecting both applies the stronger high-pass once. Because these minimum-phase IIR high-passes introduce low-frequency phase shift near their corner frequency, avoid enabling them asymmetrically on only one microphone of a phase-locked multi-mic pair (such as Kick In without Kick Out). Ultrasonic filter uses a zero-phase (delay-compensated linear-phase) Kaiser-windowed FIR that preserves the band through `20 kHz` and attenuates frequencies from `24 kHz` by at least `80 dB` on eligible sources (`>= 50 kHz`), avoiding passband phase shift while introducing symmetric pre- and post-ringing at sharp transients or edit boundaries. All three preserve sample count and channel layout.

Automatic selection gates: automatic DC removal (`repair_auto_dc`) requires three consecutive `0.5 s` windows of the same sign exceeding `dc_offset_warn_db` (default `−40 dBFS`), not merely a whole-file mean warning. Automatic low-cut selection looks for sustained infrasonic energy on individual channels after any selected DC removal (while the broader subsonic advisory can also describe intentional bass); it uses three consecutive `1 s` windows at 50% overlap evaluating AC energy up to the smaller of `20 Hz` and the configured subsonic frequency, requiring both an absolute gate (`−50 dBFS` RMS) and the relative ratio gate (`subsonic_warn_ratio_db`, default `−20 dB`). The repair's local meter subtracts the frame mean before applying a Hann window. An isolated stationary tone at or inside a band edge contributes its full windowed RMS, including energy that tapering a very low tone places in the zero-frequency bin; other energy is assigned by local frequency estimates. Only confidently in-band energy qualifies an automatic repair when components overlap at the edge.

Use `Preferences → Config Presets → Processors → Corrective processing` for automatic selection defaults. Phase 2 Config can override these for one project. File and the track's Processing menu offer `Track repairs…` when a detector finds a matching issue, a track has an applied repair or saved repair setting, or an output needs recovery. Expand a finding and choose `Review repair` to open its controls. If DC removal also clears Subsonic Content, both findings point to DC removal; remaining local rumble can still offer the subsonic filter. `Use preset` releases a track override. A Stereo Compatibility finding on its own offers `Visualize` and `Help`.

Phase 2 rechecks enabled signal detectors on the repaired audio before normalization. `✓ Correction applied` means the detector flagged the original and passed on the repaired track; expand the finding to compare measurements, channels, and location counts. `New after repair` identifies a finding first detected on the repaired audio. The Analysis column and Summary count the remaining findings for either audition source; while a check is pending or unavailable, they retain the original warnings.

In `Review repair`, read the `Original` and `Corrected` columns across each row. For the subsonic filter, the first table compares whole-track energy with the detector threshold; when local rumble was found, the next table shows its RMS level, region count, and affected channels for each source. A whole-track check can pass while local regions remain. A dash means that reading is unavailable.

Waveform and Spectrogram show the locations measured on the selected source. `Show original locations` returns to the source evidence at the current playhead and zoom. The project saves completed checks, and reopening an older project with active repairs starts verification in the background.

Expand a repair to inspect its before-and-after measurements or edit its settings. `Back to findings` or `Alt+Left` restores the expanded findings, report position, open Help passage, and keyboard focus. The waveform and spectrogram share the same audition while moving between findings and repairs. Selecting another track opens that track's File report.

Corrections run before gain calculation. `Prepare` checks the final, routed samples against the destination encoding. If the level is too high, `Adjust Gain` offers the highest safe output gain in 0.1 dB steps; confirm the change and retry. The CLI reports the required reduction in 0.1 dB steps. Files are replaced only after a successful render; a failed retry retains the previous file and marks it stale.

Check the repair measurements for `Boundary settling` when a filter rings into an edit gap. For each channel with at least 100 ms of exact source silence, SessionPrep reports the first and last affected sample and the peak if it exceeds `−120 dBFS` before gain. Text and JSON delivery reports include the same measurements.

When several normalized sources share an output, they must share a DAW fader offset. If Prepare reports differing offsets, link the source gains or route them to separate outputs and retry.

---

## 5. Fader Restoration (Stage D)

SessionPrep calculates inverse fader offsets for the gain applied in Stage C. Applying those offsets preserves the incoming file-level balance (matching the rough mix whenever multitracks were exported post-fader; when tracks were exported pre-fader at unity, inverse faders reproduce the raw unity import while track inserts still see calibrated levels).

Linked tracks use the lowest individual gain among active members. Headroom rebalancing can shift all eligible faders down together; a named anchor then shifts them together again so the first matching active track reads 0 dB (taking priority over the headroom target, which may place another track above the DAW ceiling if a large upward shift is required). Changing a group recalculates offsets from its current members. In normalization comparisons, targets and measurements use the same selected dBFS convention (`standard` or `aes17`), and toggling the display convention never alters audio gain.

Example:
- Input: a quiet synth pad (−24 dBFS RMS).
- Action: SessionPrep adds +6 dB pre-insert gain to reach the −18 dBFS target.
- Output: SessionPrep sets a −6 dB fader offset.

In CLI execute mode (`-x/--execute`), SessionPrep generates a text report (`sessionprep.txt`) and a machine-readable JSON file (`sessionprep.json`) for applying fader offsets; in dry-run mode (no `-x`), it prints the session overview to the terminal.

- Pro Tools: DAW Transfer creates a new `.ptx` session from your template and writes static Clip Gain, Track/Bus Faders, and Slot A Trim settings directly on disk (see [§9](#9-daw-transfer-pro-tools--dawproject)).
- DAWproject: Slot 1 VST3 Trim (or optional Clip Gain lanes) and fader volumes are written directly into the generated `.dawproject` archive.

The `sessionprep.json` export remains available for custom workflows and scripts.

In JSON schema `3.0`, use only tracks with `processing.status == "written"` for delivery automation. Planned and failed tracks have null applied gain and fader values. Each written track records the repairs and gain applied in that execution. Manual trim with normalization bypassed carries a 0 dB DAW fader offset.

---

## 6. GUI Waveform Controls

### 6.1 Mouse

| Action | Effect |
|---|---|
| Click | Set playback cursor position |
| Hover | Crosshair guide with dBFS readout (waveform) or frequency readout (spectrogram) |
| Wheel (unmodified) | Scroll vertically through channel lanes when multi-channel overflow is active |
| Ctrl + wheel | Horizontal zoom (centered on pointer) |
| Ctrl + Shift + wheel | Vertical zoom (amplitude in waveform, frequency range in spectrogram) |
| Shift + Alt + wheel | Scroll up / down (frequency pan, spectrogram mode) |
| Shift + wheel | Scroll left / right |

### 6.2 Keyboard Shortcuts

| Key | Effect |
|---|---|
| R | Zoom in (centered on mouse guide, or cursor if not hovering) |
| T | Zoom out (centered on mouse guide, or cursor if not hovering) |

> The waveform must have keyboard focus (click it first) for R/T zoom shortcuts to work.

### 6.3 Preview Header and View Settings

In Phase 2, Original and Corrected select the routed source or its repaired audio before normalization and output gain. The filled segment identifies the active source. Left and Right switch at the current sample, and Space activates the focused choice. A 10 ms crossfade follows each selection, including a reversal during a fade. Starting, stopping, and seeking also use short fades. The common monitor pad keeps device samples within full scale for both choices; direct playback in Phase 1 also attenuates over-range samples.

Full range, Low (`0–100 Hz`), and High (`20 kHz–Nyquist`) share a sine-peak dBFS color scale. The display measures both ends of each band, including at pull-up and pull-down sample rates. Near DC and Nyquist, adjacent audio can confirm the frequency of a stationary tone that spans less than a cycle in the measurement window; when uncertain, the display uses the observed local spectrum. Each screen cell keeps its strongest measured event as you resize or zoom. The RMS peak marker and curve share the same sample positions; for clips shorter than the RMS window, the waveform reports the RMS of the available samples.

Waveform preview is a local disclosure in Track Layout, File detail, and Phase 3 DAW Transfer. Track Layout starts collapsed so its header remains visible at the bottom of the pane while giving full height to the trees above. Reopening preserves waveform, cursor, and zoom, and restores splitter allocation proportionally after window resizing. The chevron points up to open and down to close. Mouse clicks do not leave a selection outline; Tab/Backtab and keyboard activation show a blue focus outline.

#### Header & View Buttons

| Button | Effect |
|---|---|
| Waveform / Spectrogram ▾ | Switch between Waveform and Spectrogram display modes |
| Full range ▾ | Select spectrogram frequency band (`Full range`, `0–100 Hz`, `20 kHz–Nyquist`; Phase 2 spectrogram mode) |
| Display ▾ | View settings — Waveform mode: Anti-Aliased Lines, Line Thickness; Spectrogram mode: FFT Size, Window, Color Theme, dB Floor, dB Ceiling |
| Detector Overlays ▾ | Toggle visibility of individual detector overlays (both modes) |
| Peak / RMS Max | Toggle peak ("P") and max-RMS ("R") markers (waveform mode, off by default) |
| RMS L/R | Toggle per-channel RMS envelope (yellow, waveform mode) |
| RMS AVG | Toggle combined RMS envelope (orange, waveform mode) |
| Fit waveform | Reset zoom to show the entire file |
| Zoom in at cursor | Zoom in at cursor |
| Zoom out at cursor | Zoom out at cursor |
| Scale up | Scale up (amplitude in waveform, frequency range in spectrogram) |
| Scale down | Scale down (amplitude in waveform, frequency range in spectrogram) |
| Detach / Re-attach | Pop the live waveform preview into a floating window (or dock it back) across Phases 1–3 |

When many channels are displayed in Waveform mode, each lane keeps a `40 px` minimum height with subtle per-lane channel/track labels, a pinned bottom time axis, and an automatic vertical scrollbar (unmodified mouse wheel scrolls lanes vertically; static per-lane dB tick stacks hide automatically below `48 px` lane height while live hover dBFS readouts stay active). Detaching moves the live panel into a separate window with a compact docked placeholder strip in the main splitter, follows the active phase tab (and Phase 2's File tab), and preserves playback, zoom, scroll, and overlays without reloading.

### 6.4 Playback Controls

| Button | Effect |
|---|---|
| ▶ Play | Start playback from cursor position |
| ■ Stop | Stop playback and return cursor to start position |
| As-is / Mono / Channel | Select stereo/multichannel audition, mono fold-down, or per-channel solo (`As-is` preserves stereo/surround L/R side; `Mono` centers the soloed lane) |
| Space | Toggle play/stop (works in both the main window and a focused detached waveform window without stealing Space from focused buttons or text inputs; in Phase 1, pressing Space while full audio is still loading from a peak preview queues playback automatically once audio is ready) |

When auditioning multiple selected tracks together in Phase 1 Track Layout, mono tracks are centered equally into Left and Right using `Preferences › Global › General › Waveform & Reports › Multi-track mono pan law` (`-3 dB (Equal Power)` default, `0 dB (Unity / Reaper)`, or `-6 dB (Linear)`), multichannel stems fold symmetrically to stereo, and a single uniform sample-peak trim levels the mix to `-1.0 dBFS` (up to `+12 dB` boost on quiet sums, gated off below `-60 dBFS` noise floor so relative balance and stereo imaging remain intact).

---

## 7. GUI Track Table Controls

Summary separates file health counts from finding counts and gives each finding an affected file, next step, and `Review file` action. Review selects the corresponding file even after sorting the track table.

In File, detector rows start with severity before the finding chevron, followed by available locations and guidance. Click the finding to expand its full result independently of the Actions beside it. `Visualize` is offered when a finding has valid waveform locations; it selects only that detector's overlays, expands the preview, and fits the whole file while leaving RMS curves, Peak/RMS Max markers, the report, and any open Help unchanged. Manual choices in Detector Overlays still allow multiple detectors. If audio is still loading, only the latest Visualize request for the current file is applied; if audio is unavailable, the status bar explains that selecting the file again retries loading.

`Help` opens the full explanation in a right-side panel whose title and Close (`X`) button stay visible while the body scrolls separately from the report. Clicking another Help link switches explanations at the top; reopening the same explanation keeps its scroll position. Opening Help focuses its reading area, with `X` reachable via Tab/Backtab and a visible focus outline. Close with `X` or `Esc` to restore report width and return focus to the caller while preserving the report's reading position. Changing file/session or removing the active finding closes Help. Long findings reflow at narrower widths. These controls change presentation only and never modify audio or analysis.

### 7.1 Analysis Column

The Analysis column displays per-track severity counts instead of a single worst-severity label. Each severity level is color-coded and only non-zero counts are shown:

| Display | Meaning |
|---|---|
| `2P 1A 5I` | 2 Problems (red), 1 Attention (orange), 5 Information (blue) |
| `1A` | 1 Attention only |
| `OK` | All detectors clean (green) |
| `Error` | File could not be read (red) |

The column is sortable — tracks with problems sort first, then attention, then clean. Within the same worst severity, tracks with more total issues sort higher.

Edit Gain directly or use its up/down buttons in 0.1 dB steps. The gray numeric editor matches adjacent table selectors with a blue focus border. Disabled Gain values (such as Skip) stay muted, including in selected rows. The mouse wheel scrolls the table without changing the value.

### 7.2 Selection

Standard Extended Selection applies to the track table:

| Action | Effect |
|---|---|
| Click | Select single row |
| Shift + click | Extend selection to contiguous range |
| Ctrl + click | Toggle individual rows (non-adjacent selection) |

### 7.3 Batch Editing

Hold `Alt+Shift` and click a supported control in any selected row to apply the chosen value to all selected rows (mirroring Pro Tools' Alt-click convention across a track selection):

- The multi-row selection is preserved while the dropdown or menu is open.
- Re-selecting the value already shown still triggers the batch action, which is useful for setting all selected rows to one common value.
- Re-analysis of affected tracks runs asynchronously with a progress bar, and the row selection is restored afterward even if sorting reorders rows.

Supported batch controls:

| Control | Column | Effect |
|---|---|---|
| Mode | 3 | Override per-track normalization mode (`Auto`, `Peak`, `RMS`, `Skip`) |
| RMS Anchor | 5 | Override per-track RMS anchor; triggers full re-analysis (detectors + processors) |
| Group | 6 | Assign all selected tracks to the chosen group (updates linked gains and row tinting) |
| Processing | 7 | Toggle processor inclusion across all selected tracks |

### 7.4 RMS Anchor Override

Per-track dropdown overriding the global `rms_anchor` analysis setting:

| Label | Override value | Meaning |
|---|---|---|
| Default | *(none)* | Use the session's effective RMS anchor setting |
| Max | `max` | Loudest gated RMS window |
| P99 | `p99` | 99th percentile of gated RMS windows |
| P95 | `p95` | 95th percentile (default global setting) |
| P90 | `p90` | 90th percentile |
| P85 | `p85` | 85th percentile |

Changing the anchor re-runs detectors and processors for the affected track(s), since the anchor influences both tail exceedance detection and gain calculation.

### 7.5 Mode Override (`Auto`, `Peak`, `RMS`, `Skip`)

Per-track Mode dropdown in Phase 2 controlling how Peak-Capped RMS normalizes each track (manual overrides display a blue dot; grouped tracks limited by a sibling display `Auto (Grp)`, `Peak (Grp)`, or `RMS (Grp)` with a tooltip naming the governing track):

| Label | Effect |
|---|---|
| Auto | Peak-Capped RMS (`Auto (RMS)` or `Auto (Peak)`, or `Noise Floor` at `≤ −70.0 dBFS`) |
| Peak | Ignore `target_rms` and normalize directly to `target_peak` (capped by `max_gain_db`) |
| RMS | Ignore `target_peak` and normalize to `target_rms` (capped by `max_gain_db`, with lazy `dBTP` warnings) |
| Skip | Exclude track from normalization (`0.0 dB` gain, `0.0 dB` fader offset) |

Changing Mode re-runs processors only (no detector re-analysis needed) and clears any prior manual gain override on that track.

### 7.6 Groups and Config Tabs

Alongside Summary and File, Phase 2 provides two session-level tabs in the right pane:

- Groups: manage session group rules (keyword matching, color, Gain Linked toggle, Strip Silence opt-in, and DAW target folder), switch group presets, or click Auto-Group in the toolbar to classify and color-code tracks automatically.
- Config: inspect and override analysis, detector, processor, DAW, and presentation parameters for the current session without modifying global Preferences. Overridden fields display a blue dot, can be reset individually or all at once via Revert to Preset, and include a live Filter settings search box plus the `?` / `F1` Setting Help dock.

---

## 8. Pro Tools Utils Window

Available under `Tools → Pro Tools Utils…`, this optional companion window connects to a running Pro Tools session via PTSL (Pro Tools Scripting Library) for quick live-session utilities. It is independent of Phase 3 offline `.ptx` session creation.

- Connection & window controls: click the connection status button (`Pro Tools: Offline`) to connect or inspect the PTSL connection settings (host/port configured in Preferences). An `Always on Top` checkbox keeps the window floating over Pro Tools while you work.
- Color Picker tab: displays your configured SessionPrep color palette. Clicking any swatch applies that color to the currently selected track(s) in Pro Tools, perceptually matched to the active Pro Tools palette in CIE L\*a\*b\* space.
- Track Heights tab: save, edit, and apply named track-height presets (persisted in `sessionprep.config.json`). Choose the target scope (`All tracks`, `All visible tracks`, or `Selected tracks`) and mode (`All` for one uniform height, or `Track Type` for per-type heights across Audio, Aux, Instrument, MIDI, Master, VCA, Basic Folder, Routing Folder, Video, Comp Lane, and ruler lanes: Tempo, Markers, Meter, Key Signature, Chord Symbols).
- Display sizing: on ultrawide monitors (full-screen aspect ratio of at least 2:1), Pro Tools Utils opens with a narrower initial width; standard displays keep the normal initial width. The window remains centered and resizable, with height fitted to the active tab.

---

## 9. DAW Transfer (Pro Tools & DAWproject)

Phase 3 creates a fresh Pro Tools `.ptx` session or self-contained `.dawproject` archive directly from a configured mix template, leaving both the template and your original audio files untouched.

### 9.1 Common Phase 3 Controls

- Setup table (`Track Name`, `✓`, `File`, `Ch`, `Clip Gain` / `Slot 1 Trim`, `Fader Gain`, `Group`, `Strip`): double-click any Track Name to rename it for the DAW without renaming the file on disk. Right-click tracks to choose `Duplicate for DAW`, which creates additional manifest entries sharing the same audio file with `-[1]`, `-[2]`, … suffixes.
- Routing & Folders: click `Fetch` to inspect the selected template's folder hierarchy offline, drag tracks into folders, or click `Auto-Assign` (using your group DAW target rules) and `Unassign All`.
- Use Processed: when Phase 2 Prepare has written prepared WAVs to `sp_02_prepared/`, toggle `Use Processed` to transfer those prepared files instead of the raw/Phase 1 files (with staleness indicators if Phase 2 edits were made after Prepare).
- Batch Processing Mode (`File → Batch Processing Mode`): queue multiple prepared sessions in the Batch Queue dock (with `.spbatch` save/load) and run all DAW transfers sequentially.

### 9.2 Pro Tools Offline `.ptx` Transfer

- Template resolution & offline session creation: each entry in Pro Tools Templates accepts a `Template Group` and `Template Name` (auto-resolving `~/Documents/Pro Tools/Session Templates/<group>/<name>.ptxt` on Windows and macOS) plus an optional explicit `.ptxt` file path (supported on Windows, macOS, and Linux, as well as custom template folders). Phase 3 `Fetch`, `Signal Flow` preview, and `Create` work directly against the local template and audio files on disk — Pro Tools does not need to be open. Creating a session stages BWF/UMID-linked WAVs into `<project_dir>/<session_name>/Audio Files/` (resampling or converting sample format when needed) and writes a complete `.ptx` session preserving pre-existing template tracks, clips, playlists, and native Edit window track views (`waveform` for Audio, `notes`/`clips` for MIDI/Instrument, `volume` for Aux/Folder/VCA/Master).
- Automatic folder routing, `No Input` clearing & empty-branch cleanup (`protools_auto_route_folders`, `protools_remove_unused_aux_tracks`, defaults `true`): routes each newly created audio track's Main Output to its parent Routing Folder's input bus (walking up through nested Basic Folders when necessary) and sets its hardware input to `No Input`. Unused empty folders, unused template VCAs (including cascading super-VCAs), and — when `protools_remove_unused_aux_tracks` is enabled — causally orphaned downstream Aux busses are cleaned up while keeping FX return busses, parallel auxes, hardware-input auxes, active bus folders, and the Mix Bus chain intact.
- Two-level gain staging (`protools_gain_mode`, default `clip_gain_and_fader`):
  - `clip_gain_and_fader`: on un-normalized audio, writes Peak-Capped RMS normalization gain (`+gain_db`) to Pro Tools Clip Gain (pre-insert, mono and stereo clips) and the inverse offset (`fader_offset`) to the Track Fader (post-insert), preserving incoming file-level balance without requiring gain-baked WAVs. On already-prepared WAVs, Clip Gain stays `0.0 dB` (`0.0 dB (baked)` in Phase 3) so gain is never applied twice.
  - `clip_gain_unity`: writes `+gain_db` to Clip Gain on un-normalized audio and leaves Track Faders at `0.0 dB`.
  - `fader_only`: leaves Clip Gain at `0.0 dB` and applies `fader_offset` only when transferring gain-baked prepared WAVs.
  - `none`: leaves both Clip Gain and Track Faders untouched.
- Gain Insert Plugin (`protools_trim_plugin`, default `auto`): selects the preferred Slot A gain-trim plugin inserted on busses when needed:
  - `auto` (`Auto (Template / Avid Trim)`): prefers the template's cleanest matching-format donor (`TrackControl > Trim > Protility`) and falls back to stock Avid Trim if the template has none.
  - `trim` (`Avid Trim`, `+6 dB` mode: `-144` to `+6 dB`), `trackcontrol` (`DMG Audio TrackControl`: `-200` to `+18 dB`), `protility` (`Process.Audio Protility`: `-60` to `+24 dB`): prefers a matching template donor of that plugin or inserts a clean instance directly. On Windows and macOS with a local Pro Tools AAX plugin cache, third-party choices are cross-checked in Preferences (missing plugins are disabled with `(not installed)`, while any previously saved choice is preserved with an inline recovery banner; Avid Trim is always available). On Linux or without a local cache, all choices remain selectable. Existing validated Slot A trims are patched in place and never overwritten. If a bus needs more gain than its trim plugin supports (for example above `+6 dB` on Avid Trim), the trim clamps at the plugin ceiling while the inverse fader tracks the clamped value so balance stays intact.
- Automatic per-folder Groups & template VCA linking (`protools_auto_group_folders`, `protools_link_template_vcas`, defaults `true`; `protools_group_type`, default `Mix/Edit`): creates or updates a Mix/Edit group for each populated folder (left deselected by default) and links each group to its matching template VCA master.

### 9.3 Signal-Flow Bus Gain Staging & Phase 3 Inspector (Pro Tools & DAWproject)

- Topological offline summing (`protools_stage_bus_faders` / `dawproject_stage_bus_faders`, default `true`; `protools_pan_law_db` / `dawproject_pan_law_db`, default `-3.0`): reconstructs the template's audio routing graph, sums the time-aligned, gain-adjusted audio tracks in topological order (modeling mono and stereo tracks/busses; `>2ch` tracks use channels 1–2 only), and computes summed Peak dBFS, active RMS dBFS, and the governing Peak-Capped RMS constraint (`Governs`: `Peak` or `RMS` on staged busses; `—` on unstaged summing folders and `Master`).
- Recursive staging rules: pure summing folders (zero inserts) stay at `0.0 dB` unity. Automatic Slot A / Slot 1 trim insertion targets intermediate insert-bearing Aux busses and the terminal Mix Bus (intermediate Routing Folders are trimmed when they already carry a supported Slot A / Slot 1 trim plugin or act as the terminal bus). Each staged intermediate bus receives a pre-insert Slot A (Pro Tools) or Slot 1 (DAWproject) trim (`+g`, activating an inactive trim plugin automatically while respecting bypassed inserts) paired with an inverse post-insert bus fader offset (`-g` relative to the template fader), keeping unequal bus depths aligned within quantization tolerance (`±0.15 dB` verified by the balance validator, with rounding residuals propagated downstream and up to 4 iterative leaf-fader convergence passes) — or trim only with unity faders in `clip_gain_unity` / `trim_unity` mode. In balance-preserving modes, the terminal Mix Bus applies an attenuate-only headroom trim (capped at its active template trim, `0.0 dB` on unity templates) while keeping its template fader untouched (`0.0 dB` on unity templates); in unity-fader modes, sparse Mix Bus sums can also be boosted. Post-terminal serial Mix Busses and `Master` stay untouched.
- Occupied-slot safety & fallbacks: on templates that already contain usable Slot A / Slot 1 trim plugins, if a required staged bus has Slot A / Slot 1 occupied by a non-trim or unsupported plugin, SessionPrep stops and reports the conflict rather than overwriting the insert or guessing. On zero-trim templates using automatic synthetic insertion, busses with an occupied Slot A / Slot 1 are left untouched (or fall back to fader-only staging on Pro Tools). On Pro Tools templates or branches without trim plugins, SessionPrep stages Routing Folders and multi-input Subgroup/Stem Auxes via bus faders while leaving single-input insert Auxes, Master Faders, and `-∞ dB` parallel auxes untouched; note that this `fader_only` bus fallback does not cancel locally and therefore shifts relative branch balance.
- Initial linear estimate & inspector: bus levels and trims are initial linear estimates computed assuming unity gain for unsimulated active inserts, initial fader positions, and excluded sends (both post-fader FX sends and pre-fader sends). In Phase 3, the Signal Flow tab provides both a Table and an auto-routed Graph view with path-equation tracing, a balance-verification banner (reporting path spread, global leaf-fader convergence shifts, pre-fader send caveats, and unsimulated active insert counts), and manual per-bus fader overrides (`Reset Overrides` or per-row reset). The annotated graph is also exported under `daw_signal_flow` in JSON reports.

### 9.4 Non-Destructive Strip Silence (Pro Tools & DAWproject)

Available for both Pro Tools (`protools_strip_*`) and DAWproject (`dawproject_strip_*`) with matching parameters (`scope` default `group_opt_in`, `threshold_db` `-60.0`, `min_duration_ms` `1500`, `start_pad_ms` `25`, `end_pad_ms` `100`, `micro_fade_ms` `3.0`, `detection_ref` `raw`, `all_silent_policy` `keep_whole_warn`):

- Scope & group opt-in: defaults to `group_opt_in`, where only groups checked in `Preferences › Global › Groups › Strip Silence` (built-in `Kick`, `Snare`, `Toms`, `VOX`, `BGs`, `FX`; newly added groups default on) are stripped while sustained/ambient groups stay whole. Can also be set to `off` (globally disabled, overridable per track) or `all_tracks`.
- Phase 3 live preview & per-track overrides: the setup table shows a `Strip` column (`Auto (On) · N`, `Auto (Off)`, `Force On · N`, `Force Off`, `Custom (...) · N`, or `⚠ All below thr`) with per-track override choices `Follow Group`, `Force On`, `Force Off`, and `Custom Parameters`. Entering Phase 3 expands the bottom Waveform preview once per session whenever at least one track has Strip Silence enabled (auto-selecting the first stripped track if none is selected, and respecting manual collapse afterward). Live sliders adjust `Threshold`, `Min Strip`, `Start Pad`, `End Pad`, and `Micro-Fade` with immediate overlays, a 3-way `Stripped gaps` transport toggle (`Play` through gaps, `Stop` at each gap for clip-by-clip Spacebar auditioning, or `Skip` gaps, default `Skip`), `Apply to <Group> Group` (skipping `Force Off` tracks), session-local `Save as Session Default`, and an amber recovery banner (`Lower Threshold (-6 dB)` / `Force Off`) when an entire track falls below threshold.
- Non-destructive output: Pro Tools exports emit the full whole-file parent clip alongside channel-linked child subclips with uniform Clip Gain and boundary micro-fades; DAWproject exports emit cross-DAW 2-level nested `<Clips><Clip>` subclips with boundary micro-fades referencing a single embedded WAV per track. In both DAWs, the full original file remains intact so clip edges can always be dragged back out.

### 9.5 DAWproject Mix Templates

Configured via `dawproject_templates` (each with a name, `.dawproject` template path, and `fader_ceiling_db`, default `+6.0 dB`) and parameters `dawproject_gain_mode`, `dawproject_insert_track_trim`, `dawproject_trim_plugin`, `dawproject_apply_trim_gain`, `dawproject_stage_bus_faders`, `dawproject_pan_law_db`, `dawproject_remove_unused_buses`, and `dawproject_strip_*`:

- Template audit & schema normalization: DAWproject exports always write atomically from an existing `.dawproject` template (leaving the template untouched, normalizing `<Channel>`, `<Send>`, and built-in device child sequences into DAWproject 1.0 schema order, and excluding Cubase's empty top-level `Input/Output` folder track from assignable folders). Before export, SessionPrep audits the template offline for archive/XML integrity, missing Master channels, sample-rate mismatches against assigned tracks, external asset references, missing or unusable VST3 Trim donors, Cubase/Nuendo Clip Gain import caveats, and `>2ch` multichannel tracks — surfacing `● Template ready`, non-blocking `▲ Template audit (N)` notices, or blocking `▲ Template not ready` messages in Phase 3.
- Gain modes & VST3 Slot 1 Trim: `dawproject_gain_mode` defaults to `trim_and_fader` (Slot 1 VST3 Trim `+g` paired with inverse fader `−g`), with `trim_unity`, optional `clip_gain_and_fader` / `clip_gain_unity` (writing DAWproject clip-gain lanes for hosts such as Bitwig Studio that import them, with an audit notice on Cubase/Nuendo templates), `fader_only`, and `none`. Leaf Slot 1 Trim is capped at `−200` to `+18 dB` and Clip Gain at `−144` to `+24 dB` (even if `--max_gain_db` is higher), with the inverse fader adjusted symmetrically whenever clamped so balance stays intact. `dawproject_trim_plugin` (`auto`, `trackcontrol`, `protility`; default `auto`) selects which supported VST3 Trim plugin (DMG Audio TrackControl `−200` to `+18 dB` or Process.Audio Protility `−60` to `+24 dB`, excluding VST2) is placed in Slot 1: `auto` uses only the template's existing donor, while an explicit choice clones from the template when present or creates a clean calibrated `.vstpreset` automatically on zero-donor templates. Calibrated `.vstpreset` gain patching (`dawproject_apply_trim_gain`) is enabled by default (`true`); uncheck it to insert unity (`0.0 dB`) trims.
- Track naming, pruning & metadata: export preserves dotted track names (stripping only known audio extensions), deduplicates created names against pre-existing template tracks, sets `metadata.xml` `<Title>` from the project name when absent, prunes empty template folder tracks (and optionally unused busses) while preserving folders with pre-existing tracks and standalone submix/master channels, and logs each action in the transfer log.
