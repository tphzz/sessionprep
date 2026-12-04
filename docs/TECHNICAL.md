# SessionPrep — Technical Background

This document explains the audio engineering ideas behind SessionPrep: why it exists, what problem it addresses, and how its normalization and multi-stage gain-staging strategy works. Some of the reasoning below is opinionated and reflects one practical approach to session preparation — not the only valid one.

For detector, GUI, and DAW transfer details, see [REFERENCE.md](REFERENCE.md).
For CLI flags, examples, and Python automation, see [CLI.md](CLI.md).
For development setup and architecture, see [DEVELOPMENT.md](DEVELOPMENT.md).

---

## Table of Contents

1. [Headroom vs. Incoming Balance](#1-headroom-vs-incoming-balance)
2. [Peak-Capped RMS Normalization](#2-peak-capped-rms-normalization)
3. [Signal Chain & Workflow](#3-signal-chain--workflow)
4. [Why This Is Not Circular Logic](#4-why-this-is-not-circular-logic)
5. [What Happens Next (The Manual Mix Phase)](#5-what-happens-next-the-manual-mix-phase)
6. [Core Concepts & Practical Notes](#6-core-concepts--practical-notes)

---

## 1. Headroom vs. Incoming Balance

When opening a new set of client multitracks, mixing engineers often balance two competing goals: keeping input levels comfortable for hardware inserts and level-sensitive plugins, while holding onto the rough-mix balance that already works.

### Goal A: Predictable headroom and drive

Hardware inserts and some analog-modeled plugins (channel strips, tape machines, transformer/tube saturators, and certain compressors) respond differently depending on input level.

`-18 dBFS` RMS (`--target_rms -18`) is the default starting point — roughly corresponding to `0 VU` on a common `-18 dBFS` sine converter calibration (noting that mechanical VU ballistics and standard vs. AES17 dBFS conventions differ by a few dB on real program material) — and it can be adjusted to match your workflow. Some engineers prefer `-14 dBFS` or higher to drive plugins harder; others prefer more headroom. Many modern plugins (clean EQs, reverbs, delays, modern dynamics, and auto-calibrated emulations) are largely indifferent to nominal input level, so this is not presented as a requirement for every plugin to work.

Even when a plugin does not require a specific calibration, starting in a conservative range is low-risk: it preserves headroom, reduces unexpected overs, and keeps threshold and drive controls in a familiar part of their travel.

Practical limitation:
- Insert chains have multiple stages, and each stage can have its own preferred operating level. SessionPrep sets a consistent starting level entering the first insert on each track — and, for Pro Tools and DAWproject mix templates, recursively at each downstream insert-bearing bus stage (see §3.1) — while you still trim between serial plugins inside an insert chain as needed.

Three ways input level can matter in practice:

1. Non-linear response: Analog gear and software models (channel strips, 1176-style compressors, tape machines) do not react linearly to level. Many are calibrated around a nominal reference (commonly `-18`, `-20`, or `-14 dBFS = 0 VU`), with saturation and compression increasing as levels climb.
2. Calibration mismatch: If a client exports a synth peaking near `0 dBFS` and you drop a strictly calibrated analog model on the track, it may hear a much hotter signal than expected, changing tone or saturation unintentionally unless you trim the input first.
3. Program-dependent dynamics: Feeding a compressor 20 dB lower than expected can leave threshold controls near the bottom of their range or change how quickly the detector engages.

### Goal B: Keeping the incoming balance

Clients and producers have often listened to the rough mix for weeks and grown attached to its relative balance — how prominent the kick is, how tucked the backing vocals sit, or how quiet a percussion layer feels.

- Flattening every track to one technical target discards that balance, meaning you spend the start of the mix rebuilding proportions that were already approved.
- Note that preserving file-level balance reproduces the rough mix only when multitracks were exported post-fader. When multitracks were printed pre-fader at unity, inverse faders simply reproduce the raw unity import while track inserts still see calibrated levels.

### Putting both together

Doing this by hand — adjusting clip gain on forty tracks by eye and counter-adjusting each track fader to match — works well, but takes repetitive time before the actual mix starts.

SessionPrep automates that starting pass in an analysis-first workflow:

- Dry-run / Phase 2 analysis: Audits the session for technical issues and computes proposed gains and inverse fader offsets without touching source files.
- DAW Transfer / Execute (`-x`): Applies track-level gain ahead of your first insert (as native Pro Tools Clip Gain, DAWproject Slot 1 VST3 Trim or Clip Gain, or optional prepared WAV copies) and pairs it with the opposite fader offset to keep the incoming file-level balance intact. On Pro Tools and DAWproject templates with bus routing, it extends that same two-level idea down the bus hierarchy (see §3.1). `sessionprep.json` also remains available for custom scripts.

---

## 2. Peak-Capped RMS Normalization

Single-target normalizers apply one rule to every track: normalizing everything to an RMS or loudness target can push sharp drum transients past `0 dBFS`, while normalizing everything to a peak ceiling leaves spiky drums and steady vocals feeding plugins at very different average levels.

### Calibration note

`-18 dBFS` RMS is a conservative default, not a universal rule:

- Many modern plugins (clean EQs, reverbs, most stock DAW plugins) behave consistently across a wide range of input levels.
- Some analog-modeled plugins auto-calibrate internally, making exact nominal level less critical.
- Other hardware inserts and analog-modeled chains remain noticeably level-dependent.

Targets are therefore adjustable in Preferences, Session Config, or the CLI:

- `--target_rms` (default `-18.0 dBFS`): operating unweighted RMS target (anchored to gated loud sections)
- `--target_peak` (default `-6.0 dBFS`): sample-peak ceiling (`target_rms <= target_peak`)
- `--max_gain_db` (default `+24.0 dB`, range `0–36 dB`): automatic boost cap
- `--force_peak <regex>`: optional regex for tracks that should always target the peak ceiling (e.g. `kick|snare|tom`)

If your chain consists mostly of modern wide-headroom plugins, you can run hotter (for example `--target_rms -14 --target_peak -3`). Even with well-chosen targets, section-to-section macro dynamics still benefit from manual clip gain or automation during mixing.

### The continuous Peak-Capped RMS rule

SessionPrep applies a single volume change — with no compression, limiting, or saturation — using one continuous rule across every track:

```text
gain_db = min(target_rms - rms_anchor_db, target_peak - sample_peak_db, max_gain_db)
```

At the default targets (`-18 dBFS` RMS / `-6 dBFS` Peak), the crossover sits at 12 dB of effective crest (`peak - rms_anchor`):

- Peak-governed (`Auto (Peak)`): High-crest sources (uncompressed kicks, snares, percussion, or sharp spikes with effective crest ≥ 12 dB) hit `--target_peak` (`-6 dBFS`) first, preserving clean transient headroom. Exact ties within `1e-9 dB` resolve deterministically to Peak.
- RMS-governed (`Auto (RMS)`): Sustained instruments (vocals, bass, 808s, guitars, synths, pads) and dense compressed drum loops (effective crest < 12 dB) hit `--target_rms` (`-18 dBFS`) first while peaks stay below `-6 dBFS`.
- Noise Floor hold (`≤ -70.0 dBFS` peak): Silent tracks, room tone, and low-level dither hold at `0.0 dB` (`Noise Floor`) so quiet stems never wind up.
- Explicit overrides: Per-track `Peak` mode (or `--force_peak`) targets the peak ceiling when peak-sensitive drum processing (gates, transient shapers, fast compressors) expects consistent peaks; per-track `RMS` mode ignores the peak ceiling (useful when a single isolated plosive caps an otherwise quiet vocal) and triggers lazy oversampled true-peak (`dBTP`) warnings whenever the post-gain sample peak exceeds `-5.5 dBFS`.

### Governing peak & next-highest peak (`±100 ms`)

To help distinguish a single vocal plosive from a consistently hot kick drum, SessionPrep reports both the global sample peak (with a clickable timestamp) and the next-highest distinct peak outside a stereo-linked `±100 ms` exclusion window (`—` when no non-zero sample falls outside `±100 ms`). A large gap (for example `-3.6 dBFS` vs. next `-12.4 dBFS`) points to an isolated outlier worth riding with clip gain or an `RMS` override; a tight gap confirms that hits consistently reach the ceiling.

---

## 3. Signal Chain & Workflow

This section summarizes the signal flow SessionPrep targets in a typical DAW (Pro Tools, Fender Studio Pro, Cubase, Bitwig Studio, Logic, Reaper, Ableton).

In the CLI, the workflow runs in two steps: dry-run analysis first (read-only), then optional execute mode (`-x`) to write prepared files and reports. In the GUI, an optional Phase 1 Track Layout step precedes Phase 2 Analysis & Preparation and Phase 3 DAW Transfer.

The channel signal path is a chain rather than one gain knob:

![Channel Signal Chain](diagrams/signal-chain.png)

### 3.1 Recursive Multi-Stage Bus Gain Staging (Pro Tools & DAWproject)

Calibrating leaf tracks solves gain structure at the top of individual channels, but because each track fader restores the incoming balance, summing tracks into subgroups, stems, and a mix bus reintroduces level spread:

- A quiet two-track vocal or bass subgroup can still arrive well below `-18 dBFS` RMS, barely moving a bus compressor.
- A dense drum stem or full mix bus summing dozens of tracks can easily exceed `-6 dBFS` peak or `0 dBFS` pre-fader, over-driving bus inserts.

Conceptually, this works like Automatic Delay Compensation (ADC) for static gain structure: each track and insert-bearing bus gets the pre-insert trim its chain expects, paired with an inverse post-insert fader so every path from leaf track to Mix Bus accumulates the same net linear gain. Two differences from latency compensation explain why this runs offline:

1. Signed local cancellation: Unlike latency (which is always positive and must be padded on parallel branches), gain in dB can be cancelled locally (`+g` pre-insert, `-g` at the bus fader = `0.0 dB` net per intermediate bus).
2. Waveform-dependent summing: Combined Peak and RMS at a bus depend on actual time-domain waveform overlap and phase across the full song, not static per-track numbers, and standard plugins cannot inspect the template routing graph or write native Clip Gain and Track/Bus Faders.

For both Pro Tools and DAWproject mix templates, SessionPrep reconstructs the template's routing DAG (`Audio → Routing Folders → Subgroup/Stem Busses → Mix Bus → Master`), sums the time-aligned, gain-adjusted Main Output audio in `float64` topological order (modeling mono and stereo tracks/busses, pan law, mono/stereo adaptation, mutes, and VCAs; `>2ch` tracks use channels 1–2), and applies the same Peak-Capped RMS rule at each summing stage:

![Recursive Multi-Stage Peak-Capped RMS Gain Staging](diagrams/multi-stage-gain-staging.png)

Key invariants and boundaries:

- Balance preservation across unequal bus depths & headroom convergence: In balance-preserving trim-plus-fader modes, each intermediate staged bus cancels its pre-insert trim against its post-insert fader (`(pre_insert_trim - active_template_trim) + (bus_fader - template_fader) ≈ 0`), keeping parallel branches of different depths aligned within quantization tolerance (`±0.15 dB` verified by the Signal Flow balance validator, with plugin-step and `0.1 dB` fader rounding residuals propagated downstream). Phase 2's `fader_headroom_db` manages leaf-track fader ceiling headroom; if an intermediate bus would exceed the DAW's fader ceiling (`+12.0 dB` on Pro Tools, configurable `fader_ceiling_db` defaulting to `+6.0 dB` on DAWproject) or trim floor, the Signal Flow solver iteratively shifts all leaf faders down equally (`leaf_fader_shift_db`, up to 4 passes, flagging `unconverged` if clamping persists). In unity-fader modes (`clip_gain_unity` / `trim_unity`), pre-insert trims are applied while leaving faders at unity (and the terminal Mix Bus can also boost sparse arrangements). On Pro Tools templates without trim plugins, the `fader_only` bus fallback adjusts bus faders without local trim cancellation and therefore shifts relative branch balance.
- Initial linear estimate & model boundaries: Even when balance invariance holds at session open, bus levels and pre-insert trims are initial linear estimates rather than fixed post-mix targets. They assume unity pass-through for unsimulated active inserts (flagged in the Signal Flow UI), exclude all sends (both post-fader FX sends and pre-fader sends), and reflect initial fader positions — once you move faders or dial in EQs and compressors, downstream bus levels will naturally change. Active pre-fader sends tap after pre-insert gain and before the inverse fader and are flagged explicitly in the Signal Flow balance validator.
- Pure summing folders vs. insert-bearing busses: Zero-insert summing folders feeding downstream trimmed busses remain at `0.0 dB` unity. Automatic Slot A / Slot 1 trim insertion targets intermediate insert-bearing Aux busses and the terminal Mix Bus; intermediate Routing Folders are trimmed when they already carry a supported Slot A / Slot 1 trim plugin or act as the terminal bus. In balance-preserving modes, the terminal Mix Bus applies an attenuate-only trim (capped at its active template trim, `0.0 dB` on unity templates) while keeping its template fader untouched; post-terminal serial Mix Busses (such as mastering or metering chains) and `Master` remain untouched.
- Supported pre-insert trim plugins & slot safety: SessionPrep supports Avid Trim (Pro Tools, `+6 dB` mode: `-144` to `+6 dB`), DMG Audio TrackControl (Pro Tools AAX / DAWproject VST3: `-200` to `+18 dB`), and Process.Audio Protility (Pro Tools AAX / DAWproject VST3: `-60` to `+24 dB`). Existing supported Slot A / Slot 1 trims are patched in place and never overwritten. On templates using Slot A / Slot 1 trim staging, if a required staged bus has Slot A / Slot 1 occupied by another plugin, SessionPrep stops and reports the conflict instead of overwriting your insert or guessing; on zero-trim templates using automatic synthetic insertion, busses with an occupied first slot are left untouched (or fall back to fader-only staging on Pro Tools).

---

## 4. Why This Is Not Circular Logic

A natural question is: if you add `+4 dB` pre-insert and pull the fader down `-4 dB`, aren't you right back where you started?

No — the difference is the level reaching your inserts.

Consider a quiet synth pad sitting at `-30 dBFS`:

1. Without pre-insert staging: The signal hits an analog-modeled compressor or hardware insert at `-30 dBFS`. With the threshold in its usual range, the compressor may barely respond until you boost the input 12 dB.
2. With pre-insert staging: The pad arrives in a predictable operating range before the first insert, so thresholds and drive controls behave more consistently across tracks.
3. With the inverse fader: The track fader brings the channel back down after the inserts, preserving the incoming balance.

You hear the same relative balance at the monitors, while your inserts see healthier, more uniform levels.

---

## 5. What Happens Next (The Manual Mix Phase)

SessionPrep does not mix the song; it sets up a clean starting line. Once you open the created session (or import prepared tracks), the musical work is still yours — including riding clip gain or automation when a verse is 6 dB quieter than a chorus or an isolated syllable pokes out.

What this gives you at the start of a mix:

1. Consistent insert levels: Tracks and insert-bearing busses begin in a known operating range instead of varying wildly from file to file. Where the resulting fader offsets land close to `0 dB`, you also get finer fader resolution around unity.
2. Room for micro-dynamics: With macro track and bus levels settled, manual clip gain can focus on musical phrasing — lifting a quiet verse, taming a stray plosive, or shaping transitions.
3. A repeatable starting point: The calculated faders and trims are just an initial static baseline. From there you can automate faders, shape dynamics, and push balances freely, starting from organized, level-checked tracks rather than uneven raw exports.

---

## 6. Core Concepts & Practical Notes

### Unweighted RMS vs. LUFS & Stereo Mode (`avg` vs. `sum`)

LUFS is well suited for broadcast delivery and perceived loudness, but its K-weighting filter rolls off low bass and boosts upper midrange (roughly 9.5 dB difference between 40 Hz and 4 kHz). For gain-staging analog-modeled plugins and hardware inserts on individual multitracks (808 sub bass, kick drums, guitars, vocals), unweighted momentary RMS tracks electrical signal level directly rather than loudness weighting.

For stereo tracks, every stereo file reads 3.01 dB lower in `--stereo_mode avg` (default, half-power mean across L/R) than in `--stereo_mode sum` (full-power sum). Specifically, `avg` keeps centered stereo files aligned with mono files, while hard-panned mono material inside a stereo file reads 3.01 dB lower than the same signal in a mono file. Both modes are L↔R swap symmetric.

### AES17 Scale Convention (`dbfs_convention`)

`standard` (default) displays full-scale square-wave `0 dBFS` (`-3.01 dBFS` for a full-scale sine). `aes17` adds `+3.0103 dB` (`10 · log10(2)`) purely as a presentation offset on RMS readouts and RMS targets so a full-scale sine reads `0.0 dBFS` RMS. Sample Peak, Peak Ceiling, Next-Highest Peak, `dBTP`, clip warnings, and DC offset always remain unshifted digital dBFS, and switching `standard` ↔ `aes17` never changes gains or rendered audio.

### Explicit overrides (`Peak`, `RMS`, `--force_peak`)

Peak-Capped RMS handles most material continuously without brittle classification thresholds, while leaving two direct manual overrides when needed:

- `Peak` / `--force_peak <regex>`: Ignores `--target_rms` and targets `--target_peak` directly (useful for compressed drums feeding peak-sensitive gates, transient shapers, or fast compressors).
- `RMS`: Ignores `--target_peak` (still capped by `--max_gain_db`) so a single isolated transient or plosive does not hold down an entire vocal track. Post-gain peaks above `-5.5 dBFS` trigger lazy oversampled true-peak checks (amber `> -1.0`, red `> 0.0` dBFS/dBTP).

### Multi-mic sources and track grouping

Constant gain does not alter sample timing, so phase relationships between microphones stay intact. The practical concern is tonal or balance drift if mics on the same kit receive different gains before hitting per-channel or bus non-linearities. Grouping related tracks (e.g. kick in/out/sub, snare top/bottom, overhead pairs, backing-vocal stacks) applies the most conservative individual gain across every linked member, preserving internal balance.

In the CLI, use `--group Name:pattern1,pattern2`:

```text
--group Kick:kick,kick_sub --group OH:overhead,oh --group Toms:tom
```

Patterns support substring, glob (`*`/`?`), or exact match (suffix `$`). First match wins, and overlapping matches emit a warning.

### Windowing and anchor strategy

RMS-governed gain is computed against one representative momentary RMS value called the anchor:

1. Window: Slice the track into overlapping unweighted short-time RMS windows (default 400 ms, `round(window_ms * sr / 1000)` samples) computed via cancellation-free block suffix+prefix summation so quiet passages after loud sections retain full `float64` precision.
2. Gate: Discard windows far below the loudest window (`--gate_relative_db`, default 40 dB) so silence and long gaps on sparse tracks do not pull the anchor down.
3. Select anchor:
   - `percentile` (default, P95): Takes the 95th percentile of gated active windows — representing typical chorus or loud-section level without letting one isolated shout, pop, or bleed spike skew the whole track.
   - `max`: Takes the single loudest gated window — useful for very short single hits or sound effects where every window counts equally.
4. Use: The anchor drives `target_rms - anchor` (capped by `target_peak - peak` and `max_gain_db`) and serves as the baseline for tail exceedance flagging.

See [REFERENCE.md §3.3](REFERENCE.md#33-anchor-selection-percentile-vs-max) for a step-by-step example.

### Tail exceedances

The tail report highlights passages where momentary RMS significantly exceeds the anchor rather than listing every minor fluctuation:

- `--tail_min_exceed_db` defaults to `3.0 dB`
- `--tail_hop_ms` defaults to `10 ms`
- `--tail_max_regions` caps the number of reported regions per track

### True peaks / inter-sample peaks (ISP) and headroom

At default `Auto` or `Peak` settings (`--target_peak -6`), tracks keep at least 6 dB of sample-peak margin, so oversampled true-peak measurement is skipped lazily to keep analysis fast. Whenever an `RMS` override, manual gain edit, or higher ceiling pushes the post-gain sample peak above `-5.5 dBFS`, SessionPrep measures bounded-memory oversampled true peak (`4×` at `≤ 48 kHz`, `2×` at `< 192 kHz` including `176.4 kHz`, `1×` at `≥ 192 kHz`) on the post-repair audio:

- Amber notice: `post_peak > -1.0 dBFS` or `post_true_peak > -1.0 dBTP`
- Red warning: `post_peak > 0.0 dBFS` (over full scale into the first insert; fixed-point PCM rendering would clip) or `post_true_peak > 0.0 dBTP` (inter-sample over into oversampled plugins or DAC reconstruction)

### Pre-session workflow and automation

CLI mode defaults to read-only analysis so you can spot clipping, format/length mismatches, DC offset, or phase issues before creating a DAW session; execute mode (`-x`) optionally writes prepared copies and `sessionprep.json`. In the GUI, Phase 3 writes the prepared layout, gain staging, bus trims, and optional Strip Silence directly into a fresh Pro Tools (`.ptx`) or DAWproject (`.dawproject`) session.

### Scope limitation

A single global RMS anchor per file cannot replace musical judgment or section-level automation. Expect to ride clip gain or fader automation to shape dynamics between verses, choruses, and transitions once you begin mixing.
