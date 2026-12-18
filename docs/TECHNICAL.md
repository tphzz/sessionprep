# SessionPrep — Technical Background

Every mixing engineer prepares sessions differently. Some jump straight into raw client exports and reach for a trim plugin only when a track feels too hot or too quiet. Others clip-gain every track by ear before touching a fader, normalize everything to a single loudness or peak figure, or work mostly with clean digital plugins inside a floating-point mix engine where nominal input level rarely matters for tone. All of those workflows produce great records.

SessionPrep automates **one specific, opinionated approach**, and it will not fit every mixer or every project. It is built for engineers who like starting a mix with tracks and insert-bearing busses arriving in a consistent operating range — especially when feeding analog hardware inserts or level-sensitive analog emulations — with a per-session choice to either preserve an incoming post-fader rough-mix balance or start unmixed raw multitracks cleanly with unity faders. Instead of dialing in trims and faders across dozens of tracks and busses by hand, SessionPrep handles that starting pass offline.

For exact settings, thresholds, supported plugins, and Session Assembly options, see [REFERENCE.md](REFERENCE.md). For an overview of the desktop app, see [README.md](../README.md).

---

## Table of Contents

1. [Two Competing Goals at Session Open](#1-two-competing-goals-at-session-open)
2. [Peak-Capped RMS Normalization](#2-peak-capped-rms-normalization)
3. [Track-to-Master Signal Chain](#3-track-to-master-signal-chain)
4. [Real-World Trade-Offs & Design Choices](#4-real-world-trade-offs--design-choices)

---

## 1. Two Competing Goals at Session Open

Imagine opening forty client multitracks for a new mix. The kick peaks near full scale, a quiet synth pad or tambourine barely moves the meter, yet the rough mix already has a vibe the artist and producer love.

Engineers who care about nominal input levels tend to juggle two goals that pull against each other:

### Goal A: Comfortable levels into inserts and hardware

Modern DAWs have vast internal floating-point headroom, and linear processors (clean EQs, filters, delays, and non-saturating reverbs) behave identically across a wide range of input levels. If that describes most of your chain and you don't mind chasing compressor thresholds by hand, static gain staging is mostly about meter comfort rather than sound.

Input level tends to matter in three situations:

1. **Hardware inserts:** Driving D/A converters too hot risks clipping the converter or downstream outboard gear; feeding them 25 dB too low pushes signals down toward the analog noise floor.
2. **Level-sensitive analog emulations:** Channel strips, tape machines, transformer/tube models, and vintage-style compressors modeled around a nominal reference (often `-18`, `-20`, or `-14 dBFS = 0 VU`) react non-linearly as level rises. Dropping one onto a synth printed near `0 dBFS` can saturate much harder than intended unless you trim the input first.
3. **Usable control travel:** Feeding a compressor 20 dB quieter or hotter than expected can leave thresholds or drive knobs sitting in awkward corners of their range.

SessionPrep defaults to **`-18 dBFS` RMS** with a **`-6 dBFS` peak ceiling**. That `-18 dBFS` figure is simply a conservative starting point — roughly in the `0 VU` ballpark on a common `-18 dBFS = +4 dBu` converter calibration. Mechanical VU ballistics still differ from short-window RMS on real music, and AES17 vs. standard dBFS meters differ by `3 dB` (see [Section 4](#standard-dbfs-vs-aes17)). Both targets are adjustable if you prefer running hotter (`-14 dBFS`) or leaving extra headroom (`-20 dBFS`).

> **Practical limit:** Insert chains often have several plugins in series, and each stage can change level. SessionPrep sets a predictable starting level entering the *first* insert on each track and insert-bearing bus; gain staging between serial plugins stays in your hands.

### Goal B: Holding onto the incoming balance

Clients and producers have often lived with their rough mix for weeks. How forward the vocal sits, how heavy the kick feels, or how tucked a percussion layer is may already be half-approved. Normalizing every track to one flat level erases those proportions, forcing you to rebuild a balance you already had.

**Pre-fader vs. post-fader multitracks (`Gain Staging: Preserve Mix`, `Unity`, or `Off`):** Preserving incoming file-level balance reproduces the rough mix's static level balance *only* when multitracks were exported post-fader (dry multitracks still omit automation, FX returns, and master-bus processing). If you audition the tracks together in Phase 1 and hear that the client exported raw pre-fader files with no rough balance worth keeping, inverse faders would only scatter your faders to reproduce an arbitrary raw print. Flipping the session to **Gain Staging: Unity** keeps full Peak-Capped RMS pre-insert leveling, linked multi-mic groups, and Slot A / Slot 1 bus Trim leveling intact, while leaving all track and bus faders cleanly at `0.0 dB` so you can build your balance from unity with every insert already in its sweet spot. If you want to transfer tracks with zero automatic gain staging (`0.0 dB` pre-insert and `0.0 dB` faders) while keeping Phase 2 diagnostics, unity-gain corrective repairs, Strip Silence, and template routing, choose **Gain Staging: Off**.

---

## 2. Peak-Capped RMS Normalization

Before settling on a method, it helps to look at the trade-offs of simpler approaches:

- **Clip-gaining by ear:** Musical and flexible, just slow across large track counts.
- **Peak normalization alone:** Safe against overs, but spiky drums and dense vocals end up feeding plugins at very different average levels.
- **Loudness or RMS normalization alone:** Brings average levels together, but can push sharp drum transients past `0 dBFS` into inserts or hardware.

### One continuous rule

SessionPrep applies a single static volume change per track — **no compression, limiting, or saturation** — using one rule:

```text
gain = min(target_rms - rms_anchor, target_peak - sample_peak, max_gain)
```

In plain English: calculate the gain needed to reach your RMS target, calculate the gain needed to reach your peak ceiling, cap any boost at `max_gain` (`+24 dB` by default), and take whichever produces the **lowest gain** (smallest boost or largest cut).

Rather than taking one whole-track average (which silence or quiet verses on a sparse tambourine or bridge guitar would drag way down), SessionPrep ignores near-silent gaps, measures short active slices, and anchors by default on **P95** — the level 95% of active audio sits at or below. That lets louder musical sections like choruses set the gain without letting one isolated shout or mic bump hijack the whole track, while the peak ceiling still protects the entire file. On RMS-governed tracks, brief loud bursts rising noticeably above that anchor are flagged so you can ride them later with clip gain or automation.

At the default targets (`-18 dBFS` RMS and `-6 dBFS` Peak), the crossover sits at **12 dB of effective crest** (peak minus RMS anchor):

- **Peak-governed:** High-crest sources — uncompressed kicks, snares, percussion, raw dynamic vocals, or tracks with sharp spikes — hit the `-6 dBFS` peak ceiling first, keeping clean transient headroom.
- **RMS-governed:** Sustained sources — controlled/compressed vocals, bass, 808s, guitars, synths, pads, or dense drum loops — hit the `-18 dBFS` RMS target first while peaks stay below `-6 dBFS`.
- **Noise-floor hold:** Effectively silent tracks, room tone, or low-level dither peaking at or below `-70 dBFS` stay at `0.0 dB` so quiet noise never gets boosted.

### Staying in control: overrides and outlier peaks

No single automatic rule fits every track, so every decision stays editable:

- **Per-track Peak override:** Targets the peak ceiling directly — useful for dense or clipped one-shots, SFX, or heavily processed hits where you want peaks aligned to `-6 dBFS` instead of pulled down by the RMS target.
- **Per-track RMS override:** Ignores the peak ceiling (still respecting the boost cap) when one stray plosive or pop would otherwise hold down an entire vocal — plan to clip-gain that spike in the DAW and check peak and true-peak headroom so it doesn't clip a DAC or fixed-point render.
- **Skip:** Leaves a track untouched at `0.0 dB` (handy for references, click tracks, or stems you already staged).
- **Spotting stray spikes:** SessionPrep compares each track's highest peak against its next-highest distinct peak elsewhere in the file — a wide gap reveals one isolated transient holding the track back, while a tight gap confirms hits consistently reach that level.

*(For anchor window size, gating thresholds, and Max-window mode for one-shots or SFX, see [REFERENCE.md §3](REFERENCE.md#3-analysis-metrics-stage-b).)*

---

## 3. Track-to-Master Signal Chain

A channel in a DAW is a chain of stages, not one volume knob:

![Channel Signal Chain](diagrams/signal-chain.png)

1. **Pre-insert gain (`+g`):** Clip gain, a first-slot trim plugin, or rendered working copies bring the track into its operating range before the first insert.
2. **Insert chain:** Plugins and hardware inserts see a consistent nominal level.
3. **Post-insert inverse fader (`-g`):** Takes that gain back after the inserts, keeping incoming file-level balance intact. If a very hot track (say `-10 dB` pre-insert) would push its inverse fader too close to — or above — the DAW's fader ceiling, SessionPrep shifts every track fader down together by the same amount to preserve balance and leave push-up headroom.

### Why pre-insert gain plus an inverse fader isn't circular

A fair first reaction is: *"If you add `+6 dB` before the inserts and pull the fader down `-6 dB` after them, didn't you just undo your own work?"*

At the monitor outputs, yes — intentionally. **At the insert inputs, no.**

Take a quiet synth pad sitting at `-24 dBFS` RMS:

1. **Without pre-insert staging:** The pad hits an analog-modeled compressor or hardware insert 6 dB lower than expected, barely moving the meter until you add input gain inside the plugin.
2. **With pre-insert staging:** `+6 dB` of clip gain brings the pad into a familiar operating range before the first insert.
3. **With the inverse fader:** `-6 dB` on the channel fader returns the pad to its original loudness in the mix.

You hear the same incoming balance in your speakers while your inserts see more consistent levels across tracks.

### Multi-Stage Bus Gain Staging (Pro Tools & DAWproject)

Calibrating individual tracks only solves the first stage. Because each track fader puts the original balance back into the mixer, summing tracks into subgroups, stems, and a mix bus reintroduces level spread:

- A quiet two-track vocal or bass subgroup can still arrive well below `-18 dBFS` RMS, barely touching a bus compressor.
- A dense drum stem or full mix bus summing dozens of tracks can easily arrive too hot into bus inserts or hardware.

For Pro Tools and DAWproject templates, SessionPrep reads your template's routing tree (`Audio → Routing Folders → Subgroup/Stem Busses → Mix Bus → Master`), sums your time-aligned mono and stereo tracks offline (respecting your mono-to-stereo pan law, mutes, and VCAs), and applies the same Peak-Capped RMS rule at each summing stage:

![Multi-Stage Peak-Capped RMS Gain Staging](diagrams/multi-stage-gain-staging.png)

Because every staged bus cancels its own trim on its own fader, unequal routing paths stay balanced — vocals routed straight to the mix bus stay balanced against drums passing through an extra drum stem. Think of it like Automatic Delay Compensation keeping unequal paths aligned in time, applied once statically to gain before you mix.

Summed levels depend on how waveforms actually combine and cancel across the whole song, and track plugins cannot read a template's routing tree or set native clip gain and bus faders — which is why SessionPrep calculates this offline before you open the session.

#### Core rules & boundaries

- **Only insert-bearing busses get staged:** Pure organizational folders with no inserts stay at `0.0 dB` unity. In **Preserve Mix**, staged intermediate busses get a pre-insert first-slot trim paired with an inverse bus fader; in **Unity**, every staged bus still receives its pre-insert first-slot trim to level the summed signal into bus inserts while keeping all bus faders at `0.0 dB`.
- **Shared headroom shift (`Preserve Mix`):** If any track or inverse bus fader would encroach on the DAW's fader ceiling, a uniform shift pulls all track faders down together — lowering the level hitting every bus (and its inverse bus fader) while keeping relative balance intact.
- **Mix bus as a clean landing pad:** In `Preserve Mix`, the main Mix Bus gets an attenuate-only first-slot trim while its template fader stays untouched (typically `0.0 dB`). In `Unity`, sparse Mix Bus sums can also be boosted via first-slot trim while keeping the Mix Bus fader at `0.0 dB`. Downstream mastering/metering busses and `Master` stay untouched in both modes.
- **Never overwrites your chain:** Existing first-slot trims are adjusted in place; SessionPrep never overwrites another plugin already sitting in the first insert slot.
- **Linear starting estimate only:** Offline summing assumes template inserts pass audio at unity and excludes sends and FX returns *(see [Sends, parallel busses, and sidechains](#sends-parallel-busses-and-sidechains) below)*.

*(For supported trim plugins, DAW fader ceilings, unity-fader modes, and Pro Tools fallback behavior, see [REFERENCE.md §9](REFERENCE.md#9-session-assembly-pro-tools-cubase--nuendo-logic-pro-reaper-fender-studio-pro--dawproject).)*

---

## 4. Real-World Trade-Offs & Design Choices

### Fader-throw trade-off on quiet tracks

On most consoles and DAWs, fader resolution is finest around `0 dB` and gets coarser down at `-18` to `-30 dB`. Because inverse faders preserve the incoming balance, elements that sat very quiet in the rough mix will start lower on the fader throw — especially if a shared headroom shift pulls every fader down a few dB further. That is the deliberate trade-off for holding onto a rough balance while keeping insert levels consistent; if you prefer starting with all faders near `0 dB` and rebuilding balance by hand, a unity-fader start is the cleaner fit.

### Sends, parallel busses, and sidechains

Offline bus summing models main outputs only and excludes sends, which creates two real-world caveats to keep in mind at session open:

- **Pre-fader sends** (cue feeds, pre-fader FX, or pre-fader compressor key/sidechain feeds) tap *after* pre-insert gain (`+g`) and *before* the inverse fader (`-g`), so their send level changes by `+g`.
- **Post-fader sends** (reverbs, delays, parallel drum crush busses): Linear FX keep their dry/wet ratio intact as long as their returns hit the same Mix Bus trim, **but** any shared headroom shift pulling track faders down reduces the drive hitting non-linear parallel compressors or saturating FX. Active FX returns also add extra level to downstream busses that the offline sum does not include.

### Unweighted RMS vs. LUFS

LUFS is designed for perceived broadcast loudness, so its K-weighting filter rolls off low bass and boosts upper midrange (roughly a `9.5 dB` tilt between `40 Hz` and `4 kHz`). Used on individual multitracks, that under-reads an 808 sub (pushing it hotter into analog stages) while pulling bright, sustained sources like distorted guitars or harsh synths down. When staging tracks into hardware or analog-modeled plugins, electrical signal energy matters more than perceived loudness, which short-window unweighted RMS tracks directly.

### Stereo RMS averaging vs. summing

SessionPrep defaults to averaging Left and Right power so a centered stereo track matches a mono track at the same per-channel level hitting your stereo inserts (whereas summing L+R power reads `3 dB` hotter). Note that a hard-panned signal inside a stereo file reads `3 dB` lower in average mode than on a mono track. Both modes are configurable (see [REFERENCE.md §3](REFERENCE.md#3-analysis-metrics-stage-b)).

### Standard dBFS vs. AES17

Under **standard dBFS** (SessionPrep's default), a full-scale square wave reads `0.0 dBFS` and a full-scale sine wave reads `-3.01 dBFS` RMS. Under **AES17**, RMS meters are shifted by `+3.01 dB` so a full-scale sine reads `0.0 dBFS` RMS — which is why two RMS meters calibrated to different conventions can disagree by `3 dB` on the same tone. SessionPrep can display either convention by shifting RMS readouts and targets together by `+3.01 dB`, so applied gains never change (see [REFERENCE.md §3](REFERENCE.md#3-analysis-metrics-stage-b)).

### Multi-mic sources and linked groups

A static gain change does not alter sample timing, so phase relationships between microphones stay intact. The practical risk with multi-mic recordings (kick in/out, snare top/bottom, overheads, room pairs, backing-vocal stacks) is tonal or stereo-image drift if mics on the same source receive different gains before hitting matched or non-linear inserts — or whenever you later reset faders to unity. Linking related tracks in a group applies the lowest individual gain across every member, keeping internal kit and stereo balance untouched — with the natural trade-off that quieter mics in the group (such as a snare bottom linked to a hot snare top) arrive lower into their own inserts.

*(Note: optional corrective high-pass filters are minimum-phase and do shift low-frequency phase near their cutoff — see [REFERENCE.md §4](REFERENCE.md#optional-corrective-processing) before applying them asymmetrically to one mic of a phase-locked pair.)*

### True peaks (inter-sample peaks)

At a `-6 dBFS` sample-peak ceiling, inter-sample (true-peak) clipping is rarely a practical hazard on normal material. True-peak checks become relevant when you raise the ceiling, use an RMS override, or push tracks close to `0 dBFS`, where SessionPrep checks oversampled `dBTP` so you can catch potential overs before hitting a DAC, fixed-point render, or level-sensitive limiter/clipper (see [REFERENCE.md §3.5](REFERENCE.md#35-peak-capped-rms-normalization--governing-constraint)).

### A starting line, not a mix

Once your EQs, compressors, sends, and fader rides kick in, downstream levels will naturally move — and no single static gain per track can replace musical clip-gain rides between verses, choruses, and transitions. Think of SessionPrep's numbers simply as a tidy, repeatable starting point with the broad level swings out of the way, and remember to level-match whenever you A/B against the client's rough mix.
