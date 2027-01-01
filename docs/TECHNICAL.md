# SessionPrep — Technical Background

Every mixing engineer prepares sessions differently. Some jump straight into raw client exports and reach for a trim plugin only when a track feels too hot or too quiet. Others clip-gain every track by ear before touching a fader, normalize everything to a single loudness or peak figure, or work mostly with clean digital plugins inside a floating-point mix engine where nominal input level rarely matters for tone. All of those workflows produce great records.

SessionPrep automates **one specific, opinionated approach**, and it will not fit every mixer or every project. It is built for engineers who like starting a mix with tracks and insert-bearing busses arriving in a consistent operating range — especially when feeding analog hardware inserts or level-sensitive analog emulations — with a per-session choice to either preserve an incoming post-fader rough-mix balance or start unmixed raw multitracks cleanly with unity faders. Instead of dialing in trims and faders across dozens of tracks and busses by hand, SessionPrep handles that starting pass offline.

For exact settings, thresholds, supported plugins, and Session Assembly options, see [REFERENCE.md](REFERENCE.md). For an overview of the desktop app, see [README.md](../README.md).

---

## Table of Contents

1. [Two Competing Goals at Session Open](#1-two-competing-goals-at-session-open)
2. [Peak-Capped RMS Normalization](#2-peak-capped-rms-normalization)
3. [Track-to-Master Signal Chain](#3-track-to-master-signal-chain)
4. [How Fader Balancing Works](#4-how-fader-balancing-works)
5. [Real-World Trade-Offs & Design Choices](#5-real-world-trade-offs--design-choices)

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

SessionPrep defaults to **`-18 dBFS` RMS** (`target_rms`) with a **`-6 dBFS` peak ceiling** (`target_peak`). Neither target is hardcoded — both are session-adjustable preferences. That `-18 dBFS` default is simply a conservative starting point, roughly in the `0 VU` ballpark on a common `-18 dBFS = +4 dBu` converter calibration. Mechanical VU ballistics still differ from short-window RMS on real music, and AES17 vs. standard dBFS meters differ by `3 dB` (see [Section 5](#standard-dbfs-vs-aes17)). Raise or lower `target_rms` and `target_peak` freely if you prefer running hotter (`-14 dBFS` RMS / `-3 dBFS` Peak) or leaving extra analog headroom (`-20 dBFS` RMS / `-8 dBFS` Peak).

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
3. **Post-insert inverse fader (`-g`):** Takes that gain back after the inserts, keeping incoming file-level balance intact. Because raw inverse faders can land far above or below `0 dB` depending on how hot or quiet the incoming stems were printed, SessionPrep balances each independent stage around `0 dB` while honoring your DAW's fader ceiling and leaving immediate push-up ride room *(see [Section 4](#4-how-fader-balancing-works))*.

### Why pre-insert gain plus an inverse fader isn't circular

A fair first reaction is: *"If you add `+6 dB` before the inserts and pull the fader down `-6 dB` after them, didn't you just undo your own work?"*

At the monitor outputs, yes — intentionally. **At the insert inputs, no.**

Take a quiet synth pad sitting at `-24 dBFS` RMS:

1. **Without pre-insert staging:** The pad hits an analog-modeled compressor or hardware insert 6 dB lower than expected, barely moving the meter until you add input gain inside the plugin.
2. **With pre-insert staging:** `+6 dB` of clip gain brings the pad into a familiar operating range before the first insert.
3. **With the inverse fader:** `-6 dB` on the channel fader returns the pad to its original loudness in the mix.

You hear the same incoming balance in your speakers while your inserts see more consistent levels across tracks.

### Multi-Stage Bus Gain Staging (All Supported DAWs)

Calibrating individual tracks only solves the first stage. Because each track fader puts the original balance back into the mixer, summing tracks into subgroups, stems, and a mix bus reintroduces level spread:

- A quiet two-track vocal or bass subgroup can still arrive well below your configured `target_rms` (default `-18 dBFS`), barely touching a bus compressor.
- A dense drum stem or full mix bus summing dozens of tracks can easily arrive too hot into bus inserts or hardware.

Across all supported offline DAW targets (**Pro Tools**, **Cubase / Nuendo**, **Fender Studio Pro**, **Logic Pro**, **REAPER**, **Ardour**, and **DAWproject**), SessionPrep reads your template's real routing tree (`Audio → Folders / Stacks → Subgroup / Stem Busses → Mix Bus → Master`), sums your time-aligned mono and stereo tracks offline (honoring your template's declared pan law, mutes, and VCAs), and applies the same preference-driven Peak-Capped RMS rule (`target_rms` / `target_peak`) across every insert-bearing bus:

![Multi-Stage Peak-Capped RMS Gain Staging](diagrams/multi-stage-gain-staging.png)

Because every staged bus pairs its pre-insert trim with an inverse post-insert fader (or cancels a shared cut shift cleanly across all parallel paths), unequal routing paths stay balanced — vocals routed straight to the mix bus stay balanced against drums passing through an extra drum stem. Think of it like Automatic Delay Compensation keeping unequal paths aligned in time, applied once statically to gain before you mix.

Summed levels depend on how waveforms actually combine and cancel across the whole song, and track plugins cannot read a template's routing tree or set native clip gain and bus faders — which is why SessionPrep calculates this offline before you open the session.

#### Core rules & boundaries

- **Only insert-bearing busses get staged:** Pure organizational folders with no inserts stay at `0.0 dB` unity. In **Preserve Mix**, staged intermediate busses pair a pre-insert trim with a balanced post-insert fader; in **Unity**, every staged bus still receives its pre-insert trim to level the summed signal into bus inserts while keeping all bus faders at `0.0 dB`.
- **Single-pass DAW-aware fader balancing (`Preserve Mix`):** Rather than blindly yanking every fader in the session down whenever one hot track or bus approaches the ceiling, SessionPrep centers each independent routing cut around `0 dB` for your specific DAW's fader range (`+6`, `+10`, or `+12 dB`) and real control step size *(explained in [Section 4](#4-how-fader-balancing-works))*.
- **Mix bus as a clean landing pad:** In `Preserve Mix`, the terminal Mix Bus gets an attenuate-only headroom trim while its template fader stays untouched (typically `0.0 dB`), and dry Master/Stereo Out peaks are strictly protected below `-2.0 dBFS` sample peak and `-1.0 dBTP` true peak. In `Unity`, sparse Mix Bus sums can also be boosted via pre-insert trim while keeping the Mix Bus fader at `0.0 dB`. Downstream mastering/metering busses and `Master` stay untouched in both modes.
- **Never overwrites your chain:** Existing Slot A / Slot 1 trim plugins are activated, unbypassed, and adjusted in place (preserving non-gain parameters). If an unrelated plugin occupies Slot A / Slot 1 on a plugin-staged DAW, SessionPrep blocks export and tells you which bus needs clearing instead of overwriting your plugin or applying half-compensated gain. (DAWs with built-in pre-Slot-1 gain — Cubase / Nuendo Channel Strip Pre-Gain, Fender Studio Pro Channel Input Trim, and Ardour Input Trim — stage before Slot 1 and never conflict with Slot 1 plugins.)
- **Dry-path scope only:** Exact `0.00 dB` balance verification applies to the **linear dry signal path** (assuming template inserts are bypassed or unity-gain, sends excluded, and before any mix-time rides) *(see [Sends, parallel busses, and sidechains](#sends-parallel-busses-and-sidechains) below)*.

*(For supported trim plugins, DAW fader ceilings, unity-fader modes, and per-DAW options, see [REFERENCE.md §9](REFERENCE.md#9-session-assembly-pro-tools-cubase--nuendo-logic-pro-reaper-fender-studio-pro-ardour--dawproject).)*

---

## 4. How Fader Balancing Works

When **Gain Staging: Preserve Mix** is active, every track starts with a raw inverse fader (`-g`) that cancels its pre-insert gain (`+g`) so the incoming rough-mix balance stays intact. Across a real 40-track session, those raw inverse faders naturally land all over the throw:

- A clipped snare trimmed by `-9 dB` wants its fader at `+9 dB` — past the top rail of a `+6 dB` DAW (Cubase, Logic Pro, Ardour, DAWproject) and uncomfortably close to the top of a `+12 dB` DAW (Pro Tools, REAPER).
- Conversely, a session of quiet raw stems boosted by `+8` to `+14 dB` wants its faders buried down at `-8` to `-14 dB`, leaving the high-resolution area around `0 dB` unused.

Shifting every fader in a bank together by the same amount `s` dB preserves the relative mix balance (`+0.00 dB` drift between tracks) because every track gets scaled identically. The art of **fader balancing** is choosing that shift — per stage — so most of your faders land in the console's fine-resolution sweet spot near `0 dB` while respecting your DAW's physical fader ceiling and keeping immediate upward ride room.

SessionPrep solves this in three plain-English building blocks:

1. **A smooth asymmetric centering curve** (*Huber-derived asymmetric loss*) that puts the main body of your tracks near `0 dB` without getting hijacked by outliers.
2. **Constraint solving & DAW control-grid rounding** that guarantees every trim, fader ceiling, peak/true-peak safety cap, and host quantization step stays exact.
3. **Topological cuts** that let Tracks and Subgroups/Stems center independently whenever your routing graph allows it — and automatically lock together whenever a bypass path couples them.

### 4.1 Ride-Room Profiles & the Huber-Derived Asymmetric Loss Function

Different DAWs give you different amounts of upward fader travel above `0 dB`:

| DAW Fader Ceiling | `Balanced — 60% Reserve` *(default)* | `Extra Room — 70% Reserve` | `Max Resolution — 50% Reserve` |
|---|---|---|---|
| **+6 dB** *(Cubase / Nuendo, Logic Pro, Ardour, DAWproject)* | `3.6 dB` room (`T_bulk = +2.4 dB`) | `4.2 dB` room (`T_bulk = +1.8 dB`) | `3.0 dB` room (`T_bulk = +3.0 dB`) |
| **+10 dB** *(Fender Studio Pro)* | `6.0 dB` room (`T_bulk = +4.0 dB`) | `7.0 dB` room (`T_bulk = +3.0 dB`) | `5.0 dB` room (`T_bulk = +5.0 dB`) |
| **+12 dB** *(Pro Tools, REAPER)* | `7.2 dB` room (`T_bulk = +4.8 dB`) | `8.4 dB` room (`T_bulk = +3.6 dB`) | `6.0 dB` room (`T_bulk = +6.0 dB`) |

Instead of forcing one fixed headroom number onto both a `+6 dB` Cubase console and a `+12 dB` Pro Tools console, **Ride-Room Profiles** (`fader_headroom_mode`, defaulting to `Balanced — 60% Reserve`) automatically pick a practical bulk ceiling `T_bulk` for the active DAW (and you can still switch to `Custom (dB)` to enter an exact `Custom headroom (dB)`).

Now imagine choosing one shift `s` for a bank of 40 tracks (where linked multi-mic groups count as **one** logical unit so a 6-mic drum kit doesn't outvote your lead vocal):

- **Why a simple average fails:** One quiet shaker at `-20 dB` pulls the mean downward, dragging your core drums, bass, and vocals out of the sweet spot.
- **Why a simple median fails:** A pure median has flat ties (any shift between two middle faders looks equally good, giving no smooth pull toward `0 dB`) and treats pushing faders dangerously close to the top rail the same as sitting comfortably just below `0 dB`.
- **How the Huber-derived asymmetric loss works:** Picture placing each fader inside a smooth, 4-segment piecewise-quadratic valley centered at `0 dB`:
  - **Near `0 dB` (between `-6 dB` and the upper knee `s = max(0.5, min(C / 2, 6.5))` dB):** The penalty curves smoothly around `0 dB` with a gently steeper upward side than downward side, pulling the main cluster of faders into the high-resolution sweet spot with a unique, well-defined optimum.
  - **Deep below `-6 dB` (very quiet layers):** Below `-6 dB`, the curvature drops to `8%` of the lower-bowl slope (`m_0 = 0.08 * m_1`). Quiet layers still keep a gentle deterministic tie-breaking pull, so a quiet tambourine at `-18 dB` cannot yank 35 other faders across the console.
  - **High above `+s` (approaching the DAW rail):** Above the upper knee `+s`, the wall steepens by `2.5×` (`m_3 = 2.5 * m_2`) so faders strongly resist crowding the top of the throw.
  - **Bidirectional centering:** Because the valley pulls from *both* sides, SessionPrep doesn't only pull hot sessions down — if a whole bank of quiet stems would otherwise sit way down at `-10 dB` with unused headroom above it, the solver shifts the bank **up** into the `0 dB` sweet spot (as long as every ceiling and safety limit allows it).

Signal Flow summarizes the result as **Taper Health** over eligible logical units — showing the **median fader (`Med`)**, **mean absolute distance from unity (`Mean |f|`)**, the **percentage of active units in the comfort band (`-6.0 dB` to `+T_bulk`)**, and the active **outlier count** separately.

### 4.2 Constraint Solving, Outlier Protection & DAW Control Grids

Centering a bank would be trivial if faders and trims had infinite range. Real sessions have hard boundaries that interact:

1. **Bulk & outlier fader limits (`P100` / `P95` / `P90`):** Bulk tracks must stay at or below `T_bulk`. Under `P95` *(default)* or `P90`, the hottest 5% or 10% of logical units (plus any track or eligible bus you toggle with the **`Outlier`** checkbox in Signal Flow) may sit in the upper outlier band up to `T_out` (leaving `fader_outlier_headroom_db`, default `2.0 dB`, below the DAW rail).
2. **Bounded outlier peak relaxation:** If an outlier's inverse fader would still exceed `T_out`, and **Allow bounded peak relaxation for outliers** is on (non-destructive DAW sessions), SessionPrep eases that outlier's peak-capped pre-insert cut by just enough to fit — while strictly obeying fixed safety ceilings regardless of how aggressive your preferences are:
   - **Unrestricted tier** (outlier tracks, pure-outlier buses, and insert-free mixed summing folders/buses): sample peak `<= min(-2.0, target_peak + 4.0) dBFS`, RMS `<= target_rms + 3.0 dB`, max relaxation `+4.0 dB`
   - **Protected tier** (intermediate mixed buses with active non-trim inserts, unless locked to `0 dB` by **Strict bus protection**): sample peak `<= min(-3.0, target_peak + 3.0) dBFS`, RMS `<= target_rms + 1.5 dB`, max relaxation `+1.5 dB`
   - Verified oversampled true peak `<= -1.0 dBTP` across all tiers (failing closed to `<= -5.5 dBFS` sample peak if true peak cannot be verified), and cuts are never turned into boosts
3. **Post-fader headroom shift (`fader_post_headroom_enabled`, default on; `fader_post_max_peak_db`, default `-1.0 dBFS`):** Even when every track hits its inserts cleanly at `-6 dBFS`, a hot 32-bit float stem (for example, a `+1.0 dBFS` vocoder) paired with a positive inverse fader can still read above `0 dBFS` on a post-fader channel meter. When enabled, SessionPrep caps each non-terminal cut's shift (`C0` tracks and intermediate buses, including auto and manual outliers) so no active post-fader sample peak exceeds your configured post-fader ceiling — leaving Pre-Fader Targets (`target_peak`, `target_rms`) and `0.00 dB` dry relative mix balance unchanged while downstream bus pre-insert trims automatically absorb the upstream cut shift. If a physical downstream trim boost rail (such as `+12 dB` on Avid Trim) or fader floor prevents shifting a cut all the way down, SessionPrep preserves your pre-insert targets and `0.00 dB` mix balance, relaxes only that cut's post-fader shift to the tightest feasible rail bound, and discloses the exact rail limit in Signal Flow.
4. **Hardware/plugin trim limits & dry-output safety:** Every trim plugin has real gain limits (for example, Avid Trim caps at `+12.0 dB`, Ardour Input Trim at `±20.0 dB`), and dry Master / Stereo Out peaks stay strictly bounded below `-2.0 dBFS` sample peak and `-1.0 dBTP` true peak (with `-1.0 dBFS` protection on integer stem-print taps).

**Two-stage constraint solving:**

- **Fast independent solve:** When no downstream trim, fader ceiling, or safety limit collides across cuts, each independent cut minimizes its Huber-derived loss directly over its feasible interval in microseconds.
- **Coupled active-set KKT solve:** Whenever two cuts push against a shared constraint — such as a tight Avid Trim `+6 dB` limit on a subgroup, a named anchor track, or a hot dry Mix Bus — SessionPrep switches cleanly to a deterministic coupled solver that optimizes all cuts simultaneously while honoring every inequality constraint strictly.

**Host control-grid quantization (exact DAW steps):**

DAWs do not store infinite-precision numbers: each host snaps clip/region gains, trims, and faders onto finite control steps (e.g. `0.1 dB` steps for Logic Pro Region Gain and `0.01 dB`–`0.1 dB` steps for bus trims and faders). After solving the continuous optimum, SessionPrep snaps each pre-insert control and fader onto your target DAW's real control grid and transfers any sub-step rounding residual onto the paired fader so dry mix balance stays exact (`0.00 dB` drift). Signal Flow keeps **outlier relaxation**, **grid rounding**, **ride-room shortfall**, and **dry balance spread** separated so you always know why any single number moved.

### 4.3 Topological Cuts (Why Multi-Bus Mixes Can Center Independently)

In a DAW mixer, we naturally think in **visual tiers**: Audio Tracks (`TIER 0`), Folders (`TIER 1`), Subgroups/Stems (`TIER 2`), and Mix Bus (`TIER 3`). For fader balancing, however, what matters is the **routing graph** — specifically its **topological cuts**.

A **topological cut** (`C0`, `C1`, `C2`, …) is a clean boundary across your active routing tree that every active audio signal crosses exactly once on its way to the Master bus:

```text
  [ Audio Tracks ]  ──( Cut C0 )──►  [ Folders / Subgroups ]  ──( Cut C1 )──►  [ Stems / Mix Bus ]  ──►  Master
```

- **Why independent cuts work:** Inside a 64-bit floating-point DAW mixer, shifting every fader on `Cut C0` by `+3.0 dB` and shifting every receiving pre-insert trim on the next stage by `-3.0 dB` cancels out to an exact `0.00 dB` change at the Master output — *and* keeps every insert input at its exact Peak-Capped RMS target! That means your **Audio Track faders (`C0`)** can center comfortably around `0 dB` independently of your **Subgroup/Stem bus faders (`C1`)**, instead of forcing a single compromise shift across the whole console.
- **When bypass paths lock cuts (`Lock`):** Real mix templates are rarely symmetric pyramids. Imagine Drums routed through an extra stem bus (`Kick → KIK → cKIK → ALLDRM → MIX 1`) while Vocals route directly (`Vocal → VOX → cVOX → MIX 1`), bypassing `ALLDRM`. If you shifted `ALLDRM` alone without moving `cVOX`, you would tilt the Drum-to-Vocal balance. SessionPrep automatically analyzes the active leaf-routed subgraph, detects bypass edges that skip a layer, and collapses coupled layers into a shared locked cut (`C1·Lock`). Every signal path from Track to Master still receives the exact same total dry gain (`0.00 dB` balance spread).
- **Seeing cuts in Phase 3 Signal Flow:** Both the **Signal Flow Table** (via the **`Cut`** pill column `C0`, `C1`, `C1·Lock`, `Term`) and the **Graph View** (via the interactive **`Topological Cuts:`** legend strip and node hover popovers) show which cut each track or bus belongs to, how much that cut shifted, and which buses belong together when you hover or click a cut pill.

---

## 5. Real-World Trade-Offs & Design Choices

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
