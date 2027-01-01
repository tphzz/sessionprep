# SessionPrep

Free, open-source, offline mix-session preparation tool for macOS, Windows, and Linux.

Every mixing engineer prepares sessions differently. SessionPrep offers one structured, adjustable workflow across three phases — organizing track layout, running technical diagnostics and optional repairs, and creating a gain-staged, color-coded, routed session from your own mix template, whether you want to preserve a post-fader rough mix or start raw multitracks cleanly with unity faders. Original client files and mix templates are never modified.

Static preflight and gain staging only — no compression, limiting, saturation, or AI mixing.

- **Download:** Standalone installers & bundles on [GitHub Releases](https://github.com/tphzz/sessionprep/releases) for Windows, macOS, and Linux *(no Python required)*
- **Input audio:** `.wav`, `.aif`, `.aiff` — mono, stereo, and multichannel *(optional recursive subfolder scan)*
- **Output:**
  - **Pro Tools (`.ptx`):** Created directly offline from `.ptxt` templates without Pro Tools open
  - **Cubase / Nuendo (`.cpr`):** Cubase / Nuendo 12+ `.cpr` mix templates or built-in zero-donor Blank Project mode — native Event Volume Clip Gain and built-in Channel Strip Pre-Gain
  - **Fender Studio Pro (`.song`):** Studio Pro 8 `.song` mix templates or built-in zero-donor Blank Project mode — native Clip Gain, built-in Channel Input Trim (`InputFX`), and stock PreSonus `Mixtool`
  - **Logic Pro (`.logicx`):** Logic Pro 12.3.1+ / 13+ mix templates or built-in Blank Project mode — native Region Gain and built-in Apple `Utility → Gain`
  - **REAPER (`.rpp`):** `.rpp` mix templates or built-in Blank Project mode — zero third-party plugins
  - **Ardour (`.ardour` / `.template`):** Ardour 7, 8, and 9 mix templates or built-in zero-donor Blank Project mode — native Region Gain and built-in Input Trim (`±20 dB`), zero third-party plugins
  - **DAWproject (`.dawproject`):** Bitwig Studio and other compatible hosts
  - **Any DAW:** Optional prepared WAVs and fader reports

## Introduction Videos

| SessionPrep in 80 Seconds — Offline Mix Prep & Multi-Bus Gain Staging | Full Walkthrough (13 min) — Gain Stage Every Track & Bus |
| :---: | :---: |
| <a href="https://www.youtube.com/watch?v=eVMNJ1YdlS8"><img width="420" alt="SessionPrep in 80 Seconds video on YouTube" src="https://img.youtube.com/vi/eVMNJ1YdlS8/maxresdefault.jpg" /></a><br>[Watch SessionPrep in 80 Seconds on YouTube](https://www.youtube.com/watch?v=eVMNJ1YdlS8) | <a href="https://youtu.be/67VqNmbIifo"><img width="420" alt="SessionPrep walkthrough video on YouTube" src="https://img.youtube.com/vi/67VqNmbIifo/maxresdefault.jpg" /></a><br>[Watch the 13-Minute Walkthrough on YouTube](https://youtu.be/67VqNmbIifo) |

## Screenshots


<table>
  <tr>
    <td width="33%" align="center">
      <a href="https://github.com/user-attachments/assets/05d18fe5-822e-4047-9294-6cb5573f7c13">
        <img width="1920" height="1080" alt="Phase 1 — Track Layout" src="https://github.com/user-attachments/assets/05d18fe5-822e-4047-9294-6cb5573f7c13" />
      </a><br><sub>Phase 1 — Track Layout</sub>
    </td>
    <td width="33%" align="center">
      <a href="https://github.com/user-attachments/assets/b72ed29a-afa7-40e7-9873-8e2430c19223">
        <img width="1920" height="1080" alt="Phase 2 — Analysis and Preparation" src="https://github.com/user-attachments/assets/b72ed29a-afa7-40e7-9873-8e2430c19223" />
      </a><br><sub>Phase 2 — Analysis &amp; Preparation</sub>
    </td>
    <td width="33%" align="center">
      <a href="https://github.com/user-attachments/assets/40f4afe0-816f-49e6-9a50-919ae58cc91b">
        <img width="1920" height="1080" alt="Phase 2 — Spectrogram and Track Repairs" src="https://github.com/user-attachments/assets/40f4afe0-816f-49e6-9a50-919ae58cc91b" />
      </a><br><sub>Phase 2 — Spectrogram &amp; Repairs</sub>
    </td>
  </tr>
  <tr>
    <td width="33%" align="center">
      <a href="https://github.com/user-attachments/assets/1a395952-9d40-46c9-b3e7-37fff6a3f938">
        <img width="1920" height="1080" alt="Phase 3 — DAW Template Assignment" src="https://github.com/user-attachments/assets/1a395952-9d40-46c9-b3e7-37fff6a3f938" />
      </a><br><sub>Phase 3 — DAW Template Assignment</sub>
    </td>
    <td width="33%" align="center">
      <a href="https://github.com/user-attachments/assets/c374a92d-f0ae-4c1d-8e1f-2474a2ca3bc1">
        <img width="1920" height="1080" alt="Phase 3 — Signal Flow Table" src="https://github.com/user-attachments/assets/c374a92d-f0ae-4c1d-8e1f-2474a2ca3bc1" />
      </a><br><sub>Phase 3 — Signal Flow Table</sub>
    </td>
    <td width="33%" align="center">
      <a href="https://github.com/user-attachments/assets/6364e47e-0192-4590-931d-15f1c1f8b8c2">
        <img width="1920" height="1080" alt="Phase 3 — Signal Flow Graph" src="https://github.com/user-attachments/assets/6364e47e-0192-4590-931d-15f1c1f8b8c2" />
      </a><br><sub>Phase 3 — Signal Flow Graph</sub>
    </td>
  </tr>
</table>

<details>
<summary>More screenshots (Session Config, Preferences &amp; Pro Tools Utils)</summary>

<table>
  <tr>
    <td width="33%" align="center">
      <a href="https://github.com/user-attachments/assets/5fb45a2b-24c1-4854-a48a-fdbe3304b641">
        <img width="1920" height="1080" alt="Phase 2 — Session Config" src="https://github.com/user-attachments/assets/5fb45a2b-24c1-4854-a48a-fdbe3304b641" />
      </a><br><sub>Phase 2 — Session Config</sub>
    </td>
    <td width="33%" align="center">
      <a href="https://github.com/user-attachments/assets/5caf9310-98a5-4f4e-957a-00e8a32c6fbd">
        <img width="1920" height="1080" alt="Preferences — Global and Presets" src="https://github.com/user-attachments/assets/5caf9310-98a5-4f4e-957a-00e8a32c6fbd" />
      </a><br><sub>Preferences — Global &amp; Presets</sub>
    </td>
    <td width="33%" align="center">
      <a href="https://github.com/user-attachments/assets/ac8042f2-bde1-4d70-9429-fcf7cd1d7288">
        <img width="1920" height="1080" alt="Preferences — Detectors and Gain" src="https://github.com/user-attachments/assets/ac8042f2-bde1-4d70-9429-fcf7cd1d7288" />
      </a><br><sub>Preferences — Detectors &amp; Gain</sub>
    </td>
  </tr>
  <tr>
    <td width="33%" align="center">
      <a href="https://github.com/user-attachments/assets/742d8b78-6197-41b9-a78b-a618f3eb1024">
        <img width="1920" height="1080" alt="Preferences — DAW Transfer" src="https://github.com/user-attachments/assets/742d8b78-6197-41b9-a78b-a618f3eb1024" />
      </a><br><sub>Preferences — DAW Transfer</sub>
    </td>
    <td width="33%" align="center">
      <a href="https://github.com/user-attachments/assets/fbef5178-84c3-4461-826a-1f06979bd892">
        <img width="1920" height="1080" alt="Pro Tools Utils — Color Picker" src="https://github.com/user-attachments/assets/fbef5178-84c3-4461-826a-1f06979bd892" />
      </a><br><sub>Pro Tools Utils — Color Picker</sub>
    </td>
    <td width="33%" align="center">
      <a href="https://github.com/user-attachments/assets/2155452f-47ea-4ca3-a4bc-7679305e3c30">
        <img width="1920" height="1080" alt="Pro Tools Utils — Track Heights" src="https://github.com/user-attachments/assets/2155452f-47ea-4ca3-a4bc-7679305e3c30" />
      </a><br><sub>Pro Tools Utils — Track Heights</sub>
    </td>
  </tr>
</table>
</details>

## The Three-Phase Workflow

SessionPrep keeps you in control at every step while automating the repetitive prep work:

### Phase 1 — Track Layout
Sort out messy client exports before analysis runs. Compare incoming and planned layouts side by side to drop silent files, collapse dual-mono stereo bounces to mono, extract the active channel from one-sided silent stereo files, split stereo files, rejoin split L/R files, merge mono doubles into stereo, and audition single or multiple selected tracks right inside the waveform view. Choose the session's **Gain Staging** mode (`Preserve Mix`, `Unity`, or `Off`) directly from the toolbar after hearing whether the incoming files carry a usable rough balance.

### Phase 2 — Diagnostics, Repairs & Track Gain Staging
- **Preflight checks, Finding Cards & Detection Triage:** Catches format/length mismatches, digital clipping, DC offset, frequency-localized stereo phase/mono fold-down issues, subsonic rumble, ultrasonic content, and outlier loud bursts — presented as clean, single-view **Detector Finding Cards** paired with detachable Help windows and a fast, detachable waveform/spectrogram viewer (defaulting to a **Logarithmic `20 Hz–20 kHz`** frequency scale with inline 2D mono-loss badges, DAW-style **Cycle/Locator loop region** playback with double-click overlay quick-loop, live click-free **Mono** fold-down, and an **8-band 48 dB/oct LR8 Mix-Band Solo/Mute** monitoring crossover). Track your review progress per finding (`Open`, `Accepted` / `Accepted (auto)`, `DAW Work`, `False Detection`) with optional notes, left-table completion indicators, Summary status filters, and a copyable **DAW Work** punch list saved inside `.spsession`.
- **Optional Track Repairs:** Engage whole-track DC removal, subsonic high-pass, or ultrasonic filtering, audition Original against Corrected audio before gain is applied, and verify that findings clear.
- **Auto-Group & Gain Staging:** Color-code tracks by instrument, quickly assign groups from a searchable, viewport-aware dropdown, link multi-mic groups so every mic shares the same gain, review or override per-track Peak-Capped RMS decisions, and optionally export prepared WAVs.

### Phase 3 — Session Assembly
- **Native Pro Tools `.ptx` creation (offline):** Reads your `.ptxt` template directly on disk (or uses built-in **Blank Pro Tools Project** mode) and writes a brand-new `.ptx` session with BWF/UMID-linked `Audio Files/` and non-destructive clip gain and faders — Pro Tools does not need to be open, and it runs on macOS, Windows, and Linux. Automates folder output routing, `No Input` clearing, Mix/Edit group creation, template VCA linking, and unused-branch cleanup.
- **Native REAPER `.rpp` creation (offline):** Works with your own `.rpp` mix templates **or** zero-setup **Blank REAPER Project** mode (auto-creating folder tracks from active SessionPrep groups). Applies native **Item Gain** (`VOLPAN`) + inverse track faders by default (zero third-party plugins), stages folder/submix buses via built-in **JSFX `utility/volume`** (or optional template VST3 TrackControl/Protility donors), copies resolved audio into `<ProjectDir>/Media/`, preserves `ISBUS` folder trees and `AUXRECV` routing, links tracks to template leaf VCAs, applies group `PEAKCOL` colors, and prunes empty folders and orphaned buses.
- **Native Cubase / Nuendo `.cpr` creation (offline):** Works cross-platform (macOS, Windows, Linux) with your own Cubase / Nuendo 12+ `.cpr` mix templates **or** zero-donor **Blank Cubase / Nuendo Project** mode (synthesized from scratch with linked Folder + Group Channel pairs auto-created from active SessionPrep groups). Applies native **Event Volume Clip Gain** + inverse track faders (up to `+12.0 dB` ceiling, `+6.0 dB` default) by default with zero track plugins, stages Group Channels (and optional audio tracks) via Cubase's built-in **Channel Strip Pre-Gain** (`±48.0 dB`, pre-Slot 1, zero insert slots consumed and never blocked by Slot 1 VST3 inserts), honors the project's declared Pan Law (`-6 / -3 / 0 dB`) and VCA / MixConsole Link Group chains, matches sample rate and bit depth automatically on clean integer templates and Blank Project mode (preserving floating-point templates untouched and falling back to polyphase SRC for mixed rates or templates with pre-existing audio), stages WAVs into `<ProjectDir>/Audio/`, auto-routes folders to linked Group Channels, links tracks to template leaf VCAs, applies `UColorSet` group colors, and resets Project Window scroll to Track #1 / Bar 1.
- **Native Fender Studio Pro `.song` creation (offline):** Works cross-platform (macOS, Windows, Linux) with your own Fender Studio Pro 8 `.song` mix templates **or** zero-donor **Blank Fender Studio Pro Project** mode (synthesized from scratch with Bus Folders auto-created from active SessionPrep groups). Applies native **Clip Gain** (`AudioEvent` `volumeCurve`) + inverse track faders (up to `+10.0 dB` ceiling) by default with zero track plugins, stages Bus Folders / Group / FX buses via Studio Pro's built-in pre-insert **Channel Input Trim** (`InputFX`, zero insert slots consumed) or stock PreSonus **`Mixtool`** (Slot 1), matches sample rate & bit depth automatically on clean templates and Blank Project mode (falling back to mastering-grade polyphase SRC only for mixed rates or templates with pre-existing audio), stages WAVs into `<ProjectDir>/Media/` with `No Input` and unstretched `tempoFollow="0"`, auto-routes nested folders to enclosing Bus Folders, links tracks to template leaf VCAs, prunes empty template folders/buses/VCAs, applies group RGB colors, and opens cleanly in Arrange view at Track #1 / Bar 1.
- **Native Logic Pro `.logicx` creation (offline):** Works cross-platform (macOS, Windows, Linux) with your own Logic Pro 12.3.1+ / 13+ `.logicx` mix templates **or** zero-setup **Blank Logic Pro Project** mode (auto-creating Summing Track Stacks from active SessionPrep groups). Applies native **Region Gain** (`0.1 dB` steps, `-30.0` to `+30.0 dB`) + exact inverse track faders (`0.00 dB` mix balance drift, zero plugins on audio tracks) by default, stages Summing Stacks and Aux buses via built-in Apple **`Utility → Gain`** (Mono & Stereo), matches the project sample rate automatically on clean templates and Blank Project mode (falling back to mastering-grade polyphase resampling only for mixed-rate tracks or templates with pre-existing audio), stages WAVs inside `<Project>.logicx/Media/Audio Files/`, reuses clean placeholder audio tracks in populated stacks, hides & powers off unused template stacks, and applies calibrated Logic Pro track colors.
- **Native Ardour `.ardour` / `.template` creation (offline):** Works cross-platform (macOS, Windows, Linux) with Ardour 7, 8, and 9 mix templates **or** zero-donor **Blank Ardour Project** mode (auto-creating `AudioBus + RouteGroup` pairs from active SessionPrep groups). Applies native **Region Gain** + inverse track faders (up to `+12.0 dB` ceiling, `+6.0 dB` default) by default with zero third-party plugins, stages `AudioBus` chains via Ardour's built-in pre-Slot-1 **Input Trim** (`±20.0 dB`, never blocked by Slot 1 LV2/VST3/AU/CLAP inserts), matches sample rate and audio format automatically on clean templates and Blank Project mode (falling back to polyphase SRC for mixed rates or templates with pre-existing audio), stages WAVs into `<ProjectDir>/interchange/<ProjectName>/audiofiles/`, links tracks to template leaf VCAs, prunes empty buses/groups/VCAs, and applies group RGB colors.
- **DAWproject export:** Audits your `.dawproject` template offline (or uses built-in **Blank DAWproject** mode), embeds audio, writes Slot 1 VST3 trims (or optional clip-gain lanes) and faders, and prunes empty folders for Fender Studio Pro, Cubase, Bitwig Studio, and other compatible hosts.
- **Non-destructive Strip Silence:** Opt-in per group (for spot mics, vocals, and intermittent tracks) with a live waveform preview, sliders, and gap-skipping playback. Pro Tools, Cubase / Nuendo, Fender Studio Pro, Logic Pro, REAPER, Ardour, and DAWproject exports keep the full audio file intact with micro-faded subclips so clip edges can always be dragged back out.
- **Signal Flow inspector & Batch Queue:** Inspect every staged bus as a table or auto-routed graph, override any bus fader, or queue multiple sessions (`.spbatch`) for unattended export.
- **Unaltered Sum Reference WAV (`File → Export Unaltered Sum…`, `Ctrl+Shift+E`):** Export a pure, unaltered `float64`-summed stereo WAV (32-bit Float default, 64-bit Float, or 24-bit PCM; auto-matching your active DAW/template mono pan law) for polarity-inverted DAW null testing or delivered rough-balance referencing — on demand from any phase, or automatically alongside every Phase 3 / Batch Mode project via `Preferences › Global › General › Reference Sum Export`.

## How the Gain Staging Works

### Track level: Peak-Capped RMS
SessionPrep applies a single static volume change per track using one continuous rule:

```text
gain = min(target_rms - rms_anchor, target_peak - sample_peak, max_gain)
```

By default it aims for `-18 dBFS` unweighted RMS (anchored to P95 of gated active audio so loud sections like choruses set the level rather than silence or one stray shout) with a `-6 dBFS` sample-peak ceiling — both adjustable. Sharp high-crest sources like drums hit the peak ceiling first; sustained tracks like controlled vocals, bass, or pads hit the RMS target first while peaks stay below `-6 dBFS`.

By default (**Gain Staging: Preserve Mix**), each track's pre-insert gain is paired with a balanced inverse post-insert fader offset — automatically centered around `0 dB` for your target DAW's fader ceiling (`+6`, `+10`, or `+12 dB`) using DAW-aware **Ride-Room Profiles** and an optional **Post-Fader Headroom Shift** (default `≤ -1.0 dBFS` across non-terminal tracks and buses so hot floating-point stems stay clean post-fader without disturbing insert targets or dry mix balance) — to keep the incoming file-level balance intact (preserving the rough mix's static balance on post-fader exports). If the multitracks were exported raw/pre-fader without a rough balance worth keeping, switch the session to **Gain Staging: Unity** in Phase 1 (or from Phase 2's Summary/File reports, or via `--unity-faders` in the CLI): SessionPrep still applies full Peak-Capped RMS pre-insert gain and linked multi-mic group gains, while leaving track and bus faders cleanly at `0.0 dB` unity. To bypass Peak-Capped RMS gain staging completely while keeping Phase 2 diagnostics, corrective repairs (`DC removal`, `Subsonic filter`, `Ultrasonic filter`), Strip Silence, and DAW session creation available, choose **Gain Staging: Off** (CLI: `--gain-staging-off`). Any track can still be overridden in Phase 2's **Gain Mode** column to Auto, Peak, RMS, or Skip.

### Multi-stage bus staging (Pro Tools, Cubase / Nuendo, Fender Studio Pro, Logic Pro, REAPER, Ardour & DAWproject)
Because track faders put the original balance back into your mixer, summing tracks into subgroups, stems, and a mix bus reintroduces level spread. SessionPrep sums your time-aligned audio offline through your template's real bus tree, applies your configured `target_rms` / `target_peak` Peak-Capped RMS targets at each insert-bearing bus, and centers each independent **topological cut** around `0 dB` in one pass — visible directly in the Signal Flow **Table** (`Cut` column & per-track/bus `Outlier` switches) and **Graph** (`Topological Cuts:` legend & hover popovers):

![Multi-Stage Peak-Capped RMS Gain Staging](docs/diagrams/multi-stage-gain-staging.png)

*Summing folders without inserts stay at unity; each insert-bearing bus gets a first-slot trim to level its summed inputs into inserts. In `Preserve Mix` mode, intermediate busses pair that trim with an inverse bus fader so unequal routing depths stay balanced while the Mix Bus gets an attenuate-only trim; in `Unity` mode, every staged bus still receives its first-slot trim while keeping all bus faders at `0.0 dB`; in `Off` mode, all track and bus gain staging stays at `0.0 dB`.*

- **Supported trim plugins & slot safety:** Uses stock Avid Trim (Pro Tools), built-in Channel Strip Pre-Gain (`±48.0 dB`, pre-Slot 1, Cubase / Nuendo), built-in Channel Input Trim `InputFX` or stock PreSonus `Mixtool` (Fender Studio Pro), built-in Apple `Utility → Gain` (Logic Pro), built-in JSFX `utility/volume` (REAPER), built-in Input Trim (`±20.0 dB`, pre-Slot 1, Ardour), DMG Audio TrackControl (AAX / VST3), or Process.Audio Protility (AAX / VST3). Existing first-slot trims are adjusted in place and SessionPrep never overwrites another plugin already sitting in Slot A / Slot 1.
- **Automatic template pan-law matching:** Different DAWs and templates apply different center attenuation or side boost when summing mono and panned tracks into stereo buses (e.g., `-3 dB` center drop vs. `0 dB`, or compensated laws that keep center at `0 dB` and boost hard-panned tracks by `+3` to `+6 dB`). Without matching the template's real pan law, offline bus trims and headroom predictions would be systematically off by `2.5–6 dB`. SessionPrep reads and honors your template's declared pan law automatically — Pro Tools `.ptx`/`.ptxt` Session Setup Pan Depth (`-2.5` / `-3.0` / `-4.5` / `-6.0 dB`), Cubase / Nuendo `.cpr` Project Pan Law (`-6.0` / `-3.0` Equal Power / `0.0 dB`), Fender Studio Pro `.song` fixed `-3.0 dB` pan law, Logic Pro `.logicx` Project Pan Law (all 7 standard and compensated modes), REAPER `.rpp` project `PANLAW` (including gain-compensated boost pans and per-track `VOLPAN` overrides), and Ardour `.ardour` / `.template` fixed `-3.0 dB` equal-power pan law — falling back to your configured preference only for DAWproject (which has no project pan-law field) or legacy/PTSL sessions.
- **Why offline instead of a plugin:** Track plugins cannot read your template's routing tree or write native DAW clip gain and bus faders, and summed bus levels depend on how waveforms combine across the entire song.
- **Starting-line caveat:** Bus trims are initial linear estimates computed before mix-time EQs, compressors, sends, and fader rides — once you start mixing, levels will naturally move, so level-match when comparing against the client's rough mix.

For the full engineering rationale and trade-offs, see [docs/TECHNICAL.md](docs/TECHNICAL.md). For every detector, parameter, and Session Assembly option, see [docs/REFERENCE.md](docs/REFERENCE.md).

## Installation & Quick Start

### Standalone download (no Python required)
Download the latest desktop GUI installer or bundle from [GitHub Releases](https://github.com/tphzz/sessionprep/releases):
- **Windows:** separate x64 and ARM64 installers
- **macOS:** separate Apple Silicon (`arm64`) and Intel (`x64`) `.dmg` bundles
- **Linux:** `.tar.gz`, `.deb`, and `.rpm` packages for x64 and ARM64

To run from source or build locally, see [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md).

### First session in 3 steps
1. Open a multitrack folder (`File → Open Folder…`, `Ctrl+O` / `⌘O`).
2. Review **Phase 1** Track Layout and **Phase 2** findings, optional repairs, groups, and gain decisions.
3. In **Phase 3**, select your Pro Tools, Cubase / Nuendo, Fender Studio Pro, Logic Pro, REAPER, Ardour, or DAWproject target (mix template or built-in Blank Project mode), assign tracks to folders/stacks (or click Auto-Assign), review Signal Flow and optional Strip Silence, and click **Create**.

## Extras & Automation

- **Pro Tools Utils (`Tools → Pro Tools Utils…`):** Optional companion window that connects to a running Pro Tools session over PTSL for live Color Picker swatches (CIE L\*a\*b\* matched to Pro Tools) and named Track Height presets. See [docs/REFERENCE.md §8](docs/REFERENCE.md#8-pro-tools-utils-window).
- **CLI & Python automation:** All core analysis, repair, and gain-staging logic lives in `sessionpreplib`, powering both the `sessionprep` CLI (run from source or installed as a Python package) and custom Python batch scripts. See [docs/CLI.md](docs/CLI.md) and [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md).

## Documentation

| Document | Contents |
|---|---|
| [README.md](README.md) | Overview, desktop GUI workflow, installation, quick start |
| [docs/TECHNICAL.md](docs/TECHNICAL.md) | Audio engineering background, Peak-Capped RMS & multi-stage gain-staging concepts |
| [docs/REFERENCE.md](docs/REFERENCE.md) | Detectors, metrics, GUI controls, Pro Tools Utils, Session Assembly, preferences & logging |
| [docs/CLI.md](docs/CLI.md) | Command-line usage, flags, examples, and Python automation (`sessionpreplib`) |
| [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) | Development setup, testing, local Nuitka builds, library & GUI architecture |

## License

LGPL-3.0-or-later. See [LICENSE](LICENSE) and [docs/THIRD_PARTY_NOTICES.md](docs/THIRD_PARTY_NOTICES.md).
