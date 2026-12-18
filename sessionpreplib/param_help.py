"""Declarative behavioral documentation, section grouping, and choice labels for ParamSpecs.

Pure data and lightweight resolvers with zero Qt or CLI dependencies.
Explicit ``ParamSpec.help``, ``ParamSpec.group``, and ``ParamSpec.choice_labels``
fields always take precedence over registry entries so custom or GUI-only
parameters can define their own metadata inline.
"""

from __future__ import annotations

from typing import Any

from .models import PARAM_IMPACT_LABELS, VALID_PARAM_IMPACT_SCOPES, ParamHelp, ParamSpec

# ---------------------------------------------------------------------------
# Shared detector *_report_as metadata
# ---------------------------------------------------------------------------

REPORT_AS_CHOICE_LABELS: dict[str, str] = {
    "default": "Default (detector's own severity)",
    "problem": "Problem",
    "attention": "Attention",
    "info": "Information",
    "skip": "Ignore (disable)",
}

REPORT_AS_HELP = ParamHelp(
    summary="Override how this detector's findings appear in reports and overlays, or disable it.",
    what_it_controls=(
        "Changes the severity category assigned when this detector flags a track. "
        "It does not alter the underlying measurement threshold or audio processing; "
        "it controls how prominently findings appear in the Summary, File Report, and waveform overlays."
    ),
    option_effects={
        "default": "Use the detector's built-in severity classification.",
        "problem": "Escalate every finding from this detector to Problem (red).",
        "attention": "Report findings as Attention (amber warning).",
        "info": "Downgrade findings to Information (blue note).",
        "skip": "Suppress all findings from this detector in reports, tables, and overlays.",
    },
    when_to_adjust=(
        "Set to Ignore (disable) if a specific check is intentionally irrelevant to your project.",
        "Escalate to Problem when a finding should block mix delivery until fixed.",
        "Downgrade to Information when you want visibility without amber/red warning counts.",
    ),
    interactions=(
        "When set to Default, clean tracks are hidden unless 'Show clean detector results' is enabled.",
    ),
    impact_scope="display",
)


# ---------------------------------------------------------------------------
# Human-readable choice labels (never persisted; config keeps exact raw keys)
# ---------------------------------------------------------------------------

PARAM_CHOICE_LABELS: dict[str, dict[Any, str]] = {
    "stereo_mode": {
        "avg": "Average (avg)",
        "sum": "Sum (sum)",
    },
    "rms_anchor": {
        "percentile": "Percentile (recommended)",
        "max": "Maximum window (max)",
    },
    "dbfs_convention": {
        "standard": "Standard (0 dBFS = FS)",
        "aes17": "AES17 (+3.01 dB RMS)",
    },
    "protools_gain_mode": {
        "clip_gain_and_fader": "Clip Gain + Inverse Fader",
        "clip_gain_unity": "Clip Gain (Unity Faders)",
        "fader_only": "Fader Only",
        "none": "None",
    },
    "protools_group_type": {
        "Mix/Edit": "Mix/Edit",
        "Mix": "Mix",
        "Edit": "Edit",
    },
    "dawproject_gain_mode": {
        "trim_and_fader": "Slot 1 Trim + Inverse Fader",
        "trim_unity": "Slot 1 Trim (Unity Faders)",
        "clip_gain_and_fader": "Clip Gain + Inverse Fader (Bitwig / spec)",
        "clip_gain_unity": "Clip Gain (Unity Faders, Bitwig / spec)",
        "fader_only": "Fader Only",
        "none": "None",
    },
}


# ---------------------------------------------------------------------------
# Semantic section-card groupings & preferred card display order
# ---------------------------------------------------------------------------

PARAM_GROUP_REGISTRY: dict[str, str] = {
    # Analysis
    "window": "Loudness & RMS Windowing",
    "stereo_mode": "Loudness & RMS Windowing",
    "rms_anchor": "Loudness & RMS Windowing",
    "rms_percentile": "Loudness & RMS Windowing",
    "gate_relative_db": "Loudness & RMS Windowing",
    "dbfs_convention": "Metering & Display",
    "fader_headroom_db": "DAW Mix Headroom",
    # Presentation
    "show_clean_detectors": "Diagnostic Visibility",
    # Repairs
    "repair_auto_dc": "Automatic Repair Selection",
    "repair_auto_low_cut": "Automatic Repair Selection",
    "repair_auto_ultrasonic": "Automatic Repair Selection",
    "repair_low_cut_hz": "Subsonic Filter Cutoff",
    # Detectors (non-report_as)
    "clip_consecutive": "Thresholds & Sensitivity",
    "clip_report_max_ranges": "Thresholds & Sensitivity",
    "dc_offset_warn_db": "Thresholds & Sensitivity",
    "corr_warn": "Thresholds & Sensitivity",
    "mono_loss_warn_db": "Thresholds & Sensitivity",
    "corr_windowed": "Windowed Localization",
    "corr_window_ms": "Windowed Localization",
    "corr_max_regions": "Windowed Localization",
    "corr_low_end_enabled": "Low-End Spectral Threshold",
    "corr_low_end_hz": "Low-End Spectral Threshold",
    "corr_low_end_warn": "Low-End Spectral Threshold",
    "corr_low_end_mono_loss_db": "Low-End Spectral Threshold",
    "dual_mono_eps": "Thresholds & Sensitivity",
    "one_sided_silence_db": "Thresholds & Sensitivity",
    "subsonic_hz": "Thresholds & Sensitivity",
    "subsonic_warn_ratio_db": "Thresholds & Sensitivity",
    "subsonic_windowed": "Windowed Localization",
    "subsonic_window_ms": "Windowed Localization",
    "subsonic_max_regions": "Windowed Localization",
    "tail_min_exceed_db": "Thresholds & Sensitivity",
    "tail_max_regions": "Thresholds & Sensitivity",
    "tail_hop_ms": "Thresholds & Sensitivity",
    # Peak-Capped RMS processor
    "bimodal_normalize_enabled": "Activation",
    "bimodal_normalize_default": "Activation",
    "target_rms": "Loudness Targets & Ceiling",
    "target_peak": "Loudness Targets & Ceiling",
    "max_gain_db": "Loudness Targets & Ceiling",
    "force_peak": "Track Overrides",
    # Pro Tools
    "protools_enabled": "General & Mix Templates",
    "protools_transfer_backend": "General & Mix Templates",
    "protools_project_dir": "General & Mix Templates",
    "protools_enable_blank_project": "General & Mix Templates",
    "protools_gain_mode": "Gain Staging & Bus Calibration",
    "protools_trim_plugin": "Gain Staging & Bus Calibration",
    "protools_stage_bus_faders": "Gain Staging & Bus Calibration",
    "protools_pan_law_db": "Gain Staging & Bus Calibration",
    "protools_auto_route_folders": "Routing, Groups & Cleanup",
    "protools_auto_group_folders": "Routing, Groups & Cleanup",
    "protools_link_template_vcas": "Routing, Groups & Cleanup",
    "protools_group_type": "Routing, Groups & Cleanup",
    "protools_remove_unused_aux_tracks": "Routing, Groups & Cleanup",
    "protools_strip_scope": "Strip Silence (Subclip Placement)",
    "protools_strip_threshold_db": "Strip Silence (Subclip Placement)",
    "protools_strip_min_duration_ms": "Strip Silence (Subclip Placement)",
    "protools_strip_start_pad_ms": "Strip Silence (Subclip Placement)",
    "protools_strip_end_pad_ms": "Strip Silence (Subclip Placement)",
    "protools_strip_micro_fade_ms": "Strip Silence (Subclip Placement)",
    "protools_strip_detection_ref": "Strip Silence (Subclip Placement)",
    "protools_strip_all_silent_policy": "Strip Silence (Subclip Placement)",
    "protools_temp_dir": "PTSL Connection Settings",
    "protools_company_name": "PTSL Connection Settings",
    "protools_application_name": "PTSL Connection Settings",
    "protools_host": "PTSL Connection Settings",
    "protools_port": "PTSL Connection Settings",
    "protools_command_delay": "PTSL Connection Settings",
    "protools_template_create_timeout": "PTSL Connection Settings",
    # DAWproject
    "dawproject_enabled": "General & Mix Templates",
    "dawproject_project_dir": "General & Mix Templates",
    "dawproject_enable_blank_project": "General & Mix Templates",
    "dawproject_gain_mode": "Gain Staging & Slot 1 VST3 Trim",
    "dawproject_insert_track_trim": "Gain Staging & Slot 1 VST3 Trim",
    "dawproject_trim_plugin": "Gain Staging & Slot 1 VST3 Trim",
    "dawproject_apply_trim_gain": "Gain Staging & Slot 1 VST3 Trim",
    "dawproject_stage_bus_faders": "Bus Staging & Cleanup",
    "dawproject_pan_law_db": "Bus Staging & Cleanup",
    "dawproject_remove_unused_buses": "Bus Staging & Cleanup",
    "dawproject_strip_scope": "Strip Silence (Subclip Placement)",
    "dawproject_strip_threshold_db": "Strip Silence (Subclip Placement)",
    "dawproject_strip_min_duration_ms": "Strip Silence (Subclip Placement)",
    "dawproject_strip_start_pad_ms": "Strip Silence (Subclip Placement)",
    "dawproject_strip_end_pad_ms": "Strip Silence (Subclip Placement)",
    "dawproject_strip_micro_fade_ms": "Strip Silence (Subclip Placement)",
    "dawproject_strip_detection_ref": "Strip Silence (Subclip Placement)",
    "dawproject_strip_all_silent_policy": "Strip Silence (Subclip Placement)",
    # REAPER
    "reaper_enabled": "General & Mix Templates",
    "reaper_project_dir": "General & Mix Templates",
    "reaper_enable_blank_project": "General & Mix Templates",
    "reaper_gain_mode": "Gain Staging & Slot 1 Trim (JSFX / VST3)",
    "reaper_insert_track_trim": "Gain Staging & Slot 1 Trim (JSFX / VST3)",
    "reaper_trim_plugin": "Gain Staging & Slot 1 Trim (JSFX / VST3)",
    "reaper_apply_trim_gain": "Gain Staging & Slot 1 Trim (JSFX / VST3)",
    "reaper_stage_bus_faders": "Folder, Bus & VCA Cleanup",
    "reaper_pan_law_db": "Folder, Bus & VCA Cleanup",
    "reaper_remove_empty_folders": "Folder, Bus & VCA Cleanup",
    "reaper_apply_track_colors": "Folder, Bus & VCA Cleanup",
    "reaper_strip_scope": "Strip Silence (Subclip Placement)",
    "reaper_strip_threshold_db": "Strip Silence (Subclip Placement)",
    "reaper_strip_min_duration_ms": "Strip Silence (Subclip Placement)",
    "reaper_strip_start_pad_ms": "Strip Silence (Subclip Placement)",
    "reaper_strip_end_pad_ms": "Strip Silence (Subclip Placement)",
    "reaper_strip_micro_fade_ms": "Strip Silence (Subclip Placement)",
    "reaper_strip_detection_ref": "Strip Silence (Subclip Placement)",
    "reaper_strip_all_silent_policy": "Strip Silence (Subclip Placement)",
    # Logic Pro
    "logic_enabled": "General & Mix Templates",
    "logic_project_dir": "General & Mix Templates",
    "logic_enable_blank_project": "General & Mix Templates",
    "logic_gain_mode": "Gain Staging & Slot 1 Trim (Apple Utility \u2192 Gain)",
    "logic_insert_track_trim": "Gain Staging & Slot 1 Trim (Apple Utility \u2192 Gain)",
    "logic_apply_trim_gain": "Gain Staging & Slot 1 Trim (Apple Utility \u2192 Gain)",
    "logic_stage_bus_faders": "Stacks, Buses & Cleanup",
    "logic_pan_law_db": "Stacks, Buses & Cleanup",
    "logic_hide_unused_stacks": "Stacks, Buses & Cleanup",
    "logic_apply_track_colors": "Stacks, Buses & Cleanup",
    "logic_strip_scope": "Strip Silence (Non-Destructive Subclips)",
    "logic_strip_threshold_db": "Strip Silence (Non-Destructive Subclips)",
    "logic_strip_min_duration_ms": "Strip Silence (Non-Destructive Subclips)",
    "logic_strip_start_pad_ms": "Strip Silence (Non-Destructive Subclips)",
    "logic_strip_end_pad_ms": "Strip Silence (Non-Destructive Subclips)",
    "logic_strip_micro_fade_ms": "Strip Silence (Non-Destructive Subclips)",
    "logic_strip_detection_ref": "Strip Silence (Non-Destructive Subclips)",
    "logic_strip_all_silent_policy": "Strip Silence (Non-Destructive Subclips)",
    # Fender Studio Pro
    "studiopro_enabled": "General & Mix Templates",
    "studiopro_project_dir": "General & Mix Templates",
    "studiopro_enable_blank_project": "General & Mix Templates",
    "studiopro_gain_mode": "Gain Staging & Pre-Insert Trim (InputFX / Mixtool)",
    "studiopro_insert_track_trim": "Gain Staging & Pre-Insert Trim (InputFX / Mixtool)",
    "studiopro_trim_plugin": "Gain Staging & Pre-Insert Trim (InputFX / Mixtool)",
    "studiopro_apply_trim_gain": "Gain Staging & Pre-Insert Trim (InputFX / Mixtool)",
    "studiopro_stage_bus_faders": "Folders, Buses & Cleanup",
    "studiopro_auto_route_folders": "Folders, Buses & Cleanup",
    "studiopro_remove_empty_folders": "Folders, Buses & Cleanup",
    "studiopro_apply_track_colors": "Folders, Buses & Cleanup",
    "studiopro_strip_scope": "Strip Silence (Non-Destructive Subclips)",
    "studiopro_strip_threshold_db": "Strip Silence (Non-Destructive Subclips)",
    "studiopro_strip_min_duration_ms": "Strip Silence (Non-Destructive Subclips)",
    "studiopro_strip_start_pad_ms": "Strip Silence (Non-Destructive Subclips)",
    "studiopro_strip_end_pad_ms": "Strip Silence (Non-Destructive Subclips)",
    "studiopro_strip_micro_fade_ms": "Strip Silence (Non-Destructive Subclips)",
    "studiopro_strip_detection_ref": "Strip Silence (Non-Destructive Subclips)",
    "studiopro_strip_all_silent_policy": "Strip Silence (Non-Destructive Subclips)",
    # Cubase / Nuendo
    "cubase_enabled": "General & Mix Templates",
    "cubase_project_dir": "General & Mix Templates",
    "cubase_enable_blank_project": "General & Mix Templates",
    "cubase_gain_mode": "Gain Staging & Pre-Gain (Channel Strip)",
    "cubase_insert_track_trim": "Gain Staging & Pre-Gain (Channel Strip)",
    "cubase_apply_trim_gain": "Gain Staging & Pre-Gain (Channel Strip)",
    "cubase_stage_bus_faders": "Folders, Buses & Cleanup",
    "cubase_auto_route_folders": "Folders, Buses & Cleanup",
    "cubase_remove_empty_folders": "Folders, Buses & Cleanup",
    "cubase_apply_track_colors": "Folders, Buses & Cleanup",
    "cubase_strip_scope": "Strip Silence (Subclip Placement)",
    "cubase_strip_threshold_db": "Strip Silence (Subclip Placement)",
    "cubase_strip_min_duration_ms": "Strip Silence (Subclip Placement)",
    "cubase_strip_start_pad_ms": "Strip Silence (Subclip Placement)",
    "cubase_strip_end_pad_ms": "Strip Silence (Subclip Placement)",
    "cubase_strip_micro_fade_ms": "Strip Silence (Subclip Placement)",
    "cubase_strip_detection_ref": "Strip Silence (Subclip Placement)",
    "cubase_strip_all_silent_policy": "Strip Silence (Subclip Placement)",
}

# Explicit display ordering for pages whose ParamSpec list order differs from card order.
PREFERRED_GROUP_ORDER: tuple[str, ...] = (
    # Global General
    "Folders & Output Paths",
    "Display & Scaling",
    "Waveform & Reports",
    # Analysis
    "Loudness & RMS Windowing",
    "Metering & Display",
    "DAW Mix Headroom",
    # Presentation / Detectors
    "Diagnostic Visibility",
    "Reporting",
    "Thresholds & Sensitivity",
    "Windowed Localization",
    "Low-End Spectral Threshold",
    # Peak-Capped RMS
    "Activation",
    "Loudness Targets & Ceiling",
    "Track Overrides",
    # Corrective processing
    "Automatic Repair Selection",
    "Subsonic Filter Cutoff",
    # Shared top card across all DAW processors
    "General & Mix Templates",
    # Pro Tools
    "Gain Staging & Bus Calibration",
    "Routing, Groups & Cleanup",
    # DAWproject, REAPER, Logic Pro, Fender Studio Pro, Cubase / Nuendo
    "Gain Staging & Slot 1 VST3 Trim",
    "Gain Staging & Slot 1 Trim (JSFX / VST3)",
    "Gain Staging & Slot 1 Trim (Apple Utility \u2192 Gain)",
    "Gain Staging & Pre-Insert Trim (InputFX / Mixtool)",
    "Gain Staging & Pre-Gain (Channel Strip)",
    "Bus Staging & Cleanup",
    "Folder, Bus & VCA Cleanup",
    "Stacks, Buses & Cleanup",
    "Folders, Buses & Cleanup",
    # Shared DAW Strip Silence (4th card across Pro Tools, DAWproject, REAPER, Logic Pro, Fender Studio Pro, and Cubase / Nuendo)
    "Strip Silence (Subclip Placement)",
    "Strip Silence (Non-Destructive Subclips)",
    # Pro Tools (collapsed drawer last)
    "PTSL Connection Settings",
)


# ---------------------------------------------------------------------------
# Structured ParamHelp registry for all 75 library parameters
# ---------------------------------------------------------------------------

PARAM_HELP_REGISTRY: dict[str, ParamHelp] = {
    # ── Analysis ────────────────────────────────────────────────────────
    "window": ParamHelp(
        summary="Length of each unweighted RMS measurement window in milliseconds.",
        what_it_controls=(
            "Sets the duration of the sliding time window used to measure momentary RMS loudness "
            "across each track. The distribution of these windows drives the RMS anchor level and "
            "tail-exceedance analysis."
        ),
        effect_low="Faster response; follows short phrases and percussive bursts more closely.",
        effect_high="Smoother loudness average; ignores brief spikes and tracks sustained phrases.",
        when_to_adjust=(
            "Keep at 400 ms (matching EBU R128 momentary loudness) for general mixing.",
            "Lower to 150–250 ms for tight staccato or percussion-heavy stems.",
            "Raise to 600–1000 ms for slow ambient pads or orchestral swells.",
        ),
        interactions=(
            "Directly shapes the window distribution consumed by RMS anchor strategy, RMS percentile, and Relative gate.",
        ),
        impact_scope="phase2",
    ),
    "stereo_mode": ParamHelp(
        summary="How left and right channels are combined when calculating stereo RMS loudness.",
        what_it_controls=(
            "Determines whether a stereo track's RMS energy is averaged across L and R or summed "
            "as total power. Affects how loud stereo tracks normalize relative to mono tracks."
        ),
        option_effects={
            "avg": "Average power across L and R — a centered dual-mono signal reads the same as a mono track.",
            "sum": "Sum power of L + R (+3.01 dB higher readout on equal L/R signals), matching ITU/LUFS stereo power summing.",
        },
        when_to_adjust=(
            "Use Average (avg) for consistent per-channel analog insert calibration across mono and stereo tracks.",
            "Use Sum (sum) if you prefer loudness-meter style stereo summing where stereo tracks sit 3 dB lower per channel.",
        ),
        interactions=(
            "Applies only to multi-channel tracks; mono tracks are unaffected.",
        ),
        impact_scope="phase2",
    ),
    "rms_anchor": ParamHelp(
        summary="Selects whether normalization anchors to a loud-section percentile or the single loudest window.",
        what_it_controls=(
            "Controls how SessionPrep chooses one representative RMS loudness figure from all active "
            "(above-gate) RMS windows on a track. That anchor is compared against Target RMS to compute gain."
        ),
        option_effects={
            "percentile": "Uses the Nth percentile (RMS percentile) of gated windows — tracks typical chorus loudness while ignoring isolated pops or bleed spikes.",
            "max": "Uses the single loudest RMS window — predictable for one-shot hits, but one accidental cough or mic bump can pull the whole track down.",
        },
        when_to_adjust=(
            "Keep on Percentile for full-song stems, vocals, guitars, and overheads.",
            "Switch to Maximum window only for short one-shot sample libraries or test tones.",
        ),
        interactions=(
            "RMS percentile is used only when this is set to Percentile.",
            "Relative gate (dB) filters quiet silence out of the window pool before either strategy runs.",
        ),
        impact_scope="phase2",
    ),
    "rms_percentile": ParamHelp(
        summary="Percentile of active RMS windows used as the track's representative loudness anchor.",
        what_it_controls=(
            "When RMS anchor strategy is Percentile, picks the value below which this percentage of "
            "gated RMS windows fall. At P95, the top 5% of loud bursts are ignored so normalization "
            "targets typical loud-section energy."
        ),
        effect_low="Lower anchor readout \u2192 tracks receive MORE gain (louder normalization).",
        effect_high="Higher anchor readout (approaching max window) \u2192 tracks receive LESS gain (more conservative).",
        when_to_adjust=(
            "Use P95 (default) for most multitrack stems so choruses hit Target RMS cleanly.",
            "Lower to P85–P90 if a track has a brief shouted climax that makes the verses sit too quiet.",
            "Raise to P98–P99 if you want the very loudest sustained passage locked tightly to Target RMS.",
        ),
        interactions=(
            "Only active when RMS anchor strategy = Percentile.",
            "Pair with Tail Exceedance warnings to spot passages louder than the chosen percentile.",
        ),
        impact_scope="phase2",
    ),
    "gate_relative_db": ParamHelp(
        summary="Excludes quiet windows more than this many dB below the track's loudest window.",
        what_it_controls=(
            "Discards near-silent pauses before calculating the RMS percentile anchor and tail statistics. "
            "Measured relative to each track's own peak RMS window rather than an absolute dBFS floor."
        ),
        effect_low="Tighter gate; only the loudest sections remain in the pool (raises anchor, less boost).",
        effect_high="Looser gate; quieter verses and bleed stay in the pool (lowers anchor, more boost).",
        when_to_adjust=(
            "Keep at 40 dB for standard multitrack sessions with sparse vocal doubles or FX hits.",
            "Lower to 20–30 dB on tracks with loud room bleed between phrases so bleed does not skew the anchor.",
            "Raise to 50–60 dB for wide-dynamic acoustic or classical recordings where quiet passages matter.",
        ),
        interactions=(
            "Directly shapes which windows feed RMS percentile and Tail Exceedance detection.",
        ),
        impact_scope="phase2",
    ),
    "dbfs_convention": ParamHelp(
        summary="Switches RMS readouts and targets between standard digital dBFS and AES17 (+3.01 dB).",
        what_it_controls=(
            "Applies an optional +3.01 dB calibration offset to RMS displays and targets so a full-scale "
            "sine wave reads 0 dBFS RMS (AES17) instead of −3.01 dBFS RMS (standard). Sample peaks never shift."
        ),
        option_effects={
            "standard": "0 dBFS = full-scale digital square wave (full-scale sine reads −3.01 dBFS RMS). Matches most DAW meters.",
            "aes17": "+3.01 dB offset applied to RMS readouts and targets (full-scale sine reads 0.0 dBFS RMS). Matches hardware test gear and K-System calibration.",
        },
        when_to_adjust=(
            "Keep Standard to match Pro Tools, Cubase, Logic, and typical plugin VU/RMS meters.",
            "Choose AES17 if your studio calibrates hardware and plugins against AES17 sine-wave references.",
        ),
        interactions=(
            "Display/readout convention only — updates reports immediately without re-analyzing audio.",
        ),
        impact_scope="display",
    ),
    "fader_headroom_db": ParamHelp(
        summary="Reserves fader travel below your DAW's fader ceiling by shifting all inverse faders together.",
        what_it_controls=(
            "Inverse fader offsets preserve the original mix balance after clip/trim gain is applied. "
            "If any track's inverse fader would land too close to the DAW's fader ceiling (+12 dB in Pro Tools, "
            "template ceiling in DAWproject), SessionPrep shifts ALL track faders down uniformly so the highest "
            "fader leaves at least this much mixing room. Set to 0 to disable shifting."
        ),
        effect_low="Less uniform fader shift; loud boosts can leave faders high near the top of the throw.",
        effect_high="Pulls the whole mix bank further down for generous upward fader throw during mixing.",
        when_to_adjust=(
            "Keep at 8.0 dB so the highest fader sits around +4 dB on a +12 dB fader throw.",
            "Set to 0.0 dB if you want exact 1:1 inverse fader offsets with no global bank shift.",
        ),
        interactions=(
            "Applies to inverse fader offsets in Clip Gain + Inverse Fader / Slot 1 Trim + Inverse Fader modes.",
            "Relative balance between tracks is always preserved because every track receives the same shift.",
        ),
        impact_scope="phase2",
    ),

    # ── Presentation ────────────────────────────────────────────────────
    "show_clean_detectors": ParamHelp(
        summary="Show detectors that passed with OK (no issues) in File Reports and Summary.",
        what_it_controls=(
            "Controls whether clean (OK) detector rows appear alongside Problem, Attention, and "
            "Information findings in the diagnostic summary and per-track file reports."
        ),
        when_to_adjust=(
            "Leave off during fast prep to keep reports focused solely on actionable issues.",
            "Turn on when auditing a delivery or verifying that every check ran cleanly on a track.",
        ),
        interactions=(
            "Detectors set to Ignore (disable) via 'Report as' stay hidden even when this option is enabled.",
        ),
        impact_scope="display",
    ),

    # ── Corrective processing (Repairs) ─────────────────────────────────
    "repair_auto_dc": ParamHelp(
        summary="Automatically pre-select 2 Hz DC offset removal on tracks with persistent signed bias.",
        what_it_controls=(
            "When enabled, Phase 2 automatically checks the DC Removal repair toggle for any track "
            "whose DC Offset detector reports a persistent bias above threshold. Uses a transparent "
            "2 Hz high-pass filter during Phase 2 Prepare rendering."
        ),
        when_to_adjust=(
            "Enable if you regularly receive stems from analog tape or older converters with DC bias.",
            "Keep off if you prefer to review and opt in to DC removal track-by-track in Phase 2.",
        ),
        interactions=(
            "Driven by the DC Offset detector's threshold (dc_offset_warn_db).",
            "Applied before subsonic filtering and normalization when rendering prepared audio.",
        ),
        impact_scope="phase2",
    ),
    "repair_auto_low_cut": ParamHelp(
        summary="Automatically pre-select whole-track subsonic high-pass filtering when rumble is detected.",
        what_it_controls=(
            "When enabled, Phase 2 automatically enables the Subsonic Filter repair on tracks flagged "
            "for sustained infrasonic energy (after any DC bias is accounted for). Applies a high-pass "
            "filter at Low-cut cutoff (Hz) during Phase 2 Prepare."
        ),
        when_to_adjust=(
            "Enable to clean up drum room mics, vocal stands, and HVAC rumble automatically.",
            "Keep off on electronic/cinematic projects with intentional sub-30 Hz LFE or synth sub-bass.",
        ),
        interactions=(
            "Corner frequency is set by Low-cut cutoff (Hz) (repair_low_cut_hz).",
            "Triggered by the Subsonic Energy detector.",
        ),
        impact_scope="phase2",
    ),
    "repair_auto_ultrasonic": ParamHelp(
        summary="Automatically pre-select ultrasonic low-pass filtering on high sample-rate tracks with HF noise.",
        what_it_controls=(
            "When enabled, Phase 2 automatically selects a linear-phase 22 kHz (−6 dB) low-pass filter "
            "for high-rate sources (>= 50 kHz) that carry sustained non-musical energy above 24.1 kHz, "
            "such as converter noise shaping or switch-mode power-supply whine."
        ),
        when_to_adjust=(
            "Enable on 88.2/96 kHz sessions where ultrasonic noise can cause aliasing in nonlinear plugins.",
            "Leave off for sound-design stems meant to be pitched down aggressively.",
        ),
        interactions=(
            "Applies only to tracks with sample rates >= 50 kHz flagged by the Ultrasonic Content detector.",
        ),
        impact_scope="phase2",
    ),
    "repair_low_cut_hz": ParamHelp(
        summary="High-pass filter corner frequency in Hz used by the Subsonic Filter repair.",
        what_it_controls=(
            "Sets the cutoff frequency of the whole-track high-pass filter applied when a track's "
            "Subsonic Filter repair is active during Phase 2 Prepare."
        ),
        effect_low="Gentle infrasonic cleanup (5–15 Hz); preserves lowest bass fundamentals and sub-synths.",
        effect_high="Stronger low-end rolloff (25–40 Hz); removes aggressive mic stand thumps and room rumble.",
        when_to_adjust=(
            "Keep at 10 Hz (default) for transparent DC/infrasonic protection without touching musical sub-bass.",
            "Raise to 20–30 Hz if you only run auto low-cut on guitars, vocals, and room mics.",
        ),
        interactions=(
            "Used whenever Subsonic Filter is enabled (automatically via repair_auto_low_cut or manually per track).",
        ),
        impact_scope="phase2",
    ),

    # ── Detector parameters (18 non-report_as) ──────────────────────────
    "clip_consecutive": ParamHelp(
        summary="Minimum number of consecutive flat-topped full-scale samples required to flag digital clipping.",
        what_it_controls=(
            "Defines how many back-to-back flat-topped samples of the same polarity at or above 0 dBFS "
            "constitute true digital clipping. Smooth, unclipped 32-bit/64-bit floating-point peaks above "
            "0 dBFS are reported separately as informational headroom notes rather than clipping."
        ),
        effect_low="More sensitive (1–2 samples); flags isolated digital rail touches and brief hard-limited flats.",
        effect_high="Stricter (4–8 samples); flags only extended flat-topped hard clipping.",
        when_to_adjust=(
            "Keep at 3 samples (industry standard) to separate true flat-topped clipping from normalized 0 dBFS peaks.",
            "Lower to 1–2 if you want to catch any single sample touching the digital rail.",
            "Raise to 5+ on intentionally hard-limited print stems where brief flats are expected.",
        ),
        interactions=(
            "Pairs with Max reported clipping ranges to limit overlay density on heavily clipped files.",
        ),
        impact_scope="phase2",
    ),
    "clip_report_max_ranges": ParamHelp(
        summary="Caps how many clipped regions are listed and drawn on the waveform per track.",
        what_it_controls=(
            "Limits the number of individual clipping intervals stored in a track's report and waveform "
            "overlay so severely clipped files remain fast to render and readable."
        ),
        effect_low="Shorter, faster report showing only the first few clipped bursts.",
        effect_high="Shows more individual clipped locations across the full timeline.",
        when_to_adjust=(
            "Keep at 10 for normal diagnostics; raise to 30–50 if you are manually inspecting every clip in a vocal take.",
        ),
        interactions=(
            "Does not change whether a track is flagged as clipped — only how many individual regions are listed.",
        ),
        impact_scope="phase2",
    ),
    "dc_offset_warn_db": ParamHelp(
        summary="DC offset level (in dBFS) above which a track is flagged for signed bias.",
        what_it_controls=(
            "Sets the warning threshold for the track's mean sample value (0 Hz offset) expressed in dBFS. "
            "Values closer to 0 dB represent larger constant voltage offsets that eat headroom and cause edit clicks."
        ),
        effect_low="More sensitive (e.g. −50 dB); flags smaller residual offsets.",
        effect_high="Less sensitive (e.g. −30 dB); warns only on pronounced DC bias.",
        when_to_adjust=(
            "Keep at −40 dB to catch audible edit-click and asymmetrical headroom issues.",
            "Lower to −50 dB for mastering-grade hygiene or synth stems with asymmetrical waveforms you want inspected.",
        ),
        interactions=(
            "Determines which tracks are auto-selected when 'DC removal' (repair_auto_dc) is enabled.",
        ),
        impact_scope="phase2",
    ),
    "corr_warn": ParamHelp(
        summary="Stereo phase correlation threshold below which mono-compatibility warnings trigger.",
        what_it_controls=(
            "Sets the minimum acceptable L/R Pearson correlation (−1.0 = out of phase, 0.0 = uncorrelated wide "
            "stereo, +1.0 = mono). Tracks or windows dipping below this value risk thinness or cancellation in mono."
        ),
        effect_low="Less sensitive (closer to −1.0); flags only severe phase inversion.",
        effect_high="More sensitive (closer to 0.0 or +0.2); warns earlier on wide stereo wideners or Haas delays.",
        when_to_adjust=(
            "Keep at −0.3 to catch real phase cancellation without false alarms on wide reverbs.",
            "Raise to 0.0 for broadcast/club deliveries that require strict mono compatibility.",
        ),
        interactions=(
            "Works alongside Mono folddown loss warning (dB) and optional Windowed analysis.",
        ),
        impact_scope="phase2",
    ),
    "mono_loss_warn_db": ParamHelp(
        summary="Maximum acceptable RMS loudness drop (in dB) when summing a stereo track to mono.",
        what_it_controls=(
            "Measures how many dB quieter a stereo track becomes when folded down via (L + R) / 2 "
            "compared to its stereo RMS level. High loss indicates phase cancellation between left and right."
        ),
        effect_low="More sensitive (e.g. 3–4 dB); flags moderate stereo width loss in mono.",
        effect_high="Less sensitive (e.g. 8–10 dB); warns only on severe collapse in mono.",
        when_to_adjust=(
            "Keep at 6.0 dB for balanced pop/rock mixing.",
            "Lower to 3.0–4.0 dB on lead instruments, bass stereo widens, or club/broadcast stems.",
        ),
        interactions=(
            "Evaluated alongside Stereo correlation warning threshold on stereo tracks.",
        ),
        impact_scope="phase2",
    ),
    "corr_windowed": ParamHelp(
        summary="Localizes stereo phase cancellation in both time and 1/3-octave frequency bands.",
        what_it_controls=(
            "When enabled, scans stereo correlation and mono fold-down loss across time windows "
            "and 1/3-octave STFT bands so phase problems (such as out-of-phase sub-bass, "
            "widener artifacts, or phasey reverb tails) are highlighted as exact time \u00d7 frequency "
            "boxes on the Spectrogram. Whole-file metrics are always computed regardless."
        ),
        when_to_adjust=(
            "Keep enabled to localize low-end vs. mid/high phase cancellations directly on the Spectrogram.",
            "Disable on huge sessions if you only care about whole-track broadband polarity flips.",
        ),
        interactions=(
            "Controls whether Analysis window (ms), Max reported regions, and Low-End Spectral Threshold settings apply.",
        ),
        impact_scope="phase2",
    ),
    "corr_window_ms": ParamHelp(
        summary="Window length in milliseconds for localized stereo phase correlation checks.",
        what_it_controls=(
            "Sets the duration of each analysis window when windowed stereo correlation is enabled."
        ),
        effect_low="Finer time precision; catches brief transient phase glitches (more sensitive to short decorrelation).",
        effect_high="Longer averaging; highlights only sustained out-of-phase sections.",
        when_to_adjust=(
            "Keep at 250 ms (~16th-note resolution) to catch widener artifacts without over-triggering.",
            "Raise to 500–1000 ms if wide chorus effects create too many short regions.",
        ),
        interactions=(
            "Only applies when Windowed analysis (corr_windowed) is enabled.",
        ),
        impact_scope="phase2",
    ),
    "corr_max_regions": ParamHelp(
        summary="Maximum number of localized stereo-compatibility regions reported per stereo track.",
        what_it_controls=(
            "Caps the number of windowed/spectral stereo-phase warning regions stored and overlaid "
            "on the waveform and spectrogram."
        ),
        effect_low="Cleaner overlay showing only the worst phase regions.",
        effect_high="Maps more phase-dip spots across long stereo stems.",
        when_to_adjust=(
            "Keep at 20 for quick review; raise if inspecting an entire live concert stereo stem.",
        ),
        interactions=(
            "Only applies when Windowed analysis (corr_windowed) is enabled.",
        ),
        impact_scope="phase2",
    ),
    "corr_low_end_enabled": ParamHelp(
        summary="Applies stricter stereo-compatibility thresholds to low-frequency 1/3-octave bands.",
        what_it_controls=(
            "Enables a dedicated low-end threshold tier for 1/3-octave spectral bands centered "
            "below the Low-end crossover frequency. Sub-bass and bass frequencies suffer far more "
            "audibly from mono fold-down cancellation than upper-frequency stereo ambience."
        ),
        when_to_adjust=(
            "Keep enabled to catch out-of-phase sub/bass before mixdown, club PA, or vinyl cutting.",
            "Disable if you want identical correlation and mono-loss thresholds across all frequencies.",
        ),
        interactions=(
            "Requires Windowed analysis (corr_windowed) to be enabled.",
            "Enables Low-end crossover frequency (Hz), Low-end correlation threshold, and Low-end mono folddown loss (dB).",
        ),
        impact_scope="phase2",
    ),
    "corr_low_end_hz": ParamHelp(
        summary="Crossover frequency (in Hz) below which stricter low-end stereo thresholds apply.",
        what_it_controls=(
            "Any 1/3-octave spectral band whose center frequency falls below this cutoff is evaluated "
            "against the stricter low-end correlation and mono-loss thresholds; bands at or above it "
            "use the standard broadband thresholds."
        ),
        effect_low="Tighter sub-only zone (e.g. 80\u2013100 Hz); allows wider upper-bass stereo movement.",
        effect_high="Broader bass/low-mid zone (e.g. 200\u2013300 Hz); enforces mono solidity further up the spectrum.",
        when_to_adjust=(
            "Keep at 150 Hz as a practical mixing crossover for sub-bass and fundamental bass.",
            "Lower to 80\u2013100 Hz for cinematic or electronic stems with intentional wide 120 Hz bass harmonics.",
            "Raise to 200\u2013250 Hz for vinyl mastering or strict club mono-sub preparation.",
        ),
        interactions=(
            "Only applies when both Windowed analysis and Stricter low-end threshold are enabled.",
        ),
        impact_scope="phase2",
    ),
    "corr_low_end_warn": ParamHelp(
        summary="Minimum acceptable L/R phase correlation below the low-end crossover frequency.",
        what_it_controls=(
            "Sets the stricter correlation threshold used for low-end 1/3-octave bands. At 0.0, "
            "any negative low-end correlation (out-of-phase bass energy) triggers a localized warning."
        ),
        effect_low="More permissive (e.g. \u22120.2); tolerates mild out-of-phase bass movement.",
        effect_high="Stricter (e.g. +0.2 to +0.5); flags wide/uncorrelated low end even before full polarity inversion.",
        when_to_adjust=(
            "Keep at 0.0 to catch any net phase cancellation in the low end without flagging hard-panned or uncorrelated stereo.",
            "Raise to +0.2 or +0.3 for mastering-grade mono-bass auditing.",
        ),
        interactions=(
            "Evaluated alongside Low-end mono folddown loss (dB) on bands below Low-end crossover frequency (Hz).",
        ),
        impact_scope="phase2",
    ),
    "corr_low_end_mono_loss_db": ParamHelp(
        summary="Maximum acceptable mono fold-down loss (in dB) below the low-end crossover frequency.",
        what_it_controls=(
            "Sets the stricter mono fold-down level drop threshold for low-end 1/3-octave bands. "
            "The default 4.0 dB sits safely above the 3.01 dB loss of a clean hard-panned mono source "
            "while catching meaningful low-end cancellation."
        ),
        effect_low="Stricter (e.g. 3.5 dB); catches smaller low-end cancellations (below 3.01 dB flags hard-panned bass).",
        effect_high="More permissive (e.g. 6.0 dB); matches the mid/high mono-loss threshold.",
        when_to_adjust=(
            "Keep at 4.0 dB to catch genuine bass fold-down loss without false-triggering hard-panned instruments.",
            "Lower toward 3.5 dB for strict club/broadcast bass checking.",
        ),
        interactions=(
            "Evaluated alongside Low-end correlation threshold on bands below Low-end crossover frequency (Hz).",
        ),
        impact_scope="phase2",
    ),
    "dual_mono_eps": ParamHelp(
        summary="Maximum L/R sample difference allowed before a stereo file is no longer considered dual-mono.",
        what_it_controls=(
            "Sets the peak sample-difference tolerance used in Phase 1 Track Layout to detect stereo "
            "files whose left and right channels are identical (or differ only by dither noise) and can "
            "be safely collapsed to a single mono track."
        ),
        effect_low="Stricter (e.g. 1e-9 = near bit-exact); even tiny dither differences keep the file stereo.",
        effect_high="More tolerant (e.g. 1e-4 / −80 dBFS); collapses dithered or lightly processed dual-mono files.",
        when_to_adjust=(
            "Keep at 1e-5 (~−100 dBFS) to catch bounced dual-mono stems including 24-bit dither.",
            "Lower to 1e-9 if only virtually bit-identical L/R files should be auto-flagged (must stay > 0).",
        ),
        interactions=(
            "Runs in Phase 1 Track Layout — changing this requires rerunning Track Layout.",
        ),
        impact_scope="phase1",
    ),
    "one_sided_silence_db": ParamHelp(
        summary="RMS floor (in dBFS) below which one channel of a stereo file is flagged as dead/silent.",
        what_it_controls=(
            "Detects stereo files in Phase 1 where one channel carries real audio while the other channel "
            "is silent or contains only noise below this RMS threshold (e.g. a mono mic recorded onto a stereo track)."
        ),
        effect_low="Stricter (e.g. −96 dB); flags only virtually digital-zero channels.",
        effect_high="More tolerant (e.g. −60 dB); catches dead channels with low-level preamp hiss.",
        when_to_adjust=(
            "Keep at −80 dB for clean DAW exports.",
            "Raise to −65 dB if analog preamp hiss sits on the unused side of stereo recordings.",
        ),
        interactions=(
            "Runs in Phase 1 Track Layout — changing this requires rerunning Track Layout.",
        ),
        impact_scope="phase1",
    ),
    "subsonic_hz": ParamHelp(
        summary="Upper frequency boundary (in Hz) defining the subsonic/infrasonic detection band.",
        what_it_controls=(
            "Sets the frequency below which energy is measured as potentially unwanted subsonic rumble "
            "relative to the track's full-bandwidth energy."
        ),
        effect_low="Narrower band (15–25 Hz); checks only true infrasonic rumble below audible bass.",
        effect_high="Wider band (35–50 Hz); catches low-end mud but may flag bass guitar or 808 kicks.",
        when_to_adjust=(
            "Keep at 30 Hz for standard pop/rock multitrack cleanup.",
            "Lower to 20 Hz for EDM, hip-hop, or film mixes with intentional 25–30 Hz sub-bass.",
        ),
        interactions=(
            "Detection boundary only — the actual repair filter cutoff is configured separately in Corrective processing (repair_low_cut_hz).",
        ),
        impact_scope="phase2",
    ),
    "subsonic_warn_ratio_db": ParamHelp(
        summary="Subsonic-to-total energy ratio (in dB) that triggers a subsonic rumble warning.",
        what_it_controls=(
            "Compares energy below Subsonic cutoff frequency against the track's total energy. "
            "At −20 dB (1% of total energy), a single track barely shows it, but summing 8–12 tracks "
            "with correlated room rumble steals mix-bus headroom."
        ),
        effect_low="More sensitive (e.g. −25 dB / ~0.3% energy); stricter low-end cleanliness check.",
        effect_high="Less sensitive (e.g. −15 dB / ~3% energy); flags only obvious rumble or stand thumps.",
        when_to_adjust=(
            "Keep at −20 dB for general mix prep.",
            "Use −25 dB for dense live drum/band sessions where low-end buildup compounds across mics.",
            "Use −15 dB to avoid flagging resonant acoustic instruments.",
        ),
        interactions=(
            "Determines which tracks are auto-selected when 'Subsonic filter' (repair_auto_low_cut) is enabled.",
        ),
        impact_scope="phase2",
    ),
    "subsonic_windowed": ParamHelp(
        summary="Localizes subsonic rumble bursts in time on the waveform instead of flagging the whole file.",
        what_it_controls=(
            "When enabled, evaluates subsonic energy per time window so intermittent mic-stand bumps, "
            "footsteps, or P-pops are highlighted at their exact timestamps."
        ),
        when_to_adjust=(
            "Keep enabled to distinguish isolated thumps (better edited out) from continuous rumble (better high-passed).",
        ),
        interactions=(
            "Controls whether Analysis window (ms) and Max reported regions are active for subsonic detection.",
        ),
        impact_scope="phase2",
    ),
    "subsonic_window_ms": ParamHelp(
        summary="Window length in milliseconds for localized subsonic rumble detection.",
        what_it_controls=(
            "Sets the analysis window duration for windowed subsonic detection. Low frequencies have "
            "long wavelengths (30 Hz = 33 ms per cycle), so longer windows yield more accurate low-frequency measurement."
        ),
        effect_low="Finer timestamp precision for short thumps, but lower frequency accuracy below 30 Hz.",
        effect_high="More accurate infrasonic spectral measurement, with broader highlighted regions.",
        when_to_adjust=(
            "Keep at 500 ms for a reliable balance of low-frequency accuracy and timeline localization.",
        ),
        interactions=(
            "Only applies when Windowed analysis (subsonic_windowed) is enabled.",
        ),
        impact_scope="phase2",
    ),
    "subsonic_max_regions": ParamHelp(
        summary="Maximum number of subsonic rumble regions reported per track.",
        what_it_controls=(
            "Limits how many individual windowed subsonic regions are stored in the file report and "
            "drawn as waveform overlays."
        ),
        effect_low="Compact report highlighting the most prominent rumble intervals.",
        effect_high="Shows more individual bumps across long recordings.",
        when_to_adjust=(
            "Keep at 20 for typical songs; increase when auditing long live-venue multitracks.",
        ),
        interactions=(
            "Only applies when Windowed analysis (subsonic_windowed) is enabled.",
        ),
        impact_scope="phase2",
    ),
    "tail_min_exceed_db": ParamHelp(
        summary="How many dB an RMS window must exceed the track's RMS anchor to be flagged as a loud surge.",
        what_it_controls=(
            "Detects sustained passages that sit significantly louder than the track's chosen RMS anchor "
            "(for example, an unexpectedly loud bridge or guitar solo after P95 normalization)."
        ),
        effect_low="More sensitive (e.g. 1.5–2 dB); catches modest dynamic jumps.",
        effect_high="Less sensitive (e.g. 5–6 dB); flags only dramatic level surges that could overload inserts.",
        when_to_adjust=(
            "Keep at 3.0 dB to catch passages that will push analog-modeled inserts noticeably harder than expected.",
            "Raise to 5–6 dB on naturally dynamic vocals or orchestral stems.",
        ),
        interactions=(
            "Directly compares against the anchor computed via RMS anchor strategy and RMS percentile.",
        ),
        impact_scope="phase2",
    ),
    "tail_max_regions": ParamHelp(
        summary="Maximum number of loud tail-exceedance regions reported per track.",
        what_it_controls=(
            "Caps the number of high-energy exceedance intervals listed in the file report and overlaid "
            "on the waveform."
        ),
        effect_low="Shows only the highest/earliest dynamic spikes.",
        effect_high="Lists more exceedance regions on highly dynamic tracks.",
        when_to_adjust=(
            "Keep at 20 for clean summaries; raise if mapping every loud phrase across a long stem.",
        ),
        interactions=(
            "Works together with Minimum tail exceedance (dB) and Tail hop size (ms).",
        ),
        impact_scope="phase2",
    ),
    "tail_hop_ms": ParamHelp(
        summary="Time step (in ms) between successive RMS evaluations during tail-exceedance scanning.",
        what_it_controls=(
            "Controls how finely the RMS window slides across the track when scanning for tail exceedances. "
            "Smaller hops give sharper start/end timestamps at slightly higher CPU cost."
        ),
        effect_low="Higher timing precision (5–10 ms), slightly longer Phase 2 analysis time.",
        effect_high="Faster analysis (25–50 ms), slightly coarser region boundaries.",
        when_to_adjust=(
            "Keep at 10 ms for accurate waveform region markers with fast analysis.",
            "Raise to 25–50 ms only on very large, hour-long multitrack sessions.",
        ),
        interactions=(
            "Slides the RMS window defined by Analysis -> RMS window size (ms).",
        ),
        impact_scope="phase2",
    ),

    # ── Processors -> Peak-Capped RMS (`bimodal_normalize`) ─────────────
    "bimodal_normalize_enabled": ParamHelp(
        summary="Enables the Peak-Capped RMS gain-staging processor during Phase 2 analysis and preparation.",
        what_it_controls=(
            "Turns SessionPrep's core gain-staging engine on or off. When enabled, tracks are analyzed "
            "and normalized to Target RMS while honoring Peak ceiling, and inverse fader offsets are "
            "calculated to preserve the original mix balance."
        ),
        when_to_adjust=(
            "Keep enabled for normal mix-prep workflows.",
            "Disable only when using SessionPrep purely for diagnostic checks or track layout without gain changes.",
        ),
        interactions=(
            "Disabling this removes Peak-Capped RMS gain calculations and sets DAW clip/trim gain offsets to 0 dB.",
        ),
        impact_scope="phase2",
    ),
    "bimodal_normalize_default": ParamHelp(
        summary="Pre-selects Peak-Capped RMS normalization on every track when opening a new folder.",
        what_it_controls=(
            "Controls the initial checkbox state of the Processing column when a project folder is first "
            "analyzed. You can still toggle individual tracks on or off in Phase 2 at any time."
        ),
        when_to_adjust=(
            "Keep checked so all stems are automatically staged on open.",
            "Uncheck if you prefer to opt in to normalization only on selected tracks.",
        ),
        interactions=(
            "Has no effect if Peak-Capped RMS Enabled is turned off.",
        ),
        impact_scope="display",
    ),
    "target_rms": ParamHelp(
        summary="Nominal RMS operating level (in dBFS) for sustained tracks and analog-modeled inserts.",
        what_it_controls=(
            "Sets the target gated RMS level that sustained tracks (vocals, guitars, bass, pads, busses) "
            "are gain-staged to. −18 dBFS matches classic 0 VU analog plugin calibration with healthy headroom."
        ),
        effect_low="Quieter tracks entering inserts (e.g. −20 to −24 dBFS); extra headroom, cleaner analog emulations.",
        effect_high="Hotter tracks entering inserts (e.g. −14 to −16 dBFS); drives compressors/saturators harder.",
        when_to_adjust=(
            "Keep at −18.0 dBFS for standard 0 VU plugin sweet-spot calibration.",
            "Lower to −20.0 dBFS for dense mixes with many summing tracks.",
        ),
        interactions=(
            "Always capped by Peak ceiling (dBFS) — high-crest transient tracks stop at Peak ceiling before reaching Target RMS.",
            "AES17 shifts displayed RMS readouts and targets by +3.01 dB without changing the computed gain.",
        ),
        impact_scope="phase2",
    ),
    "target_peak": ParamHelp(
        summary="Hard sample-peak ceiling (in dBFS) that no normalized track is allowed to exceed.",
        what_it_controls=(
            "Caps the maximum sample peak after normalization. Percussive/high-crest tracks (kicks, snares, "
            "toms, plucked acoustic) hit this peak ceiling first and are classified as Peak-governed so "
            "their transients never clip downstream plugins."
        ),
        effect_low="More peak headroom (e.g. −9 to −12 dBFS); more tracks become peak-governed.",
        effect_high="Hotter transients allowed (e.g. −3 to −1 dBFS); more tracks can reach full Target RMS.",
        when_to_adjust=(
            "Keep at −6.0 dBFS for generous transient headroom before mix-bus processing.",
            "Lower to −9.0 dBFS if using vintage plugins sensitive to hot transient peaks.",
        ),
        interactions=(
            "Works together with Target RMS (dBFS): effective gain = min(gain_to_target_rms, gain_to_peak_ceiling, max_gain_db).",
            "Tracks matching Force peak pattern always target this ceiling directly.",
        ),
        impact_scope="phase2",
    ),
    "max_gain_db": ParamHelp(
        summary="Upper cap (in dB) on automatic positive gain boost applied to very quiet stems.",
        what_it_controls=(
            "Prevents extreme automatic amplification of quiet ambience tracks, distant room mics, or "
            "low-level noise floors. Tracks at or below −70.0 dBFS peak are treated as silent and held at 0.0 dB."
        ),
        effect_low="More conservative boost (e.g. 12–18 dB); keeps very quiet stems from pulling up noise floor.",
        effect_high="Allows heavier recovery boost (up to 36 dB) on severely under-recorded stems.",
        when_to_adjust=(
            "Keep at 24.0 dB for balanced studio protection.",
            "Lower to 12–15 dB if quiet bleed/ambience tracks are getting boosted too aggressively.",
        ),
        interactions=(
            "Caps positive gain only; attenuation (negative gain) on loud tracks is never capped.",
        ),
        impact_scope="phase2",
    ),
    "force_peak": ParamHelp(
        summary="Optional regular expression forcing matching track names to normalize by peak ceiling.",
        what_it_controls=(
            "Any track whose filename matches this case-insensitive regex bypasses Target RMS and is "
            "always normalized directly to Peak ceiling (dBFS). Leave empty to let crest factor decide automatically."
        ),
        when_to_adjust=(
            "Use patterns like 'kick|snare|tom|clap' if you want specific drum close mics strictly peak-aligned.",
            "Leave empty (default) to let Peak-Capped RMS automatically cap transient tracks by crest factor.",
        ),
        interactions=(
            "Matched tracks target Peak ceiling (dBFS) and still honor Max boost (dB).",
        ),
        impact_scope="phase2",
    ),

    # ── DAW Processors -> Pro Tools ─────────────────────────────────────
    "protools_enabled": ParamHelp(
        summary="Makes Pro Tools available as a target DAW in Phase 3 Session Assembly.",
        what_it_controls=(
            "Enables or hides Pro Tools templates in the Phase 3 target DAW selector. "
            "Disabling keeps your saved Pro Tools settings intact without cluttering Phase 3."
        ),
        when_to_adjust=(
            "Disable if you transfer exclusively to DAWproject-compatible DAWs (Cubase, Studio One, Bitwig, etc.).",
        ),
        interactions=(
            "Affects Phase 3 Session Assembly availability only; never requires re-analyzing audio.",
        ),
        impact_scope="phase3",
    ),
    "protools_transfer_backend": ParamHelp(
        summary="Selects direct offline .ptx file generation or live Pro Tools automation via PTSL.",
        what_it_controls=(
            "Chooses how SessionPrep builds the Pro Tools session in Phase 3. Offline .ptx Writer "
            "reads the template .ptxt directly and writes the complete .ptx session and Audio Files/ "
            "folder on disk with no Pro Tools running. Live PTSL + .ptx Hybrid automates a running "
            "Pro Tools instance over gRPC and then applies post-close .ptx patches."
        ),
        option_effects={
            "offline_ptx": "Fast, deterministic offline .ptx creation directly from the .ptxt template — no running Pro Tools instance, gRPC port, or temporary directory needed.",
            "ptsl_hybrid": "Automates a running Pro Tools instance over PTSL gRPC, then patches advanced routing/gain staging on close. Uses the 7 PTSL Connection Settings.",
        },
        when_to_adjust=(
            "Use Offline .ptx Writer (default) for fastest, zero-setup session creation on Windows, macOS, or Linux.",
            "Switch to Live PTSL + .ptx Hybrid only if your workflow specifically requires live Pro Tools PTSL automation.",
        ),
        interactions=(
            "Automatically collapses and disables the 7 PTSL Connection Settings when Offline .ptx Writer is active.",
        ),
        impact_scope="phase3",
    ),
    "protools_project_dir": ParamHelp(
        summary="Default destination folder where newly created Pro Tools session folders are saved.",
        what_it_controls=(
            "Sets the base directory for new Pro Tools sessions created in Phase 3. When set, "
            "clicking Create writes directly into <Project directory>/<ProjectName>/<ProjectName>.ptx "
            "plus Audio Files/ without a folder prompt. Leave empty to choose a parent folder on "
            "each Create (starting from Global › Default project directory or the current session folder)."
        ),
        when_to_adjust=(
            "Set to your studio's main Mix Sessions drive/folder for one-click Phase 3 creation and Batch Mode.",
            "Leave empty if every client project lives on a different drive or folder.",
        ),
        interactions=(
            "Applies identically to normal Create and Batch Mode (Enqueue >> prompts once when empty so Run Batch stays unattended).",
        ),
        impact_scope="phase3",
    ),
    "protools_enable_blank_project": ParamHelp(
        summary="Expose the built-in zero-template 'Blank Pro Tools Project' target.",
        what_it_controls=(
            "When checked, you can synthesize a fresh Pro Tools .ptx session from scratch without "
            "configuring a .ptxt template. Routing Folders and stereo buses routed to Out 1-2 are "
            "auto-created from active SessionPrep groups."
        ),
        when_to_adjust=(
            "Keep enabled to start new Pro Tools sessions immediately without preparing a mix template.",
            "Uncheck to hide 'Blank Pro Tools Project' from the Phase 3 DAW target dropdown when you only use studio templates.",
        ),
        interactions=(
            "Blank Pro Tools Project uses the default +12.0 dB fader ceiling and creates Mix/Edit groups and Clip Gain + Inverse Fader staging automatically.",
        ),
        impact_scope="phase3",
    ),
    "protools_gain_mode": ParamHelp(
        summary="Controls how Phase 2 normalization gain and inverse mix-balance faders are written into Pro Tools.",
        what_it_controls=(
            "Determines where SessionPrep places the positive/negative normalization gain (g) and whether "
            "an equal-and-opposite fader offset (−g) is written to keep the client's original rough-mix "
            "balance intact at playback."
        ),
        option_effects={
            "clip_gain_and_fader": "Writes +g to Clip Gain (pre-insert sweet spot) and −g to Track Fader (preserves rough-mix balance). Recommended default.",
            "clip_gain_unity": "Writes +g to Clip Gain and leaves all Track Faders at 0.0 dB unity — starts from an equal-loudness static canvas.",
            "fader_only": "Leaves Clip Gain at 0.0 dB; writes inverse balance faders (−g) only when audio has baked normalization gain, or 0.0 dB on unity-gain sources.",
            "none": "Writes 0.0 dB Clip Gain and 0.0 dB Faders — transfers audio with no Phase 2 gain staging or inverse balance offsets.",
        },
        when_to_adjust=(
            "Keep Clip Gain + Inverse Fader when you want optimal insert levels AND the client's rough mix intact.",
            "Choose Clip Gain (Unity Faders) if you prefer every track starting at 0 dB with balanced nominal loudness.",
            "Phase 2 Prepare writes unity-gain repaired WAVs automatically routed into Phase 3, so Clip Gain and inverse faders stay non-destructive across both raw and repaired tracks.",
        ),
        interactions=(
            "Watch the live Signal Chain Preview below to see exact Clip Gain, Track Fader, and Bus Slot A staging.",
            "Inverse faders respect Analysis -> Fader headroom (dB).",
        ),
        impact_scope="phase3",
    ),
    "protools_trim_plugin": ParamHelp(
        summary="Preferred Slot A gain-trim AAX plugin auto-inserted on busses when calibration requires trim.",
        what_it_controls=(
            "Selects which supported AAX gain-trim plugin SessionPrep inserts into Slot A of Routing "
            "Folders or Subgroup Aux busses when bus staging requires pre-insert gain trim. Third-party "
            "choices are cross-validated against your local Pro Tools AAX plugin cache; stock Avid Trim "
            "is always available."
        ),
        option_effects={
            "auto": "Prefers the matching trim donor already present in your .ptxt template, falling back to stock Avid Trim if none is present.",
            "trim": "Always use stock Avid Trim (ships with every Pro Tools installation).",
            "trackcontrol": "Prefer DMG Audio TrackControl (requires AAX installation or template donor).",
            "protility": "Prefer Process.Audio Protility (requires AAX installation or template donor).",
        },
        when_to_adjust=(
            "Keep Auto so templates with TrackControl or Protility stay consistent while fresh templates safely use Avid Trim.",
            "Pick an explicit plugin if you standardize on one trim plugin across all sessions.",
        ),
        interactions=(
            "Used when Stage Folder & Subgroup Bus Faders needs Slot A trim on a bus.",
            "If a saved preset names a plugin missing from this machine's AAX cache, your saved value is preserved with an amber warning.",
        ),
        impact_scope="phase3",
    ),
    "protools_stage_bus_faders": ParamHelp(
        summary="Simulates the template routing graph to calibrate Folder and Subgroup Aux bus levels.",
        what_it_controls=(
            "Reconstructs your template's complete signal-flow DAG (tracks -> routing folders -> subgroup "
            "auxes -> mix bus), sums the staged audio tracks through the configured Pan Law, and pre-sets "
            "bus faders (and Slot A trim when needed) so subgroup inserts hit healthy operating levels "
            "without clipping."
        ),
        when_to_adjust=(
            "Keep enabled for multi-bus mix templates so drum, vocal, and instrument busses don't overload when 20+ tracks sum.",
            "Disable if you want all template bus faders left untouched at their template defaults.",
        ),
        interactions=(
            "Uses Signal-Flow Pan Law (dB) during summing and Gain Insert Plugin (Slot A) when bus trim is needed.",
            "Previewed live in Phase 3's Signal Flow view.",
        ),
        impact_scope="phase3",
    ),
    "protools_pan_law_db": ParamHelp(
        summary="Fallback pan depth (in dB) used when summing mono and panned tracks through the Pro Tools bus graph.",
        what_it_controls=(
            "Offline .ptx/.ptxt templates automatically read and honor the session's declared Pro Tools Pan Depth "
            "(−2.5, −3.0, −4.5, or −6.0 dB). This fallback is used for PTSL transfers or legacy files whose pan depth "
            "cannot be read."
        ),
        effect_low="Deeper center attenuation (e.g. −4.5 to −6.0 dB); mono tracks sum quieter into stereo busses.",
        effect_high="Shallower center attenuation (e.g. 0.0 to −2.5 dB); mono tracks sum hotter into stereo busses.",
        when_to_adjust=(
            "Only needed for PTSL transfers or legacy templates without a readable pan depth; match Setup -> Session -> Pan Depth in Pro Tools (default −3.0 dB; legacy templates often use −2.5 dB).",
        ),
        interactions=(
            "Only used when Stage Folder & Subgroup Bus Faders is enabled and the template does not declare a pan depth.",
        ),
        impact_scope="phase3",
    ),
    "protools_auto_route_folders": ParamHelp(
        summary="Routes each imported audio track's Main Output directly to its assigned Routing Folder bus.",
        what_it_controls=(
            "When enabled, every audio track placed into a Routing Folder has its Main Output assigned "
            "to that Routing Folder's input bus automatically."
        ),
        when_to_adjust=(
            "Keep enabled so tracks immediately flow through your template's folder busses.",
            "Disable only if your template relies on manual routing or non-routing Basic Folders.",
        ),
        interactions=(
            "Required for accurate downstream bus summing when Stage Folder & Subgroup Bus Faders is enabled.",
        ),
        impact_scope="phase3",
    ),
    "protools_auto_group_folders": ParamHelp(
        summary="Creates or updates a Pro Tools Mix/Edit Group for the audio tracks inside each populated folder.",
        what_it_controls=(
            "Automatically builds a Pro Tools track group for every folder that receives audio tracks, "
            "making it easy to solo, mute, edit, or trim entire instrument sections together."
        ),
        when_to_adjust=(
            "Keep enabled for immediate section-level group control upon opening the session.",
            "Disable if you prefer building Pro Tools groups manually.",
        ),
        interactions=(
            "Group mode is controlled by Pro Tools Group Type; VCA wiring is controlled by Link Groups to Template VCAs.",
        ),
        impact_scope="phase3",
    ),
    "protools_link_template_vcas": ParamHelp(
        summary="Links each auto-created folder group to its matching VCA Master track in the template.",
        what_it_controls=(
            "When a template includes VCA Masters matching your folder groups, SessionPrep automatically "
            "assigns each populated folder's Pro Tools group to its corresponding VCA Master."
        ),
        when_to_adjust=(
            "Keep enabled if your Pro Tools template uses VCA masters for Drums, Bass, Guitars, or Vocals.",
            "Disable if you want folder groups independent of template VCAs.",
        ),
        interactions=(
            "Requires Auto-group Folder Tracks enabled AND Pro Tools Group Type set to Mix/Edit or Mix (Edit-only groups cannot link to VCAs).",
        ),
        impact_scope="phase3",
    ),
    "protools_group_type": ParamHelp(
        summary="Selects whether auto-created folder groups are Mix/Edit, Mix-only, or Edit-only in Pro Tools.",
        what_it_controls=(
            "Sets the Pro Tools group type assigned to every group created by Auto-group Folder Tracks."
        ),
        option_effects={
            "Mix/Edit": "Links both Mix (fader/mute/solo/VCA) and Edit (selection/clips) operations. Recommended default.",
            "Mix": "Links mixer faders, mutes, solos, and VCA assignment while keeping timeline edits independent.",
            "Edit": "Links timeline edits only — note that Pro Tools does not allow Edit-only groups to link to VCA masters.",
        },
        when_to_adjust=(
            "Keep Mix/Edit for standard drum/vocal/guitar section workflows.",
            "Choose Mix if you want VCA control without accidentally editing all tracks in a folder together.",
        ),
        interactions=(
            "Only applies when Auto-group Folder Tracks is enabled.",
            "Choosing Edit prevents Link Groups to Template VCAs from linking VCAs.",
        ),
        impact_scope="phase3",
    ),
    "protools_remove_unused_aux_tracks": ParamHelp(
        summary="Removes template Aux busses left with zero surviving upstream tracks or sends.",
        what_it_controls=(
            "After empty template folders are pruned, walks the template's routing graph and removes "
            "any downstream Aux bus that no longer receives audio from any populated track or send "
            "(protecting master/print/monitor stems)."
        ),
        when_to_adjust=(
            "Keep enabled for a clean mixer showing only active busses for the current song's instrumentation.",
            "Disable if you want unused FX returns or empty parallel busses kept ready in the mixer.",
        ),
        interactions=(
            "Runs after empty folder cleanup during Phase 3 session generation.",
        ),
        impact_scope="phase3",
    ),
    "protools_temp_dir": ParamHelp(
        summary="Optional scratch folder for temporary Pro Tools sessions during Live PTSL inspection.",
        what_it_controls=(
            "Sets where Live PTSL + .ptx Hybrid creates short-lived scratch sessions when inspecting "
            "templates. Leave empty to use the operating system's standard temporary directory."
        ),
        when_to_adjust=(
            "Set to a fast local SSD if your OS temp drive is slow or restricted by antivirus.",
            "Ignored completely in Offline .ptx Writer mode.",
        ),
        interactions=(
            "Active only when Transfer Mode = Live PTSL + .ptx Hybrid.",
        ),
        impact_scope="phase3",
    ),
    "protools_company_name": ParamHelp(
        summary="Company identifier sent during the Pro Tools PTSL gRPC client registration handshake.",
        what_it_controls=(
            "Identifies the client company string during Pro Tools Scripting Library (PTSL) session "
            "registration. Pro Tools requires non-empty company and application names."
        ),
        when_to_adjust=(
            "Keep the default ('github.com') unless your studio uses custom PTSL logging filters.",
        ),
        interactions=(
            "Active only when Transfer Mode = Live PTSL + .ptx Hybrid.",
        ),
        impact_scope="phase3",
    ),
    "protools_application_name": ParamHelp(
        summary="Application identifier sent during the Pro Tools PTSL gRPC client registration handshake.",
        what_it_controls=(
            "Identifies the client application name to Pro Tools' PTSL host when opening a live "
            "scripting connection."
        ),
        when_to_adjust=(
            "Keep the default ('sessionprep') unless customizing studio automation telemetry.",
        ),
        interactions=(
            "Active only when Transfer Mode = Live PTSL + .ptx Hybrid.",
        ),
        impact_scope="phase3",
    ),
    "protools_host": ParamHelp(
        summary="Hostname or IP address where Pro Tools' PTSL gRPC server is listening.",
        what_it_controls=(
            "Network host target used by Live PTSL + .ptx Hybrid to connect to a running Pro Tools instance."
        ),
        when_to_adjust=(
            "Keep 'localhost' when Pro Tools runs on the same computer.",
            "Enter a LAN IP address only if controlling Pro Tools on another workstation (with firewall access).",
        ),
        interactions=(
            "Pairs with Port (default 31416); active only in Live PTSL + .ptx Hybrid mode.",
        ),
        impact_scope="phase3",
    ),
    "protools_port": ParamHelp(
        summary="TCP port number of Pro Tools' PTSL gRPC server (Pro Tools default: 31416).",
        what_it_controls=(
            "Specifies the TCP port used for live Pro Tools PTSL communication."
        ),
        effect_low="Custom lower port number (must match Pro Tools PTSL host configuration).",
        effect_high="Custom higher port number (must match Pro Tools PTSL host configuration).",
        when_to_adjust=(
            "Keep at 31416 (Avid's standard PTSL port) unless you run a custom tunnel or proxy.",
        ),
        interactions=(
            "Pairs with Host; active only in Live PTSL + .ptx Hybrid mode.",
        ),
        impact_scope="phase3",
    ),
    "protools_command_delay": ParamHelp(
        summary="Pause (in seconds) inserted between sequential live Pro Tools PTSL commands.",
        what_it_controls=(
            "Adds a short stabilization delay between Pro Tools UI/PTSL operations (folder selection, "
            "audio import, routing) so slower systems or heavy templates finish each step cleanly."
        ),
        effect_low="Faster live transfer (0.1–0.3 s), higher risk of race conditions on busy machines.",
        effect_high="More reliable on large templates or heavy plugin scans (1.0–2.0 s), slower overall transfer.",
        when_to_adjust=(
            "Keep at 0.5 s for typical machines; raise to 1.0–1.5 s if Pro Tools drops commands on huge templates.",
        ),
        interactions=(
            "Active only when Transfer Mode = Live PTSL + .ptx Hybrid.",
        ),
        impact_scope="phase3",
    ),
    "protools_template_create_timeout": ParamHelp(
        summary="Maximum wait time (in seconds) for Pro Tools to instantiate a session from a template.",
        what_it_controls=(
            "Sets how long Live PTSL waits for Pro Tools to finish creating and opening a new session "
            "from your template before reporting a timeout error."
        ),
        effect_low="Fails faster if Pro Tools is stuck on a modal dialog.",
        effect_high="Gives massive orchestral or plugin-heavy templates more time to load.",
        when_to_adjust=(
            "Keep at 60 s for standard templates; raise to 120–180 s if your template loads dozens of VI/AAX plugins.",
        ),
        interactions=(
            "Active only when Transfer Mode = Live PTSL + .ptx Hybrid.",
        ),
        impact_scope="phase3",
    ),
    "protools_strip_scope": ParamHelp(
        summary="Selects which tracks receive automatic non-destructive Strip Silence subclip placement.",
        what_it_controls=(
            "Controls whether SessionPrep splits silent gaps into non-destructive Pro Tools subclips "
            "during Phase 3 Session Assembly. The original full WAV file remains intact in the Clip List so "
            "clip handles can always be extended later in Pro Tools."
        ),
        option_effects={
            "off": "Disables automatic Strip Silence globally; individual tracks can still be opted in via Force On or Custom in Phase 3.",
            "group_opt_in": "Applies Strip Silence only to tracks whose group has Strip Silence enabled in Preferences -> Global -> Groups (with per-track Phase 3 overrides). Recommended conservative default.",
            "all_tracks": "Applies Strip Silence to every audio track unless overridden to Force Off in Phase 3.",
        },
        when_to_adjust=(
            "Keep Opt-in by group for safe cleanup on spot mics and vocals without touching rooms, overheads, or sustained ambience.",
            "Switch to Off if you prefer untouched whole-file clips across the entire session.",
        ),
        interactions=(
            "Group opt-ins are configured in Preferences -> Global -> Groups; per-track overrides and live preview live in Phase 3 -> Waveform preview.",
            "Works in both Offline .ptx Writer and Live PTSL + .ptx Hybrid modes.",
        ),
        impact_scope="phase3",
    ),
    "protools_strip_threshold_db": ParamHelp(
        summary="Peak level (in dBFS) below which audio is treated as silence when creating subclips.",
        what_it_controls=(
            "Sets the channel-linked peak detection threshold used to separate active audio from silence. "
            "Stereo and multichannel tracks evaluate the maximum peak across all channels together so "
            "L/R clips never split at different positions."
        ),
        effect_low="Conservative (−72 to −60 dB): removes only true silence/floor noise while preserving faint room bleed and decay tails.",
        effect_high="Tight spot-mic gate (−48 to −30 dB): isolates close-mic hits (toms, snare, kick) against neighboring bleed.",
        when_to_adjust=(
            "Keep at −60.0 dB for safe conservative session-wide defaults.",
            "Tune live per track in Phase 3 -> Waveform preview where dragging the slider updates cut markings immediately.",
        ),
        interactions=(
            "Evaluated against Raw or Post-Clip Gain peaks according to Detection Reference.",
            "Tracks with DC offset above this threshold are safely left untouched as a single whole clip.",
        ),
        impact_scope="phase3",
    ),
    "protools_strip_min_duration_ms": ParamHelp(
        summary="Shortest silent gap (in ms) between active phrases that will be stripped.",
        what_it_controls=(
            "Bridges any internal silent pause shorter than this duration so musical pauses, breaths, and "
            "drum fills stay continuous. Leading and trailing silence before the first or after the last "
            "active phrase trims directly to Clip Start Pad / Clip End Pad (matching Pro Tools Strip Silence)."
        ),
        effect_low="Tighter editing (100–500 ms): cuts shorter pauses between hits or phrases, producing more subclips.",
        effect_high="Conservative (1500–3000 ms): strips only long empty passages such as unused verses or tom rests.",
        when_to_adjust=(
            "Keep at 1500 ms so natural gaps between phrases stay intact.",
            "Lower to 400–800 ms on close-miked toms or percussive spot mics.",
        ),
        interactions=(
            "Works with Clip Start Pad and Clip End Pad — overlapping padded regions merge automatically into one continuous subclip.",
        ),
        impact_scope="phase3",
    ),
    "protools_strip_start_pad_ms": ParamHelp(
        summary="Pre-roll margin (in ms) preserved ahead of every detected audio onset.",
        what_it_controls=(
            "Extends each kept subclip earlier than the first above-threshold block so soft consonant "
            "attacks, breaths, and stick/pick transients are never clipped. Touching or overlapping "
            "padded subclips merge cleanly into one clip."
        ),
        effect_low="Tighter leading cuts (0–10 ms); minimal bleed before hits, higher risk of cutting soft attacks.",
        effect_high="Generous pre-roll (50–250 ms); preserves inhales, pick noise, and swelling entrances.",
        when_to_adjust=(
            "Keep at 25 ms for safe transient and vocal-onset protection.",
            "Keep Clip Start Pad >= Boundary Micro-Fade so the fade-in finishes before the main transient.",
        ),
        interactions=(
            "When Clip Start Pad is shorter than Boundary Micro-Fade, the in-clip fade-in ramps across the start of the active transient.",
        ),
        impact_scope="phase3",
    ),
    "protools_strip_end_pad_ms": ParamHelp(
        summary="Post-roll release margin (in ms) preserved after every active audio phrase.",
        what_it_controls=(
            "Extends each kept subclip past the last above-threshold block so natural instrument ring-out, "
            "vocal tails, and room decay fade smoothly instead of chopping abruptly."
        ),
        effect_low="Shorter tails (10–40 ms); tighter gating on fast percussive hits.",
        effect_high="Longer tails (150–1000 ms); protects cymbal wash, acoustic sustain, and reverb decay.",
        when_to_adjust=(
            "Keep at 100 ms for clean conservative release protection.",
            "Raise to 250–500 ms on resonant toms, acoustic guitars, or reverberant vocals.",
        ),
        interactions=(
            "Adjacent subclips whose End Pad and Start Pad touch or overlap merge into a single subclip automatically.",
        ),
        impact_scope="phase3",
    ),
    "protools_strip_micro_fade_ms": ParamHelp(
        summary="Fade-in and fade-out duration (in ms) written onto internal Strip Silence cut edges.",
        what_it_controls=(
            "Adds short, click-free boundary fades at every newly created internal subclip edge (never at "
            "file start sample 0 or file end). Automatically clamped to at most half the clip length so "
            "fade-in and fade-out never collide on short regions. Set to 0.0 ms to disable."
        ),
        effect_low="Crisper cuts (0–2 ms); 0.0 ms omits fades completely.",
        effect_high="Softer transitions (5–20 ms); smoother room-tone cross-ins on noisy tracks.",
        when_to_adjust=(
            "Keep at 3.0 ms for transparent click-free edits.",
            "Set to 0.0 ms if you prefer to apply custom batch fades inside Pro Tools afterward.",
        ),
        interactions=(
            "Best kept <= Clip Start Pad so fade-ins stay inside the pre-roll margin before transients.",
        ),
        impact_scope="phase3",
    ),
    "protools_strip_detection_ref": ParamHelp(
        summary="Selects whether Strip Threshold compares against raw source audio or post-Clip Gain audio.",
        what_it_controls=(
            "Determines whether Phase 2's Clip Gain adjustment is factored into the Strip Silence "
            "threshold comparison. Raw source audio keeps threshold behavior identical regardless of "
            "normalization changes; Post-Clip Gain matches the level audible after Pro Tools Clip Gain."
        ),
        option_effects={
            "raw": "Evaluate peaks on the source audio transferred to the DAW (original file or auto-routed unity-gain repaired WAV). Recommended predictable default.",
            "post_gain": "Shift the effective detection level by each track's Phase 2 Clip Gain offset before comparing against Strip Threshold.",
        },
        when_to_adjust=(
            "Keep Raw source audio so quiet stems do not unexpectedly lose threshold margin when boosted.",
            "Switch to Post-Clip Gain if you prefer setting thresholds in normalized post-Clip Gain dBFS.",
        ),
        interactions=(
            "Only differs from Raw when Pro Tools Gain Staging applies a non-zero Clip Gain offset.",
        ),
        impact_scope="phase3",
    ),
    "protools_strip_all_silent_policy": ParamHelp(
        summary="Safety rule when an opted-in track remains entirely below Strip Threshold.",
        what_it_controls=(
            "Protects quiet tracks (such as room mics, subtle pads, or mis-thresholded stems) from "
            "disappearing silently during transfer when no block exceeds Strip Threshold."
        ),
        option_effects={
            "keep_whole_warn": "Keep the full original clip untouched on the track and highlight an amber warning in Phase 3. Recommended safe default.",
            "skip_empty": "Create the track cleanly with zero audio clips placed on the timeline.",
        },
        when_to_adjust=(
            "Keep 'Keep whole clip untouched + warn' unless you intentionally want silent stems created as empty tracks.",
        ),
        interactions=(
            "Clip Gain staging automatically skips 0-clip tracks when Skip empty track is selected.",
        ),
        impact_scope="phase3",
    ),

    # ── DAW Processors -> DAWproject ────────────────────────────────────
    "dawproject_enabled": ParamHelp(
        summary="Makes DAWproject export available as a target DAW in Phase 3 Session Assembly.",
        what_it_controls=(
            "Enables or hides DAWproject mix templates in Phase 3. DAWproject files open in "
            "Studio One, Cubase, Nuendo, Bitwig Studio, and other DAWproject-compatible hosts."
        ),
        when_to_adjust=(
            "Disable if you work exclusively in Pro Tools.",
        ),
        interactions=(
            "Affects Phase 3 Session Assembly availability only; never requires re-analyzing audio.",
        ),
        impact_scope="phase3",
    ),
    "dawproject_project_dir": ParamHelp(
        summary="Default destination folder where newly exported .dawproject files are saved.",
        what_it_controls=(
            "Sets the base directory for generated DAWproject exports in Phase 3. When set, "
            "clicking Create writes directly to <Project directory>/<ProjectName>.dawproject "
            "without a save dialog (confirming before overwriting an existing file). Leave empty "
            "to choose a save location on each Create (starting from Global › Default project "
            "directory or the current session folder)."
        ),
        when_to_adjust=(
            "Set to your DAW projects folder for fast one-click exports.",
            "Leave empty if each client project is saved into a different folder.",
        ),
        interactions=(
            "Each template's individual .dawproject template path and fader ceiling are set in Mix Templates below.",
            "Applies identically to normal Create and Batch Mode (Enqueue >> prompts once when empty so Run Batch stays unattended).",
        ),
        impact_scope="phase3",
    ),
    "dawproject_enable_blank_project": ParamHelp(
        summary="Expose the built-in zero-template 'Blank DAWproject' target.",
        what_it_controls=(
            "When checked, you can synthesize a fresh .dawproject archive from scratch without "
            "configuring a template file. Submix Folder tracks routed to Master are auto-created "
            "from active SessionPrep groups."
        ),
        when_to_adjust=(
            "Keep enabled to export clean .dawproject sessions immediately without preparing a mix template.",
            "Uncheck to hide 'Blank DAWproject' from the Phase 3 DAW target dropdown when you only use saved templates.",
        ),
        interactions=(
            "Blank DAWproject uses the default +6.0 dB fader ceiling. In 'Auto (Template)' Slot 1 Trim mode with no template VST3 donor, leaf tracks stay at 0.0 dB to protect mix balance; choose TrackControl/Protility or Clip Gain + Inverse Fader to gain-stage leaf tracks.",
        ),
        impact_scope="phase3",
    ),
    "dawproject_gain_mode": ParamHelp(
        summary="Controls how Phase 2 normalization gain and inverse faders are written into DAWproject.",
        what_it_controls=(
            "Determines how track gain staging is split between pre-insert Slot 1 VST3 Trim "
            "(or DAWproject Clip Gain) and DAWproject channel faders."
        ),
        option_effects={
            "trim_and_fader": "Stages +g pre-insert via Slot 1 VST3 Trim and writes −g inverse channel faders to preserve rough-mix balance. Recommended cross-DAW default (verified in Cubase 16 & Bitwig 6).",
            "trim_unity": "Stages +g pre-insert via Slot 1 VST3 Trim and keeps all channel faders at 0.0 dB unity.",
            "clip_gain_and_fader": "Writes DAWproject Clip Gain (+g) with −g inverse channel faders. Verified in Bitwig Studio 6; Cubase 16 ignores DAWproject clip-gain lanes on import.",
            "clip_gain_unity": "Writes DAWproject Clip Gain (+g) with 0.0 dB unity faders. Verified in Bitwig Studio 6; Cubase 16 ignores DAWproject clip-gain lanes on import.",
            "fader_only": "Leaves Slot 1 Trim and Clip Gain at 0.0 dB; writes inverse channel faders (−g) only when audio has baked normalization gain, or 0.0 dB on unity-gain sources.",
            "none": "Transfers tracks at unity (0.0 dB) with no Phase 2 gain staging or inverse balance faders.",
        },
        when_to_adjust=(
            "Keep Slot 1 Trim + Inverse Fader for cross-DAW pre-insert gain staging with rough-mix balance intact (works in both Cubase 16 and Bitwig 6).",
            "Choose Clip Gain + Inverse Fader (or Unity) only for hosts like Bitwig Studio 6 that import DAWproject clip-gain lanes.",
            "Phase 2 Prepare writes unity-gain repaired WAVs automatically routed into Phase 3, so Slot 1 Trim / Clip Gain and inverse faders stay non-destructive across both raw and repaired tracks.",
        ),
        interactions=(
            "Watch the live Signal Chain Preview below for the exact Clip Gain, Slot 1 Trim, Track Fader, and Bus flow.",
            "Pre-insert VST3 gain patching uses 'Apply Gain to Inserted VST3 Trim' (enabled by default); when unchecked on unprocessed sources in trim modes, both Slot 1 Trim and Track Fader stay at 0.0 dB.",
        ),
        impact_scope="phase3",
    ),
    "dawproject_insert_track_trim": ParamHelp(
        summary="Inserts a verified Slot 1 VST3 trim plugin onto every imported audio track.",
        what_it_controls=(
            "Places a supported VST3 trim plugin (DMG TrackControl or Process.Audio Protility) into "
            "Slot 1 of each created audio track—cloning from your .dawproject template or synthesizing "
            "a calibrated preset when an explicit plugin is selected."
        ),
        when_to_adjust=(
            "Keep enabled so every track starts with a calibrated Slot 1 trim insert ready to tweak.",
            "Disable if you prefer clean insert racks with no auto-inserted VST3 plugins (or when using Clip Gain modes).",
        ),
        interactions=(
            "Gain Insert Plugin (Slot 1) stays active whenever either this OR 'Apply Gain to Inserted VST3 Trim' is checked.",
            "In Clip Gain, Fader Only, or None modes, enabled Slot 1 inserts stay safely at unity (0.0 dB).",
        ),
        impact_scope="phase3",
    ),
    "dawproject_trim_plugin": ParamHelp(
        summary="Selects which supported VST3 trim plugin to insert into Slot 1 (template donor or auto-synthesized).",
        what_it_controls=(
            "Chooses the preferred VST3 trim plugin for Slot 1 on audio tracks and calibrated submix "
            "busses. Auto uses the template's donor only (never injecting an uninstalled plugin); "
            "explicit TrackControl or Protility clones from the template when present or automatically "
            "synthesizes a calibrated VST3 .vstpreset on zero-donor templates."
        ),
        option_effects={
            "auto": "Automatically picks the most-used supported trim donor already present in the .dawproject template (donor-only; skips cleanly if none exists).",
            "trackcontrol": "Use DMG Audio TrackControl VST3 (clones from template if present, or synthesizes a calibrated VST3 preset automatically).",
            "protility": "Use Process.Audio Protility VST3 (clones from template if present, or synthesizes a calibrated VST3 preset automatically).",
        },
        when_to_adjust=(
            "Keep Auto when your template already carries your preferred trim donor.",
            "Choose TrackControl or Protility explicitly to enable zero-donor synthesis on templates that do not contain a trim plugin yet.",
        ),
        interactions=(
            "Automatically disabled only when BOTH 'Insert VST3 Trim on Audio Tracks (Slot 1)' and 'Apply Gain to Inserted VST3 Trim' are unchecked.",
        ),
        impact_scope="phase3",
    ),
    "dawproject_apply_trim_gain": ParamHelp(
        summary="Patches the computed dB gain directly into inserted VST3 .vstpreset state.",
        what_it_controls=(
            "When enabled (default), SessionPrep writes the exact calibrated gain value directly into "
            "TrackControl or Protility VST3 .vstpreset binary state for tracks and staged busses "
            "(verified in Cubase 16 & Bitwig 6). Uncheck to insert plugins safely at unity (0.0 dB)."
        ),
        when_to_adjust=(
            "Keep enabled for full automatic pre-insert VST3 gain staging on tracks and busses.",
            "Uncheck if you want Slot 1 TrackControl/Protility plugins inserted at unity (0.0 dB) for manual dialing.",
        ),
        interactions=(
            "Also enables Gain Insert Plugin (Slot 1) even when track-level insertion is unchecked, for calibrated bus Slot 1 auto-insertion.",
        ),
        impact_scope="phase3",
    ),
    "dawproject_stage_bus_faders": ParamHelp(
        summary="Simulates the DAWproject routing graph to calibrate routing-folder and submix bus faders.",
        what_it_controls=(
            "Reconstructs the template's routing DAG, sums the staged audio tracks using the configured "
            "Pan Law, and pre-sets folder and submix bus faders within each template's Fader Ceiling (dB)."
        ),
        when_to_adjust=(
            "Keep enabled so summed submixes arrive at sensible levels without hitting the fader ceiling.",
            "Disable if you want all submix bus faders kept at their original template values.",
        ),
        interactions=(
            "Uses Signal-Flow Pan Law (dB) and each template row's Fader Ceiling (dB) setting.",
        ),
        impact_scope="phase3",
    ),
    "dawproject_pan_law_db": ParamHelp(
        summary="Pan depth (in dB) used when summing mono and panned tracks through the DAWproject bus graph.",
        what_it_controls=(
            "Matches your target DAW's pan law (−3.0 dB constant power is standard in Cubase, Studio One, "
            "and Bitwig) so predicted bus sums match actual DAW playback."
        ),
        effect_low="Deeper center attenuation (e.g. −4.5 to −6.0 dB); mono tracks sum quieter into stereo busses.",
        effect_high="Shallower center attenuation (e.g. 0.0 to −2.5 dB); mono tracks sum hotter into stereo busses.",
        when_to_adjust=(
            "Keep at −3.0 dB for constant-power stereo panning; adjust if your DAW project uses −4.5 dB or −6.0 dB.",
        ),
        interactions=(
            "Only used when Stage Folder & Submix Bus Faders is enabled.",
        ),
        impact_scope="phase3",
    ),
    "dawproject_remove_unused_buses": ParamHelp(
        summary="Removes template submix buses that have no surviving upstream tracks or sends.",
        what_it_controls=(
            "After empty folder cleanup, strips out orphaned submix buses from the exported .dawproject "
            "so your mixer stays uncluttered with only active instrument and FX paths."
        ),
        when_to_adjust=(
            "Keep enabled for lean sessions tailored to the imported tracks.",
            "Disable if you want empty template submix buses kept for later overdubs or FX routing.",
        ),
        interactions=(
            "Runs during Phase 3 DAWproject export after folder assignment.",
        ),
        impact_scope="phase3",
    ),
    "dawproject_strip_scope": ParamHelp(
        summary="Controls which audio tracks receive non-destructive Strip Silence subclip placement in DAWproject exports.",
        what_it_controls=(
            "Splits silent gaps out of intermittent tracks by writing multiple non-destructive <Clip> regions "
            "(playStart/playStop + micro-fades) referencing the single embedded audio file."
        ),
        option_effects={
            "off": "Disables Strip Silence globally unless overridden per track in Phase 3.",
            "group_opt_in": "Applies Strip Silence only to opted-in groups (e.g. Kick, Snare, Toms, Vox, BGs, FX) plus per-track overrides. Recommended default.",
            "all_tracks": "Applies Strip Silence to every audio track unless explicitly forced off per track.",
        },
        when_to_adjust=(
            "Keep 'Opt-in by group' for safe defaults on spot mics and vocals while leaving room mics and overheads untouched.",
        ),
        interactions=(
            "Uses the per-group Strip Silence checkboxes in Global > Groups and per-track overrides in Phase 3.",
        ),
        impact_scope="phase3",
    ),
    "dawproject_strip_threshold_db": ParamHelp(
        summary="Peak level (in dBFS) below which audio is treated as silence when creating DAWproject subclips.",
        what_it_controls=(
            "Compares 1 ms channel-linked peak blocks against this threshold to decide which passages are active "
            "and which silent gaps can be removed non-destructively."
        ),
        effect_low="More conservative (−72 to −96 dB); preserves very quiet detail and room tails.",
        effect_high="More aggressive (−48 to −24 dB); cuts higher-level bleed between phrases.",
        when_to_adjust=(
            "Keep at −60.0 dB for a conservative default; tune per track live in the Phase 3 waveform preview.",
        ),
        interactions=(
            "Evaluated against Raw source audio or Post-Slot 1 Trim audio depending on Detection Reference.",
        ),
        impact_scope="phase3",
    ),
    "dawproject_strip_min_duration_ms": ParamHelp(
        summary="Minimum silent gap length (in ms) required before splitting a track into separate <Clip> subclips.",
        what_it_controls=(
            "Prevents rapid micro-chopping between closely spaced hits or syllables; gaps shorter than this "
            "duration stay continuous inside one clip."
        ),
        effect_low="Splits shorter pauses (100–500 ms); produces more individual clips.",
        effect_high="Splits only long silent passages (2000–5000 ms); keeps phrases intact.",
        when_to_adjust=(
            "Keep at 1500 ms for clean musical phrasing; shorten for sparse spot hits if desired.",
        ),
        interactions=(
            "Overlapping Clip Start Pad and Clip End Pad margins merge adjacent subclips automatically.",
        ),
        impact_scope="phase3",
    ),
    "dawproject_strip_start_pad_ms": ParamHelp(
        summary="Pre-roll margin (in ms) preserved ahead of every detected audio onset.",
        what_it_controls=(
            "Extends each kept <Clip> earlier than the first above-threshold block so breaths, pick attacks, "
            "and soft transients are never truncated."
        ),
        effect_low="Tighter leading edges (0–10 ms); higher risk of clipping soft attacks.",
        effect_high="Generous pre-roll (50–250 ms); preserves inhales and swelling entrances.",
        when_to_adjust=(
            "Keep at 25 ms (and >= Boundary Micro-Fade) so fade-ins complete before the main transient.",
        ),
        interactions=(
            "Touching or overlapping padded subclips merge cleanly into one continuous <Clip>.",
        ),
        impact_scope="phase3",
    ),
    "dawproject_strip_end_pad_ms": ParamHelp(
        summary="Post-roll release margin (in ms) preserved after every active audio phrase.",
        what_it_controls=(
            "Extends each kept <Clip> past the last above-threshold block so natural instrument sustain, "
            "vocal tails, and room decay fade cleanly."
        ),
        effect_low="Shorter tails (10–40 ms); tighter gating on dry percussive hits.",
        effect_high="Longer tails (150–1000 ms); protects cymbal wash and resonant decays.",
        when_to_adjust=(
            "Keep at 100 ms by default; raise for resonant toms, acoustic guitars, or reverberant vocals.",
        ),
        interactions=(
            "Touching or overlapping End Pad and Start Pad margins merge adjacent clips automatically.",
        ),
        impact_scope="phase3",
    ),
    "dawproject_strip_micro_fade_ms": ParamHelp(
        summary="Fade-in and fade-out duration (in ms) written via fadeInTime/fadeOutTime on internal Strip Silence cut edges.",
        what_it_controls=(
            "Adds short, click-free boundary fades at every newly created internal subclip edge (never at "
            "file start or file end). Automatically clamped to at most half the clip length. Set to 0.0 ms to disable."
        ),
        effect_low="Crisper cuts (0–2 ms); 0.0 ms omits fade attributes completely.",
        effect_high="Softer transitions (5–20 ms); smoother room-tone transitions on noisy tracks.",
        when_to_adjust=(
            "Keep at 3.0 ms for transparent click-free edits.",
        ),
        interactions=(
            "Best kept <= Clip Start Pad so fade-ins finish inside the pre-roll margin.",
        ),
        impact_scope="phase3",
    ),
    "dawproject_strip_detection_ref": ParamHelp(
        summary="Selects whether Strip Threshold compares against raw source audio or post-Trim / Clip Gain audio.",
        what_it_controls=(
            "Determines whether the track's pre-insert gain (calibrated Slot 1 VST3 Trim or DAWproject "
            "Clip Gain) is applied before comparing peaks against Strip Threshold. When no pre-insert "
            "gain is active (unity mode), post-gain is 0.0 dB so both options match."
        ),
        option_effects={
            "raw": "Evaluate peaks on the source audio transferred to the DAW (original file or auto-routed unity-gain repaired WAV). Recommended predictable default.",
            "post_gain": "Shift the effective detection level by the track's effective Slot 1 VST3 Trim or Clip Gain before comparing against Strip Threshold.",
        },
        when_to_adjust=(
            "Keep Raw source audio for predictable threshold behavior independent of trim or clip-gain changes.",
        ),
        interactions=(
            "Differs from Raw when Apply Gain to Inserted VST3 Trim is enabled with a calibrated/synthesized VST3 plugin or when a Clip Gain mode is active.",
        ),
        impact_scope="phase3",
    ),
    "dawproject_strip_all_silent_policy": ParamHelp(
        summary="Safety rule when an opted-in track remains entirely below Strip Threshold.",
        what_it_controls=(
            "Protects quiet tracks from silently vanishing during DAWproject export when no block exceeds "
            "Strip Threshold."
        ),
        option_effects={
            "keep_whole_warn": "Keep the full original clip untouched on the track and log a warning. Recommended safe default.",
            "skip_empty": "Create the track cleanly with an empty <Clips/> lane and no audio clip placed.",
        },
        when_to_adjust=(
            "Keep 'Keep whole clip untouched + warn' unless you intentionally want silent stems exported as empty tracks.",
        ),
        interactions=(
            "When 'Skip empty track' triggers, unreferenced audio is not embedded unless another track uses the same file.",
        ),
        impact_scope="phase3",
    ),
    # ── REAPER ──────────────────────────────────────────────────────────
    "reaper_enabled": ParamHelp(
        summary="Enable or hide REAPER (.rpp) targets in Phase 3 Session Assembly.",
        what_it_controls="Controls whether configured REAPER mix templates and Blank REAPER Project appear in the Phase 3 DAW target dropdown.",
        impact_scope="phase3",
    ),
    "reaper_project_dir": ParamHelp(
        summary="Default parent directory for newly created REAPER project folders.",
        what_it_controls=(
            "Sets the parent directory for REAPER projects created in Phase 3. When set, clicking "
            "Create writes directly into <Project directory>/<ProjectName>/<ProjectName>.rpp plus "
            "Media/ without a folder prompt (confirming before overwriting an existing project). "
            "Leave empty to choose a parent folder on each Create (starting from Global › Default "
            "project directory or the current session folder); SessionPrep creates the <ProjectName>/ "
            "subfolder and Media/ automatically."
        ),
        when_to_adjust=(
            "Set to your main REAPER projects folder for one-click Phase 3 creation.",
            "Leave empty if each client project lives in a different folder.",
        ),
        interactions=(
            "Applies identically to normal Create and Batch Mode (Enqueue >> prompts once when empty so Run Batch stays unattended).",
        ),
        impact_scope="phase3",
    ),
    "reaper_enable_blank_project": ParamHelp(
        summary="Expose the built-in zero-template 'Blank REAPER Project' target.",
        what_it_controls="When checked, you can export directly to a fresh .rpp project with top-level ISBUS Folder Tracks auto-created from active SessionPrep groups.",
        impact_scope="phase3",
    ),
    "reaper_gain_mode": ParamHelp(
        summary="Controls how Peak-Capped RMS gain staging is written to REAPER audio tracks.",
        what_it_controls="Defaults to native Item Gain (VOLPAN) + Inverse Track Fader so tracks hit inserts calibrated with zero third-party plugins while preserving rough-mix balance.",
        option_effects={
            "clip_gain_and_fader": "Apply calibrated Peak-Capped RMS gain via native Item Gain (<ITEM> VOLPAN) and write the inverse offset to the Track Fader so incoming mix balance stays intact (recommended default).",
            "clip_gain_unity": "Apply calibrated Peak-Capped RMS gain via native Item Gain while leaving Track Faders at 0.0 dB unity.",
            "trim_and_fader": "Insert a Slot 1 Trim plugin (JSFX or template VST3) carrying calibrated gain and write the inverse offset to the Track Fader.",
            "trim_unity": "Insert a Slot 1 Trim plugin carrying calibrated gain while leaving Track Faders at 0.0 dB unity.",
            "fader_only": "Leave pre-insert gain at 0.0 dB and apply Track Fader offsets only on legacy gain-baked files.",
            "none": "Disable track gain staging completely (0.0 dB Item Gain and Track Faders).",
        },
        impact_scope="phase3",
    ),
    "reaper_insert_track_trim": ParamHelp(
        summary="Optionally insert a Slot 1 Trim plugin on newly created REAPER audio tracks.",
        what_it_controls="Unchecked by default when using native Item Gain; enable when using Slot 1 JSFX or VST3 Trim workflows on individual audio tracks.",
        impact_scope="phase3",
    ),
    "reaper_trim_plugin": ParamHelp(
        summary="Selects the Slot 1 Trim plugin inserted on staged REAPER buses and optional audio tracks.",
        what_it_controls="Defaults to REAPER's built-in JSFX utility/volume (zero third-party plugins). Also supports Auto (template VST3 / JSFX) or template TrackControl/Protility VST3 donors.",
        option_effects={
            "jsfx_volume": "Use REAPER's built-in JSFX utility/volume (exact dB pre-compensation, 150 dB ceiling, zero third-party plugins required).",
            "auto": "Prefer a clean TrackControl or Protility VST3 donor already present in the .rpp template, falling back to built-in JSFX utility/volume.",
            "trackcontrol": "Clone and calibrate a clean DMG Audio TrackControl VST3 donor from the .rpp template.",
            "protility": "Clone and calibrate a clean Process.Audio Protility VST3 donor from the .rpp template.",
        },
        impact_scope="phase3",
    ),
    "reaper_apply_trim_gain": ParamHelp(
        summary="Write calibrated Peak-Capped RMS trim gain into inserted Slot 1 Trim plugins.",
        what_it_controls="When unchecked, inserted Slot 1 Trim plugins remain at unity 0.0 dB instead of carrying calibrated trim gain.",
        impact_scope="phase3",
    ),
    "reaper_stage_bus_faders": ParamHelp(
        summary="Stage active REAPER folder and submix buses via Signal Flow.",
        what_it_controls="Computes bus sums across ISBUS folder routing and AUXRECV sends, applying Slot 1 Trim and inverse bus faders within the template fader ceiling.",
        impact_scope="phase3",
    ),
    "reaper_pan_law_db": ParamHelp(
        summary="Fallback stereo pan law for REAPER Signal Flow calculations.",
        what_it_controls=(
            "Used only when the .rpp template omits PANLAW (REAPER's default is 0.0 dB). "
            "Declared project PANLAW (including gain-compensated PANLAW > 1.0 boost pans) and "
            "per-track VOLPAN pan-law overrides are read and honored automatically."
        ),
        impact_scope="phase3",
    ),
    "reaper_remove_empty_folders": ParamHelp(
        summary="Prune empty template folders and orphaned submix buses on export.",
        what_it_controls="Removes unassigned template folder tracks and dead receive buses while preserving balanced ISBUS nesting and remapping surviving AUXRECV send indices.",
        impact_scope="phase3",
    ),
    "reaper_apply_track_colors": ParamHelp(
        summary="Apply SessionPrep group colors to newly created REAPER tracks via PEAKCOL.",
        what_it_controls="Writes BGR PEAKCOL values onto created audio tracks and Blank Project auto-folders.",
        impact_scope="phase3",
    ),
    "reaper_strip_scope": ParamHelp(
        summary="Choose which REAPER tracks receive non-destructive Strip Silence subclips.",
        what_it_controls="Splits quiet regions into non-destructive <ITEM> subclips referencing Media/*.wav via SOFFS and FADEIN/FADEOUT.",
        option_effects={
            "off": "Disable automatic Strip Silence for all tracks unless manually forced on per track in Phase 3.",
            "group_opt_in": "Automatically strip only tracks belonging to groups checked for Strip Silence in Global › Groups (recommended default).",
            "all_tracks": "Enable Strip Silence on every assigned track unless forced off per track in Phase 3.",
        },
        impact_scope="phase3",
    ),
    "reaper_strip_threshold_db": ParamHelp(
        summary="Silence threshold (dBFS) below which REAPER Strip Silence removes gaps.",
        what_it_controls="Audio blocks continuously below this threshold for at least Min Strip Duration are omitted between <ITEM> subclips.",
        effect_low="Lower values keep quieter breaths, tails, and room tone intact.",
        effect_high="Higher values strip louder background bleed more aggressively.",
        impact_scope="phase3",
    ),
    "reaper_strip_min_duration_ms": ParamHelp(
        summary="Minimum silence gap duration (ms) before splitting into REAPER subclips.",
        what_it_controls="Shorter pauses are kept intact so natural phrasing and breath pauses are not chopped.",
        effect_low="Lower values split shorter pauses into more subclips.",
        effect_high="Higher values remove only long inactive sections.",
        impact_scope="phase3",
    ),
    "reaper_strip_start_pad_ms": ParamHelp(
        summary="Pre-roll padding (ms) preserved before each REAPER subclip.",
        what_it_controls="Protects sharp drum transients and vocal consonants at subclip start boundaries.",
        effect_low="Tighter clip starts right at threshold crossing.",
        effect_high="More pre-roll margin ahead of each entry.",
        impact_scope="phase3",
    ),
    "reaper_strip_end_pad_ms": ParamHelp(
        summary="Tail padding (ms) preserved after each REAPER subclip.",
        what_it_controls="Preserves natural decay and room tails before the boundary fade-out.",
        effect_low="Tighter clip endings immediately after audio drops below threshold.",
        effect_high="Longer release tail preserved before fade-out.",
        impact_scope="phase3",
    ),
    "reaper_strip_micro_fade_ms": ParamHelp(
        summary="Non-destructive FADEIN/FADEOUT length (ms) at stripped REAPER item boundaries.",
        what_it_controls="Prevents clicks at subclip cuts while remaining fully editable inside REAPER.",
        effect_low="Shorter, sharper fade transitions at edit boundaries.",
        effect_high="Smoother, longer boundary fades.",
        impact_scope="phase3",
    ),
    "reaper_strip_detection_ref": ParamHelp(
        summary="Select whether REAPER Strip Silence measures raw source audio or post-gain audio.",
        what_it_controls="Raw mode measures the source WAV directly (pre-Item Gain); post-gain mode offsets by planned Item Gain / Slot 1 Trim.",
        option_effects={
            "raw": "Evaluate peaks on the source audio transferred to REAPER (original or auto-routed unity-gain repaired WAV).",
            "post_gain": "Offset peak detection by the track's planned Item Gain or Slot 1 Trim before comparing against Strip Threshold.",
        },
        impact_scope="phase3",
    ),
    "reaper_strip_all_silent_policy": ParamHelp(
        summary="Safety rule when an opted-in REAPER track stays entirely below Strip Threshold.",
        what_it_controls="Choose whether to keep the whole item untouched with a warning or create an empty track with no items.",
        option_effects={
            "keep_whole_warn": "Keep the full original item untouched on the track and log a warning (recommended safe default).",
            "skip_empty": "Create an empty REAPER track with zero items and omit copying the silent WAV into Media/.",
        },
        impact_scope="phase3",
    ),
    # ── Logic Pro ───────────────────────────────────────────────────────
    "logic_enabled": ParamHelp(
        summary="Enable or hide Logic Pro (.logicx) targets in Phase 3 Session Assembly.",
        what_it_controls="Controls whether configured Logic Pro mix templates and Blank Logic Pro Project appear in the Phase 3 DAW target dropdown.",
        impact_scope="phase3",
    ),
    "logic_project_dir": ParamHelp(
        summary="Default parent directory for newly created Logic Pro (.logicx) packages.",
        what_it_controls=(
            "Sets the parent directory for Logic Pro projects created in Phase 3. When set, clicking "
            "Create writes <ProjectDir>/<ProjectName>.logicx directly (with Media/Audio Files/ inside "
            "the package). Leave empty to prompt for a parent folder on every Create."
        ),
        impact_scope="phase3",
    ),
    "logic_enable_blank_project": ParamHelp(
        summary="Expose the built-in zero-template 'Blank Logic Pro Project' target.",
        what_it_controls="When checked, you can export directly to a fresh .logicx package built from SessionPrep's bundled blank seed with Summing Track Stacks auto-created from active SessionPrep groups.",
        impact_scope="phase3",
    ),
    "logic_gain_mode": ParamHelp(
        summary="Controls how Peak-Capped RMS gain staging is written to Logic Pro audio tracks.",
        what_it_controls="Defaults to native Region Gain (integer 1 dB steps, -30..+30 dB) + exact Inverse Track Fader (0.00 dB mix balance drift, zero plugins on audio tracks).",
        option_effects={
            "clip_gain_and_fader": "Apply native integer 1 dB Region Gain and exact inverse Track Fader (-int_gain) for 0.00 dB mix balance drift with zero track plugins.",
            "clip_gain_unity": "Apply native integer 1 dB Region Gain and keep Track Faders at 0.0 dB unity.",
            "trim_and_fader": "Insert Apple Utility -> Gain in Slot 1 (continuous float -96..+24 dB) with inverse Track Fader.",
            "trim_unity": "Insert Apple Utility -> Gain in Slot 1 and keep Track Faders at 0.0 dB unity.",
            "fader_only": "Leave Region Gain at 0 dB and apply gain solely on the Track Fader.",
            "none": "Leave Region Gain and Track Faders untouched at 0.0 dB.",
        },
        impact_scope="phase3",
    ),
    "logic_insert_track_trim": ParamHelp(
        summary="Insert Apple's built-in Utility -> Gain in Slot 1 of created Logic Pro audio tracks.",
        what_it_controls="Unchecked by default for plugin-free Region Gain audio tracks; enable when using Slot 1 Utility -> Gain track trim workflows.",
        impact_scope="phase3",
    ),
    "logic_apply_trim_gain": ParamHelp(
        summary="Write calibrated Peak-Capped RMS gain into Slot 1 Utility -> Gain inserts.",
        what_it_controls="When checked, Summing Stack / Aux bus Utility -> Gain inserts (and audio track trims when enabled) receive computed Signal Flow gain. Uncheck to insert Utility -> Gain at unity 0.0 dB.",
        impact_scope="phase3",
    ),
    "logic_stage_bus_faders": ParamHelp(
        summary="Calibrate active Logic Pro Summing Track Stacks and Aux buses via Signal Flow.",
        what_it_controls="Computes and applies Slot 1 Apple Utility -> Gain trims and compensating bus faders (respecting Logic's +6.0 dB fader ceiling).",
        impact_scope="phase3",
    ),
    "logic_pan_law_db": ParamHelp(
        summary="Fallback mono-to-stereo pan law (dB) when a Logic Pro project's declared Pan Law cannot be read.",
        what_it_controls=(
            "SessionPrep automatically reads and honors each .logicx project's declared Pan Law from ProjectData "
            "(including compensated modes such as Logic's default -3 dB compensated). This value is used only as "
            "a fallback if the template's binary Pan Law cannot be decoded."
        ),
        effect_low="Stronger fallback center attenuation assumed for mono tracks feeding stereo buses (-6.0 dB).",
        effect_high="No fallback center attenuation assumed (0.0 dB pan law).",
        impact_scope="phase3",
    ),
    "logic_hide_unused_stacks": ParamHelp(
        summary="Hide and power off unused template Track Stacks in the exported .logicx project.",
        what_it_controls="Sets Hide and Track Power Off on unassigned template Summing/Folder Stacks and extra unused placeholders while keeping all template routing intact.",
        impact_scope="phase3",
    ),
    "logic_apply_track_colors": ParamHelp(
        summary="Map SessionPrep group colors to Logic Pro's 96-swatch track palette.",
        what_it_controls="Applies calibrated Logic Pro track and region colors from SessionPrep groups onto created audio tracks and Blank Project Summing Stacks.",
        impact_scope="phase3",
    ),
    "logic_strip_scope": ParamHelp(
        summary="Choose which Logic Pro tracks receive non-destructive Strip Silence audio subclips.",
        what_it_controls="Splits quiet stretches into non-destructive Logic Pro audio regions with draggable handles and boundary micro-fades.",
        option_effects={
            "off": "Place full unstripped audio regions on all Logic Pro tracks.",
            "group_opt_in": "Strip silence on opted-in SessionPrep groups (with per-track overrides in Phase 3).",
            "all_tracks": "Strip silence on every transferred track unless individually forced off.",
        },
        impact_scope="phase3",
    ),
    "logic_strip_threshold_db": ParamHelp(
        summary="Silence threshold (dBFS) below which Logic Pro Strip Silence removes gaps.",
        what_it_controls="Audio continuously below this threshold for at least Min Strip Duration is split out between kept audio regions.",
        effect_low="Lower values keep quieter breaths, tails, and room tone intact.",
        effect_high="Higher values strip louder bleed and background noise.",
        impact_scope="phase3",
    ),
    "logic_strip_min_duration_ms": ParamHelp(
        summary="Minimum silence gap duration (ms) before splitting into Logic Pro subclips.",
        what_it_controls="Shorter pauses remain untouched so natural phrasing and breath pauses are preserved.",
        effect_low="Lower values split shorter pauses into more subclips.",
        effect_high="Higher values only strip longer silent gaps.",
        impact_scope="phase3",
    ),
    "logic_strip_start_pad_ms": ParamHelp(
        summary="Pre-roll padding (ms) preserved before each Logic Pro subclip.",
        what_it_controls="Protects drum transients and vocal consonants at region start boundaries.",
        effect_low="Tighter region starts right at threshold crossing.",
        effect_high="More pre-roll margin before each detected hit or phrase.",
        impact_scope="phase3",
    ),
    "logic_strip_end_pad_ms": ParamHelp(
        summary="Tail padding (ms) preserved after each Logic Pro subclip.",
        what_it_controls="Preserves natural decay and room tails before the region fade-out.",
        effect_low="Tighter region endings immediately after audio drops below threshold.",
        effect_high="Longer decay tail preserved after each event.",
        impact_scope="phase3",
    ),
    "logic_strip_micro_fade_ms": ParamHelp(
        summary="Non-destructive Fade In / Fade Out duration (ms) on stripped Logic Pro regions.",
        what_it_controls="Writes editable Logic Pro region fades at subclip cuts to prevent clicks.",
        effect_low="Shorter, sharper fade transitions at edit boundaries.",
        effect_high="Smoother, longer boundary fades.",
        impact_scope="phase3",
    ),
    "logic_strip_detection_ref": ParamHelp(
        summary="Select whether Logic Pro Strip Silence measures raw source audio or post-gain audio.",
        what_it_controls="Raw mode evaluates the source WAV directly (pre-Region Gain); post-gain mode offsets by planned Region Gain / Slot 1 Utility -> Gain.",
        option_effects={
            "raw": "Evaluate peaks on the source audio transferred to Logic Pro (original or auto-routed unity-gain repaired WAV).",
            "post_gain": "Offset peak detection by the track's planned Region Gain or Slot 1 Trim before comparing against Strip Threshold.",
        },
        impact_scope="phase3",
    ),
    "logic_strip_all_silent_policy": ParamHelp(
        summary="Safety rule when an opted-in Logic Pro track stays entirely below Strip Threshold.",
        what_it_controls="Choose whether to keep the whole audio region untouched with a warning or create an empty track with no regions.",
        option_effects={
            "keep_whole_warn": "Keep the full original audio region untouched on the track and log a warning (recommended safe default).",
            "skip_empty": "Create an empty Logic Pro audio track with zero regions and omit copying the silent WAV into Media/Audio Files/.",
        },
        impact_scope="phase3",
    ),
    # ── Fender Studio Pro ───────────────────────────────────────────────
    "studiopro_enabled": ParamHelp(
        summary="Enable or hide Fender Studio Pro (.song) targets in Phase 3 Session Assembly.",
        what_it_controls="Controls whether configured Fender Studio Pro mix templates and Blank Fender Studio Pro Project appear in the Phase 3 DAW target dropdown.",
        impact_scope="phase3",
    ),
    "studiopro_project_dir": ParamHelp(
        summary="Default parent directory for newly created Fender Studio Pro song folders.",
        what_it_controls=(
            "Sets the parent directory for Fender Studio Pro songs created in Phase 3. When set, clicking "
            "Create writes directly into <ProjectDir>/<ProjectName>/<ProjectName>.song plus Media/ "
            "without a folder prompt (confirming before overwriting an existing project). Leave empty "
            "to choose a parent folder on each Create."
        ),
        impact_scope="phase3",
    ),
    "studiopro_enable_blank_project": ParamHelp(
        summary="Expose the built-in zero-template 'Blank Fender Studio Pro Project' target.",
        what_it_controls="When checked, you can synthesize a fresh Fender Studio Pro 8 .song archive from scratch with Bus Folders auto-created from active SessionPrep groups.",
        impact_scope="phase3",
    ),
    "studiopro_gain_mode": ParamHelp(
        summary="Controls how Peak-Capped RMS gain staging is written to Fender Studio Pro audio tracks.",
        what_it_controls="Defaults to native Clip Gain (AudioEvent volumeCurve) + Inverse Track Fader for exact mix balance preservation with zero plugins on audio tracks.",
        option_effects={
            "clip_gain_and_fader": "Apply calibrated Peak-Capped RMS gain via native AudioEvent Clip Gain (volumeCurve) and write the inverse offset to the Track Fader (recommended default).",
            "clip_gain_unity": "Apply calibrated Peak-Capped RMS gain via native AudioEvent Clip Gain while leaving Track Faders at 0.0 dB unity.",
            "trim_and_fader": "Apply calibrated gain via Pre-Insert Trim (Channel Input Trim or Slot 1 Mixtool) and write the inverse offset to the Track Fader.",
            "trim_unity": "Apply calibrated gain via Pre-Insert Trim while leaving Track Faders at 0.0 dB unity.",
            "fader_only": "Leave Clip Gain and Pre-Insert Trim at 0.0 dB and apply Track Fader offsets only.",
            "none": "Leave Clip Gain, Pre-Insert Trim, and Track Faders untouched at 0.0 dB.",
        },
        impact_scope="phase3",
    ),
    "studiopro_insert_track_trim": ParamHelp(
        summary="Apply Pre-Insert Trim (InputFX or Slot 1 Mixtool) on newly created Studio Pro audio tracks.",
        what_it_controls="Unchecked by default for plugin-free Clip Gain audio tracks; enable when using Pre-Insert Trim workflows on individual audio tracks.",
        impact_scope="phase3",
    ),
    "studiopro_trim_plugin": ParamHelp(
        summary="Selects the built-in pre-insert trim mechanism used on Studio Pro buses and optional audio tracks.",
        what_it_controls="Choose between Studio Pro's native pre-insert Channel Input Trim (InputFX/@gain, -24..+24 dB, zero insert slots consumed) and stock PreSonus Mixtool in Slot 1 (-24..+24 dB).",
        option_effects={
            "input_fx": "Use Studio Pro's native Console Channel Input Trim (InputFX/@gain, -24..+24 dB) pre-insert before FX01 without consuming an insert slot or colliding with Slot 1 plugins (recommended default).",
            "mixtool": "Insert or update stock PreSonus Mixtool (-24..+24 dB) in Slot 1 (FX01), matching Slot 1 Trim workflows in other DAWs.",
        },
        impact_scope="phase3",
    ),
    "studiopro_apply_trim_gain": ParamHelp(
        summary="Write calibrated Peak-Capped RMS trim gain into Studio Pro pre-insert trim stages.",
        what_it_controls="When checked, Bus Folder / Group / FX bus trims (and audio track trims when enabled) receive computed Signal Flow gain. Uncheck to keep trim at unity 0.0 dB.",
        impact_scope="phase3",
    ),
    "studiopro_stage_bus_faders": ParamHelp(
        summary="Calibrate active Fender Studio Pro Bus Folders and Group buses via Signal Flow.",
        what_it_controls="Sums assigned tracks through the template's main bus hierarchy and VCA chains using Studio Pro's fixed -3.0 dB pan law and applies pre-insert trim + inverse bus faders (up to +10.0 dB). FX sends are excluded from linear main summing.",
        impact_scope="phase3",
    ),
    "studiopro_auto_route_folders": ParamHelp(
        summary="Automatically route added audio tracks to their assigned Bus Folder (or enclosing Bus Folder).",
        what_it_controls="When checked, tracks placed in a Bus Folder (or plain subfolder inside a Bus Folder) route directly to that bus instead of Main.",
        impact_scope="phase3",
    ),
    "studiopro_remove_empty_folders": ParamHelp(
        summary="Prune empty template folders, unused linked buses, and orphaned VCAs on export.",
        what_it_controls="Removes unassigned template Folder Tracks, their unused linked Bus Channels, and orphaned VCA masters while keeping active routing intact.",
        impact_scope="phase3",
    ),
    "studiopro_apply_track_colors": ParamHelp(
        summary="Apply SessionPrep group colors to newly created Studio Pro tracks and Blank Project Bus Folders.",
        what_it_controls="Converts SessionPrep RGB group colors to Studio Pro AABBGGRR track and console channel colors.",
        impact_scope="phase3",
    ),
    "studiopro_strip_scope": ParamHelp(
        summary="Choose which Fender Studio Pro tracks receive non-destructive Strip Silence AudioEvent subclips.",
        what_it_controls="Splits quiet stretches into non-destructive AudioEvent subclips referencing deduplicated Media/*.wav clips with volumeCurve fades.",
        option_effects={
            "off": "Place full unstripped AudioEvents on all Studio Pro tracks.",
            "group_opt_in": "Strip silence on opted-in SessionPrep groups (with per-track overrides in Phase 3).",
            "all_tracks": "Strip silence on every transferred track unless individually forced off.",
        },
        impact_scope="phase3",
    ),
    "studiopro_strip_threshold_db": ParamHelp(
        summary="Silence threshold (dBFS) below which Studio Pro Strip Silence removes gaps.",
        what_it_controls="Audio continuously below this threshold for at least Min Strip Duration is omitted between kept AudioEvent subclips.",
        effect_low="Lower values keep quieter breaths, tails, and room tone intact.",
        effect_high="Higher values strip louder bleed and background noise.",
        impact_scope="phase3",
    ),
    "studiopro_strip_min_duration_ms": ParamHelp(
        summary="Minimum silence gap duration (ms) before splitting into Studio Pro subclips.",
        what_it_controls="Shorter pauses remain untouched so natural phrasing and breath pauses are preserved.",
        effect_low="Lower values split shorter pauses into more subclips.",
        effect_high="Higher values only strip longer silent gaps.",
        impact_scope="phase3",
    ),
    "studiopro_strip_start_pad_ms": ParamHelp(
        summary="Pre-roll padding (ms) preserved before each Studio Pro subclip.",
        what_it_controls="Protects drum transients and vocal consonants at AudioEvent start boundaries.",
        effect_low="Tighter clip starts right at threshold crossing.",
        effect_high="More pre-roll margin before each detected hit or phrase.",
        impact_scope="phase3",
    ),
    "studiopro_strip_end_pad_ms": ParamHelp(
        summary="Tail padding (ms) preserved after each Studio Pro subclip.",
        what_it_controls="Preserves natural decay and room tails before the volumeCurve fade-out.",
        effect_low="Tighter clip endings immediately after audio drops below threshold.",
        effect_high="Longer decay tail preserved after each event.",
        impact_scope="phase3",
    ),
    "studiopro_strip_micro_fade_ms": ParamHelp(
        summary="Non-destructive Fade In / Fade Out duration (ms) on stripped Studio Pro AudioEvents.",
        what_it_controls="Writes editable volumeCurve fadeIn.length / fadeOut.length attributes at internal subclip cuts to prevent clicks.",
        effect_low="Shorter, sharper fade transitions at edit boundaries.",
        effect_high="Smoother, longer boundary fades.",
        impact_scope="phase3",
    ),
    "studiopro_strip_detection_ref": ParamHelp(
        summary="Select whether Studio Pro Strip Silence measures raw source audio or post-gain audio.",
        what_it_controls="Raw mode evaluates the source WAV directly (pre-Clip Gain); post-gain mode offsets by planned Clip Gain or Pre-Insert Trim.",
        option_effects={
            "raw": "Evaluate peaks on the source audio transferred to Studio Pro (original or auto-routed unity-gain repaired WAV).",
            "post_gain": "Offset peak detection by the track's planned Clip Gain or Pre-Insert Trim before comparing against Strip Threshold.",
        },
        impact_scope="phase3",
    ),
    "studiopro_strip_all_silent_policy": ParamHelp(
        summary="Safety rule when an opted-in Studio Pro track stays entirely below Strip Threshold.",
        what_it_controls="Choose whether to keep the whole AudioEvent untouched with a warning or create an empty track with no events.",
        option_effects={
            "keep_whole_warn": "Keep the full original AudioEvent untouched on the track and log a warning (recommended safe default).",
            "skip_empty": "Create an empty Studio Pro audio track with zero AudioEvents and omit copying the silent WAV into Media/.",
        },
        impact_scope="phase3",
    ),
    # ── Cubase / Nuendo ─────────────────────────────────────────────────
    "cubase_enabled": ParamHelp(
        summary="Enable or hide Cubase / Nuendo (.cpr) targets in Phase 3 Session Assembly.",
        what_it_controls="Controls whether configured Cubase / Nuendo mix templates and Blank Cubase / Nuendo Project appear in the Phase 3 DAW target dropdown.",
        impact_scope="phase3",
    ),
    "cubase_project_dir": ParamHelp(
        summary="Default parent directory for newly created Cubase / Nuendo project folders.",
        what_it_controls=(
            "Sets the parent directory for Cubase / Nuendo projects created in Phase 3. When set, clicking "
            "Create writes directly into <ProjectDir>/<ProjectName>/<ProjectName>.cpr plus Audio/ "
            "without a folder prompt (confirming before overwriting an existing project). Leave empty "
            "to choose a parent folder on each Create."
        ),
        impact_scope="phase3",
    ),
    "cubase_enable_blank_project": ParamHelp(
        summary="Expose the built-in zero-template 'Blank Cubase / Nuendo Project' target.",
        what_it_controls="When checked, you can synthesize a fresh Cubase / Nuendo 12+ .cpr project from scratch with linked Folder + Group Channel pairs auto-created from active SessionPrep groups.",
        impact_scope="phase3",
    ),
    "cubase_gain_mode": ParamHelp(
        summary="Controls how Peak-Capped RMS gain staging is written to Cubase / Nuendo audio tracks.",
        what_it_controls="Defaults to native Event Volume Clip Gain + Inverse Track Fader for exact mix balance preservation with zero plugins on audio tracks.",
        option_effects={
            "clip_gain_and_fader": "Apply calibrated Peak-Capped RMS gain via native Event Volume Clip Gain and write the inverse offset to the Track Fader (recommended default).",
            "clip_gain_unity": "Apply calibrated Peak-Capped RMS gain via native Event Volume Clip Gain while leaving Track Faders at 0.0 dB unity.",
            "trim_and_fader": "Apply calibrated gain via built-in Channel Strip Pre-Gain (±48.0 dB, pre-Slot 1) and write the inverse offset to the Track Fader.",
            "trim_unity": "Apply calibrated gain via built-in Channel Strip Pre-Gain while leaving Track Faders at 0.0 dB unity.",
            "fader_only": "Leave Clip Gain and Pre-Gain at 0.0 dB and apply Track Fader offsets only.",
            "none": "Leave Clip Gain, Pre-Gain, and Track Faders untouched at 0.0 dB.",
        },
        impact_scope="phase3",
    ),
    "cubase_insert_track_trim": ParamHelp(
        summary="Enable built-in Channel Strip Pre-Gain on newly created Cubase / Nuendo audio tracks.",
        what_it_controls="Carries calibrated track gain in Pre-Gain gain modes (Pre-Gain + Inverse Fader / Pre-Gain Only, ±48.0 dB pre-Slot 1, zero insert slots). In Clip Gain modes, Event Volume Clip Gain carries track gain and Pre-Gain stays at 0.0 dB.",
        impact_scope="phase3",
    ),
    "cubase_apply_trim_gain": ParamHelp(
        summary="Write calibrated Peak-Capped RMS trim gain into Channel Strip Pre-Gain stages.",
        what_it_controls="When checked, active Group Channels (and audio tracks when Pre-Gain is enabled) receive computed Signal Flow Pre-Gain. Uncheck to leave Pre-Gain at unity 0.0 dB.",
        impact_scope="phase3",
    ),
    "cubase_stage_bus_faders": ParamHelp(
        summary="Calibrate active Cubase / Nuendo Group Channels via Signal Flow.",
        what_it_controls="Sums assigned tracks through the template's Group Channel hierarchy and VCA chains using the template's native Pan Law and applies Channel Strip Pre-Gain + inverse bus faders (within the template's fader ceiling). FX sends and parallel Direct Routing destinations are excluded from linear main summing.",
        impact_scope="phase3",
    ),
    "cubase_auto_route_folders": ParamHelp(
        summary="Automatically route added audio tracks to their folder's linked Group Channel.",
        what_it_controls="When checked, tracks placed in a linked Folder + Group pair (or nested plain subfolder inside one) route directly to that Group Channel instead of Stereo Out.",
        impact_scope="phase3",
    ),
    "cubase_remove_empty_folders": ParamHelp(
        summary="Prune empty template folders, orphaned downstream Group buses, and unused VCAs on export.",
        what_it_controls=(
            "Removes unassigned template Folder Tracks, their linked Group Channels, cascading "
            "downstream Group buses left with zero surviving feeders, and unused VCA faders while "
            "keeping FX return folders and any bus targeted by active outputs, sends, or Direct "
            "Routing intact."
        ),
        when_to_adjust=(
            "Keep checked for a clean MixConsole containing only active stems, buses, and VCAs.",
            "Uncheck to retain spare template folders, buses, and VCAs for manual additions later.",
        ),
        interactions=("Applies in Mix Template mode only; Blank Project mode creates only active groups.",),
        impact_scope="phase3",
    ),
    "cubase_apply_track_colors": ParamHelp(
        summary="Apply SessionPrep group colors to newly created Cubase / Nuendo tracks and Blank Project folders.",
        what_it_controls="Maps SessionPrep group RGB colors to the nearest UColorSet palette slot in Mix Template mode, or writes exact SessionPrep RGB entries into UColorSet in Blank Project mode.",
        impact_scope="phase3",
    ),
    "cubase_strip_scope": ParamHelp(
        summary="Choose which Cubase / Nuendo tracks receive non-destructive Strip Silence audio event subclips.",
        what_it_controls="Splits quiet stretches into non-destructive audio event subclips referencing deduplicated Audio/*.wav pool clips with linear Fade In / Fade Out.",
        option_effects={
            "off": "Place full unstripped audio events on all Cubase / Nuendo tracks.",
            "group_opt_in": "Strip silence on opted-in SessionPrep groups (with per-track overrides in Phase 3).",
            "all_tracks": "Strip silence on every transferred track unless individually forced off.",
        },
        impact_scope="phase3",
    ),
    "cubase_strip_threshold_db": ParamHelp(
        summary="Silence threshold (dBFS) below which Cubase / Nuendo Strip Silence removes gaps.",
        what_it_controls="Audio continuously below this threshold for at least Min Strip Duration is omitted between kept audio event subclips.",
        effect_low="Lower values keep quieter breaths, tails, and room tone intact.",
        effect_high="Higher values strip louder bleed and background noise.",
        impact_scope="phase3",
    ),
    "cubase_strip_min_duration_ms": ParamHelp(
        summary="Minimum silence gap duration (ms) before splitting into Cubase / Nuendo subclips.",
        what_it_controls="Shorter pauses remain untouched so natural phrasing and breath pauses are preserved.",
        effect_low="Lower values split shorter pauses into more subclips.",
        effect_high="Higher values only strip longer silent gaps.",
        impact_scope="phase3",
    ),
    "cubase_strip_start_pad_ms": ParamHelp(
        summary="Pre-roll padding (ms) preserved before each Cubase / Nuendo subclip.",
        what_it_controls="Protects drum transients and vocal consonants at audio event start boundaries.",
        effect_low="Tighter clip starts right at threshold crossing.",
        effect_high="More pre-roll margin before each detected hit or phrase.",
        impact_scope="phase3",
    ),
    "cubase_strip_end_pad_ms": ParamHelp(
        summary="Tail padding (ms) preserved after each Cubase / Nuendo subclip.",
        what_it_controls="Preserves natural decay and room tails before the linear fade-out.",
        effect_low="Tighter clip endings immediately after audio drops below threshold.",
        effect_high="Longer decay tail preserved after each event.",
        impact_scope="phase3",
    ),
    "cubase_strip_micro_fade_ms": ParamHelp(
        summary="Non-destructive linear Fade In / Fade Out duration (ms) on stripped Cubase / Nuendo events.",
        what_it_controls="Writes editable linear fade-in and fade-out durations at internal subclip cuts to prevent clicks.",
        effect_low="Shorter, sharper fade transitions at edit boundaries.",
        effect_high="Smoother, longer boundary fades.",
        impact_scope="phase3",
    ),
    "cubase_strip_detection_ref": ParamHelp(
        summary="Select whether Cubase / Nuendo Strip Silence measures raw source audio or post-gain audio.",
        what_it_controls="Raw mode evaluates the source WAV directly (pre-Clip Gain); post-gain mode offsets by planned Clip Gain or Pre-Gain.",
        option_effects={
            "raw": "Evaluate peaks on the source audio transferred to Cubase / Nuendo (original or auto-routed unity-gain repaired WAV).",
            "post_gain": "Offset peak detection by the track's planned Clip Gain or Pre-Gain before comparing against Strip Threshold.",
        },
        impact_scope="phase3",
    ),
    "cubase_strip_all_silent_policy": ParamHelp(
        summary="Safety rule when an opted-in Cubase / Nuendo track stays entirely below Strip Threshold.",
        what_it_controls="Choose whether to keep the whole audio event untouched with a warning or create an empty track with no events.",
        option_effects={
            "keep_whole_warn": "Keep the full original audio event untouched on the track and log a warning (recommended safe default).",
            "skip_empty": "Create an empty Cubase / Nuendo audio track with zero audio events and omit copying the silent WAV into Audio/.",
        },
        impact_scope="phase3",
    ),
}


# ---------------------------------------------------------------------------
# Pure resolver helpers (explicit ParamSpec fields always win over registry)
# ---------------------------------------------------------------------------

def resolve_param_help(spec: ParamSpec) -> ParamHelp:
    """Return structured :class:`ParamHelp` for *spec*, falling back cleanly."""
    if isinstance(spec.help, ParamHelp):
        return spec.help
    key = spec.key
    if key in PARAM_HELP_REGISTRY:
        return PARAM_HELP_REGISTRY[key]
    if key.endswith("_report_as"):
        return REPORT_AS_HELP
    desc = str(spec.description or "").strip()
    scope = "display" if spec.presentation_only else "phase2"
    return ParamHelp(
        summary=desc or str(spec.label or key),
        what_it_controls=desc or "Controls this parameter's behavior.",
        impact_scope=scope,
    )


def resolve_param_group(spec: ParamSpec) -> str:
    """Return the semantic section card title for *spec*."""
    if isinstance(spec.group, str) and spec.group.strip():
        return spec.group.strip()
    key = spec.key
    if key in PARAM_GROUP_REGISTRY:
        return PARAM_GROUP_REGISTRY[key]
    if key.endswith("_report_as"):
        return "Reporting"
    return "General"


def resolve_choice_labels(spec: ParamSpec) -> dict[Any, str]:
    """Return GUI display labels for *spec*'s choices (explicit fields win)."""
    if isinstance(spec.choice_labels, dict) and spec.choice_labels:
        return dict(spec.choice_labels)
    key = spec.key
    if key in PARAM_CHOICE_LABELS:
        return dict(PARAM_CHOICE_LABELS[key])
    if key.endswith("_report_as"):
        return dict(REPORT_AS_CHOICE_LABELS)
    return {}


def resolve_impact_scope(spec: ParamSpec) -> str:
    """Return normalized impact scope key for *spec*."""
    help_info = resolve_param_help(spec)
    if help_info.impact_scope in VALID_PARAM_IMPACT_SCOPES:
        return help_info.impact_scope
    return "display" if spec.presentation_only else "phase2"


def impact_scope_label(scope: str) -> str:
    """Return human-readable badge text for a normalized impact scope."""
    return PARAM_IMPACT_LABELS.get(scope, "")


def group_param_specs(params: list[ParamSpec]) -> list[tuple[str, list[ParamSpec]]]:
    """Partition *params* into ordered ``(group_title, [specs...])`` sections."""
    buckets: dict[str, list[ParamSpec]] = {}
    for spec in params:
        title = resolve_param_group(spec)
        buckets.setdefault(title, []).append(spec)
    rank = {name: idx for idx, name in enumerate(PREFERRED_GROUP_ORDER)}
    ordered_titles = sorted(
        buckets.keys(),
        key=lambda title: (rank.get(title, len(rank)), list(buckets.keys()).index(title)),
    )
    return [(title, buckets[title]) for title in ordered_titles]
