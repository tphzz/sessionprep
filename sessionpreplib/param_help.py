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
    "protools_group_type": {
        "Mix/Edit": "Mix/Edit",
        "Mix": "Mix",
        "Edit": "Edit",
    },
}


# ---------------------------------------------------------------------------
# Semantic section-card groupings & preferred card display order
# ---------------------------------------------------------------------------

PARAM_GROUP_REGISTRY: dict[str, str] = {
    # Analysis (measurement & metering only)
    "window": "Loudness & RMS Windowing",
    "stereo_mode": "Loudness & RMS Windowing",
    "rms_anchor": "Loudness & RMS Windowing",
    "rms_percentile": "Loudness & RMS Windowing",
    "gate_relative_db": "Loudness & RMS Windowing",
    "dbfs_convention": "Metering & Display",
    # Gain Staging (unified left-to-right console order: Pre-Fader -> Post-Fader -> Outliers)
    "default_gain_staging_mode": "Post-Fader Placement & Headroom",
    "fader_headroom_mode": "Post-Fader Placement & Headroom",
    "fader_headroom_db": "Post-Fader Placement & Headroom",
    "fader_post_headroom_enabled": "Post-Fader Placement & Headroom",
    "fader_post_max_peak_db": "Post-Fader Placement & Headroom",
    "fader_rebalance_mode": "Outlier Handling & Peak Relaxation",
    "fader_outlier_headroom_db": "Outlier Handling & Peak Relaxation",
    "fader_rebalance_outlier_relax": "Outlier Handling & Peak Relaxation",
    "fader_strict_bus_relaxation": "Outlier Handling & Peak Relaxation",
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
    # Peak-Capped RMS processor (unified under Gain Staging)
    "bimodal_normalize_enabled": "Activation",
    "bimodal_normalize_default": "Activation",
    "target_rms": "Pre-Fader Targets (To Inserts)",
    "target_peak": "Pre-Fader Targets (To Inserts)",
    "max_gain_db": "Pre-Fader Targets (To Inserts)",
    "force_peak": "Pre-Fader Targets (To Inserts)",
    # Pro Tools
    "protools_enabled": "General & Mix Templates",
    "protools_transfer_backend": "General & Mix Templates",
    "protools_project_dir": "General & Mix Templates",
    "protools_enable_blank_project": "General & Mix Templates",
    "protools_trim_plugin": "Gain Staging & Bus Calibration",
    "protools_stage_bus_faders": "Gain Staging & Bus Calibration",
    "protools_pan_law_db": "Gain Staging & Bus Calibration",
    "protools_auto_route_folders": "Routing, Cleanup & Colors",
    "protools_remove_unused_aux_tracks": "Routing, Cleanup & Colors",
    "protools_apply_track_colors": "Routing, Cleanup & Colors",
    "protools_auto_group_folders": "Routing, Cleanup & Colors",
    "protools_group_type": "Routing, Cleanup & Colors",
    "protools_link_template_vcas": "Routing, Cleanup & Colors",
    "protools_strip_scope": "Strip Silence",
    "protools_strip_threshold_db": "Strip Silence",
    "protools_strip_min_duration_ms": "Strip Silence",
    "protools_strip_start_pad_ms": "Strip Silence",
    "protools_strip_end_pad_ms": "Strip Silence",
    "protools_strip_micro_fade_ms": "Strip Silence",
    "protools_strip_detection_ref": "Strip Silence",
    "protools_strip_all_silent_policy": "Strip Silence",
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
    "dawproject_track_gain_method": "Gain Staging & Bus Calibration",
    "dawproject_trim_plugin": "Gain Staging & Bus Calibration",
    "dawproject_apply_trim_gain": "Gain Staging & Bus Calibration",
    "dawproject_stage_bus_faders": "Gain Staging & Bus Calibration",
    "dawproject_pan_law_db": "Gain Staging & Bus Calibration",
    "dawproject_remove_unused_buses": "Routing, Cleanup & Colors",
    "dawproject_apply_track_colors": "Routing, Cleanup & Colors",
    "dawproject_strip_scope": "Strip Silence",
    "dawproject_strip_threshold_db": "Strip Silence",
    "dawproject_strip_min_duration_ms": "Strip Silence",
    "dawproject_strip_start_pad_ms": "Strip Silence",
    "dawproject_strip_end_pad_ms": "Strip Silence",
    "dawproject_strip_micro_fade_ms": "Strip Silence",
    "dawproject_strip_detection_ref": "Strip Silence",
    "dawproject_strip_all_silent_policy": "Strip Silence",
    # REAPER
    "reaper_enabled": "General & Mix Templates",
    "reaper_project_dir": "General & Mix Templates",
    "reaper_enable_blank_project": "General & Mix Templates",
    "reaper_track_gain_method": "Gain Staging & Bus Calibration",
    "reaper_trim_plugin": "Gain Staging & Bus Calibration",
    "reaper_apply_trim_gain": "Gain Staging & Bus Calibration",
    "reaper_stage_bus_faders": "Gain Staging & Bus Calibration",
    "reaper_pan_law_db": "Gain Staging & Bus Calibration",
    "reaper_remove_empty_folders": "Routing, Cleanup & Colors",
    "reaper_apply_track_colors": "Routing, Cleanup & Colors",
    "reaper_link_template_vcas": "Routing, Cleanup & Colors",
    "reaper_strip_scope": "Strip Silence",
    "reaper_strip_threshold_db": "Strip Silence",
    "reaper_strip_min_duration_ms": "Strip Silence",
    "reaper_strip_start_pad_ms": "Strip Silence",
    "reaper_strip_end_pad_ms": "Strip Silence",
    "reaper_strip_micro_fade_ms": "Strip Silence",
    "reaper_strip_detection_ref": "Strip Silence",
    "reaper_strip_all_silent_policy": "Strip Silence",
    # Logic Pro
    "logic_enabled": "General & Mix Templates",
    "logic_project_dir": "General & Mix Templates",
    "logic_enable_blank_project": "General & Mix Templates",
    "logic_track_gain_method": "Gain Staging & Bus Calibration",
    "logic_apply_trim_gain": "Gain Staging & Bus Calibration",
    "logic_stage_bus_faders": "Gain Staging & Bus Calibration",
    "logic_pan_law_db": "Gain Staging & Bus Calibration",
    "logic_hide_unused_stacks": "Routing, Cleanup & Colors",
    "logic_apply_track_colors": "Routing, Cleanup & Colors",
    "logic_strip_scope": "Strip Silence",
    "logic_strip_threshold_db": "Strip Silence",
    "logic_strip_min_duration_ms": "Strip Silence",
    "logic_strip_start_pad_ms": "Strip Silence",
    "logic_strip_end_pad_ms": "Strip Silence",
    "logic_strip_micro_fade_ms": "Strip Silence",
    "logic_strip_detection_ref": "Strip Silence",
    "logic_strip_all_silent_policy": "Strip Silence",
    # Fender Studio Pro
    "studiopro_enabled": "General & Mix Templates",
    "studiopro_project_dir": "General & Mix Templates",
    "studiopro_enable_blank_project": "General & Mix Templates",
    "studiopro_track_gain_method": "Gain Staging & Bus Calibration",
    "studiopro_trim_plugin": "Gain Staging & Bus Calibration",
    "studiopro_apply_trim_gain": "Gain Staging & Bus Calibration",
    "studiopro_stage_bus_faders": "Gain Staging & Bus Calibration",
    "studiopro_auto_route_folders": "Routing, Cleanup & Colors",
    "studiopro_remove_empty_folders": "Routing, Cleanup & Colors",
    "studiopro_apply_track_colors": "Routing, Cleanup & Colors",
    "studiopro_link_template_vcas": "Routing, Cleanup & Colors",
    "studiopro_strip_scope": "Strip Silence",
    "studiopro_strip_threshold_db": "Strip Silence",
    "studiopro_strip_min_duration_ms": "Strip Silence",
    "studiopro_strip_start_pad_ms": "Strip Silence",
    "studiopro_strip_end_pad_ms": "Strip Silence",
    "studiopro_strip_micro_fade_ms": "Strip Silence",
    "studiopro_strip_detection_ref": "Strip Silence",
    "studiopro_strip_all_silent_policy": "Strip Silence",
    # Cubase / Nuendo
    "cubase_enabled": "General & Mix Templates",
    "cubase_project_dir": "General & Mix Templates",
    "cubase_enable_blank_project": "General & Mix Templates",
    "cubase_track_gain_method": "Gain Staging & Bus Calibration",
    "cubase_apply_trim_gain": "Gain Staging & Bus Calibration",
    "cubase_stage_bus_faders": "Gain Staging & Bus Calibration",
    "cubase_auto_route_folders": "Routing, Cleanup & Colors",
    "cubase_remove_empty_folders": "Routing, Cleanup & Colors",
    "cubase_apply_track_colors": "Routing, Cleanup & Colors",
    "cubase_link_template_vcas": "Routing, Cleanup & Colors",
    "cubase_strip_scope": "Strip Silence",
    "cubase_strip_threshold_db": "Strip Silence",
    "cubase_strip_min_duration_ms": "Strip Silence",
    "cubase_strip_start_pad_ms": "Strip Silence",
    "cubase_strip_end_pad_ms": "Strip Silence",
    "cubase_strip_micro_fade_ms": "Strip Silence",
    "cubase_strip_detection_ref": "Strip Silence",
    "cubase_strip_all_silent_policy": "Strip Silence",
    # Ardour
    "ardour_enabled": "General & Mix Templates",
    "ardour_project_dir": "General & Mix Templates",
    "ardour_enable_blank_project": "General & Mix Templates",
    "ardour_track_gain_method": "Gain Staging & Bus Calibration",
    "ardour_apply_trim_gain": "Gain Staging & Bus Calibration",
    "ardour_stage_bus_faders": "Gain Staging & Bus Calibration",
    "ardour_auto_route_folders": "Routing, Cleanup & Colors",
    "ardour_remove_empty_folders": "Routing, Cleanup & Colors",
    "ardour_apply_track_colors": "Routing, Cleanup & Colors",
    "ardour_link_template_vcas": "Routing, Cleanup & Colors",
    "ardour_strip_scope": "Strip Silence",
    "ardour_strip_threshold_db": "Strip Silence",
    "ardour_strip_min_duration_ms": "Strip Silence",
    "ardour_strip_start_pad_ms": "Strip Silence",
    "ardour_strip_end_pad_ms": "Strip Silence",
    "ardour_strip_micro_fade_ms": "Strip Silence",
    "ardour_strip_detection_ref": "Strip Silence",
    "ardour_strip_all_silent_policy": "Strip Silence",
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
    # Gain Staging (unified console order)
    "Pre-Fader Targets (To Inserts)",
    "Post-Fader Placement & Headroom",
    "Outlier Handling & Peak Relaxation",
    # Legacy aliases kept for backwards compatibility
    "Default Gain Staging & Headroom",
    "DAW Mix Headroom",
    "Activation",
    "Loudness Targets & Ceiling",
    "Track Overrides",
    # Presentation / Detectors
    "Diagnostic Visibility",
    "Reporting",
    "Thresholds & Sensitivity",
    "Windowed Localization",
    "Low-End Spectral Threshold",
    # Corrective processing
    "Automatic Repair Selection",
    "Subsonic Filter Cutoff",
    # Unified 4-card structure across all 6 DAW processors
    "General & Mix Templates",
    "Gain Staging & Bus Calibration",
    "Routing, Cleanup & Colors",
    "Strip Silence",
    # Pro Tools (collapsed drawer last when PTSL UI enabled)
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
    "default_gain_staging_mode": ParamHelp(
        summary="Chooses the starting gain-staging mode when you open a new multitrack folder with this preset.",
        what_it_controls=(
            "Sets whether new unsaved sessions start in Preserve Mix (inverse faders), "
            "Unity (0.0 dB faders), or Off (no automatic gain staging). You can always switch "
            "the mode for an individual song in Phase 1 or Phase 2 without editing your preset."
        ),
        option_effects={
            "preserve_mix": (
                "Applies calibrated pre-insert clip or trim gain to hit your insert sweet spot, "
                "then moves each track fader by the exact opposite amount so the client's rough-mix "
                "balance stays intact."
            ),
            "unity": (
                "Applies calibrated pre-insert clip or trim gain and leaves track and bus faders "
                "at 0.0 dB unity \u2014 ideal for raw or unmixed multitracks."
            ),
            "off": (
                "Turns off automatic Peak-Capped RMS gain staging across the session (0.0 dB "
                "pre-insert gain and 0.0 dB faders, with no track trim plugins inserted). "
                "Corrective audio repairs remain available."
            ),
        },
        when_to_adjust=(
            "Keep Preserve Mix for client mixes whose rough-mix balance you want to start from.",
            "Switch to Unity for raw multitracks where you prefer every fader starting flat at 0.0 dB.",
        ),
        interactions=(
            "Sets the starting mode for newly opened folders only; saved .spsession files always restore their own saved mode.",
            "Switching Config Preset or clicking Revert to Preset in an open session preserves that session's active Gain Staging choice.",
            "Updates the Signal Chain Previews on every DAW Processor settings page immediately.",
        ),
        impact_scope="new_session",
    ),
    "fader_headroom_mode": ParamHelp(
        summary="Automatically reserves positive fader travel above 0 dB for each DAW's fader ceiling.",
        what_it_controls=(
            "Sets how much positive fader travel above 0 dB is reserved for rides on each DAW "
            "ceiling in Preserve Mix mode. Quiet banks move up toward 0 dB and hot banks move "
            "down into the fine fader taper around unity, adapting automatically when you switch "
            "between +6 dB, +10 dB, and +12 dB DAWs."
        ),
        option_effects={
            "auto_balanced": (
                "Reserves 60% above unity: Cubase/Logic/DAWproject/Ardour +6 dB \u2192 normal \u2264 +2.4 dB "
                "(outlier +4.0 dB); Studio Pro +10 dB \u2192 +4.0 dB; Pro Tools/REAPER +12 dB \u2192 +4.8 dB; "
                "capped at +6.0 dB on +24/+48 dB rails."
            ),
            "auto_extra_room": (
                "Reserves 70% above unity (+1.8 dB on +6 dB DAWs, +3.6 dB on +12 dB DAWs) "
                "for heavier upward fader rides."
            ),
            "auto_max_res": (
                "Reserves 50% above unity (+3.0 dB on +6 dB DAWs, +6.0 dB on +12 dB DAWs) "
                "to keep more faders right around 0 dB."
            ),
            "custom": (
                "Uses the literal Custom headroom (dB) value below. Setting Custom to 0.0 dB "
                "disables automatic cut shifts and relaxation while retaining dry-output safety."
            ),
        },
        when_to_adjust=(
            "Keep Balanced (60%) for automatic DAW switching across Cubase, Logic, Studio Pro, REAPER, Ardour, and Pro Tools.",
            "Switch to Custom (dB) only when you want a fixed dB reserve independent of the active DAW ceiling.",
        ),
        interactions=(
            "Custom headroom (dB) is dimmed while an automatic profile is selected and activates when Custom (dB) is chosen.",
            "Target Peak and Target RMS remain user preferences; fixed output safety caps (\u22122 dBFS / \u22121 dBTP) guard blank and no-terminal exports.",
            "Recalculates live in Phase 3 without re-running Phase 2 analysis.",
        ),
        impact_scope="phase3",
    ),
    "fader_headroom_db": ParamHelp(
        summary="Literal positive fader headroom reserve (dB) used when Ride-Room Profile is set to Custom (dB).",
        what_it_controls=(
            "Sets an explicit fader reserve below your DAW's positive fader ceiling when Ride-Room "
            "Profile is set to Custom (dB). The normal fader target becomes ceiling \u2212 headroom "
            "(a reserve larger than the ceiling intentionally permits a negative target). Setting "
            "Custom headroom to 0.0 dB disables automatic cut shifts and outlier relaxation while "
            "keeping configured terminal dry-output safety checks active."
        ),
        effect_low="Less reserve; normal faders may sit higher and closer to the DAW's positive fader ceiling.",
        effect_high="More upward ride room reserved below the fader ceiling, pulling hot banks further down.",
        when_to_adjust=(
            "Leave Ride-Room Profile on Balanced (60%) unless a studio delivery template specifies an exact dB reserve.",
            "Set Custom headroom to 0.0 dB if you want exact 1:1 inverse faders with no automatic cut shifts.",
        ),
        interactions=(
            "Only active when Ride-Room Profile = Custom (dB).",
            "Applies live in Phase 3 without re-analyzing audio.",
        ),
        impact_scope="phase3",
    ),
    "fader_post_headroom_enabled": ParamHelp(
        summary="Shifts each non-terminal fader bank symmetrically downward so active post-fader meters stay cleanly below 0 dBFS.",
        what_it_controls=(
            "When raw 32-bit float stems peak above 0 dBFS, an inverse fader restoring the client's "
            "rough-mix balance can still push a channel or bus post-fader meter into the red even though "
            "its pre-insert level is cleanly calibrated to Peak ceiling. Enabling this option shifts each "
            "non-terminal bank (audio tracks and intermediate buses, including P95/P90 outliers) down "
            "symmetrically by the exact amount needed so every active post-fader sample peak stays at or "
            "below Max post-fader peak (dBFS). Pre-Fader Targets (To Inserts) and 0.00 dB dry relative "
            "balance remain completely unchanged."
        ),
        when_to_adjust=(
            "Keep enabled (default) for clean, non-clipping post-fader channel and bus meters on every DAW.",
            "Disable if you want purely ride-room-driven fader placement even when hot float stems peak above 0 dBFS post-fader.",
        ),
        interactions=(
            "Downstream summing buses automatically absorb the upstream headroom shift in Slot A Trim / Pre-Gain, keeping bus inserts at Target Peak/RMS and 0.00 dB relative balance.",
            "Skipped, silent, Noise Floor, manually overridden, and terminal Mix Bus / Master channels are excluded; Unity, Off, named anchor, and Custom 0.0 dB modes take precedence.",
            "If an extreme float stem collides with a downstream bus trim boost rail, only the post-fader shift relaxes to the tightest feasible rail bound without breaking 0.00 dB dry balance.",
            "Applies live in Phase 3 using the cached streaming baseline without re-running Phase 2 analysis.",
        ),
        impact_scope="phase3",
    ),
    "fader_post_max_peak_db": ParamHelp(
        summary="Maximum allowed post-fader sample peak (dBFS) across active tracks and intermediate buses.",
        what_it_controls=(
            "Sets the post-fader sample-peak ceiling for every non-terminal track and bus bank "
            "(including P95/P90 outliers) when 'Shift faders for post-fader headroom' is enabled. "
            "Because Pre-Fader Targets (To Inserts) stay untouched, lowering this value shifts the "
            "fader bank symmetrically downward to open extra post-fader meter headroom while preserving "
            "0.00 dB dry relative mix balance."
        ),
        effect_low="More post-fader headroom (e.g. \u22123 to \u22126 dBFS); shifts the whole bank further down.",
        effect_high="Keeps faders closer to 0 dB unity (up to 0.0 dBFS); less post-fader meter margin.",
        when_to_adjust=(
            "Keep at \u22121.0 dBFS (default) for clean post-fader meters with minimal fader movement.",
            "Lower to \u22123.0 dBFS if you prefer extra post-fader safety margin before downstream analog-modeled bus stages.",
        ),
        interactions=(
            "Gated by 'Shift faders for post-fader headroom' (dimmed when disabled; help remains clickable).",
            "Applies to all non-terminal cuts (audio tracks and intermediate buses, including outliers); terminal Mix Bus / Master outputs remain protected by \u22122.0 dBFS / \u22121.0 dBTP dry-output safety.",
            "Downstream buses automatically compensate the shift via Slot A Trim / Pre-Gain without changing insert calibration.",
            "Applies live in Phase 3 without re-running Phase 2 analysis.",
        ),
        impact_scope="phase3",
    ),
    "fader_rebalance_mode": ParamHelp(
        summary="Prevents one or two unusually hot tracks from pulling the rest of your mix faders down too low.",
        what_it_controls=(
            "In Preserve Mix mode, one heavily cut outlier track (such as a slammed kick, snare, or "
            "synth) would normally pull the entire fader bank down by 6\u201310 dB into the coarse lower "
            "end of the fader scale. Robust rebalancing lets the top few outlier tracks sit slightly "
            "higher \u2014 inside the reserved outlier zone \u2014 so the rest of your mix stays in the "
            "0 to \u22126 dB fader sweet spot. Gain-linked groups and split-stereo L/R pairs count as "
            "one track when counting outliers."
        ),
        option_effects={
            "p100": "Anchors the shared fader shift to the single highest track with no automatic outliers. Matches older session recall behavior.",
            "p95": "Activates once a session has at least 8 tracks or linked groups (allowing 1 outlier at 8\u201321 tracks, 2 at 22\u201341) so the hottest 5% can sit in the upper outlier band.",
            "p90": "Activates at 5 or more tracks or linked groups (allowing 1 outlier at 5\u201311 tracks, 2 at 12\u201321) \u2014 helpful on sessions with several loud peak-heavy stems.",
        },
        when_to_adjust=(
            "Keep P95 (default) so 1\u20132 hot stems never push dozens of instruments down out of the 0 to \u22126 dB fader sweet spot.",
            "Use P100 if you strictly want every track fader kept below the normal fader target with zero automatic outliers.",
        ),
        interactions=(
            "Can be overridden per session in Phase 3 Signal Flow (P100 / P95 / P90) without re-running Phase 2 analysis.",
            "Use the per-track Outlier checkboxes in Phase 3 Signal Flow to manually include or exclude individual tracks (kept in sync across gain-linked groups).",
            "Named fader anchors take priority over automatic headroom rebalancing.",
        ),
        impact_scope="phase3",
    ),
    "fader_outlier_headroom_db": ParamHelp(
        summary="Minimum upward fader room kept below your DAW's top fader limit for outlier tracks.",
        what_it_controls=(
            "Sets how much room to ride up remains above outlier tracks so they never sit pinned "
            "against the top of the fader travel. Outliers are also kept within 4.0 dB above the "
            "normal fader target so they stay in the usable upper fader range. At the default 2.0 dB, "
            "outliers stay at or below +4.0 dB on +6 dB DAWs (Cubase, Logic, DAWproject, Ardour), "
            "+6.0 dB on +10 dB DAWs (Studio Pro), and +8.0 dB on +12 dB DAWs (Pro Tools, REAPER)."
        ),
        effect_low="Allows outlier faders closer to the top of the DAW's fader travel (still capped at 4.0 dB above normal tracks).",
        effect_high="Reserves more upward ride room on outlier tracks, triggering slightly more peak relaxation or shared bank shift.",
        when_to_adjust=(
            "Keep at 2.0 dB so even hot outlier tracks retain immediate +2 dB of upward ride room.",
            "Raise to 3.0\u20134.0 dB if you frequently push outlier stems above their starting rough-mix balance.",
        ),
        interactions=(
            "Also ensures parent folder buses fed by a single track stay comfortably below the fader ceiling.",
            "Updates immediately in Phase 3 Signal Flow without re-running Phase 2 analysis.",
        ),
        impact_scope="phase3",
    ),
    "fader_rebalance_outlier_relax": ParamHelp(
        summary="Slightly eases peak attenuation on outlier tracks so they fit cleanly without dragging other faders down.",
        what_it_controls=(
            "When an outlier track's inverse fader would still sit above the outlier fader limit, "
            "SessionPrep eases that track's clip or trim attenuation by only the minimum amount needed "
            "to make it fit \u2014 keeping the exact mix balance without pulling down the rest of the mix. "
            "Strict safety limits always keep the track well away from clipping: sample peaks stay at "
            "or below \u22122.0 dBFS (and never more than 4.0 dB above Peak ceiling), true peaks stay at "
            "or below \u22121.0 dBTP (or sample peaks stay at or below \u22125.5 dBFS and within 0.5 dB "
            "of Peak ceiling if true peak was not measured), RMS stays within 3.0 dB of Target RMS, "
            "cuts are never turned into boosts, and downstream folder buses stay within their fader limit."
        ),
        when_to_adjust=(
            "Keep enabled for fast daily mixing so one loud, clipped snare or synth hit never drags 60 other faders down.",
            "Disable if your channel-strip compressors or saturators require every single track to sit strictly at or below Peak ceiling.",
        ),
        interactions=(
            "Automatically locked off on tracks with manual gain or RMS overrides, baked audio exports, and named fader-anchor sessions.",
            "Applies live in Phase 3 and refreshes post-gain Strip Silence previews automatically.",
        ),
        impact_scope="phase3",
    ),
    "fader_strict_bus_relaxation": ParamHelp(
        summary="Forbids peak relaxation on every summing bus while keeping track-level outlier relaxation available.",
        what_it_controls=(
            "Forces a 0.0 dB pre-insert relaxation budget on all summing buses (including mixed buses "
            "driven by an outlier track) so every bus insert sees strictly calibrated pre-insert peaks "
            "at or below Target Peak. When disabled (default), mixed buses containing a dominant outlier "
            "may use protected relaxation (capped at \u22123.0 dBFS and +1.5 dB RMS) only when required "
            "to stay within the outlier fader band."
        ),
        when_to_adjust=(
            "Leave disabled (default) for high-throughput mixing so one hot stem in a vocal or drum bus does not drag sibling stem faders down.",
            "Enable if fixed-threshold bus compressors or saturators require strict 0.0 dB peak relaxation on every summing bus.",
        ),
        interactions=(
            "Gated by 'Allow bounded peak relaxation for outliers' (when track/bus relaxation is disabled globally, bus relaxation is already 0.0 dB).",
            "Strictly independent of phase-sensitive strict path alignment and Dry Null verification.",
            "Refreshes Signal Flow live in Phase 3 without re-running Phase 2 analysis.",
        ),
        impact_scope="phase3",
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
        summary="Automatically pre-select 2 Hz DC offset removal on tracks with persistent DC offset.",
        what_it_controls=(
            "When enabled, Phase 2 automatically checks the DC Removal repair toggle for any track "
            "whose DC Offset detector reports a persistent DC offset above threshold. Uses a transparent "
            "2 Hz high-pass filter during Phase 2 Prepare rendering."
        ),
        when_to_adjust=(
            "Enable if you regularly receive stems from analog tape or older converters with DC bias.",
            "Keep off if you prefer to review and opt in to DC removal track-by-track in Phase 2.",
        ),
        interactions=(
            "Driven by the DC Offset detector's warning threshold.",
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
            "Corner frequency is set by Low-cut cutoff (Hz).",
            "Triggered by the Subsonic Energy detector.",
        ),
        impact_scope="phase2",
    ),
    "repair_auto_ultrasonic": ParamHelp(
        summary="Automatically pre-select ultrasonic low-pass filtering on high sample-rate tracks with HF noise.",
        what_it_controls=(
            "When enabled, Phase 2 automatically selects a linear-phase 22 kHz (\u22126 dB) low-pass filter "
            "for high-sample-rate tracks (50 kHz and above, such as 88.2 or 96 kHz) that carry sustained "
            "non-musical energy above 24.1 kHz, such as converter noise shaping or power-supply whine."
        ),
        when_to_adjust=(
            "Enable on 88.2/96 kHz sessions where ultrasonic noise can cause aliasing in nonlinear plugins.",
            "Leave off for sound-design stems meant to be pitched down aggressively.",
        ),
        interactions=(
            "Applies only to high-sample-rate tracks (50 kHz and above) flagged by the Ultrasonic Content detector.",
        ),
        impact_scope="phase2",
    ),
    "repair_low_cut_hz": ParamHelp(
        summary="High-pass filter corner frequency in Hz used by the Subsonic Filter repair.",
        what_it_controls=(
            "Sets the cutoff frequency of the whole-track high-pass filter applied when a track's "
            "Subsonic Filter repair is active during Phase 2 Prepare."
        ),
        effect_low="Gentle infrasonic cleanup (5\u201315 Hz); preserves lowest bass fundamentals and sub-synths.",
        effect_high="Stronger low-end rolloff (25\u201340 Hz); removes aggressive mic stand thumps and room rumble.",
        when_to_adjust=(
            "Keep at 10 Hz (default) for transparent DC/infrasonic protection without touching musical sub-bass.",
            "Raise to 20\u201330 Hz if you only run auto low-cut on guitars, vocals, and room mics.",
        ),
        interactions=(
            "Used whenever Subsonic Filter is enabled (automatically via Auto Subsonic Filter or manually per track).",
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
        summary="DC offset level (in dBFS) above which a track is flagged for DC offset.",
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
            "Determines which tracks are auto-selected when Auto DC Removal is enabled under Corrective processing.",
        ),
        impact_scope="phase2",
    ),
    "corr_warn": ParamHelp(
        summary="Stereo phase correlation threshold below which mono-compatibility warnings trigger.",
        what_it_controls=(
            "Sets the minimum acceptable left/right phase correlation (\u22121.0 = out of phase, 0.0 = wide "
            "uncorrelated stereo, +1.0 = identical mono). Tracks or sections dipping below this value "
            "risk sounding thin or disappearing when summed to mono."
        ),
        effect_low="Less sensitive (closer to \u22121.0); flags only severe phase inversion.",
        effect_high="More sensitive (closer to 0.0 or +0.2); warns earlier on wide stereo wideners or Haas delays.",
        when_to_adjust=(
            "Keep at \u22120.3 to catch real phase cancellation without false alarms on wide reverbs.",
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
            "Measures how many dB quieter a stereo track becomes when summed to mono "
            "compared to its stereo level. High loss indicates phase cancellation between left and right."
        ),
        effect_low="More sensitive (e.g. 3\u20134 dB); flags moderate stereo width loss in mono.",
        effect_high="Less sensitive (e.g. 8\u201310 dB); warns only on severe collapse in mono.",
        when_to_adjust=(
            "Keep at 6.0 dB for balanced pop/rock mixing.",
            "Lower to 3.0\u20134.0 dB on lead instruments, bass stereo widens, or club/broadcast stems.",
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
            "and 1/3-octave frequency bands so phase problems (such as out-of-phase sub-bass, "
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
            "Raise to 500\u20131000 ms if wide chorus effects create too many short regions.",
        ),
        interactions=(
            "Only applies when Windowed analysis is enabled.",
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
            "Only applies when Windowed analysis is enabled.",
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
            "Requires Windowed analysis to be enabled.",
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
        effect_low="Stricter (e.g. 1e-9 / ~−180 dBFS = virtually bit-exact); even tiny dither differences keep the file stereo.",
        effect_high="More tolerant (e.g. 1e-4 / ~−80 dBFS); collapses dithered or lightly processed dual-mono files.",
        when_to_adjust=(
            "Keep at 1e-5 (~−100 dBFS) to catch bounced dual-mono stems including 24-bit dither.",
            "Lower to 1e-9 (~−180 dBFS) if only virtually bit-identical L/R files should be auto-flagged (must stay > 0).",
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
            "Detection boundary only \u2014 the actual repair filter cutoff is set separately under Corrective processing (Low-cut cutoff).",
        ),
        impact_scope="phase2",
    ),
    "subsonic_warn_ratio_db": ParamHelp(
        summary="Subsonic-to-total energy ratio (in dB) that triggers a subsonic rumble warning.",
        what_it_controls=(
            "Compares energy below Subsonic cutoff frequency against the track's total energy. "
            "At \u221220 dB (1% of total energy), a single track barely shows it, but summing 8\u201312 tracks "
            "with correlated room rumble steals mix-bus headroom."
        ),
        effect_low="More sensitive (e.g. \u221225 dB / ~0.3% energy); stricter low-end cleanliness check.",
        effect_high="Less sensitive (e.g. \u221215 dB / ~3% energy); flags only obvious rumble or stand thumps.",
        when_to_adjust=(
            "Keep at \u221220 dB for general mix prep.",
            "Use \u221225 dB for dense live drum/band sessions where low-end buildup compounds across mics.",
            "Use \u221215 dB to avoid flagging resonant acoustic instruments.",
        ),
        interactions=(
            "Determines which tracks are auto-selected when Auto Subsonic Filter is enabled under Corrective processing.",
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
            "Only applies when Windowed analysis is enabled.",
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
            "Only applies when Windowed analysis is enabled.",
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
        impact_scope="new_session",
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
            "Works together with Target RMS (dBFS) and Max boost (dB): each track receives whichever gain is lowest so it never exceeds Peak ceiling or Max boost.",
            "Tracks matching Force peak pattern always target this ceiling directly.",
        ),
        impact_scope="phase2",
    ),
    "max_gain_db": ParamHelp(
        summary="Upper cap (in dB) on automatic positive gain boost applied to very quiet stems.",
        what_it_controls=(
            "Prevents extreme automatic amplification of quiet ambience tracks, distant room mics, or "
            "low-level noise floors. Tracks at or below \u221270.0 dBFS peak are treated as silent and held at 0.0 dB."
        ),
        effect_low="More conservative boost (e.g. 12\u201318 dB); keeps very quiet stems from pulling up noise floor.",
        effect_high="Allows heavier recovery boost (up to 36 dB) on severely under-recorded stems.",
        when_to_adjust=(
            "Keep at 24.0 dB for balanced studio protection.",
            "Lower to 12\u201315 dB if quiet bleed/ambience tracks are getting boosted too aggressively.",
        ),
        interactions=(
            "Caps positive gain only; attenuation (negative gain) on loud tracks is never capped.",
        ),
        impact_scope="phase2",
    ),
    "force_peak": ParamHelp(
        summary="Optional track-name pattern forcing matching tracks to normalize strictly to Peak ceiling.",
        what_it_controls=(
            "Any track whose filename matches this case-insensitive pattern (separate multiple keywords "
            "with |, such as kick|snare|tom|clap) bypasses Target RMS and normalizes directly to "
            "Peak ceiling (dBFS). Leave empty to let each track's crest factor decide automatically."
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
            "Disable if you export exclusively to other DAWs.",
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
            "Pro Tools instance via Pro Tools Scripting (PTSL) and applies post-close .ptx updates."
        ),
        option_effects={
            "offline_ptx": "Fast, deterministic offline .ptx creation directly from the .ptxt template \u2014 no running Pro Tools instance, network port, or temporary directory needed.",
            "ptsl_hybrid": "Automates a running Pro Tools instance via Pro Tools Scripting (PTSL), then applies advanced routing and gain staging on close. Uses the 7 PTSL Connection Settings.",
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
            "each Create (starting from Global \u203a Default project directory or the current session folder)."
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
            "When checked, you can create a fresh Pro Tools .ptx session from scratch without "
            "configuring a .ptxt template. Routing Folders and stereo buses routed to Out 1-2 are "
            "auto-created from active SessionPrep groups."
        ),
        when_to_adjust=(
            "Keep enabled to start new Pro Tools sessions immediately without preparing a mix template.",
            "Uncheck to hide 'Blank Pro Tools Project' from the Phase 3 DAW target dropdown when you only use studio templates.",
        ),
        interactions=(
            "Blank Pro Tools Project uses the default +12.0 dB fader ceiling and creates Mix/Edit groups with native Clip Gain staging automatically.",
        ),
        impact_scope="phase3",
    ),
    "protools_trim_plugin": ParamHelp(
        summary="Preferred Slot A AAX gain-trim plugin for Pro Tools mix buses during Signal Flow bus calibration.",
        what_it_controls=(
            "Selects which supported AAX gain-trim plugin SessionPrep uses in Slot A of Routing "
            "Folders and Aux buses when Stage Mix Buses (Signal Flow) requires pre-insert bus trim. "
            "Pro Tools audio tracks always use native pre-insert Clip Gain; Slot A AAX Trim applies "
            "to mix buses only. Auto keeps any supported trim already in Slot A (activating, "
            "unbypassing, and setting its gain in place) and falls back to stock Avid Trim on empty "
            "slots; explicit choices update matching trims in place, replace other supported trim "
            "plugins in Slot A, and insert a fresh calibrated instance automatically when Slot A is "
            "empty. Unrelated plugins in Slot A block staging with a clear fix message."
        ),
        option_effects={
            "auto": "Keeps any supported Slot A trim already present in your template (updating gain in place) and falls back to stock Avid Trim when empty.",
            "trim": "Use stock Avid Trim everywhere (updating existing Avid Trim, replacing other supported Slot A trims, or inserting into empty Slot A).",
            "trackcontrol": "Use DMG Audio TrackControl (updating existing TrackControl, replacing other supported Slot A trims, or inserting automatically when empty).",
            "protility": "Use Process.Audio Protility (updating existing Protility, replacing other supported Slot A trims, or inserting automatically when empty).",
        },
        when_to_adjust=(
            "Keep Auto so templates with TrackControl or Protility stay consistent while fresh templates safely use Avid Trim.",
            "Pick an explicit plugin if you want to standardize on one trim plugin across all buses.",
        ),
        interactions=(
            "Active when Stage Mix Buses (Signal Flow) is checked; disabled automatically when bus staging is off.",
            "Inactive or bypassed supported trims in Slot A are automatically activated and unbypassed when staged.",
        ),
        impact_scope="phase3",
    ),
    "protools_stage_bus_faders": ParamHelp(
        summary="Simulates your template's routing chain to calibrate Pro Tools Routing Folder and Aux mix buses.",
        what_it_controls=(
            "Follows your template's complete signal path (tracks \u2192 routing folders \u2192 subgroup "
            "auxes \u2192 mix bus), sums the staged audio tracks using the template's Pan Depth, "
            "and calibrates mix bus Slot A Trim and bus faders so subgroup inserts hit healthy operating "
            "levels without clipping."
        ),
        when_to_adjust=(
            "Keep enabled for multi-bus mix templates so drum, vocal, and instrument buses don't overload when 20+ tracks sum.",
            "Disable for track-only normalization leaving all template mix bus faders and Slot A trims untouched.",
        ),
        interactions=(
            "Uses Pre-Insert Trim (Slot A) on buses and automatically reads the template's Pan Depth.",
            "Previewed live in Phase 3's Signal Flow view.",
        ),
        impact_scope="phase3",
    ),
    "protools_pan_law_db": ParamHelp(
        summary="Fallback pan depth (in dB) used when summing mono and panned tracks through the Pro Tools bus chain.",
        what_it_controls=(
            "Offline .ptx/.ptxt templates automatically read and honor the session's declared Pro Tools Pan Depth "
            "(\u22122.5, \u22123.0, \u22124.5, or \u22126.0 dB). This fallback is used for PTSL transfers or legacy files whose pan depth "
            "cannot be read."
        ),
        effect_low="Deeper center attenuation (e.g. \u22124.5 to \u22126.0 dB); mono tracks sum quieter into stereo buses.",
        effect_high="Shallower center attenuation (e.g. 0.0 to \u22122.5 dB); mono tracks sum hotter into stereo buses.",
        when_to_adjust=(
            "Only needed for PTSL transfers or legacy templates without a readable pan depth; match Setup -> Session -> Pan Depth in Pro Tools (default −3.0 dB; legacy templates often use −2.5 dB).",
        ),
        interactions=(
            "Only used when Stage Mix Buses (Signal Flow) is enabled and the template does not declare a pan depth.",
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
            "Required for accurate downstream bus summing when Stage Mix Buses (Signal Flow) is enabled.",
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
        summary="Removes empty template folders, unused downstream Aux buses, and unused VCAs on export.",
        what_it_controls=(
            "Checks your template's routing during export and removes unassigned template folders, "
            "empty downstream Aux buses that no longer receive any audio, and unused VCA masters "
            "while preserving template FX folders/returns, active parallel buses, and master outputs."
        ),
        when_to_adjust=(
            "Keep enabled for a clean mixer showing only active folders, buses, and VCAs for the current song.",
            "Disable if you want unused template folders, buses, and VCAs kept ready in the mixer.",
        ),
        interactions=(
            "Directly drives the live Prune summary counter and Downstream Buses & Auxes status in Phase 3.",
        ),
        impact_scope="phase3",
    ),
    "protools_apply_track_colors": ParamHelp(
        summary="Maps SessionPrep group colors onto created Pro Tools tracks and Blank Project folders.",
        what_it_controls=(
            "Converts SessionPrep group RGB colors to the nearest Pro Tools palette swatch on created "
            "audio tracks (and Blank Project Routing Folders). Uncheck to leave tracks at Pro Tools' "
            "default color."
        ),
        when_to_adjust=(
            "Keep enabled so imported stems match your SessionPrep group color coding immediately.",
            "Disable if you prefer Pro Tools' default track colors or manual coloring.",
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
        summary="Company name sent when connecting to Pro Tools Scripting (PTSL).",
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
        summary="Application name sent when connecting to Pro Tools Scripting (PTSL).",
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
        summary="Hostname or IP address where Pro Tools Scripting (PTSL) is listening.",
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
        summary="Network port number for Pro Tools Scripting (Pro Tools default: 31416).",
        what_it_controls=(
            "Specifies the port used for live Pro Tools PTSL communication."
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
            "raw": "Evaluate peaks on the source audio transferred to the DAW (original file or repaired WAV from Phase 2). Recommended predictable default.",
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
            "Disable if you do not export to DAWproject-compatible DAWs.",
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
            "to choose a save location on each Create (starting from Global \u203a Default project "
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
            "When checked, you can create a fresh .dawproject session from scratch without "
            "configuring a template file. Submix Folder tracks routed to Master are auto-created "
            "from active SessionPrep groups."
        ),
        when_to_adjust=(
            "Keep enabled to export clean .dawproject sessions immediately without preparing a mix template.",
            "Uncheck to hide 'Blank DAWproject' from the Phase 3 DAW target dropdown when you only use saved templates.",
        ),
        interactions=(
            "Blank DAWproject uses the default +6.0 dB fader ceiling. In 'Auto (Template / TrackControl)' Slot 1 VST3 Trim mode, SessionPrep automatically inserts calibrated DMG Audio TrackControl presets on tracks and buses.",
        ),
        impact_scope="phase3",
    ),
    "dawproject_track_gain_method": ParamHelp(
        summary="Chooses how pre-insert track gain is written in DAWproject when Session Gain Staging is active.",
        what_it_controls=(
            "Selects the DAWproject track-level pre-insert gain mechanism used when Session Gain "
            "Staging is Preserve Mix or Unity. Fader policy (Preserve Mix vs. Unity vs. Off) is "
            "controlled solely by the Session Gain Staging selector in Phase 1 and the Phase 2 "
            "Session Config header."
        ),
        option_effects={
            "trim": "Inserts a verified Slot 1 VST3 Trim plugin (TrackControl or Protility) carrying pre-insert gain on audio tracks. Recommended cross-DAW default (verified in Cubase 16 & Bitwig 6).",
            "clip_gain": "Writes DAWproject Clip Gain directly on audio clips with zero track plugins. Verified in Bitwig Studio 6; Cubase 16 ignores DAWproject clip-gain lanes on import.",
        },
        when_to_adjust=(
            "Keep Slot 1 VST3 Trim (cross-DAW) for projects opened in Cubase / Nuendo or mixed DAW workflows.",
            "Choose Clip Gain (Bitwig / spec) for hosts like Bitwig Studio 6 that import DAWproject clip-gain lanes and leave track insert racks clean.",
        ),
        interactions=(
            "When Session Gain Staging is Off, neither Clip Gain nor Slot 1 VST3 track trims are written.",
            "Watch the live Signal Chain Preview below for the exact Clip Gain, Slot 1 Trim, Track Fader, and Bus flow.",
        ),
        impact_scope="phase3",
    ),
    "dawproject_trim_plugin": ParamHelp(
        summary="Selects which supported VST3 trim plugin to use in Slot 1 (from your template or auto-created).",
        what_it_controls=(
            "Chooses the preferred VST3 trim plugin for Slot 1 on audio tracks (when Track Gain Method "
            "is Slot 1 VST3 Trim) and calibrated mix buses. Auto keeps any supported VST3 trim already "
            "in Slot 1 (activating, unbypassing, and updating its gain in place) and falls back to your "
            "template's trim plugin or calibrated DMG Audio TrackControl when empty. Explicit "
            "TrackControl or Protility updates matching Slot 1 trims in place, replaces other supported "
            "trim plugins in Slot 1, and inserts calibrated presets automatically when empty. Unrelated "
            "plugins in Slot 1 block bus staging with a clear fix message."
        ),
        option_effects={
            "auto": "Keeps existing supported Slot 1 trims, prefers the template's clean VST3 trim plugin, and falls back to calibrated DMG Audio TrackControl.",
            "trackcontrol": "Use DMG Audio TrackControl VST3 (updates existing TrackControl, replaces other supported Slot 1 trims, or inserts automatically when empty).",
            "protility": "Use Process.Audio Protility VST3 (updates existing Protility, replaces other supported Slot 1 trims, or inserts automatically when empty).",
        },
        when_to_adjust=(
            "Keep Auto (Template / TrackControl) so templates keep their existing trim plugin while fresh templates and Blank projects use TrackControl automatically.",
            "Choose TrackControl or Protility explicitly to standardize Slot 1 across all tracks and buses.",
        ),
        interactions=(
            "Active whenever Track Gain Method is Pre-Insert Trim (Slot 1 VST3) or Stage Mix Buses (Signal Flow) is enabled.",
        ),
        impact_scope="phase3",
    ),
    "dawproject_apply_trim_gain": ParamHelp(
        summary="Writes the computed dB gain directly into inserted VST3 trim plugin settings.",
        what_it_controls=(
            "When enabled (default), SessionPrep writes the exact calibrated gain value directly into "
            "TrackControl or Protility VST3 plugin settings for tracks (in Pre-Insert Trim mode) and "
            "staged buses (verified in Cubase 16 & Bitwig 6). Uncheck to insert plugins safely at unity (0.0 dB)."
        ),
        when_to_adjust=(
            "Keep enabled for full automatic pre-insert VST3 gain staging on tracks and buses.",
            "Uncheck if you want Slot 1 TrackControl/Protility plugins inserted at unity (0.0 dB) for manual dialing.",
        ),
        interactions=(
            "Active whenever Track Gain Method is Pre-Insert Trim (Slot 1 VST3) or Stage Mix Buses (Signal Flow) is enabled.",
        ),
        impact_scope="phase3",
    ),
    "dawproject_stage_bus_faders": ParamHelp(
        summary="Simulates the DAWproject routing chain to calibrate routing-folder and submix bus faders.",
        what_it_controls=(
            "Follows the template's routing chain, sums the staged audio tracks using the configured "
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
        summary="Pan depth (in dB) used when summing mono and panned tracks through the DAWproject bus chain.",
        what_it_controls=(
            "Matches your target DAW's pan law (\u22123.0 dB constant power is standard in Cubase, Studio One, "
            "and Bitwig) so predicted bus sums match actual DAW playback."
        ),
        effect_low="Deeper center attenuation (e.g. \u22124.5 to \u22126.0 dB); mono tracks sum quieter into stereo buses.",
        effect_high="Shallower center attenuation (e.g. 0.0 to \u22122.5 dB); mono tracks sum hotter into stereo buses.",
        when_to_adjust=(
            "Keep at \u22123.0 dB for constant-power stereo panning; adjust if your DAW project uses \u22124.5 dB or \u22126.0 dB.",
        ),
        interactions=(
            "Only used when Stage Mix Buses (Signal Flow) is enabled.",
        ),
        impact_scope="phase3",
    ),
    "dawproject_remove_unused_buses": ParamHelp(
        summary="Removes empty template folders, unused submix buses, and unused VCAs on export.",
        what_it_controls=(
            "Checks the DAWproject routing chain on export and removes unassigned template folders, "
            "empty submix buses that no longer receive any audio, and unused VCA tracks while "
            "preserving template FX folders/returns and active parallel buses."
        ),
        when_to_adjust=(
            "Keep enabled for lean sessions tailored to the imported tracks.",
            "Disable if you want empty template folders, submixes, and VCAs kept for later additions.",
        ),
        interactions=(
            "Directly drives the live Prune summary counter and Downstream Buses & Auxes status in Phase 3.",
        ),
        impact_scope="phase3",
    ),
    "dawproject_apply_track_colors": ParamHelp(
        summary="Applies SessionPrep group colors onto created DAWproject tracks, clips, and Blank Project folders.",
        what_it_controls=(
            "Applies your SessionPrep group colors onto created audio tracks, audio clips, and Blank "
            "Project Submix Folders. Uncheck to leave track colors unset."
        ),
        when_to_adjust=(
            "Keep enabled for consistent group color coding across DAWproject-compatible hosts.",
            "Disable if you want your target DAW to assign its own default track colors on import.",
        ),
        impact_scope="phase3",
    ),
    "dawproject_strip_scope": ParamHelp(
        summary="Controls which audio tracks receive non-destructive Strip Silence subclip placement in DAWproject exports.",
        what_it_controls=(
            "Splits silent gaps out of intermittent tracks by creating non-destructive subclips with "
            "editable start/end handles and micro-fades referencing the original embedded audio file."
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
        effect_low="More conservative (\u221272 to \u221296 dB); preserves very quiet detail and room tails.",
        effect_high="More aggressive (\u221248 to \u221224 dB); cuts higher-level bleed between phrases.",
        when_to_adjust=(
            "Keep at \u221260.0 dB for a conservative default; tune per track live in the Phase 3 waveform preview.",
        ),
        interactions=(
            "Evaluated against Raw source audio or Post-Slot 1 Trim audio depending on Detection Reference.",
        ),
        impact_scope="phase3",
    ),
    "dawproject_strip_min_duration_ms": ParamHelp(
        summary="Minimum silent gap length (in ms) required before splitting a track into separate subclips.",
        what_it_controls=(
            "Prevents rapid micro-chopping between closely spaced hits or syllables; gaps shorter than this "
            "duration stay continuous inside one clip."
        ),
        effect_low="Splits shorter pauses (100\u2013500 ms); produces more individual clips.",
        effect_high="Splits only long silent passages (2000\u20135000 ms); keeps phrases intact.",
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
            "Extends each kept subclip earlier than the first above-threshold block so breaths, pick attacks, "
            "and soft transients are never truncated."
        ),
        effect_low="Tighter leading edges (0\u201310 ms); higher risk of clipping soft attacks.",
        effect_high="Generous pre-roll (50\u2013250 ms); preserves inhales and swelling entrances.",
        when_to_adjust=(
            "Keep at 25 ms (and >= Boundary Micro-Fade) so fade-ins complete before the main transient.",
        ),
        interactions=(
            "Touching or overlapping padded subclips merge cleanly into one continuous clip.",
        ),
        impact_scope="phase3",
    ),
    "dawproject_strip_end_pad_ms": ParamHelp(
        summary="Post-roll release margin (in ms) preserved after every active audio phrase.",
        what_it_controls=(
            "Extends each kept subclip past the last above-threshold block so natural instrument sustain, "
            "vocal tails, and room decay fade cleanly."
        ),
        effect_low="Shorter tails (10\u201340 ms); tighter gating on dry percussive hits.",
        effect_high="Longer tails (150\u20131000 ms); protects cymbal wash and resonant decays.",
        when_to_adjust=(
            "Keep at 100 ms by default; raise for resonant toms, acoustic guitars, or reverberant vocals.",
        ),
        interactions=(
            "Touching or overlapping End Pad and Start Pad margins merge adjacent clips automatically.",
        ),
        impact_scope="phase3",
    ),
    "dawproject_strip_micro_fade_ms": ParamHelp(
        summary="Fade-in and fade-out duration (in ms) added at internal Strip Silence cut edges.",
        what_it_controls=(
            "Adds short, click-free boundary fades at every newly created internal subclip edge (never at "
            "file start or file end). Automatically clamped to at most half the clip length. Set to 0.0 ms to disable."
        ),
        effect_low="Crisper cuts (0\u20132 ms); 0.0 ms omits boundary fades completely.",
        effect_high="Softer transitions (5\u201320 ms); smoother room-tone transitions on noisy tracks.",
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
            "gain is active (for example, when Session Gain Staging is Off), post-gain is 0.0 dB so "
            "both options match."
        ),
        option_effects={
            "raw": "Evaluate peaks on the source audio transferred to the DAW (original file or repaired WAV from Phase 2). Recommended predictable default.",
            "post_gain": "Shift the effective detection level by the track's effective Slot 1 VST3 Trim or Clip Gain before comparing against Strip Threshold.",
        },
        when_to_adjust=(
            "Keep Raw source audio for predictable threshold behavior independent of trim or clip-gain changes.",
        ),
        interactions=(
            "Differs from Raw when a calibrated VST3 trim plugin or Clip Gain mode is active.",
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
            "skip_empty": "Create the track cleanly with no audio clip placed on the timeline.",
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
            "Leave empty to choose a parent folder on each Create (starting from Global \u203a Default "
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
        what_it_controls="When checked, you can export directly to a fresh .rpp project with top-level Folder Tracks auto-created from active SessionPrep groups.",
        impact_scope="phase3",
    ),
    "reaper_track_gain_method": ParamHelp(
        summary="Chooses how pre-insert track gain is written to REAPER audio tracks when Session Gain Staging is active.",
        what_it_controls=(
            "Selects REAPER's track-level pre-insert gain mechanism when Session Gain Staging is "
            "Preserve Mix or Unity. Fader policy (Preserve Mix vs. Unity vs. Off) is controlled "
            "by the Session Gain Staging selector in Phase 1 and Phase 2 Session Config."
        ),
        option_effects={
            "clip_gain": "Apply calibrated Peak-Capped RMS gain via native Item Gain with zero track plugins (recommended default).",
            "trim": "Insert a Slot 1 Trim plugin (JSFX or VST3) carrying calibrated pre-insert gain on audio tracks.",
        },
        interactions=(
            "When Session Gain Staging is Off, neither Item Gain nor Slot 1 track trims are written.",
        ),
        impact_scope="phase3",
    ),
    "reaper_trim_plugin": ParamHelp(
        summary="Selects the Pre-Insert Trim plugin used on staged REAPER buses (and audio tracks when Track Gain Method is Pre-Insert Trim).",
        what_it_controls=(
            "Defaults to REAPER's built-in JSFX utility/volume (zero third-party plugins). Also "
            "supports Auto (keeps existing supported trims or falls back to JSFX) and explicit "
            "TrackControl or Protility VST3 (using your template's trim plugin or inserting a "
            "calibrated preset automatically). Explicit choices replace other supported trim plugins "
            "in Slot 1, bring offline/bypassed trims online, and block on unrelated Slot 1 plugins."
        ),
        option_effects={
            "jsfx_volume": "Use REAPER's built-in JSFX utility/volume (\u2212150 to +24 dB trim with internal clipping ceiling disabled; replaces other supported Slot 1 trims).",
            "auto": "Keeps any supported JSFX or VST3 trim already in Slot 1, prefers the template's VST3 trim plugin when empty, and falls back to built-in JSFX utility/volume.",
            "trackcontrol": "Use DMG Audio TrackControl VST3 (updates existing TrackControl, replaces other supported Slot 1 trims, or inserts automatically when empty).",
            "protility": "Use Process.Audio Protility VST3 (updates existing Protility, replaces other supported Slot 1 trims, or inserts automatically when empty).",
        },
        interactions=(
            "Active whenever Track Gain Method is Pre-Insert Trim or Stage Mix Buses (Signal Flow) is enabled.",
        ),
        impact_scope="phase3",
    ),
    "reaper_apply_trim_gain": ParamHelp(
        summary="Write calibrated Peak-Capped RMS trim gain into inserted Pre-Insert Trim plugins.",
        what_it_controls="When unchecked, inserted Pre-Insert Trim plugins remain at unity 0.0 dB instead of carrying calibrated trim gain.",
        interactions=(
            "Active whenever Track Gain Method is Pre-Insert Trim or Stage Mix Buses (Signal Flow) is enabled.",
        ),
        impact_scope="phase3",
    ),
    "reaper_stage_bus_faders": ParamHelp(
        summary="Stage active REAPER folder and submix buses via Signal Flow.",
        what_it_controls="Computes bus sums across folder routing and track sends, applying Slot 1 Trim and inverse bus faders within the template fader ceiling.",
        impact_scope="phase3",
    ),
    "reaper_pan_law_db": ParamHelp(
        summary="Fallback stereo pan law for REAPER Signal Flow calculations.",
        what_it_controls=(
            "Used only when the .rpp template has no project pan law set (REAPER defaults to 0.0 dB). "
            "Configured project pan laws (including gain-compensated modes) and per-track pan-law "
            "overrides are read and honored automatically."
        ),
        impact_scope="phase3",
    ),
    "reaper_remove_empty_folders": ParamHelp(
        summary="Removes empty template folders, unused submix buses, and unused VCA leaders on export.",
        what_it_controls=(
            "Removes unassigned template folder tracks, empty downstream receive and submix "
            "buses with no audio feeding them (ignoring sidechain receives), and unused VCA "
            "leader tracks while keeping folder nesting, FX folders/returns, active parallel "
            "buses, and surviving sends intact."
        ),
        impact_scope="phase3",
    ),
    "reaper_apply_track_colors": ParamHelp(
        summary="Apply SessionPrep group colors to newly created REAPER tracks.",
        what_it_controls="Applies SessionPrep group colors onto newly created REAPER audio tracks and Blank Project auto-folders.",
        impact_scope="phase3",
    ),
    "reaper_link_template_vcas": ParamHelp(
        summary="Links newly inserted REAPER audio tracks to their assigned folder's template leaf VCA leader.",
        what_it_controls=(
            "Links newly inserted audio tracks directly to their assigned folder's template leaf VCA "
            "master (via REAPER VCA Track Groups) so VCA faders scale individual tracks and their "
            "post-fader sends rather than the folder bus."
        ),
        when_to_adjust=(
            "Keep enabled if your template uses per-folder leaf VCAs (e.g., KIK-VCA, VOX-VCA) feeding family VCAs.",
            "Disable if you want inserted tracks unlinked from template VCAs for manual VCA wiring.",
        ),
        interactions=(
            "Double-VCA protection: automatically skips leaf VCA linking if the folder bus or any downstream bus is already controlled by that VCA or a parent VCA, preventing double attenuation.",
            "When disabled with Clean Up Unused Template Tracks enabled, unused leaf and parent VCAs with zero controlled tracks or buses are pruned (FX VCAs remain intact).",
            "Applies in Mix Template mode only (Blank Project mode has no template VCAs); reflected live in Phase 3's summary strip (VCAs) and Signal Flow preview.",
        ),
        impact_scope="phase3",
    ),
    "reaper_strip_scope": ParamHelp(
        summary="Choose which REAPER tracks receive non-destructive Strip Silence subclips.",
        what_it_controls="Splits quiet gaps into non-destructive item subclips with boundary fades referencing the original audio files in the project's Media folder.",
        option_effects={
            "off": "Disable automatic Strip Silence for all tracks unless manually forced on per track in Phase 3.",
            "group_opt_in": "Automatically strip only tracks belonging to groups checked for Strip Silence in Global \u203a Groups (recommended default).",
            "all_tracks": "Enable Strip Silence on every assigned track unless forced off per track in Phase 3.",
        },
        impact_scope="phase3",
    ),
    "reaper_strip_threshold_db": ParamHelp(
        summary="Silence threshold (dBFS) below which REAPER Strip Silence removes gaps.",
        what_it_controls="Audio continuously below this threshold for at least Min Strip Duration is omitted between kept item subclips.",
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
        summary="Non-destructive fade-in and fade-out length (ms) at stripped REAPER item boundaries.",
        what_it_controls="Prevents clicks at subclip cuts while remaining fully editable inside REAPER.",
        effect_low="Shorter, sharper fade transitions at edit boundaries.",
        effect_high="Smoother, longer boundary fades.",
        impact_scope="phase3",
    ),
    "reaper_strip_detection_ref": ParamHelp(
        summary="Select whether REAPER Strip Silence measures raw source audio or post-gain audio.",
        what_it_controls="Raw mode measures the source WAV directly (pre-Item Gain); post-gain mode offsets by planned Item Gain or Slot 1 Trim.",
        option_effects={
            "raw": "Evaluate peaks on the source audio transferred to REAPER (original or repaired WAV from Phase 2).",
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
        what_it_controls="When checked, you can export directly to a fresh .logicx project built from scratch with Summing Track Stacks auto-created from active SessionPrep groups.",
        impact_scope="phase3",
    ),
    "logic_track_gain_method": ParamHelp(
        summary="Chooses how pre-insert track gain is written to Logic Pro audio tracks when Session Gain Staging is active.",
        what_it_controls=(
            "Selects Logic Pro's track-level pre-insert gain mechanism when Session Gain Staging is "
            "Preserve Mix or Unity. Fader policy (Preserve Mix vs. Unity vs. Off) is controlled by "
            "the Session Gain Staging selector in Phase 1 and Phase 2 Session Config."
        ),
        option_effects={
            "clip_gain": "Apply native Region Gain in 0.1 dB steps (-30.0 to +30.0 dB) with zero plugins on audio tracks (recommended default).",
            "trim": "Insert built-in Apple Utility \u2192 Gain in Slot 1 (smooth continuous -96 to +24 dB range) on audio tracks.",
        },
        interactions=(
            "When Session Gain Staging is Off, neither Region Gain nor Slot 1 Utility \u2192 Gain track trims are written.",
        ),
        impact_scope="phase3",
    ),
    "logic_apply_trim_gain": ParamHelp(
        summary="Write calibrated Peak-Capped RMS gain into Slot 1 Utility \u2192 Gain inserts.",
        what_it_controls="When checked, Summing Stack / Aux bus Utility \u2192 Gain inserts (and audio tracks when Track Gain Method is Pre-Insert Trim (Utility \u2192 Gain)) receive computed Signal Flow gain. Uncheck to insert Utility \u2192 Gain at unity 0.0 dB.",
        interactions=(
            "Active whenever Track Gain Method is Pre-Insert Trim (Utility \u2192 Gain) or Stage Mix Buses (Signal Flow) is enabled.",
        ),
        impact_scope="phase3",
    ),
    "logic_stage_bus_faders": ParamHelp(
        summary="Calibrate active Logic Pro Summing Track Stacks and Aux buses via Signal Flow.",
        what_it_controls="Computes and applies Slot 1 Apple Utility -> Gain trims and compensating bus faders (respecting Logic's +6.0 dB fader ceiling).",
        impact_scope="phase3",
    ),
    "logic_pan_law_db": ParamHelp(
        summary="Fallback mono-to-stereo pan law (dB) when a Logic Pro project's configured Pan Law cannot be read.",
        what_it_controls=(
            "SessionPrep automatically reads and honors each .logicx project's configured Pan Law "
            "(including compensated modes such as Logic's default \u22123 dB compensated). This value "
            "is used only as a fallback if a template's Pan Law cannot be read."
        ),
        effect_low="Stronger fallback center attenuation assumed for mono tracks feeding stereo buses (\u22126.0 dB).",
        effect_high="No fallback center attenuation assumed (0.0 dB pan law).",
        impact_scope="phase3",
    ),
    "logic_hide_unused_stacks": ParamHelp(
        summary="Hides and powers off unused template Track Stacks, empty placeholders, and arrange-row Auxes.",
        what_it_controls=(
            "Because Logic Pro templates keep mixer channels in place, SessionPrep sets Hide and "
            "Track Power Off on unused template Track Stacks (Summing & Folder), empty member "
            "placeholders, and unused arrange-window Auxes to save CPU while keeping template routing, "
            "FX stacks, and mixer-only Auxes intact."
        ),
        when_to_adjust=(
            "Keep enabled for an uncluttered Logic Tracks area with unused stacks powered off.",
            "Disable if you want all template Track Stacks and arrange-row Auxes left visible and powered on.",
        ),
        interactions=(
            "Directly drives the live Hide summary counter and Downstream Buses & Auxes status in Phase 3.",
        ),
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
        what_it_controls="Raw mode evaluates the source WAV directly (pre-Region Gain); post-gain mode offsets by planned Region Gain or Slot 1 Utility -> Gain.",
        option_effects={
            "raw": "Evaluate peaks on the source audio transferred to Logic Pro (original or repaired WAV from Phase 2).",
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
        what_it_controls="When checked, you can create a fresh Fender Studio Pro 8 song from scratch with Bus Folders auto-created from active SessionPrep groups.",
        impact_scope="phase3",
    ),
    "studiopro_track_gain_method": ParamHelp(
        summary="Chooses how pre-insert track gain is written to Fender Studio Pro audio tracks when Session Gain Staging is active.",
        what_it_controls=(
            "Selects Fender Studio Pro's track-level pre-insert gain mechanism when Session Gain "
            "Staging is Preserve Mix or Unity. Fader policy (Preserve Mix vs. Unity vs. Off) is "
            "controlled by the Session Gain Staging selector in Phase 1 and Phase 2 Session Config."
        ),
        option_effects={
            "clip_gain": "Apply calibrated Peak-Capped RMS gain via native Clip Gain with zero plugins on audio tracks (recommended default).",
            "trim": "Apply calibrated pre-insert gain via Channel Input Trim or Slot 1 Mixtool on audio tracks.",
        },
        interactions=(
            "When Session Gain Staging is Off, neither Clip Gain nor Pre-Insert Trim is written on audio tracks.",
        ),
        impact_scope="phase3",
    ),
    "studiopro_trim_plugin": ParamHelp(
        summary="Selects the built-in pre-insert trim stage used on Studio Pro mix buses (and audio tracks in Pre-Insert Trim mode).",
        what_it_controls="Choose between Studio Pro's native pre-insert Channel Input Trim (-24 to +24 dB, zero insert slots consumed) and stock PreSonus Mixtool in Slot 1 (-24 to +24 dB).",
        option_effects={
            "input_fx": "Use Studio Pro's native Console Channel Input Trim (-24 to +24 dB) before Slot 1 without consuming an insert slot or colliding with Slot 1 plugins (recommended default).",
            "mixtool": "Insert or update stock PreSonus Mixtool (-24 to +24 dB) in Slot 1, matching Slot 1 Trim workflows in other DAWs.",
        },
        interactions=(
            "Active whenever Track Gain Method is Pre-Insert Trim or Stage Mix Buses (Signal Flow) is enabled.",
        ),
        impact_scope="phase3",
    ),
    "studiopro_apply_trim_gain": ParamHelp(
        summary="Write calibrated Peak-Capped RMS trim gain into Studio Pro pre-insert trim stages.",
        what_it_controls="When checked, Bus Folder / Group / FX bus trims (and audio tracks when Track Gain Method is Pre-Insert Trim) receive computed Signal Flow gain. Uncheck to keep trim at unity 0.0 dB.",
        interactions=(
            "Active whenever Track Gain Method is Pre-Insert Trim (Input Trim / Mixtool) or Stage Mix Buses (Signal Flow) is enabled.",
        ),
        impact_scope="phase3",
    ),
    "studiopro_stage_bus_faders": ParamHelp(
        summary="Calibrate active Fender Studio Pro Bus Folders and Group buses via Signal Flow.",
        what_it_controls="Sums assigned tracks through the template's main bus hierarchy and VCA chains using Studio Pro's fixed -3.0 dB pan law and applies pre-insert trim + inverse bus faders (up to +10.0 dB). FX sends are excluded from main mix-bus summing.",
        impact_scope="phase3",
    ),
    "studiopro_auto_route_folders": ParamHelp(
        summary="Automatically route added audio tracks to their assigned Bus Folder (or enclosing Bus Folder).",
        what_it_controls="When checked, tracks placed in a Bus Folder (or plain subfolder inside a Bus Folder) route directly to that bus instead of Main.",
        impact_scope="phase3",
    ),
    "studiopro_remove_empty_folders": ParamHelp(
        summary="Removes empty template folders, unused buses, and unused VCAs on export.",
        what_it_controls=(
            "Removes unassigned template Folder Tracks, their linked Bus Channels, empty downstream "
            "Group buses with no audio feeding them, and unused VCA masters while keeping "
            "FX folders/returns, active parallel buses, and active routing intact."
        ),
        impact_scope="phase3",
    ),
    "studiopro_apply_track_colors": ParamHelp(
        summary="Apply SessionPrep group colors to newly created Studio Pro tracks and Blank Project Bus Folders.",
        what_it_controls="Applies your SessionPrep group colors to created Studio Pro tracks, console channels, and Blank Project Bus Folders.",
        impact_scope="phase3",
    ),
    "studiopro_link_template_vcas": ParamHelp(
        summary="Links newly inserted Studio Pro audio tracks to their assigned folder's template leaf VCA channel.",
        what_it_controls=(
            "Links newly inserted audio tracks directly to their assigned folder's template leaf VCA "
            "channel so VCA faders scale individual tracks and their post-fader sends rather than "
            "the folder's bus channel."
        ),
        when_to_adjust=(
            "Keep enabled if your template uses per-folder leaf VCAs (e.g., KIK-VCA, VOX-VCA) feeding family VCAs.",
            "Disable if you want inserted tracks unlinked from template VCAs for manual VCA wiring.",
        ),
        interactions=(
            "Double-VCA protection: automatically skips leaf VCA linking if the folder's bus or any downstream bus is already controlled by that VCA or a parent VCA, preventing double attenuation.",
            "When disabled with Clean Up Unused Template Tracks enabled, unused leaf and parent VCAs with zero controlled tracks or buses are pruned (FX VCAs remain intact).",
            "Applies in Mix Template mode only (Blank Project mode has no template VCAs); reflected live in Phase 3's summary strip (VCAs) and Signal Flow preview.",
        ),
        impact_scope="phase3",
    ),
    "studiopro_strip_scope": ParamHelp(
        summary="Choose which Fender Studio Pro tracks receive non-destructive Strip Silence subclips.",
        what_it_controls="Splits quiet stretches into non-destructive audio event subclips referencing the shared WAV files in the song's Media folder, complete with editable fade-in and fade-out handles.",
        option_effects={
            "off": "Place full unstripped audio events on all Studio Pro tracks.",
            "group_opt_in": "Strip silence on opted-in SessionPrep groups (with per-track overrides in Phase 3).",
            "all_tracks": "Strip silence on every transferred track unless individually forced off.",
        },
        impact_scope="phase3",
    ),
    "studiopro_strip_threshold_db": ParamHelp(
        summary="Silence threshold (dBFS) below which Studio Pro Strip Silence removes gaps.",
        what_it_controls="Audio continuously below this threshold for at least Min Strip Duration is omitted between kept audio event subclips.",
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
        what_it_controls="Protects drum transients and vocal consonants at event start boundaries.",
        effect_low="Tighter clip starts right at threshold crossing.",
        effect_high="More pre-roll margin before each detected hit or phrase.",
        impact_scope="phase3",
    ),
    "studiopro_strip_end_pad_ms": ParamHelp(
        summary="Tail padding (ms) preserved after each Studio Pro subclip.",
        what_it_controls="Preserves natural decay and room tails before the fade-out.",
        effect_low="Tighter clip endings immediately after audio drops below threshold.",
        effect_high="Longer decay tail preserved after each event.",
        impact_scope="phase3",
    ),
    "studiopro_strip_micro_fade_ms": ParamHelp(
        summary="Non-destructive Fade In / Fade Out duration (ms) on stripped Studio Pro audio events.",
        what_it_controls="Writes editable fade-in and fade-out handles at internal subclip cuts to prevent clicks.",
        effect_low="Shorter, sharper fade transitions at edit boundaries.",
        effect_high="Smoother, longer boundary fades.",
        impact_scope="phase3",
    ),
    "studiopro_strip_detection_ref": ParamHelp(
        summary="Select whether Studio Pro Strip Silence measures raw source audio or post-gain audio.",
        what_it_controls="Raw mode evaluates the source WAV directly (pre-Clip Gain); post-gain mode offsets by planned Clip Gain or Pre-Insert Trim.",
        option_effects={
            "raw": "Evaluate peaks on the source audio transferred to Studio Pro (original or repaired WAV from Phase 2).",
            "post_gain": "Offset peak detection by the track's planned Clip Gain or Pre-Insert Trim before comparing against Strip Threshold.",
        },
        impact_scope="phase3",
    ),
    "studiopro_strip_all_silent_policy": ParamHelp(
        summary="Safety rule when an opted-in Studio Pro track stays entirely below Strip Threshold.",
        what_it_controls="Choose whether to keep the whole audio event untouched with a warning or create an empty track with no events.",
        option_effects={
            "keep_whole_warn": "Keep the full original audio event untouched on the track and log a warning (recommended safe default).",
            "skip_empty": "Create an empty Studio Pro audio track with zero events and omit copying the silent WAV into Media/.",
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
        what_it_controls="When checked, you can create a fresh Cubase / Nuendo 12+ .cpr project from scratch with linked Folder + Group Channel pairs auto-created from active SessionPrep groups.",
        impact_scope="phase3",
    ),
    "cubase_track_gain_method": ParamHelp(
        summary="Chooses how pre-insert track gain is written to Cubase / Nuendo audio tracks when Session Gain Staging is active.",
        what_it_controls=(
            "Selects Cubase / Nuendo's track-level pre-insert gain mechanism when Session Gain Staging "
            "is Preserve Mix or Unity. Fader policy (Preserve Mix vs. Unity vs. Off) is controlled by "
            "the Session Gain Staging selector in Phase 1 and Phase 2 Session Config."
        ),
        option_effects={
            "clip_gain": "Apply calibrated Peak-Capped RMS gain via native Event Volume Clip Gain with zero insert slots consumed (recommended default).",
            "trim": "Apply calibrated pre-insert gain via built-in Channel Strip Pre-Gain (\u00b148.0 dB, pre-Slot 1, zero insert slots).",
        },
        interactions=(
            "When Session Gain Staging is Off, neither Clip Gain nor Channel Strip Pre-Gain is written on audio tracks.",
        ),
        impact_scope="phase3",
    ),
    "cubase_apply_trim_gain": ParamHelp(
        summary="Write calibrated Peak-Capped RMS trim gain into Channel Strip Pre-Gain stages.",
        what_it_controls="When checked, active Group Channels (and audio tracks when Track Gain Method is Pre-Insert Trim (Channel Strip)) receive computed Signal Flow Pre-Gain. Uncheck to leave Pre-Gain at unity 0.0 dB.",
        interactions=(
            "Active whenever Track Gain Method is Pre-Insert Trim (Channel Strip) or Stage Mix Buses (Signal Flow) is enabled.",
        ),
        impact_scope="phase3",
    ),
    "cubase_stage_bus_faders": ParamHelp(
        summary="Calibrate active Cubase / Nuendo Group Channels via Signal Flow.",
        what_it_controls="Sums assigned tracks through the template's Group Channel hierarchy and VCA chains using the template's native Pan Law and applies Channel Strip Pre-Gain + inverse bus faders (within the template's fader ceiling). FX sends and parallel Direct Routing destinations are excluded from main mix-bus summing.",
        impact_scope="phase3",
    ),
    "cubase_auto_route_folders": ParamHelp(
        summary="Automatically route added audio tracks to their folder's linked Group Channel.",
        what_it_controls="When checked, tracks placed in a linked Folder + Group pair (or nested plain subfolder inside one) route directly to that Group Channel instead of Stereo Out.",
        impact_scope="phase3",
    ),
    "cubase_remove_empty_folders": ParamHelp(
        summary="Removes empty template folders, unused downstream Group buses, and unused VCAs on export.",
        what_it_controls=(
            "Removes unassigned template Folder Tracks, their linked Group Channels, empty downstream "
            "Group buses with no audio feeding them, and unused VCA faders while keeping FX return "
            "folders and any bus targeted by active outputs, sends, or Direct Routing intact."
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
        what_it_controls="Maps SessionPrep group colors to the closest color in your template's project palette in Mix Template mode, or adds your exact SessionPrep group colors in Blank Project mode.",
        impact_scope="phase3",
    ),
    "cubase_link_template_vcas": ParamHelp(
        summary="Links newly inserted Cubase / Nuendo audio tracks to their assigned folder's template leaf VCA fader.",
        what_it_controls=(
            "Links newly inserted audio tracks directly to their assigned folder's template leaf VCA "
            "fader so VCA faders scale individual tracks and their post-fader sends rather than "
            "the folder's Group Channel."
        ),
        when_to_adjust=(
            "Keep enabled if your template uses per-folder leaf VCAs (e.g., KIK-VCA, VOX-VCA) feeding family VCAs.",
            "Disable if you want inserted tracks unlinked from template VCAs for manual VCA wiring.",
        ),
        interactions=(
            "Double-VCA protection: automatically skips leaf VCA linking if the folder's Group Channel or any downstream bus is already controlled by that VCA or a parent VCA, preventing double attenuation.",
            "When disabled with Clean Up Unused Template Tracks enabled, unused leaf and parent VCAs with zero controlled tracks or buses are pruned (FX VCAs remain intact).",
            "Applies in Mix Template mode only (Blank Project mode has no template VCAs); reflected live in Phase 3's summary strip (VCAs) and Signal Flow preview.",
        ),
        impact_scope="phase3",
    ),
    "cubase_strip_scope": ParamHelp(
        summary="Choose which Cubase / Nuendo tracks receive non-destructive Strip Silence audio event subclips.",
        what_it_controls="Splits quiet stretches into non-destructive audio event subclips referencing the shared audio files in the project's Audio pool, with editable linear Fade In and Fade Out.",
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
            "raw": "Evaluate peaks on the source audio transferred to Cubase / Nuendo (original or repaired WAV from Phase 2).",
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
    # ── Ardour ──────────────────────────────────────────────────────────
    "ardour_enabled": ParamHelp(
        summary="Enable or hide Ardour (.ardour / .template) targets in Phase 3 Session Assembly.",
        what_it_controls="Controls whether configured Ardour 7/8/9 mix templates and Blank Ardour Project appear in the Phase 3 DAW target dropdown.",
        impact_scope="phase3",
    ),
    "ardour_project_dir": ParamHelp(
        summary="Default parent directory for newly created Ardour session folders.",
        what_it_controls=(
            "Sets the parent directory for Ardour sessions created in Phase 3. When set, clicking "
            "Create writes directly into <ProjectDir>/<ProjectName>/<ProjectName>.ardour plus "
            "interchange/<ProjectName>/audiofiles/ without a folder prompt (confirming before "
            "overwriting an existing session). Leave empty to choose a parent folder on each Create."
        ),
        impact_scope="phase3",
    ),
    "ardour_enable_blank_project": ParamHelp(
        summary="Expose the built-in zero-template 'Blank Ardour Project' target.",
        what_it_controls="When checked, you can create a fresh Ardour 7/8/9 session from scratch with subgroup buses and track groups auto-created from active SessionPrep groups.",
        impact_scope="phase3",
    ),
    "ardour_track_gain_method": ParamHelp(
        summary="Chooses how pre-insert track gain is written to Ardour audio tracks when Session Gain Staging is active.",
        what_it_controls=(
            "Selects Ardour's track-level pre-insert gain mechanism when Session Gain Staging is "
            "Preserve Mix or Unity. Fader policy (Preserve Mix vs. Unity vs. Off) is controlled by "
            "the Session Gain Staging selector in Phase 1 and Phase 2 Session Config."
        ),
        option_effects={
            "clip_gain": "Apply calibrated Peak-Capped RMS gain via native Region Gain (zero insert slots, recommended default).",
            "trim": "Apply calibrated pre-insert gain via built-in Input Trim (\u00b120.0 dB, pre-Slot 1, zero third-party plugins).",
        },
        interactions=(
            "When Session Gain Staging is Off, neither Region Gain nor Input Trim is written on audio tracks.",
        ),
        impact_scope="phase3",
    ),
    "ardour_apply_trim_gain": ParamHelp(
        summary="Write calibrated Peak-Capped RMS trim gain into built-in Ardour Input Trim stages.",
        what_it_controls="When checked, active buses (and audio tracks when Track Gain Method is Pre-Insert Trim (Built-in)) receive computed Signal Flow Input Trim. Uncheck to leave Input Trim at unity 0.0 dB.",
        interactions=(
            "Active whenever Track Gain Method is Pre-Insert Trim (Built-in) or Stage Mix Buses (Signal Flow) is enabled.",
        ),
        impact_scope="phase3",
    ),
    "ardour_stage_bus_faders": ParamHelp(
        summary="Calibrate active Ardour mix buses via Signal Flow.",
        what_it_controls="Sums assigned tracks through the template's bus hierarchy and VCA chains using Ardour's fixed -3.0 dB equal-power pan law and applies built-in Input Trim (\u00b120.0 dB) + inverse bus faders (within the template's fader ceiling). Internal FX sends are excluded from main mix-bus summing.",
        impact_scope="phase3",
    ),
    "ardour_auto_route_folders": ParamHelp(
        summary="Automatically route added audio tracks to their assigned subgroup bus or track group bus.",
        what_it_controls="When checked, tracks assigned to a bus or a track group owning a subgroup bus connect directly to that bus's inputs instead of Master.",
        impact_scope="phase3",
    ),
    "ardour_remove_empty_folders": ParamHelp(
        summary="Removes unused template buses, empty track groups, and unused VCAs on export.",
        what_it_controls=(
            "Removes unassigned template buses, empty track groups, empty downstream buses "
            "with no audio feeding them, and unused VCAs while preserving Master, Monitor/Auditioner "
            "routes, FX return buses, and active parallel sends."
        ),
        when_to_adjust=(
            "Keep checked for a clean Ardour mixer containing only active stems, buses, and VCAs.",
            "Uncheck to retain spare template buses, track groups, and VCAs for manual additions later.",
        ),
        interactions=("Applies in Mix Template mode only; Blank Project mode creates only active groups.",),
        impact_scope="phase3",
    ),
    "ardour_apply_track_colors": ParamHelp(
        summary="Apply SessionPrep group colors to newly created Ardour tracks and Blank Project buses.",
        what_it_controls="Applies your exact SessionPrep group colors onto created Ardour audio tracks and Blank Project buses and track groups.",
        impact_scope="phase3",
    ),
    "ardour_link_template_vcas": ParamHelp(
        summary="Links newly inserted Ardour audio tracks to their assigned group's template leaf VCA master.",
        what_it_controls=(
            "Links newly inserted audio tracks directly to their assigned group's template leaf VCA "
            "master so VCA faders scale individual tracks and their post-fader sends rather than "
            "the subgroup bus."
        ),
        when_to_adjust=(
            "Keep enabled if your template uses per-folder leaf VCAs (e.g., KIK-VCA, VOX-VCA) feeding family VCAs.",
            "Disable if you want inserted tracks unlinked from template VCAs for manual VCA wiring.",
        ),
        interactions=(
            "Double-VCA protection: automatically skips leaf VCA linking if the folder's bus or any downstream bus is already controlled by that VCA or a parent VCA, preventing double attenuation.",
            "When disabled with Clean Up Unused Template Tracks enabled, unused leaf and parent VCAs with zero controlled tracks or buses are pruned (FX VCAs remain intact).",
            "Applies in Mix Template mode only (Blank Project mode has no template VCAs); reflected live in Phase 3's summary strip (VCAs) and Signal Flow preview.",
        ),
        impact_scope="phase3",
    ),
    "ardour_strip_scope": ParamHelp(
        summary="Choose which Ardour tracks receive non-destructive Strip Silence region subclips.",
        what_it_controls="Splits quiet stretches into non-destructive region subclips referencing the shared WAV files in the session's audio folder, with editable Fade In and Fade Out curves.",
        option_effects={
            "off": "Place full unstripped regions on all Ardour tracks.",
            "group_opt_in": "Strip silence on opted-in SessionPrep groups (with per-track overrides in Phase 3).",
            "all_tracks": "Strip silence on every transferred track unless individually forced off.",
        },
        impact_scope="phase3",
    ),
    "ardour_strip_threshold_db": ParamHelp(
        summary="Silence threshold (dBFS) below which Ardour Strip Silence removes gaps.",
        what_it_controls="Audio continuously below this threshold for at least Min Strip Duration is omitted between kept region subclips.",
        effect_low="Lower values keep quieter breaths, tails, and room tone intact.",
        effect_high="Higher values strip louder bleed and background noise.",
        impact_scope="phase3",
    ),
    "ardour_strip_min_duration_ms": ParamHelp(
        summary="Minimum silence gap duration (ms) before splitting into Ardour region subclips.",
        what_it_controls="Shorter pauses remain untouched so natural phrasing and breath pauses are preserved.",
        effect_low="Lower values split shorter pauses into more subclips.",
        effect_high="Higher values only strip longer silent gaps.",
        impact_scope="phase3",
    ),
    "ardour_strip_start_pad_ms": ParamHelp(
        summary="Pre-roll padding (ms) preserved before each Ardour region subclip.",
        what_it_controls="Protects drum transients and vocal consonants at region start boundaries.",
        effect_low="Tighter region starts right at threshold crossing.",
        effect_high="More pre-roll margin before each detected hit or phrase.",
        impact_scope="phase3",
    ),
    "ardour_strip_end_pad_ms": ParamHelp(
        summary="Tail padding (ms) preserved after each Ardour region subclip.",
        what_it_controls="Preserves natural decay and room tails before the fade-out curve.",
        effect_low="Tighter region endings immediately after audio drops below threshold.",
        effect_high="Longer decay tail preserved after each region.",
        impact_scope="phase3",
    ),
    "ardour_strip_micro_fade_ms": ParamHelp(
        summary="Non-destructive Fade In / Fade Out duration (ms) on stripped Ardour regions.",
        what_it_controls="Writes editable fade-in and fade-out curves at internal subclip cuts to prevent clicks.",
        effect_low="Shorter, sharper fade transitions at edit boundaries.",
        effect_high="Smoother, longer boundary fades.",
        impact_scope="phase3",
    ),
    "ardour_strip_detection_ref": ParamHelp(
        summary="Select whether Ardour Strip Silence measures raw source audio or post-gain audio.",
        what_it_controls="Raw mode evaluates the source WAV directly (pre-Region Gain); post-gain mode offsets by planned Region Gain or Input Trim.",
        option_effects={
            "raw": "Evaluate peaks on the source audio transferred to Ardour (original or repaired WAV from Phase 2).",
            "post_gain": "Offset peak detection by the track's planned Region Gain or Input Trim before comparing against Strip Threshold.",
        },
        impact_scope="phase3",
    ),
    "ardour_strip_all_silent_policy": ParamHelp(
        summary="Safety rule when an opted-in Ardour track stays entirely below Strip Threshold.",
        what_it_controls="Choose whether to keep the whole region untouched with a warning or create an empty track with no regions.",
        option_effects={
            "keep_whole_warn": "Keep the full original region untouched on the track and log a warning (recommended safe default).",
            "skip_empty": "Create an empty Ardour audio track with zero regions and omit copying the silent WAV into the session's audio folder.",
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
