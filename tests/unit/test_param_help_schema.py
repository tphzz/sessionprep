"""Unit tests validating ParamHelp schema, completeness across all 82 ParamSpecs, and resolvers."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from typing import Any

import pytest

from sessionpreplib.config import ANALYSIS_PARAMS, PRESENTATION_PARAMS, REPAIR_PARAMS
from sessionpreplib.daw_processors import default_daw_processors
from sessionpreplib.detectors import default_detectors
from sessionpreplib.models import (
    PARAM_IMPACT_LABELS,
    VALID_PARAM_IMPACT_SCOPES,
    ParamHelp,
    ParamSpec,
)
from sessionpreplib.param_help import (
    PARAM_GROUP_REGISTRY,
    PARAM_HELP_REGISTRY,
    group_param_specs,
    impact_scope_label,
    resolve_choice_labels,
    resolve_impact_scope,
    resolve_param_group,
    resolve_param_help,
)
from sessionpreplib.processors import default_processors


def _collect_library_specs() -> list[ParamSpec]:
    specs: list[ParamSpec] = []
    specs.extend(ANALYSIS_PARAMS)
    specs.extend(PRESENTATION_PARAMS)
    specs.extend(REPAIR_PARAMS)
    for det in default_detectors():
        specs.extend(det.config_params())
    for proc in default_processors():
        specs.extend(proc.config_params())
    for dp in default_daw_processors():
        specs.extend(dp.config_params())
    return specs


def _collect_all_specs() -> list[ParamSpec]:
    specs = _collect_library_specs()
    try:
        from sessionprepgui.prefs.page_general import _APP_PARAMS
    except ImportError:
        return specs
    specs.extend(_APP_PARAMS)
    return specs


def test_param_help_dataclass_is_frozen_and_backward_compatible():
    h = ParamHelp(summary="Short", what_it_controls="Detailed explanation.")
    assert h.option_effects is None
    assert h.effect_low is None and h.effect_high is None
    assert h.when_to_adjust == () and h.interactions == ()
    assert h.impact_scope == ""
    with pytest.raises(FrozenInstanceError):
        h.summary = "Mutated"  # type: ignore[misc]

    legacy = ParamSpec(key="custom_key", type=int, default=5, label="Custom", description="Legacy desc.")
    assert legacy.group is None and legacy.help is None
    resolved = resolve_param_help(legacy)
    assert resolved.summary == "Legacy desc."
    assert resolved.what_it_controls == "Legacy desc."
    assert resolve_param_group(legacy) == "General"
    assert resolve_impact_scope(legacy) == "phase2"


def test_explicit_param_help_and_group_override_registry():
    custom_help = ParamHelp(
        summary="Custom summary",
        what_it_controls="Custom mechanism",
        impact_scope="restart",
    )
    spec = ParamSpec(
        key="window",
        type=int,
        default=400,
        label="Custom Window",
        group="Custom Card",
        help=custom_help,
        choices=["a"],
        choice_labels={"a": "Alpha"},
    )
    assert resolve_param_help(spec) is custom_help
    assert resolve_param_group(spec) == "Custom Card"
    assert resolve_choice_labels(spec) == {"a": "Alpha"}
    assert resolve_impact_scope(spec) == "restart"
    assert impact_scope_label("restart") == "Requires restart"


def test_all_builtin_params_have_complete_structured_help_and_groups():
    specs = _collect_all_specs()
    # 196 library specs + 11 GUI Global General specs = 207 total
    assert len(_collect_library_specs()) == 196
    if len(specs) > 196:
        assert len(specs) == 207

    seen_keys: set[str] = set()
    for spec in specs:
        assert spec.key not in seen_keys, f"Duplicate ParamSpec key: {spec.key}"
        seen_keys.add(spec.key)

        group = resolve_param_group(spec)
        assert group and group != "General", f"{spec.key} missing semantic group"

        help_info = resolve_param_help(spec)
        assert isinstance(help_info, ParamHelp)
        assert help_info.summary.strip(), f"{spec.key} missing help.summary"
        assert help_info.what_it_controls.strip(), f"{spec.key} missing help.what_it_controls"
        assert help_info.impact_scope in VALID_PARAM_IMPACT_SCOPES, (
            f"{spec.key} invalid impact_scope: {help_info.impact_scope!r}"
        )
        assert impact_scope_label(help_info.impact_scope) == PARAM_IMPACT_LABELS[help_info.impact_scope]

        if spec.choices:
            assert help_info.option_effects is not None, f"{spec.key} choices param missing option_effects"
            assert set(help_info.option_effects.keys()) == set(spec.choices), (
                f"{spec.key} option_effects keys mismatch choices: "
                f"{set(help_info.option_effects.keys())} != {set(spec.choices)}"
            )
            for choice_val, desc in help_info.option_effects.items():
                assert desc.strip(), f"{spec.key}[{choice_val!r}] has empty option_effects text"

            choice_labels = resolve_choice_labels(spec)
            assert set(choice_labels.keys()).issubset(set(spec.choices)), (
                f"{spec.key} choice_labels contains unknown choice"
            )
        else:
            assert help_info.option_effects is None, f"Non-choice param {spec.key} should not set option_effects"


def test_registry_has_no_orphan_keys():
    library_keys = {s.key for s in _collect_library_specs()}
    orphan_help = set(PARAM_HELP_REGISTRY) - library_keys
    orphan_groups = set(PARAM_GROUP_REGISTRY) - library_keys
    assert not orphan_help, f"Orphan PARAM_HELP_REGISTRY keys: {sorted(orphan_help)}"
    assert not orphan_groups, f"Orphan PARAM_GROUP_REGISTRY keys: {sorted(orphan_groups)}"


def test_group_param_specs_orders_protools_and_general_cleanly():
    from sessionpreplib.daw_processors.protools import ProToolsDawProcessor

    pt_groups = [title for title, _ in group_param_specs(ProToolsDawProcessor.config_params())]
    assert pt_groups == [
        "General & Mix Templates",
        "Gain Staging & Bus Calibration",
        "Routing, Cleanup & Colors",
        "Strip Silence",
        "PTSL Connection Settings",
    ]
    pt_counts: dict[str, int] = {
        title: len(items) for title, items in group_param_specs(ProToolsDawProcessor.config_params())
    }
    assert pt_counts == {
        "General & Mix Templates": 4,
        "Gain Staging & Bus Calibration": 3,
        "Routing, Cleanup & Colors": 6,
        "Strip Silence": 8,
        "PTSL Connection Settings": 7,
    }


def test_resolve_param_help_handles_custom_report_as_key():
    custom_det = ParamSpec(
        key="my_custom_detector_report_as",
        type=str,
        default="default",
        choices=["default", "problem", "attention", "info", "skip"],
        label="Report as",
        presentation_only=True,
    )
    help_info = resolve_param_help(custom_det)
    assert help_info.impact_scope == "display"
    assert help_info.option_effects and set(help_info.option_effects) == set(custom_det.choices or [])
    assert resolve_param_group(custom_det) == "Reporting"
    labels: dict[Any, str] = resolve_choice_labels(custom_det)
    assert labels["skip"] == "Ignore (disable)"


def test_gain_staging_and_headroom_params_report_phase3_impact_scope():
    specs_by_key = {spec.key: spec for spec in _collect_library_specs()}
    for key in (
        "fader_headroom_db",
        "fader_post_headroom_enabled",
        "fader_post_max_peak_db",
        "fader_rebalance_mode",
        "fader_outlier_headroom_db",
        "fader_rebalance_outlier_relax",
    ):
        scope = resolve_impact_scope(specs_by_key[key])
        assert scope == "phase3", f"{key} should report phase3 impact scope, got {scope!r}"
        assert impact_scope_label(scope) == "Applies in Phase 3"
    for key in ("default_gain_staging_mode", "bimodal_normalize_default"):
        scope = resolve_impact_scope(specs_by_key[key])
        assert scope == "new_session", f"{key} should report new_session impact scope, got {scope!r}"
        assert impact_scope_label(scope) == "New sessions"


def _collect_gui_extra_specs() -> list[ParamSpec]:
    try:
        from sessionprepgui.prefs.ardour_prefs import _ARDOUR_TEMPLATES_SPEC, _ARDOUR_TRIM_LOCKED_SPEC
        from sessionprepgui.prefs.config_pages import _DAWPROJECT_TEMPLATES_SPEC
        from sessionprepgui.prefs.cubase_prefs import _CUBASE_TEMPLATES_SPEC, _CUBASE_TRIM_LOCKED_SPEC
        from sessionprepgui.prefs.logic_prefs import _LOGIC_TEMPLATES_SPEC, _LOGIC_TRIM_LOCKED_SPEC
        from sessionprepgui.prefs.protools_prefs import (
            _PROTOOLS_TEMPLATES_SPEC,
            _PROTOOLS_TRACK_GAIN_LOCKED_SPEC,
        )
        from sessionprepgui.prefs.reaper_prefs import _REAPER_TEMPLATES_SPEC
        from sessionprepgui.prefs.studiopro_prefs import _STUDIOPRO_TEMPLATES_SPEC
    except ImportError:
        return []
    return [
        _PROTOOLS_TEMPLATES_SPEC,
        _PROTOOLS_TRACK_GAIN_LOCKED_SPEC,
        _DAWPROJECT_TEMPLATES_SPEC,
        _REAPER_TEMPLATES_SPEC,
        _LOGIC_TEMPLATES_SPEC,
        _LOGIC_TRIM_LOCKED_SPEC,
        _STUDIOPRO_TEMPLATES_SPEC,
        _CUBASE_TEMPLATES_SPEC,
        _CUBASE_TRIM_LOCKED_SPEC,
        _ARDOUR_TEMPLATES_SPEC,
        _ARDOUR_TRIM_LOCKED_SPEC,
    ]


_BANNED_HELP_JARGON: tuple[str, ...] = (
    r"\bT_out\b", r"\bT_bulk\b", r"\bISBUS\b", r"\bAUXRECV\b", r"\bVOLPAN\b",
    r"\bPEAKCOL\b", r"\bSOFFS\b", r"\bAABBGGRR\b", r"\bUColorSet\b",
    r"\bvolumeCurve\b", r"fadeIn\.length", r"fadeOut\.length", r"\bplayStart\b",
    r"<Clip>", r"<Clips/>", r"<ITEM>", r"scale-amplitude", r"\bProjectData\b",
    r"\bDAG\b", r"\bSTFT\b", r"\bPearson\b", r"IEC 61260", r"\bdonor\b",
    r"donor-free", r"donorless", r"fail-closed", r"non-finite", r"\bgRPC\b",
    r"\bAudioEvent", r"\bAudioRegion", r"\bAudioBus", r"\bRouteGroup",
    r"\bARGB\b", r"\bRGBA\b", r"#RRGGBB", r"\bBGR\b", r"logical gain unit",
    r"logical unit", r"v1[–-]v11", r"self-cancellation", r"Order-statistic",
    r"\bleaf-only\b", r"\bleaf and bus\b", r"\bNyquist\b", r"hop-based",
    r"continuous float", r"bundled blank seed", r"binary mixer",
    r"version < 7000", r"dc_offset_warn_db", r"repair_low_cut_hz",
    r"repair_auto_dc", r"repair_auto_low_cut", r"corr_windowed",
    r"subsonic_windowed", r"\btarget_peak\b", r"\btarget_rms\b", r"\bmax_gain_db\b",
    r"max\(0\.0", r"\bmin\(", r"\+g\b", r"−g\b", r"before mastering",
    r"Qt interface", r"perceptually uniform", r"\bInputFX\b", r"\bFX01\b",
    r"deduplicated", r"programmatic configs", r"\bsynthesiz",
)


def test_help_texts_avoid_developer_jargon_and_format_internals():
    import re

    compiled = [(pat, re.compile(pat, re.IGNORECASE)) for pat in _BANNED_HELP_JARGON]
    violations: list[str] = []

    for spec in _collect_all_specs() + _collect_gui_extra_specs():
        h = resolve_param_help(spec)
        fields = (
            ("description", spec.description or ""),
            ("summary", h.summary),
            ("what_it_controls", h.what_it_controls),
            ("effect_low", h.effect_low or ""),
            ("effect_high", h.effect_high or ""),
            ("when_to_adjust", " ".join(h.when_to_adjust)),
            ("interactions", " ".join(h.interactions)),
            ("option_effects", " ".join((h.option_effects or {}).values())),
        )
        for field_name, text in fields:
            for pat, rx in compiled:
                if rx.search(text):
                    violations.append(f"{spec.key}.{field_name} matched {pat}")

    for det in default_detectors():
        html = det.html_help()
        for heading in ("<b>Description</b>", "<b>Results</b>", "<b>Interpretation</b>"):
            assert heading in html, f"Detector {det.id} html_help() missing {heading}"
        for pat, rx in compiled:
            if rx.search(html):
                violations.append(f"detector.{det.id}.html_help matched {pat}")

    try:
        from sessionprepgui.prefs.help_dock import _STATIC_PAGE_HELP
    except ImportError:
        _STATIC_PAGE_HELP = {}
    for page, (summary, tips) in _STATIC_PAGE_HELP.items():
        text = summary + " " + " ".join(tips)
        for pat, rx in compiled:
            if rx.search(text):
                violations.append(f"static_page.{page} matched {pat}")

    assert not violations, "Developer jargon found in user-facing help:\n" + "\n".join(violations)
