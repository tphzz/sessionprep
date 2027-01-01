"""Architectural boundary, import-cycle, function-size ratchet, and mixin-freeze tests."""

from __future__ import annotations

import ast
from collections import defaultdict
from pathlib import Path
import re
import tomllib

REPO_ROOT = Path(__file__).resolve().parents[2]
MAX_FUNCTION_LINES = 80
MAX_INTERNAL_FUNCTION_PARAMS = 9
MAX_TEST_FUNCTION_LINES = 120
FORBIDDEN_LIBRARY_IMPORTS = ("PySide6", "PyQt5", "PyQt6", "shiboken6", "sessionprepgui", "rich")

# Ratchet allowlist for legacy functions exceeding MAX_FUNCTION_LINES (empty: all decomposed).
LEGACY_LONG_FUNCTIONS: dict[tuple[str, str], int] = {}

# Ratchet allowlist for internal helpers exceeding MAX_INTERNAL_FUNCTION_PARAMS (empty: all grouped).
LEGACY_WIDE_INTERNAL_FUNCTIONS: dict[tuple[str, str], int] = {}

# Freeze ratchet on legacy SessionPrepWindow mixins (empty: all mixins retired).
LEGACY_MIXIN_METHOD_LIMITS: dict[tuple[str, str], int] = {}

_RETIRED_DOMAIN_TOKENS = (
    "BimodalNormalizeProcessor",
    "FILE_COLOR_TRANSIENT",
    "FILE_COLOR_SUSTAINED",
    "AudioClassifierDetector",
    "DawTransferController",
    "DawTransferWorker",
    "DawSetupPage",
)
_RETIRED_DOMAIN_PHRASES_CI = ("daw transfer",)
_RETIRED_MEASURED_KEYS = (
    "_measured_window_ms",
    "_measured_stereo_mode",
    "_measured_gate_relative_db",
    "_measured_anchor_spec",
)
_LEGACY_MEASURED_KEY_ALLOWLIST = frozenset({"sessionprepgui/session/io.py"})
_PROCESS_TEST_NAME_RE = re.compile(
    r"(^test_review_|_review_regressions|_review_fixes|_round\d+)"
)


def _production_files() -> list[Path]:
    return sorted(
        [
            *(REPO_ROOT / "sessionpreplib").rglob("*.py"),
            *(REPO_ROOT / "sessionprepgui").rglob("*.py"),
            REPO_ROOT / "sessionprep.py",
            REPO_ROOT / "sessionprep-gui.py",
        ]
    )


def _iter_functions(tree: ast.AST, prefix: str = ""):
    for child in ast.iter_child_nodes(tree):
        if isinstance(child, ast.ClassDef):
            yield from _iter_functions(child, f"{prefix}{child.name}.")
        elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
            length = (child.end_lineno or child.lineno) - child.lineno + 1
            yield f"{prefix}{child.name}", length
            yield from _iter_functions(child, f"{prefix}{child.name}.")


def _extract_dynamic_import_arg(node: ast.Call) -> str | None:
    fn = node.func
    is_import_module = (isinstance(fn, ast.Attribute) and fn.attr == "import_module") or (
        isinstance(fn, ast.Name) and fn.id == "import_module"
    )
    is_dunder_import = isinstance(fn, ast.Name) and fn.id == "__import__"
    if not (is_import_module or is_dunder_import):
        return None
    if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
        return node.args[0].value
    for kw in node.keywords:
        if kw.arg == "name" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
            return kw.value.value
    return None


def _resolve_relative_import(pkg: str, level: int, module: str | None) -> str:
    base = pkg.split(".")
    if level > 1:
        base = base[: -(level - 1)]
    return ".".join(base + ([module] if module else []))


def test_sessionpreplib_has_no_gui_or_cli_imports():
    """sessionpreplib must stay strictly decoupled from Qt, sessionprepgui, and rich."""
    violations: list[str] = []
    for path in sorted((REPO_ROOT / "sessionpreplib").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        rel = path.relative_to(REPO_ROOT).as_posix()
        for node in ast.walk(tree):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            elif isinstance(node, ast.Call):
                dyn = _extract_dynamic_import_arg(node)
                if dyn:
                    names = [dyn]
            for name in names:
                top = name.lstrip(".").split(".", 1)[0]
                if top in FORBIDDEN_LIBRARY_IMPORTS:
                    violations.append(f"{rel}:{getattr(node, 'lineno', 0)} imports {name}")
    assert not violations, "Library boundary violations:\n" + "\n".join(violations)


def test_signal_flow_is_daw_format_agnostic():
    """sessionpreplib/signal_flow must never import DAW format libraries or DAW processors."""
    forbidden = frozenset({"ptxlib", "cprlib", "songlib", "logicxkit", "dawproject"})
    violations: list[str] = []
    for path in sorted((REPO_ROOT / "sessionpreplib" / "signal_flow").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        rel = path.relative_to(REPO_ROOT).as_posix()
        for node in ast.walk(tree):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            elif isinstance(node, ast.Call):
                dyn = _extract_dynamic_import_arg(node)
                if dyn:
                    names = [dyn]
            for name in names:
                if rel == "sessionpreplib/signal_flow/trim_codecs.py" and name == "ptxlib._core.trim_codecs":
                    continue
                top = name.lstrip(".").split(".", 1)[0]
                if top in forbidden or "daw_processors" in name or "sessionpreplib.ptx" in name:
                    violations.append(f"{rel}:{getattr(node, 'lineno', 0)} imports {name}")
    assert not violations, "signal_flow DAW-layering violations:\n" + "\n".join(violations)


def test_sessionpreplib_import_graph_is_acyclic():
    """Internal module imports inside sessionpreplib must form a DAG (no circular imports)."""
    lib_dir = REPO_ROOT / "sessionpreplib"
    mods: dict[str, Path] = {}
    for path in sorted(lib_dir.rglob("*.py")):
        parts = list(path.relative_to(REPO_ROOT).with_suffix("").parts)
        if parts[-1] == "__init__":
            parts = parts[:-1]
        mods[".".join(parts)] = path

    graph: dict[str, set[str]] = defaultdict(set)
    for mod, path in mods.items():
        pkg = mod if path.name == "__init__.py" else mod.rsplit(".", 1)[0]
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name in mods and alias.name != mod:
                        graph[mod].add(alias.name)
            elif isinstance(node, ast.ImportFrom):
                target = _resolve_relative_import(pkg, node.level, node.module) if node.level > 0 else (node.module or "")
                if node.module and target in mods and target != mod:
                    graph[mod].add(target)
                for alias in node.names:
                    sub = f"{target}.{alias.name}" if target else alias.name
                    if sub in mods and sub != mod:
                        graph[mod].add(sub)
            elif isinstance(node, ast.Call):
                dyn = _extract_dynamic_import_arg(node)
                if dyn:
                    target = _resolve_relative_import(pkg, len(dyn) - len(dyn.lstrip(".")), dyn.lstrip(".")) if dyn.startswith(".") else dyn
                    if target in mods and target != mod:
                        graph[mod].add(target)

    index: dict[str, int] = {}
    low: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    cycles: list[list[str]] = []
    counter = 0

    def strongconnect(node: str) -> None:
        nonlocal counter
        index[node] = low[node] = counter
        counter += 1
        stack.append(node)
        on_stack.add(node)
        for neighbor in sorted(graph[node]):
            if neighbor not in index:
                strongconnect(neighbor)
                low[node] = min(low[node], low[neighbor])
            elif neighbor in on_stack:
                low[node] = min(low[node], index[neighbor])
        if low[node] == index[node]:
            component: list[str] = []
            while True:
                member = stack.pop()
                on_stack.remove(member)
                component.append(member)
                if member == node:
                    break
            if len(component) > 1:
                cycles.append(sorted(component))

    for mod in sorted(mods):
        if mod not in index:
            strongconnect(mod)

    assert not cycles, f"Circular imports detected in sessionpreplib: {cycles}"


def test_function_size_ratchet():
    """No production function/method may exceed 80 lines (ratchet on legacy exceptions)."""
    violations: list[str] = []
    seen_long: set[tuple[str, str]] = set()
    for path in _production_files():
        rel = path.relative_to(REPO_ROOT).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for qname, length in _iter_functions(tree):
            key = (rel, qname)
            if length > MAX_FUNCTION_LINES:
                seen_long.add(key)
                limit = LEGACY_LONG_FUNCTIONS.get(key)
                if limit is None:
                    violations.append(
                        f"{rel}::{qname} is {length} lines (exceeds {MAX_FUNCTION_LINES}-line ceiling)"
                    )
                elif length > limit:
                    violations.append(
                        f"{rel}::{qname} grew to {length} lines (ratchet ceiling is {limit})"
                    )
    stale = sorted(set(LEGACY_LONG_FUNCTIONS) - seen_long)
    assert not violations, "Function size limit violations:\n" + "\n".join(violations)
    assert not stale, (
        "Remove refactored functions from LEGACY_LONG_FUNCTIONS:\n"
        + "\n".join(f"  {p}::{q}" for p, q in stale)
    )


def test_legacy_gui_mixins_do_not_grow():
    """Legacy SessionPrepWindow mixins are frozen and must shrink to deletion."""
    violations: list[str] = []
    for (rel, cls_name), limit in LEGACY_MIXIN_METHOD_LIMITS.items():
        path = REPO_ROOT / rel
        if not path.exists():
            violations.append(f"Deleted mixin {rel}::{cls_name} should be removed from LEGACY_MIXIN_METHOD_LIMITS")
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        cls_node = next(
            (n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls_name),
            None,
        )
        assert cls_node is not None, f"Class {cls_name} not found in {rel}"
        methods = [n for n in cls_node.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
        if len(methods) > limit:
            violations.append(
                f"{rel}::{cls_name} grew to {len(methods)} methods (frozen ceiling is {limit})"
            )
    assert not violations, "Mixin freeze violations:\n" + "\n".join(violations)


def test_mainwindow_has_no_mixins():
    """SessionPrepWindow must compose controllers instead of inheriting *Mixin classes."""
    path = REPO_ROOT / "sessionprepgui" / "mainwindow.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    cls_node = next(
        (n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "SessionPrepWindow"),
        None,
    )
    assert cls_node is not None, "SessionPrepWindow class not found"
    base_names = [
        b.id if isinstance(b, ast.Name) else ast.unparse(b)
        for b in cls_node.bases
    ]
    mixin_bases = [name for name in base_names if "Mixin" in name]
    assert not mixin_bases, f"SessionPrepWindow must not inherit mixins: {mixin_bases}"
    assert base_names == ["QMainWindow"], f"Unexpected SessionPrepWindow bases: {base_names}"


def test_no_temp_shims_remain():
    """No temporary Phase 05 shims may remain in sessionprepgui."""
    hits: list[str] = []
    for path in sorted((REPO_ROOT / "sessionprepgui").rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), 1):
            if "TEMP_SHIM" in line:
                hits.append(f"{path.relative_to(REPO_ROOT).as_posix()}:{lineno}")
    assert not hits, "Temporary shims must be removed:\n" + "\n".join(hits)


def test_qthread_workers_do_not_shadow_finished():
    """QThread subclasses must never shadow Qt's built-in QThread.finished signal."""
    violations: list[str] = []
    for path in sorted((REPO_ROOT / "sessionprepgui").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        rel = path.relative_to(REPO_ROOT).as_posix()
        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef):
                continue
            bases = [ast.unparse(b) for b in node.bases]
            if not any("QThread" in b for b in bases):
                continue
            for stmt in node.body:
                if isinstance(stmt, ast.Assign):
                    for target in stmt.targets:
                        if isinstance(target, ast.Name) and target.id == "finished":
                            violations.append(f"{rel}::{node.name} shadows QThread.finished")
    assert not violations, "QThread.finished shadowing violations:\n" + "\n".join(violations)


def test_ptx_layer_boundaries():
    """Enforce layering across sessionpreplib.ptx adapter modules (core PTX layers are verified in ptxlib)."""
    ptx_dir = REPO_ROOT / "sessionpreplib" / "ptx"
    layer_rank: dict[str, int] = {
        "signal_flow": 2,
        "signal_flow_analysis": 2,
        "__init__": 5,
    }
    actual_mods = {
        ".".join(p.relative_to(ptx_dir).with_suffix("").parts)
        for p in ptx_dir.rglob("*.py")
    }
    unclassified = sorted(actual_mods - set(layer_rank))
    assert not unclassified, f"Unclassified ptx modules (add to layer_rank): {unclassified}"

    def _ptx_target_mod(full_name: str) -> str | None:
        if full_name == "sessionpreplib.ptx":
            return "__init__"
        if full_name.startswith("sessionpreplib.ptx."):
            return full_name.split(".")[2]
        return None

    violations: list[str] = []
    for path in sorted(ptx_dir.rglob("*.py")):
        mod_name = ".".join(path.relative_to(ptx_dir).with_suffix("").parts)
        pkg = "sessionpreplib.ptx" if mod_name == "__init__" else f"sessionpreplib.ptx.{mod_name}".rsplit(".", 1)[0]
        src_rank = layer_rank[mod_name]
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            targets: list[str] = []
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if (t := _ptx_target_mod(alias.name)) is not None:
                        targets.append(t)
            elif isinstance(node, ast.ImportFrom):
                resolved = _resolve_relative_import(pkg, node.level, node.module) if node.level > 0 else (node.module or "")
                if (t := _ptx_target_mod(resolved)) is not None:
                    if t == "__init__" and node.level > 0 and node.module is None:
                        targets.extend(a.name if a.name in layer_rank else "__init__" for a in node.names)
                    else:
                        targets.append(t)
                        if t == "__init__":
                            for alias in node.names:
                                if alias.name in layer_rank:
                                    targets.append(alias.name)
            elif isinstance(node, ast.Call):
                dyn = _extract_dynamic_import_arg(node)
                if dyn:
                    resolved = (
                        _resolve_relative_import(pkg, len(dyn) - len(dyn.lstrip(".")), dyn.lstrip("."))
                        if dyn.startswith(".")
                        else dyn
                    )
                    if (t := _ptx_target_mod(resolved)) is not None:
                        targets.append(t)
            for target in targets:
                if target in layer_rank and layer_rank[target] > src_rank:
                    violations.append(
                        f"{mod_name}.py (L{src_rank}) -> .{target} (L{layer_rank[target]}) at line {getattr(node, 'lineno', 0)}"
                    )
    assert not violations, "PTX layer boundary violations:\n" + "\n".join(violations)


def _iter_function_nodes(tree: ast.AST, prefix: str = ""):
    for child in ast.iter_child_nodes(tree):
        if isinstance(child, ast.ClassDef):
            yield from _iter_function_nodes(child, f"{prefix}{child.name}.")
        elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield f"{prefix}{child.name}", child
            yield from _iter_function_nodes(child, f"{prefix}{child.name}.")


def test_internal_function_parameter_limit():
    """Internal production helpers (_*, non-dunder) must stay <= MAX_INTERNAL_FUNCTION_PARAMS."""
    violations: list[str] = []
    seen_wide: set[tuple[str, str]] = set()
    for path in _production_files():
        rel = path.relative_to(REPO_ROOT).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for qname, node in _iter_function_nodes(tree):
            name = node.name
            if not name.startswith("_") or (name.startswith("__") and name.endswith("__")):
                continue
            args = [a.arg for a in node.args.posonlyargs + node.args.args + node.args.kwonlyargs]
            if args and args[0] in ("self", "cls"):
                args = args[1:]
            if len(args) > MAX_INTERNAL_FUNCTION_PARAMS:
                key = (rel, qname)
                seen_wide.add(key)
                limit = LEGACY_WIDE_INTERNAL_FUNCTIONS.get(key)
                if limit is None:
                    violations.append(
                        f"{rel}::{qname} takes {len(args)} params (exceeds {MAX_INTERNAL_FUNCTION_PARAMS}-param ceiling)"
                    )
                elif len(args) > limit:
                    violations.append(
                        f"{rel}::{qname} grew to {len(args)} params (ratchet ceiling is {limit})"
                    )
    stale = sorted(set(LEGACY_WIDE_INTERNAL_FUNCTIONS) - seen_wide)
    assert not violations, "Internal parameter plumbing violations:\n" + "\n".join(violations)
    assert not stale, "Remove refactored helpers from LEGACY_WIDE_INTERNAL_FUNCTIONS:\n" + "\n".join(
        f"  {p}::{q}" for p, q in stale
    )


def test_mypy_covers_entire_codebase():
    """[tool.mypy] files must cover entire package roots rather than an opt-in file allowlist."""
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    mypy_files = pyproject.get("tool", {}).get("mypy", {}).get("files", [])
    expected_roots = {"sessionpreplib", "sessionprepgui", "sessionprep.py"}
    assert expected_roots <= set(mypy_files), f"Missing package roots in [tool.mypy].files: {mypy_files}"
    per_file_entries = [f for f in mypy_files if "/" in f or "\\" in f]
    assert not per_file_entries, f"Use package roots instead of explicit per-file mypy allowlists: {per_file_entries}"


def test_no_retired_domain_names():
    """Prevent reintroduction of retired bimodal/classifier identifiers and _measured_* magic dict keys."""
    retired_module = REPO_ROOT / "sessionpreplib" / "processors" / "bimodal_normalize.py"
    assert not retired_module.exists(), "Retired module bimodal_normalize.py must not exist (use peak_capped_rms.py)"
    violations: list[str] = []
    for path in _production_files():
        rel = path.relative_to(REPO_ROOT).as_posix()
        text = path.read_text(encoding="utf-8")
        text_lower = text.lower()
        for token in _RETIRED_DOMAIN_TOKENS:
            if token in text:
                violations.append(f"{rel} references retired symbol {token!r}")
        for phrase in _RETIRED_DOMAIN_PHRASES_CI:
            if phrase in text_lower:
                violations.append(f"{rel} references retired phrase {phrase!r}")
        if rel not in _LEGACY_MEASURED_KEY_ALLOWLIST:
            for key in _RETIRED_MEASURED_KEYS:
                if key in text:
                    violations.append(f"{rel} references retired magic dict key {key!r} (use RmsMeasurementKey)")
    assert not violations, "Retired domain naming violations:\n" + "\n".join(violations)


def test_unit_test_hygiene():
    """Unit test functions must stay <= MAX_TEST_FUNCTION_LINES and use behavior-based names."""
    violations: list[str] = []
    for path in sorted((REPO_ROOT / "tests" / "unit").rglob("test_*.py")):
        rel = path.relative_to(REPO_ROOT).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) or not node.name.startswith("test_"):
                continue
            length = (node.end_lineno or node.lineno) - node.lineno + 1
            if length > MAX_TEST_FUNCTION_LINES:
                violations.append(f"{rel}::{node.name} is {length} lines (exceeds {MAX_TEST_FUNCTION_LINES}-line cap)")
            if _PROCESS_TEST_NAME_RE.search(node.name):
                violations.append(f"{rel}::{node.name} uses a process/review-round name instead of behavior")
    assert not violations, "Unit test hygiene violations:\n" + "\n".join(violations)
