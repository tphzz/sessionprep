#!/usr/bin/env python3
"""Generate offline high-DPI PNG diagrams from Mermaid (.mmd) sources using mmdc."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path


def resolve_mmdc(explicit: str | None) -> list[str]:
    """Locate a local @mermaid-js/mermaid-cli executable without network access."""
    if explicit:
        return [explicit]

    for candidate in ("mmdc", "mmdc.cmd", "mmdc.ps1"):
        found = shutil.which(candidate)
        if found:
            if found.lower().endswith(".ps1"):
                pwsh = shutil.which("pwsh") or shutil.which("powershell")
                if pwsh:
                    return [pwsh, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", found]
            return [found]

    npx = shutil.which("npx") or shutil.which("npx.cmd")
    if npx:
        return [npx, "--no-install", "mmdc"]

    msg = (
        "Could not find 'mmdc' (@mermaid-js/mermaid-cli) on PATH.\n"
        "Install it locally with: npm install -g @mermaid-js/mermaid-cli"
    )
    raise FileNotFoundError(msg)


def render_diagram(
    mmdc_cmd: list[str],
    source: Path,
    output: Path,
    config_file: Path | None,
    background: str,
    scale: int,
) -> None:
    """Render a single .mmd file to high-DPI .png offline."""
    cmd = [
        *mmdc_cmd,
        "-i",
        str(source),
        "-o",
        str(output),
        "-b",
        background,
        "-s",
        str(scale),
        "--quiet",
    ]
    if config_file and config_file.is_file():
        cmd.extend(["-c", str(config_file)])

    subprocess.run(cmd, check=True)


def _build_parser(default_dir: Path) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dir",
        type=Path,
        default=default_dir,
        help="Directory containing .mmd files (default: docs/diagrams)",
    )
    parser.add_argument("--mmdc", default=None, help="Explicit path to mmdc executable")
    parser.add_argument(
        "--background",
        default="#0d1117",
        help="PNG background color matching GitHub dark canvas (default: #0d1117)",
    )
    parser.add_argument(
        "--scale",
        type=int,
        default=2,
        help="Pixel scale factor for crisp Retina/HiDPI rendering (default: 2)",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify that every .mmd file already has a non-empty .png companion without rendering",
    )
    return parser


def _check_outputs(diagrams_dir: Path, sources: list[Path]) -> int:
    missing = [
        src.with_suffix(".png")
        for src in sources
        if not src.with_suffix(".png").is_file() or src.with_suffix(".png").stat().st_size == 0
    ]
    if missing:
        for path in missing:
            print(f"Missing or empty PNG: {path}", file=sys.stderr)
        return 1
    print(f"Verified {len(sources)} PNG diagram(s) in {diagrams_dir}.")
    return 0


def main() -> int:
    repo_root = Path(__file__).resolve().parents[1]
    args = _build_parser(repo_root / "docs" / "diagrams").parse_args()

    diagrams_dir: Path = args.dir.resolve()
    if not diagrams_dir.is_dir():
        print(f"Error: diagrams directory not found: {diagrams_dir}", file=sys.stderr)
        return 1

    sources = sorted(diagrams_dir.glob("*.mmd"))
    if not sources:
        print(f"Error: no .mmd files found in {diagrams_dir}", file=sys.stderr)
        return 1

    if args.check:
        return _check_outputs(diagrams_dir, sources)

    try:
        mmdc_cmd = resolve_mmdc(args.mmdc)
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    config_file = diagrams_dir / "mermaid-config.json"
    for src in sources:
        dst = src.with_suffix(".png")
        print(f"Rendering {src.name} -> {dst.name} ...")
        render_diagram(mmdc_cmd, src, dst, config_file, args.background, args.scale)

    print(f"Generated {len(sources)} PNG diagram(s) in {diagrams_dir}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
