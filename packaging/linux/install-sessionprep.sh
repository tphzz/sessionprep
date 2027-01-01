#!/usr/bin/env bash
# install-sessionprep.sh — Install SessionPrep from the tar.gz bundle
#
# Usage:
#   ./install-sessionprep.sh [--help]
#   ./install-sessionprep.sh [PREFIX]              # default: ~/.local
#   sudo ./install-sessionprep.sh /usr/local       # system-wide
#   ./install-sessionprep.sh --uninstall [PREFIX]
#   sudo ./install-sessionprep.sh --uninstall /usr/local
#
# PREFIX and --uninstall may appear in any order.

set -euo pipefail

# ---------------------------------------------------------------------------
# Constants — filenames and the placeholder in the bundled .desktop template
# ---------------------------------------------------------------------------

readonly DIST_DIR="sessionprep-gui.dist"
readonly LEGACY_CLI_CMD="sessionprep"
readonly GUI_CMD="sessionprep-gui"
readonly ICON_FILE="sessionprep.png"
readonly DESKTOP_FILE="sessionprep.desktop"
readonly DESKTOP_EXEC_PLACEHOLDER="Exec=/usr/local/bin/sessionprep-gui"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

usage() {
    grep '^#' "$0" | sed 's/^# \{0,1\}//'
    exit 0
}

die() {
    echo "Error: $*" >&2
    exit 1
}

# Detect the bundled GUI executable inside sessionprep-gui.dist (x64 or arm64).
resolve_gui_bin() {
    local matches=()
    local candidate
    for candidate in "$SCRIPT_DIR/$DIST_DIR"/sessionprep-gui-linux-*; do
        if [ -f "$candidate" ]; then
            matches+=("$(basename "$candidate")")
        fi
    done
    if [ "${#matches[@]}" -ne 1 ]; then
        die "Expected exactly one sessionprep-gui-linux-* binary in $SCRIPT_DIR/$DIST_DIR (found ${#matches[@]})."
    fi
    GUI_BIN="${matches[0]}"
}

# Remove an older tarball's CLI symlink only when it points inside $LIB_DIR/
# (never delete a user-installed Python CLI binary at $BIN_DIR/sessionprep).
remove_legacy_cli_symlink() {
    local legacy_link="$BIN_DIR/$LEGACY_CLI_CMD"
    if [ -L "$legacy_link" ]; then
        local target
        target="$(readlink "$legacy_link" 2>/dev/null || true)"
        case "$target" in
            "$LIB_DIR"/*)
                rm -f "$legacy_link"
                return 0
                ;;
        esac
    fi
    return 1
}

# Check that all source files are present next to this script.
validate_sources() {
    local missing=0
    for f in "$DIST_DIR" "$ICON_FILE" "$DESKTOP_FILE"; do
        if [ ! -e "$SCRIPT_DIR/$f" ]; then
            echo "  Missing source file: $SCRIPT_DIR/$f" >&2
            missing=1
        fi
    done
    [ "$missing" -eq 0 ] || die "Source files missing. Run this script from inside the extracted archive."
    resolve_gui_bin
}

# Verify we can write to the target prefix (fail before touching anything).
check_write_access() {
    if [ -d "$INSTALL_DIR" ] && [ ! -w "$INSTALL_DIR" ]; then
        die "No write permission for '$INSTALL_DIR'. Try: sudo $0 $INSTALL_DIR"
    fi
}

# Warn if BIN_DIR is not on PATH (applies to any prefix, not just ~/.local).
check_path() {
    case ":${PATH}:" in
        *":$BIN_DIR:"*) ;;
        *) echo "Note: $BIN_DIR is not in your PATH."
           echo "      Add to your shell profile:  export PATH=\"$BIN_DIR:\$PATH\""
           ;;
    esac
}

# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

UNINSTALL=0
INSTALL_DIR=""

for arg in "$@"; do
    case "$arg" in
        --help|-h)    usage ;;
        --uninstall)  UNINSTALL=1 ;;
        -*)           die "Unknown option: $arg" ;;
        *)            [ -z "$INSTALL_DIR" ] || die "Unexpected argument: $arg"
                      INSTALL_DIR="$arg" ;;
    esac
done

INSTALL_DIR="${INSTALL_DIR:-$HOME/.local}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

BIN_DIR="$INSTALL_DIR/bin"
LIB_DIR="$INSTALL_DIR/lib/sessionprep"
PIXMAPS_DIR="$INSTALL_DIR/share/pixmaps"
APPS_DIR="$INSTALL_DIR/share/applications"

# ---------------------------------------------------------------------------
# Install
# ---------------------------------------------------------------------------

do_install() {
    validate_sources
    check_write_access

    echo "Installing SessionPrep to $INSTALL_DIR ..."

    mkdir -p "$BIN_DIR" "$APPS_DIR" "$PIXMAPS_DIR" "$LIB_DIR"

    # Copy distribution folders contents into a flat directory
    rm -rf "$LIB_DIR"/*
    cp -R "$SCRIPT_DIR/$DIST_DIR"/* "$LIB_DIR/"

    # Symlink GUI executable into PATH and remove any legacy tarball CLI symlink
    remove_legacy_cli_symlink || true
    ln -sf "$LIB_DIR/$GUI_BIN" "$BIN_DIR/$GUI_CMD"

    install -m 644 "$SCRIPT_DIR/$ICON_FILE" "$PIXMAPS_DIR/$ICON_FILE"

    # Write .desktop atomically: generate into a temp file, then move into place.
    local tmp_desktop
    tmp_desktop="$(mktemp "$APPS_DIR/.sessionprep.desktop.XXXXXX")"
    sed "s|$DESKTOP_EXEC_PLACEHOLDER|Exec=$BIN_DIR/$GUI_CMD|g" \
        "$SCRIPT_DIR/$DESKTOP_FILE" > "$tmp_desktop"
    chmod 644 "$tmp_desktop"
    mv "$tmp_desktop" "$APPS_DIR/$DESKTOP_FILE"

    # Notify the desktop environment if the tool is available.
    if command -v update-desktop-database >/dev/null 2>&1; then
        update-desktop-database "$APPS_DIR" 2>/dev/null || true
    fi

    echo ""
    echo "Done."
    echo "  GUI: $BIN_DIR/$GUI_CMD"
    echo ""
    check_path
}

# ---------------------------------------------------------------------------
# Uninstall
# ---------------------------------------------------------------------------

do_uninstall() {
    check_write_access

    echo "Uninstalling SessionPrep from $INSTALL_DIR ..."

    local found
    found=0
    if remove_legacy_cli_symlink; then
        echo "  Removed: $BIN_DIR/$LEGACY_CLI_CMD"
        found=1
    fi
    for f in \
        "$BIN_DIR/$GUI_CMD" \
        "$PIXMAPS_DIR/$ICON_FILE" \
        "$APPS_DIR/$DESKTOP_FILE"
    do
        if [ -f "$f" ] || [ -L "$f" ]; then
            rm -f "$f"
            echo "  Removed: $f"
            found=1
        fi
    done

    if [ -d "$LIB_DIR" ]; then
        rm -rf "$LIB_DIR"
        echo "  Removed: $LIB_DIR"
        found=1
    fi

    if [ "$found" -eq 0 ]; then
        echo "  Nothing found to remove in $INSTALL_DIR."
    else
        if command -v update-desktop-database >/dev/null 2>&1; then
            update-desktop-database "$APPS_DIR" 2>/dev/null || true
        fi
        echo ""
        echo "Done."
    fi
}

# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if [ "$UNINSTALL" -eq 1 ]; then
    do_uninstall
else
    do_install
fi
