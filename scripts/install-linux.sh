#!/usr/bin/env bash
set -euo pipefail

# Installs seatbox (native seatbox_wl daemon + Python venv + desktop launcher).
# Usage:
#   ./scripts/install-linux.sh [--dry-run] [--prefix DIR] [--voice] [--with-dev] [--hyprland-bind] [--verify-sums FILE]

DRY_RUN=0
INSTALL_VOICE=0
INSTALL_DEV=0
HYPRLAND_BIND=0
VERIFY_SUMS=""
PREFIX="${XDG_DATA_HOME:-$HOME/.local/share}/seatbox"
BIN_DIR="${HOME}/.local/bin"
APP_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    --voice) INSTALL_VOICE=1; shift ;;
    --with-dev) INSTALL_DEV=1; shift ;;
    --hyprland-bind) HYPRLAND_BIND=1; shift ;;
    --verify-sums)
      if [[ $# -lt 2 || -z "$2" ]]; then
        echo "--verify-sums requires a checksum file path" >&2
        exit 2
      fi
      VERIFY_SUMS="$2"; shift 2
      ;;
    --prefix)
      if [[ $# -lt 2 || -z "$2" ]]; then
        echo "--prefix requires a directory argument" >&2
        exit 2
      fi
      PREFIX="$2"; shift 2
      ;;
    -h|--help)
      sed -n '3,6p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *) echo "Unknown flag: $1" >&2; exit 2 ;;
  esac
done

run() {
  if [[ "$DRY_RUN" -eq 1 ]]; then
    printf '[dry-run]'
    local arg
    for arg in "$@"; do
      printf ' %q' "$arg"
    done
    printf '\n'
  else
    "$@"
  fi
}

verify_checksum_manifest() {
  local manifest="$1"
  if [[ -L "$manifest" || ! -f "$manifest" ]]; then
    echo "Checksum manifest not found or is a symlink: $manifest" >&2
    exit 1
  fi
  local manifest_dir count=0
  manifest_dir="$(cd "$(dirname "$manifest")" && pwd)"
  while IFS= read -r line || [[ -n "$line" ]]; do
    [[ -z "$line" || "$line" == \#* ]] && continue
    if [[ ! "$line" =~ ^[0-9a-fA-F]{64}[[:space:]][[:space:]*](.+)$ ]]; then
      echo "Invalid SHA256SUMS line: $line" >&2
      exit 1
    fi
    local rel="${BASH_REMATCH[1]}"
    if [[ "$rel" == /* || "$rel" =~ (^|/)\.\.(/|$) ]]; then
      echo "Unsafe path in SHA256SUMS manifest: $rel" >&2
      exit 1
    fi
    local walk="$manifest_dir"
    local seg=""
    local -a segs=()
    IFS='/' read -r -a segs <<< "$rel"
    for seg in "${segs[@]}"; do
      [[ -z "$seg" || "$seg" == "." ]] && continue
      walk="${walk}/${seg}"
      if [[ -L "$walk" ]]; then
        echo "Unsafe symlink path in SHA256SUMS manifest: $rel" >&2
        exit 1
      fi
    done
    count=$((count + 1))
  done < "$manifest"
  if [[ "$count" -eq 0 ]]; then
    echo "Checksum manifest is empty: $manifest" >&2
    exit 1
  fi
  echo "Verifying $count SHA-256 entries in $manifest..."
  if [[ "$DRY_RUN" -eq 1 ]]; then
    printf '[dry-run] (cd %q && sha256sum -c --strict %q)\n' "$manifest_dir" "$(basename "$manifest")"
  else
    command -v sha256sum >/dev/null 2>&1 || { echo "sha256sum not found" >&2; exit 1; }
    (cd "$manifest_dir" && sha256sum -c --strict "$(basename "$manifest")")
  fi
}

if [[ -n "$VERIFY_SUMS" ]]; then
  verify_checksum_manifest "$VERIFY_SUMS"
fi

echo "Checking build/runtime tools..."
missing=()
for tool in gcc make pkg-config python3 wayland-scanner; do
  command -v "$tool" >/dev/null 2>&1 || missing+=("$tool")
done
if [[ "${#missing[@]}" -gt 0 ]]; then
  echo "Missing required tools: ${missing[*]}" >&2
  echo "Debian/Ubuntu: sudo apt-get install gcc make pkg-config libwayland-dev wayland-protocols libwayland-bin libxkbcommon-dev libturbojpeg0-dev libcairo2-dev python3-venv" >&2
  echo "Arch:          sudo pacman -S gcc make pkgconf wayland wayland-protocols libxkbcommon libjpeg-turbo cairo python" >&2
  exit 1
fi

opt_missing=()
for tool in sway wl-copy wl-paste secret-tool ffmpeg tesseract; do
  command -v "$tool" >/dev/null 2>&1 || opt_missing+=("$tool")
done
if ! pkg-config --exists cairo 2>/dev/null; then
  opt_missing+=("libcairo2-dev (for seatbox_overlay)")
fi
if [[ "${#opt_missing[@]}" -gt 0 ]]; then
  echo "Optional tools not found (features degrade cleanly): ${opt_missing[*]}"
fi

echo "Building native/seatbox_wl (and seatbox_overlay when cairo is installed)..."
run make -C "$REPO_ROOT/native" -j4 all

echo "Setting up Python venv at $PREFIX/venv..."
run mkdir -p "$PREFIX" "$BIN_DIR" "$APP_DIR"
run python3 -m venv --system-site-packages "$PREFIX/venv"

extras="all"
if [[ "$INSTALL_VOICE" -eq 1 ]]; then
  extras="all,voice"
fi
run "$PREFIX/venv/bin/pip" install --upgrade pip
run "$PREFIX/venv/bin/pip" install -e "${REPO_ROOT}[${extras}]"
if [[ "$INSTALL_DEV" -eq 1 ]]; then
  run "$PREFIX/venv/bin/pip" install pytest pytest-asyncio ruff
fi

if [[ "$DRY_RUN" -eq 1 ]]; then
  printf '[dry-run] ln -sf %q %q\n' "$REPO_ROOT/native/seatbox_wl" "$BIN_DIR/seatbox_wl"
  printf '[dry-run] ln -sf %q %q (if built)\n' "$REPO_ROOT/native/seatbox_overlay" "$BIN_DIR/seatbox_overlay"
  printf '[dry-run] ln -sf %q %q\n' "$PREFIX/venv/bin/seatbox" "$BIN_DIR/seatbox"
  printf '[dry-run] write %q\n' "$APP_DIR/seatbox.desktop"
else
  ln -sf "$REPO_ROOT/native/seatbox_wl" "$BIN_DIR/seatbox_wl"
  if [[ -x "$REPO_ROOT/native/seatbox_overlay" ]]; then
    ln -sf "$REPO_ROOT/native/seatbox_overlay" "$BIN_DIR/seatbox_overlay"
  fi
  ln -sf "$PREFIX/venv/bin/seatbox" "$BIN_DIR/seatbox"
  cat > "$APP_DIR/seatbox.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=Seatbox
Comment=Wayland desktop automation and live control bar
Exec="$BIN_DIR/seatbox" desktop
Terminal=false
Categories=Utility;Development;
EOF
fi

if [[ "$HYPRLAND_BIND" -eq 1 ]]; then
  run "$PREFIX/venv/bin/seatbox" install-hypr-binds --apply
fi

echo "Running readiness check..."
if [[ "$DRY_RUN" -eq 0 ]]; then
  "$BIN_DIR/seatbox" doctor --json || true
else
  echo "[dry-run] $BIN_DIR/seatbox doctor --json"
fi
echo "Done. Make sure $BIN_DIR is on PATH."
