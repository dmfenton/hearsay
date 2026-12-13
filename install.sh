#!/bin/bash
# Hearsay installer:  curl -fsSL https://raw.githubusercontent.com/dmfenton/hearsay/main/install.sh | bash
#
# 1. Checks this Mac (Apple silicon, macOS 14+).
# 2. Installs Hearsay.app (signed and notarized) into Applications.
# 3. Installs the `hearsay` command with uv (installs uv first if you don't have it).
# 4. Runs `hearsay setup`: model download, Full Disk Access, and connecting your AI apps.
set -euo pipefail

repo="dmfenton/hearsay"
bold=$'\033[1m'; dim=$'\033[2m'; green=$'\033[32m'; red=$'\033[31m'; reset=$'\033[0m'
say() { printf '  %s✓%s %s\n' "$green" "$reset" "$1"; }
fail() { printf '  %s✗%s %s\n' "$red" "$reset" "$1" >&2; exit 1; }

printf '\n%sHearsay%s  %sask your texts; they never leave your Mac%s\n\n' "$bold" "$reset" "$dim" "$reset"

[[ "$(uname -s)" == "Darwin" && "$(uname -m)" == "arm64" ]] || fail "Hearsay needs a Mac with Apple silicon."
major="$(sw_vers -productVersion | cut -d. -f1)"
(( major >= 14 )) || fail "Hearsay needs macOS 14 Sonoma or later."

tag="${HEARSAY_VERSION:-}"
if [[ -z "$tag" ]]; then
  tag="$(curl -fsSL "https://api.github.com/repos/$repo/releases/latest" | sed -n 's/.*"tag_name": *"\([^"]*\)".*/\1/p')"
fi
[[ -n "$tag" ]] || fail "Couldn't find the latest release."
say "Release $tag"

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
curl -fsSL -o "$work/Hearsay.zip" "https://github.com/$repo/releases/download/$tag/Hearsay.zip"
ditto -x -k "$work/Hearsay.zip" "$work"
# Refuse anything that isn't the notarized app signed by the project's Developer ID.
codesign --verify --deep --strict "$work/Hearsay.app" 2>/dev/null || fail "Hearsay.app's signature is invalid."
spctl --assess --type execute "$work/Hearsay.app" 2>/dev/null || fail "Hearsay.app isn't notarized by Apple."
team="$(codesign -dv "$work/Hearsay.app" 2>&1 | sed -n 's/^TeamIdentifier=//p')"
[[ "$team" == "PG5D259899" ]] || fail "Hearsay.app is signed by an unexpected team ($team)."

destination="/Applications"
[[ -w "$destination" ]] || destination="$HOME/Applications"
mkdir -p "$destination"
osascript -e 'tell application "Hearsay" to quit' >/dev/null 2>&1 || true
rm -rf "$destination/Hearsay.app"
ditto "$work/Hearsay.app" "$destination/Hearsay.app"
say "Hearsay.app → $destination"

if ! command -v uv >/dev/null 2>&1; then
  printf '  %s↓ Installing uv (Python tool manager, from astral.sh)%s\n' "$dim" "$reset"
  curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null
  export PATH="$HOME/.local/bin:$PATH"
fi
uv tool install --quiet --force --python 3.12 "git+https://github.com/$repo@$tag"
say "hearsay command → $(command -v hearsay || echo "$HOME/.local/bin/hearsay")"

exec "$HOME/.local/bin/hearsay" setup </dev/tty
