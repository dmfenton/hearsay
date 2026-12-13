#!/bin/bash
# Build Hearsay.app: the small signed helper that holds Full Disk Access, shows the setup
# window, and answers "Ask my texts" from Siri and Shortcuts.
#
#   helper/build.sh                     ad-hoc signed, for trying it on your own Mac
#   HEARSAY_SIGN_IDENTITY="Developer ID Application: … (TEAMID)" \
#   HEARSAY_NOTARY_PROFILE=<notarytool keychain profile> helper/build.sh
#                                       signed, notarized and stapled, for a release
#
# Writes dist/Hearsay.app and dist/Hearsay.zip.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(dirname "$here")"
dist="$root/dist"
target="arm64-apple-macos14.0"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
app="$work/Hearsay.app"
sources=("$here"/Sources/*.swift)

mkdir -p "$app/Contents/MacOS" "$app/Contents/Resources" "$dist"
cp "$here/Info.plist" "$app/Contents/Info.plist"
version="$(sed -n 's/^version = "\(.*\)"/\1/p' "$root/pyproject.toml")"
plutil -replace CFBundleShortVersionString -string "$version" "$app/Contents/Info.plist"
plutil -replace CFBundleVersion -string "$(git -C "$root" rev-list --count HEAD 2>/dev/null || echo 1)" \
  "$app/Contents/Info.plist"
iconutil -c icns "$here/AppIcon.iconset" -o "$app/Contents/Resources/AppIcon.icns"

# Siri and Shortcuts find App Intents only through Metadata.appintents, which Xcode writes after
# compiling. This builds with swiftc alone, so it does the same two steps itself: the compile
# gathers the intents' constant values (needs a whole-module build), then Xcode's metadata
# processor writes the bundle's metadata from them.
protocols='["AppIntent","EntityQuery","AppEntity","TransientEntity","AppEnum","AppShortcutProviding","AppShortcutsProvider","AnyResolverProviding","AppIntentsPackage","DynamicOptionsProvider"]'
printf '%s\n' "$protocols" >"$work/const-protocols.json"
xcrun swiftc -O -wmo -swift-version 5 -parse-as-library -target "$target" \
  -module-name Hearsay \
  -emit-const-values-path "$work/Hearsay.swiftconstvalues" \
  -Xfrontend -const-gather-protocols-file -Xfrontend "$work/const-protocols.json" \
  -framework Contacts -framework AppIntents -framework SwiftUI -lsqlite3 \
  "${sources[@]}" -o "$app/Contents/MacOS/Hearsay"

toolchain="$(dirname "$(dirname "$(dirname "$(xcrun --find swiftc)")")")"
printf '%s\n' "${sources[@]}" >"$work/sources.txt"
printf '%s\n' "$work/Hearsay.swiftconstvalues" >"$work/const-values.txt"
: >"$work/metadata-files.txt"
: >"$work/static-metadata-files.txt"
xcrun appintentsmetadataprocessor \
  --toolchain-dir "$toolchain" --module-name Hearsay \
  --sdk-root "$(xcrun --sdk macosx --show-sdk-path)" \
  --xcode-version "$(xcodebuild -version | awk '/Build version/ { print $3 }')" \
  --platform-family macOS --deployment-target 14.0 \
  --output "$app/Contents/Resources" --target-triple "$target" \
  --dependency-file "$work/intents.d" --stringsdata-file "$work/intents.stringsdata" \
  --source-file-list "$work/sources.txt" --metadata-file-list "$work/metadata-files.txt" \
  --static-metadata-file-list "$work/static-metadata-files.txt" \
  --swift-const-vals-list "$work/const-values.txt" \
  --deployment-aware-processing --no-app-shortcuts-localization --force >/dev/null
test -d "$app/Contents/Resources/Metadata.appintents"

identity="${HEARSAY_SIGN_IDENTITY:--}"
flags=(--force --options runtime --generate-entitlement-der)
if [[ "$identity" != "-" ]]; then flags+=(--timestamp); fi
keychain=()
if [[ -n "${HEARSAY_SIGN_KEYCHAIN:-}" ]]; then keychain=(--keychain "$HEARSAY_SIGN_KEYCHAIN"); fi
codesign "${flags[@]}" --entitlements "$here/Hearsay.entitlements" ${keychain[@]+"${keychain[@]}"} \
  --sign "$identity" "$app"
codesign --verify --deep --strict "$app"

if [[ -n "${HEARSAY_NOTARY_PROFILE:-}" || -n "${HEARSAY_NOTARY_KEY:-}" ]]; then
  ditto -c -k --keepParent "$app" "$work/submit.zip"
  if [[ -n "${HEARSAY_NOTARY_PROFILE:-}" ]]; then
    credentials=(--keychain-profile "$HEARSAY_NOTARY_PROFILE")
  else
    credentials=(--key "$HEARSAY_NOTARY_KEY" --key-id "$HEARSAY_NOTARY_KEY_ID" --issuer "$HEARSAY_NOTARY_ISSUER")
  fi
  xcrun notarytool submit "$work/submit.zip" "${credentials[@]}" --wait
  xcrun stapler staple "$app"
  spctl --assess --type execute --verbose=2 "$app"
fi

rm -rf "$dist/Hearsay.app" "$dist/Hearsay.zip"
ditto "$app" "$dist/Hearsay.app"
ditto -c -k --keepParent "$dist/Hearsay.app" "$dist/Hearsay.zip"
printf 'Built %s (%s)\n' "$dist/Hearsay.app" "$( [[ "$identity" == "-" ]] && echo ad-hoc || echo "$identity")"
