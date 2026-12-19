#!/usr/bin/env bash
# Build macos/build/Glimmer.app: a native window for the Glimmer playground.
# Needs only the Command Line Tools (swiftc), not Xcode. Run: ./glimmer mac
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd -P)"
ROOT="$(cd "$HERE/.." && pwd -P)"
VERSION="$(sed -n 's/^__version__ = "\(.*\)"/\1/p' "$ROOT/src/glimmer/__init__.py")"
BUILD="$HERE/build"
APP="$BUILD/Glimmer.app"

command -v swiftc >/dev/null || { echo "swiftc not found. Install the Command Line Tools:  xcode-select --install" >&2; exit 1; }

echo "Building Glimmer.app $VERSION…"
rm -rf "$APP" "$BUILD/AppIcon.iconset"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources" "$BUILD/AppIcon.iconset"
swiftc -O -parse-as-library -target "$(uname -m)-apple-macos14.0" \
  -o "$APP/Contents/MacOS/Glimmer" "$HERE/GlimmerApp.swift"

# App icon, drawn by the app binary itself (no image tools needed).
for s in 16 32 128 256 512; do
  "$APP/Contents/MacOS/Glimmer" --render-icon "$BUILD/AppIcon.iconset/icon_${s}x${s}.png" "$s"
  "$APP/Contents/MacOS/Glimmer" --render-icon "$BUILD/AppIcon.iconset/icon_${s}x${s}@2x.png" "$((s * 2))"
done
iconutil -c icns "$BUILD/AppIcon.iconset" -o "$APP/Contents/Resources/AppIcon.icns"

PLIST="$APP/Contents/Info.plist"
cat > "$PLIST" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key><string>Glimmer</string>
  <key>CFBundleDisplayName</key><string>Glimmer</string>
  <key>CFBundleIdentifier</key><string>local.glimmer.playground</string>
  <key>CFBundleExecutable</key><string>Glimmer</string>
  <key>CFBundleIconFile</key><string>AppIcon</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>$VERSION</string>
  <key>CFBundleVersion</key><string>$VERSION</string>
  <key>LSMinimumSystemVersion</key><string>14.0</string>
  <key>LSApplicationCategoryType</key><string>public.app-category.developer-tools</string>
  <key>NSHighResolutionCapable</key><true/>
  <key>NSPrincipalClass</key><string>NSApplication</string>
  <key>NSHumanReadableCopyright</key><string>Runs Muse Glimmer 1.5 locally. Model by Meta (Apache-2.0).</string>
  <key>NSAppTransportSecurity</key><dict><key>NSAllowsLocalNetworking</key><true/></dict>
  <key>GlimmerRepo</key><string></string>
</dict>
</plist>
PLIST
plutil -replace GlimmerRepo -string "$ROOT" "$PLIST"     # the folder the app starts the server from
plutil -lint "$PLIST" >/dev/null

xattr -cr "$APP"                                           # codesign refuses bundles with extended attributes
codesign --force --sign - "$APP"                          # ad-hoc signature (built locally, so no Gatekeeper prompt)
echo "Built $APP"
echo "Open it with:  open \"$APP\"   (or drag it to /Applications; it remembers this folder)"
