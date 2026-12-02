#!/usr/bin/env bash
set -euo pipefail

# Run after building the release binary on macOS.
root="$(cd "$(dirname "$0")/../.." && pwd)"
binary="$root/apps/desktop/target/release/latent0-desktop"
output="${1:-$root/apps/desktop/target/package}"
version="$(sed -n 's/^version = "\([^"]*\)"$/\1/p' "$root/apps/desktop/Cargo.toml")"
app="$output/Latent0.app"
iconset="$output/Latent0.iconset"

mkdir -p "$app/Contents/MacOS" "$app/Contents/Resources" "$iconset"
install -m 755 "$binary" "$app/Contents/MacOS/latent0-desktop"
cat > "$app/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "https://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleIdentifier</key><string>com.latent0.desktop</string>
    <key>CFBundleName</key><string>Latent0</string>
    <key>CFBundleDisplayName</key><string>Latent0</string>
    <key>CFBundleExecutable</key><string>latent0-desktop</string>
    <key>CFBundlePackageType</key><string>APPL</string>
    <key>CFBundleIconFile</key><string>Latent0.icns</string>
    <key>CFBundleVersion</key><string>$version</string>
    <key>CFBundleShortVersionString</key><string>$version</string>
    <key>NSHighResolutionCapable</key><true/>
</dict>
</plist>
PLIST

for size in 16 32 128 256 512; do
    sips -z "$size" "$size" "$root/brand/icons/app/latent0-app-violet.png" \
        --out "$iconset/icon_${size}x${size}.png" >/dev/null
    retina=$((size * 2))
    sips -z "$retina" "$retina" "$root/brand/icons/app/latent0-app-violet.png" \
        --out "$iconset/icon_${size}x${size}@2x.png" >/dev/null
done
iconutil -c icns "$iconset" -o "$app/Contents/Resources/Latent0.icns"
codesign --force --sign - "$app"
ditto -c -k --keepParent "$app" "$output/Latent0-macOS-$(uname -m).zip"
