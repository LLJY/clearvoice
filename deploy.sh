#!/usr/bin/env bash
set -euo pipefail

APP_ID="clearvoice"
APP_NAME="ClearVoice"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
INSTALL_DIR="$HOME/.local/share/$APP_ID"
DESKTOP_DIR="$HOME/.config/autostart"
APPLICATIONS_DIR="$HOME/.local/share/applications"
WIREPLUMBER_CONFIG_DIR="$HOME/.config/wireplumber/wireplumber.conf.d"
WIREPLUMBER_SCRIPT_DIR="$HOME/.local/share/wireplumber/scripts"
PRIVATE_BEAMFORMER="$HOME/.local/lib/clearvoice/spa-0.2/aec/libspa-aec-webrtc.so"
PRIVATE_CLEARVOICE_PLUGIN="$HOME/.local/lib/clearvoice/ladspa/libclearvoice_ladspa.so"

# ── Dependency check ──────────────────────────────────────────────────────────
echo "Checking dependencies..."
ok=true

for cmd in pipewire pw-cli pw-dump wpctl pactl wireplumber; do
    if ! command -v "$cmd" &>/dev/null; then
        echo "  MISSING: $cmd"
        ok=false
    else
        echo "  OK: $cmd"
    fi
done

if command -v wireplumber &>/dev/null; then
    wireplumber_version=$(wireplumber --version)
    wireplumber_version=${wireplumber_version##* }
    IFS=. read -r wp_major wp_minor wp_patch <<<"$wireplumber_version"
    wp_patch=${wp_patch%%-*}
    if ((wp_major == 0 && (wp_minor < 5 || (wp_minor == 5 && wp_patch < 15)))); then
        echo "  MISSING: WirePlumber >= 0.5.15 (found $wireplumber_version)"
        ok=false
    fi
fi

# LADSPA plugin
ladspa_found=false
for dir in /usr/lib/ladspa /usr/lib64/ladspa /usr/local/lib/ladspa "$HOME/.ladspa"; do
    if [ -f "$dir/libdeep_filter_ladspa.so" ]; then
        echo "  OK: DeepFilterNet LADSPA ($dir/libdeep_filter_ladspa.so)"
        ladspa_found=true
        break
    fi
done
if [ "$ladspa_found" = false ]; then
    echo "  MISSING: libdeep_filter_ladspa.so"
    echo "    Install: paru -S libdeep_filter_ladspa-bin"
    ok=false
fi

if [ -f "$PRIVATE_CLEARVOICE_PLUGIN" ]; then
    echo "  OK: optional ClearVoice constant-latency LADSPA ($PRIVATE_CLEARVOICE_PLUGIN)"
    # build-plugin.sh records the commit it built; plugin/ changes since then (new models
    # such as dfn3-ll-npu) are missing from the installed library until it is rebuilt.
    installed_rev="$(sed -n 's/^git=//p' "$PRIVATE_CLEARVOICE_PLUGIN.revision" 2>/dev/null || true)"
    if [[ -z "$installed_rev" ]] || ! git -C "$SCRIPT_DIR" diff --quiet "$installed_rev" HEAD -- plugin 2>/dev/null; then
        echo "  WARNING: the installed ClearVoice LADSPA plugin is older than plugin/; its newer models will fall back to stock"
        echo "    Rebuild it with: $SCRIPT_DIR/build-plugin.sh"
    fi
else
    echo "  WARNING: optional ClearVoice LADSPA plugin missing; stock DeepFilterNet remains the default"
    echo "    Build it with: $SCRIPT_DIR/build-plugin.sh"
fi
if [ -e /dev/accel/accel0 ] && [ ! -f "$HOME/.local/lib/clearvoice/npu/libcv_npu.so" ]; then
    echo "  NOTE: NPU found; build the optional DeepFilterNet3-LL NPU backend with: $SCRIPT_DIR/build-npu.sh"
fi

# Python + PyGObject
if python3 -c "import gi; gi.require_version('Gtk','3.0'); from gi.repository import Gtk" 2>/dev/null; then
    echo "  OK: PyGObject (GTK3)"
else
    echo "  MISSING: PyGObject / python3-gi"
    ok=false
fi

# AppIndicator
if python3 -c "
import gi
try:
    gi.require_version('AyatanaAppIndicator3','0.1')
    from gi.repository import AyatanaAppIndicator3
except:
    gi.require_version('AppIndicator3','0.1')
    from gi.repository import AppIndicator3
" 2>/dev/null; then
    echo "  OK: AppIndicator"
else
    echo "  WARNING: No AppIndicator — will fall back to Gtk.StatusIcon"
fi

if [ "$ok" = false ]; then
    echo ""
    echo "Some dependencies are missing. Fix them and re-run."
    exit 1
fi

# ── Install ───────────────────────────────────────────────────────────────────
echo ""
echo "Installing $APP_NAME..."

mkdir -p "$INSTALL_DIR"
cp "$SCRIPT_DIR/clearvoice.py" "$INSTALL_DIR/clearvoice.py"
# Speaker profiles replace the pre-1.0 speaker-chain.conf/speaker-fir.wav pair.
rm -rf "$INSTALL_DIR/speakers" "$INSTALL_DIR/speaker-chain.conf" "$INSTALL_DIR/speaker-fir.wav"
cp -r "$SCRIPT_DIR/speakers" "$INSTALL_DIR/speakers"
chmod +x "$INSTALL_DIR/clearvoice.py"
mkdir -p "$WIREPLUMBER_CONFIG_DIR" "$WIREPLUMBER_SCRIPT_DIR"
cp "$SCRIPT_DIR/clearvoice-wireplumber.conf" \
    "$WIREPLUMBER_CONFIG_DIR/90-clearvoice-lock.conf"
cp "$SCRIPT_DIR/clearvoice-lock.lua" \
    "$WIREPLUMBER_SCRIPT_DIR/90-clearvoice-lock.lua"

echo "  Installed to $INSTALL_DIR/clearvoice.py"
echo "  Installed WirePlumber base-mic policy"
if [[ ! -f "$PRIVATE_BEAMFORMER" ]]; then
    echo "  WARNING: private beamformer missing; run ./build-beamformer.sh"
fi

# ── Application and autostart entries ────────────────────────────────────────
mkdir -p "$APPLICATIONS_DIR" "$DESKTOP_DIR"
cat > "$APPLICATIONS_DIR/$APP_ID.desktop" <<DESKTOP
[Desktop Entry]
Type=Application
Name=$APP_NAME
Comment=PipeWire noise cancellation, beamforming & AEC tray tool
Exec=python3 $INSTALL_DIR/clearvoice.py
Icon=audio-input-microphone
Terminal=false
Categories=AudioVideo;Audio;
X-GNOME-Autostart-enabled=true
X-KDE-autostart-after=panel
DESKTOP
cp "$APPLICATIONS_DIR/$APP_ID.desktop" "$DESKTOP_DIR/$APP_ID.desktop"

echo "  Application entry: $APPLICATIONS_DIR/$APP_ID.desktop"
echo "  Autostart entry:   $DESKTOP_DIR/$APP_ID.desktop"
echo ""
echo "Done. $APP_NAME will start on next login."
echo "Restart audio policy once after installation:"
echo "  systemctl --user restart wireplumber pipewire-pulse"
echo "To start now:  python3 $INSTALL_DIR/clearvoice.py &"
