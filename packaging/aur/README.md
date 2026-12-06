# Arch / AUR packages

| Package | Builds |
|---|---|
| `clearvoice/` | the tagged release (`v$pkgver` source tarball from GitHub) |
| `clearvoice-git/` | the latest `master` |

Both install ClearVoice system-wide with an XDG autostart entry, so it starts at every
graphical login. They conflict with each other.

## Install

The stock DeepFilterNet LADSPA plugin comes from the AUR, so install it first, then build
one of the packages:

```bash
paru -S libdeep_filter_ladspa-bin    # or yay / makepkg
cd packaging/aur/clearvoice          # or clearvoice-git
makepkg -si
systemctl --user restart wireplumber pipewire-pulse   # load the ClearVoice policy once
```

To publish to the AUR, copy a package directory's `PKGBUILD`, `clearvoice.install` and
`.SRCINFO` into its AUR git repo. After editing a PKGBUILD, regenerate `.SRCINFO` with
`makepkg --printsrcinfo > .SRCINFO`.

## Releasing

1. Bump `pkgver` in `clearvoice/PKGBUILD`, push the `v<pkgver>` tag, and pin the tarball
   with `updpkgsums`.
2. Build the prebuilt packages: `./release-packages.sh OUTDIR` builds `clearvoice/PKGBUILD`
   twice with this system's `makepkg.conf`, once for any x86-64 CPU and once for Zen 5
   (`-znver5` suffix), and writes `SHA256SUMS`.
3. Attach them to the release: `gh release upload v<pkgver> OUTDIR/*`.

## What they build

- the tray app and its speaker profiles (`/usr/bin/clearvoice`, `/usr/share/clearvoice/`)
- the private legacy-WebRTC beamformer for the installed PipeWire 1.6.x series
  (`/usr/lib/clearvoice/spa-0.2/`)
- the ClearVoice constant-latency LADSPA plugin with its DFN3-LL and FastEnhancer
  models (`/usr/lib/clearvoice/ladspa/`), optimized for the CPU in `makepkg.conf`
- the WirePlumber base-mic lock policy (`/usr/share/wireplumber/`)
- application and autostart entries (`/usr/share/applications/`, `/etc/xdg/autostart/`)

The build needs network access: it clones PipeWire and DeepFilterNet at pinned
commits, downloads the FastEnhancer models (SHA-256 verified) and the Python
wheels used to export the DFN3-LL models. Expect several minutes.

The XDNA2 NPU backend (`dfn3-ll-npu`) is not packaged: its build compiles a private XRT
and the IRON / MLIR-AIE toolchain. Run `./build-npu.sh` from a checkout; the packaged app
picks it up from `~/.local/lib/clearvoice/npu`.

Rebuild the package after PipeWire moves to a new major.minor series; the
beamformer is pinned per series.

## Coexisting with a development install

Plugins built by `./build-beamformer.sh` and `./build-plugin.sh` under
`~/.local/lib/clearvoice/` take precedence over the packaged ones. A previous
`./deploy.sh` install also autostarts from `~/.config/autostart/clearvoice.desktop`;
remove that file (and `~/.local/share/applications/clearvoice.desktop`) to use
the package's entries.
