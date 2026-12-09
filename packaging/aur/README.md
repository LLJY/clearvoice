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
- the ClearVoice LADSPA plugin, optimized for the CPU in `makepkg.conf`: the native
  WebRTC beamformer and the constant-latency DFN3-LL and FastEnhancer models
  (`/usr/lib/clearvoice/ladspa/`)
- the WirePlumber base-mic lock policy (`/usr/share/wireplumber/`)
- application and autostart entries (`/usr/share/applications/`, `/etc/xdg/autostart/`)

The build needs network access: it clones DeepFilterNet at a pinned commit,
downloads the FastEnhancer models (SHA-256 verified) and the Python
wheels used to export the DFN3-LL models. Expect several minutes.

The XDNA2 NPU backend (`dfn3-ll-npu`) is not packaged: its build compiles a private XRT
and the IRON / MLIR-AIE toolchain. Run `./build-npu.sh` from a checkout; the packaged app
picks it up from `~/.local/lib/clearvoice/npu`.

## Coexisting with a development install

A plugin built by `./build-plugin.sh` under `~/.local/lib/clearvoice/` takes
precedence over the packaged one. A previous
`./deploy.sh` install also autostarts from `~/.config/autostart/clearvoice.desktop`;
remove that file (and `~/.local/share/applications/clearvoice.desktop`) to use
the package's entries.
