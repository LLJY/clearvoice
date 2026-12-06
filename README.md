# ClearVoice

A Linux tray app that gives every application a clean microphone. ClearVoice adds a
PipeWire virtual mic that runs DeepFilterNet noise cancellation, two-mic beamforming and
echo cancellation, and switches your default mic to it.

**DeepFilterNet3 runs on the AMD XDNA2 NPU.** On Ryzen AI 300 laptops, ClearVoice can run
the whole DeepFilterNet3-LL network on the NPU, one dispatch per 10 ms hop. Noise
cancellation then uses about 1 % of a CPU core instead of 15 %, at the same quality.

## Features

- **Noise cancellation** with a choice of models (below), an attenuation limit and the
  DeepFilterNet thresholds.
- **Beamforming** for laptops and webcams with two mics: you set the distance between
  them in the tray.
- **Echo cancellation** against whatever plays on your speakers.
- **Studio Voice**: a voice EQ, a de-esser and a limiter after the noise filter.
- **Speaker enhancement** on laptops with a speaker profile (see
  [speakers/](speakers/README.md)). The shipped profile ports Framework's Dolby tuning for
  the Laptop 13.
- Follows your hardware: mics and outputs that come and go, headphones on the jack, and
  Bluetooth headsets (with those, only noise cancellation runs).
- Event-driven and idle at 0 % CPU while no application records.

## Noise models

| Model | Runs on | Needs |
|---|---|---|
| Stock DeepFilterNet | CPU | the `deep_filter` LADSPA plugin (default) |
| DeepFilterNet3-LL (constant latency) | CPU, fp32 | `./build-plugin.sh` |
| DeepFilterNet3-LL int8 | CPU, int8 | `./build-plugin.sh` |
| DeepFilterNet3-LL NPU (Ryzen AI) | AMD XDNA2 NPU | `./build-plugin.sh` and `./build-npu.sh` |
| FastEnhancer B / S / M | CPU | `./build-plugin.sh` |

If a model cannot start, ClearVoice says why and falls back to stock DeepFilterNet.

## DeepFilterNet3 on the XDNA2 NPU

The NPU backend targets XDNA2 (`aie2p`), the NPU in Ryzen AI 300 processors. Nine AIE
cores run the encoders, GRUs and decoders in a single dispatch per hop:
int8 GRU matrix-vector products with fp32 gates, and bf16 convolutions. The STFT, the mask,
the deep filter and the synthesis stay on the CPU. Measured on a Ryzen AI 9 HX 370
against the int8 CPU model:

| | NPU | int8 on CPU |
|---|---|---|
| CPU used by the live filter chain | 1.07 % | 15.13 % |
| Hop time p99 (`cv-bench --cadence`) | 1.62 ms | 3.67 ms |
| Output SNR against fp32 DeepFilterNet3-LL | 45.82 dB | 45.69 dB |

Build it once, without root:

```bash
./build-npu.sh
```

It needs the in-kernel `amdxdna` driver (`/dev/accel/accel0`), the XRT 2.25 headers
(Arch: `xrt`), `cmake`, `ninja`, `git`, `g++`, `boost`, `uv` and `python-yaml`. The script
builds a private XRT and amdxdna shim, compiles the design with
[IRON / MLIR-AIE](https://github.com/Xilinx/mlir-aie), and installs it under
`~/.local/lib/clearvoice/npu`. Then pick **DeepFilterNet3-LL NPU (Ryzen AI)** under
Noise Model in the tray.

## Install

### Arch Linux

Each [release](https://github.com/LLJY/clearvoice/releases/latest) has prebuilt packages
of ClearVoice, the private beamformer and the constant-latency plugin, built for
PipeWire 1.6.x:

| Package | CPU |
|---|---|
| `clearvoice-<version>-x86_64.pkg.tar.zst` | any x86-64 |
| `clearvoice-<version>-x86_64-znver5.pkg.tar.zst` | Zen 5: Ryzen AI 300, Ryzen AI Max, Ryzen 9000 |

They do not include the NPU backend: run `./build-npu.sh` from a checkout for that.

```bash
paru -S libdeep_filter_ladspa-bin    # stock DeepFilterNet LADSPA, from the AUR
sudo pacman -U ./clearvoice-*-x86_64.pkg.tar.zst   # downloaded from the release
systemctl --user restart wireplumber pipewire-pulse   # load the ClearVoice policy once
```

To build the package yourself, optimized for the CPU your `makepkg.conf` names:

```bash
git clone https://github.com/LLJY/clearvoice && cd clearvoice/packaging/aur/clearvoice
makepkg -si
```

`packaging/aur/clearvoice-git` builds the latest `master` instead. ClearVoice starts at
your next login, or run `clearvoice`.

### From source

Requirements: PipeWire 1.6, WirePlumber 0.5.15 or newer, Python 3.11 or newer with
PyGObject, GTK 3, libayatana-appindicator, Calf, webrtc-audio-processing 0.3, onnxruntime,
and the [DeepFilterNet](https://github.com/Rikorose/DeepFilterNet) LADSPA plugin
(`libdeep_filter_ladspa.so`). The build scripts also need `git`, `meson`, `ninja`, `cargo`,
`curl` and `uv`.

```bash
./build-beamformer.sh   # private legacy-WebRTC beamformer for your PipeWire 1.6.x
./build-plugin.sh       # optional: DFN3-LL and FastEnhancer models
./build-npu.sh          # optional: the XDNA2 NPU backend
./deploy.sh             # installs the app, its WirePlumber policy and autostart entry
systemctl --user restart wireplumber pipewire-pulse
python3 ~/.local/share/clearvoice/clearvoice.py &
```

Builds go to `~/.local/lib/clearvoice/` and take precedence over a packaged install.

## Setup

- **Beamforming** needs a mic that delivers two channels (left and right). Under
  *Beamforming → Mic Spacing*, pick your laptop or choose *Custom…* and enter the
  centre-to-centre distance between the two mics in millimetres. Laptop mics are usually
  two pinholes either side of the webcam.
- **Echo cancellation** and **speaker enhancement** run on speakers only. Headphones skip
  them.
- Settings live in `~/.config/clearvoice/config.json`; the log is
  `~/.config/clearvoice/clearvoice.log`.

## Development

```bash
python3 -m pytest -q test_clearvoice.py                       # app
(cd plugin && cargo test --lib)                               # LADSPA plugin
(cd plugin && cargo run --release --bin cv-bench -- dfn3-ll-npu --cadence)   # hop timing
```

New noise backends implement `DfnNetwork` (see `plugin/src/backend/dfn_stream.rs`). New
speakers need a profile in `speakers/` (see [speakers/README.md](speakers/README.md)).

## License

GPL-3.0-or-later. See [LICENSE](LICENSE).
