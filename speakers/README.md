# Speaker profiles

A speaker profile is a PipeWire filter chain tuned for one model of speakers. ClearVoice
runs it between applications and the speakers it was tuned for. The tray shows **Speaker
Enhancement** only while a profile matches the speakers in use. Headphones and Bluetooth
headsets always bypass it.

ClearVoice loads profiles from two places, in this order:

1. `~/.config/clearvoice/speakers/<id>/` for your own profiles. A profile here replaces a
   shipped profile with the same `<id>`.
2. The `speakers/` directory installed with ClearVoice, which holds this directory's
   profiles.

| Profile | Speakers |
|---|---|
| `framework-13-pro` | Framework Laptop 13 Pro and Laptop 13 (AMD Ryzen AI 300): Framework's Dolby speaker correction with the Music profile's voicing and +3 dB boost. Optional Virtual Bass (Dolby ships it disabled on this laptop) |

## Layout

```
speakers/<id>/
├── profile.toml   what the profile is for, and its tray options
├── chain.conf     the PipeWire filter chain (a `pipewire -c` config)
└── …              files chain.conf names by relative path (impulse responses)
```

## profile.toml

```toml
name = "Framework Laptop 13 Pro"            # shown in the tray
match = ["HDA:10ec0285,f111000f"]           # alsa.components prefixes of the speakers' sink

[[option]]                                  # one tray checkbox per [[option]]
id = "virtual-bass"                         # [a-z0-9-]; names the blocks in chain.conf
label = "Virtual Bass"
default = false                             # state until the user toggles it
```

To find your sink's `alsa.components`, run:

```bash
pactl -f json list sinks | jq -r '.[] | [.name, .properties["alsa.components"]] | @tsv'
```

On HDA laptops the value is `HDA:<codec vendor+device>,<board subsystem>,<revision>`. Match on
the first two parts: the board subsystem identifies the laptop model, and so its speakers.

## chain.conf

Start from `framework-13-pro/chain.conf`, keep its `capture.props` and `playback.props`
blocks, and replace `filter.graph`. ClearVoice relies on these rules:

- The sink that applications play into is named `clearvoice_speakers`, and the playback
  stream's `node.name` starts with `clearvoice_`.
- There is exactly one `target.object = "…"` line. ClearVoice fills in the speakers' sink
  when it starts the chain.
- A relative `filename = "…"` resolves inside the profile directory.
- An option keeps the lines between `# option <id>: begin` and `# option <id>: end` while it
  is checked, and removes them when it is unchecked. Each marker sits on its own line, and a
  block may repeat (for example once in `nodes` and once in `links`). Every block needs a
  declared `[[option]]`, and every option needs at least one block.

ClearVoice skips an invalid profile and logs the reason to
`~/.config/clearvoice/clearvoice.log`. To try a chain on its own, set its `target.object` to
your sink and run `pipewire -c chain.conf`.
