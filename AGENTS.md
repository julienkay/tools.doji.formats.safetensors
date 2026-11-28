# AGENTS.md

`tools.doji.formats.safetensors`: Reads safetensors model files (the format of Hugging Face): header, tensor table, and tensor data, with Burst jobs that convert the tensors to float32.

Unity 6000.6 for development; `tools.doji.formats.safetensors/package.json` sets the minimum supported version.

## Layout

From the companion project, the repository root is `../..`.

- `tools.doji.formats.safetensors/`: the UPM package.
  - `Runtime/`: assembly `Doji.Safetensors`, namespace `Doji.Safetensors`. Players compile it, so editor code goes in `Editor/`.
  - `Tests/Editor/`: EditMode tests, grouped like the package folders.
  - `Samples~/`: samples users import from the Package Manager.
- `projects/Safetensors/`: the companion project. It references the package with a local `file:` path. Open, test, and build from here.
- `docs/`: user documentation (DocFX). Maintainer notes go in `internal-docs/`.
