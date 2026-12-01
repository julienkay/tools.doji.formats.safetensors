# Safetensors Format

Reads safetensors model files, the format of Hugging Face, in Unity: header, tensor table and tensor data. Burst jobs convert F32, F16 and BF16 tensors to float32 or float16.

[OpenUPM](https://openupm.com/packages/tools.doji.formats.safetensors/) · [Documentation](https://docs.doji-tech.com/tools.doji.formats.safetensors/) · [Changelog](tools.doji.formats.safetensors/CHANGELOG.md) · [More packages](https://www.doji-tech.com/)

## Installation

<details>
<summary>Install from OpenUPM</summary>

1. In **Edit > Project Settings > Package Manager**, add a scoped registry:
   - Name: `OpenUPM`
   - URL: `https://package.openupm.com`
   - Scope: `tools.doji`
2. In **Window > Package Manager**, open **My Registries** and install **Safetensors Format**.

Or, with the [OpenUPM CLI](https://openupm.com/docs/getting-started-cli.html): `openupm add tools.doji.formats.safetensors`

</details>

## Usage

```csharp
using Doji.Safetensors;
using Unity.Collections;

SafetensorsFile file = SafetensorsFile.Open("diffusion_pytorch_model.safetensors");
var tensor = file.GetTensor("decoder.conv_in.weight");   // Dtype, Shape, ByteCount, ElementCount

using var data = new NativeArray<byte>((int)tensor.ElementCount * 4, Allocator.Persistent);
file.ReadTensor(tensor, SafetensorsOutput.Float32, transpose: false, data);
```

`Open` reads only the header. Each `ReadTensor` reads one tensor from the file straight into native memory.

[Diffusers](https://github.com/julienkay/tools.doji.diffusers) loads single-file checkpoints with this package.

## Development

Open `projects/Safetensors` in Unity to work on the package and run its EditMode tests.

## Acknowledgements

- [safetensors](https://github.com/huggingface/safetensors) by Hugging Face, which defines the format.

---

<sub>Made by [Doji Technologies](https://www.doji-tech.com/)</sub>
