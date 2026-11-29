# Safetensors

Reads safetensors model files (the format of Hugging Face): header, tensor table, and tensor data, with Burst jobs that convert the tensors to float32.

## Installation

Add the package via UPM using:

`tools.doji.formats.safetensors`

## Usage

```csharp
using Doji.Safetensors;
using Unity.Collections;

var file = SafetensorsFile.Open(path);
var tensor = file.GetTensor("decoder.conv_in.weight");   // Dtype, Shape, ByteCount, ElementCount
using var data = new NativeArray<byte>((int)tensor.ElementCount * 4, Allocator.Persistent);
file.ReadTensor(tensor, SafetensorsOutput.Float32, false, data);  // F32, F16 and BF16, as float32 or float16
```

Only the header is read when the file opens. Each read reads one tensor from the disk into native memory.
