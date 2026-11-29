# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](http://keepachangelog.com/en/1.0.0/)
and this project adheres to [Semantic Versioning](http://semver.org/spec/v2.0.0.html).

## [0.1.0] - Unreleased

### Added

- `SafetensorsFile.Open` reads the header of a `.safetensors` file: the `__metadata__` strings and the tensor table (`SafetensorsTensorInfo`: name, data type, shape, position of the data). It checks the header as the safetensors library of Hugging Face does: the data of the tensors fills the rest of the file without gaps, and the shape of each tensor fits its bytes. The header is parsed without a JSON library.
- `SafetensorsFile.ReadTensor` reads the bytes of a tensor with `AsyncReadManager`, straight into native memory. The tensor data stays in the file until you read it.
- `SafetensorsFile.ReadTensorAsFloat32` reads a F32, F16 or BF16 tensor as float32. `SafetensorsConvert.Schedule` converts F16 and BF16 data with a Burst job over all cores.
- `ReadTensorAsFloat32(tensor, destination, transpose: true)` writes a 2-D tensor of shape [rows, columns] as [columns, rows], for example a linear weight for `x @ Wᵀ`. `SafetensorsConvert.ScheduleTransposed` converts and transposes with a Burst job.
