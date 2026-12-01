# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](http://keepachangelog.com/en/1.0.0/)
and this project adheres to [Semantic Versioning](http://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-12-01

### Added

- `SafetensorsFile.Open` reads the header of a `.safetensors` file: the `__metadata__` strings and the tensor table (`SafetensorsTensorInfo`: name, data type, shape, position of the data). It checks the header as the safetensors library of Hugging Face does: the data of the tensors fills the rest of the file without gaps, and the shape of each tensor fits its bytes. The header is parsed without a JSON library.
- `SafetensorsFile.ReadTensor` reads the bytes of a tensor with `AsyncReadManager`, straight into native memory. The tensor data stays in the file until you read it.
- `SafetensorsFile.ReadTensor(tensor, output, transpose, destination)` reads a F32, F16 or BF16 tensor as float32 or float16 (`SafetensorsOutput`). Transposed, a tensor of shape [rows, ...] becomes [columns, rows], with columns the product of the other dimensions, for example a linear weight or a 1x1 convolution for `x @ Wᵀ`. `SafetensorsConvert.Schedule` converts with a Burst job over all cores. Float16 output rounds F32 and BF16 values to the nearest float16; values beyond ±65504 become infinity.
