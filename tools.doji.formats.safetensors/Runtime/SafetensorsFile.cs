using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using Unity.Collections;
using Unity.Collections.LowLevel.Unsafe;
using Unity.IO.LowLevel.Unsafe;

namespace Doji.Safetensors {

    /// <summary>
    /// The data types of the safetensors format.
    /// </summary>
    public enum SafetensorsDtype {
        /// <summary>A data type that this package does not know. Its bytes can still be read.</summary>
        Unknown,
        BOOL, U8, I8, F8_E5M2, F8_E4M3, F8_E8M0, I16, U16, F16, BF16, I32, U32, F32, F64, I64, U64,
    }

    /// <summary>
    /// A tensor of a safetensors file: its name, data type, shape, and where its data is.
    /// </summary>
    public sealed class SafetensorsTensorInfo {

        public string Name { get; }

        public SafetensorsDtype Dtype { get; }

        /// <summary>The data type as the header names it, for example <c>"BF16"</c>.</summary>
        public string DtypeName { get; }

        /// <summary>The shape, outermost dimension first, as in torch.</summary>
        public long[] Shape { get; }

        /// <summary>The position of the data in the file.</summary>
        public long Offset { get; }

        public long ByteCount { get; }

        public long ElementCount { get; }

        internal SafetensorsTensorInfo(string name, string dtypeName, long[] shape, long offset, long byteCount) {
            Name = name;
            DtypeName = dtypeName;
            Dtype = Enum.TryParse(dtypeName, out SafetensorsDtype dtype) && dtype != SafetensorsDtype.Unknown ? dtype : SafetensorsDtype.Unknown;
            Shape = shape;
            Offset = offset;
            ByteCount = byteCount;
            ElementCount = shape.Aggregate(1L, (a, b) => checked(a * b));
        }

        public override string ToString() => $"{Name} {DtypeName} [{string.Join(", ", Shape)}]";
    }

    /// <summary>
    /// A safetensors file (the format of Hugging Face): the header is read when the file is opened, and the data of
    /// each tensor when you ask for it, straight into native memory.
    /// </summary>
    /// <remarks>
    /// The file is not kept open: each read opens it again, so a <see cref="SafetensorsFile"/> needs no disposal.
    /// Shards of a model (<c>model-00001-of-00002.safetensors</c>) are separate files.
    /// </remarks>
    public sealed class SafetensorsFile {

        /// <summary>The largest header that is read, as in the safetensors library of Hugging Face.</summary>
        public const long MaxHeaderSize = 100_000_000;

        // AsyncReadManager reads at most this many bytes per command.
        private const long MaxRead = 1 << 30;

        private readonly Dictionary<string, SafetensorsTensorInfo> _tensorsByName = new();
        private readonly List<SafetensorsTensorInfo> _tensors = new();
        private readonly Dictionary<string, string> _metadata = new();

        public string Path { get; }

        /// <summary>The position of the first byte of tensor data in the file.</summary>
        public long DataOffset { get; }

        /// <summary>The <c>__metadata__</c> of the header: free-form strings, for example <c>"format": "pt"</c>.</summary>
        public IReadOnlyDictionary<string, string> Metadata => _metadata;

        /// <summary>The tensors, in the order of their data in the file.</summary>
        public IReadOnlyList<SafetensorsTensorInfo> Tensors => _tensors;

        private SafetensorsFile(string path) {
            Path = path;
            using var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read, 1 << 16);
            var lengthBytes = new byte[8];
            if (stream.Length < 8 || stream.Read(lengthBytes, 0, 8) != 8) {
                throw new InvalidDataException($"{path} is too short for a safetensors file.");
            }
            ulong headerLength = BitConverter.ToUInt64(lengthBytes, 0);
            if (headerLength > MaxHeaderSize) {
                throw new InvalidDataException($"The header of {path} has {headerLength} bytes, more than {MaxHeaderSize}.");
            }
            if (8 + (long)headerLength > stream.Length) {
                throw new InvalidDataException($"The header of {path} ends after the end of the file.");
            }
            var header = new byte[headerLength];
            for (int read = 0; read < header.Length;) {
                int n = stream.Read(header, read, header.Length - read);
                if (n == 0) {
                    throw new EndOfStreamException();
                }
                read += n;
            }
            DataOffset = 8 + (long)headerLength;

            object root;
            try {
                root = Json.Parse(new UTF8Encoding(false, true).GetString(header));
            } catch (Exception e) when (e is FormatException or DecoderFallbackException) {
                throw new InvalidDataException($"The header of {path} is not valid JSON: {e.Message}", e);
            }
            if (root is not Dictionary<string, object> entries) {
                throw new InvalidDataException($"The header of {path} is not a JSON object.");
            }
            var infos = new List<(SafetensorsTensorInfo info, long begin, long end)>();
            foreach (var (name, value) in entries) {
                if (name == "__metadata__") {
                    if (value is Dictionary<string, object> metadata) {
                        foreach (var (key, text) in metadata) {
                            _metadata[key] = text as string ?? throw new InvalidDataException($"__metadata__.{key} of {path} is not a string.");
                        }
                    }
                    continue;
                }
                if (value is not Dictionary<string, object> tensor
                    || !tensor.TryGetValue("dtype", out object dtype) || dtype is not string dtypeName
                    || !tensor.TryGetValue("shape", out object shapeValue) || shapeValue is not List<object> shapeList
                    || !tensor.TryGetValue("data_offsets", out object offsetsValue) || offsetsValue is not List<object> { Count: 2 } offsets) {
                    throw new InvalidDataException($"Tensor {name} of {path} has no dtype, shape, or data_offsets.");
                }
                long[] shape = shapeList.Select(d => Integer(d, path, name)).ToArray();
                long begin = Integer(offsets[0], path, name), end = Integer(offsets[1], path, name);
                if (end < begin) {
                    throw new InvalidDataException($"Tensor {name} of {path} ends before it begins.");
                }
                var info = new SafetensorsTensorInfo(name, dtypeName, shape, DataOffset + begin, end - begin);
                long size = ElementSize(info.Dtype);
                if (size > 0 && info.ElementCount * size != info.ByteCount) {
                    throw new InvalidDataException($"Tensor {info} of {path} has {info.ByteCount} bytes, not {info.ElementCount * size}.");
                }
                infos.Add((info, begin, end));
            }
            // The data of the tensors fills the rest of the file, without gaps or overlaps.
            long position = 0;
            foreach (var (info, begin, end) in infos.OrderBy(t => t.begin).ThenBy(t => t.end)) {
                if (begin != position) {
                    throw new InvalidDataException($"The data of tensor {info.Name} of {path} begins at {begin}, not at {position}.");
                }
                position = end;
                _tensorsByName.Add(info.Name, info);
                _tensors.Add(info);
            }
            if (DataOffset + position != stream.Length) {
                throw new InvalidDataException($"The data of the tensors of {path} ends at {DataOffset + position}, but the file has {stream.Length} bytes.");
            }
        }

        /// <summary>
        /// Opens the safetensors file at <paramref name="path"/> and reads its header.
        /// </summary>
        public static SafetensorsFile Open(string path) => new SafetensorsFile(path);

        /// <summary>The size of one element of <paramref name="dtype"/> in bytes, 0 for <see cref="SafetensorsDtype.Unknown"/>.</summary>
        public static int ElementSize(SafetensorsDtype dtype) => dtype switch {
            SafetensorsDtype.BOOL or SafetensorsDtype.U8 or SafetensorsDtype.I8 or SafetensorsDtype.F8_E5M2
                or SafetensorsDtype.F8_E4M3 or SafetensorsDtype.F8_E8M0 => 1,
            SafetensorsDtype.I16 or SafetensorsDtype.U16 or SafetensorsDtype.F16 or SafetensorsDtype.BF16 => 2,
            SafetensorsDtype.I32 or SafetensorsDtype.U32 or SafetensorsDtype.F32 => 4,
            SafetensorsDtype.F64 or SafetensorsDtype.I64 or SafetensorsDtype.U64 => 8,
            _ => 0,
        };

        public bool ContainsTensor(string name) => _tensorsByName.ContainsKey(name);

        public bool TryGetTensor(string name, out SafetensorsTensorInfo tensor) => _tensorsByName.TryGetValue(name, out tensor);

        public SafetensorsTensorInfo GetTensor(string name) {
            return _tensorsByName.TryGetValue(name, out var tensor) ? tensor
                : throw new KeyNotFoundException($"{Path} has no tensor {name}.");
        }

        /// <summary>
        /// Reads the data of <paramref name="tensor"/> as it is in the file (little-endian), into the first
        /// <see cref="SafetensorsTensorInfo.ByteCount"/> bytes of <paramref name="destination"/>.
        /// </summary>
        public unsafe void ReadTensor(SafetensorsTensorInfo tensor, NativeArray<byte> destination) {
            if (destination.Length < tensor.ByteCount) {
                throw new ArgumentException($"{tensor} has {tensor.ByteCount} bytes, more than the {destination.Length} of the destination.");
            }
            ReadTensor(tensor, (byte*)destination.GetUnsafePtr());
        }

        /// <summary>
        /// Reads the data of <paramref name="tensor"/> as it is in the file, into <paramref name="destination"/>,
        /// which has room for <see cref="SafetensorsTensorInfo.ByteCount"/> bytes.
        /// </summary>
        public unsafe void ReadTensor(SafetensorsTensorInfo tensor, byte* destination) => Read(tensor.Offset, tensor.ByteCount, destination);

        /// <summary>
        /// Reads a F32, F16 or BF16 <paramref name="tensor"/> as float32 or float16 into the first
        /// <see cref="SafetensorsTensorInfo.ElementCount"/> values of <paramref name="destination"/>, as
        /// <see cref="SafetensorsConvert.Schedule"/> converts it. Data of the output type is read as it is.
        /// </summary>
        /// <param name="transpose">Writes a tensor of shape [rows, ...] as [columns, rows], with columns the product of
        /// the other dimensions: a linear weight [out, in], or a 1x1 convolution [out, in, 1, 1], as [in, out].</param>
        public unsafe void ReadTensor(SafetensorsTensorInfo tensor, SafetensorsOutput output, bool transpose, NativeArray<byte> destination) {
            long bytes = tensor.ElementCount * (output == SafetensorsOutput.Float32 ? 4 : 2);
            if (destination.Length < bytes) {
                throw new ArgumentException($"{tensor} as {output} has {bytes} bytes, more than the {destination.Length} of the destination.");
            }
            ReadTensor(tensor, output, transpose, (byte*)destination.GetUnsafePtr());
        }

        /// <inheritdoc cref="ReadTensor(SafetensorsTensorInfo, SafetensorsOutput, bool, NativeArray{byte})"/>
        public unsafe void ReadTensor(SafetensorsTensorInfo tensor, SafetensorsOutput output, bool transpose, byte* destination) {
            if (transpose && tensor.Shape.Length < 2) {
                throw new ArgumentException($"Tensor {tensor} of {Path} has fewer than 2 dimensions, so it does not transpose.");
            }
            if (!SafetensorsConvert.IsSupported(tensor.Dtype)) {
                throw new NotSupportedException($"Tensor {tensor} of {Path}: {tensor.DtypeName} to {output} is not supported.");
            }
            bool same = (tensor.Dtype == SafetensorsDtype.F32 && output == SafetensorsOutput.Float32)
                || (tensor.Dtype == SafetensorsDtype.F16 && output == SafetensorsOutput.Float16);
            if (same && !transpose) {
                ReadTensor(tensor, destination);
                return;
            }
            long rows = transpose ? tensor.Shape[0] : 1;
            var source = (byte*)UnsafeUtility.Malloc(Math.Max(tensor.ByteCount, 1), 16, Allocator.Persistent);
            try {
                ReadTensor(tensor, source);
                SafetensorsConvert.Schedule(tensor.Dtype, source, rows, tensor.ElementCount / Math.Max(rows, 1), output, transpose, destination).Complete();
            } finally {
                UnsafeUtility.Free(source, Allocator.Persistent);
            }
        }

        /// <summary>
        /// Reads with AsyncReadManager, which reads straight into native memory.
        /// </summary>
        private unsafe void Read(long offset, long bytes, byte* destination) {
            for (long done = 0; done < bytes; done += MaxRead) {
                long size = Math.Min(MaxRead, bytes - done);
                var command = new ReadCommand { Offset = offset + done, Size = size, Buffer = destination + done };
                ReadHandle handle = AsyncReadManager.Read(Path, &command, 1);
                handle.JobHandle.Complete();
                ReadStatus status = handle.Status;
                handle.Dispose();
                if (status != ReadStatus.Complete) {
                    throw new IOException($"Could not read {size} bytes at {offset + done} of {Path}: {status}");
                }
            }
        }

        private static long Integer(object value, string path, string name) {
            return value is long n && n >= 0 ? n : throw new InvalidDataException($"Tensor {name} of {path} has a shape or offset that is not a non-negative integer.");
        }
    }
}
