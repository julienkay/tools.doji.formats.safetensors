using System;
using Unity.Burst;
using Unity.Collections.LowLevel.Unsafe;
using Unity.Jobs;
using Unity.Mathematics;

namespace Doji.Safetensors {

    /// <summary>The value type that <see cref="SafetensorsConvert"/> writes.</summary>
    public enum SafetensorsOutput {
        Float32,
        /// <summary>IEEE half precision, as <c>ushort</c>. F32 and BF16 values round to the nearest float16; values
        /// beyond ±65504 become infinity.</summary>
        Float16,
    }

    /// <summary>
    /// Converts tensor data of a safetensors file to float32 or float16 with a Burst job over all cores.
    /// </summary>
    public static unsafe class SafetensorsConvert {

        // Elements per job batch: large enough that scheduling costs little.
        private const int Batch = 1 << 14;

        /// <summary>Whether <see cref="Schedule"/> converts <paramref name="dtype"/>: F32, F16 and BF16.</summary>
        public static bool IsSupported(SafetensorsDtype dtype) => dtype is SafetensorsDtype.F32 or SafetensorsDtype.F16 or SafetensorsDtype.BF16;

        /// <summary>
        /// Schedules the conversion of a [<paramref name="rows"/>, <paramref name="columns"/>] tensor of
        /// <paramref name="dtype"/> at <paramref name="source"/> to <paramref name="output"/> at
        /// <paramref name="destination"/>, row-major. Transposed, the data is [columns, rows]. A tensor that is not 2-D
        /// converts as 1 row of all its values. Both buffers must stay alive until the job completes.
        /// </summary>
        public static JobHandle Schedule(SafetensorsDtype dtype, byte* source, long rows, long columns, SafetensorsOutput output, bool transpose,
            byte* destination, JobHandle dependsOn = default) {
            if (!IsSupported(dtype)) {
                throw new NotSupportedException($"{dtype} to {output} is not supported.");
            }
            long count = rows * columns;
            bool same = (dtype == SafetensorsDtype.F32 && output == SafetensorsOutput.Float32) || (dtype == SafetensorsDtype.F16 && output == SafetensorsOutput.Float16);
            if (same && !transpose) {
                UnsafeUtility.MemCpy(destination, source, count * SafetensorsFile.ElementSize(dtype));
                return dependsOn;
            }
            var job = new ConvertJob {
                Dtype = dtype, Half = output == SafetensorsOutput.Float16, Transpose = transpose,
                Source = source, Destination = destination, Rows = rows, Columns = columns,
            };
            int jobs = transpose ? checked((int)rows) : checked((int)((count + Batch - 1) / Batch));
            return job.Schedule(jobs, transpose ? 16 : 1, dependsOn);
        }

        [BurstCompile]
        private struct ConvertJob : IJobParallelFor {

            public SafetensorsDtype Dtype;
            public bool Half;
            public bool Transpose;
            [NativeDisableUnsafePtrRestriction] public byte* Source;
            [NativeDisableUnsafePtrRestriction] public byte* Destination;
            public long Rows;
            public long Columns;

            public void Execute(int index) {
                if (Transpose) {
                    // One row of the source becomes one column of the destination.
                    long start = index * Columns;
                    for (long c = 0; c < Columns; c++) {
                        Write(c * Rows + index, Read(start + c));
                    }
                } else {
                    long first = (long)index * Batch;
                    long last = math.min(first + Batch, Rows * Columns);
                    for (long i = first; i < last; i++) {
                        Write(i, Read(i));
                    }
                }
            }

            private float Read(long i) => Dtype switch {
                SafetensorsDtype.F32 => ((float*)Source)[i],
                SafetensorsDtype.BF16 => math.asfloat((uint)((ushort*)Source)[i] << 16),
                _ => math.f16tof32(((ushort*)Source)[i]),
            };

            private void Write(long i, float value) {
                if (Half) {
                    // Exact for F16 data: float16 to float32 and back gives the same bits.
                    ((ushort*)Destination)[i] = (ushort)math.f32tof16(value);
                } else {
                    ((float*)Destination)[i] = value;
                }
            }
        }
    }
}
