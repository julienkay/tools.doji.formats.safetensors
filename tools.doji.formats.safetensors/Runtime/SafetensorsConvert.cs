using System;
using Unity.Burst;
using Unity.Collections.LowLevel.Unsafe;
using Unity.Jobs;
using Unity.Mathematics;

namespace Doji.Safetensors {

    /// <summary>
    /// Converts tensor data of a safetensors file to float32 with a Burst job over all cores.
    /// </summary>
    public static unsafe class SafetensorsConvert {

        // Elements per job batch: large enough that scheduling costs little.
        private const int Batch = 1 << 14;

        /// <summary>Whether <see cref="Schedule"/> converts <paramref name="dtype"/>: F32, F16 and BF16.</summary>
        public static bool IsSupported(SafetensorsDtype dtype) => dtype is SafetensorsDtype.F32 or SafetensorsDtype.F16 or SafetensorsDtype.BF16;

        /// <summary>
        /// Schedules the conversion of <paramref name="count"/> elements of <paramref name="dtype"/> at
        /// <paramref name="source"/> to float32 at <paramref name="destination"/>. Both buffers must stay alive until
        /// the job completes.
        /// </summary>
        public static JobHandle Schedule(SafetensorsDtype dtype, byte* source, long count, float* destination, JobHandle dependsOn = default) {
            if (!IsSupported(dtype)) {
                throw new NotSupportedException($"{dtype} to float32 is not supported.");
            }
            if (dtype == SafetensorsDtype.F32) {
                UnsafeUtility.MemCpy(destination, source, count * 4);
                return dependsOn;
            }
            var job = new ConvertJob { Dtype = dtype, Source = source, Count = count, Destination = destination };
            return job.Schedule(checked((int)((count + Batch - 1) / Batch)), 1, dependsOn);
        }

        /// <summary>
        /// Schedules the conversion of a [<paramref name="rows"/>, <paramref name="columns"/>] tensor of
        /// <paramref name="dtype"/> to float32 of shape [<paramref name="columns"/>, <paramref name="rows"/>].
        /// Both buffers must stay alive until the job completes.
        /// </summary>
        public static JobHandle ScheduleTransposed(SafetensorsDtype dtype, byte* source, long rows, long columns, float* destination, JobHandle dependsOn = default) {
            if (!IsSupported(dtype)) {
                throw new NotSupportedException($"{dtype} to float32 is not supported.");
            }
            var job = new TransposeJob { Dtype = dtype, Source = source, Rows = rows, Columns = columns, Destination = destination };
            return job.Schedule(checked((int)rows), 16, dependsOn);
        }

        [BurstCompile]
        private struct TransposeJob : IJobParallelFor {

            public SafetensorsDtype Dtype;
            [NativeDisableUnsafePtrRestriction] public byte* Source;
            [NativeDisableUnsafePtrRestriction] public float* Destination;
            public long Rows;
            public long Columns;

            public void Execute(int row) {
                long start = row * Columns;
                if (Dtype == SafetensorsDtype.F32) {
                    var source = (float*)Source;
                    for (long c = 0; c < Columns; c++) {
                        Destination[c * Rows + row] = source[start + c];
                    }
                } else if (Dtype == SafetensorsDtype.BF16) {
                    var source = (ushort*)Source;
                    for (long c = 0; c < Columns; c++) {
                        Destination[c * Rows + row] = math.asfloat((uint)source[start + c] << 16);
                    }
                } else {
                    var source = (ushort*)Source;
                    for (long c = 0; c < Columns; c++) {
                        Destination[c * Rows + row] = math.f16tof32(source[start + c]);
                    }
                }
            }
        }

        [BurstCompile]
        private struct ConvertJob : IJobParallelFor {

            public SafetensorsDtype Dtype;
            [NativeDisableUnsafePtrRestriction] public byte* Source;
            [NativeDisableUnsafePtrRestriction] public float* Destination;
            public long Count;

            public void Execute(int batch) {
                long first = (long)batch * Batch;
                long last = math.min(first + Batch, Count);
                var source = (ushort*)Source;
                if (Dtype == SafetensorsDtype.BF16) {
                    for (long i = first; i < last; i++) {
                        Destination[i] = math.asfloat((uint)source[i] << 16);
                    }
                } else {
                    for (long i = first; i < last; i++) {
                        Destination[i] = math.f16tof32(source[i]);
                    }
                }
            }
        }
    }
}
