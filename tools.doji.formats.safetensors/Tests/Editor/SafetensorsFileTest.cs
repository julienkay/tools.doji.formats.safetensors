using System;
using System.IO;
using System.Linq;
using System.Text;
using NUnit.Framework;
using Unity.Collections;

namespace Doji.Safetensors.Tests {

    /// <summary>
    /// Reads Data/test.safetensors, which tools/make_test_data.py writes with the safetensors library of Hugging Face.
    /// Each float tensor holds i * 0.5 - 4.
    /// </summary>
    public class SafetensorsFileTest {

        private static string DataPath(string name) {
            var package = UnityEditor.PackageManager.PackageInfo.FindForAssembly(typeof(SafetensorsFile).Assembly);
            return Path.Combine(package.resolvedPath, "Tests", "Editor", "Data", name);
        }

        private static float Value(int i) => i * 0.5f - 4f;

        private static float[] ReadFloats(SafetensorsFile file, string name) {
            var tensor = file.GetTensor(name);
            using var data = new NativeArray<byte>((int)tensor.ElementCount * 4, Allocator.Temp);
            file.ReadTensor(tensor, SafetensorsOutput.Float32, false, data);
            return data.Reinterpret<float>(1).ToArray();
        }

        [Test]
        public void Open_ReadsTheHeader() {
            var file = SafetensorsFile.Open(DataPath("test.safetensors"));
            Assert.That(file.Metadata["format"], Is.EqualTo("pt"));
            Assert.That(file.Metadata["note"], Is.EqualTo("a \"quoted\" value"));
            Assert.That(file.Tensors.Select(t => t.Name), Is.EquivalentTo(new[] { "f32", "f16", "bf16", "i64", "scalar" }));
            var f16 = file.GetTensor("f16");
            Assert.That(f16.Dtype, Is.EqualTo(SafetensorsDtype.F16));
            Assert.That(f16.Shape, Is.EqualTo(new long[] { 4, 5 }));
            Assert.That(f16.ElementCount, Is.EqualTo(20));
            Assert.That(f16.ByteCount, Is.EqualTo(40));
            Assert.That(file.GetTensor("scalar").Shape, Is.Empty);
            Assert.That(file.GetTensor("scalar").ElementCount, Is.EqualTo(1));
            Assert.That(file.ContainsTensor("missing"), Is.False);
            Assert.Throws<System.Collections.Generic.KeyNotFoundException>(() => file.GetTensor("missing"));
        }

        [TestCase("f32", 6)]
        [TestCase("f16", 20)]
        public void ReadTensor_GivesTheValues(string name, int count) {
            var file = SafetensorsFile.Open(DataPath("test.safetensors"));
            Assert.That(ReadFloats(file, name), Is.EqualTo(Enumerable.Range(0, count).Select(Value).ToArray()));
        }

        /// <summary>A [rows, columns] tensor reads as [columns, rows].</summary>
        [TestCase("f32", 2, 3)]
        [TestCase("f16", 4, 5)]
        public void ReadTensor_Transposes(string name, int rows, int columns) {
            var file = SafetensorsFile.Open(DataPath("test.safetensors"));
            var tensor = file.GetTensor(name);
            using var data = new NativeArray<byte>(rows * columns * 4, Allocator.Temp);
            file.ReadTensor(tensor, SafetensorsOutput.Float32, true, data);
            float[] expected = Enumerable.Range(0, rows * columns).Select(i => Value(i % rows * columns + i / rows)).ToArray();
            Assert.That(data.Reinterpret<float>(1).ToArray(), Is.EqualTo(expected));
            Assert.Throws<ArgumentException>(() => file.ReadTensor(file.GetTensor("bf16"), SafetensorsOutput.Float32, true, new NativeArray<byte>(70000 * 4, Allocator.Temp)));
        }

        /// <summary>BF16 is the top 16 bits of float32, as the test data truncates it. More elements than one job batch.</summary>
        [Test]
        public void ReadTensor_ConvertsBF16() {
            var file = SafetensorsFile.Open(DataPath("test.safetensors"));
            float[] expected = Enumerable.Range(0, 70000)
                .Select(i => BitConverter.Int32BitsToSingle(BitConverter.SingleToInt32Bits(Value(i)) & unchecked((int)0xFFFF0000))).ToArray();
            Assert.That(ReadFloats(file, "bf16"), Is.EqualTo(expected));
        }

        /// <summary>F32 and BF16 round to float16; F16 reads as it is. Transposed too. The values of the test data are
        /// exact in float16.</summary>
        [TestCase("f32", 2, 3, false)]
        [TestCase("f16", 4, 5, false)]
        [TestCase("f16", 4, 5, true)]
        [TestCase("bf16", 1, 70000, false)]
        public void ReadTensor_GivesFloat16(string name, int rows, int columns, bool transpose) {
            var file = SafetensorsFile.Open(DataPath("test.safetensors"));
            int count = rows * columns;
            using var data = new NativeArray<byte>(count * 2, Allocator.Temp);
            file.ReadTensor(file.GetTensor(name), SafetensorsOutput.Float16, transpose, data);
            float Expected(int i) {
                int source = transpose ? i % rows * columns + i / rows : i;
                float value = Value(source);
                return name == "bf16" ? BitConverter.Int32BitsToSingle(BitConverter.SingleToInt32Bits(value) & unchecked((int)0xFFFF0000)) : value;
            }
            float[] actual = data.Reinterpret<ushort>(1).ToArray().Select(h => Unity.Mathematics.math.f16tof32(h)).ToArray();
            Assert.That(actual, Is.EqualTo(Enumerable.Range(0, count).Select(i => (float)Unity.Mathematics.math.f16tof32(Unity.Mathematics.math.f32tof16(Expected(i)))).ToArray()));
        }

        [Test]
        public void ReadTensor_GivesTheBytes() {
            var file = SafetensorsFile.Open(DataPath("test.safetensors"));
            var tensor = file.GetTensor("i64");
            using var data = new NativeArray<byte>((int)tensor.ByteCount, Allocator.Temp);
            file.ReadTensor(tensor, data);
            Assert.That(data.Reinterpret<long>(1).ToArray(), Is.EqualTo(new long[] { 0, 1, 2 }));
        }

        [Test]
        public void ReadTensor_RejectsIntegers() {
            var file = SafetensorsFile.Open(DataPath("test.safetensors"));
            using var data = new NativeArray<byte>(12, Allocator.Temp);
            Assert.Throws<NotSupportedException>(() => file.ReadTensor(file.GetTensor("i64"), SafetensorsOutput.Float32, false, data));
        }

        [TestCase("{\"a\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]}}", 8, ExpectedResult = null, TestName = "Open_AcceptsAValidFile")]
        [TestCase("{\"a\":{\"dtype\":\"F32\",\"shape\":[3],\"data_offsets\":[0,8]}}", 8, ExpectedResult = "shape", TestName = "Open_RejectsAShapeThatDoesNotFitTheBytes")]
        [TestCase("{\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[4,8]}}", 8, ExpectedResult = "gap", TestName = "Open_RejectsAGap")]
        [TestCase("{\"a\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]}}", 12, ExpectedResult = "end", TestName = "Open_RejectsBytesAfterTheData")]
        [TestCase("{\"a\":{\"dtype\":\"F32\",\"shape\":[2]}}", 8, ExpectedResult = "fields", TestName = "Open_RejectsATensorWithoutOffsets")]
        [TestCase("{\"a\":", 0, ExpectedResult = "json", TestName = "Open_RejectsInvalidJson")]
        public string Open_ChecksTheHeader(string header, int dataBytes) {
            string path = Path.Combine(Path.GetTempPath(), Guid.NewGuid() + ".safetensors");
            try {
                byte[] text = Encoding.UTF8.GetBytes(header);
                using (var stream = File.Create(path)) {
                    stream.Write(BitConverter.GetBytes((ulong)text.Length), 0, 8);
                    stream.Write(text, 0, text.Length);
                    stream.Write(new byte[dataBytes], 0, dataBytes);
                }
                try {
                    SafetensorsFile.Open(path);
                    return null;
                } catch (InvalidDataException e) {
                    return e.Message.Contains("not valid JSON") ? "json"
                        : e.Message.Contains("has no dtype") ? "fields"
                        : e.Message.Contains("begins at") ? "gap"
                        : e.Message.Contains("ends at") ? "end"
                        : e.Message.Contains("bytes, not") ? "shape"
                        : e.Message;
                }
            } finally {
                File.Delete(path);
            }
        }
    }
}
