"""
Writes tools.doji.formats.safetensors/Tests/Editor/Data/test.safetensors with the safetensors library of Hugging Face.

Each float tensor holds arange(n) * 0.5 - 4, which F16 and BF16 store exactly, so the tests compute the expected values.

  python make_test_data.py
"""
import os

import numpy as np
from safetensors.numpy import save_file

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "tools.doji.formats.safetensors", "Tests", "Editor", "Data", "test.safetensors")


def values(*shape):
    return (np.arange(np.prod(shape)) * 0.5 - 4).reshape(shape)


tensors = {
    "f32": values(2, 3).astype(np.float32),
    "f16": values(4, 5).astype(np.float16),
    "bf16": values(70000).astype(np.float32),  # stored as BF16 below; more elements than one job batch
    "i64": np.arange(3, dtype=np.int64),
    "scalar": np.array(2.5, dtype=np.float32),
}
save_file(tensors, OUT, metadata={"format": "pt", "note": "a \"quoted\" value"})

# numpy has no bfloat16: write the BF16 tensor by hand, as the top 16 bits of float32.
import json
import struct

with open(OUT, "rb") as f:
    n = struct.unpack("<Q", f.read(8))[0]
    header = json.loads(f.read(n))
    data = f.read()
items = sorted(((k, v) for k, v in header.items() if k != "__metadata__"), key=lambda kv: kv[1]["data_offsets"][0])
blobs, offset = {}, 0
for name, info in items:
    begin, end = info["data_offsets"]
    blob = data[begin:end]
    if name == "bf16":
        blob = (np.frombuffer(blob, dtype=np.uint32) >> 16).astype(np.uint16).tobytes()
        info["dtype"] = "BF16"
    info["data_offsets"] = [offset, offset + len(blob)]
    offset += len(blob)
    blobs[name] = blob
text = json.dumps(header, separators=(",", ":")).encode()
text += b" " * (-len(text) % 8)
with open(OUT, "wb") as f:
    f.write(struct.pack("<Q", len(text)))
    f.write(text)
    for name, _ in items:
        f.write(blobs[name])
print(f"wrote {OUT}")
