"""Compiles a teenyc TTIR file with Intel's Triton backend for the Arc GPU.

Usage: python ttir_compile.py KERNEL.ttir OUT_DIR
Writes OUT_DIR/kernel.{ttir,ttgir,llir,spv} and OUT_DIR/kernel.json (what a launcher needs:
entry name, warps, threads per warp, shared memory, build flags, argument types).
"""
import json
import os
import sys

import triton
from triton.backends.compiler import GPUTarget

path = sys.argv[1]
out = sys.argv[2] if len(sys.argv) > 2 else "/tmp/xpu-out"
os.makedirs(out, exist_ok=True)

# The Intel backend reads these device properties; stated here so compiling needs no GPU.
props = {
    "arch": os.environ.get("XPU_ARCH", "xe3"),
    "max_work_group_size": 1024,
    "max_num_sub_groups": 64,
    "sub_group_sizes": [16, 32],
    "has_fp64": False,
    "has_subgroup_matrix_multiply_accumulate": True,
    "has_subgroup_matrix_multiply_accumulate_tensor_float32": False,
    "has_subgroup_2d_block_io": True,
    "has_bfloat16_conversions": True,
    "has_16bit_atomics": True,
    "device_id": 0,
    "name": "Intel(R) Arc(TM) B390 GPU",
    "driver_version": "",
    "platform_name": "",
    "version": "",
}
k = triton.compile(path, target=GPUTarget("xpu", props, 16))
for ext, blob in k.asm.items():
    with open(os.path.join(out, f"kernel.{ext}"), "wb" if isinstance(blob, bytes) else "w") as f:
        f.write(blob)
md = k.metadata
info = {
    "name": md.name,
    "num_warps": md.num_warps,
    "threads_per_warp": md.threads_per_warp,
    "shared": md.shared,
    "build_flags": getattr(md, "build_flags", ""),
    "signature": {str(i): t for i, t in k.src.signature.items()} if hasattr(k.src, "signature") else {},
}
with open(os.path.join(out, "kernel.json"), "w") as f:
    json.dump(info, f, indent=1)
print(json.dumps(info))
