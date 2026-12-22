"""Builds the NPU matrix product in assets/npu with AMD's open toolchain.

Usage: python scripts/build_npu_kernels.py MLIR_AIE_CHECKOUT [OUT_DIR]

Run it in an environment with the `mlir-aie` and `llvm-aie` wheels. The design is mlir-aie's
whole_array example: 8 columns x 4 rows, C (f32) = A (bf16) @ B (bf16). forja loads the PDI and the
instruction stream straight into the driver, so no .xclbin is made and xclbinutil is not needed.
"""
import os
import sys
import tempfile
from pathlib import Path

# aiecc insists on an .xclbin next to the PDI; `true` stands in for the packager.
os.environ["AIE_XCLBINUTIL"] = "/usr/bin/true"
checkout = Path(sys.argv[1]).resolve()
out = Path(sys.argv[2] if len(sys.argv) > 2 else Path(__file__).parent.parent / "assets/npu").resolve()
sys.path.insert(0, str(checkout / "programming_examples/basic/matrix_multiplication/whole_array"))

import aie.iron as iron
import numpy as np
from aie.iron import str_to_dtype
from aie.iron.device import from_name
from whole_array import whole_array

SIZE = 512
TILE = dict(m=32, k=64, n=64, n_aie_cols=8, b_col_maj=0, c_col_maj=0, use_chess=False, scalar=False)

iron.set_current_device(from_name("npu2", n_cols=None))
bf16, f32 = np.dtype[str_to_dtype("bf16")], np.dtype[np.float32]
matrix = lambda dtype: np.ndarray[(SIZE, SIZE), dtype]
with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    os.chdir(tmp)
    # emulate_bf16_mmul_with_bfp16=True measured 10 % faster with four times the error.
    design = whole_array.specialize(
        A=matrix(bf16), B=matrix(bf16), C=matrix(f32), M=SIZE, K=SIZE, N=SIZE, emulate_bf16_mmul_with_bfp16=False, **TILE
    )
    try:
        design.compile(xclbin_path=tmp / "mm.xclbin", inst_path=tmp / "insts.bin", pdi_path=tmp / "mm.pdi")
    except RuntimeError:
        # Expected without an .xclbin; anything else leaves the two files missing.
        if not ((tmp / "mm.pdi").exists() and (tmp / "insts.bin").exists()):
            raise
    for part, ext in (("mm.pdi", "pdi"), ("insts.bin", "insts")):
        data = (tmp / part).read_bytes()
        (out / f"aie2p_mm512_bf16.{ext}").write_bytes(data)
        print(f"{ext}: {len(data)} bytes")
