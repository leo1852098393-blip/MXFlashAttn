"""MACA shuffle semantics probe."""
import importlib.util, os, torch
from local_paths import NATIVE_DIR
spec = importlib.util.spec_from_file_location(
    "mxshflprobe", os.path.join(str(NATIVE_DIR), "mxshflprobe.so"))
ext = importlib.util.module_from_spec(spec); spec.loader.exec_module(ext)
out = torch.zeros(64 * 6, device="cuda", dtype=torch.float32)
ext.probe(out.data_ptr(), torch.cuda.current_stream().cuda_stream)
torch.cuda.synchronize()
v = out.view(64, 6).cpu().numpy()
import numpy as np
names = ["xor16", "xor32", "up16_d1", "down16_d1", "sync16_src3", "sync16_lane^8"]
for i, nm in enumerate(names):
    col = v[:, i]
    exp = {
        "xor16": np.array([t ^ 16 for t in range(64)], dtype=float),
        "xor32": np.array([t ^ 32 for t in range(64)], dtype=float),
        "up16_d1": np.array([t - 1 if (t & 15) else t for t in range(64)], dtype=float),
        "down16_d1": np.array([t + 1 if (t & 15) != 15 else t for t in range(64)], dtype=float),
        "sync16_src3": np.full(64, 3.0),
        "sync16_lane^8": np.array([(t & 15) ^ 8 for t in range(64)], dtype=float),
    }[nm]
    ok = np.array_equal(col, exp)
    sample = " ".join("%d" % c for c in col[:8].astype(int))
    print("%-16s matches_expected=%-5s  first8=[%s]" % (nm, ok, sample))
