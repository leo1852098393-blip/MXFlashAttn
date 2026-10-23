"""M1 probe: decisive semantics of __builtin_mxc_mma_16x16x16f16."""
import os, importlib.util
import numpy as np
import torch
from local_paths import NATIVE_DIR

spec = importlib.util.spec_from_file_location(
    "mxmma1", os.path.join(str(NATIVE_DIR), "mxmma1.so"))
ext = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ext)
print("[m1-probe] loaded", flush=True)

torch.manual_seed(11)
X = (torch.randn(16, 16, device="cuda", dtype=torch.float16) * 0.5)
Y = (torch.randn(16, 16, device="cuda", dtype=torch.float16) * 0.5)
D = torch.zeros(512, device="cuda", dtype=torch.float32)

ext.probe(X.data_ptr(), Y.data_ptr(), D.data_ptr(),
          torch.cuda.current_stream().cuda_stream)
torch.cuda.synchronize()

xn = X.cpu().numpy().astype(np.float64)
yn = Y.cpu().numpy().astype(np.float64)
refs = {
    "X@Y": xn @ yn,
    "X@Yt": xn @ yn.T,
    "Xt@Y": xn.T @ yn,
    "Xt@Yt": xn.T @ yn.T,
    "Y@X": yn @ xn,
    "Y@Xt": yn @ xn.T,
    "Yt@X": yn.T @ xn,
    "Yt@Xt": yn.T @ xn.T,
}

dn = D.cpu().numpy().astype(np.float64).reshape(2, 256)
rows = []
for blk, tag in ((0, "blk0[m=4q+j][n=c]"), (1, "blk1[m=c][n=4q+j]")):
    out = dn[blk].reshape(16, 16)
    for rn, ref in refs.items():
        rows.append((float(np.abs(out - ref).max()), blk, tag, rn))
rows.sort(key=lambda r: r[0])
print("--- top 6 ---", flush=True)
for diff, blk, tag, rn in rows[:6]:
    print("diff=%.3e  %s  ref=%s" % (diff, tag, rn), flush=True)
diff, blk, tag, rn = rows[0]
print("M1-PROBE %s (best=%.3e, %s, ref=%s)"
      % ("PASSED" if diff < 2e-2 else "FAILED", diff, tag, rn), flush=True)
