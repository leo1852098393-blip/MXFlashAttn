"""Stage bisect for the MMA decode prototype."""
import importlib.util, os, sys, torch
from local_paths import NATIVE_DIR

spec = importlib.util.spec_from_file_location(
    "mxmmadec", os.path.join(str(NATIVE_DIR), "mxmmadec.so"))
ext = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ext)

B, S, HKV, GQ, D = 1, 64, 4, 8, 128
HQ = HKV * GQ
torch.manual_seed(1)
q = (torch.randn(B, HQ, D, device="cuda", dtype=torch.float16) * 0.25)
k = (torch.randn(B, S, HKV, D, device="cuda", dtype=torch.float16) * 0.25)
v = (torch.randn_like(k))
o = torch.zeros_like(q)
stream = torch.cuda.current_stream().cuda_stream
scale = D ** -0.5

for stage in range(0, 6):
    o.zero_()
    try:
        ext.decode(q.data_ptr(), k.data_ptr(), v.data_ptr(), o.data_ptr(),
                   B, S, HQ, HKV, D, GQ, scale, stage, stream)
        torch.cuda.synchronize()
        print("stage %d OK  finite=%s  absmax=%.4f" % (
            stage, bool(torch.isfinite(o).all().item()),
            o.float().abs().max().item()), flush=True)
    except Exception as exc:
        print("stage %d FAILED: %s" % (stage, str(exc).splitlines()[0]), flush=True)
        break
