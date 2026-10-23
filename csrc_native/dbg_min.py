"""Minimal repro: single key tile (S=16) to separate mapping bugs from
multi-tile rescaling bugs."""
import importlib.util, os, torch
from local_paths import NATIVE_DIR
spec = importlib.util.spec_from_file_location(
    "mxmmadec", os.path.join(str(NATIVE_DIR), "mxmmadec.so"))
ext = importlib.util.module_from_spec(spec); spec.loader.exec_module(ext)

def ref(q, k, v, gq, scale):
    b, hq, d = q.shape; s = k.shape[1]; hkv = hq // gq
    kf = k.float().permute(0, 2, 1, 3).reshape(b, hkv, s, d)
    vf = v.float().permute(0, 2, 1, 3).reshape(b, hkv, s, d)
    qf = q.float().view(b, hkv, gq, d)
    sc = torch.einsum("bkgd,bksd->bkgs", qf, kf) * scale
    pr = sc.softmax(-1)
    out = torch.einsum("bkgs,bksd->bkgd", pr, vf)
    return out.reshape(b, hq, d), sc.reshape(b, hq, s)

torch.manual_seed(3)
B, HKV, D = 1, 1, 128
stream = torch.cuda.current_stream().cuda_stream
for (S, GQ) in ((16, 1), (16, 8), (32, 8), (64, 8), (512, 8)):
    HQ = HKV * GQ
    q = (torch.randn(B, HQ, D, device="cuda", dtype=torch.float16) * 0.25)
    k = (torch.randn(B, S, HKV, D, device="cuda", dtype=torch.float16) * 0.25)
    v = (torch.randn_like(k))
    o = torch.zeros_like(q)
    scale = D ** -0.5
    ext.decode(q.data_ptr(), k.data_ptr(), v.data_ptr(), o.data_ptr(),
               B, S, HQ, HKV, D, GQ, scale, 5, stream)
    torch.cuda.synchronize()
    r, sc = ref(q, k, v, GQ, scale)
    e = (o.float() - r).abs()
    print("S=%-5d GQ=%-2d  max|ref|=%.5f  max_err=%.6f  mean_err=%.6f  ratio=%.4f" % (
        S, GQ, r.abs().max().item(), e.max().item(), e.mean().item(),
        (o.float().mean() / r.mean()).item()), flush=True)
    if S == 16 and GQ == 1:
        print("  ref[0,:6] :", r[0, :6].tolist())
        print("  out[0,:6] :", o[0, :6].float().tolist())
        print("  score[0,0,:4]:", sc[0, 0, :4].tolist())
