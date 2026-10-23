"""Which reference point normalises the published partial?"""
import importlib.util, os, torch
from local_paths import NATIVE_DIR
spec = importlib.util.spec_from_file_location("mxmmadec", os.path.join(str(NATIVE_DIR), "mxmmadec.so"))
ext = importlib.util.module_from_spec(spec); spec.loader.exec_module(ext)

B, S, HKV, GQ, D, PS = 2, 512, 4, 8, 128, 16
splits = 2
HQ = HKV * GQ
torch.manual_seed(5)
q = (torch.randn(B, HQ, D, device="cuda", dtype=torch.float16) * 0.25)
pages = B * (S // PS)
k = (torch.randn(pages, PS, HKV, D, device="cuda", dtype=torch.float16) * 0.25)
v = torch.randn_like(k)
bt = torch.arange(pages, device="cuda", dtype=torch.int32).reshape(B, -1)
sl = torch.full((B,), S, device="cuda", dtype=torch.int32)
o = torch.zeros(B, HQ, D, device="cuda", dtype=torch.float16)
o_scratch = torch.zeros(splits, B, HKV, GQ, D, device="cuda", dtype=torch.float32)
lse = torch.zeros(splits, B, HKV, GQ, 4, device="cuda", dtype=torch.float32)
stream = torch.cuda.current_stream().cuda_stream
scale = D ** -0.5
ext.decode(q.data_ptr(), k.data_ptr(), v.data_ptr(), o.data_ptr(),
           B, S, HQ, HKV, D, GQ, scale, 5, bt.data_ptr(), sl.data_ptr(), PS,
           bt.stride(0), 0, splits, o_scratch.data_ptr(), lse.data_ptr(), stream)
torch.cuda.synchronize()

kd = torch.zeros(B, S, HKV, D, device="cuda", dtype=torch.float32)
vd = torch.zeros(B, S, HKV, D, device="cuda", dtype=torch.float32)
for b in range(B):
    for s in range(S):
        blk = int(bt[b, s // PS]); slot = s % PS
        kd[b, s] = k[blk, slot].float(); vd[b, s] = v[blk, slot].float()
kf = kd.permute(0, 2, 1, 3); vf = vd.permute(0, 2, 1, 3)
qf = q.float().view(B, HKV, GQ, D)
sc = torch.einsum("bkgd,bksd->bkgs", qf, kf) * scale          # natural log
sc2 = sc * 1.4426950408889634                                # log2 domain (kernel)

tiles = S // 16
tps = (tiles + splits - 1) // splits
b, kvh, g = 0, 0, 0
for sp in range(splits):
    lo, hi = sp * tps * 16, min(S, (sp + 1) * tps * 16)
    sub = sc2[b, kvh, g, lo:hi]
    m_ref2 = sub.max()                       # log2 domain max over the split range
    m_pub = float(lse[sp, b, kvh, g, 0])     # published (claimed log2 domain)
    l_pub = float(lse[sp, b, kvh, g, 1])
    l_ref = torch.exp2(sub - m_ref2).sum()
    l_ref_at_pub = torch.exp2(sub - m_pub).sum()
    part = o_scratch[sp, b, kvh, g].float()   # [D]
    vsub = vf[b, kvh, lo:hi]                 # [S', D]
    A = (torch.exp2(sub[:, None] - m_ref2) * vsub).sum(0)
    C = (torch.exp2(sub[:, None] - m_pub) * vsub).sum(0)
    print("split %d  keys[%d:%d]" % (sp, lo, hi))
    print("   published m=%.6f   m_ref(log2)=%.6f   m_ref(natural)=%.6f"
          % (m_pub, float(m_ref2), float(m_ref2) / 1.4426950408889634))
    print("   published l=%.4f   l_ref@ m_ref=%.4f   l_ref@ m_pub=%.4f"
          % (l_pub, float(l_ref), float(l_ref_at_pub)))
    print("   partial vs sum(exp2(s-m_ref)*v): max err %.4e   |ref| %.4f"
          % ((part - A).abs().max().item(), A.abs().max().item()))
    print("   partial vs sum(exp2(s-m_pub)*v): max err %.4e" % ((part - C).abs().max().item()))
    print("   scale ratio part/A (median) = %.6f"
          % float((part / A.clamp(min=1e-12)).median()))