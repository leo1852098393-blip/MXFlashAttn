"""Which slots have a corrupted published (m, l)?  Expect the slot AFTER a
slot to be damaged, because the lanes with cq >= GQ write past their slot."""
import importlib.util, os, torch
from local_paths import NATIVE_DIR
spec = importlib.util.spec_from_file_location("mxmmadec", os.path.join(str(NATIVE_DIR), "mxmmadec.so"))
ext = importlib.util.module_from_spec(spec); spec.loader.exec_module(ext)

B, S, HKV, GQ, D, PS = 1, 512, 4, 8, 128, 16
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
sc = torch.einsum("bkgd,bksd->bkgs", qf, kf) * scale * 1.4426950408889634
tiles = S // 16
tps = (tiles + splits - 1) // splits
print("slot  | published m | true m    | d(m)   | published l | true l   | d(l)")
for sp in range(splits):
    lo, hi = sp * tps * 16, min(S, (sp + 1) * tps * 16)
    for kvh in range(HKV):
        sub = sc[0, kvh, :, lo:hi]
        m_true = sub.max(-1).values
        l_true = torch.exp2(sub - m_true.unsqueeze(-1)).sum(-1)
        m_pub = lse[sp, 0, kvh, :, 0].float()
        l_pub = lse[sp, 0, kvh, :, 1].float()
        print("sp%d kvh%d | %s | %s | %s | %s | %s | %s" % (
            sp, kvh,
            " ".join("%8.4f" % x for x in m_pub.tolist()),
            " ".join("%8.4f" % x for x in m_true.tolist()),
            " ".join("%8.4f" % x for x in (m_pub - m_true).tolist()),
            " ".join("%9.2f" % x for x in l_pub.tolist()),
            " ".join("%9.2f" % x for x in l_true.tolist()),
            " ".join("%9.2f" % x for x in (l_pub - l_true).tolist())))
print()
print("cq=8..15 lanes would write lp[cq*4] = slot*GQ*4 + 32..  ->  slot+1")
print("GQ*4 =", GQ * 4, "floats per slot; cq=8 starts at offset 32 = slot+1")