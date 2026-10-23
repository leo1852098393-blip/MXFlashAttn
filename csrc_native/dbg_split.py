"""Pin down the KV split: compare the published partials with a torch reference."""
import importlib.util, os, torch
from local_paths import NATIVE_DIR
spec = importlib.util.spec_from_file_location("mxmmadec", os.path.join(str(NATIVE_DIR), "mxmmadec.so"))
ext = importlib.util.module_from_spec(spec); spec.loader.exec_module(ext)

B = int(os.getenv("DBG_B", 2)); S = 512; HKV = int(os.getenv("DBG_KVH", 4))
GQ = 8; D = 128; PS = 16; splits = int(os.getenv("DBG_SPLITS", 2))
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
print("published m (log2 domain) per split, b=0 kvh=0:",
      [[round(float(lse[sp, 0, 0, g, 0]), 4) for g in range(4)] for sp in range(splits)])
print("published l per split, b=0 kvh=0:",
      [[round(float(lse[sp, 0, 0, g, 1]), 2) for g in range(4)] for sp in range(splits)])
ext.combine(o_scratch.data_ptr(), lse.data_ptr(), o.data_ptr(), B, HKV, GQ, D, splits, stream)
torch.cuda.synchronize()

# reference
kd = torch.zeros(B, S, HKV, D, device="cuda", dtype=torch.float32)
vd = torch.zeros(B, S, HKV, D, device="cuda", dtype=torch.float32)
for b in range(B):
    for s in range(S):
        blk = int(bt[b, s // PS]); slot = s % PS
        kd[b, s] = k[blk, slot].float(); vd[b, s] = v[blk, slot].float()
kf = kd.permute(0, 2, 1, 3); vf = vd.permute(0, 2, 1, 3)
qf = q.float().view(B, HKV, GQ, D)
sc = torch.einsum("bkgd,bksd->bkgs", qf, kf) * scale
pr = sc.softmax(-1)
ref = torch.einsum("bkgs,bksd->bkgd", pr, vf).reshape(B, HQ, D)
print("final max err vs reference:", (o.float() - ref).abs().max().item())
# recompute the merge in python from the published values
m_pub = lse[..., 0].float()      # [splits, B, HKV, GQ]
l_pub = lse[..., 1].float()
M = m_pub.max(dim=0).values.unsqueeze(0)      # [1, B, HKV, HQ]
w = torch.exp2(m_pub - M)
num = (o_scratch * w.unsqueeze(-1)).sum(0)
den = (l_pub * w).sum(0).unsqueeze(-1)
merged = (num / den.clamp(min=1e-30)).reshape(B, HKV * GQ, D)
print('python merge vs reference  :', (merged.reshape(B, HQ, D) - ref).abs().max().item())
print('python merge vs kernel out :', (merged.reshape(B, HQ, D) - o.float()).abs().max().item())
print('kernel out vs reference    :', (o.float() - ref).abs().max().item())

tiles = S // 16
tps = (tiles + splits - 1) // splits
for sp in range(splits):
    lo, hi = sp * tps * 16, min(S, (sp + 1) * tps * 16)
    if lo >= hi:
        continue
    sub = sc[..., lo:hi]
    m_ref = sub.max(-1).values
    l_ref = (sub - m_ref.unsqueeze(-1)).exp().sum(-1)
    got_m = lse[sp, :, :, :, 0].view(B, HKV, GQ).float() * 0.6931471805599453
    got_l = lse[sp, :, :, :, 1].view(B, HKV, GQ).float()
    print("split %d keys[%d:%d]  m err %.3e  l err %.3e" % (
        sp, lo, hi, (got_m - m_ref).abs().max().item(),
        (got_l - l_ref).abs().max().item()))
    praw = torch.einsum("bkgs,bksd->bkgd", (sub - m_ref.unsqueeze(-1)).exp(), vf[..., lo:hi, :])
    got_o = o_scratch[sp].view(B, HKV, GQ, D).float()
    print("          partial O err %.3e  |partial| %.4f" % (
        (got_o - praw).abs().max().item(), praw.abs().max().item()))
