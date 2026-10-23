"""Cost model driver: ns per primitive on C500."""
import os, importlib.util, json, statistics, time
import torch
from local_paths import NATIVE_DIR

spec = importlib.util.spec_from_file_location(
    "mxmmacost", os.path.join(str(NATIVE_DIR), "mxmmacost.so"))
ext = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ext)
print("[cost] loaded", flush=True)

KINDS = {
    0: ("EMPTY", 1),
    1: ("MMA_CHAIN", 8),
    2: ("MMA_INDEP", 8),
    3: ("SHFL_X16", 4),
    4: ("SHFL_UP16", 4),
    5: ("SHFL_BC16", 4),
    6: ("SHFL_X64", 4),
    7: ("EXP2", 4),
    8: ("FMA256", 256),
    9: ("SMEM_ROW", 8),
    10: ("SMEM_COL", 32),
}

out = torch.zeros(4096, device="cuda", dtype=torch.float32)
stream = torch.cuda.current_stream().cuda_stream
results = {}
for blocks in (1, 128, 512):
    for kind, (name, per_iter) in KINDS.items():
        iters = 2000
        # warmup
        for _ in range(3):
            ext.run(kind, out.data_ptr(), iters, blocks, stream, 8192)
        torch.cuda.synchronize()
        samples = []
        for _ in range(7):
            s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
            s.record(); ext.run(kind, out.data_ptr(), iters, blocks, stream, 8192); e.record()
            torch.cuda.synchronize()
            samples.append(s.elapsed_time(e))  # milliseconds (MACA/torch event unit)
        med = statistics.median(samples)
        ns_per_unit = med * 1e6 / (iters * per_iter)
        results.setdefault(name, {})[f"blocks{blocks}"] = round(ns_per_unit, 4)
        print("blocks=%-4d %-11s %10.3f ns/unit   (total %.3f ms)" % (
            blocks, name, ns_per_unit, med), flush=True)

print(json.dumps(results, indent=2), flush=True)
with open("artifacts/mma_cost_model.json", "w", encoding="utf-8") as fh:
    json.dump(results, fh, indent=2)
print("WROTE artifacts/mma_cost_model.json", flush=True)
