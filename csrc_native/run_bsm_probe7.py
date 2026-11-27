"""Research-only driver for probe #7: the 8-byte bulk copy."""
import importlib.util
import os
import sys

import torch

SRC = os.path.dirname(os.path.abspath(__file__))


def load(name, so):
    spec = importlib.util.spec_from_file_location(name, os.path.join(SRC, so))
    ext = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ext)
    return ext


probe = load("mxbsmprobe", "mxbsmprobe.so")
dev = "cuda"
stream = torch.cuda.current_stream().cuda_stream

# 64 lanes x 8 bytes, every word distinct
src = torch.arange(1, 129, device=dev, dtype=torch.int32) * 0x01010101
src = src.view(torch.int32)
dump = torch.zeros(4096 // 4, device=dev, dtype=torch.int32)

for mode, name in ((0, "landing"), (1, "predicate"), (2, "multi")):
    dump.fill_(0)
    probe.landing64(src.data_ptr(), dump.data_ptr(), 1, mode, stream)
    torch.cuda.synchronize()
    words = dump.view(torch.int32).cpu().tolist()
    print(f"[{name}] mode={mode}", flush=True)
    if mode == 0:
        # where did each lane's 2 words land?
        for lane in (0, 1, 15, 16, 31, 32, 63):
            pat = int(src[lane * 2].item())
            found = [i for i, w in enumerate(words) if w == pat]
            print(f"   lane {lane:2d} pattern {pat:#010x} landed at byte offsets "
                  f"{[f * 4 for f in found]}", flush=True)
        print(f"   bytes 512..1024: "
              f"{'DEADBEEF preserved' if all(w == 0xDEADBEEF for w in words[128:256]) else 'OVERWRITTEN'}",
              flush=True)
        print(f"   bytes 0..64 as words: {[hex(w) for w in words[:16]]}", flush=True)
    elif mode == 1:
        pat = int(src[3 * 2].item())
        found = [i for i, w in enumerate(words) if w == pat]
        print(f"   false-predicate lane 3 pattern {pat:#010x} found at {found}", flush=True)
        print(f"   bytes 24..32 as words: {[hex(w) for w in words[6:8]]}", flush=True)
    else:
        for j in range(4):
            pat = int(src[0].item())
            found = [i for i, w in enumerate(words) if w == pat]
            print(f"   instruction {j}: pattern {pat:#010x} at byte offsets {[f * 4 for f in found]}",
                  flush=True)
        print(f"   bytes 512..1024: "
              f"{'DEADBEEF preserved' if all(w == 0xDEADBEEF for w in words[128:256]) else 'OVERWRITTEN'}",
              flush=True)
print("PROBE7-DONE", flush=True)
