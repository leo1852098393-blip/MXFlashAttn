# C500 Runtime Diagnostic Record

Date: 2026-10-20

This record separates observed facts from hypotheses. No MXFlashAttn benchmark
was launched while MACA could not enumerate a device.

## Observed on the instance

- `mx-smi` reports one MetaX C500, 65536 MiB, driver `3.8.30`, MACA `3.5.3.20`.
- The container has `/dev/mxcd` and `/dev/dri/renderD130`; both could be opened
  by the root user.
- The device cgroup allowed character devices `504:0` and `226:130`.
- `/dev/dri/renderD130` resolves to PCI BDF `0000:10:00.0`, vendor `0x9999`,
  device `0x4001`.
- `mcGetDeviceCount` from `/opt/maca/lib/libmcruntime.so` returned error 100,
  whose runtime string is `no MACA-capable device is detected`.
- PyTorch `2.8.0+metax3.5.3.9` consequently reports no CUDA-compatible device.
- The remote workspace and model directories existed during inspection.
- The last attempted SSH login was rejected. Remote state has not been rechecked
  since that authentication failure.

## Interpretation

The official MetaX container guide documents passing `/dev/mxcd`, `/dev/dri`,
and the `video` group. The observed instance exposes the compute node and one
DRM render node, so a completely absent device mapping is not established.
However, the existence of those paths alone does not prove that the correct
GPU's full device set, permissions, driver/runtime interface, or supported
container image is present.

This is an infrastructure/runtime enumeration failure, not evidence of an
MXFlashAttn kernel defect. It is also not yet proven that restarting the
instance will fix it.

## Platform-side checks

Ask the provider to verify, from the host and the running container:

1. Host `mx-smi -L` and container `mx-smi -L` refer to the same C500 PCI BDF.
2. The GPU's BDF maps to the correct `/dev/dri/cardN` and `/dev/dri/renderDN`
   nodes, and all required nodes are passed through, not only one render node.
3. The container has `/dev/mxcd`, the mapped DRM nodes, and the `video` group
   with usable permissions.
4. Host driver `3.8.30`, MACA `3.5.3.20`, and the installed MetaX PyTorch wheel
   are a supported combination for this container image.
5. A minimal vendor-container test succeeds:

   ```bash
   python -c 'import torch; print(torch.cuda.is_available(), torch.cuda.device_count()); print(torch.ones(2, device="cuda"))'
   ```

6. If a fresh supported container enumerates the device but the current one does
   not, the issue is specific to the current container/runtime setup. If both
   fail while host `mx-smi` succeeds, investigate host driver/runtime attachment.

Do not add undocumented device nodes or privileged flags blindly. The platform
operator should confirm the exact supported container launch configuration.

## Resume gate

After SSH access is restored, run `scripts/c500_preflight.py`. Start any paid
benchmark only after its result confirms both a successful MACA runtime device
count and `torch.cuda.device_count() >= 1`.
