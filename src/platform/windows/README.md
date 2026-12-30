# Windows

Windows is not supported yet, so this folder contains no code. There are two ways to do it, and both are
still open:

- **Intercept the driver calls, as on Linux.** Programs on Windows call the kernel driver through the
  Windows display driver model (WDDM). NVIDIA's own requests travel inside `D3DKMTEscape` calls, and they
  carry the same structures as `ioctl()` on Linux. So most of `drivers/rm` could be used again.
- **Build on Compute in Graphics (CiG).** This is NVIDIA's own way to put CUDA into a graphics context.
  Programs have to be changed for it, and CUDA and graphics no longer have separate address spaces.
