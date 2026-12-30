# Contributing to Culkan

Reports from GPUs that we do not have are as welcome as code.

## Reporting a problem

Please tell us:

- your GPU, and the version of its driver (`nvidia-smi`, or `cat /etc/nv_tegra_release` on a Jetson)
- what the program does with CUDA and Vulkan, and whether it also fails with `culkan run --no-share`
- what Culkan says: `culkan status`, and the output of `culkan run --log info ./program`
- new lines in the kernel log that contain `Xid` or `nvgpu` (`sudo dmesg`)

## Building and testing

```bash
cmake -B build
cmake --build build -j
cd build && ctest -j 8 --output-on-failure
```

These tests need no GPU. They play back driver calls that were recorded on real GPUs, so you can also change the code
for a GPU that you do not have. CI runs them with several versions of GCC and Clang, on x86-64 and on Arm, and with
sanitizers. It treats warnings as errors.

[docs/architecture.md](docs/architecture.md) explains the parts of Culkan and the rules that keep them apart. Please
read "The parts" before you add something, and "Extending Culkan" if you want to support another GPU or driver.

## Testing on a real GPU

Some mistakes only show on a real GPU. If you change what Culkan asks of the driver or the GPU, please also run these
tests. They need the CUDA toolkit, the Vulkan headers and loader, and `glslangValidator` (on Ubuntu, `libvulkan-dev` and
`glslang-tools`).

```bash
cmake -B build -DCULKAN_HARDWARE_TESTS=ON
cmake --build build -j
sudo -v
cd build && ctest -L hardware --output-on-failure
```

This takes about a minute. Each test runs with four settings, which are part of its name: `off`, `share`, `quota` and
`share_and_quota`. If it also fails with `off`, Culkan is not the reason.

- **Do not run them while others need the GPU.** A mistake can stop the GPU for some seconds and end other programs that
  use it, such as the desktop.
- **Some of them need root,** for `culkan-admin` and to look for errors in the kernel log. They call `sudo` themselves,
  and `sudo -v` asks for your password beforehand. Without root, add `-LE root`. But then nobody notices if the GPU
  reports an error, because the program often goes on as if nothing had happened. In a container, root also needs the
  capabilities `SYS_ADMIN` and `SYS_PTRACE` for `culkan-admin`, and `SYSLOG` for the kernel log.
- **If there are several GPUs,** the first one is tested. `CULKAN_TEST_GPU=2` selects another one, with its number in
  `nvidia-smi`.

## Recording driver calls

If Culkan does not work with your driver, a recording helps us most, because we can turn it into a test:

```bash
culkan-record -o recording.txt ./program
```

A small program is best: one that creates a Vulkan device and a CUDA context, uses both, and ends. The recording has
neither the id of your GPU nor the names of processes in it. But it begins with the command, so have a look at the first
lines before you send it.

## Style

- Write code like the code around it. Lines have up to 120 characters.
- Names and comments use plain words. Comments say why something is there, and explain what cannot be seen in the code,
  such as how a driver behaves.
- Refer only to public sources, such as NVIDIA's
  [open-gpu-kernel-modules](https://github.com/NVIDIA/open-gpu-kernel-modules) and
  [open-gpu-doc](https://github.com/NVIDIA/open-gpu-doc).
- A bug fix comes with a test that fails without it.
- The library uses nothing but the C++ standard library and Linux, and it never needs root. What needs root belongs in
  `tools/culkan-admin`.

## Pull requests

Keep them small, with one topic each. Say what you have tested, and on which GPU and driver. The first line of a commit
message says what the commit does ("Fix a data race in ..."), and the text below says why.

Your contribution is licensed under the [Apache License 2.0](LICENSE), like the rest of Culkan.
