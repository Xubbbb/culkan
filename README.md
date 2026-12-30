# Culkan

Culkan runs CUDA and Vulkan at the same time on one NVIDIA GPU.

Normally, the GPU takes turns between the two: while Vulkan renders, CUDA waits, and the other way round. That wastes
much of the GPU in programs that need both, such as simulators, VR applications, or games with a language model. With
Culkan, both run at once, and you decide how much of the GPU CUDA may use while Vulkan renders.

- **Nothing has to change:** neither your program, nor CUDA, nor NVIDIA's driver. Culkan is a library that is loaded
  into the program when it starts.
- **It does not need root.**
- **The split can change at any time,** while the program is running.

If something does not fit, CUDA runs as it would without Culkan, and Culkan tells you why.

## Supported GPUs

Culkan needs Linux, and CUDA and Vulkan have to be in the same process.

| GPU | Driver | Status |
|---|---|---|
| GeForce RTX 4090 | 610.43.02 | Tested |
| A800 | 610.57.04 | Tested |
| Jetson AGX Orin | Jetson Linux 36.4 (540.4.0) | Tested |
| A100 | 535 or newer | Should work, because it has the same chip as the A800. But nobody has tried it |
| Other Turing, Ampere and Ada GPUs | 535 or newer | Should work, but nobody has tried it |
| Hopper, Blackwell | | Not supported. NVIDIA has removed the quotas that Culkan uses |

If you try one that has not been tested, please [tell us](CONTRIBUTING.md) how it went.

## Build

You need CMake 3.18, and GCC 11 or Clang 18, or newer versions. The CUDA toolkit and the Vulkan SDK are not needed.

```bash
cmake -B build
cmake --build build -j
sudo cmake --install build
```

The last step is optional. The tools also work in the build folder, such as `build/tools/culkan/culkan`.

## Quick start

Start your program with `culkan run`:

```bash
culkan run ./program                # CUDA and Vulkan share the GPU
culkan run --quota 20 ./program     # and CUDA gets at most 20 TPCs while the GPU renders
```

TPCs are the parts of the GPU that do the computing. An RTX 4090 has 64 of them, and a Jetson AGX Orin has 8.

While the program is running, you can change the quota from another terminal:

```console
$ culkan set-quota 31
program (process 4711)

GPU           AD102 at 0000:01:00.0, with 64 TPCs in 11 GPCs
Sharing       active: CUDA runs in Vulkan's context, with 8 channels
Partitioning  active: the GPU has confirmed the settings below
Mode          inter-sm: CUDA's work runs in TPCs of its own
Quota         31 TPCs while the GPU also renders
```

`culkan status` shows this without changing anything, and `culkan --help` lists all commands.

### Environment variables

You can also do without the tool:

```bash
LD_PRELOAD=/usr/local/lib/libculkan.so CULKAN_QUOTA=20 ./program
```

| Variable | Values | Default |
|---|---|---|
| `CULKAN_SHARE` | `1` or `0`: should CUDA share the GPU with Vulkan? | `1` |
| `CULKAN_QUOTA` | The number of TPCs that CUDA gets at most, or `off` | `off` |
| `CULKAN_CAP` | When does the quota count? `beside-graphics` or `always` | `beside-graphics` |
| `CULKAN_LOG` | `off`, `error`, `info` or `debug`. The log goes to stderr | `error` |
| `CULKAN_SOCKET` | A path through which the `culkan` tool can reach the program. `%p` in it stands for the number of the process | none |

### From your own program

A program can also change the quota itself, or find out what Culkan is doing. All functions are in
[`culkan.h`](include/culkan/culkan.h):

```c
#include <culkan/culkan.h>

culkan_set_quota(20); /* works at any time and in any thread */

culkan_status_t status;
culkan_get_status(0, &status); /* of the first GPU that the program uses */
if (status.sharing != CULKAN_ACTIVE)
    printf("CUDA does not share: %s\n", culkan_explain(status.sharing_reason));
```

Link it with `-lculkan`, and still start it with `culkan run`.

## Good to know

- **Create the Vulkan device before CUDA starts.** If CUDA is first, it runs on its own, and `culkan status` says so.
  Do not start both at the same moment in two threads. In rare cases, that can crash their work on the GPU.
- **Some quotas are better than others.** The GPU divides rendering evenly between groups of TPCs, the GPCs. So frames
  are fastest with a *balanced* quota, which leaves graphics the same number of TPCs in each of them. These are 9, 20,
  31, 42 and 53 on an RTX 4090, and 5, 12, 19, 26, 33, 40 and 47 on an A800. For other GPUs, `culkan_balanced_quota()`
  finds them.
- **A quota is a limit, not a promise.** While the GPU renders, CUDA often gets less. Strict isolation changes that.
- **If CUDA's work crashes the GPU, Vulkan's work is lost, too,** because both share one context. The rest of the small
  print is in [What sharing costs](docs/architecture.md#what-sharing-costs).

## Strict isolation

A quota keeps CUDA away from the TPCs of graphics, but not graphics away from those of CUDA. As soon as a CUDA kernel
ends, graphics can move in, and the next kernel has to wait. `culkan-admin` prevents that with a register of the GPU. So
it needs root, and it runs next to your program for as long as you want this:

```bash
sudo culkan-admin isolate    # until you press Ctrl+C
sudo culkan-admin verify     # checks that CUDA really gets as many TPCs as its quota says
```

In a small benchmark on an RTX 4090 with a quota of 20 TPCs, this raised CUDA from 6% to 35% of its speed alone, while
graphics fell from 92% to 67%. It helps most with short kernels and long draws.

Only one program with Culkan can be isolated at a time. On a Jetson, isolation has
[side effects](docs/architecture.md#strict-isolation) that you should know first.

In a container, root also needs the capabilities `SYS_ADMIN` and `SYS_PTRACE`, and `culkan-admin` only sees the programs
in this container. If other containers use the same GPU with Culkan, run it outside of them.

## More

- [docs/architecture.md](docs/architecture.md) explains how Culkan works inside, and how to extend it.
- [CONTRIBUTING.md](CONTRIBUTING.md) is for everyone who wants to report a problem or change something.

Culkan is licensed under the [Apache License 2.0](LICENSE).
