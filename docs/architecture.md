# Architecture

Culkan runs CUDA and Vulkan at the same time on one NVIDIA GPU. Without it, the GPU takes turns:
CUDA and Vulkan each have a *context*, and the GPU runs one context at a time.

Culkan does two things. Each can be switched on without the other.

- **Sharing** puts CUDA's work into Vulkan's context, so the GPU can run both at once.
- **Partitioning** limits how much of the GPU CUDA may use while Vulkan renders.

Neither the program nor NVIDIA's driver has to change. Culkan is a library that is loaded into the
program. It watches the calls that CUDA and Vulkan make into NVIDIA's kernel driver, and changes a
few of them. It does not need root.

This document is about the inside of Culkan. The [README](../README.md) says how to use it, and on which GPUs it has
been tested.

## Terms

| Term | Meaning |
|---|---|
| GPC, TPC, SM | The building blocks of the GPU. A GPC contains several TPCs, and a TPC contains two SMs, which do the computing. An RTX 4090 has 64 TPCs in 11 GPCs. |
| Channel | A queue of commands for the GPU. |
| Channel group (TSG) | The channels that belong to one context. |
| Subcontext | A part of a context with its own address space. CUDA gets one in Vulkan's context, so each side keeps its own memory. |
| Async compute | Compute work that Vulkan can run beside its graphics work. It has channels of its own, which Vulkan's driver sets up even if the program does not use them. |

## The parts

```
   CUDA, Vulkan                               the program, the culkan tool
        │ ioctl(), close()                                │ C API
        ▼                                                 │
   platform/linux     who is calling?                     │
        │                                                 │
        ▼                                                 ▼
   drivers/rm         what does the call   ◄────────►   core     what should happen?
   drivers/nvgpu      mean, and must it                   │
        │             change?                             ▼
        ▼                                               arch     what can this GPU do?
   NVIDIA's kernel driver
```

| Folder | Contents |
|---|---|
| `include/culkan` | The C API, for programs that want to change the split or read the status |
| `src/core` | Decides what should happen: settings, sharing, partitioning, status |
| `src/arch` | Knows the GPUs: a table of chips, which quotas they can use, and the GPU commands that set them |
| `src/drivers/rm` | The backend for desktop and server GPUs |
| `src/drivers/nvgpu` | The backend for Jetson |
| `src/platform/linux` | The hooks for `ioctl()` and `close()`, and the system calls that the backends need |
| `src/ipc` | The control socket, through which the `culkan` tool talks to the library |
| `tools` | `culkan` starts programs and talks to them, `culkan-admin` works with the GPU's registers as root, and `culkan-record` writes down driver calls for the tests |

Three rules keep the parts apart:

1. **`core` and `arch` know nothing about drivers or operating systems.** They only use the C++
   standard library, so all decisions can be tested on any machine.
2. **A backend gets the whole call.** It is the only part of the library that knows a driver's data
   structures. The two backends have the same interface but different rules, because the two drivers
   work differently. They only share the rules for Culkan's own channel (`drivers/own_channel`).
3. **`core` decides, the backend acts.** A backend asks `core` whether CUDA should join, and reports
   what came of it. It never decides that by itself.

There are two interfaces. `core/driver.h` is what `core` needs from a backend, and
`platform/platform.h` is what a backend needs from the operating system. Tests replace either one.

## What happens to a call

1. The hook finds out which library made the call, by looking up the address it came from. It passes
   the call to the backend. (A tracer that hooks `ioctl()` too has to be loaded after Culkan, or all
   calls seem to come from there.)
2. The backend passes most calls on as they are. For the others it can change the arguments, answer
   the call itself, or make further calls of its own.
3. When the kernel driver has answered, the backend puts changed arguments back, because the caller
   may look at them again.
4. If the call succeeded, the backend remembers what was created or freed, and tells `core`.

## Sharing

A few rules are the same for every driver. They are in `core/sharing.h`:

- **Vulkan first.** CUDA can only join a graphics context that exists when CUDA starts. Its channels
  cannot be moved later. (Culkan cannot see when Vulkan's driver is done with a new device. If CUDA joins a moment
  earlier, because it starts in another thread, both set up the GPU at once. In about one of 400 tries, the GPU then
  rejected one of CUDA's commands.)
- **All or nothing.** While one CUDA context runs on its own, new ones do too. The GPU has to switch
  contexts anyway then, and preparing a graphics context for sharing costs it a little. On desktop
  GPUs, a Vulkan device that is created in the meantime can never be shared.
- **Never worse than without Culkan.** If a step fails, CUDA runs in its own context.

So sharing on a GPU is in one of these states, which `culkan_get_status()` returns:

| State | Until |
|---|---|
| Waiting | CUDA's channels join (then *active*), or CUDA starts on its own (then *inactive*) |
| Active | Vulkan's device is destroyed (then *inactive*), or the CUDA context is (then *waiting*) |
| Inactive, with a reason | The CUDA context that runs on its own is destroyed (then *waiting*) |

### Desktop and server GPUs

This is what `drivers/rm` looks out for. Everything else passes through.

| Culkan sees | What it does | Why |
|---|---|---|
| Vulkan sets up an async compute channel | Remembers the channel group as the context that CUDA can join | Only this group is set up for graphics and compute at once |
| Vulkan asks for its depth-culling data (zcull) to be saved when the GPU switches contexts | Asks for it to be dropped instead | The driver expects the save buffer in the address space of every subcontext. CUDA's does not have it, so the GPU would fault |
| CUDA creates a subcontext in a group of its own | Creates it in Vulkan's group. It keeps CUDA's address space | This is what makes CUDA share |
| | Maps Vulkan's *switch buffer* for CUDA, at the same address | On some chips the GPU saves state there whenever it switches subcontexts, and would fault without it |
| CUDA creates a channel in that subcontext | Creates it in Vulkan's group, on the second hardware queue | Graphics uses the first one, and one queue cannot run both at once |
| CUDA starts its own group | Starts CUDA's channels one by one | The group is empty |
| CUDA selects how its group can be interrupted | Reports success, without asking the driver | The driver would refuse, because the group is empty, and CUDA would give up |
| CUDA frees its subcontext, because its context is destroyed | Takes the GPU's macro engine out of it first | The GPU could fault later, as explained below |
| Vulkan frees something in a context that CUDA has joined, because its device is destroyed | Makes the macro engine drop its state from now on | The same |
| CUDA gives up its address space after that | Removes the switch buffer from it | The driver drops the mapping, so the next CUDA context needs a new one |
| CUDA or Vulkan frees something or closes a file | Forgets it, and tells `core` if a context is gone | New objects can get the same numbers |

### When one side ends

The *macro engine* (NVIDIA calls it MME) is a small processor in the GPU that Vulkan's driver and CUDA
use for some of their commands. It stays in the subcontext in which it was used last. When it is used in
another one, it first saves its state, and it does so in the address space of the old one. This is what
the switch buffer is for.

Vulkan's driver uses the macro engine for async compute. CUDA, as far as we have seen, only uses it to clear small
amounts of memory (4 KiB, but not 16). If the side that has used it last ends, there is no memory any more at the
address of the switch buffer. When the other side uses the engine the next time, the GPU faults, and the program loses
its Vulkan device or its CUDA context. (On an Orin, CUDA does not seem to use the engine at all. But a single command
for it is enough to cause the same fault there, so Culkan does not rely on that.)

So when one side ends, Culkan first sends a command on a channel of its own, and waits until the GPU has run it:

- **If it is a subcontext of CUDA,** a memory barrier of the macro engine. It changes nothing else, but after that, the
  engine is in the subcontext of Culkan's channel. This one uses Vulkan's address space, where the switch buffer always
  exists.
- **If it is Vulkan, and CUDA stays in the context,** a command that makes the engine drop its state instead of saving
  it. CUDA does not need the state.

It is the same channel that sets the quota. If partitioning is off, it is only opened when it is needed for this.

Vulkan's driver could also do without the macro engine, if the environment variable `__GL_F42AD0` is 0. Culkan
would then need neither the switch buffer nor any of this. But the driver gets conditional rendering
(`VK_EXT_conditional_rendering`) wrong then. On an RTX 4090, it skips all such work on async compute queues.
On an Orin, the GPU hangs when it should skip some, on any queue, and the program loses its Vulkan device.

### Jetson

Jetson's driver has the same concepts, but every channel, group and address space is an open file.
So joining takes one step: when CUDA binds a channel to its group, `drivers/nvgpu` binds it to
Vulkan's group instead, in a subcontext with CUDA's address space. The rest is as described above: Culkan
drops the depth-culling data, maps the switch buffer for CUDA, tells CUDA that it can interrupt its kernels,
and takes care of the macro engine when one side ends. Four things are different from desktop GPUs:

- **CUDA and Vulkan call through the same library.** So the backend tells them apart by what they do:
  only Vulkan sets up depth culling, and only CUDA has groups for compute work alone.
- **Copy channels stay behind.** All channels of a group must be on the same run list. CUDA's copy
  channels are on others, so they keep their own groups.
- **CUDA's calls about its cache go to Vulkan's group,** because its own is empty.
- **The switch buffer looks like any other memory.** On desktop GPUs, Vulkan's driver says that it is the
  owner. On Jetson, only the size is known. But the driver always maps the buffer right before it creates the
  group for async compute work, so Culkan takes the last memory of that size. If the program has no queue
  for async compute, there is no such buffer, and CUDA shares without one.

### What sharing costs

- The GPU does not keep Vulkan's depth-culling data when it switches to another program and back.
- A CUDA kernel cannot be interrupted between two instructions, which matters to debuggers.
- Vulkan's own async compute work does not run in the same SMs as its graphics work any more, although the
  driver would choose that on most GPUs ("Modes and quotas").
- If CUDA's work crashes the GPU context, it takes Vulkan's work with it, because both are in it.
- Destroying a Vulkan device waits until the CUDA kernel that is running has ended. That is NVIDIA's driver, not
  Culkan. Usually, this takes no time that anyone would notice, but some kernels run for seconds.
- If a program is killed in the middle of its work while another program uses the GPU too, the kernel log
  often shows an error for the killed one (Xid 13). A half-finished CUDA kernel then runs on for a moment
  after its memory is gone. The other program does not notice.

## Partitioning

### Modes and quotas

The GPU can run graphics and compute work together in two ways. In **intra-SM** mode, an SM can run
both. In **inter-SM** mode, each TPC runs one or the other, and a **quota** limits how many TPCs
compute work gets.

Culkan uses inter-SM mode, unless the program asks for the other one with `culkan_set_mode()`. There are
two reasons besides the quotas, which only work in this mode:

- In intra-SM mode, neither side has a share that it can count on. Usually graphics comes first, and that
  can leave next to nothing for CUDA. But a CUDA kernel with much shared memory can also slow graphics
  down a lot.
- In intra-SM mode, compute work can only use 48 KiB of shared memory per block. A CUDA kernel that uses
  more crashes the context, on an RTX 4090 as well as on an Orin. CUDA itself needs 1 KiB of that, so 47 KiB
  are left for the program. Many libraries have larger kernels. In inter-SM mode, CUDA can use as much as
  without Culkan.

About quotas:

- By default, the quota only counts while there is graphics work. In between, CUDA can use every
  TPC. With `culkan_set_cap(CULKAN_CAP_ALWAYS)` it counts all the time. CUDA then gets less done,
  but a new frame never has to wait until CUDA has cleared the TPCs, so there are fewer long frames.
- Every GPC keeps at least one TPC for graphics. The GPU would hang otherwise.
- A **balanced** quota leaves graphics the same number of TPCs in every GPC. The GPU divides
  rendering evenly between GPCs, so with other quotas one GPC finishes last and holds up the frame.
  One TPC more than a balanced quota can make both sides slower. In a test on an A800, a frame took 13.9 ms
  with 12 TPCs for CUDA, and 15.5 ms with 13. CUDA then got 16% less done, because less time was left between
  the frames.
- `culkan_set_quota()` uses the number it is given, balanced or not. A program that prefers a
  balanced quota passes the number through `culkan_balanced_quota()` first.

Partitioning is off until the program asks for a mode or a quota, or `CULKAN_QUOTA` is set. Until
someone asks for a quota, NVIDIA's own applies (22 TPCs on an RTX 4090, and 21 on an A800).

### How a setting reaches the GPU

Mode and quota are set by a few command words, which the GPU has to run in the graphics context. No
driver call does that. So the backend opens a small channel of its own in each graphics context, and
sends them itself. It needs no root, and everything it uses is in NVIDIA's public headers.

Vulkan's driver sets the quota to a default of its own while it creates a device, without a driver
call that we could see. And the GPU must not enter the context while the driver is changing it or
taking it apart. Four rules follow:

1. **Open** the channel when Vulkan has set up its first async compute channel in the context. If
   partitioning is switched on later, open it then.
2. **Send** the setting when it changes, whenever Vulkan creates an object, and when CUDA's channels
   start. On desktop GPUs, also send it whenever Vulkan maps memory. After creating a device, a program
   cannot render without allocating memory first, so its first frame already uses the quota. On Jetson,
   giving commands to the GPU is a driver call, so the first commands on each channel are the occasion
   there. If the GPU has not started with the last send yet, that one does the job, and no new one is
   needed.
3. **Keep quiet** while Vulkan's driver changes the context, after the GPU has run everything that was
   sent. On desktop GPUs, the driver does that with the control calls numbered `0x208012xx`, and on
   Jetson when it sets up a channel.
4. **Close** the channel in the same way before Vulkan frees its first channel in the context, or the
   switch buffer.

All four are tied to driver calls, so Culkan needs no timer and no thread. A timer would even be
dangerous, because it could fire while the driver is changing the context, and the GPU would fault.

Sending a quota is cheap: the caller spends a few microseconds, and the GPU does not stop its work.
A mode is different, because the GPU first finishes what it has started. So the mode is only sent
the first time, when it changes, and when Vulkan's driver may have replaced it.

### Who else sets the mode

Vulkan's driver selects a mode by itself. On most GPUs it is intra-SM. Depending on the version, the
driver selects that when the program creates an async compute queue, or when it first uses one. Until
then, the GPU is in inter-SM mode, with the driver's own quota.

So before Vulkan starts, Culkan sets the environment variable `__GL_B9397F2F` to 0. The driver then
selects inter-SM mode when it sets up its queues, and stays with it. It reads the variable only once, when
the program creates its Vulkan instance. Culkan sets the variable as soon as it is loaded if CUDA is to
share the context, and otherwise when partitioning is switched on.

That is all as long as partitioning is off: Culkan then has no channel, and the driver's own quota counts.
With partitioning, Culkan also sends the mode itself. The program may have asked for intra-SM mode, or it
may have switched partitioning on when Vulkan was already running. In both cases, the mode has to come
after that of the driver:

- On desktop GPUs, every queue starts with a buffer of commands that was allocated while the device was
  created, and the driver frees that buffer when the GPU has run them. That is when Culkan sends its mode
  once more. Until then, the mode can be wrong for a few milliseconds. It also sends the mode when CUDA's
  channels start, because that is when it begins to matter.
- On Jetson, Culkan sees when Vulkan's driver gives the GPU commands, but not what they do. So it sends its
  mode again after the first ones on each channel. The GPU may run Culkan's commands before those, because
  they are on another channel. So Culkan also repeats them after some of Vulkan's next commands.

### Strict isolation

A quota keeps CUDA off the TPCs of graphics, but not graphics off the TPCs of CUDA. Vertex and pixel
work can still end up there. That is the default, and it needs no root.

It means that CUDA often gets less than its quota. As soon as a kernel ends, graphics uses its TPCs. The
next kernel starts a few microseconds later and gets the TPCs back, but it has to wait until graphics has
left them. That can take until the end of the draw. While a kernel runs, nobody takes its TPCs away. So
the shorter the kernels are and the longer the draws, the more CUDA loses.

`culkan-admin isolate` closes this gap. It runs as root next to the program, and sets a GPU register that
keeps graphics off the TPCs that the quota gives to CUDA. Which ones these are depends on the board, so it
first has to see a quota at work. When the quota changes, it follows. The program's graphics cannot use
these TPCs even while its CUDA side has nothing to do. Other programs, such as the desktop, can still use
all TPCs.

This is how much of its speed alone each side reached in a small benchmark. The scene has two large
draws per frame that keep the GPU busy with pixels, and each kernel takes less than 0.2 ms alone:

| GPU | Quota | CUDA, without and with isolation | Graphics, without and with isolation |
|---|---|---|---|
| Jetson AGX Orin | 4 of 8 TPCs | 5% → 52% | 94% → 50% |
| RTX 4090 | 20 of 64 TPCs | 6% → 35% | 92% → 67% |

The register must not change at any moment. For each context, the graphics engine has its own record of the
TPCs that graphics stays off. It only takes over a new value from the register when kernels finish on the
TPCs in question. If both do not agree when a context leaves the engine with a kernel that has not finished,
the GPU hangs, and after a few seconds the driver ends the program's work. We have seen this on an RTX 4090
and on a Jetson. It takes a second program that uses the GPU, because the contexts take turns on the engine
then. So `culkan-admin` makes each change in these steps:

1. It waits for a good moment. The turns of the contexts take about 1 ms each, and the change should come in
   the middle of a turn of this program, while CUDA has kernels on all TPCs in question.
2. It stops Host, the part of the GPU that gives contexts and work to the engine
   (`NV_RUNLIST_SCHED_DISABLE`), and changes the register. Both are in the same driver call, because the
   last kernels could end between two calls. And when another program creates or destroys a context, the
   driver for desktop GPUs lets Host go on. It can do that between two calls, but not during one.
3. It waits until the kernels have finished (`NV_PGRAPH_ACTIVITY0`). If the context had just left when the
   change came, the tool first lets Host go on for a moment, again and again, until it is back. (Just taking
   the change back is not enough. That has also led to hangs.)
4. Now another register shows which TPCs graphics really stays off. The tool makes the first one say the
   same, and lets Host go on. If the engine has not followed for all TPCs, it tries again.

For all programs, the GPU stands still until the kernels that are running at that moment have finished. In our
tests, this took 1 to 4 ms most of the time. A change also needs kernels of the program, and there must not be
a second program with Culkan:

- While the program pauses, the isolation stays as it is, until the program goes on or has ended.
- In intra-SM mode, the engine does not follow at all. If a program selects this mode while its TPCs are
  isolated, graphics stays off them until the program is back in inter-SM mode.
- One register cannot agree with the records of two such programs. So while a second program with Culkan
  uses the GPU for graphics, nothing changes. Other programs do not matter: CUDA has contexts of its own
  there, and async compute runs in intra-SM mode.
- In a container, the tool cannot notice such a second program if it runs in another one, because NVIDIA's
  driver leaves it out of the list of processes. So if several containers use a GPU with Culkan, the tool has
  to run outside of them.

If one of these is the case when the tool ends, it leaves the register as it is, and says so. Later,
`culkan-admin isolate --clear` can undo that.

Graphics only gets TPCs back when kernels finish on exactly these. So with a lower quota, the tool gives
CUDA the old one once more, just for the moment of the change. It usually takes 0.02 to 0.1 s until a higher
quota is isolated, and 0.04 to 0.2 s for a lower one. If kernels or draws take many milliseconds, and other
programs use the GPU as well, it can take about a second.

GPUs before Ampere stop Host in another way, which the tool does not know. So it changes the register at any
moment there. We have not tested this. It could hang the GPU if another program uses it, too.

Two more things are different on Jetson:

- When the GPU has nothing to do, it goes to sleep and forgets the register. So `culkan-admin` keeps the
  GPU awake while it runs, which takes more power.
- The driver only gives access to registers from a list, and ours are not in there. A setting of the driver
  (`allow_all`) lifts this limit. But every program that creates a graphics context while it is on can use all
  registers from then on, if it knows how. So `culkan-admin` only switches it on for each access. That is
  still about 1% of the time while it runs, so only use it if you trust all programs that can use the GPU.

## Several GPUs

Culkan keeps a record for each GPU that the program uses (`core/gpu.h`). CUDA only joins a graphics
context on the same GPU. All GPUs get the same quota request, and each follows it as far as it can.

A GPU counts as used once CUDA creates a context or the program creates a Vulkan device on it. Opening
it is not enough, because CUDA opens every GPU in the machine, even those hidden by
`CUDA_VISIBLE_DEVICES`. A Jetson has only one GPU, which counts as soon as the program asks about it.

The kernel driver and the file system number GPUs differently. To find the right `/dev/nvidia<N>`,
`drivers/rm` asks for the list of cards, which gives N and an id for each (`NV_ESC_CARD_INFO`). Then
it asks which of the driver's numbers belongs to that id (`NV0000_CTRL_CMD_GPU_GET_ID_INFO_V2`).
Neither needs root.

So far, several GPUs have only been simulated in the tests.

## Driver versions

The data structures of the kernel driver change now and then. Culkan asks the driver for its version
(`NV_ESC_CHECK_VERSION_STR`), and `drivers/rm/structures.h` describes the differences. Since version
535, five of the structures that Culkan uses have changed:

| Structure | Used to | Changed in |
|---|---|---|
| `UVM_MAP_EXTERNAL_ALLOCATION_PARAMS` | map the switch buffer for CUDA | 550.40.53 |
| `NVA06F_CTRL_GPFIFO_SCHEDULE_PARAMS` | start a channel | 575 |
| `NVOS46_PARAMETERS` | map memory for the GPU | 580 |
| `UVM_FREE_PARAMS` | remove the switch buffer again | 590 |
| `NV_CHANNEL_ALLOC_PARAMS` | create a channel | 610 |

Some calls do not tell the driver how large a structure is, such as all those to `nvidia-uvm`. The
driver then uses as many bytes as its own version of the structure has. So Culkan leaves room behind
these, filled with zeros, in case a newer version has added fields.

Older versions than 535 are not supported. A version that is newer than any we know is treated like
the newest one we know, with a line in the log. If that is wrong, the driver rejects a step, and the
program runs as it would without Culkan.

The experiments of the ASPLOS'27 paper ran on 610.43.02 (RTX 4090), 610.57.04 (A800) and 540.4.0
(Jetson AGX Orin).

## Threads, fork and exit

- **Threads.** Programs make driver calls from many threads at once. Every class in `core` can be
  used from any thread, and never calls another part while it holds a lock. A backend holds no lock
  while a call of the program is in the kernel driver, except to keep Culkan's channel quiet. Its own
  calls for that channel and for the switch buffer have locks of their own.
- **Sending in order.** A backend must read the setting while it holds the lock of its channel. If
  it read the setting first, an old quota could overtake a newer one.
- **No threads of our own,** except one that listens on the control socket, if there is one.
- **Fork.** The child of a `fork()` gets a new session when it first needs one. It must not use its
  parent's: another thread may have held a lock there, and Culkan's channels are the parent's. CUDA and
  Vulkan do not work in such a child either.
- **Threads that end.** A program can cancel a thread in the middle of a driver call. The thread then
  ends when it leaves Culkan's hook.
- **Signals.** A signal handler can interrupt a thread in the middle of Culkan's work, and close a
  file, for example. The thread may hold a lock that the backend would need then. So the hook passes
  such a call on and does not tell the backend.
- **Exit.** Culkan's objects are never destroyed, because CUDA and Vulkan still make driver calls
  while the program exits.
- **C++ runtime.** `libculkan.so` contains its own copy, so it also loads into programs that come
  with an older one.

## Settings

All settings are environment variables, which the [README](../README.md#environment-variables) lists. `culkan run` only
sets these for the program that it starts. The other commands of the tool talk to a running program through its control
socket.

If a value is not understood, Culkan reports it and uses the default. With `CULKAN_LOG=info`, Culkan explains its
decisions, and with `debug` it also lists everything it sends to the GPU.

## Testing

- **Unit tests** cover `core` and `arch`. They need a C++ compiler and nothing else.
- **Recorded driver calls** cover the backends. `culkan-record` writes down every call that a program
  makes on a real GPU, with its arguments and results. A test plays them back through the backend,
  with a `Platform` that answers from the recording. So a change can be tested for all GPUs without
  having them. Simulated programs cover the rest, such as errors of the driver.
- **Tests of the whole** (`tests/whole`) load the real library into a program, play the recordings
  through its hooks, and use the `culkan` tool on it.
- **Hardware tests** (`tests/hardware`) need a real GPU, so they are only built on request. CUDA and Vulkan start and
  end there in many orders, and both have to deliver the right results. To find out whether a quota works, a kernel
  writes down on which SMs its blocks run. With root, the tests also cover `culkan-admin`.
  [CONTRIBUTING.md](../CONTRIBUTING.md#testing-on-a-real-gpu) says how to run them.

A program can cause a GPU fault and still exit normally. So the hardware tests also look for new lines in the kernel
log. If you try something by hand, do the same. On desktop and server GPUs, these lines contain `Xid` and the number of
the process. On Jetson, they contain `nvgpu`.

## Extending Culkan

**A new GPU** needs a row in `arch/chip.cpp`. Untested chips of the Turing, Ampere and Ada
generations use the row of their generation until they have their own. On Hopper and Blackwell,
NVIDIA has removed the command that sets a quota from its public headers, so they are not supported.

**A new kernel driver** needs a folder in `src/drivers` with a class that implements `Driver`. The
existing backends are divided like this:

| File | Contents |
|---|---|
| `structures.h` | The arguments of the driver's calls, and how they differ between versions |
| `objects` | What CUDA and Vulkan have created so far: which GPU, group and context does a channel belong to? |
| `driver` | The class itself: understands each call and applies the rules above |
| `calls` | The calls that Culkan makes by itself |
| `own_channel` | How to create Culkan's own channel in a graphics context, and how to give it commands |

`drivers/rm` has two more: `program_call.h` takes a call apart, and `address_spaces` maps the switch
buffer for CUDA.

`culkan-admin` has a smaller interface of its own for the kernel drivers: `Connection` describes a GPU,
reads and writes its registers, and finds the processes that use it.

**Windows** is not supported yet, and `src/platform/windows` only contains notes. There, driver calls
go through `D3DKMTEscape` instead of `ioctl()`. Two ways are open: intercepting them as on Linux, or
building on Compute in Graphics (CiG), which is NVIDIA's own way to put CUDA into a graphics context.
With CiG, programs have to be changed, and CUDA and graphics share one address space.
