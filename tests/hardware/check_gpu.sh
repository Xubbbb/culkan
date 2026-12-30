#!/bin/bash
# Runs a test, and also fails if the kernel log has a new error of the GPU afterwards. A program can cause one and still
# end normally.

# Other people may use the other GPUs of this computer. nvidia-smi says 00000000:37:00.0, and the kernel log 0000:37:00.
gpu=$(nvidia-smi --id="${CULKAN_TEST_GPU:-0}" --query-gpu=pci.bus_id --format=csv,noheader 2> /dev/null)
gpu=$(sed -E 's/^0000(.*)\.0$/\1/' <<< "${gpu,,}")
gpu_errors() { { dmesg || sudo -n dmesg; } 2> /dev/null | grep -E "NVRM: Xid \(PCI:${gpu:-.*}\)|nvgpu.*ERR"; }

before=$(gpu_errors)
"$@"
status=$?
new=$(diff <(echo "$before") <(gpu_errors) | sed -n 's/^> //p')
if [ -n "$new" ]; then
    printf 'The kernel log has new errors of the GPU:\n%s\n' "$new"
    exit 1
fi
exit $status
