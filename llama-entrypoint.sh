#!/bin/sh
set -eu

# Prefer an injected host driver over the CUDA link-time stub. The stub remains
# available last so the CUDA-enabled binary can also start in CPU-only pods.
if [ -r /usr/lib/wsl/lib/libcuda.so.1 ]; then
    export LD_LIBRARY_PATH="/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}"
elif [ -r /usr/lib/x86_64-linux-gnu/libcuda.so.1 ]; then
    export LD_LIBRARY_PATH="/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
elif [ -r /lib/x86_64-linux-gnu/libcuda.so.1 ]; then
    export LD_LIBRARY_PATH="/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
fi
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:/usr/local/lib/llama.cpp/stubs"
exec /usr/local/bin/llama-server "$@"
