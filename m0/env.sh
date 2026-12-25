# Source from the workspace containing deps/ and enjade/.
export SILR_ROOT="$PWD"
export CUDA_HOME="$SILR_ROOT/deps/sysroot/usr/local/cuda-13.0"
export CUDA_PATH="$CUDA_HOME" CUDACXX="$CUDA_HOME/bin/nvcc"
export VIRTUAL_ENV="$SILR_ROOT/enjade/.build-env"
export PATH="$VIRTUAL_ENV/bin:$CUDA_HOME/bin:$SILR_ROOT/deps/sysroot/usr/bin:$SILR_ROOT/deps/bootstrap/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$SILR_ROOT/deps/sysroot/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export UV_PYTHON_INSTALL_DIR="$SILR_ROOT/deps/python" UV_CACHE_DIR="$SILR_ROOT/deps/uv-cache"
export PYTHONNOUSERSITE=1
unset PYTHONPATH PYTHONHOME VERTEX_NATIVE_DIR VERTEX_KERNEL_LIBRARY PYTHONOPTIMIZE
