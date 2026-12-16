#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
for command in python3 git g++; do
  command -v "$command" >/dev/null || { echo "Missing prerequisite: $command"; exit 1; }
done
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade 'pip==26.2.1'
.venv/bin/python -m pip install 'torch==2.6.0' --index-url https://download.pytorch.org/whl/cu124
.venv/bin/python -m pip install -r requirements.lock
.venv/bin/python -c 'import torch; assert torch.cuda.is_available(), "CUDA GPU unavailable"'
.venv/bin/python scripts/install_cuda.py
export CUDA_HOME="$PWD/.cuda"
export PATH="$CUDA_HOME/bin:$PATH"
export CPATH="$(.venv/bin/python -c 'import site,pathlib; print(":".join(str(p) for s in site.getsitepackages() for p in pathlib.Path(s,"nvidia").glob("*/include")))')"
export TORCH_CUDA_ARCH_LIST="$(.venv/bin/python -c 'import torch; print(";".join(sorted({"%d.%d" % torch.cuda.get_device_capability(i) for i in range(torch.cuda.device_count())})))')"
export MAX_JOBS="${MAX_JOBS:-4}"
export TCNN_CUDA_ARCHITECTURES="$(.venv/bin/python -c 'import torch; print(";".join(sorted({"%d%d" % torch.cuda.get_device_capability(i) for i in range(torch.cuda.device_count())})))')"
.venv/bin/python -m pip install --no-build-isolation 'git+https://github.com/NVlabs/tiny-cuda-nn.git@db4f835b3b44bd451fdae00a74467add3b280cb5#subdirectory=bindings/torch'
.venv/bin/python scripts/check_environment.py
printf '\nSetup complete. Run: bash demo.sh\n'
