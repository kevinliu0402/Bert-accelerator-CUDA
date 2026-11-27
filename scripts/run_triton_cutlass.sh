#!/usr/bin/env bash
# Runs the Triton and CUTLASS study end to end on a GPU machine (Colab T4 or any CUDA box):
# environment, hand-written CUDA baseline, CUTLASS build+bench, Triton tests+bench, summary.
# Usage (from the repo root): bash scripts/run_triton_cutlass.sh [DATA_DIR]
set -uo pipefail
DATA=${1:-data}
cd "$(dirname "$0")/.."
mkdir -p results/triton results/cutlass
cap=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d .)
ARCH=sm_${cap}
{
  nvidia-smi --query-gpu=name,compute_cap,driver_version,clocks.max.sm --format=csv,noheader
  nvcc --version | tail -1
  python -c "import torch, triton; print('torch', torch.__version__, 'cuda', torch.version.cuda, '| triton', triton.__version__)"
} | tee results/triton/env.txt

status=0
echo "== hand-written CUDA kernels (baseline from the same session)"
make ARCH=$ARCH bin/bench_gemm >/dev/null && ./bin/bench_gemm --csv results/triton/handwritten_cuda_gemm.csv \
  > results/triton/handwritten_cuda_gemm.log || status=1

echo "== CUTLASS"
[ -d third_party/cutlass ] || git clone -q --depth 1 https://github.com/NVIDIA/cutlass third_party/cutlass
git -C third_party/cutlass log -1 --format='cutlass %H %cs' | tee -a results/triton/env.txt
make ARCH=$ARCH cutlass 2>&1 | tee results/cutlass/cutlass_run.log
[ "${PIPESTATUS[0]}" -eq 0 ] || status=1

echo "== Triton correctness"
(cd torch_triton && python test_triton.py --data "../$DATA") 2>&1 | tee results/triton/test_log.txt
[ "${PIPESTATUS[0]}" -eq 0 ] || status=1

echo "== Triton benchmarks"
(cd torch_triton && python bench_triton.py --data "../$DATA" --out ../results/triton) 2>&1 | tee results/triton/bench_log.txt
[ "${PIPESTATUS[0]}" -eq 0 ] || status=1

python torch_triton/summarize.py --results results --out results/TRITON_CUTLASS_SUMMARY.md
echo "exit status $status"
exit $status
