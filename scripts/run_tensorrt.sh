#!/usr/bin/env bash
# TensorRT study end to end on a GPU machine (Colab T4 or any CUDA box):
# install TensorRT (+ optional TensorRT Model Optimizer), ONNX export, engine builds, accuracy and latency.
# Usage (from the repo root): bash scripts/run_tensorrt.sh [DATA_DIR]      MODELOPT=0 skips ModelOpt INT8
set -uo pipefail
DATA=${1:-data}
cd "$(dirname "$0")/.."
OUT=results/tensorrt
mkdir -p $OUT
# TensorRT 10.x: supports the T4 (sm_75) and still has FP16 builder flags and INT8 calibrators (removed in 11)
pip list 2>/dev/null | awk '/^tensorrt/ {print $1}' | xargs -r pip uninstall -y -q
pip install -q "tensorrt-cu12>=10.0,<11" onnx 2>&1 | tail -2
MO=""
if [ "${MODELOPT:-1}" = 1 ]; then
  pip install -q "nvidia-modelopt[onnx]" 2>&1 | tail -2 && MO="--modelopt"
fi
{
  nvidia-smi --query-gpu=name,compute_cap,driver_version,clocks.max.sm --format=csv,noheader
  python -c "import torch, triton, tensorrt as t; print('torch', torch.__version__, 'cuda', torch.version.cuda, '| triton', triton.__version__, '| tensorrt', t.__version__)"
  python -c "import modelopt; print('modelopt', modelopt.__version__)" 2>/dev/null || echo "modelopt not installed"
} | tee $OUT/env.txt

status=0
python tensorrt/export_onnx.py --data "$DATA" --out $OUT/bert.onnx 2>&1 | tee $OUT/export_log.txt
[ "${PIPESTATUS[0]}" -eq 0 ] || status=1
python tensorrt/build_engines.py --data "$DATA" --onnx $OUT/bert.onnx --out $OUT $MO 2>&1 | tee $OUT/build_log.txt
[ "${PIPESTATUS[0]}" -eq 0 ] || status=1
(cd torch_triton && python ../tensorrt/bench_trt.py --data "../$DATA" --dir ../$OUT) 2>&1 | tee $OUT/bench_log.txt
[ "${PIPESTATUS[0]}" -eq 0 ] || status=1
echo "exit status $status"
exit $status
