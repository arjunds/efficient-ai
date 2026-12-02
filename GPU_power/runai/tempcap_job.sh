#!/bin/bash
# Controlled cold vs pre-heated serving test (microbench/temp_cap_controlled.py) in a KAI pod.
#   JOB_SCRIPT=tempcap_job.sh NAME=tempcap-a100 GPU_TAG=A100 bash runai/launch_a100_kai.sh
# B200: TEMPCAP_ARGS="--model Qwen/Qwen2-72B-Instruct --conc 16 --gpu_mem_util 0.9 --heater gemm --t_hot 58 --heat_max_s 600" GPU_TAG=B200 bash runai/tempcap_job.sh
# Output: microbench/tempcap_<GPU_TAG>/{samples.csv,mem_temp.csv,windows.json,summary.json}. No clock or power-limit change.
set -u
cd "$(dirname "$0")/.."
[ -d /hfcache ] && export HF_HOME=/hfcache
[ -w "${HOME:-/nonexistent}" ] || { export HOME=/tmp/home; mkdir -p $HOME; }
export VLLM_CACHE_ROOT=/tmp/vllm_cache TRITON_CACHE_DIR=/tmp/triton_cache
export PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
TAG="${GPU_TAG:-A100}"
mkdir -p runai
LOG=runai/tempcap_${TAG}_$(date +%Y%m%d_%H%M%S).log
exec > >(tee -a "$LOG") 2>&1
echo "==== tempcap $(date) host=$(hostname) tag=$TAG ===="
python3 -c "import pynvml" 2>/dev/null || { pip install -q --target /tmp/pyx nvidia-ml-py && export PYTHONPATH=/tmp/pyx:${PYTHONPATH:-}; }
nvidia-smi --query-gpu=name,pci.bus_id,power.limit,enforced.power.limit,clocks.sm,temperature.gpu --format=csv
python3 -W ignore -u microbench/temp_cap_controlled.py --out "microbench/tempcap_${TAG}" ${TEMPCAP_ARGS:-}
echo "==== done $(date) ===="
