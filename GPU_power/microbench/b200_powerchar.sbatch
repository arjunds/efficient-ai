#!/bin/bash
#SBATCH --job-name=b200-powerchar
#SBATCH --partition=dgx-b200
#SBATCH --qos=dgx
#SBATCH --account=leebcc-systems-architecture-int
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=28   # PARCC dgx-b200 enforces DefCpuPerGPU=28
#SBATCH --time=00:50:00
#SBATCH --output=slurm_out/%x-%j.out
#
# Power decomposition on one B200 (microbench/power_char.py): busy power vs active SMs, GEMM input-data
# dependence, and a ridge sweep, each level read against its own 1 s pause. The B200 counterpart of the
# A100/A6000 runs in ROOFLINE_ENERGY_PLAN.md §7. No clock or power-limit change; ~20 min.
#
# A short --quick smoke runs first: a B200 (sm_100) has never run these Triton kernels, and the queue
# wait is hours, so one allocation buys both. The full sweep only runs if the smoke exits 0.
#
# Submit from the GPU_power/ checkout:  sbatch microbench/b200_powerchar.sbatch
# Commit microbench/powerchar_B200/ with `git add -f` (logs/ and *.csv are gitignored).
set -u
cd "$SLURM_SUBMIT_DIR"
BASE=/vast/projects/leebcc/systems-architecture-int/adsampat
SIF="${SIF:-$BASE/containers/vllm-0.10.2.sif}"
[ -s "$SIF" ] || { echo "FATAL: no $SIF"; exit 1; }
mkdir -p slurm_out
source /vast/parcc/sw/etc/profile.d/Z98-lmod.sh
module load apptainer/1.4.1
export APPTAINERENV_PYTHONNOUSERSITE=1
export APPTAINERENV_TRITON_CACHE_DIR=/tmp/triton_cache
echo "==== B200 powerchar $(date) node=$(hostname) args=${POWERCHAR_ARGS:-none} ===="
nvidia-smi --query-gpu=index,name,pci.bus_id,power.limit,enforced.power.limit,clocks.sm,clocks.max.sm,temperature.gpu --format=csv

run() { apptainer exec --nv -B "$SLURM_SUBMIT_DIR:/workspace" "$SIF" bash -lc \
          "cd /workspace && python3 -W ignore -u microbench/power_char.py $*"; }

echo "---- smoke (--quick) ----"
if ! run --out microbench/powerchar_B200_smoke --quick; then
  echo "FATAL: smoke failed, not starting the full sweep"; exit 1
fi
echo "---- full sweep ----"
run --out microbench/powerchar_B200 ${POWERCHAR_ARGS:-}
echo "==== done $(date) ===="
