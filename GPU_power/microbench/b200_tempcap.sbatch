#!/bin/bash
#SBATCH --job-name=b200-tempcap
#SBATCH --partition=dgx-b200
#SBATCH --qos=dgx
#SBATCH --account=leebcc-systems-architecture-int
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=28   # PARCC dgx-b200 enforces DefCpuPerGPU=28
#SBATCH --time=01:15:00
#SBATCH --output=slurm_out/%x-%j.out
#
# Controlled cold vs pre-heated serving test on one B200 (microbench/temp_cap_controlled.py), the B200
# counterpart of the A100 run in ROOFLINE_ENERGY_PLAN.md §9. ABBA windows: cold = idle to baseline,
# hot = GEMM heater to --t_hot. No clock or power-limit change.
#
# CONFIG, and why it is not the one §9 proposed (Qwen2-72B c16, eager, t_hot 58):
#   * the 72B was deleted from the shared cache after b200_large (its header says to), and /vast/projects
#     has 42 GB free, so its 145 GB cannot be restaged;
#   * §9 read "never capped, peak 920 W at 47 C" off logs/B200_large, which is an EAGER run. The same
#     model and concurrency with CUDA graphs (logs/B200_prov/tp1ref) runs at 986 W with the SW power-cap
#     flag set 64.8% of the time, rising 0% at 44 C -> 90% at 52 C. Eager B200 serving is never capped
#     (7B c64 eager: 576 W), so an eager test can only extrapolate an onset.
#   * Qwen2.5-32B-Instruct c64 WITH GRAPHS is cached and is the knife-edge analogue of the A100's 45%:
#     963 W, cap flag 0% at 49 C -> 48.8% at 58 C (logs/B200_prov/graphs/.../alpaca_c64). Hence --eager 0.
# Full-load B200 heating is ~18 C/min and it cools ~17 C in the first minute (thermal_B200_pulse), so
# t_hot 62 takes ~75 s and 240 s of cooling is enough; worst-case walltime is then ~46 min + model load.
#
# GOTCHA: a sick dgx-b200 node kills the batch step in ~1 s with ExitCode 0:53
# (Reason=RaisedSignal:53) and writes no output file at all. It is instantly free, so backfill keeps
# handing it out -- a job that starts in seconds and dies in one is this, not your script. Check
# `sacct -a -N <node> -S now-3hours -X -o State,Elapsed,ExitCode` and resubmit with -x <node>.
# (2026-12-02: dgx001, 24 jobs across 8 users.)
#
# Submit from the GPU_power/ checkout:  sbatch microbench/b200_tempcap.sbatch
#   TEMPCAP_ARGS="--reps 2" sbatch microbench/b200_tempcap.sbatch        # shorter
# Commit microbench/tempcap_B200/ with `git add -f` (*.csv is gitignored).
set -u
cd "$SLURM_SUBMIT_DIR"
BASE=/vast/projects/leebcc/systems-architecture-int/adsampat
SIF="${SIF:-$BASE/containers/vllm-0.10.2.sif}"
[ -s "$SIF" ] || { echo "FATAL: no $SIF"; exit 1; }
MODEL="${TEMPCAP_MODEL:-Qwen/Qwen2.5-32B-Instruct}"
mkdir -p slurm_out

echo "==== B200 tempcap $(date) node=$(hostname) model=$MODEL ===="
nvidia-smi --query-gpu=index,name,pci.bus_id,power.limit,enforced.power.limit,clocks.sm,clocks.max.sm,temperature.gpu --format=csv

# Fail fast rather than downloading weights while holding a B200 (and /vast/projects has ~42 GB free).
MDIR="$BASE/hf_cache/hub/models--$(echo "$MODEL" | sed 's|/|--|')"
n=$(find "$MDIR" -name "*.safetensors" 2>/dev/null | wc -l)
[ "$n" -ge 1 ] || { echo "FATAL: $MODEL not cached at $MDIR (run b200_prefetch_models.sbatch on CPU first)"; exit 1; }
echo "  cached: $MDIR ($n shards, $(du -shL "$MDIR" 2>/dev/null | cut -f1))"
test -s prompts_alpaca.json || { echo "FATAL: prompts_alpaca.json missing"; exit 1; }

source /vast/parcc/sw/etc/profile.d/Z98-lmod.sh
module load apptainer/1.4.1
export APPTAINERENV_HF_HOME=$BASE/hf_cache
export APPTAINERENV_HF_HUB_CACHE=$BASE/hf_cache/hub
export APPTAINERENV_HF_HUB_OFFLINE=1
export APPTAINERENV_PYTHONNOUSERSITE=1              # host ~/.local numpy breaks vLLM
export APPTAINERENV_VLLM_USE_TRTLLM_ATTENTION=0     # Blackwell attention fix (b200_attnfix)
export APPTAINERENV_TOKENIZERS_PARALLELISM=false
export APPTAINERENV_VLLM_CACHE_ROOT=/tmp/vllm_cache
export APPTAINERENV_TRITON_CACHE_DIR=/tmp/triton_cache

ARGS="--out microbench/tempcap_B200 --model $MODEL --conc 64 --eager 0 --gpu_mem_util 0.9 \
      --heater gemm --t_hot 62 --heat_max_s 300 --cool_max_s 240 ${TEMPCAP_ARGS:-}"
echo "---- temp_cap_controlled.py $ARGS ----"
apptainer exec --nv -B "$SLURM_SUBMIT_DIR:/workspace" -B "$BASE/hf_cache:$BASE/hf_cache" "$SIF" bash -lc \
  "cd /workspace && python3 -W ignore -u microbench/temp_cap_controlled.py $ARGS"
echo "==== done $(date) ===="
