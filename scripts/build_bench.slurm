#!/usr/bin/env bash
# Run one stage of scripts/build_bench.sh on a compute node.
#
#   sbatch --export=ALL scripts/build_bench.slurm score           # men
#   SDB_BENCH=women sbatch --export=ALL scripts/build_bench.slurm curate
#
# Why a batch job: driver.py fans out one single-threaded child per game for a
# couple of hours, and the render stages fan out a process pool over thousands
# of PNGs. That is compute; on a login node the workers get SIGKILLed.
#
# Resumable: driver.py skips any game whose cache was scored with the current
# stack, so requeueing after a timeout costs nothing already earned.
#
# These are generic resource requests. Your cluster almost certainly needs its own
# account/partition: pass them on the command line (sbatch --account=... --partition=...)
# --- they are intentionally NOT hard-coded here. The paths below default to repo-relative
# locations; override them with the env vars build_bench.sh reads for a real cluster layout
# (e.g. point SDB_WORK_ROOT at fast scratch, SDB_PY at your Python).
#SBATCH --job-name=sdb-build
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=slurm-%j.out
set -euo pipefail

cd "$(dirname "$0")/.."
export SDB_BENCH="${SDB_BENCH:-men}"
export STATSBOMB_DATA="${STATSBOMB_DATA:-$PWD/open-data/data}"
export SDB_WORK_ROOT="${SDB_WORK_ROOT:-$PWD/sdb_work}"   # heavy all_events/ tree; put on scratch
export SDB_PY="${SDB_PY:-python}"
export SDB_JOBS="${SLURM_CPUS_PER_TASK:-4}"

echo "host=$(hostname) job=${SLURM_JOB_ID:-none} cpus=$SDB_JOBS bench=$SDB_BENCH stage=${1:-all}"
srun scripts/build_bench.sh "${1:-all}"
