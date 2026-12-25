#!/usr/bin/env bash
# Slurm job: sbatch -p PARTITION scripts/cluster.sbatch
#SBATCH --job-name=hw8
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=hw8_%j.out
#SBATCH --error=hw8_%j.err
cd "$SLURM_SUBMIT_DIR"
if [ -f "$HOME/miniforge3/bin/activate" ]; then source "$HOME/miniforge3/bin/activate" hw8; fi
python --version
nvidia-smi
bash scripts/run_all.sh "$@"
