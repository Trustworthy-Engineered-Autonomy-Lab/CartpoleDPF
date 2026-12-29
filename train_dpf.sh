#!/bin/bash
#SBATCH --job-name=dpf_train
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=vsaravanan@ufl.edu
#SBATCH --partition=hpg-turin
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4               # matches num_workers=4 in config
#SBATCH --mem=32gb
#SBATCH --gres=gpu:1                    # one GPU is plenty for this model
#SBATCH --time=02:00:00                 # 200 epochs cap; adjust once you see per-epoch time
#SBATCH --output=logs/dpf_train_%j.log

date; hostname; pwd

# ── environment ──────────────────────────────────────────────────────────────
module purge
module load cuda/12.8.1
module load conda
conda activate base_env

# ── build the split once (idempotent with --overwrite) ───────────────────────
mkdir -p logs splits

# ── train ────────────────────────────────────────────────────────────────────
python train.py \
    --split   splits/split_cartpole_left_decoupled_blur.json \
    --config  config/config.yaml \
    --device  cuda \
    --seed    1  \
    --run-id  left_1

date
