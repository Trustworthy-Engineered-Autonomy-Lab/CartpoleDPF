#!/bin/bash

#SBATCH --job-name=gen_traj

#SBATCH --mail-type=END,FAIL

#SBATCH --mail-user=your_email@ufl.edu

#SBATCH --nodes=1

#SBATCH --ntasks=1

#SBATCH --cpus-per-task=4

#SBATCH --mem=16gb

#SBATCH --partition=hpg-default        # a CPU partition — confirm the name for your allocation

#SBATCH --time=5:00:00                # 25 conditions × 160 eps × 250 steps × 3 renders is slow

#SBATCH --output=logs/gen_traj_%j.log



date; hostname; pwd



module purge

module load conda

conda activate base_env

# headless rendering: pygame/SDL needs a dummy video driver on a compute node

export SDL_VIDEODRIVER=dummy



python generate_trajectories_left.py



date
