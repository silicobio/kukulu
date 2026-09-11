#!/bin/bash
#SBATCH --job-name="kuk_test"
#SBATCH --partition=GPU
#SBATCH --nodes=1
#SBATCH --mem=64GB
##SBATCH --gres=gpu:H200
#SBATCH --gres=gpu:1
#SBATCH --time=8:00:00

module load pytorch/2.9.1-cuda12.9
conda activate kukulu

python 02_train_jepa_model.py