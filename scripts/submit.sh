#!/bin/bash
#SBATCH --job-name="kuk_mab"
#SBATCH --partition=GPU
#SBATCH --nodes=1
#SBATCH --mem=64GB
##SBATCH --gres=gpu:H200
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00

eval "$(conda shell.bash hook)"
conda activate kukulu

python 02_train_jepa_model.py
