#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --account=csc_8607
#SBATCH --gres=gpu:nvidia_l4:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH -J tp9-ex4b
#SBATCH -o logs/%x-%j.out

set -euo pipefail
source tp9_env.sh
# Retour sur la fuite (questions 4.6 et 4.7) : DLinear sur le pli 1, avec et sans fuite volontaire
python -u train.py --model dlinear --fold 1 --tag ref
python -u train.py --model dlinear --fold 1 --leak scaler
python -u train.py --model dlinear --fold 1 --leak windows