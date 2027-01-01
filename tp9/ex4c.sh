#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --account=csc_8607
#SBATCH --gres=gpu:nvidia_h100_nvl:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=14G
#SBATCH --time=00:30:00
#SBATCH -J tp9-ex4c
#SBATCH -o logs/%x-%j.out

set -euo pipefail
source tp9_env.sh
# Bonus : deux graines de plus pour DLinear et PatchTST, sur les trois plis
for seed in 1 2; do
  for k in 1 2 3; do
    python -u train.py --model dlinear  --fold $k --seed $seed
    python -u train.py --model patchtst --fold $k --seed $seed
  done
done
# Bonus : DLinear sans RevIN sur le pli 1, avec et sans fuite de normalisation
python -u train.py --model dlinear --fold 1 --no-revin
python -u train.py --model dlinear --fold 1 --no-revin --leak scaler