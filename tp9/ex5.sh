#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --account=csc_8607
#SBATCH --gres=gpu:nvidia_l4:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH -J tp9-ex5
#SBATCH -o logs/%x-%j.out

set -euo pipefail
source tp9_env.sh
# Coût sur CPU : le petit modèle seulement, sur le pli 1
python -u zeroshot_chronos.py --model-id autogluon/chronos-2-small --fold 1 --device cpu --tag cpu
# Les trois modèles sur GPU, sur les trois plis (mêmes fenêtres que tous les autres modèles)
for model in autogluon/chronos-2-small amazon/chronos-2 autogluon/chronos-2-synth; do
    for k in 1 2 3; do
        python -u zeroshot_chronos.py --model-id "$model" --fold $k
    done
done