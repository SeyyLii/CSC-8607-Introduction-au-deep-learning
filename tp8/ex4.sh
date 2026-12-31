#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --account=csc_8607
#SBATCH --gres=gpu:nvidia_h100_nvl:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=14G
#SBATCH --time=00:10:00
#SBATCH -J tp8-ex4
#SBATCH -o logs/%x-%j.out

set -euo pipefail
source tp8_env.sh
# Même modèle (identifiants seuls), même budget : pointwise (BCE) et pairwise (BPR)
# La softmax in-batch (listwise) est le run « sm » de l'exercice 3.
python -u train.py --tag bce --loss bce --max-minutes 4
python -u train.py --tag bpr --loss bpr --max-minutes 4