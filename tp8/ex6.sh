#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --account=csc_8607
#SBATCH --gres=gpu:nvidia_h100_nvl:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=14G
#SBATCH --time=00:15:00
#SBATCH -J tp8-ex6
#SBATCH -o logs/%x-%j.out

set -euo pipefail
source tp8_env.sh
# Rapport final, question 3 : coupure temporelle globale (data/ml1m_global.pt, préparé par ex1.sh)
python -u baselines.py --model pop --split global --tag pop-global
python -u train.py --tag sm-logq-global --loss softmax --logq --split global --max-minutes 2
python -u train_sasrec.py --tag ce-global --split global --max-minutes 5