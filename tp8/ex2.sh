#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --account=csc_8607
#SBATCH --gres=gpu:nvidia_l4:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH -J tp8-ex2
#SBATCH -o logs/%x-%j.out

set -euo pipefail
source tp8_env.sh
python -u baselines.py --model pop                       # -> results_baselines.csv
python -u baselines.py --model pop --no-filter           # question 2.3
python -u baselines.py --model const                     # question 2.4 : ex aequo comptés contre le modèle
python -u baselines.py --model const --ties optimistic   # question 2.4 : ex aequo ignorés
# Bonus : EASE, λ choisi sur la validation
python -u baselines.py --model ease