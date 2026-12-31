#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --account=csc_8607
#SBATCH --gres=gpu:nvidia_l4:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH -J tp8-ex1
#SBATCH -o logs/%x-%j.out

set -euo pipefail
source tp8_env.sh
# Leave-last-out (exercices 2 à 5) et coupure temporelle globale (rapport final)
python -u prepare_ml1m.py --split llo
python -u prepare_ml1m.py --split global
# Question 1.3 : statistiques avec un seuil de note ≥ 4 (fichier séparé, non utilisé ensuite)
python -u prepare_ml1m.py --split llo --min-rating 4 --out data_r4