#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --account=csc_8607
#SBATCH --gres=gpu:nvidia_h100_nvl:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=14G
#SBATCH --time=00:15:00
#SBATCH -J tp8-ex5
#SBATCH -o logs/%x-%j.out

set -euo pipefail
source tp8_env.sh
# SASRec : CE sur tout le catalogue ; ablation de l'ordre ; masque de remplissage (question 5.3)
python -u train_sasrec.py --tag ce                       --max-minutes 5
python -u train_sasrec.py --tag shuffled --shuffle-train --max-minutes 5
python -u train_sasrec.py --tag padmask --padding-mask --epochs 1
python -u test_padmask.py                                # question 5.3 : CPU et GPU, entraînement et évaluation
python -u retrieve_faiss.py --ckpt checkpoints/sasrec_ce.pt