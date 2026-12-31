#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --account=csc_8607
#SBATCH --gres=gpu:nvidia_l4:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH -J tp8-ex5b
#SBATCH -o logs/%x-%j.out

set -euo pipefail
source tp8_env.sh
# Fin de ex5.sh : diagnostic du masque de remplissage, puis FAISS sur SASRec
python -u test_padmask.py
python -u retrieve_faiss.py --ckpt checkpoints/sasrec_ce.pt