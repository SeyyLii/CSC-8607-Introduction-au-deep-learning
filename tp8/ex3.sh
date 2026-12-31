#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --account=csc_8607
#SBATCH --gres=gpu:nvidia_h100_nvl:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=14G
#SBATCH --time=00:10:00
#SBATCH -J tp8-ex3
#SBATCH -o logs/%x-%j.out

set -euo pipefail
source tp8_env.sh
# Quatre runs courts (20 époques, époque choisie sur la validation) ; une seule variable change
python -u train.py --tag sm           --loss softmax                   --max-minutes 2
python -u train.py --tag sm-logq      --loss softmax --logq            --max-minutes 2
python -u train.py --tag sm-logq-feat --loss softmax --logq --features --max-minutes 2
python -u train.py --tag sm-logq-t05  --loss softmax --logq --tau 0.05 --max-minutes 2