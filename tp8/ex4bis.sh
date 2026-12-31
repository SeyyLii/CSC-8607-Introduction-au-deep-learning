#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --account=csc_8607
#SBATCH --gres=gpu:nvidia_h100_nvl:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=14G
#SBATCH --time=00:15:00
#SBATCH -J tp8-ex4bis
#SBATCH -o logs/%x-%j.out

set -euo pipefail
source tp8_env.sh
# Deux graines de plus pour chaque perte (question 4.1)
for seed in 1 2; do
  python -u train.py --tag bce-s$seed     --loss bce            --seed $seed --max-minutes 2
  python -u train.py --tag bpr-s$seed     --loss bpr            --seed $seed --max-minutes 2
  python -u train.py --tag sm-s$seed      --loss softmax        --seed $seed --max-minutes 2
  python -u train.py --tag sm-logq-s$seed --loss softmax --logq --seed $seed --max-minutes 2
done