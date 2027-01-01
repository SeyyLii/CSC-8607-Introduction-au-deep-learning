#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --account=csc_8607
#SBATCH --gres=gpu:nvidia_l4:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH -J tp9-ex6
#SBATCH -o logs/%x-%j.out

set -euo pipefail
source tp9_env.sh
python -u evaluate.py
python -u summarize.py | tee tableaux.md
python -u plot_forecast.py --fold 3 --client MT_297 --day 2014-12-15
python -u plot_cost.py
python -u analyse_jours.py