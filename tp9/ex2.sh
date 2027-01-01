#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --account=csc_8607
#SBATCH --gres=gpu:nvidia_l4:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH -J tp9-ex2
#SBATCH -o logs/%x-%j.out

set -euo pipefail
source tp9_env.sh
python -u make_eval_windows.py
python -u test_no_leak.py