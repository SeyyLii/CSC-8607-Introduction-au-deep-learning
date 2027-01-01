# TP9 : environnement commun, chargé par « source tp9_env.sh » dans chaque script sbatch
source ~/miniforge3/etc/profile.d/conda.sh
conda activate deeplearning

# Données et poids préparés par l'enseignant (lecture seule) : voir prepare_data.sh
export TP9_SHARED=${TP9_SHARED:-/mnt/hdd/homes/jromero/tp9}
export TP9_DATA=${TP9_DATA:-$TP9_SHARED}            # electricity_hourly.npz
export TP9_WORK=${TP9_WORK:-./work}                 # fenêtres d'évaluation, prédictions

# Poids Chronos-2 déjà téléchargés : on lit le cache partagé, sans réseau
export HF_HUB_CACHE=${HF_HUB_CACHE:-$TP9_SHARED/hf_hub}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
mkdir -p logs runs figs "$TP9_WORK/preds"