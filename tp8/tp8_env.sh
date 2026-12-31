# TP8 : environnement commun, chargé par « source tp8_env.sh » dans chaque script sbatch
source ~/miniforge3/etc/profile.d/conda.sh
conda activate deeplearning

export TP8_SHARED=${TP8_SHARED:-/mnt/hdd/homes/jromero/tp8}     # préparé par l'enseignant
export TP8_RAW=${TP8_RAW:-$TP8_SHARED/ml-1m}                   # ratings.dat, movies.dat, users.dat
export TP8_DATA=${TP8_DATA:-./data}                            # vos fichiers préparés

# FAISS et PyTorch utilisent OpenMP : autant de fils que de CPU réservés par SLURM.
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
mkdir -p logs checkpoints "$TP8_DATA"