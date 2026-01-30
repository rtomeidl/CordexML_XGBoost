#!/bin/sh
#SBATCH --job-name=a_emp
#SBATCH --qos=ng
#SBATCH --gpus=1
#SBATCH --mem=468GB
#SBATCH --time=48:00:00
#SBATCH --mail-type=ALL
#SBATCH --mail-user=rftome@fc.ul.pt

module purge
module load python3/3.12.9-01 cuda

python3 main.py
