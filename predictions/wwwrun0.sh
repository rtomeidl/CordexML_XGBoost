#!/bin/bash
#SBATCH --job-name=xgb_preds0
#SBATCH --partition=np64
#SBATCH --nodes=1
#SBATCH --ntasks=64
#SBATCH --ntasks-per-node=64
#SBATCH --exclusive
#SBATCH --mail-type=ALL
#SBATCH --mail-user=rftome@fc.ul.pt

export TF_ENABLE_ONEDNN_OPTS=0

source /home/rtome/.bash_profile 
conda activate xgb

XPATH=${PWD}

#cd ${XPATH}
#for XFILE in `ls ${XPATH}/config/run*`; do
#  IFILE=`basename $XFILE`
#
#  cd ${XPATH}/config
#  cp ${IFILE} config.json
#
#  cd ${XPATH}
#  python3 main.py
#done

COUNTS="01 02 03 04 05 06 07 08 09 10"
for COUNT in ${COUNTS}; do
  echo "Running ... runfile_${COUNT}"

  cd ${XPATH}/config
  cp runfile_${COUNT} config.json

  cd ${XPATH}
  python3 main.py
done
