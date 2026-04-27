#!/bin/bash
#SBATCH --job-name=collect_mcity_002
#SBATCH --partition=mcity_project-l40s
#SBATCH -o /home/aryamanr/simlingo_tome/database/simlingo_mcity_pilot_2026_04_17/slurm/default/run_files/logs/qsub_outmcity_002.log
#SBATCH -e /home/aryamanr/simlingo_tome/database/simlingo_mcity_pilot_2026_04_17/slurm/default/run_files/logs/qsub_errmcity_002.log
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40gb
#SBATCH --time=0-04:00
#SBATCH --gres=gpu:1
# -------------------------------

echo "SLURMD_NODENAME: $SLURMD_NODENAME"
echo "SLURM_JOB_ID: $SLURM_JOB_ID"
echo "SLURM_JOB_NODELIST: $SLURM_JOB_NODELIST"
scontrol show job $SLURM_JOB_ID

dt=$(date '+%d/%m/%Y %H:%M:%S');
echo "Job started: $dt"

echo "Current branch:"
git branch
echo "Current commit:"
git log -1
echo "Current hash:"
git rev-parse HEAD


export FREE_STREAMING_PORT=`comm -23 <(seq 10000 10400 | sort) <(ss -Htan | awk '{print $4}' | cut -d':' -f2 | sort -u) | shuf | head -n 1`
export FREE_WORLD_PORT=`comm -23 <(seq 20000 20400 | sort) <(ss -Htan | awk '{print $4}' | cut -d':' -f2 | sort -u) | shuf | head -n 1`
export TM_PORT=`comm -23 <(seq 30000 30400 | sort) <(ss -Htan | awk '{print $4}' | cut -d':' -f2 | sort -u) | shuf | head -n 1`

sleep 2

echo "start python"
pwd
bash /home/aryamanr/simlingo_tome/database/simlingo_mcity_pilot_2026_04_17/slurm/default/run_files/start_files/mcity_002_Rep0.sh $FREE_STREAMING_PORT $FREE_WORLD_PORT $TM_PORT
