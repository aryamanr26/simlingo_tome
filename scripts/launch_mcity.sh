#!/bin/bash

# Activate the simlingo conda environment
source ~/miniconda3/etc/profile.d/conda.sh
conda activate simlingo

# Navigate to the working directory
cd /scratch/mcity_project_root/mcity_project/aryamanr/mcity-digital-twin/CARLA/scripts

# Run the load_mcity_digital_twin.py script
python load_mcity_digital_twin.py
