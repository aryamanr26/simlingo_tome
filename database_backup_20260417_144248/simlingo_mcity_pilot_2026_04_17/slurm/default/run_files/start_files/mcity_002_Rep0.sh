#!/bin/bash
export SCENARIO_RUNNER_ROOT=/home/aryamanr/simlingo_tome/scenario_runner_autopilot
export LEADERBOARD_ROOT=/home/aryamanr/simlingo_tome/leaderboard_autopilot

# carla
export CARLA_ROOT=/scratch/mcity_project_root/mcity_project/aryamanr/carla
export CARLA_SERVER=/scratch/mcity_project_root/mcity_project/aryamanr/carla/CarlaUE4.sh
export PYTHONPATH=$PYTHONPATH:/scratch/mcity_project_root/mcity_project/aryamanr/carla/PythonAPI/carla
export PYTHONPATH=$PYTHONPATH:leaderboard_autopilot
export PYTHONPATH=$PYTHONPATH:scenario_runner_autopilot
export REPETITIONS=1
export DEBUG_CHALLENGE=0
export TEAM_AGENT=/home/aryamanr/simlingo_tome/team_code/data_agent.py
export CHALLENGE_TRACK_CODENAME=MAP
export ROUTES=/home/aryamanr/simlingo_tome/leaderboard/data/mcity_split/mcity_002.xml
export TOWN=McityMap/McityMap_Main
export REPETITION=0
export TM_SEED=0

export CHECKPOINT_ENDPOINT=/home/aryamanr/simlingo_tome/database/simlingo_mcity_pilot_2026_04_17/results/default/mcity_002_result.json
export TEAM_CONFIG=/home/aryamanr/simlingo_tome/leaderboard/data/mcity_split/mcity_002.xml
export RESUME=1
export DATAGEN=1
export SAVE_PATH=/home/aryamanr/simlingo_tome/database/simlingo_mcity_pilot_2026_04_17/data/default

echo "Start python"

export FREE_STREAMING_PORT=$1
export FREE_WORLD_PORT=$2
export TM_PORT=$3

echo "FREE_STREAMING_PORT: $FREE_STREAMING_PORT"
echo "FREE_WORLD_PORT: $FREE_WORLD_PORT"
echo "TM_PORT: $TM_PORT"

bash /scratch/mcity_project_root/mcity_project/aryamanr/carla/CarlaUE4.sh --world-port=$FREE_WORLD_PORT -RenderOffScreen -nosound -graphicsadapter=0 -carla-streaming-port=$FREE_STREAMING_PORT &

sleep 180


echo "Running post-CARLA command to load custom map"
python /scratch/mcity_project_root/mcity_project/aryamanr/mcity-digital-twin/CARLA/scripts/load_mcity_digital_twin.py --host localhost --port ${FREE_WORLD_PORT}
sleep 10


python leaderboard/leaderboard/leaderboard_evaluator_local.py --port=${FREE_WORLD_PORT}         --traffic-manager-port=${TM_PORT} --traffic-manager-seed=${TM_SEED} --routes=${ROUTES} --repetitions=${REPETITIONS}             --track=${CHALLENGE_TRACK_CODENAME} --checkpoint=${CHECKPOINT_ENDPOINT} --agent=${TEAM_AGENT}                 --agent-config=${TEAM_CONFIG} --debug=0 --resume=${RESUME} --timeout=600    
