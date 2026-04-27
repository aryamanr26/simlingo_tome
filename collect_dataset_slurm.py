"""
Generates a dataset for training on a SLURM cluster.
Each route file is parallelized on its own machine.
Monitors the data collection and continues crashed processes.
Best run inside a tmux terminal.
"""

from datetime import datetime
import os
import subprocess
import time
import glob
import json
from pathlib import Path
import random
import re


def make_bash(
    code_dir,
    route_file_number,
    agent_name,
    route_file,
    ckeckpoint_endpoint,
    save_pth,
    seed,
    carla_root,
    town,
    repetition,
    post_carla_command="",
):
    save_slurm = save_pth.replace("data/", "slurm/")

    jobfile = f"{save_slurm}/run_files/start_files/{route_file_number}_Rep{repetition}.sh"
    # create folder
    Path(jobfile).parent.mkdir(parents=True, exist_ok=True)
    run_command = f"python {code_dir}/leaderboard_autopilot/leaderboard/leaderboard_evaluator_local.py --port=${{FREE_WORLD_PORT}} \
        --traffic-manager-port=${TM_PORT} --traffic-manager-seed=${TM_SEED} --routes=${ROUTES} --repetitions=${REPETITIONS} \
            --track=${CHALLENGE_TRACK_CODENAME} --checkpoint=${CHECKPOINT_ENDPOINT} --agent=${TEAM_AGENT} \
                --agent-config=${TEAM_CONFIG} --debug=0 --resume=${RESUME} --timeout=600"

    map_loader_block = ""
    if post_carla_command:
        map_loader_block = f"""
echo "Running post-CARLA command to load custom map"
{post_carla_command}
sleep 10
"""

    qsub_template = f"""#!/bin/bash
export SCENARIO_RUNNER_ROOT={code_dir}/scenario_runner_autopilot
export LEADERBOARD_ROOT={code_dir}/leaderboard_autopilot

# carla
export CARLA_ROOT={carla_root}
export CARLA_SERVER={carla_root}/CarlaUE4.sh
export PYTHONPATH={code_dir}/leaderboard_autopilot:{code_dir}/scenario_runner_autopilot:{carla_root}/PythonAPI/carla:$PYTHONPATH
export REPETITIONS=1
export DEBUG_CHALLENGE=0
export TEAM_AGENT={agent_name}
export CHALLENGE_TRACK_CODENAME=MAP
export ROUTES={route_file}
export TOWN={town}
export REPETITION={repetition}
export TM_SEED={seed}

export CHECKPOINT_ENDPOINT={ckeckpoint_endpoint}
export TEAM_CONFIG={route_file}
export RESUME=1
export DATAGEN=1
export SAVE_PATH={save_pth}

echo "Start python"

export FREE_STREAMING_PORT=$1
export FREE_WORLD_PORT=$2
export TM_PORT=$3

echo "FREE_STREAMING_PORT: $FREE_STREAMING_PORT"
echo "FREE_WORLD_PORT: $FREE_WORLD_PORT"
echo "TM_PORT: $TM_PORT"

bash {carla_root}/CarlaUE4.sh --world-port=$FREE_WORLD_PORT -RenderOffScreen -nosound -graphicsadapter=0 -carla-streaming-port=$FREE_STREAMING_PORT &

sleep 180

{map_loader_block}

{run_command}    
"""

    with open(jobfile, "w", encoding="utf-8") as f:
        f.write(qsub_template)
    return jobfile

def get_running_jobs(jobname, user_name):
    job_list = subprocess.check_output(
            (
                f"SQUEUE_FORMAT2='jobid:10,username:{len(username)},name:130' squeue --sort V | grep {user_name} | \
                    grep {jobname} || true"
            ),
            shell=True,
        ).decode("utf-8").splitlines()
    currently_num_running_jobs = len(job_list)
    #  line is sth like "4767364   gwb791 eval_julian_4170_0   "
    routefile_number_list = [line.split("_")[-2] + "_" + line.split("_")[-1].strip() for line in job_list]
    pid_list = [line.split(" ")[0] for line in job_list]
    return currently_num_running_jobs, routefile_number_list, pid_list

def get_last_line_from_file(filepath): # this is used to check log files for errors
    try:
        with open(filepath, "rb", encoding="utf-8") as f:
            try:
                f.seek(-2, os.SEEK_END)
                while f.read(1) != b"\n":
                    f.seek(-2, os.SEEK_CUR)
            except OSError:
                f.seek(0)
            last_line = f.readline().decode()
    except:
        last_line=""
    return last_line

def cancel_jobs_with_err_in_log(logroot, jobname, user_name):
    # check if the log file contains certain error messages, then terminate the job
    print("Checking logs for errors...")
    _, routefile_number_list, pid_list = get_running_jobs(jobname, user_name)
    for i, rf_num in enumerate(routefile_number_list):
        logfile_path = os.path.join(logroot, f"run_files/logs/qsub_out{rf_num}.log")
        last_line = get_last_line_from_file(logfile_path)
        terminate = False
        if "Actor" in last_line and "not found!" in last_line:
            terminate = True
        if "Watchdog exception - Timeout" in last_line:
            terminate = True
        if "Engine crash handling finished; re-raising signal 11" in last_line:
            terminate = True
        if terminate:
            print(f"Terminating route {rf_num} with pid {pid_list[i]} due to error in logfile.")
            subprocess.check_output(f"scancel {pid_list[i]}", shell=True)

def wait_for_jobs_to_finish(logroot, jobname, user_name, max_n_parallel_jobs):
    currently_running_jobs, _, _ = get_running_jobs(jobname, user_name)
    print(f"{currently_running_jobs}/{max_n_parallel_jobs} jobs are running...")
    counter = 0
    while currently_running_jobs >= max_n_parallel_jobs:
        if counter == 0:
            cancel_jobs_with_err_in_log(logroot, jobname, user_name)
        time.sleep(5)
        currently_running_jobs, _, _ = get_running_jobs(jobname, user_name)
        counter = (counter + 1) % 4

def get_num_jobs(job_name, username):
    len_usrn = len(username)
    num_running_jobs = int(
        subprocess.check_output(
            f"SQUEUE_FORMAT2='username:{len_usrn},name:130' squeue --sort V | grep {username} | grep {job_name} | wc -l",
            shell=True,
        ).decode('utf-8').replace('\n', ''))

    try:
        with open('max_num_jobs.txt', 'r', encoding='utf-8') as f:
            max_num_parallel_jobs = int(f.read())
    except:
        max_num_parallel_jobs = 1

    return num_running_jobs, max_num_parallel_jobs

def get_which_partition(default):
    env_partition = os.getenv("COLLECT_PARTITION", "").strip()
    if env_partition and env_partition != "YOUR_PARTITION":
        return env_partition

    try:
        with open('partition.txt', 'r', encoding='utf-8') as f:
            partition_name = f.read().strip()
            if not partition_name:
                partition_name = default
    except:
        print("partition.txt not found. Using default partition.")
        partition_name = default

    return partition_name


def infer_map_name(route_path, default_map_name):
    if default_map_name:
        return default_map_name

    town_match = re.search(r"Town(\d+)", route_path)
    if town_match:
        return town_match.group(0)

    route_lower = route_path.lower()
    if "validation" in route_lower:
        return "Town13"
    if "training" in route_lower:
        return "Town12"

    return ""


def route_scenario_type(route_file, route_root):
    route_path = Path(route_file)
    route_root_path = Path(route_root)
    try:
        relative_parent = route_path.parent.relative_to(route_root_path)
        scenario_type = str(relative_parent).replace("\\", "/")
        return scenario_type if scenario_type != "." else "default"
    except ValueError:
        return route_path.parent.name


def get_routes(route_root, route_glob):
    if route_glob:
        return sorted(glob.glob(f"{route_root}/{route_glob}", recursive=True))

    routes = glob.glob(f"{route_root}/**/*balanced*/*.xml", recursive=True)
    routes_lb1 = glob.glob(f"{route_root}/**/*lb1*/**/*.xml", recursive=True)
    if routes or routes_lb1:
        return sorted(routes + routes_lb1)

    return sorted(glob.glob(f"{route_root}/**/*.xml", recursive=True))



def make_jobsub_file(save_path_data, jobname, route_file_number, partition_name, repetition, timeout="0-02:00"):
    save_slurm = save_path_data.replace("data/", "slurm/")
    os.makedirs(f"{save_slurm}/run_files/logs", exist_ok=True)
    os.makedirs(f"{save_slurm}/run_files/job_files", exist_ok=True)
    os.makedirs(f"{save_slurm}/run_files/start_files", exist_ok=True)
    jobfile = f"{save_slurm}/run_files/job_files/{route_file_number}_Rep{repetition}.sh"
    qsub_template = f"""#!/bin/bash
#SBATCH --job-name={jobname}_{route_file_number}
#SBATCH --partition={partition_name}
#SBATCH -o {save_slurm}/run_files/logs/qsub_out{route_file_number}.log
#SBATCH -e {save_slurm}/run_files/logs/qsub_err{route_file_number}.log
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40gb
#SBATCH --time={timeout}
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


export FREE_STREAMING_PORT=`comm -23 <(seq 10000 10400 | sort) <(ss -Htan | awk \'{{print $4}}\' | cut -d\':\' -f2 | sort -u) | shuf | head -n 1`
export FREE_WORLD_PORT=`comm -23 <(seq 20000 20400 | sort) <(ss -Htan | awk \'{{print $4}}\' | cut -d\':\' -f2 | sort -u) | shuf | head -n 1`
export TM_PORT=`comm -23 <(seq 30000 30400 | sort) <(ss -Htan | awk '{{print $4}}' | cut -d':' -f2 | sort -u) | shuf | head -n 1`

sleep 2

echo "start python"
pwd
bash {save_slurm}/run_files/start_files/{route_file_number}_Rep{repetition}.sh $FREE_STREAMING_PORT $FREE_WORLD_PORT $TM_PORT
"""
    with open(jobfile, "w", encoding="utf-8") as f:
        f.write(qsub_template)
    return jobfile

if __name__ == "__main__":
    repetitions = int(os.getenv("COLLECT_REPETITIONS", "1"))
    repetition_start = int(os.getenv("COLLECT_REPETITION_START", "0"))
    default_partition = os.getenv("COLLECT_PARTITION", "YOUR_PARTITION")
    job_name = os.getenv("COLLECT_JOB_NAME", "collect")
    username = os.getenv("COLLECT_USERNAME", os.getenv("USER", "YOUR_USER"))
    code_root = os.getenv("COLLECT_CODE_ROOT", str(Path(__file__).resolve().parent))
    carla_root = os.getenv("COLLECT_CARLA_ROOT", "/path/to/CARLA/root")
    default_map_name = os.getenv("COLLECT_MAP_NAME", "")
    route_glob = os.getenv("COLLECT_ROUTE_GLOB", "")
    route_limit = int(os.getenv("COLLECT_ROUTE_LIMIT", "0"))
    post_carla_command = os.getenv("COLLECT_POST_CARLA_CMD", "").strip()
    if default_partition == "YOUR_PARTITION":
        raise RuntimeError("COLLECT_PARTITION is not set. Export a valid Slurm partition name before running.")

    if post_carla_command:
        post_carla_command = post_carla_command.replace("{world_port}", "${FREE_WORLD_PORT}")
        post_carla_command = post_carla_command.replace("{port}", "${FREE_WORLD_PORT}")

    date = datetime.today().strftime("%Y_%m_%d")
    dataset_name_prefix = os.getenv("COLLECT_DATASET_PREFIX", "simlingo_v2")
    dataset_name = f"{dataset_name_prefix}_{date}"
    root_folder = r"database/"  # With ending slash
    data_save_directory = root_folder + dataset_name
    log_root = f"{data_save_directory}/slurm"

    route_folder = os.getenv("COLLECT_ROUTE_ROOT", f"{code_root}/leaderboard/data/mcity_split")
    routes = get_routes(route_folder, route_glob)
    if route_limit > 0:
        routes = routes[:route_limit]

    if not routes:
        raise RuntimeError(f"No routes found in {route_folder}. Check COLLECT_ROUTE_ROOT/COLLECT_ROUTE_GLOB.")

    port_offset = 0
    job_number = 1
    meta_jobs = {}

    #shuffle routes
    random.seed(42)
    random.shuffle(routes)
    seed_counter = 1000000 * repetition_start - 1  # for the traffic manager, which is incremented so that we get different traffic each time

    num_routes = len(routes)
    for repetition in range(repetition_start, repetitions):
        for route in routes:
            seed_counter += 1

            town = infer_map_name(route, default_map_name)
            if not town:
                print(f"Map name could not be inferred for route {route}. Set COLLECT_MAP_NAME and rerun.")
                continue

            scenario_type = route_scenario_type(route, route_folder)
            routefile_number = route.split("/")[-1].split(".")[0]  # this is the number in the xml file name, e.g. 22_0.xml
            ckpt_endpoint = f"{code_root}/{data_save_directory}/results/{scenario_type}/{routefile_number}_result.json"

            save_path = f"{code_root}/{data_save_directory}/data/{scenario_type}"
            Path(save_path).mkdir(parents=True, exist_ok=True)
            agent = f"{code_root}/team_code/data_agent.py"

            partition_name = get_which_partition(default_partition)

            bash_file = make_bash(code_root, routefile_number, agent, route,
                                  ckpt_endpoint, save_path, seed_counter, carla_root, town, repetition, post_carla_command)
            job_file = make_jobsub_file(save_path, job_name, routefile_number, partition_name, repetition, "0-04:00")

            # Wait until submitting new jobs that the #jobs are at below max
            num_running_jobs, max_num_parallel_jobs = get_num_jobs(job_name=job_name, username=username)
            print(f'{num_running_jobs}/{max_num_parallel_jobs} jobs are running...')
            while num_running_jobs >= max_num_parallel_jobs:
                num_running_jobs, max_num_parallel_jobs = get_num_jobs(job_name=job_name, username=username)
                time.sleep(0.05)

            print(f"Submitting job {job_number}/{num_routes}: {job_name}_{routefile_number}. ", end="")
            time.sleep(1)
            jobid = subprocess.check_output(f"sbatch {job_file}", shell=True).decode("utf-8") \
                                                            .strip().rsplit(" ", maxsplit=1)[-1]
            print(f"Jobid: {jobid}")
            meta_jobs[jobid] = (False, job_file, ckpt_endpoint, 0)  # job_finished, job_file, result_file, resubmitted
            job_number += 1

    time.sleep(1)
    training_finished = False
    while not training_finished:
        num_running_jobs, _, _ = get_running_jobs(job_name, username)
        print(f"{num_running_jobs} jobs are running... Job: {job_name}")
        cancel_jobs_with_err_in_log(log_root, job_name, username)
        time.sleep(20)

        # resubmit unfinished jobs
        for k in list(meta_jobs.keys()):
            job_finished, job_file, result_file, resubmitted = meta_jobs[k]
            need_to_resubmit = False
            if not job_finished and resubmitted < 3:
                # check whether job is running
                if int(subprocess.check_output(f"squeue | grep {k} | wc -l", shell=True).decode("utf-8").strip()) == 0:
                    # check whether result file is finished?
                    if os.path.exists(result_file):
                        with open(result_file, "r", encoding="utf-8") as f_result:
                            evaluation_data = json.load(f_result)
                        progress = evaluation_data["_checkpoint"]["progress"]
                        if len(progress) < 2 or progress[0] < progress[1]:
                            need_to_resubmit = True
                        else:
                            for record in evaluation_data["_checkpoint"]["records"]:
                                if record["scores"]["score_route"] <= 0.00000000001:
                                    need_to_resubmit = True
                                if record["status"] == "Failed - Agent couldn\'t be set up":
                                    need_to_resubmit = True
                                if record["status"] == "Failed":
                                    need_to_resubmit = True
                                if record["status"] == "Failed - Simulation crashed":
                                    need_to_resubmit = True
                                if record["status"] == "Failed - Agent crashed":
                                    need_to_resubmit = True

                        if not need_to_resubmit:
                            # delete old job
                            print(f"Finished job {job_file}")
                            meta_jobs[k] = (True, None, None, 0)

                    else:
                        need_to_resubmit = True

            if need_to_resubmit:
                # rename old error files to still access it
                routefile_number = Path(job_file).stem
                print(f"Resubmit job {routefile_number} (previous id: {k}). Waiting for jobs to finish...")

                with open('max_num_jobs.txt', 'r', encoding='utf-8') as f:
                    max_num_parallel_jobs = int(f.read())
                wait_for_jobs_to_finish(log_root, job_name, username, max_num_parallel_jobs)

                time_now_log = time.time()
                backup_dir = f"{log_root}/run_files/logs_{routefile_number}_{time_now_log}"
                os.system(f'mkdir -p "{backup_dir}"')
                os.system(
                    f'cp "{log_root}/run_files/logs/qsub_err{routefile_number}.log" "{backup_dir}/"'
                )
                os.system(
                    f'cp "{log_root}/run_files/logs/qsub_out{routefile_number}.log" "{backup_dir}/"'
                )

                jobid = subprocess.check_output(f"sbatch {job_file}", shell=True).decode("utf-8").strip() \
                                                                                .rsplit(" ", maxsplit=1)[-1]
                meta_jobs[jobid] = (False, job_file, result_file, resubmitted + 1)
                meta_jobs[k] = (True, None, None, 0)
                print(f"resubmitted job {routefile_number}. (new id: {jobid})")

        time.sleep(10)

        if num_running_jobs == 0:
            training_finished = True
