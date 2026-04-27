"""
Generates a dataset on a desktop/on-demand node without sbatch.
Each route is started as a local subprocess and monitored for retries.
"""

from datetime import datetime
import glob
import json
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import time


def make_bash(
    code_dir,
    route_file_number,
    agent_name,
    route_file,
    checkpoint_endpoint,
    save_path,
    seed,
    carla_root,
    map_name,
    repetition,
    post_carla_command="",
):
    save_local = save_path.replace("data/", "desktop/")
    jobfile = f"{save_local}/run_files/start_files/{route_file_number}_Rep{repetition}.sh"
    Path(jobfile).parent.mkdir(parents=True, exist_ok=True)

    run_command = (
        f"python {code_dir}/leaderboard_autopilot/leaderboard/leaderboard_evaluator_local.py --port=${{FREE_WORLD_PORT}} "
        "--traffic-manager-port=${TM_PORT} --traffic-manager-seed=${TM_SEED} --routes=${ROUTES} --repetitions=${REPETITIONS} "
        "--track=${CHALLENGE_TRACK_CODENAME} --checkpoint=${CHECKPOINT_ENDPOINT} --agent=${TEAM_AGENT} "
        "--agent-config=${TEAM_CONFIG} --debug=0 --resume=${RESUME} --timeout=600"
    )

    map_loader_block = ""
    if post_carla_command:
        map_loader_block = f"""
echo "Running post-CARLA command to load custom map"
{post_carla_command}
sleep 10
"""

    script = f"""#!/bin/bash
set -euo pipefail
export SCENARIO_RUNNER_ROOT={code_dir}/scenario_runner_autopilot
export LEADERBOARD_ROOT={code_dir}/leaderboard_autopilot

export CARLA_ROOT={carla_root}
export CARLA_SERVER={carla_root}/CarlaUE4.sh
export PYTHONPATH={code_dir}/leaderboard_autopilot:{code_dir}/scenario_runner_autopilot:{carla_root}/PythonAPI/carla:$PYTHONPATH
export REPETITIONS=1
export DEBUG_CHALLENGE=0
export TEAM_AGENT={agent_name}
export CHALLENGE_TRACK_CODENAME=MAP
export ROUTES={route_file}
export TOWN={map_name}
export REPETITION={repetition}
export TM_SEED={seed}
export CHECKPOINT_ENDPOINT={checkpoint_endpoint}
export TEAM_CONFIG={route_file}
export RESUME=1
export DATAGEN=1
export SAVE_PATH={save_path}

export FREE_STREAMING_PORT=$1
export FREE_WORLD_PORT=$2
export TM_PORT=$3

echo "FREE_STREAMING_PORT: $FREE_STREAMING_PORT"
echo "FREE_WORLD_PORT: $FREE_WORLD_PORT"
echo "TM_PORT: $TM_PORT"

bash {carla_root}/CarlaUE4.sh --world-port=$FREE_WORLD_PORT -RenderOffScreen -nosound -graphicsadapter=0 -carla-streaming-port=$FREE_STREAMING_PORT &
CARLA_PID=$!
trap "kill $CARLA_PID >/dev/null 2>&1 || true" EXIT

sleep 180
{map_loader_block}
{run_command}
"""

    with open(jobfile, "w", encoding="utf-8") as f:
        f.write(script)
    os.chmod(jobfile, 0o755)
    return jobfile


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


def pick_free_port(start_port, end_port):
    used = set()
    out = subprocess.check_output("ss -Htan", shell=True, text=True)
    for line in out.splitlines():
        parts = line.split()
        if len(parts) < 4:
            continue
        maybe_addr = parts[3]
        if ":" not in maybe_addr:
            continue
        port_part = maybe_addr.rsplit(":", 1)[-1]
        if port_part.isdigit():
            used.add(int(port_part))

    for port in range(start_port, end_port + 1):
        if port not in used:
            return port
    raise RuntimeError(f"No free ports in range {start_port}-{end_port}")


def read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def route_needs_retry(result_file):
    if not os.path.exists(result_file):
        return True

    evaluation_data = read_json(result_file)
    progress = evaluation_data["_checkpoint"]["progress"]
    if len(progress) < 2 or progress[0] < progress[1]:
        return True

    for record in evaluation_data["_checkpoint"]["records"]:
        if record["scores"]["score_route"] <= 1e-11:
            return True
        if record["status"] in {
            "Failed - Agent couldn't be set up",
            "Failed",
            "Failed - Simulation crashed",
            "Failed - Agent crashed",
        }:
            return True

    return False


if __name__ == "__main__":
    repetitions = int(os.getenv("COLLECT_REPETITIONS", "1"))
    repetition_start = int(os.getenv("COLLECT_REPETITION_START", "0"))
    code_root = os.getenv("COLLECT_CODE_ROOT", str(Path(__file__).resolve().parent))
    carla_root = os.getenv("COLLECT_CARLA_ROOT", "/path/to/CARLA/root")
    default_map_name = os.getenv("COLLECT_MAP_NAME", "")
    route_glob = os.getenv("COLLECT_ROUTE_GLOB", "")
    route_limit = int(os.getenv("COLLECT_ROUTE_LIMIT", "0"))
    post_carla_command = os.getenv("COLLECT_POST_CARLA_CMD", "").strip()
    if post_carla_command:
        post_carla_command = post_carla_command.replace("{world_port}", "${FREE_WORLD_PORT}")
        post_carla_command = post_carla_command.replace("{port}", "${FREE_WORLD_PORT}")

    max_parallel = int(os.getenv("COLLECT_LOCAL_MAX_PARALLEL", "1"))
    max_retries = int(os.getenv("COLLECT_MAX_RETRIES", "3"))
    poll_seconds = int(os.getenv("COLLECT_POLL_SECONDS", "15"))

    dataset_name_prefix = os.getenv("COLLECT_DATASET_PREFIX", "simlingo_v2_local")
    date = datetime.today().strftime("%Y_%m_%d")
    dataset_name = f"{dataset_name_prefix}_{date}"
    root_folder = "database/"
    data_save_directory = root_folder + dataset_name
    log_root = f"{data_save_directory}/desktop"

    route_folder = os.getenv("COLLECT_ROUTE_ROOT", f"{code_root}/leaderboard/data/mcity_split")
    routes = get_routes(route_folder, route_glob)
    if route_limit > 0:
        routes = routes[:route_limit]
    if not routes:
        raise RuntimeError(f"No routes found in {route_folder}. Check COLLECT_ROUTE_ROOT/COLLECT_ROUTE_GLOB.")

    random.seed(42)
    random.shuffle(routes)
    seed_counter = 1000000 * repetition_start - 1

    jobs = []
    for repetition in range(repetition_start, repetitions):
        for route in routes:
            seed_counter += 1
            map_name = infer_map_name(route, default_map_name)
            if not map_name:
                print(f"Map name could not be inferred for route {route}. Set COLLECT_MAP_NAME and rerun.")
                continue

            scenario_type = route_scenario_type(route, route_folder)
            routefile_number = Path(route).stem
            checkpoint_endpoint = f"{code_root}/{data_save_directory}/results/{scenario_type}/{routefile_number}_result.json"
            save_path = f"{code_root}/{data_save_directory}/data/{scenario_type}"
            Path(save_path).mkdir(parents=True, exist_ok=True)

            agent = f"{code_root}/team_code/data_agent.py"
            start_script = make_bash(
                code_root,
                routefile_number,
                agent,
                route,
                checkpoint_endpoint,
                save_path,
                seed_counter,
                carla_root,
                map_name,
                repetition,
                post_carla_command,
            )
            jobs.append(
                {
                    "name": f"{routefile_number}_Rep{repetition}",
                    "script": start_script,
                    "result": checkpoint_endpoint,
                    "retries": 0,
                    "save_path": save_path,
                }
            )

    if not jobs:
        raise RuntimeError("No jobs prepared. Check route discovery and COLLECT_MAP_NAME.")

    print(f"Prepared {len(jobs)} local collection jobs. max_parallel={max_parallel}")

    pending = jobs[:]
    running = []
    completed = 0

    while pending or running:
        while pending and len(running) < max_parallel:
            job = pending.pop(0)
            free_streaming_port = pick_free_port(10000, 10400)
            free_world_port = pick_free_port(20000, 20400)
            tm_port = pick_free_port(30000, 30400)

            desktop_root = job["save_path"].replace("data/", "desktop/")
            log_dir = Path(desktop_root) / "run_files" / "logs"
            log_dir.mkdir(parents=True, exist_ok=True)
            out_log = log_dir / f"local_out_{job['name']}.log"
            err_log = log_dir / f"local_err_{job['name']}.log"

            with open(out_log, "w", encoding="utf-8") as out_f, open(err_log, "w", encoding="utf-8") as err_f:
                proc = subprocess.Popen(
                    ["bash", job["script"], str(free_streaming_port), str(free_world_port), str(tm_port)],
                    stdout=out_f,
                    stderr=err_f,
                )

            job["process"] = proc
            job["out_log"] = str(out_log)
            job["err_log"] = str(err_log)
            running.append(job)
            print(f"Started {job['name']} (pid={proc.pid})")

        still_running = []
        for job in running:
            proc = job["process"]
            rc = proc.poll()
            if rc is None:
                still_running.append(job)
                continue

            retry = rc != 0 or route_needs_retry(job["result"])
            if retry and job["retries"] < max_retries:
                job["retries"] += 1
                print(f"Retrying {job['name']} (attempt {job['retries']}/{max_retries})")
                desktop_root = job["save_path"].replace("data/", "desktop/")
                backup_dir = Path(desktop_root) / f"run_files/logs_{job['name']}_{int(time.time())}"
                backup_dir.mkdir(parents=True, exist_ok=True)
                if os.path.exists(job["out_log"]):
                    shutil.copy(job["out_log"], backup_dir)
                if os.path.exists(job["err_log"]):
                    shutil.copy(job["err_log"], backup_dir)
                pending.append(job)
            else:
                completed += 1
                status = "finished" if not retry else "failed after retries"
                print(f"{status}: {job['name']} ({completed}/{len(jobs)})")

        running = still_running
        if running:
            print(f"{len(running)} jobs are running...")
        time.sleep(poll_seconds)

    print("Local desktop data collection finished.")
