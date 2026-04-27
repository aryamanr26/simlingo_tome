import os
import subprocess
import time
import ujson
import shutil
from tqdm import tqdm

# ============================================================
# RUN ONE JOB LOCALLY
# ============================================================
def run_one_job(job, port, tm_port):
    cfg = job["cfg"]
    route = job["route"]
    route_id = job["route_id"]
    seed = job["seed"]
    viz_path = job["viz_path"]
    result_file = job["result_file"]
    log_file = job["log_file"]
    err_file = job["err_file"]

    # Clear visualization folder
    if os.path.exists(viz_path):
        shutil.rmtree(viz_path)
    os.makedirs(viz_path, exist_ok=True)

    # Build command
    cmd = [
        "python", "-u",
        f"{cfg['repo_root']}/Bench2Drive/leaderboard/leaderboard/leaderboard_evaluator.py",
        f"--routes={route}",
        "--repetitions=1",
        "--track=SENSORS",
        f"--checkpoint={result_file}",
        "--timeout=600",
        f"--agent={cfg['agent_file']}",
        f"--agent-config={cfg['checkpoint']}",
        f"--traffic-manager-seed={seed}",
        f"--port={port}",
        f"--traffic-manager-port={tm_port}"
    ]

    env = os.environ.copy()
    env["CARLA_ROOT"] = cfg["carla_root"]
    env["PYTHONPATH"] = (
        env.get("PYTHONPATH", "") +
        f":{cfg['repo_root']}" +
        f":{cfg['repo_root']}/simlingo_training" +
        f":{cfg['carla_root']}/PythonAPI/carla" +
        f":{cfg['repo_root']}/Bench2Drive/leaderboard" +
        f":{cfg['repo_root']}/Bench2Drive/scenario_runner"
    )
    env["SCENARIO_RUNNER_ROOT"] = f"{cfg['repo_root']}/Bench2Drive/scenario_runner"
    env["SAVE_PATH"] = viz_path

    print(
        f"[run_one_job] Starting evaluator for route={route_id}\n"
        f"    port={port}, tm_port={tm_port}\n"
        f"    agent_file={cfg['agent_file']}\n"
        f"    checkpoint={cfg['checkpoint']}\n"
        f"    result_file={result_file}",
        flush=True
    )

    # Run process
    with open(log_file, "w") as out_f, open(err_file, "w") as err_f:
        process = subprocess.Popen(cmd, stdout=out_f, stderr=err_f, env=env)

    process.wait()
    return process.returncode


# ============================================================
# CHECK IF JOB FINISHED CORRECTLY
# ============================================================
def job_finished_successfully(job):
    result_file = job["result_file"]

    if not os.path.exists(result_file):
        return False

    try:
        with open(result_file, "r") as f:
            data = ujson.load(f)
    except:
        return False

    progress = data["_checkpoint"]["progress"]
    if len(progress) < 2 or progress[0] < progress[1]:
        return False

    for rec in data["_checkpoint"]["records"]:
        if "Failed" in rec["status"]:
            return False

    return True


# ============================================================
# MAIN LOOP WITHOUT MULTIPROCESSING
# ============================================================
def run_all_jobs_single(configs):

    # fixed ports
    port_list = list(range(10000, 20000, 50))
    tm_port_list = list(range(30000, 40000, 50))

    port_idx = 0

    all_jobs = []

    # Build job list
    for cfg in configs:
        route_path = cfg["route_path"]
        routes = sorted(
            [x for x in os.listdir(route_path) if x.endswith(".xml")],
            key=lambda s: int(s.split("_")[-1].replace(".xml", ""))
        )

        # routes = [x for x in os.listdir(route_path) if x.endswith(".xml")]

        for seed in cfg["seeds"]:
            seed = str(seed)

            base_dir = os.path.join(cfg["out_root"], cfg["agent"], cfg["benchmark"], seed)

            for sub in ["run", "res", "out", "err", "viz"]:
                os.makedirs(os.path.join(base_dir, sub), exist_ok=True)

            for route in routes:
                route_id = route.split("_")[-1].replace(".xml", "").zfill(3)

                job = {
                    "cfg": cfg,
                    "route": os.path.join(route_path, route),
                    "route_id": route_id,
                    "seed": seed,
                    "viz_path": os.path.join(base_dir, "viz", route_id),
                    "result_file": os.path.join(base_dir, "res", f"{route_id}_res.json"),
                    "log_file": os.path.join(base_dir, "out", f"{route_id}_out.log"),
                    "err_file": os.path.join(base_dir, "err", f"{route_id}_err.log"),
                    "tries": cfg["tries"]
                }

                all_jobs.append(job)

    print(f"Running {len(all_jobs)} jobs sequentially...")

    # Run in sequence (NO multiprocessing)
    for job in tqdm(all_jobs):
        port = port_list[port_idx % len(port_list)]
        tm_port = tm_port_list[port_idx % len(tm_port_list)]
        port_idx += 1

        route_id = job["route_id"]
        seed = job["seed"]

        tries_left = job["tries"]

        while tries_left > 0:
            print(f"\n=== RUNNING route={route_id} seed={seed} tries_left={tries_left} ===\n")

            retcode = run_one_job(job, port, tm_port)

            if job_finished_successfully(job):
                print(f"✓ SUCCESS route={route_id} seed={seed}")
                break
            else:
                print(f"✗ FAILED route={route_id} seed={seed}")
                tries_left -= 1

        if tries_left == 0:
            print(f"!!! FINAL FAILURE route={route_id} seed={seed}")


# ============================================================
# CONFIG
# ============================================================
configs = [
    {
        "agent": "simlingo",
        "checkpoint": "/scratch/mcity_project_root/mcity_project/aryamanr/simlingo_checkpoints/simlingo/checkpoints/epoch=013.ckpt/pytorch_model.pt",
        "benchmark": "bench2drive",
        "route_path": "/home/aryamanr/simlingo_tome/leaderboard/data/bench2drive_split",
        "seeds": [1],
        "tries": 1,
        "out_root": "/home/aryamanr/simlingo_tome/eval_results/Bench2Drive",
        "carla_root": "/scratch/mcity_project_root/mcity_project/aryamanr/carla",
        "repo_root": "/home/aryamanr/simlingo_tome",
        "agent_file": "/home/aryamanr/simlingo_tome/team_code/agent_simlingo.py",
    }
]


if __name__ == "__main__":
    run_all_jobs_single(configs)
