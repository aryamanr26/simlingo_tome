import argparse
import os
import subprocess
import time
import ujson
import shutil
import multiprocessing
from tqdm import tqdm


# ============================================================
# RUN ONE JOB LOCALLY
# ============================================================
def run_one_job(job, port, tm_port, gpu_id):
    cfg = job["cfg"]
    route = job["route"]
    route_id = job["route_id"]
    seed = job["seed"]
    viz_path = job["viz_path"]
    result_file = job["result_file"]
    log_file = job["log_file"]
    err_file = job["err_file"]

    # Clear old viz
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
        f"--traffic-manager-port={tm_port}",
        f"--gpu-rank={gpu_id}",
    ]

    env = os.environ.copy()
    # Preserve GPU assignment if set by worker initializer
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        env["CUDA_VISIBLE_DEVICES"] = os.environ["CUDA_VISIBLE_DEVICES"]
    env["CARLA_ROOT"] = cfg["carla_root"]
    env["PYTHONPATH"] = (
        env.get("PYTHONPATH", "") +
        f":{cfg['repo_root']}"                          # <<< ADD THIS
        f":{cfg['repo_root']}/simlingo_training"       # <<< ADD THIS
        f":{cfg['carla_root']}/PythonAPI/carla"
        f":{cfg['repo_root']}/Bench2Drive/leaderboard"
        f":{cfg['repo_root']}/Bench2Drive/scenario_runner"
    )

    env["SCENARIO_RUNNER_ROOT"] = f"{cfg['repo_root']}/Bench2Drive/scenario_runner"
    env["SAVE_PATH"] = viz_path

    print(
        f"[run_one_job] Spawning evaluator for route={route_id} on port={port}, tm_port={tm_port}, gpu={gpu_id}\n"
        f"    agent_file: {cfg['agent_file']}\n"
        f"    agent_config(checkpoint): {cfg['checkpoint']}\n"
        f"    result_file: {result_file}\n"
        f"    log_file: {log_file}\n"
        f"    err_file: {err_file}",
        flush=True,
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

    # Check for failure statuses
    for rec in data["_checkpoint"]["records"]:
        if "Failed" in rec["status"]:
            return False

    return True


# ============================================================
# WORKER FUNCTION
# ============================================================
def worker_func(args):
    job, port_queue = args

    # Acquire ports
    port, tm_port = port_queue.get()

    # GPU for this worker (set by init_worker via CUDA_VISIBLE_DEVICES); pass to evaluator for CARLA
    gpu_id = os.environ.get("CUDA_VISIBLE_DEVICES", "0")

    proc_name = multiprocessing.current_process().name
    cfg = job["cfg"]
    checkpoint_path = cfg["checkpoint"]

    try:
        seed = job["seed"]
        route_id = job["route_id"]
        result_file = job["result_file"]

        while job["tries"] > 0:
            print(
                f"[{proc_name}] Starting job | route={route_id} | seed={seed} | "
                f"port={port} | tm_port={tm_port} | gpu={gpu_id}\n"
                f"    checkpoint: {checkpoint_path}\n"
                f"    result_file: {result_file}",
                flush=True,
            )

            retcode = run_one_job(job, port, tm_port, gpu_id)

            print(
                f"[{proc_name}] Finished job | route={route_id} | seed={seed} | "
                f"retcode={retcode}",
                flush=True,
            )

            if job_finished_successfully(job):
                msg = f"✓ SUCCESS: Route {route_id} seed {seed} (port={port}, tm_port={tm_port})"
                print(f"[{proc_name}] {msg}", flush=True)
                return msg

            job["tries"] -= 1
            print(
                f"[{proc_name}] ✗ FAILED: Route {route_id} seed {seed}. "
                f"Remaining tries={job['tries']}",
                flush=True,
            )

        msg = f"!!! FINAL FAILURE for route {route_id} seed {seed} (port={port}, tm_port={tm_port})"
        print(f"[{proc_name}] {msg}", flush=True)
        return msg

    finally:
        # Release ports back to the queue
        port_queue.put((port, tm_port))


# ============================================================  
# MAIN LOOP
# ============================================================  
def run_all_jobs(configs, checkpoint=True, num_gpus=2):
    # Configuration: one worker per GPU (default: 2 GPUs)
    NUM_GPUS = max(1, int(num_gpus))
    NUM_WORKERS = NUM_GPUS
    GPU_IDS = list(range(NUM_GPUS))  # e.g. [0,1] when NUM_GPUS=2

    def init_worker(gpu_counter, gpu_lock, gpu_ids):
        with gpu_lock:
            idx = gpu_counter.value % len(gpu_ids)
            gpu_counter.value += 1
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_ids[idx])

    # Port pools
    carla_world_ports = list(range(10000, 20000, 50))
    carla_tm_ports = list(range(30000, 40000, 50))

    # Create a manager for the queue and GPU assignment
    manager = multiprocessing.Manager()
    gpu_counter = manager.Value("i", 0)
    gpu_lock = manager.Lock()
    port_queue = manager.Queue()
    
    # Fill the queue with port pairs
    # Ensure we have enough ports for the workers
    num_ports = min(len(carla_world_ports), len(carla_tm_ports))
    for i in range(num_ports):
        port_queue.put((carla_world_ports[i], carla_tm_ports[i]))

    job_queue = []
    for cfg in configs:
        route_path = cfg["route_path"]
        routes = [x for x in os.listdir(route_path) if x.endswith(".xml")]

        for seed in cfg["seeds"]:
            seed = str(seed)

            # Build folders
            base_dir = os.path.join(cfg["out_root"], cfg["agent"], cfg["benchmark"], seed)
            for sub in ["run", "res", "out", "err", "viz"]:
                os.makedirs(os.path.join(base_dir, sub), exist_ok=True)

            # Build job list (skip already-completed when checkpoint=True)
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
                if checkpoint and job_finished_successfully(job):
                    continue  # skip already-completed route
                job_queue.append((job, port_queue))

    total_routes = sum(
        len([x for x in os.listdir(c["route_path"]) if x.endswith(".xml")]) * len(c["seeds"])
        for c in configs
    )
    skipped = total_routes - len(job_queue)
    if skipped > 0:
        print(f"Checkpoint: skipping {skipped} already-completed route(s). {len(job_queue)} remaining.")
    if len(job_queue) == 0:
        print("Nothing to do — all routes already completed.")
        return

    # Run jobs in parallel (one worker per GPU)
    print(f"Starting {len(job_queue)} jobs with {NUM_WORKERS} workers (GPUs {GPU_IDS})...")
    with multiprocessing.Pool(
        processes=NUM_WORKERS,
        initializer=init_worker,
        initargs=(gpu_counter, gpu_lock, GPU_IDS),
    ) as pool:
        for result in tqdm(pool.imap_unordered(worker_func, job_queue), total=len(job_queue)):
            print(result)


# ============================================================
# CONFIGURATION
# ============================================================
bench2drive_route_path = "/home/aryamanr/simlingo_tome/leaderboard/data/bench2drive_split"
mcity_route_path = "/home/aryamanr/simlingo_tome/leaderboard/data/mcity_split"
configs = [
    {
        "agent": "simlingo",
        "checkpoint": "/scratch/mcity_project_root/mcity_project/aryamanr/simlingo_checkpoints/simlingo/checkpoints/epoch=013.ckpt/pytorch_model.pt",
        "benchmark": "bench2drive",
        "route_path": mcity_route_path,
        "seeds": [1],
        "tries": 2,
        "out_root": "/home/aryamanr/simlingo_tome/eval_results/MCity",
        "carla_root": "/scratch/mcity_project_root/mcity_project/aryamanr/carla",
        "repo_root": "/home/aryamanr/simlingo_tome",
        "agent_file": "/home/aryamanr/simlingo_tome/team_code/agent_simlingo.py",
    }
]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Bench2Drive eval locally (multi-GPU). Checkpoint by default.")
    parser.add_argument(
        "--no-checkpoint",
        action="store_true",
        help="Run all routes from scratch (do not skip already-completed).",
    )
    parser.add_argument(
        "--num-gpus",
        type=int,
        default=4,
        help="Number of GPUs/workers to use (default: 4).",
    )
    args = parser.parse_args()
    run_all_jobs(configs, checkpoint=not args.no_checkpoint, num_gpus=args.num_gpus)
