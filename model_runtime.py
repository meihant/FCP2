"""Shared model lifecycle from the original FCP2 notebook."""
import os, sys, subprocess, signal, time, socket, json
from urllib.parse import urlparse
from openai import OpenAI


def configure(**settings):
    """Set notebook model settings before starting a locally owned service."""
    allowed = {"ENTITY", "TRIPLE", "JUDGE", "GPU_IDS", "QWEN_GPU", "JUDGE_TP",
               "JUDGE_PP", "JUDGE_NODES", "MODEL_PATHS", "VLLM", "LOGS",
               "STARTUP_TIMEOUT", "NETWORK_INTERFACE"}
    if set(settings) != allowed:
        raise ValueError(f"Expected settings: {sorted(allowed)}")
    stop_models()
    globals().update(settings)

# Models run one at a time, so their GPU memory is not added together.
# Run stop_models() to release the service started by this notebook.
if "_active_server" not in globals():
    _active_server = None

def stop_models():
    global _active_server
    if _active_server is None:
        return
    process = _active_server["process"]
    try:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=10)
    except ProcessLookupError:
        pass
    # The leader can exit before its workers; release the whole owned group.
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    _active_server = None

def model_ready(config):
    with OpenAI(base_url=config["base_url"], api_key=config["api_key"],
                timeout=5, max_retries=0) as client:
        return config["model"] in {item.id for item in client.models.list().data}

def start_model(stage):
    global _active_server
    config = {"entity": ENTITY, "triple": TRIPLE, "judge": JUDGE}[stage]
    gpu_ids = GPU_IDS if stage == "judge" else QWEN_GPU
    tp, pp = (JUDGE_TP, JUDGE_PP) if stage == "judge" else (1, 1)
    nodes = JUDGE_NODES if stage == "judge" else 1
    signature = (MODEL_PATHS[stage], config["model"], config["base_url"], gpu_ids, tp, pp, nodes)
    if _active_server is not None and _active_server["stage"] == stage:
        if _active_server["signature"] == signature and _active_server["process"].poll() is None and model_ready(config):
            return
    stop_models()
    if not VLLM.is_file():
        raise FileNotFoundError("Install the fcp2-vllm conda environment from README first.")
    url = urlparse(config["base_url"])
    if url.scheme != "http" or url.hostname != "127.0.0.1" or not url.port or url.path.rstrip("/") != "/v1":
        raise ValueError("Local startup requires an http://127.0.0.1:PORT/v1 URL.")
    # Fail if another service owns the port; never stop unrelated services.
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind(("127.0.0.1", url.port))
    if len(gpu_ids.split(",")) * nodes < tp * pp:
        raise ValueError(f"{stage} needs {tp * pp} visible GPUs; edit GPU_IDS and parallel sizes.")
    if tp * pp % nodes:
        raise ValueError("The parallel size must be divisible by the node count.")
    command = [str(VLLM), "serve", MODEL_PATHS[stage],
               "--served-model-name", config["model"], "--host", "127.0.0.1", "--port", str(url.port),
               "--tensor-parallel-size", str(tp), "--pipeline-parallel-size", str(pp),
               "--max-model-len", "16384", "--max-num-seqs", "1",
               "--gpu-memory-utilization", "0.85", "--enforce-eager", "--seed", "42",
               "--generation-config", "vllm"]
    if stage == "judge":
        command += ["--tokenizer-mode", "deepseek_v4", "--reasoning-parser", "deepseek_v4",
                    "--kv-cache-dtype", "fp8", "--moe-backend", "marlin"]
    else:
        command += ["--language-model-only", "--reasoning-parser", "qwen3"]
    log_path = LOGS / (stage + ".log")
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu_ids, "VLLM_API_KEY": config["api_key"]}
    if nodes > 1:
        if not os.getenv("SLURM_JOB_ID"):
            raise RuntimeError("Multi-node startup requires an existing Slurm GPU allocation.")
        hosts = subprocess.check_output(["scontrol", "show", "hostnames", os.environ["SLURM_JOB_NODELIST"]], text=True).split()
        if socket.gethostname().split(".")[0] != hosts[0].split(".")[0]:
            raise RuntimeError("Run Jupyter on the first allocated GPU node.")
        # Every node executes the same vLLM command with its own rank.
        address_code = """import socket, os, fcntl, struct
def node_ip():
    name = os.getenv('GLOO_SOCKET_IFNAME', '')
    if not name:
        return socket.gethostbyname(socket.gethostname())
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        data = fcntl.ioctl(sock.fileno(), 0x8915, struct.pack('256s', name.encode()))
    return socket.inet_ntoa(data[20:24])
"""
        if NETWORK_INTERFACE:
            env["GLOO_SOCKET_IFNAME"] = NETWORK_INTERFACE
        master = subprocess.check_output([sys.executable, "-c", address_code + "print(node_ip())"], env=env, text=True).strip()
        command += ["--distributed-executor-backend", "mp", "--nnodes", str(nodes),
                    "--master-addr", master, "--master-port", "29583"]
        worker = address_code + """
import json, sys
rank = int(os.environ['SLURM_PROCID'])
os.environ['VLLM_HOST_IP'] = node_ip()
args = json.loads(sys.argv[1]) + ['--node-rank', str(rank)]
if rank:
    args += ['--headless']
os.execv(args[0], args)
"""
        command = ["srun", "--overlap", f"--nodes={nodes}", f"--ntasks={nodes}", "--ntasks-per-node=1",
                   f"--gpus-per-task={tp * pp // nodes}", "--kill-on-bad-exit=1",
                   str(VLLM.parent / "python"), "-c", worker, json.dumps(command)]
    with log_path.open("w") as log:
        process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
    _active_server = {"stage": stage, "process": process, "signature": signature}
    print(f"Starting {stage}; log: {log_path}")
    deadline = time.monotonic() + STARTUP_TIMEOUT
    try:
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError(f"{stage} exited with code {process.returncode}; see {log_path}")
            try:
                ready = model_ready(config)
            except Exception:
                ready = False
            if ready:
                print(stage, "ready")
                return
            time.sleep(2)
        raise TimeoutError(f"{stage} did not become ready; see {log_path}")
    except BaseException:
        stop_models()
        raise

