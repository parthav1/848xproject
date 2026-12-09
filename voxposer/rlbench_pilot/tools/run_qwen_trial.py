"""Start local Qwen, run smoke tests or RLBench, and stop it in one allocation."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from local_llm import MODEL, MODEL_PROFILES


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--port", type=int, default=0,
                        help="Local server port; 0 selects a free port for this trial")
    parser.add_argument("--model", choices=list(MODEL_PROFILES), default=MODEL)
    parser.add_argument("--workload", choices=["smoke", "rlbench"], default="smoke")
    parser.add_argument("--tasks", nargs="+", default=["PushButton", "TakeLidOffSaucepan"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--episode-timeout", type=int, default=600)
    parser.add_argument("--startup-timeout", type=int, default=3600,
                        help="Includes the initial model download (seconds)")
    args = parser.parse_args()
    output = (args.output or ROOT / "runs" / datetime.now(timezone.utc).strftime("qwen-%Y%m%dT%H%M%S%fZ")).resolve()
    if output.exists():
        parser.error("Use a new output directory to preserve earlier trial results")
    client_python = ROOT / ".venv-client/bin/python"
    server_python = ROOT / ".venv-llm/bin/python"
    for executable in (client_python, server_python):
        if not executable.exists():
            parser.error(f"Missing {executable}; run tools/setup_qwen.sh first")
    # Shared nodes may already have another server on 8000. Select a free port
    # unless explicitly supplied, and pass the same endpoint to every worker.
    import socket
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", args.port))
        args.port = probe.getsockname()[1]
    output.mkdir(parents=True)
    env = dict(os.environ)
    env["HF_HOME"] = env.get("HF_HOME", str(ROOT / ".cache/huggingface"))
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    env["TMPDIR"] = str(ROOT / ".cache/tmp")
    Path(env["TMPDIR"]).mkdir(parents=True, exist_ok=True)
    env["PATH"] = str(server_python.parent) + os.pathsep + env.get("PATH", "")
    env["VOXPOSER_LLM_PORT"] = str(args.port)
    env["VOXPOSER_LLM_URL"] = f"http://127.0.0.1:{args.port}/v1"
    env["VOXPOSER_LLM_MODEL"] = args.model
    # Resolve the checkpoint once and serve that exact revision. The same SHA
    # namespaces cached programs and is saved with GPU/package information.
    metadata_code = """
import importlib.metadata, json, os, socket, torch
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download
from local_llm import MODEL_PROFILES, validate_gpu_memory
if not torch.cuda.is_available():
    raise RuntimeError('Run the trial inside your GPU allocation')
model = os.environ['VOXPOSER_LLM_MODEL']
profile = MODEL_PROFILES[model]
if profile['dtype'] == 'bfloat16' and not torch.cuda.is_bf16_supported():
    raise RuntimeError('Allocated GPU does not support BF16 activations')
validate_gpu_memory(torch.cuda.get_device_properties(0).total_memory, model)
requested = os.environ.get('VOXPOSER_MODEL_REVISION', 'main')
if os.environ.get('HF_HUB_OFFLINE') == '1':
    revision = Path(snapshot_download(model, revision=requested, local_files_only=True)).name
else:
    revision = HfApi().model_info(model, revision=requested).sha
print(json.dumps({'revision': revision, **profile, 'hostname': socket.gethostname(),
    'slurm_job_id': os.environ.get('SLURM_JOB_ID'),
    'gpu': torch.cuda.get_device_name(0),
    'gpu_memory_bytes': torch.cuda.get_device_properties(0).total_memory,
    'torch': torch.__version__, 'cuda': torch.version.cuda,
    'vllm': importlib.metadata.version('vllm'),
    'transformers': importlib.metadata.version('transformers')}))
"""
    metadata = subprocess.run([str(server_python), "-c", metadata_code],
                              env=env, check=False, capture_output=True, text=True, timeout=120)
    if metadata.returncode:
        (output / "preflight.log").write_text(metadata.stderr)
        raise RuntimeError(f"GPU/model preflight failed: {metadata.stderr.strip()}")
    info = json.loads(metadata.stdout)
    info.update(model=args.model, workload=args.workload, api_base=env["VOXPOSER_LLM_URL"],
                max_model_len=8192,
                max_num_seqs=1, gpu_memory_utilization=0.90, enforce_eager=True,
                started_utc=datetime.now(timezone.utc).isoformat())
    if args.workload == "rlbench":
        info.update(tasks=args.tasks, seeds=args.seeds, variation=0,
                    episode_timeout=args.episode_timeout)
    (output / "environment.json").write_text(json.dumps(info, indent=2) + "\n")
    env["VOXPOSER_LLM_RUN"] = f"{info['revision']}-{info['dtype']}-{info['quantization'] or 'unquantized'}-v1"
    print(f"Trial: {output}", flush=True)

    def handle_termination(signum, frame):
        raise KeyboardInterrupt("Trial terminated")

    signal.signal(signal.SIGTERM, handle_termination)
    with (output / "server.log").open("w") as log:
        server = subprocess.Popen(
            ["bash", str(ROOT / "tools/serve_qwen.sh"), "--revision", info["revision"]],
            env=env, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            deadline = time.monotonic() + args.startup_timeout
            while True:
                if server.poll() is not None:
                    raise RuntimeError(f"Server exited with {server.returncode}; see {output / 'server.log'}")
                try:
                    with urlopen(f"http://127.0.0.1:{args.port}/health", timeout=2) as response:
                        if response.status == 200:
                            break
                except (URLError, TimeoutError):
                    pass
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Server startup timed out; see {output / 'server.log'}")
                time.sleep(2)
            command = [str(client_python), str(ROOT / "tools/smoke_qwen.py"), "--output", str(output)]
            if args.workload == "rlbench":
                command = [str(client_python), str(ROOT / "tools/run_rlbench_suite.py"),
                           "--output", str(output), "--tasks", *args.tasks,
                           "--seeds", *map(str, args.seeds),
                           "--episode-timeout", str(args.episode_timeout)]
            worker = subprocess.Popen(command, env=env)
            try:
                return worker.wait()
            finally:
                if worker.poll() is None:
                    worker.terminate()
                    try:
                        worker.wait(timeout=20)
                    except subprocess.TimeoutExpired:
                        worker.kill()
                        worker.wait()
        finally:
            # Stop only the process group created by this trial, including workers.
            try:
                os.killpg(server.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                server.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(server.pid, signal.SIGKILL)
                server.wait()


if __name__ == "__main__":
    raise SystemExit(main())
