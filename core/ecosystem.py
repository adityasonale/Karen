"""
Start the services Karen depends on (llm-server, Veronica, ...) before Karen itself.

Services come from `config: ecosystem`, in order. One already listening on its port is
left alone; otherwise it is started, and the next one waits until its port accepts
connections. A service with no `port` (a worker) is always started and only checked
for not exiting within `startup_grace` seconds. Services Karen started are stopped when Karen exits. Their output goes to
logs/<name>.log. No `ecosystem` entry (Docker, the VM) means nothing is started.
"""
import atexit
import os
import signal
import socket
import subprocess
import sys
import time

from utils.logger import get_logger

logger = get_logger(__name__)

_started: list[tuple[str, subprocess.Popen]] = []

# Karen's own secrets (settings.py loads them from .env into os.environ). Kept out of
# services' environments: Docker Compose prefers the caller's environment over a
# project's .env, so the gateway would take Karen's LLM_SERVER_API_KEY as its own
# llm-server key and every model call would get a 401.
_KAREN_SECRETS = ("LLM_SERVER_API_KEY", "BENCH_API_KEY", "VERONICA_API_KEY", "KAREN_SERVER_ACCESS_KEY")


def _port_open(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=1):
            return True
    except OSError:
        return False


def _stop_started() -> None:
    for name, proc in reversed(_started):
        if proc.poll() is not None:
            continue
        logger.info(f"Stopping {name}")
        # Kill the whole tree: llm-server runs llama-server as its own child.
        if sys.platform == "win32":
            subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
        else:
            os.killpg(proc.pid, signal.SIGTERM)


def start_ecosystem(services: list[dict]) -> None:
    if not services:
        return
    atexit.register(_stop_started)
    os.makedirs("logs", exist_ok=True)
    env = {k: v for k, v in os.environ.items() if k not in _KAREN_SECRETS}

    for svc in services:
        name, host, port = svc["name"], svc.get("host", "127.0.0.1"), svc.get("port")
        if port is not None and _port_open(host, port):
            logger.info(f"{name} already running on {host}:{port}")
            continue

        log_path = os.path.join("logs", f"{name}.log")
        logger.info(f"Starting {name} (log: {log_path})")
        # Own process group, so Ctrl+C in Karen's console doesn't hit it directly;
        # _stop_started() shuts it down when Karen exits.
        group = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if sys.platform == "win32"
                 else {"start_new_session": True})
        with open(log_path, "ab") as log:
            proc = subprocess.Popen(svc["command"], cwd=svc["cwd"], env=env, stdout=log,
                                    stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, **group)
        _started.append((name, proc))

        if port is None:
            # No port to wait on (e.g. the Celery worker): give it a moment and make
            # sure it didn't die on startup (bad import, broker unreachable, ...).
            time.sleep(svc.get("startup_grace", 3))
            if proc.poll() is not None:
                raise RuntimeError(f"{name} exited during startup (code {proc.returncode}); see {log_path}")
            logger.info(f"{name} started (pid {proc.pid})")
            continue

        deadline = time.monotonic() + svc.get("startup_timeout", 60)
        while not _port_open(host, port):
            # Exit code 0 is fine: one-shot starters like `docker start` exit at once.
            if proc.poll() not in (None, 0):
                raise RuntimeError(f"{name} exited during startup (code {proc.returncode}); see {log_path}")
            if time.monotonic() > deadline:
                raise RuntimeError(f"{name} didn't open {host}:{port} in time; see {log_path}")
            time.sleep(0.5)
        logger.info(f"{name} is up on {host}:{port}")
