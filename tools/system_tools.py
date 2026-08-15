from datetime import datetime, date, timedelta
import psutil
import subprocess
from sandbox.manager import SandboxManager


def get_time() -> str:
    str_time = datetime.now().strftime("%H:%M:%S")
    return str_time

def get_date() -> str:
    today = date.today().strftime("%B %d, %Y")
    return today


def get_battery_level() -> str:
    battery = psutil.sensors_battery()
    sec_left = battery.secsleft
    time_left = timedelta(seconds=sec_left)

    results = {
        "battery": battery.percent,
        "power_plugged": battery.power_plugged,
        "time_left": time_left
    }

def get_cpu_usage(interval: float = 1.0) -> dict:
    """
    Collect CPU usage statistics.
    Args:
        interval: Time (in seconds) over which CPU usage is measured.
    Returns:
        Dictionary containing CPU statistics.
    """

    return {
        "usage_percent": psutil.cpu_percent(interval=interval),
        "per_core_usage": psutil.cpu_percent(interval=None, percpu=True),
        "logical_cores": psutil.cpu_count(logical=True),
        "physical_cores": psutil.cpu_count(logical=False),
    }

def get_memory_usage() -> dict:
    """
    Collect system memory statistics.
    Returns:
        Dictionary containing RAM and swap memory information.
    """

    memory = psutil.virtual_memory()
    swap = psutil.swap_memory()

    return {
        "total": memory.total,
        "available": memory.available,
        "used": memory.used,
        "free": memory.free,
        "percent": memory.percent,
        "cached": getattr(memory, "cached", None),
        "buffers": getattr(memory, "buffers", None),

        "swap": {
            "total": swap.total,
            "used": swap.used,
            "free": swap.free,
            "percent": swap.percent,
        }
    }

def get_network_usage() -> dict:
    """
    Collect network I/O statistics.
    """

    net = psutil.net_io_counters()

    return {
        "bytes_sent": net.bytes_sent,
        "bytes_received": net.bytes_recv,
        "packets_sent": net.packets_sent,
        "packets_received": net.packets_recv,
        "errors_in": net.errin,
        "errors_out": net.errout,
        "dropped_in": net.dropin,
        "dropped_out": net.dropout,
    }

def get_processes(limit: int = 10) -> list[dict]:
    """
    Return the top processes sorted by CPU usage.
    """

    processes = []
    for proc in psutil.process_iter(
        [
            "pid",
            "name",
            "username",
            "cpu_percent",
            "memory_percent",
            "status",
        ]
    ):

        try:
            processes.append(proc.info)
        except (
            psutil.NoSuchProcess,
            psutil.AccessDenied,
            psutil.ZombieProcess,
        ):
            continue

    processes.sort(
        key=lambda p: p["cpu_percent"],
        reverse=True,
    )

    return processes[:limit]

from pathlib import Path


class FileSystemTools:
    def __init__(self, workspace: str):
        self.workspace = Path(workspace).resolve()

    def _safe_path(self, path: str) -> Path:
        """Resolve a path and ensure it stays inside the workspace."""
        target = (self.workspace / path).resolve()

        if target != self.workspace and self.workspace not in target.parents:
            raise PermissionError("Access outside workspace is not allowed")

        return target

    def list_files(self, path: str = ".") -> list[str]:
        """List files and directories inside the given workspace path."""
        target = self._safe_path(path)

        if not target.exists():
            raise FileNotFoundError(f"Path does not exist: {path}")

        if not target.is_dir():
            raise NotADirectoryError(f"Not a directory: {path}")
        
        return [
            str(item.relative_to(self.workspace))
            for item in target.iterdir()
        ]

    def read_file(self, path: str) -> str:
        """Read a text file."""
        target = self._safe_path(path)

        if not target.exists():
            raise FileNotFoundError(f"File does not exist: {path}")

        if not target.is_file():
            raise IsADirectoryError(f"Not a file: {path}")
        return target.read_text(encoding="utf-8")

    def write_file(self, path: str, content: str) -> str:
        """Write content to a file inside the workspace."""
        target = self._safe_path(path)

        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")

        return f"Successfully wrote {path}"

    def search_files(self, query: str, path: str = ".") -> list[dict]:
        """Search for text inside files recursively."""
        target = self._safe_path(path)

        if not target.exists():
            raise FileNotFoundError(f"Path does not exist: {path}")

        results = []

        for file in target.rglob("*"):
            if not file.is_file():
                continue

            try:
                content = file.read_text(encoding="utf-8")
            except (UnicodeDecodeError, PermissionError):
                continue

            for line_number, line in enumerate(content.splitlines(), start=1):
                if query.lower() in line.lower():
                    results.append({
                        "file": str(file.relative_to(self.workspace)),
                        "line": line_number,
                        "content": line.strip(),
                    })

        if not results:
            return "No match found in the searched files."
        return results

class CodingTools:
    def __init__(self, sandbox_manager: SandboxManager, workspace: str):
        self.sandbox = sandbox_manager
        self.workspace = Path(workspace).resolve()
        self.file_snapshots: dict[str, list[str]] = {}

    def _safe_path(self, path: str) -> Path:
            """Resolve a path and ensure it stays inside the workspace."""
            target = (self.workspace / path).resolve()
    
            if target != self.workspace and self.workspace not in target.parents:
                raise PermissionError("Access outside workspace is not allowed")
    
            return target

    def write_file(self, path: str, content: str) -> str:
            """Write content to a file inside the workspace."""
            target = self._safe_path(path)

            # 1. Snapshot before overwrite
            try:
                old_content = target.read_text(encoding="utf-8")
            except FileNotFoundError:
                old_content = ""

            # 2. Store snapshot in state
            if path not in self.file_snapshots:
                self.file_snapshots[path] = []
            self.file_snapshots[path].append(old_content)

            # 3. Write new content
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")

            # 4. Return diff instead of success message
            diff = self._compute_diff(old_content, content, path)
            return diff if diff else f"No changes detected in {path}."

    def _compute_diff(self, old: str, new: str, path: str) -> str:
        lines = difflib.unified_diff(
            old.splitlines(keepends=True),
            new.splitlines(keepends=True),
            fromfile=f"a/{path}",
            tofile=f"b/{path}",
        )
        return "".join(lines)

    def apply_patch(self, path: str, patch: str) -> str:
        """
        Apply a unified diff patch to a file.
        
        Args:
            path: Path to the file to patch (relative to workspace)
            patch: Unified diff patch string
        
        Returns:
            Success or error message
        """
        file_path = Path(self.workspace) / path

        # content = file_path.read_text()
        # search = search.replace("\\n", "\n")
        # replace = replace.replace("\\n", "\n")
        
        if not file_path.exists():
            return f"Error: File {path} does not exist"
        
        # Dry run first to validate the patch
        dry_run = subprocess.run(
            ["patch", "--dry-run", str(file_path)],
            input=patch.encode(),
            capture_output=True
        )
        
        if dry_run.returncode != 0:
            return f"Patch validation failed: {dry_run.stderr.decode()}"
        
        # Apply the patch
        result = subprocess.run(
            ["patch", str(file_path)],
            input=patch.encode(),
            capture_output=True
        )
        
        if result.returncode != 0:
            return f"Patch failed: {result.stderr.decode()}"
        
        # Clean up .orig file that patch creates
        orig_file = file_path.with_suffix(file_path.suffix + ".orig")
        if orig_file.exists():
            orig_file.unlink()
        
        return f"Patch applied successfully to {path}"

    def run_tests(self) -> dict:
        """
        Run the project's test suite using pytest.

        Returns:
            A dictionary containing the test result, return code,
            standard output, and standard error.

        """
        # result = subprocess.run(
        #     ["pytest"],
        #     cwd=self.workspace,
        #     capture_output=True,
        #     text=True,
        #     timeout=120,
        # )
        result = self.sandbox.exec(["pytest"], timeout=120)

        return {
            "success": result.returncode == 0,
            "return_code": result.returncode,
            "stdout": result.stdout,
            "stderr": result.stderr,
        }
