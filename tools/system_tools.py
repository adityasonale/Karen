from datetime import datetime, date, timedelta
import psutil
import subprocess

from langchain_core.tools import tool


def get_time() -> str:
    str_time = datetime.now().strftime("%H:%M:%S")
    return str_time

def get_date() -> str:
    today = date.today().strftime("%B %d, %Y")
    return today


def get_battery_level() -> dict:
    """
    Battery metrics: {"battery": percent, "power_plugged": bool, "time_left": timedelta | None}.
    Empty dict when the machine has no battery (BatteryEvaluator then treats it as full).
    """
    battery = psutil.sensors_battery()
    if battery is None:
        return {}

    # psutil reports "unlimited"/"unknown" as negative sentinels
    time_left = timedelta(seconds=battery.secsleft) if battery.secsleft >= 0 else None

    return {
        "battery": battery.percent,
        "power_plugged": battery.power_plugged,
        "time_left": time_left,
    }


# ---------------------------------------------------------------------------
# Tools for SystemAgent. Docstrings and return values are read by the LLM.
# ---------------------------------------------------------------------------

@tool
def current_time() -> str:
    """Get the current local time."""
    return datetime.now().strftime("%I:%M %p").lstrip("0")


@tool
def current_date() -> str:
    """Get today's date, including the day of the week."""
    return date.today().strftime("%A, %B %d, %Y")


@tool
def battery_status() -> str:
    """Get this device's battery level, whether it is charging, and the estimated time left."""
    metrics = get_battery_level()
    if not metrics:
        return "This device has no battery (it runs on mains power)."
    status = "charging" if metrics["power_plugged"] else "on battery"
    text = f"Battery at {metrics['battery']:.0f}%, {status}"
    if metrics["time_left"] and not metrics["power_plugged"]:
        hours, rem = divmod(int(metrics["time_left"].total_seconds()), 3600)
        text += f", about {hours}h {rem // 60}m left"
    return text + "."


SYSTEM_TOOLS = [current_time, current_date, battery_status]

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
