from datetime import datetime, date, timedelta
import psutil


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

class MonitoringService:
    def collect_system_metrics(self):
        return {
            "cpu": get_cpu_usage(),
            "memory": get_memory_usage(),
            "network": get_network_usage(),
            "battery": get_battery_level(),
            "processes": get_processes(),
        }