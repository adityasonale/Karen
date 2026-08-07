from dataclasses import dataclass
import threading
from utils.logger import get_logger
from tools.system_tools import get_cpu_usage, get_memory_usage, get_network_usage, get_battery_level, get_processes

logger = get_logger(__name__)

@dataclass
class HealthIssue:
    metric: str
    severity: str
    message: str
    value: float
    threshold: float

class MonitoringService:
    def collect_system_metrics(self):
        return {
            "cpu": get_cpu_usage(),
            "memory": get_memory_usage(),
            "network": get_network_usage(),
            "battery": get_battery_level(),
            "processes": get_processes(),
        }

    def collect_cpu_metrics(self):
        cpu_usage = get_cpu_usage()
        return cpu_usage


    def collect_memory_metrics(self):
        memory_usage = get_memory_usage()
        return memory_usage


    def collect_network_metrics(self):
        network_usage = get_network_usage()
        return network_usage


    def collect_battery_metrics(self):
        battery_level = get_battery_level()
        return battery_level


    def collect_process_metrics(self):
        processes = get_processes()
        return processes


class CPUHealthEvaluator:
    def __init__(self, warning_threshold=80, critical_threshold=90):
        self.warning_threshold = warning_threshold
        self.critical_threshold = critical_threshold

    def evaluate(self, cpu_metrics: dict):
        usage = cpu_metrics.get("cpu", 0)
        if usage >= self.critical_threshold:
            return HealthIssue(
                metric="CPU Usage",
                severity="critical",
                message=f"CPU usage is critically high at {usage}%",
                value=usage,
                threshold=self.critical_threshold
            )

        elif usage >= self.warning_threshold:
            return HealthIssue(
                metric="CPU Usage",
                severity="warning",
                message=f"CPU usage is high at {usage}%",
                value=usage,
                threshold=self.warning_threshold
            )
        return None

class MemoryHealthEvaluator:
    def __init__(self, warning_threshold=80, critical_threshold=90):
        self.warning_threshold = warning_threshold
        self.critical_threshold = critical_threshold

    def evaluate(self, memory_metrics: dict):
        usage = memory_metrics.get("memory", 0)
        if usage >= self.critical_threshold:
            return HealthIssue(
                metric="Memory Usage",
                severity="critical",
                message=f"Memory usage is critically high at {usage}%",
                value=usage,
                threshold=self.critical_threshold
            )

        elif usage >= self.warning_threshold:
            return HealthIssue(
                metric="Memory Usage",
                severity="warning",
                message=f"Memory usage is high at {usage}%",
                value=usage,
                threshold=self.warning_threshold
            )
        return None

class NetworkHealthEvaluator:
    def __init__(self, warning_threshold=80, critical_threshold=90):
        self.warning_threshold = warning_threshold
        self.critical_threshold = critical_threshold

    def evaluate(self, network_metrics: dict):
        usage = network_metrics.get("network", 0)
        if usage >= self.critical_threshold:
            return HealthIssue(
                metric="Network Usage",
                severity="critical",
                message=f"Network usage is critically high at {usage}%",
                value=usage,
                threshold=self.critical_threshold
            )

        elif usage >= self.warning_threshold:
            return HealthIssue(
                metric="Network Usage",
                severity="warning",
                message=f"Network usage is high at {usage}%",
                value=usage,
                threshold=self.warning_threshold
            )
        return None

class BatteryEvaluator:
    def __init__(self, warning_threshold=30, critical_threshold=10):
        self.warning_threshold = warning_threshold
        self.critical_threshold = critical_threshold

    def evaluate(self, battery_metrics: dict):
        level = battery_metrics.get("battery", 100)
        if level <= self.critical_threshold:
            return HealthIssue(
                metric="Battery Level",
                severity="critical",
                message=f"Battery level is critically low at {level}%",
                value=level,
                threshold=self.critical_threshold
            )

        elif level <= self.warning_threshold:
            return HealthIssue(
                metric="Battery Level",
                severity="warning",
                message=f"Battery level is low at {level}%",
                value=level,
                threshold=self.warning_threshold
            )
        return None