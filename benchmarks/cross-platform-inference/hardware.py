"""Host snapshot and process counters for the CPU provider."""

import platform
from pathlib import Path
from time import perf_counter

import psutil


def cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            key, _, value = line.partition(":")
            if key.strip() in {"model name", "Hardware", "Model"} and value.strip():
                return value.strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def inventory() -> dict[str, object]:
    try:
        clock = psutil.cpu_freq()
    except (OSError, NotImplementedError, psutil.Error):
        clock = None
    return dict(
        cpu_architecture=platform.machine() or "unknown",
        cpu_model=cpu_model(),
        operating_system=platform.platform(),
        available_memory_bytes=psutil.virtual_memory().available or None,
        clock_mhz=clock.current if clock and clock.current > 0 else None,
        logical_cpus=psutil.cpu_count(),
        psutil_version=psutil.__version__,
    )


class ProcessSample:
    def __init__(self) -> None:
        self.process = psutil.Process()
        self.peak = self.process.memory_info().rss
        self.cpu = self.seconds()
        self.start = perf_counter()

    def seconds(self) -> float:
        times = self.process.cpu_times()
        return float(times.user + times.system)

    def observe(self) -> None:
        self.peak = max(self.peak, self.process.memory_info().rss)

    def utilization(self, cores: int | None) -> float | None:
        elapsed = perf_counter() - self.start
        used = self.seconds() - self.cpu
        if not cores or elapsed <= 0:
            return None
        return min(100.0, max(0.0, 100 * used / elapsed / cores))
