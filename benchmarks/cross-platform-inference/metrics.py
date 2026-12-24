import math
from collections.abc import Sequence
from statistics import mean, median


def summarize(milliseconds: Sequence[float], batch: int) -> dict[str, float]:
    if batch < 1 or not milliseconds or any(t <= 0 or not math.isfinite(t) for t in milliseconds):
        raise ValueError("expected positive batch and finite positive durations")
    average = mean(milliseconds)
    return dict(
        mean_latency_ms=average,
        median_latency_ms=median(milliseconds),
        p95_latency_ms=sorted(milliseconds)[math.ceil(0.95 * len(milliseconds)) - 1],
        throughput_samples_per_second=1000 * batch / average,
    )
