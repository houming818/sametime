"""Fail closed if the selected GPU's power limit is not the agreed 270 W."""
import csv
import io
import math
import subprocess


def read_health(gpu_index=0):
    result = subprocess.run(
        ["nvidia-smi", "-i", str(gpu_index),
         "--query-gpu=power.limit,power.draw,temperature.gpu,memory.used,utilization.gpu",
         "--format=csv,noheader,nounits"],
        check=True, capture_output=True, text=True, timeout=10,
    )
    rows = list(csv.reader(io.StringIO(result.stdout)))
    if len(rows) != 1 or len(rows[0]) != 5:
        raise RuntimeError("unexpected GPU health response")
    power_limit, power_draw, temperature, memory, utilization = (float(v.strip()) for v in rows[0])
    if not all(math.isfinite(value) for value in (power_limit, power_draw, temperature, memory, utilization)):
        raise RuntimeError("nonfinite GPU health reading")
    if abs(power_limit - 270.0) > 0.5:
        raise RuntimeError(f"unexpected GPU power limit: {power_limit} W")
    return {"power_limit_w": power_limit, "power_draw_w": power_draw,
            "temperature_c": temperature, "memory_mib": memory, "utilization_percent": utilization}
