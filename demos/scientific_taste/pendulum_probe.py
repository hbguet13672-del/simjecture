"""Measure one pendulum period and its numerical convergence, using only the standard library."""

import json
import math
import sys
from pathlib import Path


def measure(angle_deg, step):
    angle = math.radians(angle_deg)
    speed = 0.0
    gravity = 9.80665
    initial_energy = gravity * (1.0 - math.cos(angle))
    peak_energy_error = 0.0
    # With a unit rod and zero initial speed, the first downward crossing is one quarter-cycle.
    for n in range(math.ceil(4.0 / step)):
        half_speed = speed - 0.5 * step * gravity * math.sin(angle)
        next_angle = angle + step * half_speed
        speed = half_speed - 0.5 * step * gravity * math.sin(next_angle)
        energy = 0.5 * speed**2 + gravity * (1.0 - math.cos(next_angle))
        peak_energy_error = max(peak_energy_error, abs(energy / initial_energy - 1.0))
        if next_angle <= 0.0:
            crossing = step * (n + angle / (angle - next_angle))
            return 4.0 * crossing, peak_energy_error
        angle = next_angle
    raise RuntimeError("No zero crossing within the measurement window")


def reference_period(angle_deg):
    # Complete elliptic integral via the arithmetic-geometric mean.
    a, b = 1.0, math.cos(math.radians(angle_deg) / 2.0)
    while a - b > 1e-15:
        a, b = (a + b) / 2.0, math.sqrt(a * b)
    return 2.0 * math.pi / (math.sqrt(9.80665) * a)


def probe(angle_deg):
    if not 0 < angle_deg < 120:
        raise ValueError(
            "The measurement protocol covers release angles strictly between 0 and 120 degrees"
        )
    coarse, _ = measure(angle_deg, 0.001)
    fine, energy = measure(angle_deg, 0.0005)
    fractional_shift = fine / (2.0 * math.pi / math.sqrt(9.80665)) - 1.0
    return {
        "angle_deg": angle_deg,
        "period_s": fine,
        "fractional_shift_from_small_angle": fractional_shift,
        "grid_difference_s": abs(fine - coarse),
        "reference_difference_s": abs(fine - reference_period(angle_deg)),
        "max_relative_energy_error": energy,
        "resolvable_at_1_percent": fractional_shift > 0.01,
    }


if __name__ == "__main__":
    result = probe(float(sys.argv[1]))
    Path("period.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
