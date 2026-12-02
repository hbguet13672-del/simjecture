"""Measure the phase of a linear, right-handed mode in the native solver."""
import cmath
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import scipy
from scipy.linalg import expm

runtime = Path(os.environ.get("ATHENA_RUNTIME", "/opt/acs-capabilities/athena-mhd-bb328f4"))
binary = runtime / "bin/athena-cpaw"
deck = runtime / "share/athinput.cpaw1d"
duration = 0.1
k = 2 * math.pi


def field_mode(path):
    rows = [
        list(map(float, row.split()))
        for row in path.read_text().splitlines()
        if row.strip() and not row.startswith("#")
    ]
    return sum(row[8] * cmath.exp(-1j * k * row[1]) for row in rows) / len(rows)


def measure(coefficient, cells=64, directory=None):
    command = [str(binary), "-i", str(deck), f"domain1/Nx1={cells}",
               f"time/tlim={duration}", f"output1/dt={duration}",
               f"problem/Q_H={coefficient}"]
    with open(directory / "run.log", "w") as log:
        subprocess.run(command, cwd=directory, stdout=log, stderr=subprocess.STDOUT, check=True)
    ratio = field_mode(directory / "cpaw.0001.tab") / field_mode(directory / "cpaw.0000.tab")
    measured = -cmath.phase(ratio) / duration
    expected = k * (math.sqrt(1 + (0.5 * k * coefficient)**2) + 0.5 * k * coefficient)
    return {
        "Q_H": coefficient, "Nx1": cells, "t": duration,
        "frequency": measured, "analytic_frequency": expected,
        "relative_frequency_error": abs(measured / expected - 1),
        "amplitude_ratio": abs(ratio),
    }


if __name__ == "__main__":
    rotation = np.array([[0.0, -math.pi / 2], [math.pi / 2, 0.0]])
    if not np.allclose(expm(rotation), [[0.0, -1.0], [1.0, 0.0]], rtol=0, atol=1e-12):
        raise RuntimeError("SciPy matrix exponential failed its analytic rotation check")
    results = []
    for coefficient in (0.0, 0.1):
        with TemporaryDirectory(dir=".") as tmp:
            results.append(measure(coefficient, directory=Path(tmp).resolve()))
    passed = all(
        item["relative_frequency_error"] < 0.01 and abs(item["amplitude_ratio"] - 1) < 0.01
        for item in results
    )
    Path("athena-health.json").write_text(json.dumps(
        {
            "ideal_and_hall_modes": passed,
            "measurements": results,
            "python_dependencies": {
                "executable": sys.executable,
                "numpy": np.__version__,
                "scipy": scipy.__version__,
                "scipy_linalg_expm": True,
            },
        }, indent=2) + "\n"
    )
