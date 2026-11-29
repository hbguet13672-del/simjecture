---
name: athena-mhd
description: Run an installed Princeton Athena C solver or compile a new workspace-local C problem generator.
---

# Native Athena C

Select the Athena registration enabled for the study in the workspace tool catalog. The current local builder is registered as `athena-mhd-bb328f4-r2`. Studies configured with the original registration use `athena-mhd-bb328f4`. Pass the selected name to the experiment call. It runs a Python driver with the system Python standard library and can invoke the native solver through `subprocess.run`. Use the capability argument on the experiment call so its runtime and source are mounted and recorded.

```python
lab.run("driver.py", capability="athena-mhd-bb328f4-r2", stage="exploration",
        outputs=["measurement.json"], key="native-pilot")
```

The revised driver receives its instrument root through `ATHENA_RUNTIME`. The fallback in the example supports the original installation. For example, this runs the supplied periodic wave case in a fresh directory.

```python
import os
import subprocess
from pathlib import Path

root = Path(os.environ.get("ATHENA_RUNTIME", "/opt/acs-capabilities/athena-mhd-bb328f4"))
output = Path("wave")
output.mkdir()
subprocess.run([root / "bin/athena-cpaw", "-i", root / "share/athinput.cpaw1d",
                "domain1/Nx1=64", "time/tlim=0.1", "output1/dt=0.1",
                "problem/Q_H=0.1"], cwd=output, check=True,
               stdout=subprocess.DEVNULL)
```

The ideal/Hall wave binary takes `problem/Q_H=0` or a nonnegative normalized Hall coefficient. The example driver reads the first Fourier mode from the primitive tabular fields to measure the phase frequency. The stock wave generator adjusts velocity polarization to its selected eigenmode. Its built-in `cpaw-errors.dat` uses the ideal wave translation as reference even for positive Hall coefficient. The other prebuilt binary is `bin/athena-shkset2d`, compiled for ideal MHD and initialized by `share/athinput.rj2a`. It evolves an oblique Riemann problem with upstream-defined boundaries.

Custom initial conditions, boundaries, and geometry use a C problem generator. The complete pinned upstream tree is in `share/upstream.tgz`. See `src/prob/`, `src/microphysics/get_eta.c`, and `src/bvals_mhd.c` inside the archive. A loose copy of the upstream Hall-enabled generator is at `share/cpaw.c`. Declare your C file and local input deck in the experiment's `inputs`. The following commands run inside the Python driver. Athena configure creates a symbolic link in the build tree. Build in a temporary directory to keep generated links out of experiment artifacts. Write fields and measured results into the experiment working directory.

```python
from tempfile import TemporaryDirectory

with TemporaryDirectory(dir="/tmp") as tmp:
    build = Path(tmp) / "build"
    subprocess.run([root / "bin/athena-build", "case.c", build], check=True)
    subprocess.run([build / "bin/athena", "-i", "case.in", "problem/Q_H=0.0"], check=True)
```

A documented one-line local patch permits the exact ideal limit when all three diffusion coefficients vanish. Negative coefficients are still rejected. The patch is available at `share/allow-ideal-limit.patch`. The default build enables coupled adiabatic MHD, HLLD flux and resistivity in Cartesian coordinates. Extra arguments to `athena-build` are passed to upstream `configure`. Each generator defines its runtime parameters. Simulations requiring a matched Hall toggle should read `Q_Hall` from the input, set the density exponent `d_ind`, set the appropriate diffusion coefficients and define the upstream `get_eta_user` hook. Inspect `cpaw.c` for the interface and `microphysics/get_eta.c` for the standard coefficient convention. Use one compiled generator and matched boundary/initial conditions for comparisons that require them. Inspect evolved fields and declared units when extending to a new geometry. Each independent scientific input deck and diagnostic belongs in the experiment workspace.
