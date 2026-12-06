# Simulation figures and artifact groups

Minimal studies now create `VISUALIZATIONS.md` and `VISUALIZATIONS.html` alongside
the results index. The downloadable HTML gallery embeds small images within a
24 MiB source budget so it can be opened as a portable local document.
The monitor and conversation list artifacts under their recorded
research direction, including the current subproblem hierarchy. Postprocessing
without its own direction inherits an explicitly recorded parent experiment's
direction. Study-wide files and artifacts without a link have separate groups;
filenames are never used to guess their scientific ownership.

On each report refresh the host processes at most two new terminal experiments.
It collects recorded raster figures and creates bounded previews from local numeric
NPY/NPZ, JSON arrays, diagnostic tables and HDF5 meshes. OpenPMD Cartesian meshes
use their saved coordinates, field units and physical time. Matched first/last
snapshots share color scales; a difference is shown only when coordinates, shape
and units match. Generic arrays use explicitly labeled indices and unspecified
units. Failed and exploratory runs retain their original status in the gallery.

Rendering runs in a separate process with a 12-second timeout, 2 GiB address-space
limit, bounded file selection and array sampling. Source bytes are checked against
their experiment receipt. Existing input snapshots, raw arrays, experiment receipts
and reviewed reports are not rewritten. Rendering failures are recorded in the
per-experiment visualization manifest and do not fail the numerical experiment.
Unchanged previews are cached; modified or missing sources invalidate them.

To build a gallery for an existing local study without rerunning its simulations:

```bash
python -m conjecture_solver.research_visualizations /path/to/study
```

Large worker-resident arrays are not downloaded automatically. Run a recorded
analysis on that worker and collect compact PNG outputs. Scalar-only summaries,
archives and unsupported formats receive a reason rather than an invented plot.
HDF5 previews require the existing optional `h5py` dependency.

The research instructions also require scientifically labeled key fields,
trajectories, conservation/error histories and relevant comparisons as declared
outputs. Final report drafting must inspect the gallery and embed the decisive
available figures. Generic previews help inspect saved data; domain-specific
plots still need appropriate physical observables, units and controls. Animations
require actual saved temporal samples and are not fabricated from two endpoints.
