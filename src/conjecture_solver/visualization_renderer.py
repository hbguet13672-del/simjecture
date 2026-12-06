"""Small numeric readers for receipt-bound previews, isolated from the controller.

Unknown arrays retain index coordinates and unspecified units. OpenPMD mesh
metadata supplies physical coordinates when available. No solver is executed.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import zipfile

import numpy as np

MAX_ARRAY_BYTES = 32 * 1024**2
MAX_TEXT_BYTES = 2 * 1024**2


def _text(value):
    return value.decode(errors="replace") if isinstance(value, bytes) else str(value)


def _selection(shape):
    if not 1 <= len(shape) <= 3 or any(n == 0 for n in shape):
        return None
    cut = 1 if len(shape) == 3 else None
    selection, axes, note = [], [], []
    for axis, length in enumerate(shape):
        if axis == cut:
            selection.append(length // 2)
            note.append(f"axis {axis} slice index {length // 2}")
        else:
            step = max(1, math.ceil(length / (4096 if len(shape) == 1 else 256)))
            selection.append(slice(0, length, step))
            axes.append((axis, np.arange(0, length, step)))
            if step > 1:
                note.append(f"axis {axis} stride {step}")
    return tuple(selection), axes, "; ".join(note)


def _view(key, array, *, attrs=None):
    if array.dtype.kind not in "fiu" or array.dtype.itemsize > 8:
        return None
    selection = _selection(array.shape)
    if selection is None:
        return None
    slices, axes, note = selection
    values = np.asarray(array[slices], dtype=float)
    if values.size < 4 or not np.isfinite(values).any():
        return None
    attrs = attrs or {}
    coordinates = [indices for _, indices in axes]
    labels = [f"axis {axis} index" for axis, _ in axes]
    unit = "native values (unit unspecified)"
    required = {"axisLabels", "gridSpacing", "gridGlobalOffset"}
    if required <= attrs.keys():
        spacing = np.asarray(attrs["gridSpacing"], dtype=float)
        offset = np.asarray(attrs["gridGlobalOffset"], dtype=float)
        position = np.asarray(attrs.get("position", np.zeros(len(array.shape))), dtype=float)
        names = list(attrs["axisLabels"])
        grid_unit = float(attrs.get("gridUnitSI", 1.0))
        # Only Cartesian, C-order mesh metadata has the interpretation used here.
        cartesian = _text(attrs.get("geometry", "cartesian")) == "cartesian"
        c_order = _text(attrs.get("dataOrder", "C")) == "C"
        if (
            cartesian
            and c_order
            and len(names) == len(array.shape)
            and len(spacing) == len(offset) == len(position) == len(names)
        ):
            coordinates = [
                (offset[a] + (indices + position[a]) * spacing[a]) * grid_unit
                for a, indices in axes
            ]
            labels = [f"{_text(names[a])} (m)" for a, _ in axes]
            if len(array.shape) == 3:
                cut = array.shape[1] // 2
                physical = (offset[1] + (cut + position[1]) * spacing[1]) * grid_unit
                note += f"; {_text(names[1])}={physical:.6g} m"
    if "unitSI" in attrs and "unitDimension" in attrs:
        factor = float(attrs["unitSI"])
        dimension = tuple(float(x) for x in attrs["unitDimension"])
        units = {
            (1, 1, -3, -1, 0, 0, 0): "V/m",
            (0, 1, -2, -1, 0, 0, 0): "T",
            (-2, 0, 0, 1, 0, 0, 0): "A/m^2",
            (-3, 0, 1, 1, 0, 0, 0): "C/m^3",
            (-3, 1, 0, 0, 0, 0, 0): "kg/m^3",
            (0, 0, 0, 0, 0, 0, 0): "1",
        }
        if dimension in units and np.isfinite(factor):
            values *= factor
            unit = units[dimension]
    return dict(
        key=key,
        values=values,
        coordinates=coordinates,
        labels=labels,
        unit=unit,
        note=note or "all samples",
    )


def _hdf(path):
    import h5py

    views, datasets = [], []
    with h5py.File(path, "r") as file:
        # Do not follow external links or virtual datasets into unrecorded files.
        def walk(group, depth=0):
            if depth > 8 or len(datasets) >= 128:
                return
            for name in list(group.keys())[:256]:
                if not isinstance(group.get(name, getlink=True), h5py.HardLink):
                    continue
                item = group[name]
                if isinstance(item, h5py.Group):
                    if name != "particles":
                        walk(item, depth + 1)
                elif (
                    isinstance(item, h5py.Dataset)
                    and not item.is_virtual
                    and not item.external
                    and 1 <= item.ndim <= 3
                    and len(datasets) < 128
                ):
                    datasets.append(item.name)

        walk(file)

        def priority(name):
            key = name.lower()
            choices = ["/rho", "/e/z", "/e/x", "/b/y"]
            return next((i for i, suffix in enumerate(choices) if key.endswith(suffix)), 10), key

        for name in sorted(datasets, key=priority):
            dataset = file[name]
            attrs = dict(dataset.parent.attrs) | dict(dataset.attrs)
            view = _view(re.sub(r"^/data/[^/]+/", "", name), dataset, attrs=attrs)
            if view:
                group = dataset.parent
                while group.name != "/":
                    if "time" in group.attrs:
                        value = float(group.attrs["time"]) * float(group.attrs.get("timeUnitSI", 1))
                        view["time"] = f"t={value:.6g} s"
                        break
                    group = group.parent
                views.append(view)
            if len(views) == 4:
                break
    return views


def _numpy(path):
    if path.suffix.lower() == ".npy":
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        view = _view(path.stem, array)
        return [view] if view else []
    views = []
    with zipfile.ZipFile(path) as archive:
        allowed = {
            p.filename[:-4]
            for p in archive.infolist()
            if p.filename.endswith(".npy") and p.file_size <= MAX_ARRAY_BYTES
        }
    with np.load(path, allow_pickle=False) as arrays:
        for key in sorted(allowed)[:16]:
            try:
                view = _view(key, arrays[key])
            except ValueError:
                continue  # Object/pickle arrays are never deserialized.
            if view:
                views.append(view)
            if len(views) == 4:
                break
    return views


def _json(path):
    if path.stat().st_size > MAX_TEXT_BYTES:
        return []
    document = json.loads(path.read_text())
    views = []

    def visit(value, key="result", depth=0):
        if depth > 4 or len(views) >= 4:
            return
        if isinstance(value, dict):
            for k, child in list(value.items())[:64]:
                visit(child, f"{key}.{k}", depth + 1)
        elif isinstance(value, list) and 4 <= len(value) <= 100000:
            if all(isinstance(row, dict) for row in value):
                for k in list(value[0])[:8]:
                    column = [row.get(k) for row in value]
                    if all(type(x) in {int, float} for x in column):
                        visit(column, f"{key}.{k}", depth + 1)
            else:
                try:
                    array = np.asarray(value)
                    view = _view(key, array)
                    if view:
                        views.append(view)
                except (TypeError, ValueError):
                    pass

    visit(document)
    return views[:4]


def _table(path):
    if path.stat().st_size > MAX_TEXT_BYTES:
        return []
    lines = path.read_text().splitlines()
    data = [line for line in lines if line.strip() and not line.lstrip().startswith("#")]
    if len(data) < 4:
        return []
    delimiter = "," if "," in data[0] else "\t" if "\t" in data[0] else None
    split = (lambda line: line.split(delimiter)) if delimiter else str.split
    header = split(data[0])
    try:
        [float(item) for item in header]
        labels = []
    except ValueError:
        labels = header
        data = data[1:]
    if not labels:
        for line in lines[:8]:
            if line.lstrip().startswith("#") and "[0]" in line:
                labels = re.findall(r"\[\d+\](\S+)", line)
                break
    rows = []
    for line in data[:4096]:
        try:
            row = [float(item) for item in split(line)]
        except ValueError:
            return []
        if len(row) == len(header):
            rows.append(row)
    if len(rows) < 4:
        return []
    array = np.asarray(rows)
    x_axis = next((i for i, label in enumerate(labels) if label.lower().startswith("time")), None)
    views = []
    for column in range(min(array.shape[1], 12)):
        if column == x_axis or (x_axis is not None and column == 0):
            continue
        view = _view(
            labels[column] if column < len(labels) else f"column {column}", array[:, column]
        )
        if view:
            if x_axis is not None:
                view["coordinates"] = [array[: len(view["values"]), x_axis]]
                view["labels"] = [labels[x_axis]]
            view["note"] = f"first {len(rows)} rows" if len(data) > 4096 else "all rows"
            views.append(view)
        if len(views) == 4:
            break
    return views


def _plot(axis, view, *, limits=None):
    data = np.ma.masked_invalid(view["values"])
    if data.ndim == 1:
        axis.plot(view["coordinates"][0], data, linewidth=1)
        axis.set(xlabel=view["labels"][0], ylabel=view["unit"])
        axis.grid(alpha=0.2)
    else:
        low, high = limits or (None, None)
        artist = axis.pcolormesh(
            view["coordinates"][1],
            view["coordinates"][0],
            data,
            shading="nearest",
            cmap="RdBu_r" if view.get("difference") else "viridis",
            vmin=low,
            vmax=high,
        )
        axis.figure.colorbar(artist, ax=axis, label=view["unit"], shrink=0.85)
        axis.set(xlabel=view["labels"][1], ylabel=view["labels"][0])
    axis.set_title(view["key"] + "\n" + view.get("time", view["note"]), fontsize=10)


def _save(figure, folder, key):
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    name = hashlib.sha256(key.encode()).hexdigest()[:16] + ".png"
    temporary = folder / (name + ".tmp")
    FigureCanvasAgg(figure).print_png(temporary)
    temporary.replace(folder / name)
    figure.clear()
    return name


def render_sources(workspace, folder, sources):
    from matplotlib.figure import Figure
    from PIL import Image

    from .research_visualizations import IMAGES, _contained

    figures, issues, groups, numeric = [], [], {}, []
    for source in sources:
        path = _contained(workspace, source["name"])
        suffix = path.suffix.lower()
        if suffix in IMAGES:
            try:
                with Image.open(path) as image:
                    image.verify()
                figures.append(
                    dict(
                        file=source["name"],
                        existing=True,
                        caption=f"Recorded figure: {source['name']}",
                        sources=[source],
                    )
                )
            except (OSError, ValueError) as error:
                issues.append(f"{source['name']}: {type(error).__name__}")
        elif suffix in {".h5", ".hdf5"}:
            groups.setdefault(str(path.parent), []).append(source)
        else:
            numeric.append(source)
    for group in list(groups.values())[:2]:
        try:
            left = _hdf(_contained(workspace, group[0]["name"]))
            right = _hdf(_contained(workspace, group[-1]["name"])) if len(group) > 1 else []
            right_by_key = {v["key"]: v for v in right}
            if not left:
                continue
            columns = 3 if right else 1
            figure = Figure(figsize=(6 * columns, 3.3 * len(left)), layout="constrained", dpi=120)
            axes = figure.subplots(len(left), columns, squeeze=False)
            for index, view in enumerate(left):
                paired = right_by_key.get(view["key"])
                limits = None
                if paired and view["unit"] == paired["unit"]:
                    finite = [v["values"][np.isfinite(v["values"])] for v in [view, paired]]
                    limits = (
                        min(float(v.min()) for v in finite),
                        max(float(v.max()) for v in finite),
                    )
                _plot(axes[index, 0], view, limits=limits)
                if right:
                    if paired:
                        _plot(axes[index, 1], paired, limits=limits)
                    else:
                        axes[index, 1].set_axis_off()
                    if (
                        paired
                        and paired["unit"] == view["unit"]
                        and paired["values"].shape == view["values"].shape
                        and paired["labels"] == view["labels"]
                        and all(
                            np.array_equal(a, b)
                            for a, b in zip(paired["coordinates"], view["coordinates"], strict=True)
                        )
                    ):
                        delta = paired["values"] - view["values"]
                        bound = float(np.nanmax(np.abs(delta))) or 1.0
                        difference = dict(
                            paired,
                            values=delta,
                            difference=True,
                            key="last - first: " + view["key"],
                            time="matched grid",
                        )
                        _plot(axes[index, 2], difference, limits=(-bound, bound))
                    else:
                        axes[index, 2].set_axis_off()
            figure.suptitle(
                "Recorded mesh snapshots: first / last" if right else "Recorded mesh snapshot"
            )
            name = _save(figure, folder, json.dumps(group, sort_keys=True))
            notes = "; ".join(sorted({v["note"] for v in left + right}))
            caption = (
                " / ".join(s["name"] for s in group)
                + f"; {notes}. Matched units share a color scale."
            )
            figures.append(dict(file=name, caption=caption, sources=group))
        except (ImportError, OSError, ValueError, TypeError, KeyError) as error:
            issues.append(f"{group[0]['name']}: {type(error).__name__}: {str(error)[:180]}")
    for source in numeric:
        if len([f for f in figures if not f.get("existing")]) >= 4:
            break
        try:
            path = _contained(workspace, source["name"])
            suffix = path.suffix.lower()
            views = (
                _numpy(path)
                if suffix in {".npz", ".npy"}
                else _json(path)
                if suffix == ".json"
                else _table(path)
            )
            if not views:
                continue
            figure = Figure(figsize=(10, 2.7 * len(views)), layout="constrained", dpi=120)
            axes = figure.subplots(len(views), 1, squeeze=False)
            for axis, view in zip(axes[:, 0], views, strict=True):
                _plot(axis, view)
            figure.suptitle(source["name"], fontsize=11)
            name = _save(figure, folder, source["name"] + source["sha256"])
            figures.append(
                dict(
                    file=name,
                    caption=f"Array preview: {source['name']}; "
                    "index coordinates and native values unless labeled otherwise.",
                    sources=[source],
                )
            )
        except (OSError, ValueError, TypeError, KeyError, zipfile.BadZipFile) as error:
            issues.append(f"{source['name']}: {type(error).__name__}: {str(error)[:180]}")
    return figures, issues
