#!/usr/bin/env python3
"""Small shared core for Jiangsu Cloud radar native-layer analysis."""
from __future__ import annotations

import json
import math
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

from netCDF4 import Dataset
import numpy as np


def load_config(path: str, root_override: str | None = None) -> dict:
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    root = Path(root_override or os.environ.get("PROJECT_ROOT") or Path(path).resolve().parents[1]).resolve()
    cfg["project_root"] = root
    for key in ("observation_dir", "work_dir", "output_dir", "figure_dir", "log_dir", "radar_qc_dir"):
        value = Path(os.path.expandvars(str(cfg[key])))
        cfg[key] = value if value.is_absolute() else root / value
    cfg["wrf_run_root"] = Path(os.environ.get("WRF_RUN_ROOT", os.path.expandvars(str(cfg["wrf_run_root"]))))
    nmc_value = Path(os.environ.get("NMC_B_FILE", os.path.expandvars(str(cfg["nmc_b_file"]))))
    cfg["nmc_b_file"] = nmc_value if nmc_value.is_absolute() else root / nmc_value
    for key in ("work_dir", "output_dir", "figure_dir", "log_dir"):
        cfg[key].mkdir(parents=True, exist_ok=True)
    return cfg


def heights(cfg: dict) -> np.ndarray:
    dz = float(cfg["height_spacing_km"])
    return np.arange(float(cfg["height_min_km"]) + dz / 2.0, float(cfg["height_max_km"]), dz)


def json_dump(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def decode_text(value) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def analysis_time(dataset: Dataset) -> datetime:
    text = str(dataset.getncattr("analysis_time_utc"))
    return datetime.fromisoformat(text.replace("Z", "+00:00")).astimezone(timezone.utc).replace(tzinfo=None)


def time_strings(dataset: Dataset) -> list[datetime]:
    if "Times" not in dataset.variables:
        return []
    rows = []
    for row in np.asarray(dataset.variables["Times"][:]):
        if row.dtype.kind == "S":
            text = b"".join(row.tolist()).decode("ascii")
        else:
            text = "".join(str(value) for value in row.tolist())
        rows.append(datetime.strptime(text.strip("\x00"), "%Y-%m-%d_%H:%M:%S"))
    return rows


def locate_background(cfg: dict, valid: datetime) -> tuple[Path, int, datetime]:
    cycle = valid - timedelta(hours=12)
    folder = cfg["wrf_run_root"] / "cycles" / cycle.strftime("%Y%m%d%H") / "wrf"
    exact = folder / f"wrfout_d02_{valid:%Y-%m-%d_%H}:00:00"
    candidates = [exact] if exact.exists() else sorted(folder.glob("wrfout_d02_*"))
    for path in candidates:
        with Dataset(path) as dataset:
            times = time_strings(dataset)
        if not times and path == exact:
            return path, 0, cycle
        for index, stamp in enumerate(times):
            if stamp == valid:
                return path, index, cycle
    raise FileNotFoundError(f"No previous-cycle f12 d02 background for valid={valid} under {folder}")


def time_slice(variable, index: int) -> np.ndarray:
    values = np.asarray(variable[index] if variable.ndim >= 3 else variable[:], dtype=float)
    return np.squeeze(values)


def nearest_cell(lat: np.ndarray, lon: np.ndarray, target_lat: float, target_lon: float) -> tuple[int, int, float]:
    scale = math.cos(math.radians(target_lat))
    distance2 = (lat - target_lat) ** 2 + ((lon - target_lon) * scale) ** 2
    j, i = np.unravel_index(int(np.nanargmin(distance2)), distance2.shape)
    return int(j), int(i), float(np.sqrt(distance2[j, i]) * 111.2)


def column(dataset: Dataset, name: str, time_index: int, j: int, i: int) -> np.ndarray:
    return np.squeeze(np.asarray(dataset.variables[name][time_index, :, j, i], dtype=float))


def interp(z: np.ndarray, values: np.ndarray, target: np.ndarray, nonnegative: bool = False) -> np.ndarray:
    valid = np.isfinite(z) & np.isfinite(values)
    if valid.sum() < 2:
        raise ValueError("Fewer than two finite WRF levels")
    zz, vv = z[valid], values[valid]
    order = np.argsort(zz); zz, vv = zz[order], vv[order]
    zz, keep = np.unique(zz, return_index=True)
    result = np.interp(target, zz, vv[keep])
    return np.maximum(result, 0.0) if nonnegative else result


def relative_humidity(temperature: np.ndarray, pressure: np.ndarray, qv: np.ndarray) -> np.ndarray:
    vapor_pressure = qv * pressure / np.maximum(0.622 + qv, 1.0e-12)
    tc = temperature - 273.15
    saturation = 611.2 * np.exp(17.67 * tc / np.maximum(tc + 243.5, 1.0))
    return np.clip(100.0 * vapor_pressure / np.maximum(saturation, 1.0), 0.0, 100.0)


def wrf_profile(dataset: Dataset, time_index: int, j: int, i: int, target: np.ndarray) -> dict[str, np.ndarray]:
    pressure = column(dataset, "P", time_index, j, i) + column(dataset, "PB", time_index, j, i)
    theta = column(dataset, "T", time_index, j, i) + 300.0
    temperature = theta * np.power(np.maximum(pressure, 1.0) / 100000.0, 287.05 / 1004.0)
    qv = np.maximum(column(dataset, "QVAPOR", time_index, j, i), 0.0)
    zero = np.zeros_like(qv)
    hydrometeors = {
        name: np.maximum(column(dataset, name, time_index, j, i), 0.0) if name in dataset.variables else zero
        for name in ("QCLOUD", "QICE", "QRAIN", "QSNOW", "QGRAUP")
    }
    geopotential = column(dataset, "PH", time_index, j, i) + column(dataset, "PHB", time_index, j, i)
    z_interface = geopotential / 9.80665
    z_mass = 0.5 * (z_interface[:-1] + z_interface[1:])
    terrain_variable = dataset.variables["HGT"]
    terrain = float(terrain_variable[time_index, j, i] if terrain_variable.ndim == 3 else terrain_variable[j, i])
    z_agl_km = (z_mass - terrain) / 1000.0
    rho_d = pressure / np.maximum(287.05 * temperature * (1.0 + 0.61 * qv), 1.0)
    concentration = {name: 1000.0 * rho_d * values for name, values in hydrometeors.items()}
    return {
        "temperature_k": interp(z_agl_km, temperature, target),
        "pressure_hpa": interp(z_agl_km, pressure / 100.0, target),
        "relative_humidity_pct": interp(z_agl_km, relative_humidity(temperature, pressure, qv), target),
        "lwc_background_g_m3": interp(z_agl_km, concentration["QCLOUD"], target, True),
        "iwc_background_g_m3": interp(z_agl_km, concentration["QICE"], target, True),
        "rwc_background_g_m3": interp(z_agl_km, concentration["QRAIN"], target, True),
        "swc_background_g_m3": interp(z_agl_km, concentration["QSNOW"], target, True),
        "gwc_background_g_m3": interp(z_agl_km, concentration["QGRAUP"], target, True),
        "terrain_m": np.full(len(target), terrain),
    }


def native_wrf_profile(dataset: Dataset, time_index: int, j: int, i: int,
                       expected_levels: int = 64) -> dict[str, np.ndarray]:
    """Return the unchanged WRF mass levels and their exact geopotential boundaries."""
    pressure = column(dataset, "P", time_index, j, i) + column(dataset, "PB", time_index, j, i)
    theta = column(dataset, "T", time_index, j, i) + 300.0
    temperature = theta * np.power(np.maximum(pressure, 1.0) / 100000.0, 287.05 / 1004.0)
    qv = np.maximum(column(dataset, "QVAPOR", time_index, j, i), 0.0)
    zero = np.zeros_like(qv)
    hydrometeors = {
        name: np.maximum(column(dataset, name, time_index, j, i), 0.0) if name in dataset.variables else zero
        for name in ("QCLOUD", "QICE", "QRAIN", "QSNOW", "QGRAUP")
    }
    geopotential = column(dataset, "PH", time_index, j, i) + column(dataset, "PHB", time_index, j, i)
    terrain_variable = dataset.variables["HGT"]
    terrain = float(terrain_variable[time_index, j, i] if terrain_variable.ndim == 3 else terrain_variable[j, i])
    interface_km = geopotential / 9.80665 / 1000.0 - terrain / 1000.0
    height_km = 0.5 * (interface_km[:-1] + interface_km[1:])
    if len(height_km) != int(expected_levels):
        raise ValueError(f"Expected {expected_levels} WRF mass levels, found {len(height_km)}")
    if np.any(np.diff(interface_km) <= 0.0):
        raise ValueError("WRF native geopotential interfaces are not strictly increasing")
    rho_d = pressure / np.maximum(287.05 * temperature * (1.0 + 0.61 * qv), 1.0)
    concentration = {name: 1000.0 * rho_d * values for name, values in hydrometeors.items()}
    return {
        "model_level": np.arange(len(height_km), dtype=int),
        "height_km": height_km,
        "layer_bottom_km": interface_km[:-1],
        "layer_top_km": interface_km[1:],
        "temperature_k": temperature,
        "pressure_hpa": pressure / 100.0,
        "relative_humidity_pct": relative_humidity(temperature, pressure, qv),
        "lwc_background_g_m3": concentration["QCLOUD"],
        "iwc_background_g_m3": concentration["QICE"],
        "rwc_background_g_m3": concentration["QRAIN"],
        "swc_background_g_m3": concentration["QSNOW"],
        "gwc_background_g_m3": concentration["QGRAUP"],
        "terrain_m": np.full(len(height_km), terrain),
    }


def aggregate_to_native_layers(z_km: np.ndarray, values: np.ndarray,
                               lower: np.ndarray, upper: np.ndarray,
                               linear_z: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Aggregate radar gates inside exact WRF layer boundaries."""
    z = np.asarray(z_km, float); x = np.asarray(values, float)
    result = np.full(len(lower), np.nan); counts = np.zeros(len(lower), dtype=int)
    for level, (bottom, top) in enumerate(zip(lower, upper)):
        use = np.isfinite(z) & np.isfinite(x) & (z >= bottom) & (z < top)
        counts[level] = int(np.count_nonzero(use))
        if not counts[level]:
            continue
        if linear_z:
            result[level] = 10.0 * np.log10(np.mean(10.0 ** (np.clip(x[use], -100.0, 100.0) / 10.0)))
        else:
            result[level] = float(np.nanmedian(x[use]))
    return result, counts


def bin_observations(z_km: np.ndarray, values: np.ndarray, target: np.ndarray, tolerance: float) -> np.ndarray:
    result = np.full(len(target), np.nan)
    for index, center in enumerate(target):
        use = np.isfinite(z_km) & np.isfinite(values) & (np.abs(z_km - center) <= tolerance)
        if np.any(use):
            result[index] = float(np.nanmedian(values[use]))
    return result


def robust_variance(values: np.ndarray, cfg: dict) -> float:
    finite = np.asarray(values, float); finite = finite[np.isfinite(finite)]
    if len(finite) < 2:
        return np.nan
    lower, upper = np.quantile(finite, [float(cfg["r_outlier_lower_quantile"]), float(cfg["r_outlier_upper_quantile"])])
    retained = finite[(finite >= lower) & (finite <= upper)]
    return float(np.var(retained, ddof=1)) if len(retained) >= 2 else np.nan


def robust_location(values: np.ndarray) -> float:
    finite = np.asarray(values, float); finite = finite[np.isfinite(finite)]
    return float(np.median(finite)) if len(finite) else np.nan


def active_nodes(active: np.ndarray, stride: int) -> np.ndarray:
    active = np.asarray(active, bool)
    candidates = set(np.arange(0, len(active), max(1, stride)).tolist())
    nodes: set[int] = set()
    starts = np.flatnonzero(active & np.r_[True, ~active[:-1]])
    ends = np.flatnonzero(active & np.r_[~active[1:], True])
    for start, end in zip(starts, ends):
        nodes.update(index for index in candidates if start <= index <= end)
        nodes.add(int(start)); nodes.add(int(end))
    return np.asarray(sorted(nodes), int)


def expand_controls(n: int, active: np.ndarray, nodes: np.ndarray, values: np.ndarray) -> np.ndarray:
    result = np.zeros(n)
    starts = np.flatnonzero(active & np.r_[True, ~active[:-1]])
    ends = np.flatnonzero(active & np.r_[~active[1:], True])
    for start, end in zip(starts, ends):
        use = (nodes >= start) & (nodes <= end)
        local_nodes, local_values = nodes[use], values[use]
        if len(local_nodes) == 1:
            result[start:end + 1] = local_values[0]
        elif len(local_nodes) > 1:
            grid = np.arange(start, end + 1)
            result[grid] = np.interp(grid, local_nodes, local_values)
    return result


def scatter_density(x: np.ndarray, y: np.ndarray, lower: float, upper: float, bins: int = 80) -> np.ndarray:
    """Return the untransformed local 2-D-bin sample count for every point."""
    edges = np.linspace(lower, upper, bins + 1)
    counts, _, _ = np.histogram2d(np.asarray(x, float), np.asarray(y, float), bins=(edges, edges))
    ix = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, bins - 1)
    iy = np.clip(np.searchsorted(edges, y, side="right") - 1, 0, bins - 1)
    return counts[ix, iy]
