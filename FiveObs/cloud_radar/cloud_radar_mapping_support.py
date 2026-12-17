#!/usr/bin/env python3
"""Standalone Cloud radar native-WRF-layer preparation and audit helpers.

The four identifiable control categories are QCLOUD, QICE, QRAIN and
QFROZEN=(QSNOW+QGRAUP).  Echo class is a probabilistic quality gate, not a
claimed hydrometeor truth product.  Low-confidence gates are excluded.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from netCDF4 import Dataset
import numpy as np
import pandas as pd
from scipy.optimize import minimize

import cloud_radar_core as core
from pamtra_forward import PamtraForward


CLASS_NAMES = {
    0: "UNCERTAIN_EXCLUDED",
    1: "LIQUID_CLOUD",
    2: "ICE_CLOUD",
    3: "LIQUID_PRECIPITATION",
    4: "FROZEN_OR_MELTING_PRECIPITATION",
}
SPECIES = ("QCLOUD", "QICE", "QRAIN", "QFROZEN")
EXPERIMENTS = ("NO_CLASS_ALL4", "CLASS_CLOUD2", "CLASS_ALL4")


def save_single_panel(fig, cfg: dict, stem: str, *, tiff: bool = False) -> None:
    """Save one independent panel; every heatmap owns its colorbar."""
    target = cfg["figure_dir"]
    target.mkdir(parents=True, exist_ok=True)
    fig.savefig(target / f"{stem}.png", dpi=600, bbox_inches="tight")
    fig.savefig(target / f"{stem}.pdf", bbox_inches="tight")
    if tiff:
        fig.savefig(target / f"{stem}.tiff", dpi=600, bbox_inches="tight", pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)


def nmc_b(cfg: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with np.load(cfg["nmc_b_file"], allow_pickle=False) as data:
        return (
            np.asarray(data["B_regularized"], float),
            np.asarray(data["height_agl_km"], float),
            np.asarray(data["state_names"]).astype(str),
        )


def sigmoid(value: np.ndarray | float) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(value, float), -30.0, 30.0)))


def wet_bulb_stull(temperature_k: np.ndarray, rh_pct: np.ndarray) -> np.ndarray:
    """Stull wet-bulb approximation (degC), used only as a phase feature."""
    t = np.asarray(temperature_k, float) - 273.15
    rh = np.clip(np.asarray(rh_pct, float), 1.0, 100.0)
    return (
        t * np.arctan(0.151977 * np.sqrt(rh + 8.313659))
        + np.arctan(t + rh)
        - np.arctan(rh - 1.676331)
        + 0.00391838 * np.power(rh, 1.5) * np.arctan(0.023101 * rh)
        - 4.686035
    )


def finite_feature(values: np.ndarray, neutral: float) -> np.ndarray:
    values = np.asarray(values, float)
    return np.where(np.isfinite(values), values, neutral)


def precipitation_connectivity(detectable: np.ndarray, height_km: np.ndarray) -> np.ndarray:
    """Mark contiguous echo layers connected to gates below 1 km AGL."""
    detectable = np.asarray(detectable, bool)
    connected = np.zeros_like(detectable)
    starts = np.flatnonzero(detectable & np.r_[True, ~detectable[:-1]])
    ends = np.flatnonzero(detectable & np.r_[~detectable[1:], True])
    for start, end in zip(starts, ends):
        if np.nanmin(height_km[start:end + 1]) <= 1.0:
            connected[start:end + 1] = True
    return connected


def classify_echo(profile: pd.DataFrame, cfg: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return class code, confidence, and WRF wet-bulb temperature.

    Radar moments determine precipitation evidence; WRF wet-bulb temperature
    determines the broad phase.  WRF hydrometeors contribute only 15% weak
    prior weight, reducing circular dependence on the background state.
    """
    ze = profile.ze_obs_dbz.to_numpy(float)
    velocity = finite_feature(profile.doppler_velocity_ms.to_numpy(float), 0.0)
    width = finite_feature(profile.spectrum_width_ms.to_numpy(float), 0.0)
    ldr = finite_feature(profile.ldr_db.to_numpy(float), -40.0)
    snr = finite_feature(profile.snr_db.to_numpy(float), 0.0)
    z = profile.height_km.to_numpy(float)
    detectable = np.isfinite(ze) & (ze > float(cfg["ze_assimilation_min_dbz"]))
    tw = wet_bulb_stull(
        profile.temperature_k.to_numpy(float),
        profile.relative_humidity_pct.to_numpy(float),
    )

    connected = precipitation_connectivity(detectable, z).astype(float)
    precip = (
        0.38 * sigmoid((ze - float(cfg["classification_precip_ze_center_dbz"])) / 4.0)
        + 0.23 * sigmoid((np.abs(velocity) - float(cfg["classification_precip_velocity_center_ms"])) / 0.25)
        + 0.19 * sigmoid((width - float(cfg["classification_precip_width_center_ms"])) / 0.15)
        + 0.15 * connected
        + 0.05 * sigmoid((snr - 3.0) / 2.0)
    )
    precip = np.clip(precip, 0.02, 0.98)
    transition = float(cfg["classification_temperature_transition_c"])
    warm = sigmoid(tw / transition)
    cold = 1.0 - warm
    melting = sigmoid((ldr - float(cfg["classification_melting_ldr_center_db"])) / 3.0)

    scores = np.column_stack([
        (1.0 - precip) * warm,
        (1.0 - precip) * cold,
        precip * warm * (1.0 - 0.25 * melting),
        precip * np.clip(cold + 0.35 * melting, 0.0, 1.0),
    ])
    prior = np.column_stack([
        profile.lwc_background_g_m3,
        profile.iwc_background_g_m3,
        profile.rwc_background_g_m3,
        profile.swc_background_g_m3 + profile.gwc_background_g_m3,
    ]).astype(float)
    prior = np.maximum(prior, 0.0)
    prior /= np.maximum(prior.sum(axis=1, keepdims=True), 1.0e-12)
    scores = 0.85 * scores + 0.15 * prior
    scores /= np.maximum(scores.sum(axis=1, keepdims=True), 1.0e-12)
    raw_code = 1 + np.argmax(scores, axis=1)
    confidence = np.max(scores, axis=1)
    second = np.partition(scores, -2, axis=1)[:, -2]
    margin = confidence - second
    accepted = (
        detectable
        & (confidence >= float(cfg["classification_minimum_confidence"]))
        & (margin >= float(cfg["classification_minimum_margin"]))
    )
    code = np.where(accepted, raw_code, 0).astype(np.uint8)
    return code, confidence, margin, tw, raw_code.astype(np.uint8)


def bin_moment(z_km: np.ndarray, values: np.ndarray, target: np.ndarray, tolerance: float) -> np.ndarray:
    return core.bin_observations(z_km, values, target, tolerance)


def audit_operator(cfg: dict) -> None:
    obs = sorted(cfg["observation_dir"].glob("jiangsu_ka_radar_obs_*.nc"))
    if not obs:
        raise FileNotFoundError(f"No new CF0 observation NetCDF in {cfg['observation_dir']}")
    required = {
        "reflectivity", "doppler_velocity", "spectrum_width", "signal_to_noise_ratio",
        "linear_depolarization_ratio", "instrument_clutter_flag",
    }
    with Dataset(obs[0]) as ds:
        missing = required - set(ds.variables)
        if missing:
            raise ValueError(f"New classification-ready observation file misses {sorted(missing)}")
        cf = np.ma.asarray(ds.variables["instrument_clutter_flag"][:]).compressed()
        if cf.size and np.any(cf != 0):
            raise ValueError("Assimilation observations contain CF!=0 gates")
    operator = PamtraForward(cfg)
    interfaces = np.linspace(0.0, 20.0, int(cfg["expected_wrf_mass_levels"]) + 1)
    z = 0.5 * (interfaces[:-1] + interfaces[1:])
    smoke = pd.DataFrame({
        "height_km": z,
        "layer_bottom_km": interfaces[:-1],
        "layer_top_km": interfaces[1:],
        "temperature_k": np.linspace(285.0, 225.0, len(z)),
        "pressure_hpa": 1013.25 * np.exp(-z / 7.5),
        "relative_humidity_pct": np.full(len(z), 80.0),
        "swc_background_g_m3": np.full(len(z), 1.0e-4),
        "gwc_background_g_m3": np.full(len(z), 1.0e-4),
    })
    operator.quiet = False
    q = np.full(len(z), 1.0e-4)
    ze = operator.four_category(smoke, q, q, q, q)
    if ze.shape != z.shape or not np.all(np.isfinite(ze)):
        raise RuntimeError("PAMTRA four-category Fortran smoke test failed")
    core.json_dump(cfg["output_dir"] / "operator_preflight.json", {
        "status": "PASS", "observation_files": len(obs), "CF0_only": True,
        "control_categories": list(SPECIES), "pamtra_scatterers": ["cloud_water", "ice_crystals", "rain", "snow", "graupel"],
        "vertical_mapping": "exact native WRF layer boundaries",
    })


def audit(cfg: dict) -> None:
    missing = [str(p) for p in (cfg["wrf_run_root"], cfg["nmc_b_file"], cfg["observation_dir"]) if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing required inputs:\n" + "\n".join(missing))
    b, z, names = nmc_b(cfg)
    expected_levels = int(cfg["expected_wrf_mass_levels"])
    dimension = 4 * expected_levels
    if b.shape != (dimension, dimension) or len(names) != dimension:
        raise ValueError(f"Expected four-category B={dimension}x{dimension}, got {b.shape}")
    if len(z) != expected_levels or not np.allclose(b, b.T, atol=1e-10):
        raise ValueError("NMC-B grid/symmetry audit failed")
    eigen = np.linalg.eigvalsh(b)
    if not np.all(np.isfinite(b)) or eigen.min() <= 0:
        raise ValueError("NMC-B is not finite positive definite")
    core.json_dump(cfg["output_dir"] / "audit.json", {
        "status": "PASS", "B_shape": list(b.shape), "B_species": list(SPECIES),
        "minimum_eigenvalue": float(eigen.min()), "condition_number": float(eigen.max() / eigen.min()),
    })


def prepare(cfg: dict) -> None:
    expected_levels = int(cfg["expected_wrf_mass_levels"])
    radar_top = float(cfg["radar_observation_top_km"])
    rows: list[dict] = []
    manifest: list[dict] = []
    cache = {}
    case_index = 0
    for obs_path in sorted(cfg["observation_dir"].glob("jiangsu_ka_radar_obs_*.nc")):
        with Dataset(obs_path) as obs:
            valid = core.analysis_time(obs)
            date_token = valid.strftime("%Y%m%d")
            if date_token not in set(cfg["statistics_dates"]):
                raise ValueError(f"Analysis date {date_token} is outside Cloud radar statistics_dates")
            data_split = "ALL_DATES"
            cache.setdefault(valid, core.locate_background(cfg, valid))
            wrf_path, wrf_t, cycle = cache[valid]
            with Dataset(wrf_path) as wrf:
                lat = core.time_slice(wrf.variables["XLAT"], wrf_t)
                lon = core.time_slice(wrf.variables["XLONG"], wrf_t)
                ids = [core.decode_text(v) for v in obs.variables["station_id"][:]]
                names = [core.decode_text(v) for v in obs.variables["station_name"][:]]
                for s, station_id in enumerate(ids):
                    start = int(obs.variables["profile_observation_start"][s])
                    count = int(obs.variables["profile_observation_count"][s])
                    if count <= 0:
                        continue
                    sl = slice(start, start + count)
                    z_obs = np.asarray(obs.variables["height_agl"][sl], float) / 1000.0
                    slat = float(obs.variables["station_latitude"][s]); slon = float(obs.variables["station_longitude"][s])
                    j, i, distance = core.nearest_cell(lat, lon, slat, slon)
                    background = core.native_wrf_profile(wrf, wrf_t, j, i, expected_levels)
                    lower = background["layer_bottom_km"]; upper = background["layer_top_km"]
                    mapped = {}
                    for key, variable, linear in (
                        ("ze_obs_dbz", "reflectivity", True),
                        ("doppler_velocity_ms", "doppler_velocity", False),
                        ("spectrum_width_ms", "spectrum_width", False),
                        ("snr_db", "signal_to_noise_ratio", False),
                        ("ldr_db", "linear_depolarization_ratio", False),
                    ):
                        values = np.asarray(obs.variables[variable][sl], float)
                        values = np.where(z_obs <= radar_top, values, np.nan)
                        mapped[key], _ = core.aggregate_to_native_layers(z_obs, values, lower, upper, linear_z=linear)
                    height = background["height_km"]
                    above = height > radar_top
                    for values in mapped.values(): values[above] = np.nan
                    detectable = np.isfinite(mapped["ze_obs_dbz"]) & (mapped["ze_obs_dbz"] > float(cfg["ze_assimilation_min_dbz"]))
                    if detectable.sum() < int(cfg["minimum_observation_levels"]):
                        continue
                    frame = pd.DataFrame({**background, **mapped})
                    echo_class, confidence, margin, tw, raw_class = classify_echo(frame, cfg)
                    case_id = f"{valid:%Y%m%d%H}_{station_id}"
                    source_time = float(obs.variables["source_profile_time"][s])
                    for level, z in enumerate(height):
                        rows.append({
                            "case_index": case_index, "case_id": case_id, "valid_time": valid.isoformat(), "data_split": data_split,
                            "cycle_time": cycle.isoformat(), "station_id": station_id, "station_name": names[s],
                            "station_latitude": slat, "station_longitude": slon, "wrf_j": j, "wrf_i": i,
                            "wrf_distance_km": distance, "source_profile_epoch_seconds": source_time,
                            "model_level": level, "height_km": z,
                            "layer_bottom_km": float(lower[level]), "layer_top_km": float(upper[level]),
                            "echo_class": int(echo_class[level]),
                            "echo_class_name": CLASS_NAMES[int(echo_class[level])],
                            "classification_confidence": float(confidence[level]),
                            "classification_margin": float(margin[level]),
                            "classification_raw_class": int(raw_class[level]),
                            "wet_bulb_temperature_c": float(tw[level]),
                            **{key: float(value[level]) for key, value in mapped.items()},
                            **{key: float(value[level]) for key, value in background.items()
                               if key not in {"model_level", "height_km", "layer_bottom_km", "layer_top_km"}},
                        })
                    accepted = echo_class > 0
                    manifest.append({
                        "case_index": case_index, "case_id": case_id, "valid_time": valid.isoformat(), "data_split": data_split,
                        "cycle_time": cycle.isoformat(), "station_id": station_id, "station_name": names[s],
                        "wrf_file": str(wrf_path), "wrf_time_index": wrf_t, "wrf_j": j, "wrf_i": i,
                        "wrf_distance_km": distance, "native_mass_levels": expected_levels,
                        "detected_levels": int(detectable.sum()),
                        "classified_levels": int(accepted.sum()), "uncertain_levels": int((detectable & ~accepted).sum()),
                    })
                    case_index += 1
    if not rows:
        raise RuntimeError("No CF0 radar/WRF profiles passed preparation")
    data = pd.DataFrame(rows)
    data.to_csv(cfg["work_dir"] / "prepared_profiles.csv.gz", index=False, compression="gzip")
    pd.DataFrame(manifest).to_csv(cfg["work_dir"] / "assimilation_manifest.csv", index=False)
    counts = data.loc[data.echo_class.gt(0)].groupby(["station_id", "echo_class_name"]).size().unstack(fill_value=0)
    counts.to_csv(cfg["output_dir"] / "classification_counts_by_station.csv")
    fig, axis = plt.subplots(figsize=(10, 5.5))
    counts.plot(kind="bar", stacked=True, ax=axis, colormap="tab10")
    axis.set(ylabel="Accepted native WRF layers", xlabel="Station", title="CF0 echo classification accepted by confidence threshold")
    axis.legend(title="Echo class", frameon=False, fontsize=8); axis.grid(axis="y", alpha=0.25)
    fig.tight_layout(); save_single_panel(fig, cfg, "classification_counts_by_station"); plt.close(fig)
    detectable_rows = data.loc[np.isfinite(data.ze_obs_dbz)].copy()
    for column, threshold, xlabel, stem in (
        ("classification_confidence", float(cfg["classification_minimum_confidence"]), "Maximum class probability", "classification_maximum_probability"),
        ("classification_margin", float(cfg["classification_minimum_margin"]), "First-minus-second probability", "classification_probability_margin"),
    ):
        fig, axis = plt.subplots(figsize=(6.8, 5.2), constrained_layout=True)
        for code in range(1, 5):
            use_class = detectable_rows.classification_raw_class.eq(code)
            axis.hist(detectable_rows.loc[use_class, column], bins=np.linspace(0, 1, 31),
                      histtype="step", lw=1.5, label=CLASS_NAMES[code])
        axis.axvline(threshold, color="k", ls="--", lw=1)
        axis.set(xlabel=xlabel, ylabel="Gate count", title="Jiangsu four-class screening diagnostic")
        axis.grid(alpha=.2); axis.legend(frameon=False, fontsize=7)
        save_single_panel(fig, cfg, stem); plt.close(fig)
    core.json_dump(cfg["output_dir"] / "preparation_qc.json", {
        "status": "PASS", "case_count": len(manifest), "profile_rows": len(rows),
        "classification_confidence_threshold": float(cfg["classification_minimum_confidence"]),
        "classification_margin_threshold": float(cfg["classification_minimum_margin"]),
        "detectable_gate_count": int(len(detectable_rows)),
        "accepted_classified_gate_count": int(detectable_rows.echo_class.gt(0).sum()),
        "uncertain_fraction": float(detectable_rows.echo_class.eq(0).mean()) if len(detectable_rows) else None,
        "class_names": CLASS_NAMES, "classifier_scope": "physically constrained probabilistic screening; not independent truth",
        "vertical_mapping": "radar gates aggregated inside exact native WRF geopotential layer boundaries",
        "radar_observation_top_km": radar_top,
    })


def case_profile(cfg: dict, case_index: int, background: bool = False) -> pd.DataFrame:
    if background:
        manifest = pd.read_csv(cfg["work_dir"] / "assimilation_manifest.csv")
        hit = manifest.loc[manifest.case_index.eq(case_index)]
        if hit.empty:
            return pd.DataFrame()
        path = cfg["work_dir"] / f"background_{hit.case_id.iloc[0]}.csv.gz"
        return pd.read_csv(path).sort_values("height_km") if path.exists() else pd.DataFrame()
    data = pd.read_csv(cfg["work_dir"] / "prepared_profiles.csv.gz")
    return data.loc[data.case_index.eq(case_index)].sort_values("height_km").copy()


def background_state(profile: pd.DataFrame, cfg: dict) -> np.ndarray:
    cloud_max = float(cfg["maximum_hydrometeor_content_g_m3"])
    precip_max = float(cfg["maximum_precip_hydrometeor_content_g_m3"])
    arrays = [
        np.clip(profile.lwc_background_g_m3.to_numpy(float), 0.0, cloud_max),
        np.clip(profile.iwc_background_g_m3.to_numpy(float), 0.0, cloud_max),
        np.clip(profile.rwc_background_g_m3.to_numpy(float), 0.0, precip_max),
        np.clip((profile.swc_background_g_m3 + profile.gwc_background_g_m3).to_numpy(float), 0.0, precip_max),
    ]
    return np.concatenate(arrays)
