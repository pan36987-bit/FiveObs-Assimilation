#!/usr/bin/env python3
"""Cloud radar 1D-Var on native WRF mass levels."""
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
import cloud_radar_mapping_support as support
from pamtra_forward import PamtraForward


SPECIES = ("QCLOUD", "QICE", "QRAIN", "QFROZEN")
EXPERIMENT = "CLOUD_RADAR_NATIVE_WRF_LEVEL_ANALYSIS_ONLY"


def figure_folder(cfg: dict, group: str) -> Path:
    folder = cfg["figure_dir"] / group
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def save_figure(fig, cfg: dict, group: str, stem: str, *, tiff: bool = False) -> None:
    folder = figure_folder(cfg, group)
    fig.savefig(folder / f"{stem}.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


def matrix_edges(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, float)
    if len(z) < 2:
        return np.asarray([z[0] - 0.05, z[0] + 0.05])
    middle = 0.5 * (z[:-1] + z[1:])
    return np.r_[z[0] - (middle[0] - z[0]), middle,
                 z[-1] + (z[-1] - middle[-1])]


def matrix_panel(axis, fig, z: np.ndarray, values: np.ndarray, title: str, label: str):
    finite = values[np.isfinite(values)]
    lower = float(np.nanmin(finite)) if finite.size else 0.0
    upper = float(np.nanmax(finite)) if finite.size else 1.0
    if upper <= lower:
        upper = lower + 1.0
    edges = matrix_edges(z)
    image = axis.imshow(values, origin="lower",
                        extent=(edges[0], edges[-1], edges[0], edges[-1]),
                        interpolation="nearest", cmap="jet", vmin=lower, vmax=upper,
                        aspect="equal")
    axis.set(title=title, xlabel="Height AGL (km)", ylabel="Height AGL (km)")
    bar = fig.colorbar(image, ax=axis, pad=.025)
    bar.set_label(label)
    return image


def nmc_b(cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    with np.load(cfg["nmc_b_file"], allow_pickle=False) as data:
        return np.asarray(data["B_regularized"], float), np.asarray(data["height_agl_km"], float)


def prepare(cfg: dict) -> None:
    """Prepare the audited CF0 profiles; class labels remain diagnostics only."""
    support.prepare(cfg)
    manifest = pd.read_csv(cfg["work_dir"] / "assimilation_manifest.csv")
    profiles = pd.read_csv(cfg["work_dir"] / "prepared_profiles.csv.gz")
    core.json_dump(cfg["output_dir"] / "cloud_radar_preparation.json", {
        "status": "PASS",
        "case_count": int(len(manifest)),
        "state_height_levels": int(cfg["expected_wrf_mass_levels"]),
        "observation_height_levels": int(cfg["expected_wrf_mass_levels"]),
        "gate_count": int(np.isfinite(profiles.ze_obs_dbz).sum()),
        "R_uses_echo_classes": False,
        "assimilation_uses_echo_classes": False,
        "vertical_matching": "linear-Z mean of radar gates inside exact native WRF layer boundaries",
        "radar_observation_top_km": float(cfg["radar_observation_top_km"]),
    })


def case_profile(cfg: dict, case_index: int, background: bool = False) -> pd.DataFrame:
    return support.case_profile(cfg, case_index, background)


def background_state(profile: pd.DataFrame, cfg: dict) -> np.ndarray:
    return support.background_state(profile, cfg)


def forward_background(cfg: dict, case_index: int) -> None:
    profile = case_profile(cfg, case_index)
    if profile.empty:
        print(f"SKIP case_index={case_index}", flush=True)
        return
    state = background_state(profile, cfg)
    profile["ze_sim_background_dbz"] = PamtraForward(cfg).four_category(profile, *np.split(state, 4))
    profile.to_csv(cfg["work_dir"] / f"background_{profile.case_id.iloc[0]}.csv.gz",
                   index=False, compression="gzip")
    print(f"Cloud radar BACKGROUND PASS case_index={case_index}", flush=True)


def rolling_median(values: np.ndarray, width: int) -> np.ndarray:
    series = pd.Series(np.asarray(values, float))
    result = series.rolling(max(1, int(width)), center=True, min_periods=1).median()
    return result.interpolate(limit_direction="both").to_numpy(float)


def mad_variance(values: np.ndarray) -> float:
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if len(values) < 2:
        return np.nan
    median = np.median(values)
    scale = 1.4826 * np.median(np.abs(values - median))
    return float(scale * scale)


def all_backgrounds(cfg: dict) -> pd.DataFrame:
    manifest = pd.read_csv(cfg["work_dir"] / "assimilation_manifest.csv")
    paths = sorted(cfg["work_dir"].glob("background_*.csv.gz"))
    if len(paths) != len(manifest):
        raise RuntimeError(f"Expected {len(manifest)} background files, found {len(paths)}")
    return pd.concat((pd.read_csv(path) for path in paths), ignore_index=True)


def native_level_backgrounds(frame: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Return the already matched one-observation-per-WRF-layer profiles."""
    expected = int(cfg["expected_wrf_mass_levels"])
    rows = []
    for case_id, profile in frame.groupby("case_id", sort=False):
        profile = profile.sort_values("model_level").reset_index(drop=True)
        if len(profile) != expected or not np.array_equal(
                profile.model_level.to_numpy(int), np.arange(expected)):
            raise ValueError(f"{case_id}: expected native WRF levels 0..{expected - 1}")
        keep = profile[["case_id", "data_split", "model_level", "height_km",
                        "layer_bottom_km", "layer_top_km", "ze_obs_dbz",
                        "ze_sim_background_dbz"]].copy()
        rows.append(keep)
    return pd.concat(rows, ignore_index=True)


def estimate_r(cfg: dict) -> None:
    native = native_level_backgrounds(all_backgrounds(cfg), cfg)
    # Use every 1--10 March background profile generated by this standalone run.
    cal = native.copy()
    matched = np.isfinite(cal.ze_obs_dbz) & np.isfinite(cal.ze_sim_background_dbz)
    matched &= cal.ze_sim_background_dbz.to_numpy(float) > float(cfg["r_simulated_echo_min_dbz"])
    cal = cal.loc[matched].copy()
    if len(cal) < 20:
        raise RuntimeError(f"Too few all-date matched native-layer observations for R: {len(cal)}")
    cal["omb_dbz"] = cal.ze_obs_dbz - cal.ze_sim_background_dbz
    global_bias = float(np.median(cal.omb_dbz))
    global_var = mad_variance(cal.omb_dbz.to_numpy(float) - global_bias)
    min_var = float(cfg["r_minimum_variance_dbz2"])
    max_var = float(cfg["r_maximum_variance_dbz2"])
    global_var = float(np.clip(global_var if np.isfinite(global_var) else max_var, min_var, max_var))
    shrink = float(cfg["r_variance_shrinkage_samples"])
    fallback_count = int(cfg["r_low_sample_fallback_count"])
    rows = []
    expected_bins = int(cfg["expected_wrf_mass_levels"])
    for level in range(expected_bins):
        sample = cal.loc[cal.model_level.eq(level)]
        all_at_level = native.loc[native.model_level.eq(level)]
        center = float(np.nanmedian(all_at_level.height_km))
        lower = float(np.nanmedian(all_at_level.layer_bottom_km))
        upper = float(np.nanmedian(all_at_level.layer_top_km))
        count = int(len(sample))
        local_bias = float(np.median(sample.omb_dbz)) if count else global_bias
        local_var = mad_variance(sample.omb_dbz.to_numpy(float) - local_bias)
        fallback = count < fallback_count or not np.isfinite(local_var)
        if fallback:
            local_bias, local_var = global_bias, global_var
        weight = count / (count + shrink)
        bias_shrunk = weight * local_bias + (1.0 - weight) * global_bias
        variance = float(np.clip(weight * local_var + (1.0 - weight) * global_var,
                                 min_var, max_var))
        rows.append({"model_level": level, "height_km": center,
                     "layer_bottom_km": lower, "layer_top_km": upper,
                     "sample_count": count,
                     "used_global_fallback": bool(fallback),
                     "bias_raw_dbz": local_bias, "bias_shrunk_dbz": bias_shrunk,
                     "variance_raw_dbz2": local_var,
                     "variance_shrunk_dbz2": variance})
    stats = pd.DataFrame(rows)
    stats["bias_dbz"] = rolling_median(stats.bias_shrunk_dbz.to_numpy(float),
                                        int(cfg["r0_bias_smoothing_bins"]))
    log_variance = np.log(np.maximum(stats.variance_shrunk_dbz2.to_numpy(float), min_var))
    stats["variance_dbz2"] = np.clip(
        np.exp(rolling_median(log_variance, int(cfg["r0_variance_smoothing_bins"]))),
        min_var, max_var)
    stats["std_dbz"] = np.sqrt(stats.variance_dbz2)
    r = np.diag(stats.variance_dbz2.to_numpy(float))
    populated = int((stats.sample_count >= fallback_count).sum())
    passed = (len(stats) == expected_bins and populated >= int(cfg["r_minimum_populated_height_bins"])
              and np.all(np.isfinite(r)) and np.all(np.diag(r) > 0.0))
    stats.to_csv(cfg["work_dir"] / "R_by_native_wrf_level.csv", index=False)
    np.savez_compressed(cfg["work_dir"] / "R_diagonal_native_wrf_level.npz",
                        R=r, bias_dbz=stats.bias_dbz.to_numpy(float),
                        height_agl_km=stats.height_km.to_numpy(float),
                        model_level=stats.model_level.to_numpy(int),
                        sample_count=stats.sample_count.to_numpy(int))
    write_r_netcdf(cfg, stats, r)
    plot_r(cfg, stats, r)
    summary = {
        "status": "PASS" if passed else "FAIL",
        "automatic_qc_pass": bool(passed),
        "definition": cfg["r_definition"],
        "matched_superob_count": int(len(cal)),
        "matched_native_layer_observation_count": int(len(cal)),
        "height_bins": int(len(stats)),
        "vertical_coordinate": "native WRF mass-level index; representative heights are medians across cases",
        "populated_height_bins": populated,
        "global_bias_dbz": global_bias,
        "global_robust_variance_dbz2": global_var,
        "global_robust_std_dbz": float(np.sqrt(global_var)),
        "fallback_height_bins": int(stats.used_global_fallback.sum()),
        "minimum_variance_dbz2": float(stats.variance_dbz2.min()),
        "maximum_variance_dbz2": float(stats.variance_dbz2.max()),
        "R_is_diagonal": True,
        "R_uses_echo_classes": False,
        "superob_method": "linear-Z mean of radar gates within exact native WRF layer boundaries",
        "off_diagonal_policy": "all off-diagonal elements are zero",
        "date_scope": "2025-03-01 through 2025-03-10; all valid matched superobservations",
    }
    core.json_dump(cfg["output_dir"] / "R_qc_summary.json", summary)
    if not passed:
        raise RuntimeError(f"Cloud radar diagonal R QC failed: {summary}")
    (cfg["work_dir"] / "R_READY").write_text("Cloud radar_NATIVE_WRF_LEVEL_DIAGONAL_R_READY\n", encoding="ascii")
    print(json.dumps(summary, indent=2), flush=True)


def write_r_netcdf(cfg: dict, stats: pd.DataFrame, r: np.ndarray) -> None:
    path = cfg["output_dir"] / "R_diagonal_native_wrf_level.nc"
    cfg["output_dir"].mkdir(parents=True, exist_ok=True)
    with Dataset(path, "w", format="NETCDF4") as dataset:
        n = len(stats)
        dataset.createDimension("height", n)
        dataset.createVariable("model_level", "i4", ("height",))[:] = stats.model_level
        dataset.createVariable("height_agl_km", "f8", ("height",))[:] = stats.height_km
        dataset.createVariable("layer_bottom_agl_km", "f8", ("height",))[:] = stats.layer_bottom_km
        dataset.createVariable("layer_top_agl_km", "f8", ("height",))[:] = stats.layer_top_km
        dataset.createVariable("bias_dbz", "f8", ("height",))[:] = stats.bias_dbz
        dataset.createVariable("variance_dbz2", "f8", ("height",))[:] = stats.variance_dbz2
        dataset.createVariable("sample_count", "i4", ("height",))[:] = stats.sample_count
        dataset.createVariable("R", "f8", ("height", "height"))[:] = r
        dataset.definition = cfg["r_definition"]
        dataset.superob_method = "linear-Z mean of radar gates inside exact native WRF layer boundaries"


def plot_r(cfg: dict, stats: pd.DataFrame, r: np.ndarray) -> None:
    z = stats.height_km.to_numpy(float)
    entries = (
        ("R_bias_by_height", stats.bias_dbz, "O-B bias (dB)", "Robust height-dependent O-B bias"),
        ("R_std_by_height", stats.std_dbz, "R standard deviation (dB)", "Native-WRF-layer diagonal R standard deviation"),
        ("R_sample_count_by_height", stats.sample_count, "Matched observation count", "All-date sample support"),
    )
    for stem, x, xlabel, title in entries:
        fig, ax = plt.subplots(figsize=(6.5, 6.0), constrained_layout=True)
        ax.plot(x, z, lw=1.8)
        ax.set(xlabel=xlabel, ylabel="Height AGL (km)", title=title)
        ax.grid(alpha=.25)
        save_figure(fig, cfg, "R", stem)
    fig, ax = plt.subplots(figsize=(7, 6), constrained_layout=True)
    matrix_panel(ax, fig, z, r, "Cloud radar all-date native-WRF-layer diagonal R", "Variance (dBZ$^2$)")
    save_figure(fig, cfg, "R", "R_diagonal_matrix")
    dense_height = np.linspace(z.min(), z.max(), 481)
    dense_std = np.interp(dense_height, z, stats.std_dbz.to_numpy(float))
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.7), constrained_layout=True)
    axes[0].plot(stats.bias_dbz, z, "o-", lw=1.7, ms=4)
    axes[0].set(title="O-B bias", xlabel="Bias (dB)", ylabel="Height AGL (km)")
    axes[1].plot(dense_std, dense_height, lw=2.2)
    axes[1].scatter(stats.std_dbz, z, s=18, color="black", zorder=3, label="Native WRF levels")
    axes[1].set(title="R standard deviation", xlabel="Standard deviation (dB)", ylabel="Height AGL (km)")
    axes[1].legend(frameon=False, fontsize=8)
    points = axes[2].scatter(z, z, c=stats.variance_dbz2, cmap="jet", vmin=0.0,
                             vmax=float(stats.variance_dbz2.max()), marker="s", s=145)
    axes[2].set(xlim=(0, 12), ylim=(0, 12), aspect="equal", title="Non-zero diagonal cells",
                xlabel="Height AGL (km)", ylabel="Height AGL (km)")
    bar = fig.colorbar(points, ax=axes[2], pad=.025)
    bar.set_label("Variance (dBZ$^2$)")
    for axis in axes:
        axis.grid(alpha=.22)
    fig.suptitle("Jiangsu Cloud radar all-date observation-error model")
    save_figure(fig, cfg, "R", "R_publication_overview")
    fig, axes = plt.subplots(2, 2, figsize=(13, 11), constrained_layout=True)
    axes[0, 0].plot(stats.bias_dbz, z)
    axes[0, 0].set(title="O-B bias", xlabel="dB", ylabel="Height (km)")
    axes[0, 1].plot(stats.std_dbz, z)
    axes[0, 1].set(title="R std", xlabel="dB", ylabel="Height (km)")
    axes[1, 0].plot(stats.sample_count, z)
    axes[1, 0].set(title="Sample support", xlabel="Count", ylabel="Height (km)")
    matrix_panel(axes[1, 1], fig, z, r, "Diagonal R", "Variance (dBZ$^2$)")
    for axis in axes.flat:
        axis.grid(alpha=.22)
    fig.suptitle("Jiangsu Cloud radar all-date native-WRF-layer observation-error model")
    save_figure(fig, cfg, "R", "R_overview")


def read_r(cfg: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with np.load(cfg["work_dir"] / "R_diagonal_native_wrf_level.npz", allow_pickle=False) as data:
        return (np.asarray(data["R"], float), np.asarray(data["bias_dbz"], float),
                np.asarray(data["model_level"], int))


def assimilate(cfg: dict, case_index: int) -> None:
    if not (cfg["work_dir"] / "R_READY").exists():
        raise RuntimeError("Cloud radar native-WRF-level diagonal R is not ready")
    profile = case_profile(cfg, case_index, background=True).reset_index(drop=True)
    if profile.empty:
        print(f"SKIP case_index={case_index}", flush=True)
        return
    n = len(profile)
    if n != int(cfg["expected_wrf_mass_levels"]):
        raise RuntimeError(f"Expected {cfg['expected_wrf_mass_levels']} native WRF levels, found {n}")
    state_b = background_state(profile, cfg)
    operator = PamtraForward(cfg)
    ze_b_full = profile.ze_sim_background_dbz.to_numpy(float)
    observed_full = profile.ze_obs_dbz.to_numpy(float)
    observation_gate_mask = np.isfinite(observed_full)
    observed = observed_full.copy()
    ze_b = np.where(observation_gate_mask, ze_b_full, np.nan)
    centers = profile.height_km.to_numpy(float)
    model_levels = profile.model_level.to_numpy(int)
    full_r, bias, r_levels = read_r(cfg)
    if not np.array_equal(model_levels, r_levels):
        raise RuntimeError("R and assimilation native model-level grids differ")
    mask = np.isfinite(observed) & np.isfinite(ze_b)
    mask &= ze_b > float(cfg["r_simulated_echo_min_dbz"])
    obs_index = np.flatnonzero(mask)
    case_id = str(profile.case_id.iloc[0])
    target = observed - bias
    if len(obs_index) < int(cfg["minimum_observation_levels"]):
        skipped = profile.copy()
        skipped["assimilation_stage"] = "final"
        skipped["superob_height_km"] = centers
        skipped["ze_target_dbz"] = target
        skipped["ze_superob_observed_dbz"] = observed
        skipped["ze_superob_background_dbz"] = ze_b
        skipped["ze_superob_analysis_dbz"] = ze_b
        skipped["ze_sim_analysis_dbz"] = ze_b_full
        skipped["ze_assimilated"] = False
        for name, values in zip(("lwc", "iwc", "rwc", "fwc"), np.split(state_b, 4)):
            skipped[f"{name}_analysis_g_m3"] = values
        skipped.to_csv(cfg["work_dir"] / f"analysis_{case_id}.csv.gz",
                       index=False, compression="gzip")
        core.json_dump(cfg["work_dir"] / f"analysis_summary_{case_id}.json", {
            "status": "SKIP_TOO_FEW_MATCHED_NATIVE_LAYERS", "case_id": case_id,
            "case_index": case_index, "data_split": str(profile.data_split.iloc[0]),
            "observation_levels": int(len(obs_index)), "accepted": False,
        })
        return
    active = mask & observation_gate_mask
    nodes = [core.active_nodes(active, int(cfg["control_stride"])) for _ in SPECIES]
    state_nodes = np.concatenate([species * n + node for species, node in enumerate(nodes)])
    full_b, b_height = nmc_b(cfg)
    if full_b.shape != (4 * n, 4 * n) or len(b_height) != n:
        raise RuntimeError("B and assimilation native model-level dimensions differ")
    b = full_b[np.ix_(state_nodes, state_nodes)] * float(cfg["background_variance_inflation"])
    be, bv = np.linalg.eigh(0.5 * (b + b.T))
    b = (bv * np.maximum(be, float(cfg["minimum_covariance_eigenvalue"]))) @ bv.T
    b_inv = np.linalg.inv(b)
    r_variance = np.diag(full_r)[obs_index] * float(cfg["observation_variance_inflation"])
    r_variance = np.maximum(r_variance, 1.0e-8)
    u_b = np.log1p(state_b)
    ceilings = np.r_[np.full(2 * n, math.log1p(float(cfg["maximum_hydrometeor_content_g_m3"]))),
                     np.full(2 * n, math.log1p(float(cfg["maximum_precip_hydrometeor_content_g_m3"])))]

    def expanded(control):
        pieces = []
        cursor = 0
        for node in nodes:
            pieces.append(core.expand_controls(n, active, node, control[cursor:cursor + len(node)]))
            cursor += len(node)
        return np.concatenate(pieces)

    def state(control):
        return np.clip(u_b + expanded(control), 0.0, ceilings)

    evaluations = 0
    trace = []

    def components(control):
        nonlocal evaluations
        evaluations += 1
        ze_full = operator.four_category(profile, *np.split(np.expm1(state(control)), 4))
        ze_native = np.where(observation_gate_mask, ze_full, np.nan)
        innovation = target[obs_index] - ze_native[obs_index]
        jb = 0.5 * float(control @ b_inv @ control)
        jo = 0.5 * float(np.sum(innovation * innovation / r_variance))
        return jb, jo, ze_full, ze_native

    def cost(control):
        jb, jo, _, _ = components(control)
        return jb + jo

    initial = np.zeros(len(state_nodes))
    jbi, joi, _, _ = components(initial)
    trace.append({"iteration": 0, "total_cost": jbi + joi,
                  "background_cost": jbi, "observation_cost": joi})

    def callback(control):
        jb, jo, _, _ = components(control)
        trace.append({"iteration": len(trace), "total_cost": jb + jo,
                      "background_cost": jb, "observation_cost": jo})

    maximum = float(cfg["maximum_log_correction"])
    bounds = [(-min(maximum, u_b[index]),
               max(0.0, min(maximum, ceilings[index] - u_b[index]))) for index in state_nodes]
    result = minimize(cost, initial, method="L-BFGS-B", bounds=bounds, callback=callback,
                      options={"maxiter": int(cfg["maximum_iterations"]),
                               "ftol": float(cfg["optimizer_ftol"]),
                               "gtol": float(cfg["projected_gradient_tolerance"])})
    jbf, jof, ze_a_full, ze_a = components(result.x)
    state_a = np.expm1(state(result.x))
    initial_cost = jbi + joi
    final_cost = jbf + jof
    reduction = (initial_cost - final_cost) / max(initial_cost, 1.0e-12)
    out = profile.copy()
    out["assimilation_stage"] = "final"
    out["superob_height_km"] = centers
    out["ze_bias_dbz"] = bias
    out["ze_target_dbz"] = target
    out["ze_superob_observed_dbz"] = observed
    out["ze_superob_background_dbz"] = ze_b
    out["ze_superob_analysis_dbz"] = ze_a
    out["ze_sim_analysis_dbz"] = ze_a_full
    out["ze_assimilated"] = False
    out.loc[mask, "ze_assimilated"] = True
    for name, values in zip(("lwc", "iwc", "rwc", "fwc"), np.split(state_a, 4)):
        out[f"{name}_analysis_g_m3"] = values
    out.to_csv(cfg["work_dir"] / f"analysis_{case_id}.csv.gz", index=False, compression="gzip")
    if not trace or trace[-1]["iteration"] != int(result.nit):
        trace.append({"iteration": int(result.nit), "total_cost": final_cost,
                      "background_cost": jbf, "observation_cost": jof})
    pd.DataFrame(trace).assign(case_id=case_id, stage="final").to_csv(
        cfg["work_dir"] / f"analysis_cost_trace_{case_id}.csv", index=False)
    accepted = bool(np.isfinite(final_cost) and final_cost < initial_cost and
                    reduction >= float(cfg["minimum_cost_reduction_fraction"]))
    core.json_dump(cfg["work_dir"] / f"analysis_summary_{case_id}.json", {
        "status": "COMPLETE", "case_id": case_id, "case_index": case_index,
        "data_split": str(profile.data_split.iloc[0]),
        "optimizer_success": bool(result.success), "optimizer_status": int(result.status),
        "optimizer_message": str(result.message), "iterations": int(result.nit),
        "maximum_iterations": int(cfg["maximum_iterations"]),
        "function_evaluations": evaluations, "initial_total_cost": initial_cost,
        "final_total_cost": final_cost, "initial_background_cost": jbi,
        "initial_observation_cost": joi, "final_background_cost": jbf,
        "final_observation_cost": jof,
        "normalized_observation_cost_2Jo_over_N": 2 * jof / max(len(obs_index), 1),
        "cost_reduction_fraction": reduction, "accepted": accepted,
        "observation_levels": int(len(obs_index)), "control_variables": int(len(state_nodes)),
        "R_type": "height_dependent_diagonal_native_wrf_level",
        "vertical_matching": "radar linear-Z mean inside exact WRF layer boundaries",
        "R_variance_scale": float(cfg["observation_variance_inflation"]),
    })
    print(f"Cloud radar ASSIMILATION PASS case={case_id} iter={result.nit} J={final_cost:.6g}", flush=True)


def metrics(obs, sim):
    use = np.isfinite(obs) & np.isfinite(sim)
    obs = np.asarray(obs)[use]
    sim = np.asarray(sim)[use]
    if len(obs) == 0:
        return {"n": 0, "bias": np.nan, "mae": np.nan, "rmse": np.nan, "correlation": np.nan}
    difference = sim - obs
    correlation = (float(np.corrcoef(obs, sim)[0, 1]) if len(obs) > 1 and
                   np.std(obs) > 0 and np.std(sim) > 0 else np.nan)
    return {"n": int(len(obs)), "bias": float(np.mean(difference)),
            "mae": float(np.mean(np.abs(difference))),
            "rmse": float(np.sqrt(np.mean(difference * difference))),
            "correlation": correlation}


def scatter_axis(axis, fig, obs, sim, title, cfg):
    """Plot untransformed dBZ coordinates and colour every point by observed Ze."""
    lower = float(cfg["ze_scatter_axis_min_dbz"])
    upper = float(cfg["ze_scatter_axis_max_dbz"])
    color_lower = float(cfg["ze_scatter_color_min_dbz"])
    color_upper = float(cfg["ze_scatter_color_max_dbz"])
    inside = (np.asarray(obs) >= lower) & (np.asarray(obs) <= upper)
    inside &= (np.asarray(sim) >= lower) & (np.asarray(sim) <= upper)
    shown_obs = np.asarray(obs)[inside]
    shown_sim = np.asarray(sim)[inside]
    if len(shown_obs) == 0:
        raise RuntimeError(f"No Ze pairs fall inside the requested {lower:g}--{upper:g} dBZ display range")
    # Draw weak echoes first so stronger observed echoes remain visible.  The
    # colour is reflectivity itself—not sample density—and therefore uses the
    # same fixed dBZ scale in the background and analysis panels.
    order = np.argsort(shown_obs)
    points = axis.scatter(shown_obs[order], shown_sim[order], c=shown_obs[order],
                          s=8, cmap="jet", vmin=color_lower, vmax=color_upper,
                          alpha=.8, linewidths=0, rasterized=True)
    axis.plot([lower, upper], [lower, upper], "k--", lw=1)
    axis.set(xlim=(lower, upper), ylim=(lower, upper), aspect="equal",
             xlabel="Bias-corrected observed native-layer Ze (dBZ)",
             ylabel="PAMTRA native-layer Ze (dBZ)", title=title)
    axis.grid(alpha=.2)
    stat = metrics(obs, sim)
    axis.text(.04, .96, f"N={stat['n']:,} (shown {len(shown_obs):,})\nBias={stat['bias']:.2f} dB\n"
              f"MAE={stat['mae']:.2f} dB\nRMSE={stat['rmse']:.2f} dB\n"
              f"R={stat['correlation']:.3f}", transform=axis.transAxes, va="top",
              bbox={"boxstyle": "round", "facecolor": "white", "alpha": .86})
    bar = fig.colorbar(points, ax=axis, pad=.025)
    bar.set_label("Bias-corrected observed Ze (dBZ)")
    bar.set_ticks(np.arange(color_lower, color_upper + 0.1, 10.0))


def evaluate(cfg: dict) -> None:
    """Summarize every successfully assimilated native WRF layer.

    This is deliberately an all-date, closed-loop observation-space summary.
    It is not labelled as independent validation or forecast verification.
    """
    manifest = pd.read_csv(cfg["work_dir"] / "assimilation_manifest.csv")
    paths = []
    summaries = []
    for row in manifest.itertuples():
        path = cfg["work_dir"] / f"analysis_{row.case_id}.csv.gz"
        summary = cfg["work_dir"] / f"analysis_summary_{row.case_id}.json"
        if path.exists():
            paths.append(path)
        if summary.exists():
            summaries.append(json.loads(summary.read_text(encoding="utf-8")))
    if len(paths) != len(manifest):
        raise RuntimeError(f"Expected {len(manifest)} final analyses, found {len(paths)}")
    data = pd.concat((pd.read_csv(path) for path in paths), ignore_index=True)
    evaluation = data.copy()
    use = evaluation.ze_assimilated.fillna(False).astype(bool).to_numpy()
    obs = evaluation.ze_target_dbz.to_numpy(float)[use]
    before = evaluation.ze_superob_background_dbz.to_numpy(float)[use]
    after = evaluation.ze_superob_analysis_dbz.to_numpy(float)[use]
    finite = np.isfinite(obs) & np.isfinite(before) & np.isfinite(after)
    obs, before, after = obs[finite], before[finite], after[finite]
    if len(obs) == 0:
        raise RuntimeError("No all-date native-WRF-layer observations available for evaluation")
    for stem, simulation, title in (("all_dates_ze_scatter_background", before, "Background"),
                                    ("all_dates_ze_scatter_analysis", after, "Final 1D-Var analysis")):
        fig, axis = plt.subplots(figsize=(7, 6.3), constrained_layout=True)
        scatter_axis(axis, fig, obs, simulation, title, cfg)
        save_figure(fig, cfg, "evaluation", stem, tiff=True)
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.5), constrained_layout=True)
    scatter_axis(axes[0], fig, obs, before, "(a) Background", cfg)
    scatter_axis(axes[1], fig, obs, after, "(b) Cloud radar 60-iteration analysis", cfg)
    fig.suptitle("All Jiangsu Ka-band native-WRF-layer Ze observations, 1--10 March 2025")
    save_figure(fig, cfg, "evaluation", "all_dates_ze_scatter_overview", tiff=True)
    rows = [{"stage": "background", **metrics(obs, before)},
            {"stage": "analysis", **metrics(obs, after)}]
    pd.DataFrame(rows).to_csv(cfg["output_dir"] / "all_dates_assimilation_metrics.csv", index=False)
    paired = evaluation.loc[use].copy()
    paired = paired.loc[finite].copy()
    counts = (paired.groupby(["case_id", "valid_time", "station_id"], dropna=False)
              .size().rename("matched_superob_count").reset_index())
    counts.to_csv(cfg["output_dir"] / "all_dates_sample_count_by_case.csv", index=False)
    traces = []
    all_case_ids = set(evaluation.case_id.astype(str).unique())
    for case_id in all_case_ids:
        path = cfg["work_dir"] / f"analysis_cost_trace_{case_id}.csv"
        if path.exists():
            frame = pd.read_csv(path)
            frame["normalized_cost"] = frame.total_cost / frame.total_cost.iloc[0]
            traces.append(frame)
    if traces:
        trace = pd.concat(traces, ignore_index=True)
        group = trace.groupby("iteration").normalized_cost
        median = group.median()
        q10 = group.quantile(.1)
        q90 = group.quantile(.9)
        fig, axis = plt.subplots(figsize=(7, 5.2), constrained_layout=True)
        axis.fill_between(median.index, q10.reindex(median.index), q90.reindex(median.index), alpha=.2)
        axis.plot(median.index, median, lw=2)
        axis.set(xlabel="L-BFGS-B iteration", ylabel="J/J0",
                 title="All-date case cost convergence")
        axis.grid(alpha=.25)
        save_figure(fig, cfg, "evaluation", "all_dates_cost_convergence")
    summary_frame = pd.DataFrame(summaries)
    summary_frame.to_csv(cfg["output_dir"] / "assimilation_summary.csv", index=False)
    accepted = int(summary_frame.accepted.fillna(False).sum()) if "accepted" in summary_frame else 0
    complete = summary_frame.loc[summary_frame.status.eq("COMPLETE")].copy()
    optimizer_success = int(complete.optimizer_success.fillna(False).sum()) if "optimizer_success" in complete else 0
    hit_iteration_limit = int(complete.iterations.eq(complete.maximum_iterations).sum()) if len(complete) else 0
    core.json_dump(cfg["output_dir"] / "assimilation_qc_summary.json", {
        "status": "REVIEW", "case_count": int(len(manifest)),
        "date_scope": "2025-03-01 through 2025-03-10, all available 00/12 UTC cases",
        "completed_cases": int(len(complete)),
        "accepted_cases": accepted,
        "acceptance_rate": accepted / max(len(manifest), 1),
        "optimizer_success_cases": optimizer_success,
        "cases_reaching_60_iteration_limit": hit_iteration_limit,
        "all_dates_matched_superob_count": int(len(obs)),
        "all_dates_matched_native_layer_count": int(len(obs)),
        "evaluation_scope": "all-date closed-loop observation-space assimilation fit; not independent validation and not forecast verification",
        "background": metrics(obs, before), "analysis": metrics(obs, after),
        "R_uses_echo_classes": False, "R_is_diagonal": True,
        "R_vertical_coordinate": "native WRF mass-level index",
        "maximum_iterations": int(cfg["maximum_iterations"]),
        "superob_method": "linear-Z mean of radar gates inside exact native WRF layer boundaries",
        "restart_files_modified": False, "control_categories": list(SPECIES),
    })


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["audit-operator", "audit", "prepare",
                                               "forward-background", "estimate-r",
                                               "assimilate", "evaluate"])
    parser.add_argument("--config", default=str(Path(__file__).with_name("cloud_radar.json")))
    parser.add_argument("--project-root")
    parser.add_argument("--case-index", type=int, default=0)
    args = parser.parse_args()
    cfg = core.load_config(args.config, args.project_root)
    if args.stage == "audit-operator":
        support.audit_operator(cfg)
    elif args.stage == "audit":
        support.audit(cfg)
    elif args.stage == "prepare":
        prepare(cfg)
    elif args.stage == "forward-background":
        forward_background(cfg, args.case_index)
    elif args.stage == "estimate-r":
        estimate_r(cfg)
    elif args.stage == "assimilate":
        assimilate(cfg, args.case_index)
    elif args.stage == "evaluate":
        evaluate(cfg)


if __name__ == "__main__":
    main()
