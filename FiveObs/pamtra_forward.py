"""Ka-band PAMTRA forward operator for the Jiangsu cloud-radar 1D-Var."""

from __future__ import annotations

import contextlib
import ctypes
import os
import sys
import warnings

import numpy as np
import pandas as pd


@contextlib.contextmanager
def suppress_process_output(enabled: bool = True):
    if not enabled:
        yield
        return
    stdout_fd = sys.stdout.fileno()
    stderr_fd = sys.stderr.fileno()
    saved_stdout = os.dup(stdout_fd)
    saved_stderr = os.dup(stderr_fd)
    try:
        with open(os.devnull, "w") as devnull:
            os.dup2(devnull.fileno(), stdout_fd)
            os.dup2(devnull.fileno(), stderr_fd)
            yield
    finally:
        try:
            ctypes.CDLL(None).fflush(None)
        except Exception:
            pass
        os.dup2(saved_stdout, stdout_fd)
        os.dup2(saved_stderr, stderr_fd)
        os.close(saved_stdout)
        os.close(saved_stderr)


class PamtraForward:
    """Ka-band operator for a four-category control and five scatterers.

    The identifiable 1D-Var categories are QCLOUD, QICE, QRAIN and
    QFROZEN=(QSNOW+QGRAUP).  PAMTRA still receives five physical scatterers.
    QFROZEN is split into snow and graupel with the WRF background fraction,
    because a single-frequency Ka-band Ze profile cannot uniquely retrieve
    snow and graupel as two independent state variables.
    """

    def __init__(self, config: dict):
        pamtra_path = str(config["pamtra_python_path"])
        if pamtra_path not in sys.path:
            sys.path.append(pamtra_path)
        import pyPamtra as pamtra

        self.pamtra = pamtra
        self.frequency = float(config["radar_frequency_ghz"])
        self.attenuation = str(config.get("pamtra_attenuation", "bottom-up"))
        self.q_is_mixing_ratio = bool(config.get("pamtra_hydro_q_is_mixing_ratio", True))
        self.quiet = bool(config.get("pamtra_quiet", True))
        self.liquid_droplet_diameter_um = float(config.get("pamtra_liquid_droplet_diameter_um", 14.0))
        self.snow_scattering_model = str(
            config.get("pamtra_snow_scattering_model", "mie-sphere")
        )
        self.maximum_mixing_ratio = float(config.get("pamtra_max_hydrometeor_mixing_ratio", 0.049))
        if not 0.0 < self.maximum_mixing_ratio < 0.05:
            raise ValueError("pamtra_max_hydrometeor_mixing_ratio must be between 0 and 0.05 kg kg-1")

    def new_model(self):
        liquid_diameter_m = self.liquid_droplet_diameter_um * 1e-6
        with suppress_process_output(self.quiet), warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=FutureWarning, module=r".*pyPamtra.*")
            pam = self.pamtra.pyPamtra()
            pam.nmlSet["active"] = True
            pam.nmlSet["passive"] = False
            pam.nmlSet["radar_mode"] = "simple"
            pam.nmlSet["radar_polarisation"] = "VV"
            pam.nmlSet["radar_attenuation"] = self.attenuation
            pam.set["freqs"] = [self.frequency]
            pam.df.addHydrometeor((
                "cloud_water", -99.0, 1, -99.0, -99.0, -99.0, -99.0, -99.0,
                3, 1, "mono", -99.0, -99.0, -99.0, -99.0, liquid_diameter_m,
                -99.0, "mie-sphere", "khvorostyanov01_drops", -99.0,
            ))
            pam.df.addHydrometeor((
                "ice_crystals", -99.0, -1, -99.0, 130.0, 3.0, 0.684, 2.0,
                3, 1, "mono_cosmo_ice", -99.0, -99.0, -99.0, -99.0, -99.0,
                -99.0, "mie-sphere", "heymsfield10_particles", -99.0,
            ))
            # The following WRF Thompson categories are fixed in the 1D-Var.
            # Parameters follow PAMTRA's official COSMO one-moment descriptor
            # example.  Snow uses SSRGA because it represents aggregates rather
            # than homogeneous ice spheres at Ka band.
            pam.df.addHydrometeor((
                "rain", -99.0, 1, -99.0, -99.0, -99.0, -99.0, -99.0,
                3, 50, "exp", -99.0, -99.0, 8.0e6, -99.0, 1.2e-4,
                6.0e-3, "mie-sphere", "khvorostyanov01_drops", -99.0,
            ))
            pam.df.addHydrometeor((
                "snow_aggregate", -99.0, -1, -99.0, 0.038, 2.0, 0.3971, 1.88,
                3, 50, "exp_cosmo_snow", -99.0, -99.0, -99.0, -99.0,
                0.51e-10, 2.0e-2, self.snow_scattering_model,
                "heymsfield10_particles", -99.0,
            ))
            pam.df.addHydrometeor((
                "graupel", -99.0, -1, -99.0, 169.6, 3.1, -99.0, -99.0,
                3, 50, "exp", -99.0, -99.0, 4.0e6, -99.0, 1.0e-10,
                1.0e-2, "mie-sphere", "khvorostyanov01_spheres", -99.0,
            ))
        return pam

    @staticmethod
    def extract_ze(values: np.ndarray, n_levels: int) -> np.ndarray:
        values = np.asarray(values)
        axes = [i for i, size in enumerate(values.shape) if size == n_levels]
        if not axes:
            raise ValueError(f"Cannot identify height axis in PAMTRA Ze shape {values.shape}")
        index = [0] * values.ndim
        index[axes[0]] = slice(None)
        result = np.asarray(values[tuple(index)], dtype=float).reshape(-1)
        return np.where(np.isfinite(result) & (result > -100.0), result, -60.0)

    def __call__(self, profile: pd.DataFrame, lwc_g_m3: np.ndarray, iwc_g_m3: np.ndarray,
                 rwc_g_m3: np.ndarray | None = None,
                 swc_g_m3: np.ndarray | None = None,
                 gwc_g_m3: np.ndarray | None = None) -> np.ndarray:
        profile = profile.sort_values("height_km")
        height_m = profile["height_km"].to_numpy(float) * 1000.0
        temperature = profile["temperature_k"].to_numpy(float)
        pressure_pa = profile["pressure_hpa"].to_numpy(float) * 100.0
        humidity = np.clip(profile["relative_humidity_pct"].to_numpy(float), 0.0, 100.0)
        rho_air = pressure_pa / np.maximum(287.05 * temperature, 1.0)
        if rwc_g_m3 is None:
            rwc_g_m3 = profile["rwc_background_g_m3"].to_numpy(float)
        if swc_g_m3 is None:
            swc_g_m3 = profile["swc_background_g_m3"].to_numpy(float)
        if gwc_g_m3 is None:
            gwc_g_m3 = profile["gwc_background_g_m3"].to_numpy(float)
        hydro = np.column_stack([
            np.clip(np.asarray(lwc_g_m3, float), 0.0, None) * 1e-3,
            np.clip(np.asarray(iwc_g_m3, float), 0.0, None) * 1e-3,
            np.clip(np.asarray(rwc_g_m3, float), 0.0, None) * 1e-3,
            np.clip(np.asarray(swc_g_m3, float), 0.0, None) * 1e-3,
            np.clip(np.asarray(gwc_g_m3, float), 0.0, None) * 1e-3,
        ])
        if self.q_is_mixing_ratio:
            hydro = hydro / rho_air[:, None]
        # PAMTRA rejects hydro_q >= 0.05 kg kg-1.  This is a final numerical
        # guard; the 1D-Var state itself is constrained to a lower physical
        # hydrometeor-content ceiling before it reaches the operator.
        hydro = np.clip(hydro, 0.0, self.maximum_mixing_ratio)
        if {"layer_bottom_km", "layer_top_km"}.issubset(profile.columns):
            lower = profile["layer_bottom_km"].to_numpy(float) * 1000.0
            upper = profile["layer_top_km"].to_numpy(float) * 1000.0
            if not np.allclose(lower[1:], upper[:-1], atol=0.05):
                raise ValueError("Native WRF PAMTRA layer boundaries are not contiguous")
            boundaries = np.r_[lower[0], upper]
        else:
            boundaries = np.empty(len(height_m) + 1)
            boundaries[1:-1] = 0.5 * (height_m[:-1] + height_m[1:])
            boundaries[0] = max(0.0, height_m[0] - (boundaries[1] - height_m[0]))
            boundaries[-1] = height_m[-1] + (height_m[-1] - boundaries[-2])
        pam = self.new_model()
        with suppress_process_output(self.quiet), warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=Warning, module=r".*pyPamtra.*")
            pam.createProfile(hgt=height_m, hgt_lev=boundaries, press=pressure_pa,
                              temp=temperature, relhum=humidity, hydro_q=hydro)
            pam.runPamtra([self.frequency])
        return self.extract_ze(pam.r["Ze"], len(profile))

    def four_category(
        self,
        profile: pd.DataFrame,
        lwc_g_m3: np.ndarray,
        iwc_g_m3: np.ndarray,
        rwc_g_m3: np.ndarray,
        frozen_g_m3: np.ndarray,
    ) -> np.ndarray:
        """Run PAMTRA with four retrieved categories and a fixed frozen split."""
        swc_background = np.maximum(
            profile["swc_background_g_m3"].to_numpy(float), 0.0
        )
        gwc_background = np.maximum(
            profile["gwc_background_g_m3"].to_numpy(float), 0.0
        )
        total_background = swc_background + gwc_background
        default_snow_fraction = 0.7
        snow_fraction = np.divide(
            swc_background,
            total_background,
            out=np.full_like(total_background, default_snow_fraction),
            where=total_background > 1.0e-12,
        )
        snow_fraction = np.clip(snow_fraction, 0.05, 0.95)
        frozen = np.maximum(np.asarray(frozen_g_m3, float), 0.0)
        return self(
            profile,
            lwc_g_m3,
            iwc_g_m3,
            rwc_g_m3,
            frozen * snow_fraction,
            frozen * (1.0 - snow_fraction),
        )
