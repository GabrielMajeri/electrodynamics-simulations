from math import cos, sin
from typing import TYPE_CHECKING, Any

import numpy as np

from electrodynamics.constants import SPEED_OF_LIGHT as c
from electrodynamics.detectors.geometries import (
    compute_cartesian_oam_spectral_density as compute_angular_momentum_derivative,
)
from electrodynamics.detectors.geometries import (
    compute_polar_oam_spectral_density as compute_angular_momentum_derivative_polar,
)
from electrodynamics.detectors.grid import DetectorGrid
from electrodynamics.dynamics.radiation import (
    compute_relativistic_reflection_parameters,
)
from electrodynamics.io.run_store import RunStore

if TYPE_CHECKING:
    import jax


def compute_particle_angular_momentum_z[ArrayT: (np.ndarray, "jax.Array")](
    positions: ArrayT, momenta: ArrayT
) -> ArrayT:
    """Computes z-component of particle orbital angular momentum ``L_z = x * p_y - y * p_x``.

    Accepts 4-vectors ``(ct, x, y, z)`` / ``(p0, px, py, pz)`` or 3-vectors ``(x, y, z)`` / ``(px, py, pz)``.
    """
    if positions.shape[-1] not in (3, 4):
        raise ValueError(
            f"Positions must be a 3-vector or 4-vector, got shape {positions.shape}"
        )
    if momenta.shape[-1] not in (3, 4):
        raise ValueError(
            f"Momenta must be a 3-vector or 4-vector, got shape {momenta.shape}"
        )
    if positions.shape[-1] != momenta.shape[-1]:
        raise ValueError(
            f"Positions and momenta must have the same number of components, got {positions.shape[-1]} and {momenta.shape[-1]}"
        )

    if positions.shape[-1] == 4:
        x = positions[..., 1]
        y = positions[..., 2]
        px = momenta[..., 1]
        py = momenta[..., 2]
    else:
        x = positions[..., 0]
        y = positions[..., 1]
        px = momenta[..., 0]
        py = momenta[..., 1]

    return x * py - y * px


def compute_detector_oam_spectral_density(
    detector_grid: DetectorGrid, electric_field: np.ndarray, omega: float
) -> np.ndarray:
    """Dispatches radiated OAM spectral density computation polymorphically to the detector geometry."""
    return detector_grid.parameters.compute_oam_spectral_density(
        detector_grid, electric_field, omega
    )


def _integrate_detector_scalar_2d(
    detector_positions: np.ndarray,
    values: np.ndarray,
    area_weights: np.ndarray | None = None,
) -> float:
    if detector_positions.ndim != 3 or detector_positions.shape[-1] != 3:
        raise ValueError(
            f"detector_positions must have shape (N1, N2, 3), got {detector_positions.shape}"
        )
    if values.shape != detector_positions.shape[:2]:
        raise ValueError(
            f"values shape {values.shape} must match detector grid shape {detector_positions.shape[:2]}"
        )

    if area_weights is not None:
        if area_weights.shape != values.shape:
            raise ValueError(
                f"area_weights shape {area_weights.shape} must match values shape {values.shape}"
            )
        return float(np.sum(values * area_weights))

    xs = detector_positions[:, 0, 0]
    ys = detector_positions[0, :, 1]
    area_sign = (1.0 if xs[-1] >= xs[0] else -1.0) * (1.0 if ys[-1] >= ys[0] else -1.0)
    return float(area_sign * np.trapezoid(np.trapezoid(values, xs, axis=0), ys, axis=0))


def integrate_detector_oam_spectral_density(
    detector_positions: np.ndarray,
    dL_z: np.ndarray,
    area_weights: np.ndarray | None = None,
) -> float:
    """Integrates ``d^2 L_z / (d omega dA)`` over a 2D detector grid to return ``dL_z / d omega``."""
    return _integrate_detector_scalar_2d(
        detector_positions, np.real(dL_z), area_weights=area_weights
    )


def compute_oam_per_photon(
    detector_positions: np.ndarray,
    electric_field: np.ndarray,
    dL_z: np.ndarray,
    omega: float,
    propagation_sign: int = 1,
    area_weights: np.ndarray | None = None,
) -> float:
    """Computes dimensionless orbital angular momentum per photon
    ``<l> = propagation_sign * omega * (dL_z / d omega) / (dU / d omega)``.
    """
    if propagation_sign not in (1, -1):
        raise ValueError(f"propagation_sign must be 1 or -1, got {propagation_sign}")
    if electric_field.shape != (*detector_positions.shape[:2], 3):
        raise ValueError(
            f"electric_field shape {electric_field.shape} must match {(*detector_positions.shape[:2], 3)}"
        )

    total_dLz_domega = integrate_detector_oam_spectral_density(
        detector_positions, dL_z, area_weights=area_weights
    )
    dU_domega_dA = c * np.sum(np.abs(electric_field) ** 2, axis=-1)
    total_dU_domega = _integrate_detector_scalar_2d(
        detector_positions, dU_domega_dA, area_weights=area_weights
    )

    if total_dU_domega <= 0.0:
        return 0.0

    return float(propagation_sign * omega * total_dLz_domega / total_dU_domega)


def compute_oam_tilt_angle_chen(
    gamma: float, theta_in: float
) -> tuple[float, float, float, np.ndarray, np.ndarray]:
    """Computes exact reflection kinematics, profile tilt phi, and OAM vector
    ``j_re`` in Chen et al. (2022) coordinates.
    """
    _, theta_re, _, phi = compute_relativistic_reflection_parameters(gamma, theta_in)

    p_re = np.array([-cos(theta_re), sin(theta_re), 0.0])
    j_re = np.array([cos(theta_re), sin(theta_re), 0.0])
    j_re /= np.linalg.norm(j_re)

    cos_theta = np.clip(np.dot(j_re, -p_re), -1.0, 1.0)
    theta_tilt = float(np.arccos(cos_theta))

    return theta_re, phi, theta_tilt, p_re, j_re


def compute_extended_oam_summary(store: RunStore) -> dict[str, Any]:
    """Computes Chen et al. (2022) OAM/LM non-collinearity summary from a ``RunStore``."""
    cfg_payload = store.load_config()
    kin = cfg_payload["kinematics"]
    gamma = float(kin["gamma"])
    beta = float(kin["beta"])
    theta_in_rad = float(kin["incidence_angle_rad"])
    doppler_factor = float(kin["doppler_factor"])

    theta_re, phi, theta_tilt, p_re, j_re = compute_oam_tilt_angle_chen(
        gamma, theta_in_rad
    )

    det_data = store.load_observable("detector_2d")
    local_coords = det_data["local_coords_2d"]
    det_e = det_data["electric_field"]
    dL_z = det_data["dL_z"]
    area_weights = det_data["area_weights_2d"]
    omega = float(det_data["frequency"])

    total_oam_z = integrate_detector_oam_spectral_density(
        local_coords, dL_z, area_weights=area_weights
    )
    dLz_transverse = np.real(dL_z) * np.tan(theta_tilt)
    total_oam_transverse = integrate_detector_oam_spectral_density(
        local_coords, dLz_transverse, area_weights=area_weights
    )
    oam_per_photon_lab = compute_oam_per_photon(
        local_coords,
        det_e,
        dL_z,
        omega,
        propagation_sign=1,
        area_weights=area_weights,
    )
    oam_per_photon_beam = compute_oam_per_photon(
        local_coords,
        det_e,
        dL_z,
        omega,
        propagation_sign=-1,
        area_weights=area_weights,
    )

    summary = {
        "gamma": gamma,
        "beta": beta,
        "incidence_angle_deg": float(np.degrees(theta_in_rad)),
        "incidence_angle_rad": theta_in_rad,
        "reflection_angle_deg": float(np.degrees(theta_re)),
        "reflection_angle_rad": theta_re,
        "pulse_front_tilt_angle_deg": float(np.degrees(phi)),
        "pulse_front_tilt_angle_rad": phi,
        "noncollinearity_angle_deg": float(np.degrees(theta_tilt)),
        "noncollinearity_angle_rad": theta_tilt,
        "doppler_factor": doppler_factor,
        "reflected_momentum_direction": p_re.tolist(),
        "reflected_oam_direction": j_re.tolist(),
        "total_oam_density_z": total_oam_z,
        "total_oam_density_transverse": total_oam_transverse,
        "oam_per_photon_lab": oam_per_photon_lab,
        "oam_per_photon_beam": oam_per_photon_beam,
        "transverse_to_longitudinal_ratio": float(np.tan(theta_tilt)),
    }
    store.save_summary("extended_oam", summary)
    return summary


__all__ = [
    "compute_angular_momentum_derivative",
    "compute_angular_momentum_derivative_polar",
    "compute_detector_oam_spectral_density",
    "compute_extended_oam_summary",
    "compute_oam_per_photon",
    "compute_oam_tilt_angle_chen",
    "compute_particle_angular_momentum_z",
    "integrate_detector_oam_spectral_density",
]
