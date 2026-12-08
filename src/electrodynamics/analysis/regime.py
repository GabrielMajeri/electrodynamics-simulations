from dataclasses import dataclass
from math import cos, pi, sqrt
from typing import Any, Literal

from electrodynamics.analysis.energy import (
    compute_pulse_energy_integral,
    compute_thin_sheet_reflectivity,
)
from electrodynamics.analysis.scaling import (
    ParaxialScalingResult,
    compute_paraxial_scaling,
)
from electrodynamics.constants import ELECTRON_CHARGE as q
from electrodynamics.constants import ELECTRON_MASS as m_e
from electrodynamics.constants import SPEED_OF_LIGHT as c


@dataclass(frozen=True)
class RegimeWarning:
    "Single physical or numerical validity warning for a simulation setup."

    code: str
    severity: Literal["warning", "critical"]
    message: str


@dataclass(frozen=True)
class RegimeValidityReport:
    "Dimensionless validity parameters and triggered warnings for a laser-electron setup."

    chi_e: float
    radiation_reaction_loss_fraction: float
    paraxial_epsilon: float
    mirror_braking_ratio: float
    doppler_factor: float
    theta_d4sigma_rad: float
    thin_sheet_alpha: float | None
    longitudinal_phase_mismatch_rad: float
    critical_harmonic_order: int
    warnings: tuple[RegimeWarning, ...]

    @property
    def has_warnings(self) -> bool:
        return len(self.warnings) > 0

    @property
    def has_critical(self) -> bool:
        return any(w.severity == "critical" for w in self.warnings)

    @property
    def codes(self) -> tuple[str, ...]:
        return tuple(w.code for w in self.warnings)

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "chi_e": self.chi_e,
            "radiation_reaction_loss_fraction": self.radiation_reaction_loss_fraction,
            "paraxial_epsilon": self.paraxial_epsilon,
            "mirror_braking_ratio": self.mirror_braking_ratio,
            "doppler_factor": self.doppler_factor,
            "theta_d4sigma_rad": self.theta_d4sigma_rad,
            "thin_sheet_alpha": self.thin_sheet_alpha,
            "longitudinal_phase_mismatch_rad": self.longitudinal_phase_mismatch_rad,
            "critical_harmonic_order": self.critical_harmonic_order,
            "has_warnings": self.has_warnings,
            "has_critical": self.has_critical,
            "warnings": [
                {"code": w.code, "severity": w.severity, "message": w.message}
                for w in self.warnings
            ],
        }


def check_regime_validity(
    paraxial_or_laser: ParaxialScalingResult | Any,
    gamma: float | None = None,
    *,
    pulse_parameters: Any | None = None,
    incidence_angle: float = 0.0,
    bunch_radius: float | None = None,
    bunch_thickness: float = 0.0,
    num_electrons: int | None = None,
    steps_per_period: int | None = None,
    detector_distance: float | None = None,
    min_rayleighs: float = 12.0,
    a_rms_override: float | None = None,
) -> RegimeValidityReport:
    """Evaluates physical and numerical validity boundaries (quantum QED ``chi_e``,
    classical radiation reaction, mirror reversal, paraxial cone/beam limits,
    RK4 harmonic resolution, collective optical depth, and longitudinal coherence).
    """
    if isinstance(paraxial_or_laser, ParaxialScalingResult):
        paraxial = paraxial_or_laser
    else:
        if gamma is None:
            raise ValueError(
                "gamma must be provided when passing laser_parameters to check_regime_validity"
            )
        paraxial = compute_paraxial_scaling(
            paraxial_or_laser,
            gamma,
            incidence_angle=incidence_angle,
            a_rms_override=a_rms_override,
        )

    g = paraxial.gamma
    beta = paraxial.beta
    cos_in = cos(paraxial.incidence_angle)
    a_rms = paraxial.a_rms
    a_peak = sqrt(2.0) * a_rms
    kappa = g + sqrt(max(g**2 - 1.0, 0.0))

    chi_e = (g * a_peak * (1.0 + beta * cos_in) * paraxial.omega_0) / (m_e * c**2)
    t_g = (
        compute_pulse_energy_integral(pulse_parameters)
        if pulse_parameters is not None
        else 0.75 * (6.0 * (2.0 * pi) / paraxial.omega_0)
    )
    rr_loss = (
        (2.0 * (q**2) * (paraxial.omega_0**2))
        / (3.0 * m_e * (c**3))
        * g
        * (1.0 + beta * cos_in)
        * (a_rms**2)
        * t_g
    )

    paraxial_eps = paraxial.wavelength_0 / (2.0 * pi * paraxial.waist_0)
    mirror_braking_ratio = a_rms / kappa
    critical_harmonic = 1 + int(0.5 * (a_rms**3)) if a_rms >= 1.0 else 1

    if bunch_thickness > 0.0:
        k_1 = (2.0 * pi) / paraxial.wavelength_1
        q_z0 = k_1 * (cos_in + cos(paraxial.reflection_angle)) / (1.0 + beta * cos_in)
        long_mismatch = q_z0 * bunch_thickness
    else:
        long_mismatch = 0.0

    alpha: float | None = None
    if num_electrons is not None and bunch_radius is not None and bunch_radius > 0.0:
        refl = compute_thin_sheet_reflectivity(
            num_electrons=num_electrons,
            sheet_radius=bunch_radius,
            gamma=g,
            laser_frequency=paraxial.omega_0,
            incidence_angle=paraxial.incidence_angle,
            doppler_factor=paraxial.doppler_factor,
        )
        alpha = refl.coupling_alpha

    warnings_list: list[RegimeWarning] = []

    if chi_e > 0.05:
        warnings_list.append(
            RegimeWarning(
                code="quantum_qed",
                severity="critical",
                message=(
                    f"Quantum parameter chi_e = {chi_e:.3f} > 0.05 (gamma*a_rms ~ {g * a_rms:.1f}); "
                    "classical electrodynamics breaks down and QED recoil / pair production become important."
                ),
            )
        )

    if rr_loss > 0.01:
        severity: Literal["warning", "critical"] = (
            "critical" if rr_loss > 0.1 else "warning"
        )
        warnings_list.append(
            RegimeWarning(
                code="radiation_reaction",
                severity=severity,
                message=(
                    f"Estimated classical radiation reaction loss Delta_gamma/gamma = {rr_loss * 100:.2f}% > 1%; "
                    "test-particle Lorentz trajectories neglect radiative damping."
                ),
            )
        )

    if paraxial.doppler_factor <= 1.0:
        warnings_list.append(
            RegimeWarning(
                code="mirror_reversal",
                severity="critical",
                message=(
                    f"Ponderomotive mirror reversal: a_rms = {a_rms:.2f} >= gamma+sqrt(gamma^2-1) = {kappa:.2f} "
                    f"(Doppler D = {paraxial.doppler_factor:.3f} <= 1). Laser snowplows electrons forward; "
                    "flying-mirror reflection and paraxial cone scaling are invalid here."
                ),
            )
        )
    elif mirror_braking_ratio >= 0.5 or paraxial.a_0 >= 1.0:
        warnings_list.append(
            RegimeWarning(
                code="nonlinear_harmonics",
                severity="warning",
                message=(
                    f"Strongly nonlinear regime (a_0 = {paraxial.a_0:.2f}, a_rms = {a_rms:.2f}, "
                    f"a_rms/kappa = {mirror_braking_ratio:.2f}, harmonic order n_crit ~ {critical_harmonic}); "
                    "linear paraxial cone formulas underpredict divergence, and single-frequency / 1D Hankel "
                    "models omit power transferred into higher nonlinear Thomson harmonics and transverse drift."
                ),
            )
        )

    if paraxial_eps > 1.0 / (2.0 * pi * 3.0):
        warnings_list.append(
            RegimeWarning(
                code="nonparaxial_focus",
                severity="warning",
                message=(
                    f"Tight focus w_0/lambda_0 = {paraxial.waist_0 / paraxial.wavelength_0:.2f} < 3.0 "
                    f"(epsilon = {paraxial_eps:.3f}); O(epsilon^2) non-paraxial incident-beam corrections are omitted."
                ),
            )
        )

    if paraxial.doppler_factor > 1.0 and not paraxial.is_paraxial_valid:
        warnings_list.append(
            RegimeWarning(
                code="nonparaxial_cone",
                severity="warning",
                message=(
                    f"Reflected cone exceeds small-angle paraxial regime (theta_D4sigma = {paraxial.theta_d4sigma:.3f} rad, "
                    f"lambda_1/w_0 = {paraxial.wavelength_1 / paraxial.waist_0:.3f}); tan(theta) vs. theta and "
                    "hemispherical aperture saturation affect moment-based cone widths."
                ),
            )
        )

    if steps_per_period is not None:
        required_steps = max(40, 20 * min(critical_harmonic, 50))
        if steps_per_period < required_steps:
            warnings_list.append(
                RegimeWarning(
                    code="rk4_timestep",
                    severity="warning",
                    message=(
                        f"steps_per_period = {steps_per_period} may under-resolve relativistic harmonics "
                        f"(n_crit ~ {critical_harmonic}; recommend >= {required_steps} steps/T_0)."
                    ),
                )
            )

    if long_mismatch > pi:
        warnings_list.append(
            RegimeWarning(
                code="longitudinal_dephasing",
                severity="warning",
                message=(
                    f"Longitudinal bunch thickness phase mismatch q_z*L_z = {long_mismatch:.2f} rad > pi "
                    f"(L_z/lambda_1 = {bunch_thickness / paraxial.wavelength_1:.2f}); coherent N_e^2 gain is suppressed "
                    "and macro-particle 1/N_sim shot noise can mask the physical coherent signal."
                ),
            )
        )

    if alpha is not None and (alpha**2) > 0.1:
        warnings_list.append(
            RegimeWarning(
                code="collective_screening",
                severity="critical",
                message=(
                    f"High sheet optical depth alpha = {alpha:.3f} (alpha^2 = {alpha**2:.3f} > 0.1); "
                    "collective reflected self-fields / plasma screening break the test-particle approximation."
                ),
            )
        )

    if (
        detector_distance is not None
        and detector_distance < min_rayleighs * paraxial.rayleigh_range_1 * 0.99
    ):
        warnings_list.append(
            RegimeWarning(
                code="near_field_detector",
                severity="warning",
                message=(
                    f"Detector distance {detector_distance / paraxial.rayleigh_range_1:.2f} z_R1 "
                    f"< {min_rayleighs:.1f} z_R1 lies in the Fresnel / near-field zone."
                ),
            )
        )

    return RegimeValidityReport(
        chi_e=float(chi_e),
        radiation_reaction_loss_fraction=float(rr_loss),
        paraxial_epsilon=float(paraxial_eps),
        mirror_braking_ratio=float(mirror_braking_ratio),
        doppler_factor=float(paraxial.doppler_factor),
        theta_d4sigma_rad=float(paraxial.theta_d4sigma),
        thin_sheet_alpha=float(alpha) if alpha is not None else None,
        longitudinal_phase_mismatch_rad=float(long_mismatch),
        critical_harmonic_order=int(critical_harmonic),
        warnings=tuple(warnings_list),
    )


def format_regime_warnings(report: RegimeValidityReport) -> str:
    "Formats triggered physical/numerical validity warnings into a multi-line string."
    if not report.has_warnings:
        return "Regime validity: all physical and numerical checks passed."
    lines = ["Regime Validity Warnings:"]
    for warn in report.warnings:
        tag = "CRITICAL" if warn.severity == "critical" else "WARNING"
        lines.append(f"  [{tag}:{warn.code}] {warn.message}")
    return "\n".join(lines)


__all__ = [
    "RegimeValidityReport",
    "RegimeWarning",
    "check_regime_validity",
    "format_regime_warnings",
]
