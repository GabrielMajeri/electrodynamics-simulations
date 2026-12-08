from abc import ABC, abstractmethod
from dataclasses import dataclass
from math import cos, pi, sin, sqrt, tan
from typing import Any, ClassVar, Literal

import numpy as np

from electrodynamics.constants import BOHR_RADIUS_M, au_length_to_meters
from electrodynamics.constants import SPEED_OF_LIGHT as c
from electrodynamics.detectors.geometries import (
    DetectorGeometry,
    DetectorShape,
    DiskDetector,
    RadialSampling,
    RectDetector,
)
from electrodynamics.detectors.grid import DetectorGrid
from electrodynamics.optics.beams import BeamProfile, GaussianBeam, LaguerreGaussBeam
from electrodynamics.optics.fields import LaserPulse
from electrodynamics.optics.pulses import PulseEnvelope


def _next_fft_friendly_even(min_value: int) -> int:
    "Returns the smallest even integer >= max(2, min_value) with prime factors in {2, 3, 5}."
    candidate = max(2, min_value)
    if candidate % 2 != 0:
        candidate += 1
    while True:
        x = candidate
        for factor in (2, 3, 5):
            while x % factor == 0:
                x //= factor
        if x == 1:
            return candidate
        candidate += 2


def _estimate_pulse_duration(envelope: PulseEnvelope | None, omega_0: float) -> float:
    """Estimates the effective pulse duration (FWHM) in seconds for a given pulse envelope and carrier frequency.

    If the envelope is None, returns a default duration of 12 cycles of the carrier frequency.
    """

    if envelope is None:
        return 12.0 * (2.0 * pi) / omega_0

    return envelope.effective_duration()


@dataclass(frozen=True)
class DetectorPlacementRecommendation:
    """Recommended far-field detector geometry, resolution, and physical SI parameters."""

    detector_shape: DetectorShape
    detector_parameters: DetectorGeometry
    distance_au: float
    distance_m: float
    distance_lambda0: float
    distance_rayleighs: float
    aperture_radius_au: float
    aperture_radius_mm: float
    aperture_radius_lambda0: float
    reflection_angle_rad: float
    reflection_angle_deg: float
    propagation_axis_lab: np.ndarray
    paraxial: Any
    hankel: Any
    containment_fraction: float
    min_far_field_distance_au: float
    is_far_field: bool
    interaction_length_au: float
    effective_source_radius_au: float

    def build_grid(self, direction: int = -1) -> DetectorGrid:
        "Constructs the ready-to-simulate ``DetectorGrid`` for this recommendation."
        return self.detector_parameters.build_grid(
            distance=self.distance_au,
            reflection_angle=self.reflection_angle_rad,
            direction=direction,
        )

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "detector_shape": self.detector_shape,
            "detector_parameters": self.detector_parameters,
            "distance_au": self.distance_au,
            "distance_m": self.distance_m,
            "distance_lambda0": self.distance_lambda0,
            "distance_rayleighs": self.distance_rayleighs,
            "aperture_radius_au": self.aperture_radius_au,
            "aperture_radius_mm": self.aperture_radius_mm,
            "aperture_radius_lambda0": self.aperture_radius_lambda0,
            "reflection_angle_rad": self.reflection_angle_rad,
            "reflection_angle_deg": self.reflection_angle_deg,
            "propagation_axis_lab": self.propagation_axis_lab.tolist(),
            "containment_fraction": self.containment_fraction,
            "min_far_field_distance_au": self.min_far_field_distance_au,
            "is_far_field": self.is_far_field,
            "interaction_length_au": self.interaction_length_au,
            "effective_source_radius_au": self.effective_source_radius_au,
            "paraxial": self.paraxial.to_summary_dict(),
            "hankel": self.hankel.to_summary_dict(),
        }


def recommend_detector_placement(
    laser_parameters: BeamProfile | Any,
    gamma: float,
    bunch_radius: float,
    *,
    pulse_parameters: PulseEnvelope | Any | None = None,
    incidence_angle: float = 0.0,
    bunch_thickness: float = 0.0,
    containment_fraction: float = 0.99,
    min_rayleighs: float = 12.0,
    fixed_distance_m: float | None = None,
    detector_shape: DetectorShape = "disk",
    radial_sampling: RadialSampling = "gauss-legendre",
    include_nonlinear_phase: bool = True,
    margin_factor: float = 1.25,
) -> DetectorPlacementRecommendation:
    """Recommends far-field detector distance, aperture radius, and sampling resolution
    for capturing ``containment_fraction`` of coherently scattered radiation.
    """
    from electrodynamics.analysis.scaling import (
        _resolve_envelope,
        compute_hankel_diffraction,
        compute_lg_encircled_energy_xi,
        compute_paraxial_scaling,
    )

    if bunch_radius <= 0.0:
        raise ValueError(f"bunch_radius must be positive, got {bunch_radius}")
    if not (0.0 < containment_fraction < 1.0):
        raise ValueError(
            f"containment_fraction must lie in (0, 1), got {containment_fraction}"
        )
    if min_rayleighs <= 0.0:
        raise ValueError(f"min_rayleighs must be positive, got {min_rayleighs}")
    if margin_factor < 1.0:
        raise ValueError(f"margin_factor must be >= 1.0, got {margin_factor}")

    resolved_env = (
        _resolve_envelope(pulse_parameters) if pulse_parameters is not None else None
    )

    paraxial = compute_paraxial_scaling(
        laser_parameters,
        gamma,
        incidence_angle=incidence_angle,
    )
    hankel = compute_hankel_diffraction(
        laser_parameters,
        gamma,
        bunch_radius,
        pulse_parameters=resolved_env,
        incidence_angle=incidence_angle,
        include_nonlinear_phase=include_nonlinear_phase,
        bunch_thickness=bunch_thickness,
    )

    r99_inc = paraxial.waist_0 * sqrt(
        0.5 * compute_lg_encircled_energy_xi(0.99, p=paraxial.p, l=paraxial.l)
    )
    r_source = min(bunch_radius, r99_inc)

    pulse_duration = _estimate_pulse_duration(resolved_env, paraxial.omega_0)
    interaction_length = (
        paraxial.beta
        * c
        * pulse_duration
        / (1.0 + paraxial.beta * cos(incidence_angle))
        + bunch_thickness
    )

    z_r1 = paraxial.rayleigh_range_1
    min_far_field = max(
        min_rayleighs * z_r1,
        (2.0 * min_rayleighs * (r_source**2)) / paraxial.wavelength_1,
        10.0 * interaction_length,
    )

    if fixed_distance_m is not None:
        if fixed_distance_m <= 0.0:
            raise ValueError(
                f"fixed_distance_m must be positive, got {fixed_distance_m}"
            )
        distance_au = fixed_distance_m / BOHR_RADIUS_M
    else:
        distance_au = min_far_field

    is_far_field = distance_au >= min_far_field - 1e-9

    r_parax = paraxial.radius_for_containment(containment_fraction, distance_au)
    theta_hankel = hankel.half_angle_for_containment(containment_fraction)
    r_hankel = distance_au * tan(min(theta_hankel, 1.45))
    aperture_radius_au = max(r_parax, margin_factor * r_hankel)

    n_phi = _next_fft_friendly_even(max(64, 16 * max(abs(paraxial.l), 1)))
    n_radial_features = (
        (paraxial.p + 1)
        + max(0, len(hankel.airy_peak_angles) - 1)
        + int(np.ceil(hankel.peak_nonlinear_phase_rad / pi))
    )
    n_r = max(32, min(192, ((16 * n_radial_features + 7) // 8) * 8))

    if detector_shape == "disk":
        det_params: DetectorGeometry = DiskDetector(
            radius=aperture_radius_au,
            num_radial=n_r,
            num_azimuthal=n_phi,
            radial_sampling=radial_sampling,
        )
    elif detector_shape == "rect":
        n_xy = _next_fft_friendly_even(max(64, min(256, max(2 * n_r, n_phi))))
        det_params = RectDetector(
            width=2.0 * aperture_radius_au,
            height=2.0 * aperture_radius_au,
            grid_size_x=n_xy,
            grid_size_y=n_xy,
        )
    else:
        raise ValueError(
            f"Unknown detector_shape '{detector_shape}'. Choose 'disk' or 'rect'."
        )

    theta_re = paraxial.reflection_angle
    prop_axis = np.array([sin(theta_re), 0.0, -cos(theta_re)], dtype=np.float64)

    return DetectorPlacementRecommendation(
        detector_shape=detector_shape,
        detector_parameters=det_params,
        distance_au=float(distance_au),
        distance_m=au_length_to_meters(distance_au),
        distance_lambda0=distance_au / paraxial.wavelength_0,
        distance_rayleighs=distance_au / z_r1,
        aperture_radius_au=float(aperture_radius_au),
        aperture_radius_mm=au_length_to_meters(aperture_radius_au) * 1e3,
        aperture_radius_lambda0=aperture_radius_au / paraxial.wavelength_0,
        reflection_angle_rad=theta_re,
        reflection_angle_deg=float(np.degrees(theta_re)),
        propagation_axis_lab=prop_axis,
        paraxial=paraxial,
        hankel=hankel,
        containment_fraction=float(containment_fraction),
        min_far_field_distance_au=float(min_far_field),
        is_far_field=bool(is_far_field),
        interaction_length_au=float(interaction_length),
        effective_source_radius_au=float(r_source),
    )


def format_detector_placement_report(
    recommendation: DetectorPlacementRecommendation,
) -> str:
    "Formats a human-readable experimental and simulation detector placement report."
    from electrodynamics.analysis.regime import (
        check_regime_validity,
        format_regime_warnings,
    )

    p = recommendation.paraxial
    h = recommendation.hankel
    lambda1_nm = au_length_to_meters(p.wavelength_1) * 1e9
    theta_50_mrad = p.half_angle_for_containment(0.5) * 1e3
    theta_90_mrad = p.half_angle_for_containment(0.9) * 1e3
    theta_99_mrad = p.half_angle_for_containment(0.99) * 1e3
    theta_99_h_mrad = h.half_angle_for_containment(0.99) * 1e3

    if isinstance(recommendation.detector_parameters, DiskDetector):
        grid_desc = (
            f"Disk (r={recommendation.aperture_radius_mm:.3f} mm, "
            f"Nr={recommendation.detector_parameters.num_radial}, "
            f"Nphi={recommendation.detector_parameters.num_azimuthal}, "
            f"sampling={recommendation.detector_parameters.radial_sampling})"
        )
    else:
        det = recommendation.detector_parameters
        assert isinstance(det, RectDetector)
        grid_desc = (
            f"Rect ({2.0 * recommendation.aperture_radius_mm:.3f} mm square, "
            f"{det.grid_size_x}x{det.grid_size_y})"
        )

    far_field_status = (
        "FAR-FIELD" if recommendation.is_far_field else "FRESNEL/NEAR-FIELD"
    )
    lines = [
        "Detector Placement & Radiation Scaling Recommendation",
        (
            f"  Beam & Kinematics : LG(p={p.p}, l={p.l}), w0={p.waist_0 / p.wavelength_0:.2f} lambda0, "
            f"gamma={p.gamma:.4f}, a0={p.a_0:.3f} (a_rms={p.a_rms:.3f})"
        ),
        (
            f"  Reflected Carrier : D={p.doppler_factor:.3f}x (D0={p.doppler_factor_linear:.3f}x), "
            f"lambda1={lambda1_nm:.3f} nm, hbar*omega1={p.photon_energy_ev:.2f} eV "
            f"({p.photon_energy_ev / 1e3:.4f} keV)"
        ),
        (
            f"  Reflection Axis   : theta_re={recommendation.reflection_angle_deg:.3f} deg "
            f"({recommendation.reflection_angle_rad:.5f} rad), "
            f"k_re=({recommendation.propagation_axis_lab[0]:.4f}, "
            f"{recommendation.propagation_axis_lab[1]:.4f}, "
            f"{recommendation.propagation_axis_lab[2]:.4f})"
        ),
        (
            f"  Detector Distance : R_det={recommendation.distance_m:.4f} m "
            f"({recommendation.distance_lambda0:.1f} lambda0, {recommendation.distance_rayleighs:.2f} z_R1) "
            f"[{far_field_status}]"
        ),
        (
            f"  Detector Aperture : R_ap={recommendation.aperture_radius_mm:.3f} mm "
            f"({recommendation.aperture_radius_lambda0:.1f} lambda0) for "
            f"{recommendation.containment_fraction * 100:.1f}% containment"
        ),
        (
            f"  Paraxial Cone     : theta_50={theta_50_mrad:.3f} mrad, "
            f"theta_90={theta_90_mrad:.3f} mrad, theta_99={theta_99_mrad:.3f} mrad, "
            f"D4sigma={p.theta_d4sigma * 1e3:.3f} mrad"
        ),
        (
            f"  1D Hankel Cone    : theta_99_Hankel={theta_99_h_mrad:.3f} mrad "
            f"(R_b/w0={h.clipping_ratio:.2f}, max_NL_phase={h.peak_nonlinear_phase_rad:.3f} rad)"
        ),
        (
            f"  Coherent Regime   : w_cross={p.crossover_waist / p.wavelength_0:.3f} lambda0 "
            f"(theta_rel={p.theta_rel * 1e3:.2f} mrad, coherent_narrowed={p.is_coherent_narrowed})"
        ),
        f"  Recommended Grid  : {grid_desc}",
    ]
    report = check_regime_validity(
        recommendation.paraxial,
        bunch_radius=recommendation.hankel.bunch_radius,
        detector_distance=recommendation.distance_au,
        min_rayleighs=recommendation.distance_rayleighs
        if recommendation.is_far_field
        else 12.0,
    )
    if report.has_warnings:
        lines.append(format_regime_warnings(report))
    return "\n".join(lines)


@dataclass(frozen=True)
class DetectorPlacement(ABC):
    """Abstract detector placement strategy, resolving to a concrete ``FixedPlacement``
    (possibly after evaluating the experimental parameters).
    """

    type_name: ClassVar[str] = "DetectorPlacement"

    @abstractmethod
    def resolve(
        self,
        pulse: LaserPulse,
        gamma: float,
        bunch_radius: float | None = None,
        bunch_thickness: float = 0.0,
        reflection_angle: float = 0.0,
    ) -> FixedPlacement:
        """Resolves concrete detector geometry, distance, reflection angle, and direction."""


@dataclass(frozen=True)
class FixedPlacement(DetectorPlacement):
    """Explicit far-field detector placement."""

    type_name: ClassVar[str] = "FixedPlacement"

    geometry: DetectorGeometry
    distance: float
    reflection_angle: float | None = None
    direction: Literal[-1, 1] = -1

    def __post_init__(self) -> None:
        if self.distance <= 0.0:
            raise ValueError(f"distance must be positive, got {self.distance}")
        if self.direction not in (-1, 1):
            raise ValueError(f"direction must be -1 or 1, got {self.direction}")

    def resolve(
        self,
        pulse: LaserPulse,
        gamma: float,
        bunch_radius: float | None = None,
        bunch_thickness: float = 0.0,
        reflection_angle: float = 0.0,
    ) -> FixedPlacement:
        _ = pulse, gamma, bunch_radius, bunch_thickness
        resolved_angle = (
            reflection_angle if self.reflection_angle is None else self.reflection_angle
        )
        return FixedPlacement(
            geometry=self.geometry,
            distance=self.distance,
            reflection_angle=resolved_angle,
            direction=self.direction,
        )


@dataclass(frozen=True)
class AutoPlacement(DetectorPlacement):
    """Automatic far-field detector placement using paraxial + 1D Hankel cone scaling."""

    type_name: ClassVar[str] = "AutoPlacement"

    shape: DetectorShape = "disk"
    containment_fraction: float = 0.99
    min_rayleighs: float = 12.0
    fixed_distance_m: float | None = None
    min_distance: float | None = None
    radial_sampling: RadialSampling = "gauss-legendre"
    include_nonlinear_phase: bool = True
    margin_factor: float = 1.25
    direction: Literal[-1, 1] = -1
    num_radial: int | None = None
    num_azimuthal: int | None = None
    grid_size: int | None = None
    span_in_reflected_waists: float | None = None

    def resolve(
        self,
        pulse: LaserPulse,
        gamma: float,
        bunch_radius: float | None = None,
        bunch_thickness: float = 0.0,
        reflection_angle: float = 0.0,
    ) -> FixedPlacement:
        _ = reflection_angle
        beam = pulse.beam
        if not isinstance(beam, (GaussianBeam, LaguerreGaussBeam)):
            raise TypeError(
                f"AutoPlacement requires GaussianBeam or LaguerreGaussBeam, got {type(beam).__name__}"
            )

        effective_radius = (
            bunch_radius
            if bunch_radius is not None and bunch_radius > 0.0
            else 2.5 * beam.waist_radius
        )

        rec = recommend_detector_placement(
            beam,
            gamma,
            effective_radius,
            pulse_parameters=pulse.envelope,
            incidence_angle=pulse.incidence_angle,
            bunch_thickness=bunch_thickness,
            containment_fraction=self.containment_fraction,
            min_rayleighs=self.min_rayleighs,
            fixed_distance_m=self.fixed_distance_m,
            detector_shape=self.shape,
            radial_sampling=self.radial_sampling,
            include_nonlinear_phase=self.include_nonlinear_phase,
            margin_factor=self.margin_factor,
        )

        distance = rec.distance_au
        if self.min_distance is not None and distance < self.min_distance:
            distance = self.min_distance

        if self.span_in_reflected_waists is not None:
            w1_det = rec.paraxial.beam_radius_at(distance)
            half_span = 0.5 * self.span_in_reflected_waists * w1_det
        elif distance != rec.distance_au:
            r_parax = rec.paraxial.radius_for_containment(
                self.containment_fraction, distance
            )
            r_hankel = distance * (rec.aperture_radius_au / rec.distance_au)
            half_span = max(r_parax, r_hankel)
        else:
            half_span = rec.aperture_radius_au

        det = rec.detector_parameters
        if self.shape == "disk":
            assert isinstance(det, DiskDetector)
            geometry: DetectorGeometry = DiskDetector(
                radius=half_span,
                num_radial=self.num_radial
                if self.num_radial is not None
                else det.num_radial,
                num_azimuthal=(
                    self.num_azimuthal
                    if self.num_azimuthal is not None
                    else det.num_azimuthal
                ),
                radial_sampling=self.radial_sampling,
            )
        else:
            assert isinstance(det, RectDetector)
            nx = self.grid_size if self.grid_size is not None else det.grid_size_x
            ny = self.grid_size if self.grid_size is not None else det.grid_size_y
            geometry = RectDetector(
                width=2.0 * half_span,
                height=2.0 * half_span,
                grid_size_x=nx,
                grid_size_y=ny,
            )

        return FixedPlacement(
            geometry=geometry,
            distance=float(distance),
            reflection_angle=float(rec.reflection_angle_rad),
            direction=self.direction,
        )
