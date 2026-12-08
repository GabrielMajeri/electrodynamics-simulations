from math import atan, atan2, cos, pi, sin, sqrt

import jax
import jax.numpy as jnp
import jax_dataclasses as jdc

from electrodynamics.constants import ELECTRON_CHARGE, ELECTRON_MASS
from electrodynamics.constants import SPEED_OF_LIGHT as c
from electrodynamics.dynamics.forces import ForceLaw, LorentzForce
from electrodynamics.optics.fields import FieldSource


def compute_relativistic_reflection_parameters(
    gamma: float, incidence_angle: float = 0.0
) -> tuple[float, float, float, float]:
    """Computes exact relativistic reflection parameters following Chen et al. (2022):
    ``(theta_in_mirror_frame, theta_re, doppler_factor, profile_tilt_angle)``.
    """
    if gamma < 1.0:
        raise ValueError(f"gamma must satisfy gamma >= 1, got {gamma}")

    beta = sqrt(1.0 - 1.0 / (gamma**2))

    theta_in_prime = atan2(sin(incidence_angle), gamma * (cos(incidence_angle) + beta))
    theta_re = atan2(sin(theta_in_prime), gamma * (cos(theta_in_prime) + beta))

    doppler_factor = (
        gamma
        * (1.0 + beta * cos(incidence_angle))
        * gamma
        * (1.0 + beta * cos(theta_in_prime))
    )

    ratio = (beta * cos(incidence_angle)) / cos(theta_re)
    total_angle = incidence_angle + theta_re
    denom = 1.0 - ratio * cos(total_angle)
    profile_tilt_angle = (
        atan((ratio * sin(total_angle)) / denom) if abs(denom) > 1e-12 else 0.0
    )

    return theta_in_prime, theta_re, doppler_factor, profile_tilt_angle


def compute_doppler_shift_factor(
    gamma: float,
    particle_mass: float = 1.0,
    particle_charge: float = -1.0,
    a_0: float = 0.0,
    *,
    incidence_angle: float = 0.0,
) -> float:
    """Computes exact dimensionless relativistic Doppler upshift factor
    ``D = omega_1 / omega_0`` using cycle-averaged RMS amplitude ``a_rms`` passed in ``a_0``.
    """
    if gamma < 1.0:
        raise ValueError(f"gamma must satisfy gamma >= 1, got {gamma}")
    if particle_mass <= 0.0:
        raise ValueError(f"particle_mass must be positive, got {particle_mass}")
    _ = particle_charge

    a_rms_sq = a_0**2

    if abs(incidence_angle) < 1e-12:
        kappa = gamma + sqrt(gamma**2 - 1.0)
        return (kappa**2) / (1.0 + a_rms_sq)

    _, theta_re, d0, _ = compute_relativistic_reflection_parameters(
        gamma, incidence_angle
    )
    beta = sqrt(1.0 - 1.0 / (gamma**2))
    ponderomotive_coeff = (1.0 + cos(incidence_angle + theta_re)) / (
        2.0
        * (gamma**2)
        * (1.0 + beta * cos(incidence_angle))
        * (1.0 - beta * cos(theta_re))
    )
    return d0 / (1.0 + a_rms_sq * ponderomotive_coeff)


@jdc.jit
def compute_lienard_wiechert_components(
    frequency: float | jax.Array,
    position: jax.Array,
    momentum: jax.Array,
    initial_position: jax.Array,
    detector_position: jax.Array,
    include_second_order_terms: jdc.Static[bool] = False,
    is_lab_time: jdc.Static[bool] = False,
    initial_momentum: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Computes intermediate Liénard-Wiechert phase times and vector multipliers
    ``(retarded_time_offset, detector_travel_time, electric_terms, magnetic_terms)``
    prior to ``exp(i * omega * t_ret) / (2 * pi)``.
    """
    laboratory_time = jnp.expand_dims(position[:, 0], axis=-1) / c
    particle_position = position[:, 1:4]
    particle_velocity = momentum[:, 1:4]
    gamma_factor = jnp.expand_dims(momentum[:, 0] / c, axis=-1)
    initial_pos_3d = initial_position[:, 1:4]

    particle_displacement = particle_position - initial_pos_3d
    detector_displacement = detector_position - initial_pos_3d
    displacement = detector_displacement - particle_displacement
    displacement_norm = jnp.expand_dims(
        jnp.linalg.vector_norm(displacement, axis=-1), axis=-1
    )
    view_direction = displacement / displacement_norm

    # Exact cancellation-free evaluation of t + |x - r(t)| / c
    detector_norm = jnp.expand_dims(
        jnp.linalg.vector_norm(detector_position, axis=-1), axis=-1
    )
    r_squared = jnp.expand_dims(
        jnp.sum(particle_position * particle_position, axis=-1), axis=-1
    )
    x_dot_r = jnp.expand_dims(
        jnp.sum(detector_position * particle_position, axis=-1), axis=-1
    )
    delta_r = (-2.0 * x_dot_r + r_squared) / (displacement_norm + detector_norm + 1e-30)

    if is_lab_time:
        beta = (particle_velocity / gamma_factor) / c
        if initial_momentum is not None:
            init_gamma = jnp.expand_dims(initial_momentum[:, 0] / c, axis=-1)
            beta_0 = (initial_momentum[:, 1:4] / init_gamma) / c
            beta = beta - beta_0
    else:
        beta = particle_velocity / c
        if initial_momentum is not None:
            init_gamma = jnp.expand_dims(initial_momentum[:, 0] / c, axis=-1)
            beta_0 = (initial_momentum[:, 1:4] / init_gamma) / c
            beta = beta - gamma_factor * beta_0

    n_cross_beta = jnp.cross(view_direction, beta)
    electric_field_common_term = jnp.cross(view_direction, n_cross_beta)

    electric_field_first_term = -((1j * frequency) / c) * (
        electric_field_common_term / displacement_norm
    )
    magnetic_field_first_term = ((1j * frequency) / c) * (
        n_cross_beta / displacement_norm
    )

    if include_second_order_terms:
        displacement_norm_squared = displacement_norm * displacement_norm
        electric_field_second_term = (
            electric_field_common_term
            + view_direction
            * (
                (1.0 if is_lab_time else gamma_factor)
                + jnp.expand_dims(jnp.linalg.vecdot(view_direction, beta), axis=-1)
            )
        ) / displacement_norm_squared
        magnetic_field_second_term = n_cross_beta / displacement_norm_squared
        electric_field_terms = electric_field_first_term + electric_field_second_term
        magnetic_field_terms = magnetic_field_first_term + magnetic_field_second_term
    else:
        electric_field_terms = electric_field_first_term
        magnetic_field_terms = magnetic_field_first_term

    retarded_time_offset = laboratory_time + delta_r / c
    detector_travel_time = detector_norm / c
    return (
        retarded_time_offset,
        detector_travel_time,
        electric_field_terms,
        magnetic_field_terms,
    )


@jdc.jit
def compute_scattered_electric_and_magnetic_fields(
    frequency: float | jax.Array,
    position: jax.Array,
    momentum: jax.Array,
    initial_position: jax.Array,
    detector_position: jax.Array,
    include_second_order_terms: jdc.Static[bool] = False,
    is_lab_time: jdc.Static[bool] = False,
    initial_momentum: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Computes scattered Gaussian-unit Fourier fields ``(E_tilde, B_tilde_Gauss)``
    from moving charges via Liénard-Wiechert potentials.
    """
    retarded_time_offset, detector_travel_time, e_terms, b_terms = (
        compute_lienard_wiechert_components(
            frequency,
            position,
            momentum,
            initial_position,
            detector_position,
            include_second_order_terms=include_second_order_terms,
            is_lab_time=is_lab_time,
            initial_momentum=initial_momentum,
        )
    )
    oscillatory_kernel = jnp.exp(1j * frequency * retarded_time_offset) * jnp.exp(
        1j * frequency * detector_travel_time
    )
    return (
        oscillatory_kernel * e_terms / (2.0 * pi),
        oscillatory_kernel * b_terms / (2.0 * pi),
    )


@jdc.jit
def compute_coherent_detector_and_spectrum_fields(
    positions: jax.Array,
    momenta: jax.Array,
    origin_positions: jax.Array,
    detector_positions: jax.Array,
    radiation_frequency: float | jax.Array,
    spectrum_position: jax.Array,
    frequencies: jax.Array,
    is_lab_time: jdc.Static[bool] = True,
    initial_momentum: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Evaluates coherently summed scattered fields on the detector and spectrum observer."""

    def compute_pixel(dp: jax.Array) -> tuple[jax.Array, jax.Array]:
        E, B = compute_scattered_electric_and_magnetic_fields(
            radiation_frequency,
            positions,
            momenta,
            origin_positions,
            dp,
            is_lab_time=is_lab_time,
            initial_momentum=initial_momentum,
        )
        return jnp.sum(E, axis=0), jnp.sum(B, axis=0)

    dE_det, dB_det = jax.vmap(compute_pixel)(detector_positions)

    def compute_spec(w: jax.Array) -> jax.Array:
        e, _ = compute_scattered_electric_and_magnetic_fields(
            w,
            positions,
            momenta,
            origin_positions,
            spectrum_position,
            is_lab_time=is_lab_time,
            initial_momentum=initial_momentum,
        )
        return jnp.sum(e, axis=0)

    dE_spec = jax.vmap(compute_spec)(frequencies)
    return dE_det, dB_det, dE_spec


@jdc.jit
def compute_coherent_detector_fields_multifreq(
    positions: jax.Array,
    momenta: jax.Array,
    origin_positions: jax.Array,
    detector_positions: jax.Array,
    frequencies: jax.Array,
    is_lab_time: jdc.Static[bool] = True,
    initial_momentum: jax.Array | None = None,
    include_second_order_terms: jdc.Static[bool] = False,
    pixel_batch_size: jdc.Static[int | None] = 64,
) -> tuple[jax.Array, jax.Array]:
    """Fused multi-frequency Liénard-Wiechert coherent detector kernel returning
    compact arrays of shape ``(num_pixels, num_frequencies, 3)``.
    """
    laboratory_time = positions[:, 0] / c
    particle_position = positions[:, 1:4]
    initial_pos_3d = origin_positions[:, 1:4]
    particle_displacement = particle_position - initial_pos_3d
    r_squared = jnp.sum(particle_position * particle_position, axis=-1)

    particle_velocity = momenta[:, 1:4]
    gamma_factor = jnp.expand_dims(momenta[:, 0] / c, axis=-1)

    if is_lab_time:
        beta = (particle_velocity / gamma_factor) / c
        if initial_momentum is not None:
            init_gamma = jnp.expand_dims(initial_momentum[:, 0] / c, axis=-1)
            beta_0 = (initial_momentum[:, 1:4] / init_gamma) / c
            beta = beta - beta_0
    else:
        beta = particle_velocity / c
        if initial_momentum is not None:
            init_gamma = jnp.expand_dims(initial_momentum[:, 0] / c, axis=-1)
            beta_0 = (initial_momentum[:, 1:4] / init_gamma) / c
            beta = beta - gamma_factor * beta_0

    freqs = jnp.asarray(frequencies)

    def compute_pixel(dp: jax.Array) -> tuple[jax.Array, jax.Array]:
        displacement = (dp - initial_pos_3d) - particle_displacement
        displacement_norm = jnp.linalg.vector_norm(displacement, axis=-1)
        displacement_norm_col = jnp.expand_dims(displacement_norm, axis=-1)
        view_direction = displacement / displacement_norm_col

        detector_norm = jnp.linalg.vector_norm(dp)
        x_dot_r = jnp.sum(particle_position * dp, axis=-1)
        delta_r = (-2.0 * x_dot_r + r_squared) / (
            displacement_norm + detector_norm + 1e-30
        )
        retarded_time_offset = laboratory_time + delta_r / c

        n_cross_beta = jnp.cross(view_direction, beta)
        e_common = jnp.cross(view_direction, n_cross_beta)
        e_geom = e_common / displacement_norm_col
        b_geom = n_cross_beta / displacement_norm_col

        phase_matrix = jnp.exp(1j * retarded_time_offset[:, None] * freqs[None, :])
        phase_re = jnp.real(phase_matrix)
        phase_im = jnp.imag(phase_matrix)

        e_sum = jnp.matmul(phase_re.T, e_geom) + 1j * jnp.matmul(phase_im.T, e_geom)
        b_sum = jnp.matmul(phase_re.T, b_geom) + 1j * jnp.matmul(phase_im.T, b_geom)

        det_phase = jnp.exp(1j * freqs * (detector_norm / c))
        e_prefactor = (-(1j * freqs) / (2.0 * pi * c)) * det_phase
        b_prefactor = ((1j * freqs) / (2.0 * pi * c)) * det_phase

        E_pix = e_prefactor[:, None] * e_sum
        B_pix = b_prefactor[:, None] * b_sum

        if include_second_order_terms:
            inv_r_sq = 1.0 / (displacement_norm_col * displacement_norm_col)
            ndotb = jnp.expand_dims(jnp.linalg.vecdot(view_direction, beta), axis=-1)
            e_geom2 = (
                e_common
                + view_direction * ((1.0 if is_lab_time else gamma_factor) + ndotb)
            ) * inv_r_sq
            b_geom2 = n_cross_beta * inv_r_sq
            base_prefactor = (1.0 / (2.0 * pi)) * det_phase
            E_pix = E_pix + base_prefactor[:, None] * (
                jnp.matmul(phase_re.T, e_geom2) + 1j * jnp.matmul(phase_im.T, e_geom2)
            )
            B_pix = B_pix + base_prefactor[:, None] * (
                jnp.matmul(phase_re.T, b_geom2) + 1j * jnp.matmul(phase_im.T, b_geom2)
            )

        return E_pix, B_pix

    if pixel_batch_size is not None and pixel_batch_size > 0:
        return jax.lax.map(
            compute_pixel, detector_positions, batch_size=pixel_batch_size
        )

    return jax.vmap(compute_pixel)(detector_positions)


@jdc.jit
def compute_larmor_power_from_derivatives(
    momentum: jax.Array,
    d_momentum: jax.Array,
    is_lab_time: jdc.Static[bool] = True,
    particle_charge: jdc.Static[float] = ELECTRON_CHARGE,
    particle_mass: jdc.Static[float] = ELECTRON_MASS,
) -> jax.Array:
    """Computes instantaneous relativistic Larmor radiated power ``dU_Larmor / dt``."""
    du0 = d_momentum[..., 0]
    du_spatial_sq = jnp.sum(jnp.square(d_momentum[..., 1:4]), axis=-1)
    invariant_accel_sq = jnp.maximum(du_spatial_sq - jnp.square(du0), 0.0)

    if is_lab_time:
        gamma_sq = jnp.square(momentum[..., 0] / (particle_mass * c))
        invariant_accel_sq = gamma_sq * invariant_accel_sq

    prefactor = (2.0 * (particle_charge**2)) / (3.0 * (particle_mass**2) * (c**3))
    return prefactor * invariant_accel_sq


_DEFAULT_LORENTZ_FORCE = LorentzForce()


@jdc.jit
def compute_larmor_radiated_energy_step_source(
    position: jax.Array,
    momentum: jax.Array,
    time_step: float,
    field_source: jdc.Static[FieldSource],
    force: jdc.Static[ForceLaw] = _DEFAULT_LORENTZ_FORCE,
    is_lab_time: jdc.Static[bool] = True,
    particle_charge: jdc.Static[float] = ELECTRON_CHARGE,
    particle_mass: jdc.Static[float] = ELECTRON_MASS,
) -> jax.Array:
    """Computes per-particle Larmor radiated energy increment ``P_Larmor * dt`` over one step."""
    em = field_source.evaluate(position)
    _, du_dtau = force.proper_time_derivatives(
        position, momentum, em.electric_field, em.magnetic_field
    )
    power = compute_larmor_power_from_derivatives(
        momentum,
        du_dtau,
        is_lab_time=False,
        particle_charge=particle_charge,
        particle_mass=particle_mass,
    )
    if is_lab_time:
        return power * time_step

    gamma = momentum[..., 0] / (particle_mass * c)
    return power * gamma * time_step
