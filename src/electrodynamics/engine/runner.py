from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import PartitionSpec as P

from electrodynamics.analysis.energy import (
    analyze_energy_transfer,
    build_energy_summary_dict,
    compute_detector_spectral_energy,
    compute_detector_total_energy,
    compute_electron_kinetic_energy_balance,
    compute_factorized_detector_energy,
    compute_incident_beam_energy,
)
from electrodynamics.detectors.placement import FixedPlacement
from electrodynamics.dynamics.integrators import Stepper
from electrodynamics.engine.config import (
    SimulationConfig,
    SimulationContext,
    SimulationKinematics,
)
from electrodynamics.engine.observables import (
    PreparedObservable,
    Snapshots,
)
from electrodynamics.io.run_store import RunStore
from electrodynamics.jax_runtime import iterate_sharded_particle_batches
from electrodynamics.optics.beams import PlaneWave
from electrodynamics.optics.fields import FieldSource


@dataclass
class SimulationResult:
    """In-memory and optional on-disk result returned by ``SimulationEngine.run``."""

    config: SimulationConfig
    context: SimulationContext
    kinematics: SimulationKinematics
    initial_positions: np.ndarray
    initial_momenta: np.ndarray
    final_positions: np.ndarray
    final_momenta: np.ndarray
    observables: dict[str, dict[str, Any]]
    energy_summary: dict[str, Any] | None = None
    regime_validity: dict[str, Any] | None = None
    run_store: RunStore | None = None
    wall_time_seconds: float = 0.0


def _spec_p_i(tree: Any) -> Any:
    return jax.tree_util.tree_map(
        lambda arr: P("i", *(None,) * (arr.ndim - 1)),
        tree,
    )


def _spec_p_time_i(tree: Any) -> Any:
    return jax.tree_util.tree_map(
        lambda arr: P(None, "i", *(None,) * (arr.ndim - 2)),
        tree,
    )


def _spec_p_rep(tree: Any) -> Any:
    return jax.tree_util.tree_map(lambda _: P(), tree)


def _make_interval_kernel(
    n_steps: int,
    dt: float,
    stepper: Stepper,
    field_source: FieldSource,
    has_initial_drift: bool,
    pp_obs: tuple[PreparedObservable, ...],
    coh_obs: tuple[PreparedObservable, ...],
    pp_carry_template: Any,
    coh_carry_template: Any,
    batch_size: int,
):
    """Builds a sharded ``jax.lax.scan`` interval kernel specialized for the active observables."""
    pp_in_specs = _spec_p_i(pp_carry_template)
    pp_hist_specs = tuple(P(None, "i") if o.records_history else () for o in pp_obs)
    # Wait: TrajectoryRecorder yields tuples of arrays of shape (shard_batch, ...).
    # Using tree_map on a sample step output ensures exact PartitionSpecs!
    sample_pp_hist = []
    for o in pp_obs:
        if not o.records_history:
            sample_pp_hist.append(())
        else:
            # Determine leaf ranks by tracing abstractly on batch_size
            fake_pos = jax.ShapeDtypeStruct((batch_size, 4), jnp.float64)
            fake_mom = jax.ShapeDtypeStruct((batch_size, 4), jnp.float64)
            fake_carry = jax.tree_util.tree_map(
                lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype),
                o.init_carry(batch_size),
            )
            fake_dyn = tuple(
                jax.ShapeDtypeStruct(x.shape, x.dtype) for x in o.dynamic_inputs()
            )
            _, out_shape = jax.eval_shape(
                lambda c, p, m, ip, im, d, obs=o: obs.step(
                    c, p, m, dt, ip, im, stepper, field_source, has_initial_drift, d
                ),
                fake_carry,
                fake_pos,
                fake_mom,
                fake_pos,
                fake_mom,
                fake_dyn,
            )
            sample_pp_hist.append(
                jax.tree_util.tree_map(
                    lambda leaf: P(None, "i", *(None,) * (leaf.ndim - 1)),
                    out_shape,
                )
            )
    pp_hist_specs = tuple(sample_pp_hist)
    coh_carry_specs = _spec_p_rep(coh_carry_template)
    coh_hist_specs = tuple(P() if o.records_history else () for o in coh_obs)

    @jax.shard_map(
        in_specs=(
            P("i", None),
            P("i", None),
            P("i", None),
            P("i", None),
            pp_in_specs,
            None,
        ),
        out_specs=(
            P("i", None),
            P("i", None),
            pp_in_specs,
            coh_carry_specs,
            pp_hist_specs,
            coh_hist_specs,
        ),
    )
    def run_interval(
        cur_pos: jax.Array,
        cur_mom: jax.Array,
        init_pos: jax.Array,
        init_mom: jax.Array,
        pp_carries: Any,
        all_dyn_inputs: tuple[tuple[jax.Array, ...], tuple[tuple[jax.Array, ...], ...]],
    ):
        pp_dyn_all, coh_dyn_all = all_dyn_inputs
        shard_batch = len(cur_pos)
        coh_zero = tuple(
            jax.tree_util.tree_map(
                lambda x: jax.lax.pcast(x, "i", to="varying"),
                o.init_carry(shard_batch),
            )
            for o in coh_obs
        )

        def scan_fn(carry, _):
            pos, mom, pp_c, coh_c = carry
            new_pos, new_mom = stepper.step(pos, mom, dt, field_source)

            next_pp_c = []
            pp_step_outs = []
            for obs, c_val, dyn in zip(pp_obs, pp_c, pp_dyn_all, strict=True):
                nc, out = obs.step(
                    c_val,
                    new_pos,
                    new_mom,
                    dt,
                    init_pos,
                    init_mom,
                    stepper,
                    field_source,
                    has_initial_drift,
                    dyn,
                )
                next_pp_c.append(nc)
                pp_step_outs.append(out if obs.records_history else ())

            next_coh_c = []
            coh_step_outs = []
            for obs, c_val, dyn in zip(coh_obs, coh_c, coh_dyn_all, strict=True):
                nc, out = obs.step(
                    c_val,
                    new_pos,
                    new_mom,
                    dt,
                    init_pos,
                    init_mom,
                    stepper,
                    field_source,
                    has_initial_drift,
                    dyn,
                )
                next_coh_c.append(nc)
                coh_step_outs.append(out if obs.records_history else ())

            return (
                new_pos,
                new_mom,
                tuple(next_pp_c),
                tuple(next_coh_c),
            ), (tuple(pp_step_outs), tuple(coh_step_outs))

        (final_pos, final_mom, final_pp, final_coh), (pp_hist, coh_hist) = jax.lax.scan(
            scan_fn,
            (cur_pos, cur_mom, pp_carries, coh_zero),
            None,
            length=n_steps,
        )
        reduced_coh = tuple(
            jax.tree_util.tree_map(lambda x: jax.lax.psum(x, "i"), c_val)
            for c_val in final_coh
        )
        reduced_coh_hist = tuple(
            jax.tree_util.tree_map(lambda x: jax.lax.psum(x, "i"), h_val)
            if o.records_history
            else ()
            for o, h_val in zip(coh_obs, coh_hist, strict=True)
        )
        return final_pos, final_mom, final_pp, reduced_coh, pp_hist, reduced_coh_hist

    return run_interval


def _compute_energy_summary_if_possible(
    resolved_cfg: SimulationConfig,
    ctx: SimulationContext,
    initial_momenta: np.ndarray,
    final_momenta: np.ndarray,
    obs_outputs: dict[str, dict[str, Any]],
) -> dict[str, Any] | None:
    if "detector_2d" not in obs_outputs:
        return None

    primary = resolved_cfg.fields.primary_pulse()
    beam = primary.beam
    env = primary.envelope

    det_out = obs_outputs["detector_2d"]
    assert isinstance(ctx.primary_detector_placement, FixedPlacement)
    det_grid = ctx.primary_detector_placement.geometry.build_grid(
        distance=ctx.primary_detector_placement.distance,
        reflection_angle=float(det_out["reflection_angle"]),
        direction=int(det_out["direction"]),
    )

    mf_out = obs_outputs.get("detector_multifreq")
    spec_out = obs_outputs.get("spectrum")
    larmor_out = obs_outputs.get("larmor")

    target_radius = resolved_cfg.target.geometry.characteristic_radius()
    aperture_rad = (
        target_radius if target_radius is not None and target_radius > 0.0 else None
    )
    if isinstance(beam, PlaneWave) and aperture_rad is None:
        return None

    omega_center = float(det_out["frequency"])
    spectral_energy = compute_detector_spectral_energy(
        det_out["electric_field"],
        det_out["magnetic_field"],
        det_grid.area_weights_2d,
        normal_vector=det_grid.normal_local,
        detector_positions=det_grid.local_coords_2d,
    )
    factorized_res = (
        compute_factorized_detector_energy(
            det_out["electric_field"],
            det_out["magnetic_field"],
            det_grid.area_weights_2d,
            spec_out["frequencies"],
            spec_out["electric_field"],
            reference_frequency=omega_center,
            normal_vector=det_grid.normal_local,
        )
        if spec_out is not None
        else None
    )

    if mf_out is not None:
        total_res = compute_detector_total_energy(
            mf_out["electric_field"],
            mf_out["magnetic_field"],
            det_grid.area_weights_2d,
            mf_out["frequency_weights"],
            normal_vector=det_grid.normal_local,
            detector_positions=det_grid.local_coords_2d,
        )
        detector_energy_au = total_res.total_energy_au
        energy_method = "multifreq-quadrature"
    elif factorized_res is not None:
        total_res = None
        detector_energy_au = factorized_res.total_energy_au
        energy_method = "factorized-spectrum"
    else:
        return None

    incident_energy_au = compute_incident_beam_energy(
        beam,
        env,
        aperture_radius=aperture_rad if isinstance(beam, PlaneWave) else None,
        incidence_angle=ctx.kinematics.incidence_angle_rad,
    )
    intercepted_energy_au = (
        compute_incident_beam_energy(
            beam,
            env,
            aperture_radius=aperture_rad,
            incidence_angle=ctx.kinematics.incidence_angle_rad,
        )
        if aperture_rad is not None
        else None
    )
    kinetic_balance = compute_electron_kinetic_energy_balance(
        initial_momenta,
        final_momenta,
        particle_mass=resolved_cfg.target.momentum.particle_mass,
    )
    larmor_total_au = (
        float(larmor_out["total_energy"]) if larmor_out is not None else None
    )

    analysis = analyze_energy_transfer(
        detector_energy_au=detector_energy_au,
        incident_energy_au=incident_energy_au,
        doppler_factor=ctx.kinematics.doppler_factor,
        num_electrons=len(initial_momenta),
        detector_energy_factorized_au=(
            factorized_res.total_energy_au if factorized_res is not None else None
        ),
        intercepted_incident_energy_au=intercepted_energy_au,
        larmor_energy_au=larmor_total_au,
        electron_kinetic_energy=kinetic_balance,
        sheet_radius=aperture_rad,
        gamma=ctx.kinematics.gamma,
        laser_frequency=ctx.kinematics.laser_frequency_au,
        incidence_angle=ctx.kinematics.incidence_angle_rad,
        physical_num_electrons=resolved_cfg.run.physical_electrons,
        physical_bunch_charge_pc=resolved_cfg.run.physical_bunch_charge_pc,
    )
    return build_energy_summary_dict(
        analysis,
        detector_spectral_energy=spectral_energy,
        detector_total_energy=total_res,
        factorized_detector_energy=factorized_res,
        energy_method=energy_method,
    )


class SimulationEngine:
    """Unified JAX-sharded trajectory & radiation engine driving all ``SimulationConfig`` presets."""

    @classmethod
    def run(
        cls,
        config: SimulationConfig,
        *,
        save: bool = True,
        output_dir: Path | None = None,
    ) -> SimulationResult:
        t_start = perf_counter()
        resolved_cfg, ctx = config.resolve()

        rng = np.random.default_rng(resolved_cfg.run.seed)
        bunch = resolved_cfg.target.sample(rng)

        initial_positions_np = bunch.positions
        initial_momenta_np = bunch.momenta
        initial_positions_jnp = jnp.asarray(initial_positions_np, dtype=jnp.float64)
        initial_momenta_jnp = jnp.asarray(initial_momenta_np, dtype=jnp.float64)

        effective_batch_size = min(resolved_cfg.run.batch_size, bunch.num_particles)
        num_devices = min(bunch.num_particles, len(jax.devices()))
        if bunch.num_particles % effective_batch_size != 0:
            raise ValueError(
                f"num_particles ({bunch.num_particles}) must be divisible by batch_size ({effective_batch_size})"
            )
        if effective_batch_size % num_devices != 0:
            raise ValueError(
                f"batch_size ({effective_batch_size}) must be divisible by num_devices ({num_devices})"
            )

        regime_report = resolved_cfg.check_regime_validity()
        regime_dict = (
            regime_report.to_summary_dict() if regime_report is not None else None
        )

        store: RunStore | None = None
        if save:
            if output_dir is not None:
                store = RunStore(root=output_dir)
                store.ensure_dirs()
            else:
                run_dt = datetime.now(UTC).astimezone()
                store = RunStore.create(
                    experiment_name=resolved_cfg.name,
                    run_datetime=run_dt,
                    overwrite=resolved_cfg.run.overwrite,
                    overwrite_run_tag=resolved_cfg.run.overwrite_run_tag,
                    run_tag=resolved_cfg.run.run_tag,
                    runs_root=resolved_cfg.run.runs_root,
                )
            store.save_config(
                {
                    "schema_version": 2,
                    "config": resolved_cfg,
                    "kinematics": ctx.kinematics,
                    "metadata": dict(resolved_cfg.metadata),
                }
            )
            if regime_dict is not None:
                store.save_summary("regime", regime_dict)

        prepared_all = [obs.prepare(ctx) for obs in resolved_cfg.observables]
        snap_obs = [
            obs for obs in resolved_cfg.observables if isinstance(obs, Snapshots)
        ]
        snap_times = tuple(sorted({t for s in snap_obs for t in s.times}))
        interval_targets, interval_steps = resolved_cfg.time.split_at_snapshots(
            snap_times
        )
        snapshot_interval_indices = {
            idx
            for idx, target_t in enumerate(interval_targets)
            if any(
                abs(target_t - st) < 0.5 * resolved_cfg.time.time_step
                for st in snap_times
            )
        }

        pp_obs = tuple(
            p
            for p in prepared_all
            if p.sharding == "per_particle" and p.name != "snapshots"
        )
        coh_obs = tuple(p for p in prepared_all if p.sharding == "coherent")

        pp_host_accs = [o.init_host_accumulator() for o in pp_obs]
        coh_host_accs = [o.init_host_accumulator() for o in coh_obs]
        all_dyn_inputs = (
            tuple(o.dynamic_inputs() for o in pp_obs),
            tuple(o.dynamic_inputs() for o in coh_obs),
        )

        pp_carry_template = tuple(o.init_carry(effective_batch_size) for o in pp_obs)
        coh_carry_template = tuple(o.init_carry(effective_batch_size) for o in coh_obs)

        interval_kernels: dict[int, Any] = {}
        for n_steps in set(interval_steps):
            interval_kernels[n_steps] = _make_interval_kernel(
                n_steps=n_steps,
                dt=resolved_cfg.time.time_step,
                stepper=resolved_cfg.stepper,
                field_source=resolved_cfg.fields,
                has_initial_drift=ctx.has_initial_drift,
                pp_obs=pp_obs,
                coh_obs=coh_obs,
                pp_carry_template=pp_carry_template,
                coh_carry_template=coh_carry_template,
                batch_size=effective_batch_size,
            )

        final_pos_batches: list[np.ndarray] = []
        final_mom_batches: list[np.ndarray] = []
        snap_pos_by_idx: dict[int, list[np.ndarray]] = {
            idx: [] for idx in sorted(snapshot_interval_indices)
        }
        snap_mom_by_idx: dict[int, list[np.ndarray]] = {
            idx: [] for idx in sorted(snapshot_interval_indices)
        }

        for _, _, batch_init_pos, batch_init_mom in iterate_sharded_particle_batches(
            initial_positions_jnp, initial_momenta_jnp, effective_batch_size
        ):
            cur_pos = batch_init_pos
            cur_mom = batch_init_mom
            pp_carries = jax.tree_util.tree_map(
                lambda arr: jax.device_put(arr, P("i", *(None,) * (arr.ndim - 1))),
                pp_carry_template,
            )
            batch_coh_sum: Any = None
            pp_hist_intervals: list[list[Any]] = [[] for _ in pp_obs]
            coh_hist_intervals: list[list[Any]] = [[] for _ in coh_obs]

            for interval_idx, n_steps in enumerate(interval_steps):
                kernel = interval_kernels[n_steps]
                (
                    cur_pos,
                    cur_mom,
                    pp_carries,
                    interval_coh,
                    interval_pp_hist,
                    interval_coh_hist,
                ) = kernel(
                    cur_pos,
                    cur_mom,
                    batch_init_pos,
                    batch_init_mom,
                    pp_carries,
                    all_dyn_inputs,
                )

                if batch_coh_sum is None:
                    batch_coh_sum = interval_coh
                else:
                    batch_coh_sum = jax.tree_util.tree_map(
                        lambda a, b: a + b, batch_coh_sum, interval_coh
                    )

                for i, obs in enumerate(pp_obs):
                    if obs.records_history:
                        pp_hist_intervals[i].append(interval_pp_hist[i])
                for i, obs in enumerate(coh_obs):
                    if obs.records_history:
                        coh_hist_intervals[i].append(interval_coh_hist[i])

                if interval_idx in snapshot_interval_indices:
                    snap_pos_by_idx[interval_idx].append(np.asarray(cur_pos))
                    snap_mom_by_idx[interval_idx].append(np.asarray(cur_mom))

            final_pos_batches.append(np.asarray(cur_pos))
            final_mom_batches.append(np.asarray(cur_mom))

            for i, obs in enumerate(pp_obs):
                pp_host_accs[i] = obs.merge_batch(
                    pp_host_accs[i], pp_carries[i], pp_hist_intervals[i]
                )
            for i, obs in enumerate(coh_obs):
                assert batch_coh_sum is not None
                coh_host_accs[i] = obs.merge_batch(
                    coh_host_accs[i], batch_coh_sum[i], coh_hist_intervals[i]
                )

        final_positions_np = np.concatenate(final_pos_batches, axis=0)
        final_momenta_np = np.concatenate(final_mom_batches, axis=0)

        obs_outputs: dict[str, dict[str, Any]] = {}
        particles_payload = {
            "initial_positions": initial_positions_np,
            "initial_momenta": initial_momenta_np,
            "final_positions": final_positions_np,
            "final_momenta": final_momenta_np,
        }
        obs_outputs["particles"] = particles_payload
        if store is not None:
            store.save_observable("particles", **particles_payload)

        for obs, acc in zip(pp_obs, pp_host_accs, strict=True):
            obs_outputs[obs.name] = obs.finalize_and_save(acc, store, ctx)
        for obs, acc in zip(coh_obs, coh_host_accs, strict=True):
            obs_outputs[obs.name] = obs.finalize_and_save(acc, store, ctx)

        if snapshot_interval_indices:
            sorted_idxs = sorted(snapshot_interval_indices)
            snap_times_arr = np.asarray(
                [interval_targets[idx] for idx in sorted_idxs], dtype=np.float64
            )
            snap_pos_arr = np.stack(
                [np.concatenate(snap_pos_by_idx[idx], axis=0) for idx in sorted_idxs],
                axis=0,
            )
            snap_mom_arr = np.stack(
                [np.concatenate(snap_mom_by_idx[idx], axis=0) for idx in sorted_idxs],
                axis=0,
            )
            snap_payload = {
                "times": snap_times_arr,
                "positions": snap_pos_arr,
                "momenta": snap_mom_arr,
            }
            obs_outputs["snapshots"] = snap_payload
            if store is not None:
                store.save_observable("snapshots", **snap_payload)

        energy_summary = _compute_energy_summary_if_possible(
            resolved_cfg,
            ctx,
            initial_momenta_np,
            final_momenta_np,
            obs_outputs,
        )
        if store is not None and energy_summary is not None:
            store.save_summary("energy", energy_summary)

        wall_time = perf_counter() - t_start
        return SimulationResult(
            config=resolved_cfg,
            context=ctx,
            kinematics=ctx.kinematics,
            initial_positions=initial_positions_np,
            initial_momenta=initial_momenta_np,
            final_positions=final_positions_np,
            final_momenta=final_momenta_np,
            observables=obs_outputs,
            energy_summary=energy_summary,
            regime_validity=regime_dict,
            run_store=store,
            wall_time_seconds=wall_time,
        )
