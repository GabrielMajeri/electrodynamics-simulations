# Theoretical & Numerical Physics Formulation

This document presents the complete, end-to-end physical model and numerical equations implemented in `electrodynamics-simulations` for relativistic laser–electron scattering, coherent superradiant orbital angular momentum (OAM) radiation, and total energy accounting. It complements [`docs/conventions.md`](conventions.md) (authoritative code conventions and sign tables) and [`docs/architecture.md`](architecture.md) (module layout and JAX execution model).

---

## 1. Unit System, Relativistic Kinematics & Coordinate Geometry

### 1.1 Gaussian-Like Hartree Atomic Units and SI Conversions

All numerical integration, field evaluation, and radiation diagnostics operate in **Hartree atomic units** ($\hbar = m_e = |e| = 4\pi\varepsilon_0 = 1$) combined with **Gaussian electromagnetic expressions** (so Coulomb and Liénard–Wiechert denominators contain no $4\pi\varepsilon_0$ factors). In this system, the fine-structure constant is $\alpha_{\mathrm{fs}} \approx 1/c$, the vacuum speed of light is $c = 137.036\,\mathrm{a.u.}$, and the default Ti:Sapphire laser frequency $\omega_0 = 0.057\,\mathrm{a.u.}$ corresponds to wavelength $\lambda_0 = 2\pi c / \omega_0 = 15105.66\,\mathrm{a.u.} \approx 799.36\,\mathrm{nm}$ ($\approx 800\,\mathrm{nm}$, photon energy $\hbar\omega_0 \approx 1.551\,\mathrm{eV}$).

Exact 2022 CODATA reference factors ([`constants.py`](../src/electrodynamics/constants.py)) map atomic units to laboratory SI quantities:

| Physical Quantity | Atomic Unit Symbol | Value in SI / Reference Units | Code Constant / Helper |
| --- | --- | --- | --- |
| Speed of light | $c$ | $137.036\,\mathrm{a.u.}$ ($\approx 2.9979\times 10^8\,\mathrm{m/s}$) | `SPEED_OF_LIGHT` |
| Electron mass & charge | $m_e, \; q$ | $1 \, m_e, \; -1 \, |e|$ | `ELECTRON_MASS`, `ELECTRON_CHARGE` |
| Bohr radius (length) | $a_0$ | $5.29177210544 \times 10^{-11}\,\mathrm{m}$ | `BOHR_RADIUS_M`, `au_length_to_meters` |
| Atomic time | $\hbar / E_h$ | $2.4188843265864 \times 10^{-17}\,\mathrm{s}$ | `ATOMIC_TIME_S`, `au_time_to_seconds` |
| Hartree energy | $E_h$ | $4.3597447222060 \times 10^{-18}\,\mathrm{J}$ | `HARTREE_TO_JOULES`, `au_energy_to_joules` |
| Hartree in eV | $E_h / e$ | $27.211386\,\mathrm{eV}$ | `HARTREE_TO_EV`, `au_energy_to_ev` |
| Elementary charge | $|e|$ | $1.602176634 \times 10^{-19}\,\mathrm{C}$ | `ELEMENTARY_CHARGE_C` |
| Electron rest energy | $m_e c^2$ | $0.5109989\,\mathrm{MeV}$ | `ELECTRON_REST_ENERGY_MEV` |

### 1.2 Relativistic 4-Vectors

Each simulated electron $j \in \{1, \dots, N_e\}$ is represented by a spacetime position 4-vector and a kinetic 4-momentum (with $(+,-,-,-)$ metric signature):

$$x^\mu = (ct,\, \mathbf{r}) = (ct,\, x,\, y,\, z), \qquad u^\mu = (p^0,\, \mathbf{u}) = (\gamma m_e c,\, \gamma m_e \mathbf{v}),$$

where $\mathbf{v} = \boldsymbol{\beta} c$ is the 3-velocity, $\gamma = (1 - \beta^2)^{-1/2} = u^0 / (m_e c)$ is the Lorentz factor, and the 4-momentum satisfies the mass-shell invariant

$$u_\mu u^\mu = (u^0)^2 - |\mathbf{u}|^2 = (m_e c)^2.$$

### 1.3 Laboratory Coordinate Geometry & Magnetic-Field Conventions

In the standard scattering configuration:

- The **incident laser beam** propagates in the $x\text{–}z$ plane along $\hat{\mathbf{k}}_{\mathrm{in}} = (\sin\theta_{\mathrm{in}},\, 0,\, \cos\theta_{\mathrm{in}})$, reducing to $+\hat{\mathbf{z}}$ at normal incidence ($\theta_{\mathrm{in}} = 0$).
- In flying-mirror and relativistic counter-propagating setups, the **electron bunch** starts at $z > 0$ moving along $-\hat{\mathbf{z}}$ with velocity $\mathbf{v}_0 = -\beta c\,\hat{\mathbf{z}}$ toward the origin, where it collides with the laser pulse.
- The **scattered radiation detector** sits in the far field along the backward/reflected wavevector $\hat{\mathbf{k}}_{\mathrm{re}} = (\sin\theta_{\mathrm{re}},\, 0,\, -\cos\theta_{\mathrm{re}})$ (reducing to $z = -R_{\mathrm{det}}$ at $\theta_{\mathrm{re}} = 0$), or along $+\hat{\mathbf{z}}$ for forward nanofiber emission.

> **Magnetic-field normalization convention:** Two distinct magnetic-field scalings appear in the codebase (see [`docs/conventions.md`](conventions.md#L44-L98)):
> 1. [`optics/beams.py`](../src/electrodynamics/optics/beams.py) returns the Lorentz-force magnetic field $\mathbf{B}_{\mathrm{beam}} = \mathbf{B}_{\mathrm{Gauss}} / c$, so $|\mathbf{B}_{\mathrm{beam}}| = |\mathbf{E}|/c$ for a plane wave and the Lorentz force is $\frac{d\mathbf{u}}{dt} = \frac{q}{m_e}(\mathbf{E} + \mathbf{v}\times\mathbf{B}_{\mathrm{beam}})$.
> 2. [`dynamics/radiation.py`](../src/electrodynamics/dynamics/radiation.py) returns Gaussian-unit Fourier scattered fields $\tilde{\mathbf{B}}_{\mathrm{Gauss}}$, satisfying $|\tilde{\mathbf{B}}_{\mathrm{Gauss}}| = |\tilde{\mathbf{E}}|$ in the far field.

---

## 2. Incident Electromagnetic Laser Fields

### 2.1 Normalized Amplitude and Polarization

For a monochromatic carrier of angular frequency $\omega_0$, wavenumber $k_0 = 2\pi/\lambda_0 = \omega_0 / c$, and period $T_0 = 2\pi/\omega_0$, the peak electric field amplitude $E_0$ is parameterized by the dimensionless relativistic laser strength parameter

$$a_0 = \frac{|q| E_0}{m_e c \omega_0}, \qquad E_0 = a_0 \frac{m_e c \omega_0}{|q|}.$$

Physically, $a_0 \sim 1$ marks the onset of relativistic quiver motion ($v_{\mathrm{osc}} \sim c$, strong harmonic generation, and ponderomotive frequency redshift), while $a_0 \ll 1$ corresponds to the linear Thomson / weak flying-mirror regime.

Transverse polarization ([`optics/polarization.py`](../src/electrodynamics/optics/polarization.py)) is represented by a complex unit-norm Jones vector $\mathbf{p} = (p_x, p_y) \in \mathbb{C}^2$ with $|p_x|^2 + |p_y|^2 = 1$:

$$\mathbf{p}_{\mathrm{LP},x} = (1, 0), \qquad \mathbf{p}_{\mathrm{LP},y} = (0, 1), \qquad \mathbf{p}_{\mathrm{RCP}} = \frac{1}{\sqrt{2}}(1,\, +i), \qquad \mathbf{p}_{\mathrm{LCP}} = \frac{1}{\sqrt{2}}(1,\, -i).$$

### 2.2 Paraxial Laguerre–Gauss, Gaussian, and Plane-Wave Modes

For a paraxial beam propagating along $+\hat{\mathbf{z}}$ with waist radius $w_0$ at $z = 0$, the Rayleigh range, beam radius, wavefront radius of curvature, and Gouy phase are

$$z_{R,0} = \frac{\pi w_0^2}{\lambda_0}, \qquad w(z) = w_0 \sqrt{1 + \left(\frac{z}{z_{R,0}}\right)^2}, \qquad R(z) = z\left[1 + \left(\frac{z_{R,0}}{z}\right)^2\right], \qquad \psi_G(z) = \arctan\!\left(\frac{z}{z_{R,0}}\right).$$

For a Laguerre–Gauss mode $\mathrm{LG}_{p,\ell}$ with radial index $p \in \mathbb{Z}_{\ge 0}$ and azimuthal topological charge $\ell \in \mathbb{Z}$ ([`LaguerreGaussBeam`](../src/electrodynamics/optics/beams.py)), the complex scalar mode amplitude is

$$u_{p,\ell}(x, y, z, t) = C_{p,\ell}\, E_0\, \frac{w_0}{w(z)}\, L_p^{|\ell|}\!\left(\frac{2r^2}{w(z)^2}\right) V_\ell(x, y)\, \exp\!\left(-\frac{r^2}{w(z)^2}\right) \exp\!\left[-i\left(k_0 z + \frac{k_0 r^2}{2 R(z)} - (2p + |\ell| + 1)\psi_G(z) - \omega_0 t\right)\right],$$

where $r = \sqrt{x^2 + y^2}$, $L_p^{|\ell|}(\xi)$ is the generalized Laguerre polynomial, the amplitude normalization is $C_{p,\ell} = \sqrt{2\, p! / (p + |\ell|)!}$, and the azimuthal phase factor is written in singularity-free Cartesian form (with $s_\ell = +1$ for $\ell \ge 0$ and $-1$ for $\ell < 0$):

$$V_\ell(x, y) = \left[\frac{\sqrt{2}}{w(z)}\left(x - i\, s_\ell\, y\right)\right]^{|\ell|} = \left(\frac{\sqrt{2}\,r}{w(z)}\right)^{|\ell|} e^{-i\ell\phi}.$$

Because $\exp(-i\ell\phi + i\omega_0 t)$ has real part $\cos(\omega_0 t - k_0 z - \ell\phi)$, positive $\ell > 0$ carries positive laboratory-frame OAM $L_z = +\ell\hbar$ per photon along $+\hat{\mathbf{z}}$.

The transverse fields are $\mathbf{E}_\perp = \mathrm{Re}(\mathbf{p}\, u_{p,\ell})$, $B_{\mathrm{beam}, x} = -E_y / c$, and $B_{\mathrm{beam}, y} = E_x / c$.

#### Exact vs. Approximate Paraxial Longitudinal Fields

A strictly transverse paraxial wave violates $\nabla\cdot\mathbf{E} = 0$ and $\nabla\cdot\mathbf{B} = 0$ at $O((k_0 w_0)^{-1})$. Using the paraxial Helmholtz condition ($\partial_z \approx -i k_0$), enforcing zero divergence yields first-order longitudinal components:

$$E_z = \mathrm{Re}\!\left(-\frac{i}{k_0}\left(p_x \frac{\partial u}{\partial x} + p_y \frac{\partial u}{\partial y}\right)\right), \qquad B_{\mathrm{beam}, z} = \mathrm{Re}\!\left(\frac{i}{\omega_0}\left(p_y \frac{\partial u}{\partial x} - p_x \frac{\partial u}{\partial y}\right)\right).$$

When `exact_paraxial=True` (default), [`optics/beams.py`](../src/electrodynamics/optics/beams.py) differentiates the full mode $u_{p,\ell}$ using $\frac{d}{d\xi}L_p^{|\ell|}(\xi) = -L_{p-1}^{|\ell|+1}(\xi)$ and the complex curvature parameter $Q(z) = \frac{2}{w(z)^2} + \frac{i k_0}{R(z)}$:

$$\frac{\partial u_{p,\ell}}{\partial x} = \Phi_{\mathrm{env}}\, L_p^{|\ell|}(\xi)\, \frac{\partial V_\ell}{\partial x} - x\, T_{\mathrm{env}}, \qquad T_{\mathrm{env}} = \Phi_{\mathrm{env}}\!\left[Q(z)\, V_\ell\, L_p^{|\ell|}(\xi) + \frac{4}{w(z)^2} V_\ell\, L_{p-1}^{|\ell|+1}(\xi)\right],$$

and analogously for $\partial_y u_{p,\ell}$, where $\Phi_{\mathrm{env}}$ collects the prefactor, Gaussian envelope, and phase without $V_\ell L_p^{|\ell|}$. Notably, for $|\ell| = 1$ with circular polarization, exact transverse derivatives preserve the nonzero on-axis longitudinal electric field $|E_z(r=0)| = \frac{2\sqrt{2} E_0}{k_0 w_0}$ (matching Hu et al., *Sci. Rep.* 8:7282, 2018), whereas `exact_paraxial=False` retains only the Gaussian $2/w(z)^2$ envelope term.

#### Intentional Beam Normalization Difference

`LaguerreGaussBeam` and `GaussianBeam` follow two distinct conventions preserved in the codebase:

| Beam Class | Amplitude Factor | Transverse Integral $\iint \|u(x,y,z)\|^2\,dA$ | Plane-Wave Limit / Note |
| --- | --- | --- | --- |
| `LaguerreGaussBeam` | $\sqrt{\dfrac{2\,p!}{(p + |\ell|)!}}\, E_0$ | $\pi w_0^2 E_0^2$ | Matches Hu et al. (2018); equals $2\times$ `GaussianBeam` energy at $p=\ell=0$. |
| `GaussianBeam` | $E_0$ | $\dfrac{\pi}{2} w_0^2 E_0^2$ | Standard on-axis peak $E_0$; $w_0 \to \infty$ reproduces plane wave. |
| `PlaneWave` | $E_0$ | Infinite ($\langle |\mathbf{E}_\perp|^2 \rangle_{\mathrm{cycle}} = \frac{1}{2} E_0^2$) | Spatially uniform carrier $\mathrm{Re}[\mathbf{p}\, E_0 e^{i(\omega_0 t - k_0 z)}]$. |

### 2.3 Oblique Incidence & Counter-Propagating Pulses

For a beam propagating in the $x\text{–}z$ plane at incidence angle $\theta_{\mathrm{in}}$ along $\hat{\mathbf{k}}_{\mathrm{in}} = (\sin\theta_{\mathrm{in}}, 0, \cos\theta_{\mathrm{in}})$ ([`LaserPulse`](../src/electrodynamics/optics/fields.py)), laboratory positions are mapped to the beam frame via rotation by $-\theta_{\mathrm{in}}$ about $\hat{\mathbf{y}}$,

$$x_b = x\cos\theta_{\mathrm{in}} - z\sin\theta_{\mathrm{in}}, \qquad y_b = y, \qquad z_b = x\sin\theta_{\mathrm{in}} + z\cos\theta_{\mathrm{in}},$$

and the resulting beam-frame field vectors $(\mathbf{E}_b, \mathbf{B}_{\mathrm{beam}, b})$ are rotated back to laboratory coordinates by $+\theta_{\mathrm{in}}$:

$$E_x = E_{x,b}\cos\theta_{\mathrm{in}} + E_{z,b}\sin\theta_{\mathrm{in}}, \qquad E_y = E_{y,b}, \qquad E_z = -E_{x,b}\sin\theta_{\mathrm{in}} + E_{z,b}\cos\theta_{\mathrm{in}}.$$

For two-stage counter-propagating setups ([`LaserPulse`](../src/electrodynamics/optics/fields.py) with `direction`, `focal_position`), a beam propagating along $s\,\hat{\mathbf{z}}$ ($s \in \{+1, -1\}$) focused at $z_{\mathrm{focal}}$ is evaluated at $z' = s(z - z_{\mathrm{focal}})$ with $(E_x, E_y, E_z) = (E'_x, E'_y, s E'_z)$ and $(B_x, B_y, B_z) = (s B'_x, s B'_y, B'_z)$.

### 2.4 Temporal Pulse Envelopes

The monochromatic beam fields are modulated by a scalar temporal envelope $g(\phi)$ ([`optics/pulses.py`](../src/electrodynamics/optics/pulses.py)) evaluated at the retarded phase coordinate

$$\phi(x^\mu) = \frac{ct - s\left(z_{\mathrm{proj}} - z_{\mathrm{ref}}\right)}{c}, \qquad z_{\mathrm{proj}} = x\sin\theta_{\mathrm{in}} + z\cos\theta_{\mathrm{in}}.$$

Three envelopes are implemented, each with exact squared-envelope integral $\mathcal{T}_g = \int_{-\infty}^\infty g(\phi)^2\,d\phi$:

| Pulse Model | Envelope Definition $g(\phi)$ | Exact Energy Integral $\mathcal{T}_g$ |
| --- | --- | --- |
| `GaussianPulseParameters` | $\exp\!\left[-\dfrac{(\phi - \phi_0)^2}{\tau_0^2}\right]$ | $\tau_0 \sqrt{\dfrac{\pi}{2}}$ |
| `CosineSquaredPulseParameters` | $\cos^2\!\left[\dfrac{\pi(\phi - \phi_0)}{2\tau_0}\right]\,\mathbf{1}_{|\phi - \phi_0| \le \tau_0}$ | $\dfrac{3}{4}\,\tau_0$ |
| `PulseWithFlatPeakParameters` | Gaussian rise ($\phi < \phi_0$), $1$ on $[\phi_0, \phi_0 + N_p\tau_0]$, Gaussian fall | $\tau_0\sqrt{\dfrac{\pi}{2}} + N_p\,\tau_0$ |

The pulsed fields acting on particles are $(\mathbf{E}_{\mathrm{tot}}, \mathbf{B}_{\mathrm{beam, tot}}) = g(\phi)\,(\mathbf{E}, \mathbf{B}_{\mathrm{beam}})$.

---

## 3. Electron Bunch Initialization & Relativistic Equations of Motion

### 3.1 Target Geometries & Collision Timing

Target particle distributions ([`targets/`](../src/electrodynamics/targets/__init__.py)) include:

- **Thin flying-mirror sheet** (`ThinSheetGeometry`): uniform disk of radius $R_{\mathrm{sheet}}$ and optional longitudinal thickness $\Delta z$, discretized either via deterministic equal-area concentric rings (`polar-grid`, $r_m = R_{\mathrm{sheet}}\sqrt{(m + 0.5)/N_r}$, $\phi_n = 2\pi n / N_\phi$ to suppress Monte Carlo shot noise), golden-angle `fibonacci` spiral, or uniform `random` sampling.
- **Volume/cylindrical targets**: uniform 2D disk (`DiskGeometry`), 3D ball (`BallGeometry`), and cylindrical nanofiber (`NanofiberGeometry`, bulk or surface skin depth).

In [`flying_mirror_chen2022.py`](../configs/flying_mirror_chen2022.py), the sheet is initialized at $z_{\mathrm{init}} = \beta c\, t_{\mathrm{coll}}$ with momentum $\mathbf{u}_0 = -\gamma m_e \beta c\,\hat{\mathbf{z}}$ (`MonoenergeticBeam`) and pulse peak $\phi_0 = t_{\mathrm{coll}}$, where

$$t_{\mathrm{coll}} = \frac{\tau_0 + R_{\mathrm{sheet}}|\sin\theta_{\mathrm{in}}|/c + 1.5\,T_0}{1 + \beta\cos\theta_{\mathrm{in}}},$$

so the entire sheet starts cleanly ahead of the cosine-squared pulse at $t = 0$, crosses $z = 0$ at $t = t_{\mathrm{coll}}$, and exits behind the pulse by $t = 2 t_{\mathrm{coll}}$.

### 3.2 Relativistic Lorentz Equations & RK4 Integration

The simulator integrates the relativistic Lorentz equations in two equivalent parameterizations ([`dynamics/forces.py`](../src/electrodynamics/dynamics/forces.py), [`dynamics/integrators.py`](../src/electrodynamics/dynamics/integrators.py)), both advanced via 4th-order Runge–Kutta (RK4):

1. **Proper-time formulation** (`ProperTimeRK4`, paired with `is_lab_time=False`):
   $$\frac{dx^\mu}{d\tau} = u^\mu, \qquad \frac{du^0}{d\tau} = \frac{q}{m_e c}\,\mathbf{u}\cdot\mathbf{E}, \qquad \frac{d\mathbf{u}}{d\tau} = \frac{q}{m_e}\left(\frac{u^0}{c}\mathbf{E} + \mathbf{u}\times\mathbf{B}_{\mathrm{beam}}\right),$$
   where $m_e = 1$ and $dt = \gamma\, d\tau$.

2. **Laboratory-time formulation** (`LabTimeRK4`, paired with `is_lab_time=True`):
   $$\frac{dx^\mu}{dt} = (c,\; \mathbf{v}), \qquad \mathbf{v} = \frac{c\,\mathbf{u}}{u^0}, \qquad \frac{du^0}{dt} = \frac{q}{m_e c}\,\mathbf{v}\cdot\mathbf{E}, \qquad \frac{d\mathbf{u}}{dt} = \frac{q}{m_e}\left(\mathbf{E} + \mathbf{v}\times\mathbf{B}_{\mathrm{beam}}\right).$$

From the particle trajectories, the code evaluates the ensemble **mechanical orbital angular momentum** and **total kinetic energy**:

$$L_{z,\mathrm{part}} = \sum_{j=1}^{N_e} \left(x_j p_{y,j} - y_j p_{x,j}\right), \qquad K_e = \sum_{j=1}^{N_e} \left(\gamma_j - 1\right) m_e c^2 = \sum_{j=1}^{N_e} c\left(u_j^0 - m_e c\right).$$

> **Test-particle model assumptions:** Particles move under the prescribed external laser fields without inter-particle Coulomb/space-charge self-fields or radiation-reaction damping. Consequently, single-particle mass shell $u_\mu u^\mu = (m_e c)^2$ is preserved to RK4 truncation error, and $K_e$ reflects ponderomotive work from the external pulse rather than radiative recoil. Quantitative limits on when self-fields and radiation reaction become non-negligible are tracked automatically in Section 8.6.

---

## 4. Relativistic Flying-Mirror Reflection Kinematics

For a flat relativistic mirror moving along $-\hat{\mathbf{z}}$ with speed $\beta c$ ($\gamma = (1-\beta^2)^{-1/2}$) illuminated at incidence angle $\theta_{\mathrm{in}}$ relative to the mirror normal, transforming to the mirror rest frame ($M'$) and back to the laboratory frame gives the exact reflection laws (Chen et al., *Sci. Rep.* 12:12524, 2022; [`compute_relativistic_reflection_parameters`](../src/electrodynamics/dynamics/radiation.py)):

1. **Incident angle and wavelength in the mirror rest frame:**
   $$\tan\theta'_{\mathrm{in}} = \frac{\sin\theta_{\mathrm{in}}}{\gamma(\cos\theta_{\mathrm{in}} + \beta)}, \qquad \lambda'_0 = \frac{\lambda_0}{\gamma(1 + \beta\cos\theta_{\mathrm{in}})}.$$

2. **Reflected angle and Doppler upshift factor in the laboratory frame:**
   $$\tan\theta_{\mathrm{re}} = \frac{\sin\theta'_{\mathrm{in}}}{\gamma(\cos\theta'_{\mathrm{in}} + \beta)}, \qquad D \equiv \frac{\omega_1}{\omega_0} = \frac{\lambda_0}{\lambda_1} = \gamma^2(1 + \beta\cos\theta_{\mathrm{in}})(1 + \beta\cos\theta'_{\mathrm{in}}).$$
   At normal head-on incidence ($\theta_{\mathrm{in}} = 0$), $\theta_{\mathrm{re}} = 0$ and the Doppler upshift reduces to
   $$D_0 = \frac{1 + \beta}{1 - \beta} = \gamma^2 (1 + \beta)^2 \xrightarrow{\gamma \gg 1} 4\gamma^2.$$

3. **Pulse-profile tilt and OAM–linear-momentum non-collinearity:**
   Because Lorentz boosts tilt constant-phase planes differently from constant-intensity envelopes at oblique incidence, the reflected pulse envelope is sheared relative to the reflected wavefront by angle $\varphi$, satisfying
   $$\frac{\sin\varphi}{\sin(\varphi + \theta_{\mathrm{in}} + \theta_{\mathrm{re}})} = \frac{\beta\cos\theta_{\mathrm{in}}}{\cos\theta_{\mathrm{re}}},$$
   and the reflected OAM vector $\mathbf{J}_{\mathrm{re}}$ becomes non-collinear with the reflected linear momentum $\mathbf{P}_{\mathrm{re}}$ by tilt angle $\Theta$ ([`compute_extended_oam_summary`](../src/electrodynamics/analysis/angular_momentum.py)).

4. **Nonlinear ponderomotive Doppler shift:**
   In intense laser fields ($a_{\mathrm{rms}} \gtrsim 1$, where $a_{\mathrm{rms}}^2 = \langle|\mathbf{a}_\perp|^2\rangle_{\mathrm{cycle}}$ equals $a_0^2$ on axis for $\mathrm{LG}_{0,0}$ and $a_0^2/2$ for `PlaneWave` / `GaussianBeam` under unit-norm polarization) scattering off electrons initially moving with $\gamma$, longitudinal ponderomotive deceleration shifts the scattered frequency by ([`compute_doppler_shift_factor`](../src/electrodynamics/dynamics/radiation.py)):
   $$D_{\mathrm{NL}}(\gamma, \theta_{\mathrm{in}}, a_{\mathrm{rms}}) = \frac{D_0(\gamma, \theta_{\mathrm{in}})}{1 + a_{\mathrm{rms}}^2\,\dfrac{1 + \cos(\theta_{\mathrm{in}} + \theta_{\mathrm{re}})}{2\gamma^2(1 + \beta\cos\theta_{\mathrm{in}})(1 - \beta\cos\theta_{\mathrm{re}})}},$$
   which reduces at head-on incidence ($\theta_{\mathrm{in}} = 0$) to
   $$D_{\mathrm{NL}}(\gamma, a_{\mathrm{rms}}) = \frac{(\gamma + \sqrt{\gamma^2 - 1})^2}{1 + a_{\mathrm{rms}}^2} = \frac{\gamma + \sqrt{\gamma^2 - 1}}{\gamma - \sqrt{\gamma^2 - 1} + \dfrac{a_{\mathrm{rms}}^2}{\gamma + \sqrt{\gamma^2 - 1}}},$$
   yielding $(1+\beta)/(1-\beta)$ as $a_{\mathrm{rms}} \to 0$ and $1/(1 + a_{\mathrm{rms}}^2)$ for an electron initially at rest ($\gamma = 1$).

---

## 5. Coherent Liénard–Wiechert Scattered Radiation

### 5.1 Frequency-Domain Fourier Derivation

At an observer point $\mathbf{x}$ located at displacement $\mathbf{R}_j(t) = \mathbf{x} - \mathbf{r}_j(t)$ from electron $j$ with unit view vector $\mathbf{n}_j(t) = \mathbf{R}_j(t) / |\mathbf{R}_j(t)|$, the far-field ($O(1/|\mathbf{R}_j|)$) time-domain Liénard–Wiechert radiation electric field in Gaussian units is (Jackson, Eq. 14.14):

$$\mathbf{E}_{\mathrm{rad}, j}(\mathbf{x}, t_{\mathrm{obs}}) = \frac{q_j}{c}\left[\frac{\mathbf{n}_j \times \left((\mathbf{n}_j - \boldsymbol{\beta}_j) \times \dot{\boldsymbol{\beta}}_j\right)}{(1 - \mathbf{n}_j\cdot\boldsymbol{\beta}_j)^3 |\mathbf{R}_j|}\right]_{t_{\mathrm{ret}}}, \qquad t_{\mathrm{obs}} = t + \frac{|\mathbf{R}_j(t)|}{c}.$$

Using the identity $\frac{d}{dt}\!\left[\frac{\mathbf{n}_j \times (\mathbf{n}_j \times \boldsymbol{\beta}_j)}{1 - \mathbf{n}_j\cdot\boldsymbol{\beta}_j}\right] = \frac{\mathbf{n}_j \times ((\mathbf{n}_j - \boldsymbol{\beta}_j) \times \dot{\boldsymbol{\beta}}_j)}{(1 - \mathbf{n}_j\cdot\boldsymbol{\beta}_j)^2} + O(c/|\mathbf{R}_j|)$ and changing integration variable from observer time $dt_{\mathrm{obs}} = (1 - \mathbf{n}_j\cdot\boldsymbol{\beta}_j)\,dt$ to retarded emission time $t$, the one-sided positive-frequency Fourier transform ($\frac{1}{2\pi}$ normalization) is

$$\tilde{\mathbf{E}}_j(\mathbf{x}, \omega) \equiv \frac{1}{2\pi}\int_{-\infty}^{\infty} \mathbf{E}_{\mathrm{Gauss}, j}(\mathbf{x}, t_{\mathrm{obs}})\, e^{+i\omega t_{\mathrm{obs}}}\,dt_{\mathrm{obs}} \approx \frac{|q|}{2\pi c} \int_{-\infty}^{\infty} \frac{1}{|\mathbf{R}_j(t)|} \frac{d}{dt}\!\left[\frac{\mathbf{n}_j \times (\mathbf{n}_j \times \boldsymbol{\beta}_j)}{1 - \mathbf{n}_j\cdot\boldsymbol{\beta}_j}\right] e^{i\omega (t + |\mathbf{R}_j(t)|/c)}\,dt.$$

Integrating by parts removes the acceleration derivative $\dot{\boldsymbol{\beta}}_j$ and cancels the Doppler denominator $(1 - \mathbf{n}_j\cdot\boldsymbol{\beta}_j)$ via $\frac{d}{dt}e^{i\omega(t + |\mathbf{R}_j(t)|/c)} = i\omega(1 - \mathbf{n}_j\cdot\boldsymbol{\beta}_j)e^{i\omega(t + |\mathbf{R}_j(t)|/c)}$, yielding the acceleration-free spectral kernel implemented in [`compute_scattered_electric_and_magnetic_fields`](../src/electrodynamics/dynamics/radiation.py) (with $|q| = 1$ in atomic units):

$$\tilde{\mathbf{E}}_j(\mathbf{x}, \omega) = -\frac{i\omega}{2\pi c} \int \frac{\mathbf{n}_j \times \left(\mathbf{n}_j \times \tilde{\boldsymbol{\beta}}_j\right)}{|\mathbf{R}_j|} e^{i\omega (t + |\mathbf{R}_j|/c)}\, ds,$$

$$\tilde{\mathbf{B}}_{\mathrm{Gauss}, j}(\mathbf{x}, \omega) = \mathbf{n}_j \times \tilde{\mathbf{E}}_j(\mathbf{x}, \omega) = +\frac{i\omega}{2\pi c} \int \frac{\mathbf{n}_j \times \tilde{\boldsymbol{\beta}}_j}{|\mathbf{R}_j|} e^{i\omega (t + |\mathbf{R}_j|/c)}\, ds,$$

where the integration parameter $s$ and velocity vector $\tilde{\boldsymbol{\beta}}_j$ depend on the integrator mode:

- **Laboratory-time integration** (`is_lab_time=True`): $ds = dt$, $\tilde{\boldsymbol{\beta}}_j = \boldsymbol{\beta}_j = \mathbf{u}_j / (u_j^0)$.
- **Proper-time integration** (`is_lab_time=False`): $ds = d\tau$, $dt = \gamma_j\,d\tau$, so $\gamma_j$ is absorbed into $\tilde{\boldsymbol{\beta}}_j = \gamma_j\boldsymbol{\beta}_j = \mathbf{u}_j / (m_e c)$.

Optional $O(1/|\mathbf{R}_j|^2)$ near-field terms can be enabled via `include_second_order_terms=True`.

### 5.2 Coherent vs. Incoherent Superposition

Summing the complex field phasors over all $N_e$ particles yields the **coherently scattered field**, whereas summing squared moduli gives the **incoherent intensity**:

$$\tilde{\mathbf{E}}_{\mathrm{coh}}(\mathbf{x}, \omega) = \sum_{j=1}^{N_e} \tilde{\mathbf{E}}_j(\mathbf{x}, \omega), \qquad \tilde{\mathbf{B}}_{\mathrm{coh}}(\mathbf{x}, \omega) = \sum_{j=1}^{N_e} \tilde{\mathbf{B}}_{\mathrm{Gauss}, j}(\mathbf{x}, \omega),$$

$$I_{\mathrm{coh}}(\mathbf{x}, \omega) = |\tilde{\mathbf{E}}_{\mathrm{coh}}(\mathbf{x}, \omega)|^2 \propto N_e^2, \qquad I_{\mathrm{incoh}}(\mathbf{x}, \omega) = \sum_{j=1}^{N_e} |\tilde{\mathbf{E}}_j(\mathbf{x}, \omega)|^2 \propto N_e.$$

### 5.3 Numerical Phase Stability, Drift Subtraction & Multi-Frequency Contraction

Three numerical formulations ensure accuracy at extreme far-field distances and high Doppler frequencies:

1. **Cancellation-free retarded phase (why `float64` is mandatory):** At $R_{\mathrm{det}} \sim 10^4\text{–}10^7\,\lambda_0$, evaluating $|\mathbf{x} - \mathbf{r}_j| - |\mathbf{x}|$ directly suffers catastrophic cancellation. Instead, [`dynamics/radiation.py`](../src/electrodynamics/dynamics/radiation.py) computes
   $$|\mathbf{x} - \mathbf{r}_j| = |\mathbf{x}| + \delta r_j, \qquad \delta r_j = \frac{-2(\mathbf{x}\cdot\mathbf{r}_j) + |\mathbf{r}_j|^2}{|\mathbf{x} - \mathbf{r}_j| + |\mathbf{x}|},$$
   and evaluates $\exp\!\left(i\omega(t + \delta r_j / c)\right)\exp\!\left(i\omega|\mathbf{x}|/c\right)$ separately in IEEE 754 `float64`/`complex128`.

2. **Unaccelerated drift subtraction:** When particles enter or exit the finite simulation time window $[t_{\mathrm{start}}, t_{\mathrm{end}}]$ with nonzero initial drift velocity $\boldsymbol{\beta}_0 = \mathbf{u}_{\mathrm{init}} / u_{\mathrm{init}}^0$, truncating the Fourier integral creates boundary terms $\propto \boldsymbol{\beta}_0$. Passing `initial_momentum` replaces $\boldsymbol{\beta}_j(t)$ by $\boldsymbol{\beta}_j(t) - \boldsymbol{\beta}_{0,j}$ (or $\gamma_j(\boldsymbol{\beta}_j - \boldsymbol{\beta}_{0,j})$ in proper time). Since $\int \frac{d}{dt}\!\left[\frac{\mathbf{n}_j \times (\mathbf{n}_j \times \boldsymbol{\beta}_0)}{1-\mathbf{n}_j\cdot\boldsymbol{\beta}_0}\right]e^{i\omega t_{\mathrm{obs}}}dt \equiv 0$ for uniform straight-line motion, a coasting relativistic charge radiates identically zero spurious field.

3. **Fused multi-frequency contraction ([`compute_coherent_detector_fields_multifreq`](../src/electrodynamics/dynamics/radiation.py)):** For $N_\omega$ frequency quadrature points $\{\omega_m\}$, all frequency-independent geometric terms ($\mathbf{n}_j$, $\delta r_j$, $\mathbf{n}_j\times\tilde{\boldsymbol{\beta}}_j$, $\mathbf{n}_j\times(\mathbf{n}_j\times\tilde{\boldsymbol{\beta}}_j)$, $|\mathbf{R}_j|$) are evaluated once per `(particle, pixel)` pair and contracted across all $N_e$ particles via real matrix multiplication against $\exp\!\left(i\omega_m(t + \delta r_j / c)\right)$, avoiding $(N_e \times N_{\mathrm{pix}} \times N_\omega)$ memory allocation and factoring out $\exp(i\omega_m|\mathbf{x}|/c)$ outside the particle sum.

---

## 6. Detector Geometry, Local Frame & Quadrature

### 6.1 Reflected Detector Frame

For a detector centered at $R_{\mathrm{det}}\,\hat{\mathbf{k}}_{\mathrm{re}}$ with $\hat{\mathbf{k}}_{\mathrm{re}} = (\sin\theta_{\mathrm{re}},\, 0,\, -\cos\theta_{\mathrm{re}})$ ([`detectors/`](../src/electrodynamics/detectors/__init__.py)), the local orthonormal detector basis is

$$\hat{\mathbf{e}}_{x'} = (\cos\theta_{\mathrm{re}},\, 0,\, \sin\theta_{\mathrm{re}}), \qquad \hat{\mathbf{e}}_{y'} = (0,\, 1,\, 0), \qquad \hat{\mathbf{e}}_{z'} = (-\sin\theta_{\mathrm{re}},\, 0,\, \cos\theta_{\mathrm{re}}) = -\hat{\mathbf{k}}_{\mathrm{re}}.$$

Pixels lie on $(x', y', -R_{\mathrm{det}})$ in local coordinates, with outward surface normal $\hat{\mathbf{n}}_{\mathrm{local}} = (0, 0, -1)$ (backward/reflected) or $(0, 0, +1)$ (forward), corresponding to $\hat{\mathbf{n}}_{\mathrm{lab}} = \pm\hat{\mathbf{k}}_{\mathrm{re}}$. [`project_fields_to_detector_frame`](../src/electrodynamics/detectors/grid.py) rotates laboratory vectors $(\tilde{\mathbf{E}}, \tilde{\mathbf{B}}_{\mathrm{Gauss}})$ into the local triad by a proper orthogonal transformation ($\det R = +1$), preserving dot and cross products identically.

### 6.2 Rectangular & Circular Disk Quadrature

Any area integral over the detector surface $\mathcal{D}$ is discretized with explicit quadrature weights $w_{A,ij} \equiv dA_{ij}$:

- **Rectangular detector (`DetectorParameters`)**: $N_x \times N_y$ uniform grid over $[-W/2, W/2] \times [-H/2, H/2]$ with composite 2D trapezoidal weights $w_{A,ij} = w_{x,i} w_{y,j}$.
- **Circular/disk detector (`DiskDetectorParameters`)**: centered polar grid $(r_i, \phi_j)$ with uniform periodic azimuthal nodes $\phi_j = 2\pi j / N_\phi$ ($w_\phi = 2\pi / N_\phi$, avoiding the $r=0$ coordinate singularity) and radial Jacobian weights $w_{r,i} \approx r_i\,dr_i$ ($dA_{i,j} = w_{r,i} w_\phi$):
  - **`gauss-legendre`** (default): maps Legendre nodes $\xi_i \in (-1, 1)$ to $r_i = \frac{R}{2}(\xi_i + 1)$ with $w_{r,i} = \frac{R}{2} r_i w_i^{\mathrm{GL}}$, integrating smooth radial modes to machine precision.
  - **`uniform`**: midpoint rings $r_i = (i + \tfrac{1}{2})\Delta r$, $w_{r,i} = r_i \Delta r$.
  - **`equal-area`**: $r_i = R\sqrt{(i + \tfrac{1}{2})/N_r}$, constant $w_{r,i} = R^2 / (2 N_r)$, giving uniform pixel area $dA_{ij} = \pi R^2 / (N_r N_\phi)$.

---

## 7. Radiated Orbital Angular Momentum (OAM) Diagnostics

### 7.1 Spectral OAM Density & Fourier Sign Convention

In the paraxial radiation zone, the laboratory-frame $z$-component (or local detector-normal component) of electromagnetic orbital angular momentum per unit frequency and unit detector area is ([`analysis/angular_momentum.py`](../src/electrodynamics/analysis/angular_momentum.py)):

$$\frac{d^2 L_z}{d\omega\, dA}(\mathbf{x}, \omega) = \frac{c}{\omega} \sum_{i \in \{x,y,z\}} \mathrm{Re}\!\left[\frac{1}{i}\,\tilde{E}_i^*\left(x\frac{\partial}{\partial y} - y\frac{\partial}{\partial x}\right)\tilde{E}_i\right] = \frac{c}{\omega}\sum_{i \in \{x,y,z\}} \mathrm{Re}\!\left[\frac{1}{i}\,\tilde{E}_i^* \frac{\partial \tilde{E}_i}{\partial \phi}\right].$$

Because the forward Fourier transform uses $e^{+i\omega t}$, a vortex wave whose physical time-domain carrier is $\cos(\omega t - \ell\phi)$ carries **positive-frequency** spatial phase $\tilde{\mathbf{E}}(\omega) \propto e^{+i\ell\phi}$ at $\omega > 0$. Applying $\frac{1}{i}\partial_\phi e^{+i\ell\phi} = +\ell\,e^{+i\ell\phi}$ yields

$$\frac{d^2 L_z}{d\omega\, dA} = +\frac{\ell}{\omega}\, c|\tilde{\mathbf{E}}|^2 = +\frac{\ell}{\omega}\,\frac{d^2 U}{d\omega\, dA},$$

confirming that $+\ell$ in the incident wave produces $+\ell\hbar$ of lab-frame $L_z$ per scattered photon.

### 7.2 Cartesian Dispersion Removal & Polar Spectral FFT Differentiation

1. **Cartesian grids:** Far-field radiation carries a rapid spherical wavefront phase $\exp\!\left(i\frac{\omega}{c}|\mathbf{r}_{\mathrm{det}}|\right)$ that oscillates across grid cells and induces severe $\sin(4\phi)$ finite-difference aliasing in $\partial_x, \partial_y$. Because the angular momentum operator commutes identically with any radially symmetric function, $(x\partial_y - y\partial_x)|\mathbf{r}_{\mathrm{det}}| \equiv 0$, [`analysis/angular_momentum.py`](../src/electrodynamics/analysis/angular_momentum.py) multiplies out $\exp\!\left[-i\frac{\omega}{c}(|\mathbf{r}_{\mathrm{det}}| - r_{\mathrm{center}})\right]$ before taking finite differences, eliminating curvature aliasing exactly.
2. **Polar disk grids:** On a centered disk grid $(r_i, \phi_j)$, $|\mathbf{r}_{\mathrm{det}}| = \sqrt{r_i^2 + R_{\mathrm{det}}^2}$ is strictly independent of $\phi$, and [`compute_angular_momentum_derivative_polar`](../src/electrodynamics/analysis/angular_momentum.py) evaluates $\partial_\phi \tilde{\mathbf{E}}$ via 1D Fast Fourier Transform along $\phi$ ($\partial_\phi \leftrightarrow i m$, zeroing the ambiguous Nyquist mode for even $N_\phi$), achieving spectral azimuthal accuracy with zero boundary or curvature errors.

### 7.3 Area Integration & Dimensionless OAM per Photon

Integrating over detector area with quadrature weights $w_{A,ij}$ gives $\frac{dL_z}{d\omega} = \sum_{i,j} w_{A,ij}\,\mathrm{Re}\!\left[\frac{d^2 L_z}{d\omega\,dA}\right]$ and $\frac{dU}{d\omega}\big|_{\mathrm{FF}} = \sum_{i,j} w_{A,ij}\,c|\tilde{\mathbf{E}}_{ij}|^2$. The dimensionless **OAM per photon** is ([`compute_oam_per_photon`](../src/electrodynamics/analysis/angular_momentum.py)):

$$\langle \ell \rangle = s_{\mathrm{prop}}\,\omega\,\frac{dL_z / d\omega}{dU / d\omega}, \qquad s_{\mathrm{prop}} = \begin{cases} +1 & \text{laboratory-frame } L_z, \\ -1 & \text{beam-axis helicity for propagation along } -\hat{\mathbf{z}}. \end{cases}$$

For a reflected beam propagating along $-\hat{\mathbf{z}}$ carrying lab-frame angular momentum $L_z = +\ell\hbar$ per photon, its helicity along its own propagation direction $-\hat{\mathbf{z}}$ is $-\ell\hbar$.

---

## 8. Total Energy Accounting, Conservation & Scaling Laws

All energy diagnostics live in [`src/electrodynamics/analysis/energy.py`](../src/electrodynamics/analysis/energy.py).

### 8.1 Parseval Spectral Energy Flux & Multi-Frequency Detector Energy

In Gaussian units, the instantaneous electromagnetic Poynting vector is $\mathbf{S}(t) = \frac{c}{4\pi}\,\mathbf{E}_{\mathrm{Gauss}}(t) \times \mathbf{B}_{\mathrm{Gauss}}(t)$. Since physical fields are real, $\tilde{\mathbf{E}}(-\omega) = \tilde{\mathbf{E}}(\omega)^*$ and $\tilde{\mathbf{B}}_{\mathrm{Gauss}}(-\omega) = \tilde{\mathbf{B}}_{\mathrm{Gauss}}(\omega)^*$. Applying Parseval's theorem with the $\frac{1}{2\pi}$ Fourier convention ($\mathbf{E}(t) = \int_{-\infty}^\infty \tilde{\mathbf{E}}(\omega) e^{-i\omega t}d\omega$) yields

$$\int_{-\infty}^{\infty} \mathbf{S}(t)\,dt = \frac{c}{4\pi} \cdot 2\pi \int_{-\infty}^{\infty} \tilde{\mathbf{E}}(\omega) \times \tilde{\mathbf{B}}_{\mathrm{Gauss}}(\omega)^*\,d\omega = c \int_0^\infty \mathrm{Re}\!\left[\tilde{\mathbf{E}}(\mathbf{x}, \omega) \times \tilde{\mathbf{B}}_{\mathrm{Gauss}}(\mathbf{x}, \omega)^*\right]\,d\omega.$$

Projecting onto the detector's outward unit normal $\hat{\mathbf{n}}_{\mathrm{det}}$ gives the **spectral energy flux density** ([`compute_spectral_energy_flux`](../src/electrodynamics/analysis/energy.py)):

$$\frac{d^2 U_{\mathrm{det}}}{d\omega\, dA}(\mathbf{x}, \omega) = c\,\mathrm{Re}\!\left[\tilde{\mathbf{E}}(\mathbf{x}, \omega) \times \tilde{\mathbf{B}}_{\mathrm{Gauss}}(\mathbf{x}, \omega)^*\right] \cdot \hat{\mathbf{n}}_{\mathrm{det}} \;\approx\; c\,|\tilde{\mathbf{E}}(\mathbf{x}, \omega)|^2 \left(\hat{\mathbf{r}}\cdot\hat{\mathbf{n}}_{\mathrm{det}}\right) \quad (\text{far field}).$$

Here $\hat{\mathbf{r}} = \mathbf{x} / |\mathbf{x}|$, and the ratio between the exact Poynting expression and the far-field approximation (`relative_far_field_mismatch`) verifies whether $\tilde{\mathbf{B}}_{\mathrm{Gauss}} = \hat{\mathbf{r}} \times \tilde{\mathbf{E}}$ holds across the detector. Note that on any flat detector at distance $R_{\mathrm{det}}$, the geometric factor $\frac{\hat{\mathbf{r}}\cdot\hat{\mathbf{n}}_{\mathrm{det}}}{|\mathbf{x}|^2} dA = d\Omega$ equals the differential solid angle identically.

Integrating over a Gauss–Legendre frequency quadrature grid $\{(\omega_m, w_{\omega, m})\}_{m=1}^{N_\omega}$ spanning $[\omega_c(1 - f_{\mathrm{bw}}/2),\; \omega_c(1 + f_{\mathrm{bw}}/2)]$ ([`build_frequency_quadrature`](../src/electrodynamics/analysis/energy.py)) and detector area weights $w_{A,k}$ gives the **total received radiation energy**, per-pixel fluence, and frequency spectrum ([`compute_detector_total_energy`](../src/electrodynamics/analysis/energy.py)):

$$U_{\mathrm{det}} = \sum_{k=1}^{N_{\mathrm{pix}}} \sum_{m=1}^{N_\omega} w_{A,k}\, w_{\omega,m}\,\frac{d^2 U_{\mathrm{det}}}{d\omega\, dA}(\mathbf{x}_k, \omega_m), \qquad \frac{dU}{dA}(\mathbf{x}_k) = \sum_{m=1}^{N_\omega} w_{\omega,m}\,\frac{d^2 U_{\mathrm{det}}}{d\omega\,dA}, \qquad \frac{dU}{d\omega}(\omega_m) = \sum_{k=1}^{N_{\mathrm{pix}}} w_{A,k}\,\frac{d^2 U_{\mathrm{det}}}{d\omega\,dA}.$$

### 8.2 Fast Factorized Spectral-Bandwidth Estimate

When multi-frequency spatial integration is skipped or cross-checked, [`compute_factorized_detector_energy`](../src/electrodynamics/analysis/energy.py) combines the single-frequency spatial energy integral at $\omega_{\mathrm{ref}}$ with the **effective spectral bandwidth** $\Delta\omega_{\mathrm{eff}}$ obtained at a representative spectrum observer point $\mathbf{x}_{\mathrm{spec}}$ (placed on the beam intensity ring $r = w_1\sqrt{|\ell|/2}$ for $\ell \neq 0$):

$$\Delta\omega_{\mathrm{eff}} = \frac{\int |\tilde{\mathbf{E}}(\mathbf{x}_{\mathrm{spec}}, \omega)|^2\,d\omega}{|\tilde{\mathbf{E}}(\mathbf{x}_{\mathrm{spec}}, \omega_{\mathrm{ref}})|^2}, \qquad U_{\mathrm{det, fact}} = \left.\frac{dU_{\mathrm{det}}}{d\omega}\right|_{\omega_{\mathrm{ref}}} \cdot \Delta\omega_{\mathrm{eff}}.$$

The ratio $U_{\mathrm{det, fact}} / U_{\mathrm{det}}$ serves as an immediate diagnostic: values near $1$ confirm clean separable spatio-spectral reflection, whereas deviations flag strong angular Doppler chirp $\omega(\theta)$, harmonic sidebands, or an under-resolved frequency quadrature window (e.g., if $N_\omega$ is too coarse for a long flat-top pulse whose fractional width $\Delta\omega_{\mathrm{eff}}/\omega_1 \ll f_{\mathrm{bw}}$).

### 8.3 Incident Laser Pulse Energy & Finite-Aperture Interception

Using $\mathbf{B}_{\mathrm{Gauss}} = c\,\mathbf{B}_{\mathrm{beam}}$ and $\langle|\mathbf{E}_\perp(\mathbf{x}, t)|^2\rangle_{\mathrm{cycle}} = \frac{1}{2}|u(x,y,z)|^2 g(\phi)^2$, the cycle-averaged incident Poynting flux integrates over time to the fluence $F(\mathbf{x}_\perp) = \frac{c}{8\pi}|u(x,y)|^2 \mathcal{T}_g$. Accounting for each beam class's transverse norm (Section 2.2), the exact **total incident pulse energy** is ([`compute_incident_beam_energy`](../src/electrodynamics/analysis/energy.py)):

$$U_{\mathrm{inc}} = \begin{cases}
\dfrac{c}{8}\, w_0^2\, E_0^2\, \mathcal{T}_g & \text{Laguerre–Gauss } \mathrm{LG}_{p,\ell}, \\[8pt]
\dfrac{c}{16}\, w_0^2\, E_0^2\, \mathcal{T}_g & \text{Gaussian beam}, \\[8pt]
F_{\mathrm{inc}}\, \pi R_{\mathrm{ap}}^2 \cos\theta_{\mathrm{in}} & \text{Plane wave over disk of radius } R_{\mathrm{ap}}, \quad F_{\mathrm{inc}} = \dfrac{c}{8\pi} E_0^2 \mathcal{T}_g.
\end{cases}$$

For an unbounded Gaussian or LG beam, $U_{\mathrm{inc}}$ is strictly invariant under oblique incidence $\theta_{\mathrm{in}}$ and axial plane $z_{\mathrm{plane}}$ because $\nabla\cdot\mathbf{S} + \partial_t u = 0$ (the $\cos\theta_{\mathrm{in}}$ flux projection cancels the $1/\cos\theta_{\mathrm{in}}$ oblique footprint Jacobian).

For a finite electron target disk of radius $R_{\mathrm{ap}}$ at $z = z_{\mathrm{plane}}$, the **interception fraction** $\eta_{\mathrm{intercept}} \in [0, 1]$ ([`compute_incident_beam_interception_fraction`](../src/electrodynamics/analysis/energy.py)) is:

- At normal incidence ($\theta_{\mathrm{in}} = 0$), with $\xi_{\max} = 2 R_{\mathrm{ap}}^2 / w(z_{\mathrm{plane}})^2$:
  $$\eta_{\mathrm{intercept}}^{\mathrm{LG}} = \frac{p!}{(p+|\ell|)!}\int_0^{\xi_{\max}} \xi^{|\ell|} e^{-\xi} \left[L_p^{|\ell|}(\xi)\right]^2 d\xi, \qquad \eta_{\mathrm{intercept}}^{\mathrm{Gauss}} = 1 - e^{-\xi_{\max}}.$$
- At oblique incidence ($\theta_{\mathrm{in}} \neq 0$), $\eta_{\mathrm{intercept}}$ integrates $\cos\theta_{\mathrm{in}}\,|u(x_b, y_b, z_b)|^2$ over the target disk $x^2 + y^2 \le R_{\mathrm{ap}}^2$.

All analytical formulas are verified to $< 5\times 10^{-4}$ against direct 3D numerical integration ([`compute_incident_beam_energy_numerical`](../src/electrodynamics/analysis/energy.py)) of the Gaussian Poynting $z$-flux $S_z = \frac{c^2}{4\pi}(E_x B_{\mathrm{beam}, y} - E_y B_{\mathrm{beam}, x})$.

### 8.4 Relativistic Larmor Incoherent Emission & Single-Electron Thomson Benchmark

The instantaneous total power radiated into all $4\pi$ steradians by a single accelerating charge $q$ is given by the Lorentz-invariant relativistic Liénard–Larmor formula ([`compute_larmor_power_from_derivatives`](../src/electrodynamics/dynamics/radiation.py)):

$$P_{\mathrm{Larmor}} = \frac{dU_{\mathrm{Larmor}}}{dt} = -\frac{2 q^2}{3 m_e^2 c^3} \frac{du_\mu}{d\tau}\frac{du^\mu}{d\tau} = \frac{2 q^2}{3 m_e^2 c^3}\left(\left|\frac{d\mathbf{u}}{d\tau}\right|^2 - \left(\frac{du^0}{d\tau}\right)^2\right) = \frac{2 q^2}{3 m_e^2 c^3}\gamma^2\left(\left|\frac{d\mathbf{u}}{dt}\right|^2 - \left(\frac{du^0}{dt}\right)^2\right).$$

Summing the step integral $U_{\mathrm{Larmor}} = \sum_{j=1}^{N_e} \int P_{\mathrm{Larmor}, j}(t)\,dt$ (with $dt = \gamma_j\,d\tau$ in proper-time mode, [`compute_larmor_radiated_energy_step_source`](../src/electrodynamics/dynamics/radiation.py)) provides two rigorous benchmarks:

1. **Single-electron ($N_e = 1$) Thomson conservation:** In a weak ($a_0 \ll 1$) linearly polarized plane wave of fluence $F_{\mathrm{inc}}$, the total Larmor energy matches the analytical Thomson scattering formula with classical electron radius $r_e = q^2 / (m_e c^2)$ and cross-section $\sigma_T = \frac{8\pi}{3}r_e^2$:
   $$U_{\mathrm{Thomson}}(\gamma = 1) = \sigma_T F_{\mathrm{inc}}, \qquad U_{\mathrm{Thomson}}(\gamma, \text{head-on}) = \gamma^2 (1 + \beta)\, \sigma_T F_{\mathrm{inc}}.$$
   Over a backward circular detector subtending half-angle $\theta_{\max} = \arctan(R_{\mathrm{det, disk}} / R_{\mathrm{det}})$, the captured dipole energy fraction is exact:
   $$f_{\mathrm{dipole}}(\theta_{\max}) = \frac{1}{2} - \frac{3}{8}\cos\theta_{\max} - \frac{1}{8}\cos^3\theta_{\max},$$
   reaching $1$ over a full $4\pi$ spherical shell ($U_{\mathrm{det}, 4\pi} = U_{\mathrm{Larmor}}$).

2. **Global superradiant coherence gain:** Comparing coherent detector energy against $4\pi$-integrated incoherent emission defines
   $$G_{\mathrm{coh}} = \frac{U_{\mathrm{det}}}{U_{\mathrm{Larmor}}}.$$
   Since $U_{\mathrm{det}} \propto N_e^2$ whereas $U_{\mathrm{Larmor}} \propto N_e$, $G_{\mathrm{coh}}$ scales linearly with $N_e$. For a thin sheet of radius $R_{\mathrm{sheet}}$ and surface density $\sigma_e$, $G_{\mathrm{coh}} \sim \frac{3}{8}\frac{N_e \lambda_0^2}{\pi^2 R_{\mathrm{sheet}}^2}$, so sparse simulated macro-electron grids ($\sim$ few electrons per $\lambda_0^2$) can exhibit $G_{\mathrm{coh}} < 1$ even while peak on-axis intensity is enhanced $\sim N_e\times$ and physical bunch charges achieve $G_{\mathrm{coh}} \gg 10^3$.

### 8.5 Energy Transfer, Photon Partition & Cold Thin-Sheet Reflectivity

Given $U_{\mathrm{det}}$, $U_{\mathrm{inc}}$, and Doppler factor $D = \omega_1 / \omega_0$, [`analyze_energy_transfer`](../src/electrodynamics/analysis/energy.py) evaluates:

- **Laser-to-detector energy conversion fraction:** $\eta_{\mathrm{laser}} = \dfrac{U_{\mathrm{det}}}{U_{\mathrm{inc}}}$.
- **Photon-number reflectivity:**
  $$R_{\mathrm{photon}} = \frac{N_{\mathrm{phot, det}}}{N_{\mathrm{phot, inc}}} = \frac{U_{\mathrm{det}} / \omega_1}{U_{\mathrm{inc}} / \omega_0} = \frac{\eta_{\mathrm{laser}}}{D}.$$
- **Per-photon energy-source partition:** Because each reflected photon has energy $\hbar\omega_1 = D\hbar\omega_0$ originating from one incident photon ($\hbar\omega_0$) plus electron kinetic work, the exact energy shares per reflected photon are
  $$f_{\mathrm{laser}} = \frac{1}{D}, \qquad f_{\mathrm{electrons}} = \frac{D - 1}{D}.$$
  At $D = 3$ ($\beta = 0.5$ head-on), $33.3\%$ comes from the laser and $66.7\%$ from electron kinetic energy; at $D \gg 1$ (X-ray regime), nearly $100\%$ of the radiated energy is extracted from the relativistic electron beam.

For a cold uniform electron sheet of surface density $\sigma_e = N_e / (\pi R_{\mathrm{sheet}}^2)$, the analytical relativistic flying-mirror coupling parameter and reflectivities are (Bulanov et al. 2003, 2013; [`compute_thin_sheet_reflectivity`](../src/electrodynamics/analysis/energy.py)):

$$\alpha = \frac{2\pi q^2 \sigma_e}{m_e c \gamma (1 + \beta\cos\theta_{\mathrm{in}})\,\omega_0}, \qquad R_{\mathrm{weak}} = \alpha^2, \qquad R_{\mathrm{sat}} = \frac{\alpha^2}{1 + \alpha^2}, \qquad U_{\mathrm{theory}} = D\, R_{\mathrm{weak}}\, U_{\mathrm{inc}}.$$

When $R_{\mathrm{sheet}}$ intercepts the laser cross-section ($\eta_{\mathrm{intercept}} \approx 1$) and $a_0 \ll 1$, full 3D Liénard–Wiechert simulations reproduce $U_{\mathrm{theory}}$ with zero free parameters.

### 8.6 Coherent $N_e^2$ Physical Bunch Extrapolation & Validity Bounds

In macro-particle test simulations with $N_{\mathrm{sim}}$ electrons, coherent radiation scales quadratically while single-particle quantities scale linearly with physical bunch electron count $N_{\mathrm{real}} = Q_{\mathrm{bunch}} / |e|$. Defining $S_N = N_{\mathrm{real}} / N_{\mathrm{sim}}$:

$$U_{\mathrm{det, phys}} = S_N^2\, U_{\mathrm{det}}, \qquad U_{\mathrm{Larmor, phys}} = S_N\, U_{\mathrm{Larmor}}, \qquad K_{e,\mathrm{phys}} = S_N\, K_{e,\mathrm{init}}, \qquad R_{\mathrm{photon, phys}} = S_N^2\, R_{\mathrm{photon}}.$$

Because the test-particle model neglects self-fields and radiation reaction, [`analyze_energy_transfer`](../src/electrodynamics/analysis/energy.py) reports two saturation thresholds (parameterized by threshold $\epsilon_{\mathrm{sat}}$, default $0.1 = 10\%$):

1. **Optical-depth / collective self-field limit** ($R_{\mathrm{photon, phys}} = \epsilon_{\mathrm{sat}}$):
   $$N_{\mathrm{sat, refl}} = N_{\mathrm{sim}}\sqrt{\frac{\epsilon_{\mathrm{sat}}}{R_{\mathrm{photon}}}}.$$
   Above $N_{\mathrm{sat, refl}}$, reflected self-fields screen the laser inside the sheet ($R \to \alpha^2/(1+\alpha^2)$).

2. **Radiative kinetic-depletion limit** ($U_{\mathrm{det, phys}} / K_{e,\mathrm{phys}} = \epsilon_{\mathrm{sat}}$):
   $$N_{\mathrm{sat, kin}} = N_{\mathrm{sim}}\,\frac{\epsilon_{\mathrm{sat}}\, K_{e,\mathrm{init}}}{U_{\mathrm{det}}}.$$
   Above $N_{\mathrm{sat, kin}}$, coherent radiation recoil significantly decelerates the mirror during interaction, requiring self-consistent radiation reaction (e.g., classical Landau–Lifshitz damping) and/or full particle-in-cell (PIC) self-fields.

---

## 9. Analytical Benchmarks & Quantitative Verification

Every core equation above is continuously verified against exact invariants in [`tests/`](../tests):

| Benchmark | Expected Analytical Value | Observed Verification | Test / Reference |
| --- | --- | --- | --- |
| 4-momentum mass shell | $u_0^2 - |\mathbf{u}|^2 = (m_e c)^2$ | $< 10^{-8}$ relative error across RK4 steppers | [`test_dynamics.py`](../tests/test_dynamics.py), [`test_targets.py`](../tests/test_targets.py) |
| Constant-velocity drift | $\tilde{\mathbf{E}} = \tilde{\mathbf{B}} = \mathbf{0}$ | $< 10^{-15}$ (lab & proper time, multifreq) | [`test_physics_benchmarks.py`](../tests/test_physics_benchmarks.py) |
| Hu et al. (2018) on-axis $E_z$ | $2\sqrt{2} E_0 / (k_0 w_0)$ for $\mathrm{LG}_{0,1}$ circular | $< 10^{-5}$ relative error | [`test_optics.py`](../tests/test_optics.py) |
| Chen et al. (2022) oblique mirror | $\theta_{\mathrm{re}} = 0.1782\,\mathrm{rad}$, $\lambda_1 = 0.2835\,\mu\mathrm{m}$, $\varphi = 0.4046\,\mathrm{rad}$ | $< 3\times 10^{-3}$ | [`test_physics_benchmarks.py`](../tests/test_physics_benchmarks.py) |
| Disk quadrature & polar OAM FFT | $\mathrm{OAM}/\mathrm{photon} = +\ell$ (lab), $-\ell$ (beam) | $< 10^{-5}$ on Gauss–Legendre disk ($p=1, \ell=-2$) | [`test_detectors.py`](../tests/test_detectors.py) |
| Incident pulse 3D Poynting vs. theory | All 3 beams $\times$ pulses + oblique interception | $< 5\times 10^{-4}$ relative error | [`test_physics_benchmarks.py`](../tests/test_physics_benchmarks.py) |
| $N_e = 1$ Thomson & $4\pi$ Larmor conservation | $U_{\mathrm{Larmor}} = \sigma_T F_{\mathrm{inc}}$, $U_{\mathrm{det},4\pi} = U_{\mathrm{Larmor}}$, partial disk $f_{\mathrm{dipole}}$ | $< 1\%$ across rest, lab-time, and $\gamma=2$ proper-time | [`test_physics_benchmarks.py`](../tests/test_physics_benchmarks.py) |
| Weak-sheet flying mirror ($a_0 = 0.01\text{–}0.1$) | $U_{\mathrm{det}} = D \alpha^2 U_{\mathrm{inc}}$ | Within $< 2\%$ at $N_e=1024, a_0=0.01$ | [`test_physics_benchmarks.py`](../tests/test_physics_benchmarks.py) |

---

## 10. References & Code Cross-Reference

### Key Literature

1. J. D. Jackson, *Classical Electrodynamics*, 3rd ed. (Wiley, 1998) — Ch. 14 (Liénard–Wiechert potentials, frequency-domain radiation integral, relativistic Larmor power).
2. L. Allen, M. W. Beijersbergen, R. J. C. Spreeuw, and J. P. Woerdman, "Orbital angular momentum of light and the transformation of Laguerre-Gaussian laser modes", *Phys. Rev. A* **45**, 8185 (1992).
3. S. V. Bulanov, T. Esirkepov, and T. Tajima, "Light intensification towards the Schwinger limit", *Phys. Rev. Lett.* **91**, 085001 (2003); S. V. Bulanov *et al.*, *Phys.-Usp.* **56**, 429 (2013) — Relativistic flying-mirror reflection and thin-sheet reflectivity.
4. L.-X. Hu, T.-P. Yu, Z.-M. Sheng, J. Vieira, D.-B. Zou, Y. Yin, P. McKenna, and F.-Q. Shao, "Attosecond electron bunches from a nanofiber driven by Laguerre-Gaussian laser pulses", *Sci. Rep.* **8**, 7282 (2018) — LG field normalization and exact on-axis longitudinal fields.
5. W. Chen, X. Zhang, D. Xu, X. Guo, B. Shen, "Reflection of vortex beam from relativistic flying mirror", *Sci. Rep.* **12**, 12524 (2022) — Relativistic reflection angles, Doppler shift, and pulse-front shear.

### Module Cross-Reference

| Topic | Source Module | Primary Entry Points |
| --- | --- | --- |
| Constants & SI units | [`constants.py`](../src/electrodynamics/constants.py) | `SPEED_OF_LIGHT`, `au_length_to_meters`, `au_energy_to_joules` |
| Incident beams & polarization | [`optics/beams.py`](../src/electrodynamics/optics/beams.py), [`optics/polarization.py`](../src/electrodynamics/optics/polarization.py), [`optics/fields.py`](../src/electrodynamics/optics/fields.py) | `LaguerreGaussBeam`, `GaussianBeam`, `LaserPulse` |
| Pulse envelopes | [`optics/pulses.py`](../src/electrodynamics/optics/pulses.py) | `CosineSquaredPulse`, `GaussianPulse`, `FlatTopGaussianPulse` |
| Trajectory integration | [`dynamics/integrators.py`](../src/electrodynamics/dynamics/integrators.py), [`dynamics/forces.py`](../src/electrodynamics/dynamics/forces.py) | `ProperTimeRK4`, `LabTimeRK4`, `LorentzForce` |
| Scattered fields & kinematics | [`dynamics/radiation.py`](../src/electrodynamics/dynamics/radiation.py) | `compute_relativistic_reflection_parameters`, `compute_coherent_detector_fields_multifreq` |
| Detector grids & frames | [`detectors/geometries.py`](../src/electrodynamics/detectors/geometries.py), [`detectors/grid.py`](../src/electrodynamics/detectors/grid.py), [`detectors/placement.py`](../src/electrodynamics/detectors/placement.py) | `DiskDetector`, `RectDetector`, `AutoPlacement`, `project_fields_to_detector_frame` |
| OAM diagnostics | [`analysis/angular_momentum.py`](../src/electrodynamics/analysis/angular_momentum.py) | `compute_detector_oam_spectral_density`, `compute_oam_per_photon` |
| Total energy & scaling | [`analysis/energy.py`](../src/electrodynamics/analysis/energy.py), [`analysis/scaling.py`](../src/electrodynamics/analysis/scaling.py) | `compute_detector_total_energy`, `compute_incident_beam_energy`, `analyze_energy_transfer` |
