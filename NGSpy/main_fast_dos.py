import argparse
import json
import os
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
import logging
from logging import INFO, getLogger

import matplotlib.pyplot as plt
import ngsolve as ng
import numpy as np
import scipy.constants as const
from netgen.geom2d import SplineGeometry
from ngsolve.solvers import Newton
from scipy.interpolate import interp1d
from scipy.optimize import brentq

from fermi_dirac_integral import (
    F_half_aymerich_humet_ng as fermi_dirac_half,
    F_half_aymerich_humet_np as fermi_dirac_integral,
)

# NOTE:
# 1. Feenstra, R. M. Electrostatic potential for a hyperbolic probe tip near a semiconductor. J. Vac. Sci. Technol. B 21, 2080-2088 (2003).
# 2. Ikeda, M., Matsunami, H. & Tanaka, T. Site effect on the impurity levels in 4 H , 6 H , and 1 5 R SiC. Phys. Rev. B 22, 2842-2854 (1980).
#     4H-SiC doped with N donor level:
#     - Hexagonal site (H): 124 meV below Ec
#     - Cubic site (C): 66 meV below Ec
#     * ratio C/H = 1.88


logger = getLogger(__name__)


@dataclass
class PhysicalParameters:
    """Store physical parameters related to the simulation"""

    T: float = 300.0  # Temperature [K]
    Nd: float = 1e22  # Donor concentration [m^-3]
    Na: float = 0.0  # Acceptor concentration [m^-3]
    sigma_s: float = 1e15  # Surface charge density at SiC/SiO2 interface [m^-2]
    point_charge_enabled: bool = False  # Enable point charge
    point_charge_value: float = (
        -1.0
    )  # Point charge value in units of elementary charge (default: -1 for single electron)
    point_charge_z: float = (
        -10.0
    )  # Point charge z position [nm] (note: z=0 is SiO2/vacuum interface, z=-l_sio2 is SiC/SiO2 interface)
    point_charge_r: float = 0.0  # Point charge r position [nm]
    m_de: float = 0.42 * const.m_e
    m_dh: float = 1.0 * const.m_e
    Eg: float = 3.26  # Bandgap [eV]
    Ed_offset_hex: float = 0.124  # Donor level offset for hexagonal site [eV from Ec]
    Ed_offset_cub: float = 0.066  # Donor level offset for cubic site [eV from Ec]
    Ed_ratio_c_to_h: float = 1.88  # Ratio of cubic to hexagonal site
    Ea_offset: float = 0.2  # Acceptor level offset [eV from Ev]
    ni: float = 8.2e15  # Intrinsic carrier concentration [m^-3]
    eps_sic: float = 9.7
    eps_sio2: float = 3.9
    eps_vac: float = 1.0

    # Physical quantities derived from calculations
    n0: float = 0.0
    p0: float = 0.0
    Nc: float = 0.0
    Nv: float = 0.0
    Ec: float = 0.0
    Ev: float = 0.0
    Edh: float = 0.0  # Donor level (hex site)
    Edc: float = 0.0  # Donor level (cub site)
    Nd_h: float = 0.0  # Donor concentration at hexagonal sites [m^-3]
    Nd_c: float = 0.0  # Donor concentration at cubic sites [m^-3]
    kTeV: float = 0.0
    Ef: float = 0.0

    def __post_init__(self):
        """Initialize and compute physical constants"""
        self.kTeV = const.k * self.T / const.e
        # Distribute donor concentration based on site ratio
        total_ratio = 1.0 + self.Ed_ratio_c_to_h
        self.Nd_h = self.Nd * 1.0 / total_ratio
        self.Nd_c = self.Nd * self.Ed_ratio_c_to_h / total_ratio
        self.n0 = (self.Nd + np.sqrt(self.Nd**2 + 4 * self.ni**2)) / 2
        self.p0 = self.ni**2 / self.n0
        # Nc/Nv: 引数として与えられていれば（0.0 以外）そちらを使用、そうでなければ自動計算
        if self.Nc == 0.0:
            self.Nc = 2 * (2 * np.pi * self.m_de * const.k * self.T / (const.h**2)) ** 1.5
        if self.Nv == 0.0:
            self.Nv = 2 * (2 * np.pi * self.m_dh * const.k * self.T / (const.h**2)) ** 1.5
        self.Ev = 0
        self.Ec = self.Ev + self.Eg
        self.Edh = self.Ec - self.Ed_offset_hex
        self.Edc = self.Ec - self.Ed_offset_cub


@dataclass
class GeometricParameters:
    """Store geometric parameters related to the simulation"""

    L_c: float = 1e-9  # Characteristic length [1 nm]
    l_sio2: float = 5.0  # SiO2 layer thickness [nm]
    tip_radius: float = 45.0  # Tip curvature radius [nm]
    tip_height: float = 8.0  # Distance from tip to sample [nm]
    l_vac: float = 200.0  # Vacuum layer thickness [nm]
    region_radius: float = 500.0  # Calculation region radius [nm]
    n_tip_arc_points: int = 7  # Number of intermediate points in tip arc (odd)
    mesh_scale: float = 1.0  # Scaling factor for mesh size

    def __post_init__(self):
        assert self.n_tip_arc_points % 2 == 1, "n_tip_arc_points should be odd"
        assert (
            0.01 <= self.mesh_scale <= 10.0
        ), "mesh_scale should be between 0.01 and 10.0"


def load_carrier_interpolators(csv_path: str):
    """DOS CSV から n, p, Ndp の補間関数を作成

    Args:
        csv_path: CSV file path with columns: phi, n, p, Ndp, rho

    Returns:
        tuple of (n_interp, p_interp, Ndp_interp) interpolation functions
        These functions take phi [V] and return carrier density [cm^-3]
    """
    data = np.loadtxt(csv_path, delimiter=",", skiprows=8)
    phi = data[:, 0]
    n = data[:, 1]
    p = data[:, 2]
    Ndp = data[:, 3]

    n_interp = interp1d(phi, n, kind="linear", fill_value="extrapolate")
    p_interp = interp1d(phi, p, kind="linear", fill_value="extrapolate")
    Ndp_interp = interp1d(phi, Ndp, kind="linear", fill_value="extrapolate")

    return n_interp, p_interp, Ndp_interp


def create_piecewise_linear_cf(phi_breakpoints, values, phi_cf):
    """Create NGSolve CoefficientFunction for piecewise linear interpolation

    Args:
        phi_breakpoints: 1D array of phi values (must be sorted ascending)
        values: 1D array of function values at phi_breakpoints
        phi_cf: NGSolve CoefficientFunction for phi (e.g., u * V_c)

    Returns:
        NGSolve CoefficientFunction that evaluates the piecewise linear function
    """
    n_points = len(phi_breakpoints)
    if n_points < 2:
        raise ValueError("Need at least 2 breakpoints")

    # Start with linear extrapolation for phi > phi_max
    phi_nm1 = phi_breakpoints[-2]
    phi_n = phi_breakpoints[-1]
    v_nm1 = values[-2]
    v_n = values[-1]
    slope_last = (v_n - v_nm1) / (phi_n - phi_nm1)
    cf = v_n + slope_last * (phi_cf - phi_n)  # Linear extrapolation beyond last point

    # Build from the second-to-last interval backwards
    for i in range(n_points - 2, 0, -1):
        phi_left = phi_breakpoints[i - 1]
        phi_right = phi_breakpoints[i]
        v_left = values[i - 1]
        v_right = values[i]

        # Linear interpolation in this interval
        slope = (v_right - v_left) / (phi_right - phi_left)
        linear_val = v_left + slope * (phi_cf - phi_left)

        # IfPos(x, a, b) returns a if x > 0, else b
        # If phi_cf >= phi_right, use current cf (next interval), else use linear_val
        cf = ng.IfPos(phi_cf - phi_right, cf, linear_val)

    # Handle extrapolation for phi < phi_min
    phi_0 = phi_breakpoints[0]
    phi_1 = phi_breakpoints[1]
    v_0 = values[0]
    v_1 = values[1]
    slope_first = (v_1 - v_0) / (phi_1 - phi_0)
    extrap_left = v_0 + slope_first * (phi_cf - phi_0)  # Linear extrapolation below first point
    cf = ng.IfPos(phi_cf - phi_0, cf, extrap_left)

    return cf


def subsample_for_interpolation(phi, values, n_target=50):
    """Subsample data to reduce the number of breakpoints for IfPos chain

    Uses uniform spacing in phi to select breakpoints.
    """
    if len(phi) <= n_target:
        return phi, values

    indices = np.linspace(0, len(phi) - 1, n_target, dtype=int)
    return phi[indices], values[indices]


def update_rho_from_interpolators(
    u_gf, rho_gf, fes, msh, dos_interpolators, V_c, C0, assume_full_ionization, phys
):
    """Update charge density GridFunction using DOS interpolators

    Only updates DOFs in SiC region. DOFs outside SiC remain zero.

    Args:
        u_gf: Current potential GridFunction (dimensionless)
        rho_gf: Charge density GridFunction to update (dimensionless)
        fes: Finite element space
        msh: Mesh
        dos_interpolators: (n_interp, p_interp, Ndp_interp)
        V_c: Characteristic voltage [V]
        C0: Charge density coefficient
        assume_full_ionization: If True, use Nd instead of Ndp
        phys: Physical parameters

    Raises:
        ValueError: If phi values in SiC region are outside interpolation range
    """
    n_interp, p_interp, Ndp_interp = dos_interpolators

    # Get DOFs in SiC region only
    sic_dofs = fes.GetDofs(msh.Materials("sic"))
    sic_indices = np.where(sic_dofs)[0]

    # Get potential values at SiC DOFs
    u_vec = u_gf.vec.FV().NumPy()
    u_sic = u_vec[sic_indices]

    # Convert dimensionless u to phi [V]
    phi_V = u_sic * V_c

    # Check if phi is within interpolation range and clamp
    phi_min = n_interp.x.min()
    phi_max = n_interp.x.max()
    phi_V = np.clip(phi_V, phi_min, phi_max)

    # Evaluate n, p, Ndp using interpolation (cm^-3)
    n_cm3 = n_interp(phi_V)
    p_cm3 = p_interp(phi_V)

    if assume_full_ionization:
        Ndp_cm3 = np.full_like(phi_V, phys.Nd / 1e6)  # m^-3 -> cm^-3
    else:
        Ndp_cm3 = Ndp_interp(phi_V)

    # Convert to m^-3 and compute rho
    n_m3 = n_cm3 * 1e6
    p_m3 = p_cm3 * 1e6
    Ndp_m3 = Ndp_cm3 * 1e6

    # rho = p + Ndp - n (in m^-3), then multiply by C0 for dimensionless
    rho_sic = C0 * (p_m3 + Ndp_m3 - n_m3)

    # Initialize rho to zero everywhere, then set SiC values
    rho_gf.vec.FV().NumPy()[:] = 0.0
    rho_gf.vec.FV().NumPy()[sic_indices] = rho_sic


def setup_dos_picard_forms(fes, epsilon_r, phys, V_c, L_c, geom, msh):
    """Set up weak forms for DOS Picard iteration

    Returns:
        a_lin: BilinearForm (left-hand side, linear part)
        f_rho: LinearForm placeholder (will be updated with rho)
        rho_gf: GridFunction for charge density
        sigma_s_dimless: Surface charge density (dimensionless)
        C0: Charge density coefficient
    """
    w = fes.TrialFunction()
    v = fes.TestFunction()
    r = ng.x

    # Coefficients
    C0 = (const.e * L_c**2) / (const.epsilon_0 * V_c)
    lambda_ff = 1 / (geom.region_radius * 1e-9 / L_c)
    sigma_s_dimless = (phys.sigma_s * const.e * L_c) / (const.epsilon_0 * V_c)

    # Create GridFunction for charge density (defined on SiC region)
    rho_gf = ng.GridFunction(fes, name="rho_dimless")
    rho_gf.vec[:] = 0.0

    # Bilinear form (linear in u)
    a_lin = ng.BilinearForm(fes)
    a_lin += epsilon_r * ng.grad(w) * ng.grad(v) * r * ng.dx
    a_lin += epsilon_r * lambda_ff * w * v * r * ng.ds("far-field")

    # Linear form (right-hand side with rho and sigma_s)
    f_rho = ng.LinearForm(fes)
    f_rho += rho_gf * v * r * ng.dx(definedon=msh.Materials("sic"))
    f_rho += sigma_s_dimless * v * r * ng.ds("sic/sio2")

    return a_lin, f_rho, rho_gf, C0


def solve_with_picard_dos(
    fes, u, msh, epsilon_r, phys, V_c, L_c, geom,
    dos_interpolators, assume_full_ionization,
    V_tip, maxerr=1e-10, maxit=200, omega=0.3
):
    """Solve Poisson equation with DOS charge density using Picard iteration

    Args:
        fes: Finite element space
        u: GridFunction for potential (will be modified)
        msh: Mesh
        epsilon_r: Relative permittivity CoefficientFunction
        phys: Physical parameters
        V_c: Characteristic voltage [V]
        L_c: Characteristic length [m]
        geom: Geometric parameters
        dos_interpolators: (n_interp, p_interp, Ndp_interp)
        assume_full_ionization: If True, use Nd instead of Ndp
        V_tip: Tip voltage [V]
        maxerr: Convergence tolerance
        maxit: Maximum iterations
        omega: Underrelaxation factor (0 < omega <= 1)

    Returns:
        converged: True if converged
        iterations: Number of iterations
    """
    logger.info(f"--- Starting Picard iteration for DOS mode (omega={omega}) ---")

    # Set up forms
    a_lin, f_rho, rho_gf, C0 = setup_dos_picard_forms(
        fes, epsilon_r, phys, V_c, L_c, geom, msh
    )

    # Determine free DOFs (excluding Dirichlet boundaries)
    freedofs = fes.FreeDofs()
    freedofs &= ~fes.GetDofs(msh.Boundaries("ground"))
    freedofs &= ~fes.GetDofs(msh.Boundaries("tip"))

    # Assemble bilinear form (constant throughout iteration)
    a_lin.Assemble()

    # Create temporary GridFunctions
    u_old = ng.GridFunction(fes)
    u_new = ng.GridFunction(fes)

    for iteration in range(maxit):
        # Save old solution
        u_old.vec.data = u.vec

        # Update rho based on current u
        update_rho_from_interpolators(
            u, rho_gf, fes, msh, dos_interpolators, V_c, C0,
            assume_full_ionization, phys
        )

        # Assemble right-hand side
        f_rho.Assemble()

        # Create temporary GridFunction with BCs
        u_bc = ng.GridFunction(fes)
        u_bc.Set(0, definedon=msh.Boundaries("ground"))
        u_bc.Set(V_tip / V_c, definedon=msh.Boundaries("tip"))

        # Compute residual r = f - A*u_bc
        res = f_rho.vec.CreateVector()
        res.data = f_rho.vec - a_lin.mat * u_bc.vec

        # Solve for correction: A * delta_u = res
        u_new.vec.data = u_bc.vec
        u_new.vec.data += a_lin.mat.Inverse(freedofs, inverse="sparsecholesky") * res

        # Apply underrelaxation: u = omega * u_new + (1 - omega) * u_old
        u.vec.data = omega * u_new.vec + (1 - omega) * u_old.vec

        # Check convergence
        diff = u.vec.CreateVector()
        diff.data = u.vec - u_old.vec
        err = ng.sqrt(ng.InnerProduct(diff, diff))

        if iteration % 20 == 0 or err < maxerr:
            # Also log phi range in SiC for debugging
            sic_dofs = fes.GetDofs(msh.Materials("sic"))
            sic_indices = np.where(sic_dofs)[0]
            phi_sic = u.vec.FV().NumPy()[sic_indices] * V_c
            logger.info(f"  [Picard iter {iteration + 1}] Error = {err:.6e}, phi_SiC = [{phi_sic.min():.3f}, {phi_sic.max():.3f}] V")

        if err < maxerr:
            logger.info(f"  [Picard] Converged in {iteration + 1} iterations (err = {err:.6e})")
            return True, iteration + 1

    logger.warning(f"  [Picard] Did not converge after {maxit} iterations (err = {err:.6e})")
    return False, maxit


def update_newton_coefficients(
    u_gf, alpha_gf, beta_gf, fes, msh, dos_interpolators, V_c, C0, assume_full_ionization, phys
):
    """Update α and β coefficients for stabilized Newton iteration

    The linearized equation is:
        ∫ ε∇u·∇v dx + ∫ α * u * v dx = ∫ β * v dx + surface terms

    where:
        α = (n + p) / kT * C0 * V_c  (stabilization coefficient)
        β = ρ_k + α * u_k            (source term including linearization correction)

    This is derived from linearizing ρ(φ) ≈ ρ(φ_k) + dρ/dφ|_k * (φ - φ_k)
    where dρ/dφ ≈ -(n + p) / kT (non-degenerate approximation)

    Args:
        u_gf: Current potential GridFunction (dimensionless)
        alpha_gf: Stabilization coefficient GridFunction (dimensionless, to be updated)
        beta_gf: Source term GridFunction (dimensionless, to be updated)
        fes: Finite element space
        msh: Mesh
        dos_interpolators: (n_interp, p_interp, Ndp_interp)
        V_c: Characteristic voltage [V]
        C0: Charge density coefficient
        assume_full_ionization: If True, use Nd instead of Ndp
        phys: Physical parameters
    """
    n_interp, p_interp, Ndp_interp = dos_interpolators
    kT_V = phys.kTeV  # kT in [eV] = [V]

    # Get DOFs in SiC region only
    sic_dofs = fes.GetDofs(msh.Materials("sic"))
    sic_indices = np.where(sic_dofs)[0]

    # Get potential values at SiC DOFs
    u_vec = u_gf.vec.FV().NumPy()
    u_sic = u_vec[sic_indices]

    # Convert dimensionless u to phi [V]
    phi_V = u_sic * V_c

    # Clamp to interpolation range
    phi_min = n_interp.x.min()
    phi_max = n_interp.x.max()
    phi_V_clipped = np.clip(phi_V, phi_min, phi_max)

    # Evaluate n, p, Ndp using interpolation (cm^-3)
    n_cm3 = n_interp(phi_V_clipped)
    p_cm3 = p_interp(phi_V_clipped)

    if assume_full_ionization:
        Ndp_cm3 = np.full_like(phi_V_clipped, phys.Nd / 1e6)  # m^-3 -> cm^-3
    else:
        Ndp_cm3 = Ndp_interp(phi_V_clipped)

    # Convert to m^-3
    n_m3 = n_cm3 * 1e6
    p_m3 = p_cm3 * 1e6
    Ndp_m3 = Ndp_cm3 * 1e6

    # ρ = p + Ndp - n (in m^-3)
    rho_m3 = p_m3 + Ndp_m3 - n_m3

    # α = (n + p) / kT * C0 * V_c (dimensionless stabilization)
    # Note: C0 has units [m^-3]^{-1} (approximately), so α is dimensionless
    alpha_sic = C0 * (n_m3 + p_m3) / kT_V * V_c

    # ρ_dimless = C0 * rho_m3
    rho_dimless = C0 * rho_m3

    # β = ρ_k + α * u_k (linearization correction)
    # Use clipped u for consistency (rho and alpha are computed from clipped phi)
    u_sic_clipped = phi_V_clipped / V_c
    beta_sic = rho_dimless + alpha_sic * u_sic_clipped

    # Update GridFunctions (zero outside SiC)
    alpha_gf.vec.FV().NumPy()[:] = 0.0
    alpha_gf.vec.FV().NumPy()[sic_indices] = alpha_sic

    beta_gf.vec.FV().NumPy()[:] = 0.0
    beta_gf.vec.FV().NumPy()[sic_indices] = beta_sic


def solve_with_stabilized_newton_dos(
    fes, u, msh, epsilon_r, phys, V_c, L_c, geom,
    dos_interpolators, assume_full_ionization,
    V_tip, maxerr=1e-10, maxit=200, omega=1.0
):
    """Solve Poisson equation with DOS charge density using stabilized Newton iteration

    Uses linearization of ρ(φ) to add a stabilization term to the bilinear form.
    This prevents the oscillations seen in plain Picard iteration.

    Args:
        fes: Finite element space
        u: GridFunction for potential (will be modified)
        msh: Mesh
        epsilon_r: Relative permittivity CoefficientFunction
        phys: Physical parameters
        V_c: Characteristic voltage [V]
        L_c: Characteristic length [m]
        geom: Geometric parameters
        dos_interpolators: (n_interp, p_interp, Ndp_interp)
        assume_full_ionization: If True, use Nd instead of Ndp
        V_tip: Tip voltage [V]
        maxerr: Convergence tolerance
        maxit: Maximum iterations
        omega: Relaxation factor (default 1.0, no relaxation)

    Returns:
        converged: True if converged
        iterations: Number of iterations
    """
    logger.info(f"--- Starting stabilized Newton iteration for DOS mode ---")

    w = fes.TrialFunction()
    v = fes.TestFunction()
    r = ng.x

    # Coefficients
    C0 = (const.e * L_c**2) / (const.epsilon_0 * V_c)
    lambda_ff = 1 / (geom.region_radius * 1e-9 / L_c)
    sigma_s_dimless = (phys.sigma_s * const.e * L_c) / (const.epsilon_0 * V_c)

    # Create GridFunctions for linearization coefficients
    alpha_gf = ng.GridFunction(fes, name="alpha")  # Stabilization coefficient
    beta_gf = ng.GridFunction(fes, name="beta")    # Source term
    alpha_gf.vec[:] = 0.0
    beta_gf.vec[:] = 0.0

    # Determine free DOFs
    freedofs = fes.FreeDofs()
    freedofs &= ~fes.GetDofs(msh.Boundaries("ground"))
    freedofs &= ~fes.GetDofs(msh.Boundaries("tip"))

    # GridFunctions for iteration
    u_old = ng.GridFunction(fes)
    u_new = ng.GridFunction(fes)

    for iteration in range(maxit):
        u_old.vec.data = u.vec

        # Update α and β based on current u
        update_newton_coefficients(
            u, alpha_gf, beta_gf, fes, msh, dos_interpolators, V_c, C0,
            assume_full_ionization, phys
        )

        # Set up bilinear form with stabilization term
        # ∫ ε∇u·∇v dx + ∫ α * u * v dx (only in SiC region)
        a_stab = ng.BilinearForm(fes)
        a_stab += epsilon_r * ng.grad(w) * ng.grad(v) * r * ng.dx
        a_stab += epsilon_r * lambda_ff * w * v * r * ng.ds("far-field")
        a_stab += alpha_gf * w * v * r * ng.dx(definedon=msh.Materials("sic"))
        a_stab.Assemble()

        # Set up linear form (right-hand side)
        # ∫ β * v dx + ∫ σ_s * v ds
        f_stab = ng.LinearForm(fes)
        f_stab += beta_gf * v * r * ng.dx(definedon=msh.Materials("sic"))
        f_stab += sigma_s_dimless * v * r * ng.ds("sic/sio2")
        f_stab.Assemble()

        # Apply Dirichlet BCs
        u_bc = ng.GridFunction(fes)
        u_bc.Set(0, definedon=msh.Boundaries("ground"))
        u_bc.Set(V_tip / V_c, definedon=msh.Boundaries("tip"))

        # Solve: A * u_new = f - A * u_bc|_Dirichlet
        res = f_stab.vec.CreateVector()
        res.data = f_stab.vec - a_stab.mat * u_bc.vec
        u_new.vec.data = u_bc.vec
        u_new.vec.data += a_stab.mat.Inverse(freedofs, inverse="sparsecholesky") * res

        # Adaptive relaxation: reduce omega when phi changes too much
        sic_dofs = fes.GetDofs(msh.Materials("sic"))
        sic_indices = np.where(sic_dofs)[0]
        phi_new_max = u_new.vec.FV().NumPy()[sic_indices].max() * V_c
        phi_old_max = u_old.vec.FV().NumPy()[sic_indices].max() * V_c
        delta_phi = abs(phi_new_max - phi_old_max)

        if delta_phi > 1.0:
            omega_adaptive = min(omega, 0.3 / delta_phi)
        else:
            omega_adaptive = omega

        u.vec.data = omega_adaptive * u_new.vec + (1 - omega_adaptive) * u_old.vec

        # Check convergence
        diff = u.vec.CreateVector()
        diff.data = u.vec - u_old.vec
        err = ng.sqrt(ng.InnerProduct(diff, diff))

        if iteration % 10 == 0 or err < maxerr:
            phi_sic = u.vec.FV().NumPy()[sic_indices] * V_c
            alpha_sic = alpha_gf.vec.FV().NumPy()[sic_indices]
            logger.info(
                f"  [Newton iter {iteration + 1}] Error = {err:.6e}, "
                f"phi_SiC = [{phi_sic.min():.3f}, {phi_sic.max():.3f}] V, "
                f"α_max = {alpha_sic.max():.2e}"
            )

        if err < maxerr:
            logger.info(f"  [Newton] Converged in {iteration + 1} iterations (err = {err:.6e})")
            return True, iteration + 1

    logger.warning(f"  [Newton] Did not converge after {maxit} iterations (err = {err:.6e})")
    return False, maxit


def find_fermi_level(
    params: PhysicalParameters, out_dir: str, plot: bool = False
) -> float:
    """Calculate the Fermi level from the charge neutrality condition"""

    def charge_neutrality_eq(Ef: float) -> float:
        p = params.Nv * fermi_dirac_integral((params.Ev - Ef) / params.kTeV)
        n = params.Nc * fermi_dirac_integral((Ef - params.Ec) / params.kTeV)
        # Ionized donor density for each site
        Ndp_h = params.Nd_h / (1 + 2 * np.exp((Ef - params.Edh) / params.kTeV))
        Ndp_c = params.Nd_c / (1 + 2 * np.exp((Ef - params.Edc) / params.kTeV))
        Ndp = Ndp_h + Ndp_c
        # solve p + Ndp = n --> log(p + Ndp) = log(n)
        # log scale to avoid overflow and improve numerical stability
        return np.log(p + Ndp) - np.log(n)

    search_min = params.Ev + params.kTeV
    search_max = params.Ec - params.kTeV
    Ef, res = brentq(charge_neutrality_eq, search_min, search_max, full_output=True)
    if not res.converged:
        raise ValueError("Root finding for Fermi level did not converge")

    # print("Fermi Level:", Ef)

    if plot:
        _plot_fermi_level_determination(params, Ef, out_dir)

    return Ef


def _plot_fermi_level_determination(
    params: PhysicalParameters, Ef: float, out_dir: str
):
    """Fermi level determination process plot helper function"""

    ee = np.linspace(params.Ev - 0.1, params.Ec + 0.1, 500)
    p = params.Nv * fermi_dirac_integral((params.Ev - ee) / params.kTeV)
    n = params.Nc * fermi_dirac_integral((ee - params.Ec) / params.kTeV)
    # Ionized donor density for each site
    Ndp_h = params.Nd_h / (1 + 2 * np.exp((ee - params.Edh) / params.kTeV))
    Ndp_c = params.Nd_c / (1 + 2 * np.exp((ee - params.Edc) / params.kTeV))
    Ndp = Ndp_h + Ndp_c

    plt.figure(figsize=(8, 6))
    plt.plot(ee, p + Ndp, label="Positive Charges ($p + N_D^+$)", color="blue", lw=2)
    plt.plot(ee, n, label="Negative Charges ($n$)", color="red", lw=2)
    plt.plot(
        ee,
        Ndp_h,
        label="$N_{D,h}^+$ (Hexagonal)",
        color="cyan",
        lw=1,
        ls="--",
        alpha=0.7,
    )
    plt.plot(
        ee, Ndp_c, label="$N_{D,c}^+$ (Cubic)", color="purple", lw=1, ls="--", alpha=0.7
    )
    plt.yscale("log")
    plt.title("Charge Concentrations vs. Fermi Level")
    plt.xlabel("Energy Level (E) / eV")
    plt.ylabel("Concentration / m$^{-3}$")
    plt.axvline(Ef, color="red", ls="-.", lw=1.5, label=f"Ef = {Ef:.2f} eV")
    plt.axvline(params.Ec, color="gray", ls=":", label="$E_c$")
    plt.axvline(params.Edh, color="cyan", ls="--", lw=1, label="$E_{d,h}$ (Hex)")
    plt.axvline(params.Edc, color="purple", ls="--", lw=1, label="$E_{d,c}$ (Cub)")
    plt.axvline(params.Ev, color="gray", ls=":", label="$E_v$")
    plt.legend()
    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.savefig(os.path.join(out_dir, "fermi_level_determination.png"), dpi=150)
    plt.close()


def create_mesh(geom: GeometricParameters):
    """Use netgen to generate the geometry and mesh for the simulation region"""

    # Non-dimensionalization of geometry (representative length L_c)
    L_c = geom.L_c
    R_dimless = geom.region_radius * 1e-9 / L_c
    sio2_depth_dimless = geom.l_sio2 * 1e-9 / L_c
    vac_depth_dimless = geom.l_vac * 1e-9 / L_c
    sic_depth_dimless = (geom.l_vac - geom.l_sio2) * 1e-9 / L_c
    tip_z_dimless = geom.tip_height * 1e-9 / L_c
    tip_radius_dimless = geom.tip_radius * 1e-9 / L_c
    tip_arc_angle = 75 * np.pi / 180  # Tip arc center angle
    n_middle_points = geom.n_tip_arc_points
    # Construct 2D axisymmetric geometry with SplineGeometry
    geo = SplineGeometry()

    # Define points (on center axis r=0)
    p1 = geo.AppendPoint(0, -sic_depth_dimless - sio2_depth_dimless)  # SiC bottom
    p2 = geo.AppendPoint(0, -sio2_depth_dimless)  # SiC/SiO2 interface
    origin = geo.AppendPoint(0, 0)  # SiO2/vacuum interface (origin)

    # Tip of the probe
    tip1 = geo.AppendPoint(0, tip_z_dimless)  # Tip bottom (arc start point)

    # Tip arc end point
    tip2 = geo.AppendPoint(
        tip_radius_dimless * np.sin(tip_arc_angle),
        tip_z_dimless + tip_radius_dimless * (1 - np.cos(tip_arc_angle)),
    )

    # Tip arc middle points (for spline3)
    tipMlst = [
        geo.AppendPoint(
            tip_radius_dimless * np.sin(mid_angle),
            tip_z_dimless + tip_radius_dimless * (1 - np.cos(mid_angle)),
        )
        for mid_angle in np.linspace(0, tip_arc_angle, n_middle_points + 2)[1:-1]
    ]

    # Tip cone end point
    tip3 = geo.AppendPoint(
        tip_radius_dimless * np.sin(tip_arc_angle)
        + (
            vac_depth_dimless
            - tip_z_dimless
            - tip_radius_dimless * (1 - np.cos(tip_arc_angle))
        )
        / np.tan(tip_arc_angle),
        vac_depth_dimless,
    )

    # Far field boundary points
    q1 = geo.AppendPoint(
        R_dimless, -sic_depth_dimless - sio2_depth_dimless
    )  # SiC bottom right
    q2 = geo.AppendPoint(R_dimless, -sio2_depth_dimless)  # SiC/SiO2 interface right
    q3 = geo.AppendPoint(R_dimless, 0)  # SiO2/vacuum interface right
    q4 = geo.AppendPoint(R_dimless, vac_depth_dimless)  # Vacuum layer top

    # Boundary definitions (strictly follow the pattern in ref.py)
    # Important: Define all boundaries once, and specify shared boundaries with leftdomain/rightdomain

    # Bottom rectangle (SiC, domain=1): p1 → p2 → q2 → q1 → p1
    geo.Append(["line", p1, p2], bc="axis", leftdomain=0, rightdomain=1, maxh=5)
    geo.Append(
        ["line", p2, q2],
        bc="sic/sio2",
        leftdomain=2,
        rightdomain=1,
        maxh=1 * geom.mesh_scale,
    )
    geo.Append(["line", q2, q1], bc="far-field", leftdomain=0, rightdomain=1)
    geo.Append(["line", q1, p1], bc="ground", leftdomain=0, rightdomain=1)

    # Middle rectangle (SiO2, domain=2): p2 → origin → q3 → q2
    # p2→q2 is already defined
    geo.Append(
        ["line", origin, p2],
        bc="axis",
        leftdomain=2,
        rightdomain=0,
        maxh=0.5 * geom.mesh_scale,
    )
    geo.Append(["line", q2, q3], bc="far-field", leftdomain=2, rightdomain=0)
    geo.Append(["line", q3, origin], bc="sio2/vacuum", leftdomain=2, rightdomain=3)

    # Top with tip (vacuum, domain=3): origin → tip1 → tip2 → tip3 → q4 → q3
    geo.Append(
        ["line", origin, tip1],
        bc="axis",
        leftdomain=0,
        rightdomain=3,
        maxh=0.5 * geom.mesh_scale,
    )
    for i in range(0, len(tipMlst), 2):
        points = [
            tip1 if i == 0 else tipMlst[i - 1],
            tipMlst[i],
            tip2 if i == len(tipMlst) - 1 else tipMlst[i + 1],
        ]
        geo.Append(
            ["spline3", *points], bc="tip", leftdomain=0, rightdomain=3, maxh=0.5
        )
    geo.Append(["line", tip2, tip3], bc="tip", leftdomain=0, rightdomain=3)
    geo.Append(["line", tip3, q4], bc="top", leftdomain=0, rightdomain=3)
    geo.Append(["line", q4, q3], bc="far-field", leftdomain=0, rightdomain=3)
    # O→q3 is already defined

    # Define materials
    geo.SetMaterial(1, "sic")
    geo.SetMaterial(2, "sio2")
    geo.SetMaterial(3, "vac")

    # Debug output of geometry information
    logger.info("Geometry defined with:")
    logger.info(f"  - Domain radius: {R_dimless:.2f}")
    logger.info(f"  - SiC depth: {sic_depth_dimless:.2f}")
    logger.info(f"  - SiO2 thickness: {sio2_depth_dimless:.2f}")
    logger.info(f"  - Vacuum height: {vac_depth_dimless:.2f}")
    logger.info(f"  - Tip radius: {tip_radius_dimless:.2f}")
    logger.info(f"  - Tip height: {tip_z_dimless:.2f}")

    # Check number of points and segments
    logger.info("Checking geometry integrity...")
    logger.info(
        f"  - Number of points defined: {len([p1, p2, origin, tip1, *tipMlst, tip2, tip3, q1, q2, q3, q4])}"
    )

    logger.info("Starting mesh generation...")
    logger.info("  (This may take a while for complex geometries...)")

    # Mesh size control

    # Set mesh size for each domain
    # geo.SetDomainMaxH(1, 5.0)  # SiC
    geo.SetDomainMaxH(2, 2 * geom.mesh_scale)  # SiO2
    # geo.SetDomainMaxH(3, 1.0)  # Vacuum

    # Mesh generation (global maximum element size)
    # The area around the tip tends to become finer automatically
    ngmesh = geo.GenerateMesh(maxh=10, grading=0.2)
    logger.info("Mesh generation completed")

    # Convert to NGSolve mesh object
    mesh = ng.Mesh(ngmesh)

    logger.info(f"Mesh generated with {mesh.ne} elements and {mesh.nv} vertices")

    return mesh


def run_fem_simulation(
    phys: PhysicalParameters,
    geom: GeometricParameters,
    V_tip_values: list[float],
    Feenstra: bool,
    out_dir: str,
    assume_full_ionization: bool,
    maxerr=1e-11,
    dos_csv: str = None,
):
    """Run the FEM simulation using NGSolve for multiple V_tip values

    Optimizations:
    - Mesh is created once and reused for all V_tip values
    - V_tip values are sorted by absolute value for smooth convergence
    - For i > 0, use previous solution as warm start and try direct Newton
    - Fall back to partial homotopy if direct Newton fails
    """

    # Sort and validate voltages
    V_tip_sorted = sort_and_validate_voltages(V_tip_values)
    logger.info(f"Processing V_tip values in order: {V_tip_sorted}")

    # Create mesh once
    logger.info("Creating mesh (this will be reused for all V_tip values)...")
    msh = create_mesh(geom)
    L_c = geom.L_c
    V_c = const.k * phys.T / const.e  # Thermal voltage [V]

    # Function space and test/trial functions
    fes = ng.H1(msh, order=1)
    u = ng.GridFunction(fes, name="potential_dimless")

    # Define relative permittivity
    epsilon_r = ng.CoefficientFunction([phys.eps_sic, phys.eps_sio2, phys.eps_vac])

    # Homotopy parameters
    homotopy_charge = ng.Parameter(0.0)
    homotopy_sigma = ng.Parameter(0.0)

    # Load DOS interpolators if in DOS mode
    dos_interpolators = None
    use_picard_dos = False
    if dos_csv is not None:
        logger.info(f"Loading DOS interpolators from {dos_csv}")
        dos_interpolators = load_carrier_interpolators(dos_csv)
        logger.info("DOS interpolators loaded successfully")
        use_picard_dos = True

    # Define weak form (for non-DOS modes)
    a = None
    if not use_picard_dos:
        a = _setup_weak_form(
            fes,
            epsilon_r,
            phys,
            V_c,
            L_c,
            homotopy_charge,
            homotopy_sigma,
            geom,
            msh,
            Feenstra,
            assume_full_ionization,
            dos_interpolators=None,
        )

    # Loop through V_tip values
    for i, V_tip in enumerate(V_tip_sorted):
        logger.info(f"{'=' * 60}")
        logger.info(f"Solving for V_tip = {V_tip:.3f} V ({i + 1}/{len(V_tip_sorted)})")
        logger.info(f"{'=' * 60}")

        # Set boundary conditions
        u.Set(0, definedon=msh.Boundaries("ground"))  # type: ignore
        u.Set(V_tip / V_c, definedon=msh.Boundaries("tip"))  # type: ignore

        if use_picard_dos:
            # DOS mode: use stabilized Newton iteration
            if i == 0 and abs(V_tip) > 1e-6:
                # First voltage: warm start with linear solve
                logger.info("First V_tip: performing linear warm-start...")
                _warm_start_with_linear_solve(fes, u, epsilon_r, V_tip, V_c, geom, msh)

            converged, iters = solve_with_stabilized_newton_dos(
                fes, u, msh, epsilon_r, phys, V_c, L_c, geom,
                dos_interpolators, assume_full_ionization,
                V_tip, maxerr=maxerr, maxit=200
            )
            if not converged:
                logger.warning(f"Stabilized Newton did not converge for V_tip = {V_tip}")
        else:
            # Non-DOS mode: use Newton with homotopy
            if i == 0 and abs(V_tip) > 1e-6:
                # First voltage: full procedure (linear warm-start + homotopy)
                logger.info("First V_tip: performing full initialization...")
                _warm_start_with_linear_solve(fes, u, epsilon_r, V_tip, V_c, geom, msh)
                solve_with_homotopy(
                    a, u, fes, msh, homotopy_charge, homotopy_sigma, maxerr=maxerr
                )
            else:
                # Subsequent voltages: try direct Newton with fallback
                logger.info("Using previous solution as warm start...")
                solve_with_direct_newton(
                    a, u, fes, msh, homotopy_charge, homotopy_sigma, maxerr=maxerr
                )

        # Save results in subdirectory
        out_subdir = os.path.join(out_dir, f"V_tip_{V_tip:+.2f}V")
        save_results(
            msh,
            u,
            V_c,
            Feenstra,
            out_subdir,
            save_mesh=False,
            geom_params=geom,
            num_points=200,
            save_metadata=(i == 0),
        )


def _setup_weak_form(
    fes,
    epsilon_r,
    phys,
    V_c,
    L_c,
    homotopy_charge,
    homotopy_sigma,
    geom,
    msh,
    Feenstra,
    assume_full_ionization,
    dos_interpolators=None,
):
    """Define the weak form of the Poisson equation with nonlinear charge density

    If point charge is enabled, adds a delta function contribution at the specified location.
    """

    uh, vh = fes.TnT()
    r = ng.x

    # Coefficient for charge density calculation
    C0 = (const.e * L_c**2) / (const.epsilon_0 * V_c)
    Ef_dimless = phys.Ef / V_c
    Ec_dimless = phys.Ec / V_c
    Ev_dimless = phys.Ev / V_c
    Edh_dimless = phys.Edh / V_c
    Edc_dimless = phys.Edc / V_c

    lambda_ff = 1 / (geom.region_radius * 1e-9 / L_c)
    sigma_s_target = (phys.sigma_s * const.e * L_c) / (const.epsilon_0 * V_c)

    logger.info(
        json.dumps(
            {
                "L_c": L_c,
                "V_c": V_c,
                "C0": C0,
                "Ef_dimless": Ef_dimless,
                "Ec_dimless": Ec_dimless,
                "Ev_dimless": Ev_dimless,
                "Edh_dimless": Edh_dimless,
                "Edc_dimless": Edc_dimless,
                "lambda_ff": lambda_ff,
                "sigma_s_target": sigma_s_target,
                "Feenstra": Feenstra,
            },
            indent=2,
        )
    )

    clip_potential = 120.0
    clip_exp = 40.0

    def clamp(val, bound):
        return ng.IfPos(val - bound, bound, ng.IfPos(-bound - val, -bound, val))

    def safe_exp(x):
        x_clip = clamp(x, clip_exp)
        return ng.exp(x_clip)

    u_clip = clamp(uh, clip_potential)

    # Nonlinear charge density terms (at SiC region)
    if dos_interpolators is not None:
        # DOS mode: use interpolated values from CSV
        n_interp, p_interp, Ndp_interp = dos_interpolators

        # Get the interpolation data (phi in V, carrier densities in cm^-3)
        phi_data = n_interp.x  # scipy interp1d stores x values
        n_data = n_interp.y * 1e6  # cm^-3 -> m^-3
        p_data = p_interp.y * 1e6  # cm^-3 -> m^-3
        Ndp_data = Ndp_interp.y * 1e6  # cm^-3 -> m^-3

        # Subsample to reduce the number of IfPos operations
        phi_sub, n_sub = subsample_for_interpolation(phi_data, n_data, n_target=50)
        _, p_sub = subsample_for_interpolation(phi_data, p_data, n_target=50)
        _, Ndp_sub = subsample_for_interpolation(phi_data, Ndp_data, n_target=50)

        # Create phi CoefficientFunction in Volts
        phi_cf = u_clip * V_c

        # Create piecewise linear CoefficientFunctions
        n_cf = create_piecewise_linear_cf(phi_sub, n_sub, phi_cf)
        p_cf = create_piecewise_linear_cf(phi_sub, p_sub, phi_cf)
        Ndp_cf = create_piecewise_linear_cf(phi_sub, Ndp_sub, phi_cf)

        n_term = C0 * n_cf
        p_term = C0 * p_cf
        Ndp_term = C0 * Ndp_cf

        logger.info(f"DOS mode: Using {len(phi_sub)} breakpoints for interpolation")
        logger.info(f"  phi range: [{phi_sub[0]:.2f}, {phi_sub[-1]:.2f}] V")
    elif Feenstra:
        n_term = C0 * phys.Nc * fermi_dirac_half((Ef_dimless - Ec_dimless) + u_clip)
        p_term = C0 * phys.Nv * fermi_dirac_half((Ev_dimless - Ef_dimless) - u_clip)
        if assume_full_ionization:
            # Boltzmann approximation (complete ionization)
            Ndp_term = C0 * phys.Nd  # Fully ionized
        else:
            # Ionized donor density for each site
            Ndp_h_term = (
                C0 * phys.Nd_h / (1 + 2 * safe_exp((Ef_dimless - Edh_dimless) + u_clip))
            )
            Ndp_c_term = (
                C0 * phys.Nd_c / (1 + 2 * safe_exp((Ef_dimless - Edc_dimless) + u_clip))
            )
            Ndp_term = Ndp_h_term + Ndp_c_term
    else:  # Boltzmann approximation (complete ionization)
        n_term = C0 * phys.n0 * safe_exp(u_clip)
        p_term = C0 * phys.p0 * safe_exp(-u_clip)
        Ndp_term = C0 * phys.Nd  # Fully ionized

    rho_dimless = homotopy_charge * (p_term + Ndp_term - n_term)

    sigma_s_dimless = homotopy_sigma * sigma_s_target

    a = ng.BilinearForm(fes, symmetric=False)
    a += epsilon_r * ng.grad(uh) * ng.grad(vh) * r * ng.dx
    a += epsilon_r * lambda_ff * uh * vh * r * ng.ds("far-field")
    a += -rho_dimless * vh * r * ng.dx(definedon=msh.Materials("sic"))
    a += -sigma_s_dimless * vh * r * ng.ds("sic/sio2")

    if phys.point_charge_enabled:
        z_pos = phys.point_charge_z * 1e-9 / L_c
        r_pos = 0  # phys.point_charge_r * 1e-9 / L_c
        q_val = (phys.point_charge_value * const.e) / (const.epsilon_0 * V_c * L_c)

        # sigmaの設定
        sigma = 5e-9 / L_c

        # 1. 生のガウス関数 (Unnormalized)
        dist_sq = (r - r_pos) ** 2 + (ng.y - z_pos) ** 2
        raw_gaussian = ng.exp(-dist_sq / (2 * sigma**2))

        # 実際のメッシュ上で積分して補正係数を決めるq_val になる
        # 軸対称なので 2*pi*r を掛けて積分
        volume_integral = ng.Integrate(raw_gaussian * 2 * ng.pi * r, msh)

        # ゼロ除算回避
        if volume_integral == 0:
            # 万が一積分できない（メッシュ外など）場合はエラー
            raise ValueError("Gaussian integral is zero. Check charge position.")

        # 3. 正規化
        norm_factor = q_val / volume_integral
        rho_point = norm_factor * raw_gaussian

        # 4. BilinearForm に追加 (移項してマイナス)
        a += -homotopy_charge * rho_point * vh * r * ng.dx

    return a


def _warm_start_with_linear_solve(fes, u, epsilon_r, V_tip, V_c, geom, msh):
    """Prepare initial guess for nonlinear solver by solving linear problem"""
    logger.info("Performing warm-start with linear Poisson equation...")

    # Define trial and test functions
    w = fes.TrialFunction()
    v = fes.TestFunction()

    # Radial coordinate
    r = ng.x

    # Far-field Robin boundary condition parameter
    lambda_ff = 1 / geom.region_radius

    # Set up bilinear and linear forms
    a_lin = ng.BilinearForm(fes)
    a_lin += epsilon_r * ng.grad(w) * ng.grad(v) * r * ng.dx
    a_lin += epsilon_r * lambda_ff * w * v * r * ng.ds("far-field")

    # Define linear form (right-hand side is zero)
    f_lin = ng.LinearForm(fes)

    # Initialize solution vector
    u.vec[:] = 0.0
    uh = ng.GridFunction(fes)

    # Warm-up by gradually increasing V_tip
    voltages_warmup = np.linspace(0.0, V_tip, 5)[1:]
    for v_val in voltages_warmup:
        # Set boundary conditions (initialization)
        uh = ng.GridFunction(fes)
        uh.Set(0, definedon=msh.Boundaries("ground"))  # type: ignore
        uh.Set(v_val / V_c, definedon=msh.Boundaries("tip"))

        # Set up bilinear and linear forms
        a_lin.Assemble()
        f_lin.Assemble()

        # Modify right-hand side to account for Dirichlet BCs
        r = f_lin.vec.CreateVector()
        r.data = f_lin.vec - a_lin.mat * uh.vec

        # Determine free degrees of freedom
        freedofs = fes.FreeDofs()
        freedofs &= ~fes.GetDofs(msh.Boundaries("ground"))
        freedofs &= ~fes.GetDofs(msh.Boundaries("tip"))

        # Dirichlet boundary conditions
        uh.vec.data += a_lin.mat.Inverse(freedofs, inverse="sparsecholesky") * r

        # Copy results to u
        u.vec.data = uh.vec

        logger.info(f"  [Linear Warm-up] Solved at V_tip = {v_val:.2f} V")


def solve_with_homotopy(a, u, fes, msh, homotopy_charge, homotopy_sigma, maxerr=1e-11):
    """Solve the nonlinear Poisson equation using homotopy method

    Stages:
      1. Increase homotopy_charge from 0 to 1 (space charge)
      2. Increase homotopy_sigma from 0 to 1 (interface charge)
    """

    homotopy_sigma.Set(0.0)
    _solve_homotopy_stage(
        a, u, fes, msh, homotopy_charge, "Space Charge", maxerr=maxerr
    )

    homotopy_charge.Set(1.0)
    _solve_homotopy_stage(
        a, u, fes, msh, homotopy_sigma, "Interface Charge", maxerr=maxerr
    )


def solve_with_direct_newton(
    a, u, fes, msh, homotopy_charge, homotopy_sigma, fallback_theta=0.8, maxerr=1e-11
):
    """Solve directly with Newton method (homotopy already at 1.0)

    If Newton fails to converge, fall back to partial homotopy from fallback_theta to 1.0
    """
    logger.info("--- Attempting direct Newton solve (homotopy = 1.0) ---")

    homotopy_charge.Set(1.0)
    homotopy_sigma.Set(1.0)

    freedofs = fes.FreeDofs()
    freedofs &= ~fes.GetDofs(msh.Boundaries("ground"))
    freedofs &= ~fes.GetDofs(msh.Boundaries("tip"))

    newton_kwargs = dict(
        freedofs=freedofs,
        maxit=100,
        maxerr=maxerr,
        inverse="sparsecholesky",
        dampfactor=0.7,
        printing=False,
    )

    a.Assemble()

    try:
        converged, iter = Newton(a, u, **newton_kwargs)  # type: ignore
        if converged < 0:
            raise RuntimeError("Newton solver did not converge")
        logger.info(f"  [Direct Newton] Converged in {iter} iterations.")
        return
    except Exception as exc:
        logger.warning(f"  [Direct Newton] Failed: {exc}")
        logger.info(
            f"  Falling back to partial homotopy from θ={fallback_theta:.2f} to 1.0"
        )

        # Fallback: run homotopy from fallback_theta to 1.0 for both parameters
        backup = ng.GridFunction(fes)
        backup.vec.data = u.vec

        # First do charge homotopy
        homotopy_sigma.Set(fallback_theta)
        theta = fallback_theta
        step = 0.1
        min_step = 1e-4

        while theta < 1.0 - 1e-12:
            trial = min(1.0, theta + step)
            homotopy_sigma.Set(trial)
            a.Assemble()

            try:
                converged, iter = Newton(a, u, **newton_kwargs)  # type: ignore
                if converged < 0:
                    raise RuntimeError("Newton solver did not converge")
                theta = trial
                backup.vec.data = u.vec
                logger.info(
                    f"  [Fallback Homotopy: θ={theta:.3f}] Converged in {iter} iterations."
                )
                if step < 0.5:
                    step *= 1.5
            except Exception:
                u.vec.data = backup.vec
                step *= 0.5
                logger.warning(
                    f"  [Fallback Homotopy: θ→{trial:.3f}] Failed. Reducing step to {step:.4f}."
                )
                if step < min_step:
                    raise RuntimeError(
                        "Fallback homotopy failed: step size became too small."
                    )


def _solve_homotopy_stage(
    a, u, fes, msh, homotopy_param, stage_name: str, maxerr=1e-11
):
    logger.info(f"--- Starting Homotopy Stage: {stage_name} ---")

    theta = 0.0
    step = 0.1
    min_step = 1e-4

    backup = ng.GridFunction(fes)
    backup.vec.data = u.vec

    freedofs = fes.FreeDofs()
    freedofs &= ~fes.GetDofs(msh.Boundaries("ground"))
    freedofs &= ~fes.GetDofs(msh.Boundaries("tip"))

    newton_kwargs = dict(
        freedofs=freedofs,
        maxit=100,
        maxerr=maxerr,
        inverse="sparsecholesky",
        dampfactor=0.7,
        printing=False,
    )

    while theta < 1.0 - 1e-12:
        trial = min(1.0, theta + step)
        homotopy_param.Set(trial)
        a.Assemble()

        try:
            converged, iter = Newton(a, u, **newton_kwargs)  # type: ignore
            if converged < 0:
                raise RuntimeError("Newton solver did not converge")
            theta = trial
            backup.vec.data = u.vec
            logger.info(
                f"  [{stage_name} Homotopy: θ={theta:.3f}] Converged in {iter} Newton iterations."
            )
            if step < 0.5:
                step *= 1.5
        except Exception as exc:
            u.vec.data = backup.vec
            step *= 0.5
            logger.warning(
                f"  [{stage_name} Homotopy: θ→{trial:.3f}] Failed ({exc}). Reducing step to {step:.4f}."
            )
            if step < min_step:
                raise RuntimeError(
                    f"Homotopy stage '{stage_name}' failed: step size became too small."
                )


def save_results(
    msh,
    u,
    V_c,
    Feenstra: bool,
    out_dir: str,
    save_mesh: bool,
    geom_params: GeometricParameters,
    num_points: int,
    save_metadata: bool,
):
    """Save simulation results to disk

    Saved files:
      mesh.vol            Netgen mesh
      solution.vtu        VTK (for Paraview etc.)
      u_dimless.npy       Dimensionless potential DOF vector
      u_volts.npy         Potential DOF vector in [V]
      epsilon_r.json      Relative permittivity for each material
      metadata.json       Metadata including characteristic scales
    """
    os.makedirs(out_dir, exist_ok=True)

    # Save mesh in Netgen format
    if save_mesh:
        out_dir_parent = os.path.dirname(out_dir)
        msh.ngmesh.Save(os.path.join(out_dir_parent, "mesh.vol"))

    u_np = u.vec.FV().NumPy()
    np.save(os.path.join(out_dir, "u_dimless.npy"), u_np)
    # np.save(os.path.join(out_dir, "u_volts.npy"), u_np * V_c)

    # Save relative permittivity for each material in the order of material index
    mat_names = list(msh.GetMaterials())

    # Save metadata
    meta = {
        "V_c": V_c,
        "Feenstra": Feenstra,
        "ndof": u.space.ndof,
        "fes": "H1",
        "order": u.space.globalorder,
        "materials": mat_names,
        "boundaries": list(msh.GetBoundaries()),
    }
    if save_metadata:
        parent_dir = os.path.dirname(out_dir)
        with open(os.path.join(parent_dir, "metadata.json"), "w") as f:
            json.dump(meta, f, indent=2)

    # Save VTK for visualization
    # vtk = ng.VTKOutput(
    #     ma=msh,
    #     coefs=[u],
    #     names=["potential_dimless"],
    #     filename=os.path.join(out_dir, "solution"),
    #     subdivision=0,
    # )
    # vtk.Do()

    # Horizontal Profile (e.g., SiO2/SiC interface z = -l_sio2)
    r_max_range = geom_params.region_radius
    r_coords_eval = np.linspace(0, r_max_range, num_points)
    z_level = -geom_params.l_sio2

    # Create coordinate pairs for horizontal line
    horiz_coords = np.column_stack(
        (r_coords_eval, np.full_like(r_coords_eval, z_level))
    )
    valid_r, potential_r = evaluate_potential_at_line(
        u, msh, horiz_coords, "horizontal", V_c
    )
    np.savetxt(
        os.path.join(out_dir, "line_profile_horizontal_2.txt"),
        np.column_stack((valid_r, potential_r)),
        header="r_nm potential_V",
    )

    logger.info(f"Saved results to {out_dir}")


def load_results(out_dir: str, geom: GeometricParameters, V_c: float):
    """
    Reload saved simulation results.

    Steps:
      1. Recreate the mesh with create_mesh(geom) (assuming parameters are unchanged)
      2. Check that the number of degrees of freedom (ndof) matches
      3. Assign the DOF vector to the solution
    Returns: (mesh, u, u_volts_numpy)

    Usage:
    >>> # After saving
    >>> save_results(msh, u, epsilon_r, V_c, "out")
    >>> # In a separate process/post-processing script
    >>> geom = GeometricParameters()
    >>> msh2, u_loaded, uV = load_results("out", geom, V_c)
    """
    # Recreate mesh
    msh = create_mesh(geom)
    fes = ng.H1(msh, order=1)
    u = ng.GridFunction(fes, name="potential_dimless")

    meta_path = os.path.join(out_dir, "metadata.json")
    if not os.path.isfile(meta_path):
        raise FileNotFoundError("No metadata.json found in the specified directory")

    with open(meta_path) as f:
        meta = json.load(f)

    if meta["ndof"] != fes.ndof:
        raise RuntimeError(f"DOF mismatch: saved={meta['ndof']} current={fes.ndof}")

    u_dim_path = os.path.join(out_dir, "u_dimless.npy")
    if not os.path.isfile(u_dim_path):
        raise FileNotFoundError("No u_dimless.npy found in the specified directory")

    u_vec = np.load(u_dim_path)
    if u_vec.size != fes.ndof:
        raise RuntimeError("Vector length does not match current FES")

    u.vec.FV().NumPy()[:] = u_vec

    # Convert to volts
    u_volts = u_vec * V_c

    logger.info("Loaded solution from disk")
    return msh, u, u_volts


def parse_range_input(input_str: str) -> list[float]:
    if ":" in input_str:
        parts = input_str.split(":")
        if len(parts) != 3:
            raise ValueError("Range input must be in the format min:max:step")
        min_val = float(parts[0])
        max_val = float(parts[1])
        step = float(parts[2])
        n_vals = int(np.floor((max_val - min_val) / step)) + 1
        return [round((min_val + i * step), 8) for i in range(n_vals)]
    else:
        return [float(input_str)]


def sort_and_validate_voltages(V_tip_values: list[float]) -> list[float]:
    """Sort voltages by absolute value and validate they don't cross zero"""
    if len(V_tip_values) == 0:
        raise ValueError("V_tip_values cannot be empty")

    # Check if range crosses zero
    has_positive = any(v > 0 for v in V_tip_values)
    has_negative = any(v < 0 for v in V_tip_values)

    if has_positive and has_negative:
        raise ValueError(
            f"V_tip range crosses zero (values: {V_tip_values}). "
            "Please specify separate ranges for positive and negative voltages."
        )

    # Sort by absolute value
    return sorted(V_tip_values, key=abs)


def evaluate_potential_at_line(u_dimless, msh, coords, axis, V_c):
    """Evaluate potential along a line with vectorized error handling.

    Args:
        u_dimless: GridFunction with dimensionless potential
        msh: NGSolve mesh
        coords: Array of coordinates to evaluate
        axis: 'vertical' (r=0, vary z) or 'horizontal' (z=const, vary r)
        V_c: Characteristic voltage

    Returns:
        valid_coords, potential_values (both as numpy arrays)
    """
    potential = []
    valid = []

    for coord in coords:
        try:
            if axis == "vertical":
                val = u_dimless(msh(0, coord)) * V_c
            else:  # horizontal
                val = u_dimless(msh(coord[0], coord[1])) * V_c
            potential.append(val)
            valid.append(coord if axis == "vertical" else coord[0])
        except Exception:
            continue

    return np.array(valid), np.array(potential)


def main(args_dict: dict = {}):
    if not args_dict:
        JSON_ARGS = os.environ.get("NGSPY_JSON_ARGS")
        if JSON_ARGS is None:
            parser = argparse.ArgumentParser(
                description="2D Axisymmetric Poisson Solver for a Tip-on-Semiconductor System."
            )
            parser.add_argument(
                "--V_tip",
                type=str,
                default="2.0",
                help="Tip voltages (single value or range min:max:step).",
            )
            parser.add_argument(
                "--tip_radius", type=float, default=45.0, help="Tip radius in nm."
            )
            parser.add_argument(
                "--tip_height",
                type=float,
                default=8.0,
                help="Tip-sample distance in nm.",
            )
            parser.add_argument(
                "--l_sio2",
                type=float,
                default=5.0,
                help="Thickness of SiO2 layer in nm.",
            )
            parser.add_argument(
                "--Nd", type=float, default=1e16, help="Donor concentration in cm^-3."
            )
            parser.add_argument(
                "--sigma_s",
                type=float,
                default=1e12,
                help="Surface charge density at SiC/SiO2 interface in cm^-2.",
            )
            parser.add_argument(
                "--T", type=float, default=300.0, help="Temperature in Kelvin."
            )
            parser.add_argument(
                "--out_dir",
                type=str,
                default="out",
                help="Output directory for results.",
            )
            parser.add_argument(
                "--plot_fermi",
                action="store_true",
                help="Plot the Fermi level determination process.",
            )
            parser.add_argument(
                "--model",
                type=str,
                choices=["Feenstra", "Boltzmann", "DOS", "F", "B", "D"],
                default="Feenstra",
                help="Choose the carrier statistics model (DOS requires --dos_csv).",
            )
            parser.add_argument(
                "--dos_csv",
                type=str,
                default=None,
                help="Path to DOS CSV file (required for --model DOS).",
            )
            parser.add_argument(
                "--assume_full_ionization",
                action="store_true",
                help="Assume complete ionization of donors (overrides model to Boltzmann).",
            )
            parser.add_argument(
                "--mesh_scale",
                type=float,
                default=1.0,
                help="Scaling factor for mesh size.",
            )
            parser.add_argument(
                "--maxerr",
                type=float,
                default=1e-11,
                help="Maximum error tolerance for Newton solver.",
            )
            parser.add_argument(
                "--point_charge",
                action="store_true",
                help="Enable point charge at specified position.",
            )
            parser.add_argument(
                "--point_charge_z",
                type=float,
                default=-5.0,
                help="Point charge z position in nm (default: -5.0).",
            )
            parser.add_argument(
                "--point_charge_r",
                type=float,
                default=0.0,
                help="Point charge r position in nm (default: 0.0).",
            )
            parser.add_argument(
                "--point_charge_value",
                type=float,
                default=-1.0,
                help="Point charge value in units of elementary charge (default: -1 for single electron).",
            )
            parser.add_argument(
                "--Nc",
                type=float,
                default=0.0,
                help="Effective density of states in conduction band in cm^-3 (default: auto-calculated).",
            )
            parser.add_argument(
                "--Nv",
                type=float,
                default=0.0,
                help="Effective density of states in valence band in cm^-3 (default: auto-calculated).",
            )
            args, unkown = parser.parse_known_args()
            if unkown:
                raise ValueError(f"Unknown arguments: {unkown}")
            args_dict.update(vars(args))
        else:
            args_dict.update(json.loads(JSON_ARGS))

    # Create output directory
    os.makedirs(args_dict["out_dir"], exist_ok=True)

    # Reset root logger handlers (必要: multiprocessing.Poolでワーカーが再利用される場合、
    # basicConfig()は既存のハンドラがあると何もしないため)
    root_logger = logging.getLogger()
    for handler in root_logger.handlers[:]:
        handler.close()
        root_logger.removeHandler(handler)

    logging.basicConfig(
        level=INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        filemode="w",
        filename=os.path.join(args_dict["out_dir"], "main.log"),
    )

    # Also log errors to the file via the root logger's exception hook
    def log_exception(exc_type, exc_value, exc_traceback):
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc_value, exc_traceback)
            return
        logger.error(
            "Uncaught exception", exc_info=(exc_type, exc_value, exc_traceback)
        )

    sys.excepthook = log_exception

    if not args_dict.get("silent", True):
        print("Logging to", os.path.join(args_dict["out_dir"], "main.log"))
    start = datetime.now()
    logger.info(f"Started simulation at {start}")

    if (
        args_dict["model"].lower().startswith("b")
        and args_dict["assume_full_ionization"]
    ):
        logger.warning(
            "Boltzmann model always assumes full ionization; --assume_full_ionization has no effect."
        )

    # Validate DOS mode
    if args_dict["model"].lower().startswith("d"):
        if args_dict.get("dos_csv") is None:
            raise ValueError("--dos_csv is required when using --model DOS")
        if not os.path.exists(args_dict["dos_csv"]):
            raise FileNotFoundError(f"DOS CSV file not found: {args_dict['dos_csv']}")

    # Initialize physical parameters (convert units to m^-3, m^-2)
    phys_params = PhysicalParameters(
        T=args_dict["T"],
        Nd=args_dict["Nd"] * 1e6,  # cm^-3 -> m^-3
        sigma_s=args_dict["sigma_s"] * 1e4,  # cm^-2 -> m^-2
        point_charge_enabled=args_dict["point_charge"],
        point_charge_value=args_dict.get("point_charge_value"),  # type: ignore
        point_charge_z=args_dict.get("point_charge_z"),  # type: ignore
        point_charge_r=args_dict.get("point_charge_r"),  # type: ignore
        Nc=args_dict.get("Nc", 0.0) * 1e6 if args_dict.get("Nc", 0.0) != 0.0 else 0.0,  # cm^-3 -> m^-3, 0.0 なら自動計算
        Nv=args_dict.get("Nv", 0.0) * 1e6 if args_dict.get("Nv", 0.0) != 0.0 else 0.0,  # cm^-3 -> m^-3, 0.0 なら自動計算
    )

    # Calculate Fermi level
    Ef = find_fermi_level(
        phys_params, args_dict["out_dir"], plot=args_dict["plot_fermi"]
    )
    phys_params.Ef = Ef

    # Initialize geometric parameters
    geom_params = GeometricParameters(
        l_sio2=args_dict["l_sio2"],
        tip_radius=args_dict["tip_radius"],
        tip_height=args_dict["tip_height"],
        mesh_scale=args_dict["mesh_scale"],
    )

    V_tip_values = parse_range_input(args_dict["V_tip"])
    # Save parameters to JSON file
    all_params = {
        "physical": asdict(phys_params),
        "geometric": asdict(geom_params),
        "simulation": {
            "V_tips": V_tip_values,
            "model": args_dict["model"],
            "assume_full_ionization": args_dict["assume_full_ionization"],
            "dos_csv": args_dict.get("dos_csv"),
        },
        "args": args_dict,
    }
    with open(os.path.join(args_dict["out_dir"], "parameters.json"), "w") as f:
        json.dump(all_params, f, indent=2)

    # Run FEM simulation
    dos_csv = args_dict.get("dos_csv") if args_dict["model"].lower().startswith("d") else None
    run_fem_simulation(
        phys=phys_params,
        geom=geom_params,
        V_tip_values=V_tip_values,
        out_dir=args_dict["out_dir"],
        Feenstra=(args_dict["model"][0].upper() == "F"),
        assume_full_ionization=args_dict["assume_full_ionization"],
        maxerr=args_dict["maxerr"],
        dos_csv=dos_csv,
    )

    end = datetime.now()
    logger.info(f"Finished simulation at {end}, duration: {end - start}")


if __name__ == "__main__":
    main()
