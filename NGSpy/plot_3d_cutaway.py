#!/usr/bin/env python
"""Generate a 3D cutaway visualisation of the axisymmetric FEM potential."""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from main_fast import GeometricParameters, create_mesh  # noqa: E402

import ngsolve as ng  # noqa: E402
import pyvista as pv  # noqa: E402

# ── Configuration ──────────────────────────────────────────────────────────
DATA_DIR = "outputs/main_sweep/Vtip-8:0:0.5_R40.0_H4.0"
VTIP_SUB = "V_tip_-2.00V"
OUT_IMG = "schematics/fem_3d_cutaway.png"
VIS_R = 100.0  # display radius [nm]
VIS_Z_BOT = -100.0  # bottom of visible sample [nm]
TIP_Z_MAX = 80.0  # clip tip cone at this z [nm]
THETA0, THETA1 = 0.0, 270.0  # arc sweep [deg]


# ── Data loading ───────────────────────────────────────────────────────────


def load_data():
    """Recreate mesh, load potential, extract triangles & materials."""
    with open(os.path.join(DATA_DIR, "parameters.json")) as f:
        params = json.load(f)
    with open(os.path.join(DATA_DIR, "metadata.json")) as f:
        meta = json.load(f)

    gd = params["geometric"]
    V_c = meta["V_c"]

    geom = GeometricParameters(
        l_sio2=gd["l_sio2"],
        tip_radius=gd["tip_radius"],
        tip_height=gd["tip_height"],
        mesh_scale=gd["mesh_scale"],
    )

    print("Generating mesh …")
    ng_mesh = create_mesh(geom)

    u_dl = np.load(os.path.join(DATA_DIR, VTIP_SUB, "u_dimless.npy"))
    u_V = u_dl * V_c

    # NGSolve GridFunction for arbitrary-point evaluation
    fes = ng.H1(ng_mesh, order=1)
    u_gf = ng.GridFunction(fes)
    u_gf.vec.FV().NumPy()[:] = u_dl

    # Vertices (r, z) – dimensionless with L_c = 1 nm → values in nm
    pts = np.array([[p[0], p[1]] for p in ng_mesh.ngmesh.Points()])

    tris, mids = [], []
    for el in ng_mesh.ngmesh.Elements2D():
        tris.append([v.nr - 1 for v in el.vertices])
        mids.append(el.index)  # 1-based material index

    tris = np.array(tris, dtype=np.int64)
    mids = np.array(mids)
    mnames = list(ng_mesh.GetMaterials())  # ['sic', 'sio2', 'vac']

    assert len(u_V) == len(pts), "DOF count != vertex count"
    return pts, tris, mids, mnames, u_V, geom, ng_mesh, u_gf, V_c


# ── Cross-section faces ───────────────────────────────────────────────────


def build_face(pts, tris, mids, mnames, u_V, theta_deg, vis_r, z_bot):
    """PolyData for a cross-section at angle *theta_deg* (SiC+SiO2, smooth clip)."""
    # Select only SiC + SiO2 elements (no radius/z pre-filter)
    solid = np.array([mnames[m - 1] in ("sic", "sio2") for m in mids])
    sel = tris[solid]
    if len(sel) == 0:
        return None

    th = np.radians(theta_deg)
    r, z = pts[:, 0], pts[:, 1]
    pts3 = np.column_stack([r * np.cos(th), r * np.sin(th), z])

    faces = np.column_stack([np.full(len(sel), 3), sel]).ravel()
    pd = pv.PolyData(pts3, faces=faces)
    pd.point_data["potential"] = u_V

    # Smooth cylindrical clip at r = vis_r
    pd.point_data["_r"] = np.sqrt(pd.points[:, 0] ** 2 + pd.points[:, 1] ** 2)
    pd = pd.clip_scalar(scalars="_r", value=vis_r)

    # Smooth z-plane clip at z = z_bot
    pd.point_data["_z"] = pd.points[:, 2].copy()
    pd = pd.clip_scalar(scalars="_z", value=z_bot, invert=False)

    return pd


# ── 270° arc surfaces ─────────────────────────────────────────────────────


def make_cylinder(radius, z0, z1, th0, th1, nth=80, nz=2):
    """Cylindrical side surface (270° arc)."""
    th = np.linspace(np.radians(th0), np.radians(th1), nth)
    zz = np.linspace(z0, z1, nz)
    TH, ZZ = np.meshgrid(th, zz)
    X = radius * np.cos(TH)
    Y = radius * np.sin(TH)
    return pv.StructuredGrid(X, Y, ZZ)


def make_disk(r_max, z_val, th0, th1, nth=80, nr=20):
    """Disk (annular sector) at height z_val."""
    th = np.linspace(np.radians(th0), np.radians(th1), nth)
    rr = np.linspace(0, r_max, nr)
    RR, TH = np.meshgrid(rr, th, indexing="ij")
    X = RR * np.cos(TH)
    Y = RR * np.sin(TH)
    Z = np.full_like(X, z_val)
    return pv.StructuredGrid(X, Y, Z)


# ── z=0 potential disk ────────────────────────────────────────────────────


def make_potential_disk(ng_mesh, u_gf, V_c, r_max, z_val, th0, th1, nr=60, nth=80):
    """270° disk at z=z_val coloured by potential (evaluated via NGSolve)."""
    r_vals = np.linspace(0.1, r_max, nr)
    th_vals = np.linspace(np.radians(th0), np.radians(th1), nth)

    # Evaluate potential along r (axisymmetric → same for all θ)
    u_r = np.zeros(nr)
    for i, r in enumerate(r_vals):
        try:
            u_r[i] = u_gf(ng_mesh(r, z_val)) * V_c
        except Exception:
            u_r[i] = 0.0

    RR, TH = np.meshgrid(r_vals, th_vals, indexing="ij")
    X = RR * np.cos(TH)
    Y = RR * np.sin(TH)
    Z = np.full_like(X, z_val)

    grid = pv.StructuredGrid(X, Y, Z)
    pot = np.outer(u_r, np.ones(nth))
    grid.point_data["potential"] = pot.ravel(order="F")
    return grid


# ── Tip surface ───────────────────────────────────────────────────────────


def _tip_profile(geom, z_max, nprof=100):
    """Return (profile_r, profile_z) arrays for the tip cross-section."""
    tip_z = geom.tip_height
    tip_r = geom.tip_radius
    arc_ang = np.radians(75)

    # Arc
    n_arc = nprof * 2 // 3
    angles = np.linspace(0, arc_ang, n_arc)
    ar = tip_r * np.sin(angles)
    az = tip_z + tip_r * (1.0 - np.cos(angles))

    # Cone
    r_end = tip_r * np.sin(arc_ang)
    z_end = tip_z + tip_r * (1.0 - np.cos(arc_ang))
    z_lim = min(geom.l_vac, z_max)
    r_lim = r_end + (z_lim - z_end) / np.tan(arc_ang)

    n_line = nprof - n_arc
    t = np.linspace(0, 1, n_line + 1)[1:]
    lr = r_end + (r_lim - r_end) * t
    lz = z_end + (z_lim - z_end) * t

    return np.concatenate([ar, lr]), np.concatenate([az, lz])


def make_tip_shell(geom, th0, th1, z_max, nth=80, nprof=100):
    """Outer shell of the tip (270° surface of revolution)."""
    pr, pz = _tip_profile(geom, z_max, nprof)
    th = np.linspace(np.radians(th0), np.radians(th1), nth)
    RR, TH = np.meshgrid(pr, th, indexing="ij")
    ZZ = np.meshgrid(pz, th, indexing="ij")[0]
    return pv.StructuredGrid(RR * np.cos(TH), RR * np.sin(TH), ZZ)


def make_tip_cap(geom, theta_deg, z_max, nprof=100, nv=10):
    """Filled cross-section (cut face) of the tip at a single angle."""
    pr, pz = _tip_profile(geom, z_max, nprof)
    th = np.radians(theta_deg)

    # Parametrise (profile_index, v) where v goes from 0 (z-axis) to 1 (profile)
    v = np.linspace(0, 1, nv)
    R2d = np.outer(pr, v)  # shape (nprof, nv)
    Z2d = np.outer(pz, np.ones(nv))

    X = R2d * np.cos(th)
    Y = R2d * np.sin(th)
    return pv.StructuredGrid(X, Y, Z2d)


def make_tip_top_cap(geom, th0, th1, z_max, nth=80):
    """Disk cap at the top of the clipped tip cone."""
    pr, pz = _tip_profile(geom, z_max)
    r_top = pr[-1]
    z_top = pz[-1]
    return make_disk(r_top, z_top, th0, th1, nth=nth, nr=10)


# ── Main ──────────────────────────────────────────────────────────────────


def main():
    os.makedirs(os.path.dirname(OUT_IMG), exist_ok=True)

    pts, tris, mids, mnames, u_V, geom, ng_mesh, u_gf, V_c = load_data()

    l_sio2 = geom.l_sio2
    z_sic_bot = VIS_Z_BOT  # -100
    z_sio2_bot = -l_sio2  # -5
    z_sio2_top = 0.0

    # ── Cross-section faces ──
    print("Building cross-section faces …")
    face1 = build_face(pts, tris, mids, mnames, u_V, THETA0, VIS_R, VIS_Z_BOT)
    face2 = build_face(pts, tris, mids, mnames, u_V, THETA1, VIS_R, VIS_Z_BOT)

    # Colour range from clipped face data
    pot1 = face1.point_data["potential"]
    pot2 = face2.point_data["potential"]
    clim = [float(min(pot1.min(), pot2.min())), float(max(pot1.max(), pot2.max()))]

    # ── z=0 potential disk ──
    print("Building z=0 potential surface …")
    z0_disk = make_potential_disk(ng_mesh, u_gf, V_c, VIS_R, 0.0, THETA0, THETA1)

    # ── 270° arc outer surfaces ──
    print("Building arc surfaces …")
    sic_side = make_cylinder(VIS_R, z_sic_bot, z_sio2_bot, THETA0, THETA1)
    sic_bot = make_disk(VIS_R, z_sic_bot, THETA0, THETA1)
    sio2_side = make_cylinder(VIS_R, z_sio2_bot, z_sio2_top, THETA0, THETA1)

    # ── 3D Tip (solid cutaway) ──
    print("Building tip surface …")
    tip_shell = make_tip_shell(geom, THETA0, THETA1, TIP_Z_MAX)
    tip_cap0 = make_tip_cap(geom, THETA0, TIP_Z_MAX)
    tip_cap270 = make_tip_cap(geom, THETA1, TIP_Z_MAX)
    tip_top_disk = make_tip_top_cap(geom, THETA0, THETA1, TIP_Z_MAX)

    # ── Plotter ──
    print("Rendering …")
    pl = pv.Plotter(off_screen=True, window_size=[3200, 2400])
    pl.set_background("white")

    # Shared kwargs for FEM faces
    face_kw = dict(
        scalars="potential",
        cmap="rainbow_r",
        clim=clim,
        show_edges=False,
        ambient=0.3,
    )
    sbar_kw = dict(
        title="Potential / V",
        color="black",
        vertical=False,
        position_x=0.25,
        position_y=0.03,
        width=0.5,
        height=0.06,
        title_font_size=18,
        label_font_size=14,
        fmt="%.2f",
        n_labels=5,
    )

    pl.add_mesh(face1, **face_kw, scalar_bar_args=sbar_kw)
    pl.add_mesh(face2, **face_kw, show_scalar_bar=False)

    # z=0 potential surface (same colormap, no edges)
    pl.add_mesh(
        z0_disk,
        scalars="potential",
        cmap="rainbow_r",
        clim=clim,
        show_scalar_bar=False,
        ambient=0.3,
    )

    # SiC exterior – semi-transparent light blue
    sic_kw = dict(color="lightblue", opacity=0.3, smooth_shading=True)
    pl.add_mesh(sic_side, **sic_kw)
    pl.add_mesh(sic_bot, **sic_kw)

    # SiO2 exterior – semi-transparent light green
    sio2_kw = dict(color="lightgreen", opacity=0.35, smooth_shading=True)
    pl.add_mesh(sio2_side, **sio2_kw)

    # Tip – metallic silver (shell + two caps + top disk)
    tip_kw = dict(color="silver", specular=0.8, specular_power=30, smooth_shading=True)
    pl.add_mesh(tip_shell, **tip_kw)
    pl.add_mesh(tip_cap0, **tip_kw)
    pl.add_mesh(tip_cap270, **tip_kw)
    pl.add_mesh(tip_top_disk, **tip_kw)

    # Camera (looking into the cutaway opening)
    # Azimuth ≈ 330° (shifted +15° from 315°), smaller zenith for more top-down
    cam_d = 550
    azim = np.radians(330)  # 315° + 15°
    zenith = np.radians(70)  # smaller → more top-down
    pl.camera_position = [
        (
            cam_d * np.sin(zenith) * np.cos(azim),
            cam_d * np.sin(zenith) * np.sin(azim),
            cam_d * np.cos(zenith),
        ),
        (0, 0, -40),
        (0, 0, 1),
    ]

    pl.screenshot(OUT_IMG, transparent_background=False)
    print(f"Saved → {OUT_IMG}")


if __name__ == "__main__":
    main()
