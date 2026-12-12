#!/usr/bin/env python3
"""
High-precision Gaia DR3 Astrometric Plate-Solver for NASA Roman First Images.
Uses official NASA center (RA, Dec) + FOV as initial prior, detects bright point
sources in each full-res mosaic, pulls bright Gaia DR3 stars via ESA TAP, and solves
exact tangent-plane WCS (rotation PA, pixel scale, CRPIX, CRVAL, affine CD matrix)
via angle-invariant RANSAC + least-squares refinement.
"""

from __future__ import annotations

import json
import math
import os
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy import ndimage, spatial

Image.MAX_IMAGE_PIXELS = None

BASE = Path(os.environ.get("GPUTELESCOPE_WORK", "./work"))
IMG_DIR = BASE / "images"
VAL_DIR = BASE / "validation"
VAL_DIR.mkdir(parents=True, exist_ok=True)

# Official NASA/STScI metadata scraped from science.nasa.gov/asset/roman/*
MOSAICS = {
    "fornax-a": {
        "file": IMG_DIR / "fornax-a-full.jpg",
        "ra_deg": (3 + 22/60 + 41.7/3600) * 15.0,   # 50.67375
        "dec_deg": -(37 + 12/60 + 30.0/3600),        # -37.20833
        "fov_w_arcmin": 55.0,
        "fov_h_arcmin": 37.0,
        "gaia_gmax": 14.2,
    },
    "lmc-core": {
        "file": IMG_DIR / "large-magellanic-cloud-full.jpg",
        "ra_deg": (5 + 26/60 + 41.19/3600) * 15.0,   # 81.671625
        "dec_deg": -(69 + 11/60 + 9.15/3600),        # -69.185875
        "fov_w_arcmin": 96.0,
        "fov_h_arcmin": 57.0,
        "gaia_gmax": 12.0,
    },
    "abell-3128": {
        "file": IMG_DIR / "abell-3128-full.jpg",
        "ra_deg": (3 + 30/60 + 0.0/3600) * 15.0,     # 52.5000
        "dec_deg": -(52 + 35/60 + 46.0/3600),        # -52.59611
        "fov_w_arcmin": 56.83,
        "fov_h_arcmin": 38.50,
        "gaia_gmax": 14.5,
    },
    "galactic-center": {
        "file": IMG_DIR / "galactic-center-full.jpg",
        "ra_deg": (17 + 45/60 + 40.04/3600) * 15.0,  # 266.41683
        "dec_deg": -(29 + 0/60 + 28.10/3600),        # -29.00781
        "fov_w_arcmin": 182.0,
        "fov_h_arcmin": 201.0,
        "gaia_gmax": 9.4,
    },
}


def gnomonic_project(ra_deg: np.ndarray, dec_deg: np.ndarray, ra0: float, dec0: float) -> tuple[np.ndarray, np.ndarray]:
    """Standard TAN (gnomonic) projection -> (xi, eta) in arcminutes (East=+xi, North=+eta)."""
    ra = np.radians(ra_deg)
    dec = np.radians(dec_deg)
    r0 = math.radians(ra0)
    d0 = math.radians(dec0)
    dra = ra - r0
    cos_c = np.sin(d0) * np.sin(dec) + np.cos(d0) * np.cos(dec) * np.cos(dra)
    xi = np.degrees(np.cos(dec) * np.sin(dra) / cos_c) * 60.0
    eta = np.degrees((np.cos(d0) * np.sin(dec) - np.sin(d0) * np.cos(dec) * np.cos(dra)) / cos_c) * 60.0
    return xi, eta


def gnomonic_deproject(xi_arcmin: np.ndarray, eta_arcmin: np.ndarray, ra0: float, dec0: float) -> tuple[np.ndarray, np.ndarray]:
    """Inverse TAN projection: (xi, eta) in arcminutes -> (ra_deg, dec_deg)."""
    xi = np.radians(xi_arcmin / 60.0)
    eta = np.radians(eta_arcmin / 60.0)
    r0 = math.radians(ra0)
    d0 = math.radians(dec0)
    rho = np.hypot(xi, eta)
    c = np.arctan(rho)
    sin_c = np.sin(c)
    cos_c = np.cos(c)
    with np.errstate(divide="ignore", invalid="ignore"):
        dec = np.arcsin(np.where(rho > 0, cos_c * math.sin(d0) + (eta * sin_c * math.cos(d0)) / rho, math.sin(d0)))
        ra = r0 + np.arctan2(xi * sin_c, rho * math.cos(d0) * cos_c - eta * math.sin(d0) * sin_c)
    return np.degrees(ra) % 360.0, np.degrees(dec)


def query_gaia_bright(ra0: float, dec0: float, radius_deg: float, gmax: float, top_n: int = 2000) -> list[dict[str, float]]:
    d_dec = radius_deg
    d_ra = radius_deg / max(math.cos(math.radians(dec0)), 0.15)
    adql = (
        f"SELECT TOP {top_n} source_id, ra, dec, phot_g_mean_mag "
        f"FROM gaiadr3.gaia_source "
        f"WHERE ra BETWEEN {ra0 - d_ra:.5f} AND {ra0 + d_ra:.5f} "
        f"AND dec BETWEEN {dec0 - d_dec:.5f} AND {dec0 + d_dec:.5f} "
        f"AND phot_g_mean_mag < {gmax:.2f}"
    )
    data = urllib.parse.urlencode({"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json", "QUERY": adql}).encode()
    req = urllib.request.Request("https://gea.esac.esa.int/tap-server/tap/sync", data=data, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=45) as r:
        res = json.loads(r.read().decode("utf-8", errors="ignore"))
    rows = [{"source_id": row[0], "ra": float(row[1]), "dec": float(row[2]), "gmag": float(row[3])} for row in res.get("data", [])]
    rows.sort(key=lambda x: x["gmag"])
    print(f"    Gaia query returned {len(rows)} stars (G<{gmax}); keeping brightest 250")
    return rows[:250]


def detect_bright_stars(img_path: Path, max_side: int = 2400, top_n: int = 180) -> tuple[np.ndarray, tuple[int, int], float]:
    """Detect bright compact point sources (returns normalized fractional coords (fx, fy) in [0,1])."""
    with Image.open(img_path) as im:
        ow, oh = im.size
        sc = min(1.0, max_side / max(ow, oh))
        w, h = int(ow * sc), int(oh * sc)
        work = im.convert("RGB").resize((w, h), Image.Resampling.LANCZOS)
    arr = np.asarray(work, dtype=np.float32) / 255.0
    lum = 0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]
    valid = ndimage.binary_erosion(arr.sum(axis=2) > 0.02, iterations=12)

    # Compact star filter: sharp peak minus wide background -> rejects diffuse galaxy cores!
    s_small = ndimage.gaussian_filter(lum, sigma=1.8)
    s_wide = ndimage.gaussian_filter(lum, sigma=12.0)
    star_sig = (s_small - 0.85 * s_wide) * valid

    # Also detect saturated bright star cores directly (even with diffraction spikes!)
    sat = (lum > 0.85) & valid
    lbl, nf = ndimage.label(sat)
    pts = []
    if nf > 0:
        coms = ndimage.center_of_mass(lum, lbl, range(1, nf + 1))
        sums = ndimage.sum(lum, lbl, range(1, nf + 1))
        for (cy, cx), flux in zip(coms, sums):
            if 2.0 <= flux <= 4500.0:
                pts.append((float(cx) / w, float(cy) / h, float(flux) + 100.0))

    # Add top local peaks from star_sig
    pks = (star_sig == ndimage.maximum_filter(star_sig, size=21)) & (star_sig > np.percentile(star_sig[valid], 99.6))
    py, px = np.where(pks)
    for y, x in zip(py, px):
        fx, fy = float(x) / w, float(y) / h
        if any(math.hypot(fx - p[0], fy - p[1]) < 0.008 for p in pts):
            continue
        pts.append((fx, fy, float(star_sig[y, x])))

    pts.sort(key=lambda t: t[2], reverse=True)
    pts = pts[:top_n]
    return np.array([[p[0], p[1]] for p in pts], dtype=np.float64), (ow, oh), sc


def solve_wcs(slug: str, cfg: dict[str, Any]) -> dict[str, Any]:
    stars_frac, (ow, oh), _ = detect_bright_stars(cfg["file"], max_side=2400, top_n=180)
    ra0, dec0 = cfg["ra_deg"], cfg["dec_deg"]
    fov_w, fov_h = cfg["fov_w_arcmin"], cfg["fov_h_arcmin"]
    radius_deg = math.hypot(fov_w, fov_h) / 120.0 * 1.15

    gaia = query_gaia_bright(ra0, dec0, radius_deg, cfg["gaia_gmax"], top_n=2500)
    g_ra = np.array([g["ra"] for g in gaia])
    g_dec = np.array([g["dec"] for g in gaia])
    g_xi, g_eta = gnomonic_project(g_ra, g_dec, ra0, dec0)  # arcmin (East=+xi, North=+eta)
    g_pts = np.column_stack([g_xi, g_eta])

    # Image star coordinates in approximate arcmin centered at (0.5, 0.5)
    # Standard astronomical image has East LEFT (-x) and North UP (-y), rotated by PA!
    img_x_am = -(stars_frac[:, 0] - 0.5) * fov_w
    img_y_am = -(stars_frac[:, 1] - 0.5) * fov_h
    img_pts = np.column_stack([img_x_am, img_y_am])

    # Coarse grid search over rotation PA in [0, 360) deg (step 1.0 deg) & scale factor in [0.90, 1.10]
    # using pairwise vector voting / translation histogram between brightest 35 img stars and brightest 60 Gaia stars!
    g_tree = spatial.cKDTree(g_pts)
    best_inliers = -1
    best_params = None

    top_img = img_pts[:40]
    top_gaia = g_pts[:70]

    max_shift = max(16.0, 0.35 * max(fov_w, fov_h))
    bin_am = max(0.8, 0.012 * max(fov_w, fov_h))
    match_tol = max(0.9, 0.015 * max(fov_w, fov_h))

    for flip in (1.0, -1.0):  # normal sky parity (+1) or flipped (-1)
        for pa_deg in np.arange(0.0, 360.0, 1.5):
            rad = math.radians(pa_deg)
            c, s = math.cos(rad), math.sin(rad)
            R = np.array([[c * flip, -s], [s * flip, c]])
            rot = top_img @ R.T
            # Compute all pairwise shift candidates (g - rot) for brightest 28 x 55
            diffs = top_gaia[:55, None, :] - rot[None, :28, :]
            diffs = diffs.reshape(-1, 2)
            m_shift = (np.abs(diffs[:, 0]) < max_shift) & (np.abs(diffs[:, 1]) < max_shift)
            diffs = diffs[m_shift]
            if len(diffs) == 0:
                continue
            bx = np.round(diffs[:, 0] / bin_am).astype(int)
            by = np.round(diffs[:, 1] / bin_am).astype(int)
            keys = bx * 100000 + by
            uniq, counts = np.unique(keys, return_counts=True)
            k_best = uniq[np.argmax(counts)]
            if counts.max() < 4:
                continue
            sel = keys == k_best
            shift = np.median(diffs[sel], axis=0)
            pred = (img_pts @ R.T) + shift
            dists, _ = g_tree.query(pred)
            n_in = int((dists < match_tol).sum())
            if n_in > best_inliers:
                best_inliers = n_in
                best_params = (flip, pa_deg, shift)

    # Fine refinement around best_params (0.2 deg steps + scale in [0.92, 1.08])
    flip0, pa0, sh0 = best_params
    for pa_deg in np.arange(pa0 - 3.0, pa0 + 3.1, 0.25):
        rad = math.radians(pa_deg)
        c, s = math.cos(rad), math.sin(rad)
        R = np.array([[c * flip0, -s], [s * flip0, c]])
        for sc in np.arange(0.92, 1.085, 0.01):
            pred = (img_pts * sc) @ R.T + sh0
            dists, idx = g_tree.query(pred)
            inliers = dists < 0.65
            n_in = int(inliers.sum())
            if n_in > best_inliers:
                best_inliers = n_in
                best_params = (flip0, pa_deg, sh0, sc)

    if len(best_params) == 3:
        flip0, pa0, sh0 = best_params
        sc0 = 1.0
    else:
        flip0, pa0, sh0, sc0 = best_params

    # Iterative least-squares 2D affine fit directly from fractional pixel (fx, fy) -> tangent (xi, eta) in arcmin!
    rad = math.radians(pa0)
    c, s = math.cos(rad), math.sin(rad)
    R = np.array([[c * flip0, -s], [s * flip0, c]])
    pred = (img_pts * sc0) @ R.T + sh0

    # Design matrix A = [fx, fy, 1]
    A_all = np.column_stack([stars_frac[:, 0], stars_frac[:, 1], np.ones(len(stars_frac))])
    coef_xi, coef_eta = None, None

    for tol_arcmin in (max(1.2, 0.015 * max(fov_w, fov_h)), 0.6, 0.25, 0.12):
        dists, idx = g_tree.query(pred)
        mask = dists < tol_arcmin
        if mask.sum() < 6:
            break
        A = A_all[mask]
        coef_xi, _, _, _ = np.linalg.lstsq(A, g_xi[idx[mask]], rcond=None)
        coef_eta, _, _, _ = np.linalg.lstsq(A, g_eta[idx[mask]], rcond=None)
        pred = np.column_stack([A_all @ coef_xi, A_all @ coef_eta])

    # Final residuals in arcseconds!
    dists, idx = g_tree.query(pred)
    final_mask = dists < 0.20  # < 12 arcsec
    n_matched = int(final_mask.sum())
    rms_arcsec = float(np.sqrt(np.mean((dists[final_mask] * 60.0) ** 2))) if n_matched > 0 else 999.0
    med_arcsec = float(np.median(dists[final_mask] * 60.0)) if n_matched > 0 else 999.0

    # Compute pixel scale & North PA from affine matrix
    # d(xi, eta)/d(px_x) = (coef_xi[0]/ow, coef_eta[0]/ow) in arcmin/px
    dxi_dx = coef_xi[0] * 60.0 / ow
    deta_dx = coef_eta[0] * 60.0 / ow
    dxi_dy = coef_xi[1] * 60.0 / oh
    deta_dy = coef_eta[1] * 60.0 / oh
    pix_scale_x = math.hypot(dxi_dx, deta_dx)
    pix_scale_y = math.hypot(dxi_dy, deta_dy)
    north_pa_deg = math.degrees(math.atan2(-dxi_dy, -deta_dy)) % 360.0

    # Center RA/Dec of exact pixel (0.5, 0.5)
    c_xi = float(coef_xi[0] * 0.5 + coef_xi[1] * 0.5 + coef_xi[2])
    c_eta = float(coef_eta[0] * 0.5 + coef_eta[1] * 0.5 + coef_eta[2])
    c_ra, c_dec = gnomonic_deproject(np.array([c_xi]), np.array([c_eta]), ra0, dec0)

    print(
        f"[WCS] {slug:16s} | matched={n_matched:3d} Gaia DR3 stars | RMS={rms_arcsec:4.2f}\" (med={med_arcsec:4.2f}\") | "
        f"scale={pix_scale_x:.4f}\"/px | North PA={north_pa_deg:5.1f}° | center=({c_ra[0]:.5f}, {c_dec[0]:.5f})"
    )
    return {
        "slug": slug,
        "image_size": [ow, oh],
        "tan_ra0": ra0,
        "tan_dec0": dec0,
        "coef_xi": [float(x) for x in coef_xi],
        "coef_eta": [float(x) for x in coef_eta],
        "n_gaia_matched": n_matched,
        "rms_arcsec": round(rms_arcsec, 3),
        "median_err_arcsec": round(med_arcsec, 3),
        "pixel_scale_arcsec": round(pix_scale_x, 4),
        "north_pa_deg": round(north_pa_deg, 2),
        "solved_center_ra": round(float(c_ra[0]), 6),
        "solved_center_dec": round(float(c_dec[0]), 6),
    }


def main() -> None:
    solutions = {}
    for slug, cfg in MOSAICS.items():
        solutions[slug] = solve_wcs(slug, cfg)
    out_p = VAL_DIR / "wcs_gaia_solutions.json"
    out_p.write_text(json.dumps(solutions, indent=2))
    print(f"\nSaved verified Gaia DR3 WCS solutions -> {out_p}")


if __name__ == "__main__":
    main()
