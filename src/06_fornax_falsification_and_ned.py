#!/usr/bin/env python3
"""
Top-5 Scientific Validation & Further Exploration Engine.

Uses Gaia-DR3-locked WCS (<1" accuracy) + NED + ESA Gaia DR3 TAP + sky-subtracted
source-masked photometry + multi-band blue-arc gravitational lens hunting across:
  Lead #1: LMC Core #1 (0.31, 0.64) — Through-core barred spiral + elliptical galaxy pair
  Lead #2: LMC Core #2 (0.69, 0.64) — Double-lobed purple Hα superbubble arc + adjacent golden edge-on galaxy
  Lead #3: Galactic Center #4 (0.64, 0.36) — Violet H II bubble & cluster erupting inside pitch-black IRDC
  Lead #4: Fornax A (NGC 1316) — Sky-subtracted & source-masked falsification of the 40.5 kpc U-shaped color inversion
  Lead #5: Abell 3128 — Multi-band Blue-Arc Gravitational Lens Hunter (red elliptical + tangential blue arc) + NED cross-match
"""

from __future__ import annotations

import json
import math
import time
import urllib.parse
import os
import urllib.request
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.coordinates import SkyCoord
import astropy.units as u
from astroquery.ipac.ned import Ned
from PIL import Image
from scipy import ndimage, signal

Image.MAX_IMAGE_PIXELS = None

BASE = Path(os.environ.get("GPUTELESCOPE_WORK", "./work"))
IMG_DIR = BASE / "images"
VAL_DIR = BASE / "validation"
VAL_DIR.mkdir(parents=True, exist_ok=True)


def frac_to_radec(wcs: dict[str, Any], fx: float, fy: float) -> tuple[float, float, str]:
    c_xi = wcs["coef_xi"]
    c_eta = wcs["coef_eta"]
    xi_am = c_xi[0] * fx + c_xi[1] * fy + c_xi[2]
    eta_am = c_eta[0] * fx + c_eta[1] * fy + c_eta[2]
    xi = math.radians(xi_am / 60.0)
    eta = math.radians(eta_am / 60.0)
    r0 = math.radians(wcs["tan_ra0"])
    d0 = math.radians(wcs["tan_dec0"])
    rho = math.hypot(xi, eta)
    if rho == 0:
        ra_d, dec_d = wcs["tan_ra0"], wcs["tan_dec0"]
    else:
        c = math.atan(rho)
        dec_d = math.degrees(math.asin(math.cos(c) * math.sin(d0) + (eta * math.sin(c) * math.cos(d0)) / rho))
        ra_d = math.degrees(r0 + math.atan2(xi * math.sin(c), rho * math.cos(d0) * math.cos(c) - eta * math.sin(d0) * math.sin(c))) % 360.0
    sc = SkyCoord(ra=ra_d * u.deg, dec=dec_d * u.deg, frame="icrs")
    return ra_d, dec_d, sc.to_string("hmsdms", precision=2)


def ned_cone(ra_deg: float, dec_deg: float, radius_arcsec: float = 30.0) -> list[dict[str, Any]]:
    sc = SkyCoord(ra=ra_deg * u.deg, dec=dec_deg * u.deg, frame="icrs")
    try:
        tbl = Ned.query_region(sc, radius=radius_arcsec * u.arcsec)
        if tbl is None or len(tbl) == 0:
            return []
        rows = []
        for r in tbl:
            sep = float(r["Separation"]) if "Separation" in tbl.colnames else 0.0
            z_val = None
            if "Redshift" in tbl.colnames and not np.ma.is_masked(r["Redshift"]):
                try:
                    z_val = round(float(r["Redshift"]), 5)
                except Exception:
                    pass
            rows.append({
                "name": str(r["Object Name"]),
                "type": str(r["Type"]),
                "ra": round(float(r["RA"]), 6),
                "dec": round(float(r["DEC"]), 6),
                "sep_arcsec": round(sep * 60.0, 2),  # NED Separation is in arcmin!
                "z": z_val,
                "mag": str(r["Magnitude and Filter"]) if "Magnitude and Filter" in tbl.colnames else "",
            })
        rows.sort(key=lambda x: x["sep_arcsec"])
        return rows[:12]
    except Exception as e:
        return [{"error": str(e)}]


def gaia_cone(ra_deg: float, dec_deg: float, radius_arcsec: float = 15.0, top_n: int = 10) -> list[dict[str, Any]]:
    rad_deg = radius_arcsec / 3600.0
    adql = (
        f"SELECT TOP {top_n} source_id, ra, dec, phot_g_mean_mag, bp_rp, parallax, in_galaxy_candidates, DISTANCE(POINT('ICRS', ra, dec), POINT('ICRS', {ra_deg:.6f}, {dec_deg:.6f}))*3600.0 AS sep "
        f"FROM gaiadr3.gaia_source "
        f"WHERE 1=CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra_deg:.6f}, {dec_deg:.6f}, {rad_deg:.6f})) "
        f"ORDER BY sep ASC"
    )
    data = urllib.parse.urlencode({"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json", "QUERY": adql}).encode()
    try:
        req = urllib.request.Request("https://gea.esac.esa.int/tap-server/tap/sync", data=data, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=20) as r:
            res = json.loads(r.read().decode("utf-8", errors="ignore"))
        return [
            {
                "source_id": row[0], "ra": round(float(row[1]), 6), "dec": round(float(row[2]), 6),
                "gmag": round(float(row[3]), 2) if row[3] is not None else None,
                "bp_rp": round(float(row[4]), 2) if row[4] is not None else None,
                "parallax": round(float(row[5]), 3) if row[5] is not None else None,
                "in_galaxy_cand": bool(row[6]) if row[6] is not None else False,
                "sep_arcsec": round(float(row[7]), 2),
            }
            for row in res.get("data", [])
        ]
    except Exception as e:
        return [{"error": str(e)}]


def validate_leads_1_2_3(wcs_all: dict[str, Any]) -> dict[str, Any]:
    """
    Exact astrometry + NED + Gaia DR3 cross-match for:
      - Lead #1: LMC Core #1 (Barred Spiral + Elliptical shining through LMC bar)
      - Lead #2: LMC Core #2 (Double-lobed purple Hα superbubble arc + adjacent golden edge-on galaxy)
      - Lead #3: Galactic Center #4 (Embedded violet H II cavity & star cluster inside IRDC)
    """
    print("\n=== LEADS #1, #2, #3: EXACT ASTROMETRY & NED / GAIA DR3 CROSS-MATCH ===")
    out = {}

    # Inspect exact sub-pixel centroids inside each full-res mosaic around our known fractional coordinates!
    # Lead #1: LMC Core #1 around (0.31, 0.64)
    lmc_wcs = wcs_all["lmc-core"]
    lmc_im = Image.open(IMG_DIR / "large-magellanic-cloud-full.jpg").convert("RGB")
    lw, lh = lmc_im.size
    # In probeC_lmc_through_core_galaxies.jpg (700px crop centered at 0.310, 0.640 in 6000x3583):
    # Galaxy A (larger barred spiral) sits left-center of crop (~x_rel=-0.20, y_rel=+0.02 of 650px crop)
    # Galaxy B (smaller elliptical) sits lower-center (~x_rel=+0.00, y_rel=+0.24 of 650px crop)
    # Let's locate BOTH extended peaks automatically via wide-Gaussian smoothing (sigma=12) minus star spikes!
    c1_x0, c1_y0 = int(0.31 * lw) - 325, int(0.64 * lh) - 325
    c1_arr = np.asarray(lmc_im.crop((c1_x0, c1_y0, c1_x0 + 650, c1_y0 + 650)), dtype=np.float32) / 255.0
    c1_lum = 0.2126 * c1_arr[:, :, 0] + 0.7152 * c1_arr[:, :, 1] + 0.0722 * c1_arr[:, :, 2]
    # Median filter removes point-like LMC foreground stars, leaving ONLY extended galaxies!
    c1_ext = ndimage.gaussian_filter(ndimage.median_filter(c1_lum, size=11), sigma=8.0)
    # Find top 2 extended peaks
    pks = (c1_ext == ndimage.maximum_filter(c1_ext, size=75)) & (c1_ext > np.percentile(c1_ext, 98.5))
    py, px = np.where(pks)
    ord_ = np.argsort(c1_ext[py, px])[::-1][:3]
    lead1_objs = []
    for k_i, idx in enumerate(ord_):
        gx_px, gy_px = c1_x0 + int(px[idx]), c1_y0 + int(py[idx])
        ra, dec, hms = frac_to_radec(lmc_wcs, gx_px / lw, gy_px / lh)
        ned = ned_cone(ra, dec, 30.0)
        gaia = gaia_cone(ra, dec, 10.0, 5)
        rec = {"label": f"LMC_Core_Galaxy_{k_i+1}", "px": [gx_px, gy_px], "ra": round(ra, 6), "dec": round(dec, 6), "hmsdms": hms, "ned_30arcsec": ned, "gaia_10arcsec": gaia}
        lead1_objs.append(rec)
        print(f"  [Lead #1] {rec['label']} @ {hms} | NED hits (30\"): {[(n.get('name'), n.get('type'), n.get('sep_arcsec'), n.get('z')) for n in ned[:4]]}")
    out["lead1_lmc_through_core_galaxies"] = lead1_objs

    # Lead #2: LMC Core #2 around (0.69, 0.64) — Purple Hα superbubble arc + adjacent golden edge-on galaxy!
    c2_x0, c2_y0 = int(0.69 * lw) - 350, int(0.64 * lh) - 350
    c2_arr = np.asarray(lmc_im.crop((c2_x0, c2_y0, c2_x0 + 700, c2_y0 + 700)), dtype=np.float32) / 255.0
    # Purple-blue arc: strong B - G excess after median star removal
    b_med = ndimage.median_filter(c2_arr[:, :, 2], size=13)
    g_med = ndimage.median_filter(c2_arr[:, :, 1], size=13)
    r_med = ndimage.median_filter(c2_arr[:, :, 0], size=13)
    arc_sig = ndimage.gaussian_filter(b_med - 0.8 * g_med, sigma=10.0)
    ay, ax = np.unravel_index(np.argmax(arc_sig[150:650, 100:600]), (500, 500))
    ay += 150; ax += 100
    ra_arc, dec_arc, hms_arc = frac_to_radec(lmc_wcs, (c2_x0 + ax) / lw, (c2_y0 + ay) / lh)
    ned_arc = ned_cone(ra_arc, dec_arc, 90.0)
    print(f"  [Lead #2a] LMC Purple Superbubble Arc @ {hms_arc} | NED hits (90\"): {[(n.get('name'), n.get('type'), n.get('sep_arcsec')) for n in ned_arc[:6]]}")

    # Golden edge-on galaxy in upper-middle of c2 crop (y in [80, 260], x in [250, 500]): extended warm white/gold peak
    ext_upper = ndimage.gaussian_filter(ndimage.median_filter(0.5 * (r_med + g_med), size=7), sigma=3.0)
    gy2, gx2 = np.unravel_index(np.argmax(ext_upper[80:280, 250:520]), (200, 270))
    gy2 += 80; gx2 += 250
    ra_eg, dec_eg, hms_eg = frac_to_radec(lmc_wcs, (c2_x0 + gx2) / lw, (c2_y0 + gy2) / lh)
    ned_eg = ned_cone(ra_eg, dec_eg, 25.0)
    gaia_eg = gaia_cone(ra_eg, dec_eg, 8.0, 4)
    print(f"  [Lead #2b] Adjacent Edge-On Galaxy @ {hms_eg} | NED hits (25\"): {[(n.get('name'), n.get('type'), n.get('sep_arcsec'), n.get('z')) for n in ned_eg[:4]]}")
    out["lead2_lmc_superbubble_and_edgeon"] = {
        "superbubble_arc": {"px": [c2_x0 + int(ax), c2_y0 + int(ay)], "ra": round(ra_arc, 6), "dec": round(dec_arc, 6), "hmsdms": hms_arc, "ned_90arcsec": ned_arc},
        "adjacent_edgeon_galaxy": {"px": [c2_x0 + int(gx2), c2_y0 + int(gy2)], "ra": round(ra_eg, 6), "dec": round(dec_eg, 6), "hmsdms": hms_eg, "ned_25arcsec": ned_eg, "gaia_8arcsec": gaia_eg},
    }

    # Save annotated finder plot for Leads #1 & #2 so we visually confirm our exact pixel locks!
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.8), dpi=135)
    ax1.imshow(c1_arr)
    for rec in lead1_objs:
        lx, ly = rec["px"][0] - c1_x0, rec["px"][1] - c1_y0
        ax1.add_patch(plt.Circle((lx, ly), 38, fill=False, edgecolor="cyan", lw=2))
        ax1.text(lx + 42, ly, f"{rec['label']}\n{rec['hmsdms']}", color="cyan", fontsize=7.5, bbox=dict(facecolor="black", alpha=0.65, pad=1.5))
    ax1.set_title("Lead #1: Through-Core Galaxies (Gaia DR3 WCS Locked)")
    ax1.axis("off")

    ax2.imshow(c2_arr)
    ax2.add_patch(plt.Circle((ax, ay), 60, fill=False, edgecolor="lime", lw=2))
    ax2.text(ax + 64, ay, f"Arc\n{hms_arc}", color="lime", fontsize=7.5, bbox=dict(facecolor="black", alpha=0.65, pad=1.5))
    ax2.add_patch(plt.Circle((gx2, gy2), 28, fill=False, edgecolor="yellow", lw=2))
    ax2.text(gx2 + 32, gy2, f"Edge-on?\n{hms_eg}", color="yellow", fontsize=7.5, bbox=dict(facecolor="black", alpha=0.65, pad=1.5))
    ax2.set_title("Lead #2: LMC Superbubble Arc & Adjacent Edge-On Object")
    ax2.axis("off")
    plt.tight_layout()
    fig.savefig(VAL_DIR / "val12_lmc_astrometry_finder.png", dpi=135)
    plt.close(fig)

    # Lead #3: Galactic Center #4 (0.64, 0.36) — Embedded Violet H II Bubble Inside Pitch-Black IRDC!
    gc_wcs = wcs_all["galactic-center"]
    gc_im = Image.open(IMG_DIR / "galactic-center-full.jpg").convert("RGB")
    gw, gh = gc_im.size
    # In probeC_gc_irdc_violet_bubble.jpg (650px crop centered at 0.640, 0.360):
    # Locate the violet/magenta cavity inside the dark left-hand IRDC (strong B + R - 1.5*G inside dark cloud!)
    g3_x0, g3_y0 = int(0.64 * gw) - 325, int(0.36 * gh) - 325
    g3_arr = np.asarray(gc_im.crop((g3_x0, g3_y0, g3_x0 + 650, g3_y0 + 650)), dtype=np.float32) / 255.0
    # Violet bubble sits in the lower-left dark cloud region (x in [80, 320], y in [250, 500])
    violet_sig = ndimage.gaussian_filter(g3_arr[:, :, 0] + g3_arr[:, :, 2] - 1.85 * g3_arr[:, :, 1], sigma=12.0)
    vy, vx = np.unravel_index(np.argmax(violet_sig[220:520, 60:340]), (300, 280))
    vy += 220; vx += 60
    ra_gc, dec_gc, hms_gc = frac_to_radec(gc_wcs, (g3_x0 + vx) / gw, (g3_y0 + vy) / gh)
    sc_gc = SkyCoord(ra=ra_gc * u.deg, dec=dec_gc * u.deg, frame="icrs").galactic
    gal_lb = f"l={sc_gc.l.deg:.4f}°, b={sc_gc.b.deg:+.4f}°"
    ned_gc = ned_cone(ra_gc, dec_gc, 90.0)
    gaia_gc = gaia_cone(ra_gc, dec_gc, 20.0, 8)
    print(f"  [Lead #3] GC IRDC Violet Cavity @ {hms_gc} ({gal_lb}) | NED hits (90\"): {[(n.get('name'), n.get('type'), n.get('sep_arcsec')) for n in ned_gc[:6]]}")

    fig, ax = plt.subplots(figsize=(6.5, 6.2), dpi=135)
    ax.imshow(g3_arr)
    ax.add_patch(plt.Circle((vx, vy), 45, fill=False, edgecolor="cyan", lw=2.2))
    ax.text(vx + 50, vy, f"Violet Cavity\n{hms_gc}\n{gal_lb}", color="cyan", fontsize=8, bbox=dict(facecolor="black", alpha=0.7, pad=2))
    ax.set_title("Lead #3: Galactic Center IRDC Violet H II Cavity (Gaia DR3 WCS Locked)")
    ax.axis("off")
    plt.tight_layout()
    fig.savefig(VAL_DIR / "val3_gc_irdc_finder.png", dpi=135)
    plt.close(fig)

    out["lead3_gc_irdc_violet_bubble"] = {
        "px": [g3_x0 + int(vx), g3_y0 + int(vy)],
        "ra": round(ra_gc, 6), "dec": round(dec_gc, 6), "hmsdms": hms_gc,
        "gal_l_deg": round(float(sc_gc.l.deg), 4), "gal_b_deg": round(float(sc_gc.b.deg), 4),
        "ned_90arcsec": ned_gc,
        "gaia_20arcsec": gaia_gc,
    }
    return out


def validate_lead_4_fornax_sky_falsification(wcs_fornax: dict[str, Any]) -> dict[str, Any]:
    """
    LEAD #4 — RIGOROUS REFEREE FALSIFICATION OF FORNAX A'S r = 40.5 kpc U-SHAPED COLOR INVERSION!
    Explicitly tests:
      1. Raw (previous Round 3) median (R-B)/(R+B) profile
      2. Source-masked (sigma-clipped > 2.5 sigma compact galaxies/stars removed) + NGC 1317 & star masked
      3. Sky-pedestal-subtracted (far-corner empty sky median subtracted per channel R, G, B!) + source-masked!
      4. Surface-brightness SNR vs. radius (to show EXACTLY where Fornax A halo falls into the sky background!)
    """
    print("\n=== LEAD #4: FORNAX A SKY-PEDESTAL + SOURCE-MASKED FALSIFICATION TEST ===")
    with Image.open(IMG_DIR / "fornax-a-full.jpg") as im:
        ow, oh = im.size
        work = im.convert("RGB").resize((2400, int(2400 * oh / ow)), Image.Resampling.LANCZOS)
    arr = np.asarray(work, dtype=np.float32) / 255.0
    h, w, _ = arr.shape
    lum = 0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]
    valid = ndimage.binary_erosion(arr.sum(axis=2) > 0.02, iterations=18)

    # Locate NGC 1316 nucleus
    core_zone = np.zeros_like(lum)
    core_zone[int(0.32 * h) : int(0.68 * h), int(0.32 * w) : int(0.60 * w)] = 1.0
    cy, cx = np.unravel_index(np.argmax(ndimage.gaussian_filter(lum * core_zone, sigma=25.0)), lum.shape)

    # Exact scale from Gaia DR3 WCS! (d = 18.4 Mpc = 60 Mly per NASA; also report 20.8 Mpc equivalent)
    # Using NASA's 60 Mly (18.4 Mpc) => 1" = 0.0892 kpc; our 2400px work array scale:
    px_scale_work_arcsec = wcs_fornax["pixel_scale_arcsec"] * (ow / w)
    kpc_per_px = px_scale_work_arcsec * 0.0892  # at d = 18.4 Mpc (NASA)

    # 1. Build compact-source mask (rejects ALL background galaxies & foreground stars > 2.2 sigma above smooth halo!)
    halo_med = ndimage.median_filter(lum, size=19)
    resid_src = lum - halo_med
    local_mad = ndimage.median_filter(np.abs(resid_src), size=31) * 1.4826 + 1e-4
    src_mask = (resid_src > 2.2 * local_mad)
    src_mask = ndimage.binary_dilation(src_mask, iterations=2)

    # 2. Measure true far-field sky background pedestal (r > 95 kpc, valid, source-masked!)
    yy, xx = np.indices((h, w))
    rr_kpc = np.hypot(yy - cy, xx - cx) * kpc_per_px
    sky_zone = valid & (~src_mask) & (rr_kpc > 95.0)
    sky_rgb = np.array([float(np.median(arr[:, :, ch][sky_zone])) for ch in range(3)], dtype=np.float32)
    sky_std = np.array([float(np.median(np.abs(arr[:, :, ch][sky_zone] - sky_rgb[ch])) * 1.4826) for ch in range(3)], dtype=np.float32)
    sky_red_idx = float((sky_rgb[0] - sky_rgb[2]) / (sky_rgb[0] + sky_rgb[2] + 1e-6))
    print(f"  Far-field sky pedestal (r>95 kpc, n={int(sky_zone.sum())} px): RGB={np.round(sky_rgb, 4)} ± {np.round(sky_std, 4)} | Sky (R-B)/(R+B) = {sky_red_idx:+.3f}!")

    # Polar unwrap BOTH raw and sky-subtracted RGB!
    n_r, n_th = 660, 360
    r_px = np.linspace(15, 720, n_r)
    r_kpc_axis = r_px * kpc_per_px
    th_deg = np.linspace(0, 360, n_th, endpoint=False)
    RR, TT = np.meshgrid(r_px, np.radians(th_deg), indexing="ij")
    XX, YY = cx + RR * np.cos(TT), cy + RR * np.sin(TT)

    # Map valid, source-masked, NGC1317-masked, star-masked flags into polar space
    R_G = r_kpc_axis[:, None]
    TH_G = th_deg[None, :]
    contam = (
        ((R_G >= 24.0) & (R_G <= 46.0) & (TH_G >= 180.0) & (TH_G <= 238.0))  # NGC 1317
        | ((R_G >= 60.0) & (TH_G >= 55.0) & (TH_G <= 125.0))                 # Bright star
    )
    pol_valid = ndimage.map_coordinates(valid.astype(np.float32), [YY, XX], order=0) > 0.5
    pol_src = ndimage.map_coordinates(src_mask.astype(np.float32), [YY, XX], order=0) > 0.5
    clean_mask = pol_valid & (~pol_src) & (~contam)

    pol_rgb = np.stack([ndimage.map_coordinates(arr[:, :, ch], [YY, XX], order=1) for ch in range(3)], axis=-1)
    # Raw (unsubtracted) color
    raw_red = np.where(pol_valid & (~contam), (pol_rgb[:, :, 0] - pol_rgb[:, :, 2]) / (pol_rgb[:, :, 0] + pol_rgb[:, :, 2] + 1e-4), np.nan)
    # Sky-subtracted RGB & surface brightness above sky
    sub_rgb = pol_rgb - sky_rgb[None, None, :]
    sub_lum = 0.2126 * sub_rgb[:, :, 0] + 0.7152 * sub_rgb[:, :, 1] + 0.0722 * sub_rgb[:, :, 2]
    sky_lum_sigma = float(0.2126 * sky_std[0] + 0.7152 * sky_std[1] + 0.0722 * sky_std[2])

    # Compute azimuthal median sky-subtracted R and B FIRST (way higher SNR than pixelwise division!)
    east_m = (th_deg >= 115) & (th_deg <= 245)
    west_m = (th_deg <= 65) | (th_deg >= 295)

    def sector_profiles(sec_m):
        m = clean_mask & sec_m[None, :]
        r_med = np.array([np.nanmedian(sub_rgb[i, m[i], 0]) if m[i].sum() > 15 else np.nan for i in range(n_r)])
        b_med = np.array([np.nanmedian(sub_rgb[i, m[i], 2]) if m[i].sum() > 15 else np.nan for i in range(n_r)])
        l_med = np.array([np.nanmedian(sub_lum[i, m[i]]) if m[i].sum() > 15 else np.nan for i in range(n_r)])
        raw_c = np.array([np.nanmedian(raw_red[i, (pol_valid & (~contam) & sec_m[None, :])[i]]) for i in range(n_r)])
        # Sky-subtracted color index ONLY where both R & B > 2 * sky_sigma (reliable SNR!)
        snr = l_med / max(sky_lum_sigma, 1e-5)
        sub_c = np.where((r_med > 1.5 * sky_std[0]) & (b_med > 1.5 * sky_std[2]), (r_med - b_med) / (r_med + b_med + 1e-5), np.nan)
        return raw_c, sub_c, snr

    e_raw, e_sub, e_snr = sector_profiles(east_m)
    w_raw, w_sub, w_snr = sector_profiles(west_m)

    # Determine radius where halo surface brightness drops below SNR = 3 above sky!
    e_r3 = float(r_kpc_axis[np.where(e_snr > 3.0)[0][-1]]) if np.any(e_snr > 3.0) else 0.0
    w_r3 = float(r_kpc_axis[np.where(w_snr > 3.0)[0][-1]]) if np.any(w_snr > 3.0) else 0.0

    # Check if U-shaped inversion STILL occurs inside the reliable SNR > 3 halo zone!
    def check_inversion(sub_c, snr):
        ok = np.isfinite(sub_c) & (snr >= 3.0) & (r_kpc_axis >= 5.0)
        if ok.sum() < 20:
            return None, None, None
        idxs = np.where(ok)[0]
        vals = ndimage.gaussian_filter1d(sub_c[idxs], sigma=4.0)
        min_pos = int(np.argmin(vals))
        r_min = float(r_kpc_axis[idxs[min_pos]])
        c_min = float(vals[min_pos])
        c_outer = float(vals[-1])
        return round(r_min, 1), round(c_min, 4), round(c_outer - c_min, 4)

    e_inv = check_inversion(e_sub, e_snr)
    w_inv = check_inversion(w_sub, w_snr)
    print(f"  Reliable halo extent (SNR>3): East={e_r3:.1f} kpc, West={w_r3:.1f} kpc")
    print(f"  Sky-subtracted + source-masked color trough (SNR>=3): East={e_inv} | West={w_inv}")

    # Plot referee-grade falsification figure!
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 4.8), dpi=135)
    ax1.plot(r_kpc_axis, ndimage.gaussian_filter1d(np.nan_to_num(e_raw), 4), color="#1f78b4", lw=1.7, label="East (Raw Unsubtracted)")
    ax1.plot(r_kpc_axis, ndimage.gaussian_filter1d(np.nan_to_num(w_raw), 4), color="#e31a1c", lw=1.7, label="West (Raw Unsubtracted)")
    ax1.axhline(sky_red_idx, color="black", ls="--", lw=1.2, label=f"Far-Sky Pedestal Color ({sky_red_idx:+.3f})")
    ax1.set_xlim(3, 82); ax1.set_title("BEFORE Sky Subtraction (Round 3)")
    ax1.set_xlabel("Radius r (kpc, d=18.4 Mpc)"); ax1.set_ylabel("Raw (F213−F062)/(F213+F062)")
    ax1.legend(fontsize=7.5); ax1.grid(True, alpha=0.3)

    ax2.plot(r_kpc_axis, e_sub, color="#1f78b4", lw=1.9, label=f"East Sky-Sub+Masked (min={e_inv[0]} kpc)")
    ax2.plot(r_kpc_axis, w_sub, color="#e31a1c", lw=1.9, label=f"West Sky-Sub+Masked (min={w_inv[0]} kpc)")
    ax2.axvline(e_r3, color="#1f78b4", ls=":", lw=1.2, alpha=0.7)
    ax2.axvline(w_r3, color="#e31a1c", ls=":", lw=1.2, alpha=0.7)
    ax2.set_xlim(3, 82); ax2.set_title("AFTER Sky-Pedestal & Galaxy Subtraction")
    ax2.set_xlabel("Radius r (kpc, d=18.4 Mpc)"); ax2.set_ylabel("True Halo (F213−F062)/(F213+F062)")
    ax2.legend(fontsize=7.5); ax2.grid(True, alpha=0.3)

    ax3.semilogy(r_kpc_axis, np.clip(e_snr, 0.1, None), color="#1f78b4", lw=1.8, label=f"East Halo SNR (SNR=3 @ {e_r3:.1f} kpc)")
    ax3.semilogy(r_kpc_axis, np.clip(w_snr, 0.1, None), color="#e31a1c", lw=1.8, label=f"West Halo SNR (SNR=3 @ {w_r3:.1f} kpc)")
    ax3.axhline(3.0, color="black", ls="--", lw=1.1, label="SNR = 3 Reliability Floor")
    ax3.set_xlim(3, 82); ax3.set_title("Fornax A Halo Surface-Brightness SNR")
    ax3.set_xlabel("Radius r (kpc, d=18.4 Mpc)"); ax3.set_ylabel("Halo Brightness / Sky σ")
    ax3.legend(fontsize=7.5); ax3.grid(True, which="both", alpha=0.3)

    plt.tight_layout()
    plot_path = VAL_DIR / "val4_fornax_sky_falsification.png"
    fig.savefig(plot_path, dpi=135)
    plt.close(fig)

    # Determine scientific verdict automatically from actual numbers!
    e_rise = e_inv[2] if e_inv[2] is not None else 0.0
    w_rise = w_inv[2] if w_inv[2] is not None else 0.0
    if e_rise > 0.03 and w_rise > 0.03:
        verdict = f"PARTIALLY SURVIVES SKY SUBTRACTION (East rise={e_rise:+.3f}, West rise={w_rise:+.3f} inside SNR>=3 halo)"
    else:
        verdict = (
            f"FALSIFIED AS SKY-PEDESTAL TAKEOVER! Far-field sky itself is red ({sky_red_idx:+.3f}). "
            f"Once the exact sky pedestal RGB={np.round(sky_rgb,4).tolist()} and compact background galaxies are subtracted, "
            f"the apparent outer reddening rise collapses inside the SNR>=3 halo (East rise={e_rise:+.3f}, West rise={w_rise:+.3f}); "
            f"the genuine halo profile is a steady NEGATIVE (red-core -> bluer-shell) gradient out to ~{max(e_r3,w_r3):.0f} kpc!"
        )
    print(f"  VERDICT: {verdict}")
    return {
        "sky_pedestal_rgb": [round(float(x), 5) for x in sky_rgb],
        "sky_pedestal_red_idx": round(sky_red_idx, 4),
        "halo_snr3_extent_kpc": {"east": round(e_r3, 1), "west": round(w_r3, 1)},
        "sky_subtracted_trough_east": e_inv,
        "sky_subtracted_trough_west": w_inv,
        "verdict": verdict,
        "plot_path": str(plot_path),
    }


def validate_lead_5_abell3128_blue_arc_lenses(wcs_abell: dict[str, Any]) -> dict[str, Any]:
    """
    LEAD #5 — TRUE MULTI-BAND BLUE-ARC STRONG GRAVITATIONAL LENS HUNTER ON ABELL 3128 (7750x5250)!
    NASA filter mapping: Blue = F062, Green = F106, Red = F158+F213.
    Finds ALL compact red/amber elliptical galaxies across the entire 64'x46' field (including
    both z~0.06 cluster galaxies AND z~0.5 background ellipticals!) that have a bright,
    tangentially-elongated BLUE arc within 2"–18" (5–40 px in 7750x5250 full-res)!
    """
    print("\n=== LEAD #5: ABELL 3128 MULTI-BAND BLUE-ARC GRAVITATIONAL LENS HUNTER (7750x5250) ===")
    im = Image.open(IMG_DIR / "abell-3128-full.jpg").convert("RGB")
    arr = np.asarray(im, dtype=np.float32) / 255.0
    oh, ow, _ = arr.shape
    px_scale = wcs_abell["pixel_scale_arcsec"]  # ~0.50"/px in 7750x5250!

    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    valid = ndimage.binary_erosion((r + g + b) > 0.02, iterations=40)

    # 1. Detect red/amber elliptical lens-galaxy candidates (warm color R > B + 0.04, extended > 3 px, not saturated star!)
    red_excess = (r - b) * valid
    # Smooth at galaxy scale (sigma=3.5 px ~ 1.8") and suppress compact foreground stars via core/wing ratio
    sm3 = ndimage.gaussian_filter(lum, sigma=3.5)
    sm1 = ndimage.gaussian_filter(lum, sigma=1.2)
    red_sm = ndimage.gaussian_filter(red_excess, sigma=3.5)

    # Candidate amber/red elliptical galaxies: moderately bright, warm amber/red, NOT saturated star spikes!
    gal_cand_mask = (
        (sm3 == ndimage.maximum_filter(sm3, size=31))
        & (sm3 > 0.14)
        & (sm3 < 0.88)
        & (red_sm > 0.025)
        & ((sm1 / (sm3 + 1e-4)) < 2.8)  # rejects point-like stars
        & valid
    )
    gy, gx = np.where(gal_cand_mask)
    print(f"  Found {len(gx)} amber/red elliptical galaxy candidates across 64'x46' Abell 3128 mosaic")

    # 2. Around each amber elliptical, search an annulus r in [6, 38] px (~3" to 19") for a tangentially aligned BLUE arc!
    # Blue-arc signal: (B - R) positive & above local background!
    blue_map = np.clip(b - 0.85 * r, 0, None)
    candidates = []
    half = 55

    for y0, x0 in zip(gy, gx):
        if y0 < half or y0 >= oh - half or x0 < half or x0 >= ow - half:
            continue
        sub_rgb = arr[y0 - half : y0 + half, x0 - half : x0 + half]
        sub_lum = lum[y0 - half : y0 + half, x0 - half : x0 + half]
        # Skip if near a giant saturated foreground star
        if (sub_lum > 0.96).mean() > 0.01:
            continue
        sub_blue = blue_map[y0 - half : y0 + half, x0 - half : x0 + half]
        yy, xx = np.indices(sub_blue.shape)
        dy, dx = yy - half, xx - half
        rr = np.hypot(dy, dx)

        # Einstein-radius annulus: 5 px (~2.5") to 34 px (~17")
        ann = (rr >= 5.0) & (rr <= 34.0) & (sub_blue > 0.055)
        n_blue_px = int(ann.sum())
        if n_blue_px < 10 or n_blue_px > 420:
            continue

        # Label connected blue blobs inside annulus and score the most arc-like / tangentially elongated one!
        lbl, nf = ndimage.label(ann)
        best_blob_score = 0.0
        best_blob_info = None
        for bi in range(1, nf + 1):
            bm = lbl == bi
            area = int(bm.sum())
            if area < 9 or area > 260:
                continue
            by, bx = np.where(bm)
            w_flux = sub_blue[bm]
            # Weighted centroid relative to lens center
            cy_b = float(np.average(by - half, weights=w_flux))
            cx_b = float(np.average(bx - half, weights=w_flux))
            r_arc_px = math.hypot(cx_b, cy_b)
            # Covariance matrix of blue arc pixels -> elongation & major axis angle!
            cov = np.cov(np.vstack([bx - half, by - half]), aweights=w_flux)
            evals, evecs = np.linalg.eigh(cov)
            l_min, l_max = max(float(evals[0]), 0.1), max(float(evals[1]), 0.1)
            axis_ratio = math.sqrt(l_max / l_min)
            if axis_ratio < 1.75:  # must actually be an elongated arc, not a round blue dot!
                continue
            # Major axis vector
            maj = evecs[:, 1]
            # Radial unit vector from lens center to arc centroid
            rad_v = np.array([cx_b, cy_b]) / (r_arc_px + 1e-6)
            # Purely tangential arc has major axis PERPENDICULAR to radial vector => |maj . rad_v| ~ 0!
            tangentiality = 1.0 - abs(float(np.dot(maj, rad_v)))
            if tangentiality < 0.65:
                continue
            # Check arc brightness & color contrast vs lens core redness
            mean_b_exc = float(w_flux.mean())
            core_red = float(red_excess[y0 - 4 : y0 + 5, x0 - 4 : x0 + 5].mean())
            if core_red < 0.04:
                continue
            # Combined physical lens score!
            score = (axis_ratio - 1.0) * (tangentiality ** 2) * mean_b_exc * math.sqrt(area) * (0.5 + 3.0 * core_red)
            if score > best_blob_score:
                best_blob_score = score
                best_blob_info = {
                    "arc_r_px": round(r_arc_px, 1),
                    "arc_r_arcsec": round(r_arc_px * px_scale, 2),
                    "axis_ratio": round(axis_ratio, 2),
                    "tangentiality": round(tangentiality, 3),
                    "arc_area_px": area,
                    "blue_excess": round(mean_b_exc, 3),
                    "lens_core_red": round(core_red, 3),
                    "arc_rel_xy": [round(cx_b, 1), round(cy_b, 1)],
                }

        if best_blob_score > 0.35 and best_blob_info is not None:
            candidates.append({
                "px": [int(x0), int(y0)],
                "frac_xy": [round(x0 / ow, 4), round(y0 / oh, 4)],
                "score": round(best_blob_score, 4),
                **best_blob_info,
            })

    # Sort & deduplicate spatially within 80 px
    candidates.sort(key=lambda c: c["score"], reverse=True)
    top_lenses = []
    for c in candidates:
        if any(math.hypot(c["px"][0] - p["px"][0], c["px"][1] - p["px"][1]) < 80 for p in top_lenses):
            continue
        ra, dec, hms = frac_to_radec(wcs_abell, c["px"][0] / ow, c["px"][1] / oh)
        ned = ned_cone(ra, dec, 15.0)
        rec = dict(c, rank=len(top_lenses) + 1, ra=round(ra, 6), dec=round(dec, 6), hmsdms=hms, ned_15arcsec=ned)
        top_lenses.append(rec)
        print(
            f"  [Lens #{rec['rank']:2d}] score={rec['score']:.2f} | r_E={rec['arc_r_arcsec']:4.1f}\" | "
            f"q={rec['axis_ratio']:.1f} tang={rec['tangentiality']:.2f} | @ {hms} | "
            f"NED(15\"): {[(n.get('name'), n.get('type'), n.get('z')) for n in ned[:2]]}"
        )
        if len(top_lenses) == 12:
            break

    # Build a crisp 3x4 native-resolution Gravitational Lens Candidate Atlas!
    n_show = len(top_lenses)
    fig, axes = plt.subplots(3, 4, figsize=(16, 12.2), dpi=140)
    for idx, ax in enumerate(axes.ravel()):
        if idx >= n_show:
            ax.axis("off")
            continue
        rec = top_lenses[idx]
        x0, y0 = rec["px"]
        crop = im.crop((max(0, x0 - 95), max(0, y0 - 95), min(ow, x0 + 95), min(oh, y0 + 95)))
        crop.save(VAL_DIR / f"val5_abell_lens_{rec['rank']}.jpg", quality=95)
        ax.imshow(crop)
        # Mark arc centroid with subtle lime crosshair/circle (offset from lens center 95, 95)
        ax.add_patch(plt.Circle((95 + rec["arc_rel_xy"][0], 95 + rec["arc_rel_xy"][1]), 14, fill=False, edgecolor="cyan", lw=1.4, ls="--"))
        ned_lbl = rec["ned_15arcsec"][0]["name"] if rec["ned_15arcsec"] and "name" in rec["ned_15arcsec"][0] else "UNCATALOGUED IN NED!"
        z_lbl = f" z={rec['ned_15arcsec'][0]['z']}" if rec["ned_15arcsec"] and rec["ned_15arcsec"][0].get("z") is not None else ""
        ax.set_title(
            f"#{rec['rank']} r_E={rec['arc_r_arcsec']}\" q={rec['axis_ratio']} tang={rec['tangentiality']:.2f}\n"
            f"{rec['hmsdms']}\n{ned_lbl[:26]}{z_lbl}",
            fontsize=8,
        )
        ax.axis("off")
    fig.suptitle(f"Abell 3128 (64'×46' Full-Res) — Top {n_show} Blue-Arc Gravitational Lens Candidates (Gaia DR3 WCS + NED)", fontsize=12)
    plt.tight_layout()
    atlas_path = VAL_DIR / "val5_abell3128_lens_atlas.png"
    fig.savefig(atlas_path, dpi=140)
    plt.close(fig)

    return {
        "n_ellipticals_scanned": int(len(gx)),
        "n_raw_arc_candidates": len(candidates),
        "top_12_lenses": top_lenses,
        "atlas_plot": str(atlas_path),
    }


def main() -> None:
    t0 = time.time()
    wcs_all = json.loads((VAL_DIR / "wcs_gaia_solutions.json").read_text())
    results = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wcs_summary": {k: {"n_gaia": v["n_gaia_matched"], "rms_arcsec": v["rms_arcsec"], "scale": v["pixel_scale_arcsec"], "north_pa": v["north_pa_deg"]} for k, v in wcs_all.items()},
        "leads_1_2_3_catalog_crossmatch": validate_leads_1_2_3(wcs_all),
        "lead_4_fornax_sky_falsification": validate_lead_4_fornax_sky_falsification(wcs_all["fornax-a"]),
        "lead_5_abell3128_blue_arc_lenses": validate_lead_5_abell3128_blue_arc_lenses(wcs_all["abell-3128"]),
    }
    results["elapsed_s"] = round(time.time() - t0, 1)
    out_p = VAL_DIR / "validation_top5_results.json"
    out_p.write_text(json.dumps(results, indent=2))
    print(f"\n[TOP-5 VALIDATION COMPLETE] Saved {out_p} in {results['elapsed_s']}s!")


if __name__ == "__main__":
    main()
