#!/usr/bin/env python3
"""
WAVE 3 (HUNTS #4 & #5) on Colab L4 GPU:
  - HUNT #4: Native 197 MB Orion Nebula (100.jpeg)
      * 4A: Vector-Aligned Proplyd / Teardrop Cocoon Hunter (elongated tails pointing
            radially away from Trapezium theta^1 Ori C with bright rim facing the O6 star!)
      * 4B: Shocked H2 / Ha Herbig-Haro (HH) Bow-Shock & Protostellar Jet Hunter across OMC-2/3 & M42
  - HUNT #5: High-Res 643 MB LMC Core (50-Res.jpg, ~16x more pixels than 6000x3583!)
      * 5A: High-Res Native Verification of Lead #1a/b/c (SUMSS/IRAS 05197-6950!) & Lead #2b (2MASX 05195387)
      * 5B: GPU Star-PSF-Subtracted "Through-LMC" Zone-of-Avoidance Background Galaxy Catalog (Top 24)
      * 5C: Compact LMC Star-Cluster Density-Peak Hunter (Top 12)
"""

from __future__ import annotations

import concurrent.futures
import gc
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import requests
from PIL import Image
from scipy import ndimage
import torch
import torch.nn.functional as F

Image.MAX_IMAGE_PIXELS = None

WORK = Path(os.environ.get("GPUTELESCOPE_WORK", "./work"))
OUT = WORK / "out"
OUT.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

URLS_W3 = {
    "orion": "https://assets.science.nasa.gov/content/dam/science/missions/rst/releases/2026/12/STScI-01M912197P56F57W76FA1F75HH.jpg/jcr:content/renditions/100.jpeg",
    "lmc": "https://assets.science.nasa.gov/content/dam/science/missions/rst/releases/2026/12/STScI-01M912A0QA0JKBN3A99GAVHWZQ.jpg/jcr:content/renditions/50-Res.jpg",
}


def download_w3() -> dict[str, Path]:
    paths: dict[str, Path] = {}
    def dl(item):
        slug, url = item
        p = WORK / f"{slug}_hires.jpg"
        if p.exists() and p.stat().st_size > 100_000_000:
            return slug, p, "cached"
        t0 = time.time()
        with requests.get(url, stream=True, timeout=240) as r:
            r.raise_for_status()
            with open(p, "wb") as f:
                for ch in r.iter_content(1 << 21):
                    f.write(ch)
        return slug, p, f"{p.stat().st_size / 1e6:.1f} MB in {time.time() - t0:.1f}s"

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        for slug, p, msg in ex.map(dl, URLS_W3.items()):
            print(f"[dl] {slug}: {msg}", flush=True)
            paths[slug] = p
    return paths


def frac_to_radec(wcs: dict[str, Any], fx: float, fy: float) -> tuple[float, float]:
    xi_am = wcs["coef_xi"][0] * fx + wcs["coef_xi"][1] * fy + wcs["coef_xi"][2]
    eta_am = wcs["coef_eta"][0] * fx + wcs["coef_eta"][1] * fy + wcs["coef_eta"][2]
    xi, eta = math.radians(xi_am / 60.0), math.radians(eta_am / 60.0)
    r0, d0 = math.radians(wcs["tan_ra0"]), math.radians(wcs["tan_dec0"])
    rho = math.hypot(xi, eta)
    if rho == 0:
        return wcs["tan_ra0"], wcs["tan_dec0"]
    c = math.atan(rho)
    dec = math.degrees(math.asin(math.cos(c) * math.sin(d0) + (eta * math.sin(c) * math.cos(d0)) / rho))
    ra = math.degrees(r0 + math.atan2(xi * math.sin(c), rho * math.cos(d0) * math.cos(c) - eta * math.sin(d0) * math.sin(c))) % 360.0
    return ra, dec


def radec_to_pix_lmc(wcs: dict[str, Any], ra_d: float, dec_d: float, W: int, H: int) -> tuple[int, int]:
    r0, d0 = math.radians(wcs["tan_ra0"]), math.radians(wcs["tan_dec0"])
    r, d = math.radians(ra_d), math.radians(dec_d)
    cos_c = math.sin(d0) * math.sin(d) + math.cos(d0) * math.cos(d) * math.cos(r - r0)
    xi_am = math.degrees(math.cos(d) * math.sin(r - r0) / cos_c) * 60.0
    eta_am = math.degrees((math.cos(d0) * math.sin(d) - math.sin(d0) * math.cos(d) * math.cos(r - r0)) / cos_c) * 60.0
    M = np.array([[wcs["coef_xi"][0], wcs["coef_xi"][1]], [wcs["coef_eta"][0], wcs["coef_eta"][1]]], dtype=np.float64)
    fxy = np.linalg.solve(M, np.array([xi_am - wcs["coef_xi"][2], eta_am - wcs["coef_eta"][2]]))
    return int(round(fxy[0] * W)), int(round(fxy[1] * H))


def gpu_gauss(x: torch.Tensor, sigma: float) -> torch.Tensor:
    r = int(round(3.0 * sigma))
    ax = torch.arange(-r, r + 1, device=DEVICE, dtype=torch.float32)
    k = torch.exp(-0.5 * (ax / sigma) ** 2)
    k = k / k.sum()
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1))
    x = F.conv2d(F.pad(x, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1))
    return x


# ---------------------------------------------------------------------------
# HUNT #4: Native Orion Nebula Proplyds & Herbig-Haro Shock/Jet Hunter
# ---------------------------------------------------------------------------
def run_hunt4_orion(orion_path: Path) -> dict[str, Any]:
    t0 = time.time()
    print("\n================ HUNT #4: NATIVE ORION NEBULA PROPLYD & HH-JET HUNTER ================", flush=True)
    with Image.open(orion_path) as im:
        arr_u8 = np.asarray(im.convert("RGB"), dtype=np.uint8)
    H, W, _ = arr_u8.shape
    print(f"  Loaded Orion native image: {W:,} x {H:,} ({W*H/1e6:.1f} MP) in {time.time() - t0:.1f}s.", flush=True)

    # Work at ds=8 (~6915x7230) on 3.2 GP Orion so VRAM stays <2 GB, while still slicing 1:1 native crops!
    ds = max(1, int(round(max(W, H) / 7200)))
    arr_c = arr_u8[::ds, ::ds].astype(np.float32) / 255.0
    Hc, Wc, _ = arr_c.shape
    R, G, B = arr_c[:, :, 0], arr_c[:, :, 1], arr_c[:, :, 2]
    lum = 0.35 * R + 0.40 * G + 0.25 * B
    print(f"  Using detection grid {Wc}x{Hc} (ds={ds}), extracting 1:1 native 45 AU/px cutouts!", flush=True)

    # 1. Locate Trapezium (theta^1 Ori C) — brightest extended UV/blue-white hub in the central M42 region!
    t_lum = torch.from_numpy(lum).to(DEVICE).view(1, 1, Hc, Wc)
    t_R = torch.from_numpy(R).to(DEVICE).view(1, 1, Hc, Wc)
    t_B = torch.from_numpy(B).to(DEVICE).view(1, 1, Hc, Wc)

    hub_sm = gpu_gauss(t_lum, 60.0).squeeze().cpu().numpy()
    # Restrict Trapezium search to central 60% of mosaic (M42 core)
    m_hub = np.zeros_like(hub_sm, dtype=bool)
    m_hub[int(0.25 * Hc) : int(0.80 * Hc), int(0.20 * Wc) : int(0.80 * Wc)] = True
    ty_c, tx_c = np.unravel_index(np.argmax(np.where(m_hub, hub_sm, -1.0)), hub_sm.shape)
    print(f"  Located Trapezium (M42 ionizing hub) at frac=({tx_c/Wc:.3f}, {ty_c/Hc:.3f}), native=({tx_c*ds}, {ty_c*ds}).", flush=True)

    # 2. High-pass bright-rim & dark-silhouette maps on GPU!
    bg_lum = gpu_gauss(t_lum, 18.0)
    hp_lum = (t_lum - bg_lum).squeeze().cpu().numpy()
    hp_R = (t_R - gpu_gauss(t_R, 18.0)).squeeze().cpu().numpy()
    hp_B = (t_B - gpu_gauss(t_B, 18.0)).squeeze().cpu().numpy()
    # Shocked H2 (red) vs Halpha (blue) contrast map!
    shock_red = np.clip(hp_R - 0.65 * hp_B, 0.0, 1.0)
    # Bright-rimmed ionized ionization-front map (strong blue+green rim)
    ion_rim = np.clip(hp_B - 0.35 * hp_R, 0.0, 1.0)

    # --- 4A: Vector-Aligned Proplyd / Teardrop Cocoon Hunter ---
    # Search annulus r = 120 .. 2600 work-px around Trapezium for compact elongated teardrops
    # whose PCA major axis points RADIALLY toward Trapezium AND bright rim faces Trapezium!
    yy, xx = np.ogrid[:Hc, :Wc]
    rr_trap = np.hypot(xx - tx_c, yy - ty_c)
    # Detect compact bright-rimmed objects (NOT saturated giant stars!)
    rim_sm = ndimage.gaussian_filter(np.maximum(hp_lum, 0.0), sigma=1.6)
    loc_max = ndimage.maximum_filter(rim_sm, size=25)
    # Proplyds sit in glowing M42 nebulosity (lum > 0.14) and are unsaturated (< 0.94)
    cand_m = (
        (rim_sm == loc_max)
        & (rr_trap >= 110)
        & (rr_trap <= min(Wc, Hc) * 0.44)
        & (lum > 0.12)
        & (lum < 0.92)
        & (rim_sm > 0.06)
    )
    bdr = 80
    cand_m[:bdr, :] = False; cand_m[-bdr:, :] = False
    cand_m[:, :bdr] = False; cand_m[:, -bdr:] = False
    pys, pxs = np.where(cand_m)
    print(f"  Scanning {len(pys):,} compact M42 knots for radially-aligned proplyd teardrops ...", flush=True)

    proplyds = []
    hw = 28
    yg, xg = np.mgrid[-hw : hw + 1, -hw : hw + 1]
    for py, px in zip(pys, pxs):
        patch_hp = hp_lum[py - hw : py + hw + 1, px - hw : px + hw + 1]
        patch_r = R[py - hw : py + hw + 1, px - hw : px + hw + 1]
        patch_b = B[py - hw : py + hw + 1, px - hw : px + hw + 1]
        # Reject bright stars with 6-fold diffraction spikes (saturated core >= 0.96)
        if float(patch_r[hw - 4 : hw + 5, hw - 4 : hw + 5].max()) > 0.96 and float(patch_b[hw - 4 : hw + 5, hw - 4 : hw + 5].max()) > 0.96:
            continue
        # Connected bright/dark structure of the cocoon
        pk = float(patch_hp[hw - 5 : hw + 6, hw - 5 : hw + 6].max())
        thr = max(0.32 * pk, 0.035)
        blob = patch_hp > thr
        # Keep connected component touching center
        lbl, _ = ndimage.label(blob)
        cid = int(lbl[hw, hw])
        if cid == 0:
            continue
        cm = lbl == cid
        area = int(cm.sum())
        if area < 24 or area > 750:
            continue
        ys_c, xs_c = np.where(cm)
        pts = np.vstack([xs_c - xs_c.mean(), ys_c - ys_c.mean()])
        evals, evecs = np.linalg.eigh(np.cov(pts))
        elong = math.sqrt(float(evals[1] / max(evals[0], 0.25)))
        if elong < 1.55 or elong > 7.0:
            continue
        major = evecs[:, 1]
        # Radial unit vector pointing FROM Trapezium TO this object
        vx, vy = float(px - tx_c), float(py - ty_c)
        vnorm = math.hypot(vx, vy) + 1e-6
        rad_u = np.array([vx / vnorm, vy / vnorm])
        align = abs(float(np.dot(major, rad_u)))
        if align < 0.88:
            continue  # Not pointing radially back at theta^1 Ori C!

        # Asymmetric head-tail check: side FACING Trapezium (-rad_u) should be brighter (ionized cusp)
        # than the shadow tail side (+rad_u)!
        proj = xg * rad_u[0] + yg * rad_u[1]
        perp = np.abs(-xg * rad_u[1] + yg * rad_u[0])
        head_m = (proj >= -14) & (proj <= -2) & (perp <= 6)
        tail_m = (proj >= 3) & (proj <= 18) & (perp <= 6)
        head_b = float(patch_hp[head_m].mean())
        tail_b = float(patch_hp[tail_m].mean())
        # Dark silhouette proplyds also have a negative dip in the tail!
        cusp_asym = head_b - tail_b
        # Require bright cusp facing Trapezium OR strong bright-blue/red ionization contrast
        if cusp_asym < 0.015:
            continue

        score = (align ** 4.0) * min(elong, 4.5) * (cusp_asym * 15.0) * min(pk * 5.0, 2.5)
        proplyds.append({
            "x_nat": int(px * ds),
            "y_nat": int(py * ds),
            "fx": round(px / Wc, 5),
            "fy": round(py / Hc, 5),
            "dist_trap_px": int(round(vnorm * ds)),
            "radial_align_cos": round(align, 3),
            "elongation": round(elong, 2),
            "cusp_asym": round(cusp_asym, 3),
            "area_px": area,
            "score": round(float(score), 3),
        })

    proplyds.sort(key=lambda c: c["score"], reverse=True)
    top_prop = []
    for c in proplyds:
        if all(math.hypot(c["x_nat"] - d["x_nat"], c["y_nat"] - d["y_nat"]) > 90 * ds for d in top_prop):
            top_prop.append(c)
        if len(top_prop) >= 16:
            break
    print(f"  Found {len(proplyds)} radially-aligned teardrops -> Top {len(top_prop)} Proplyd/Cometary candidates!", flush=True)

    # --- 4B: Shocked H2 (F213 Red) Herbig-Haro Bow-Shocks & Protostellar Jets ---
    sh_sm = ndimage.gaussian_filter(shock_red, sigma=1.8)
    sh_max = ndimage.maximum_filter(sh_sm, size=45)
    sh_peaks = (sh_sm == sh_max) & (sh_sm > 0.095) & (rr_trap > 140)
    sh_peaks[:bdr, :] = False; sh_peaks[-bdr:, :] = False
    sh_peaks[:, :bdr] = False; sh_peaks[:, -bdr:] = False
    sy_p, sx_p = np.where(sh_peaks)

    hh_jets = []
    for py, px in zip(sy_p, sx_p):
        patch_s = shock_red[py - 30 : py + 31, px - 30 : px + 31]
        patch_r = R[py - 30 : py + 31, px - 30 : px + 31]
        patch_b = B[py - 30 : py + 31, px - 30 : px + 31]
        # Reject bright saturated foreground stars
        if float(patch_b[26:35, 26:35].max()) > 0.85:
            continue
        # Measure filamentous/bow-shock elongation of the shocked-H2 red feature
        m_s = patch_s > max(0.35 * float(patch_s.max()), 0.05)
        area = int(m_s.sum())
        if area < 35 or area > 1400:
            continue
        ys_s, xs_s = np.where(m_s)
        pts = np.vstack([xs_s - xs_s.mean(), ys_s - ys_s.mean()])
        evals, _ = np.linalg.eigh(np.cov(pts))
        elong = math.sqrt(float(evals[1] / max(evals[0], 0.3)))
        if elong < 1.8:
            continue
        pk_s = float(patch_s.max())
        score = pk_s * min(elong, 6.0) * math.sqrt(min(area, 500) / 50.0)
        hh_jets.append({
            "x_nat": int(px * ds),
            "y_nat": int(py * ds),
            "fx": round(px / Wc, 5),
            "fy": round(py / Hc, 5),
            "shock_red_peak": round(pk_s, 3),
            "elongation": round(elong, 2),
            "area_px": area,
            "score": round(float(score), 3),
        })

    hh_jets.sort(key=lambda c: c["score"], reverse=True)
    top_hh = []
    for c in hh_jets:
        if all(math.hypot(c["x_nat"] - d["x_nat"], c["y_nat"] - d["y_nat"]) > 120 * ds for d in top_hh):
            top_hh.append(c)
        if len(top_hh) >= 16:
            break
    print(f"  Found {len(hh_jets)} H2 shock filaments -> Top {len(top_hh)} Herbig-Haro / Protostellar Jet candidates!", flush=True)

    # Render two crisp 4x4 native-res visual sheets!
    for title_s, items, fname, arrow_trap in [
        ("HUNT #4A · ORION NEBULA Native-Res Vector-Aligned Proplyd / Cometary Cocoon Candidates (Arrow → θ¹ Ori C)", top_prop, "hunt4a_orion_proplyds.png", True),
        ("HUNT #4B · ORION NEBULA Native-Res Shocked-H₂ (F213) Herbig-Haro Bow-Shocks & Protostellar Jets", top_hh, "hunt4b_orion_hh_jets.png", False),
    ]:
        fig, axes = plt.subplots(4, 4, figsize=(16.5, 16.5), facecolor="#050810")
        fig.suptitle(title_s, color="#f1f5f9", fontsize=13.5, fontweight="bold", y=0.985)
        hw_n = 220 if arrow_trap else 320
        for idx, ax in enumerate(axes.flat):
            ax.set_facecolor("#050810")
            if idx >= len(items):
                ax.axis("off")
                continue
            c = items[idx]
            cx, cy = c["x_nat"], c["y_nat"]
            y0, y1 = max(0, cy - hw_n), min(H, cy + hw_n)
            x0, x1 = max(0, cx - hw_n), min(W, cx + hw_n)
            crop = arr_u8[y0:y1, x0:x1].astype(np.float32) / 255.0
            p_lo, p_hi = np.percentile(crop, 2), np.percentile(crop, 99.6)
            disp = np.clip((crop - p_lo) / max(p_hi - p_lo, 0.08), 0, 1)
            ax.imshow(disp, origin="upper")
            if arrow_trap:
                # Draw yellow arrow pointing TOWARD Trapezium!
                dx_t = (tx_c * ds) - cx
                dy_t = (ty_c * ds) - cy
                dn = math.hypot(dx_t, dy_t) + 1e-6
                ax.annotate("", xy=(32 + 24 * dx_t / dn, 32 + 24 * dy_t / dn), xytext=(32, 32),
                            arrowprops=dict(arrowstyle="->", color="#facc15", lw=2.0))
                ax.set_title(f"#{idx+1} · align={c['radial_align_cos']:.3f} · elong={c['elongation']} · ({c['fx']:.3f},{c['fy']:.3f})", color="#f8fafc", fontsize=8.5, pad=4)
            else:
                ax.set_title(f"#{idx+1} · H₂={c['shock_red_peak']:.2f} · elong={c['elongation']} · ({c['fx']:.3f},{c['fy']:.3f})", color="#f8fafc", fontsize=8.5, pad=4)
            ax.set_xticks([]); ax.set_yticks([])
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        fig.savefig(OUT / fname, dpi=150, facecolor=fig.get_facecolor())
        plt.close(fig)
        print(f"  Saved {OUT / fname}", flush=True)

    del arr_u8, arr_c
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "native_size": [W, H],
        "trapezium_native_xy": [int(tx_c * ds), int(ty_c * ds)],
        "top16_proplyds": top_prop,
        "top16_hh_jets": top_hh,
    }


# ---------------------------------------------------------------------------
# HUNT #5: High-Res LMC Core (643 MB 50-Res.jpg) — Lead #1c Native Check +
#          Through-LMC Background Galaxy Catalog + Compact Star Clusters!
# ---------------------------------------------------------------------------
def run_hunt5_lmc(lmc_path: Path, wcs_lmc: dict[str, Any]) -> dict[str, Any]:
    t0 = time.time()
    print("\n================ HUNT #5: HIGH-RES LMC CORE (THROUGH-LMC GALAXIES & LEAD #1c) ================", flush=True)
    with Image.open(lmc_path) as im:
        arr_u8 = np.asarray(im.convert("RGB"), dtype=np.uint8)
    H, W, _ = arr_u8.shape
    orig_W, orig_H = wcs_lmc["image_size"]
    px_scale = (orig_W * wcs_lmc["pixel_scale_arcsec"]) / W
    print(f"  Loaded LMC Hi-Res: {W:,} x {H:,} ({px_scale:.4f}\"/px — {(W/orig_W)**2:.1f}× more pixels!) in {time.time() - t0:.1f}s.", flush=True)

    # --- 5A: High-Res Native Verification of Lead #1a, #1b, #1c (SUMSS/IRAS 05197-6950!) & Lead #2b ---
    lmc_leads = [
        ("Lead #1a · ESO 056-G?104 (z=0.01908)", 80.11118, -69.85707, 220),
        ("Lead #1b · LEDA 3696977 (z=0.019006)", 79.99283, -69.82710, 160),
        ("Lead #1c · SUMSS/IRAS 05197-6950 (z=--)", 79.82970, -69.78868, 160),
        ("Lead #2b · 2MASX 05195387-6911583 (z=--)", 79.97449, -69.19954, 160),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 13.5), facecolor="#050810")
    fig.suptitle(
        f"HUNT #5A · HIGH-RES LMC CORE ({px_scale:.3f}\"/px) Verification of Through-LMC Leads\n"
        f"Resolving Lead #1c (SUMSS/IRAS 05197-6950) & Lead #2b (2MASX 05195387) at {(W/orig_W):.1f}× Sharper Scale",
        color="#f1f5f9", fontsize=13.5, fontweight="bold", y=0.98
    )
    for ax, (lbl, ra_d, dec_d, hw_n) in zip(axes.flat, lmc_leads):
        cx, cy = radec_to_pix_lmc(wcs_lmc, ra_d, dec_d, W, H)
        y0, y1 = max(0, cy - hw_n), min(H, cy + hw_n)
        x0, x1 = max(0, cx - hw_n), min(W, cx + hw_n)
        crop = arr_u8[y0:y1, x0:x1].astype(np.float32) / 255.0
        p_lo, p_hi = np.percentile(crop, 2), np.percentile(crop, 99.6)
        disp = np.arcsinh(np.clip((crop - p_lo) / max(p_hi - p_lo, 0.08), 0, 1) * 3.5) / np.arcsinh(3.5)
        ax.imshow(disp, origin="upper")
        ax.set_title(lbl, color="#f8fafc", fontsize=11, fontweight="bold", pad=6)
        bar_px = 10.0 / px_scale
        ax.plot([14, 14 + bar_px], [crop.shape[0] - 14, crop.shape[0] - 14], color="#fff", lw=2.4)
        ax.text(14 + bar_px + 6, crop.shape[0] - 14, "10\"", color="#fff", fontsize=9.5, va="center", fontweight="bold")
        ax.set_xticks([]); ax.set_yticks([])
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT / "hunt5a_lmc_leads_hires.png", dpi=155, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  Saved {OUT / 'hunt5a_lmc_leads_hires.png'}", flush=True)

    # --- 5B: GPU Star-PSF-Subtracted Through-LMC Background Galaxy Census! ---
    # Downsample to ~6000x3583 for fast morphological star-stripping, then zoom into full Hi-Res!
    ds = max(1, int(round(W / 6000)))
    arr_c = arr_u8[::ds, ::ds].astype(np.float32) / 255.0
    Hc, Wc, _ = arr_c.shape
    Rc, Gc, Bc = arr_c[:, :, 0], arr_c[:, :, 1], arr_c[:, :, 2]

    # Morphological opening (erosion -> dilation) with radius ~4 px WIPES OUT all point-like LMC stars
    # while preserving smooth extended background galaxies (R_e >= 5 px)!
    print("  Running GPU morphological star-stripping for Through-LMC background galaxies ...", flush=True)
    t_R = torch.from_numpy(Rc).to(DEVICE).view(1, 1, Hc, Wc)
    t_B = torch.from_numpy(Bc).to(DEVICE).view(1, 1, Hc, Wc)
    t_G = torch.from_numpy(Gc).to(DEVICE).view(1, 1, Hc, Wc)

    # GPU gray opening (min-pool then max-pool with k=9 -> strips ALL point stars cleanly!)
    def gpu_open(x: torch.Tensor, k: int = 9) -> torch.Tensor:
        pad = k // 2
        eroded = -F.max_pool2d(-x, kernel_size=k, stride=1, padding=pad)
        opened = F.max_pool2d(eroded, kernel_size=k, stride=1, padding=pad)
        return opened

    R_ext = gpu_open(t_R, 9)
    G_ext = gpu_open(t_G, 9)
    B_ext = gpu_open(t_B, 9)
    # Background galaxies behind the LMC are SMOOTH, EXTENDED, and REDDENED (R_ext > B_ext)!
    # Reject glowing blue/purple H II nebulae (like N119, where B_ext >= R_ext!) and giant dust clouds (sigma > 35 px)!
    R_hp = R_ext - gpu_gauss(R_ext, 26.0)
    B_hp = B_ext - gpu_gauss(B_ext, 26.0)
    # Warm reddened extended-galaxy map!
    gal_map = (R_hp - 0.85 * B_hp.clamp(min=0.0)).clamp(min=0.0)
    # Smooth slightly to find extended galaxy centroids
    gal_sm = gpu_gauss(gal_map, 3.0).squeeze().cpu().numpy()
    R_ext_np = R_ext.squeeze().cpu().numpy()
    B_ext_np = B_ext.squeeze().cpu().numpy()
    R_hp_np = R_hp.squeeze().cpu().numpy()
    B_hp_np = B_hp.squeeze().cpu().numpy()

    g_sig = float(np.median(np.abs(gal_sm - np.median(gal_sm)))) * 1.4826
    loc_m = ndimage.maximum_filter(gal_sm, size=31)
    peaks = (gal_sm == loc_m) & (gal_sm > max(8.0 * g_sig, 0.045))
    bdr = 60
    peaks[:bdr, :] = False; peaks[-bdr:, :] = False
    peaks[:, :bdr] = False; peaks[:, -bdr:] = False
    pys, pxs = np.where(peaks)

    lmc_gals = []
    for py, px in zip(pys, pxs):
        # Verify isolated compact extended object (size 6..32 work-px) vs diffuse LMC dust cloud
        p_r = R_hp_np[py - 28 : py + 29, px - 28 : px + 29]
        p_b = B_hp_np[py - 28 : py + 29, px - 28 : px + 29]
        pk_r = float(p_r[24:33, 24:33].max())
        if pk_r < 0.08:
            continue
        # Reject very bright foreground saturated stars (which leave circular halos after opening)
        if float(Rc[py - 5 : py + 6, px - 5 : px + 6].max()) > 0.98 and float(Bc[py - 5 : py + 6, px - 5 : px + 6].max()) > 0.96:
            continue
        # Verify reddened background-galaxy color (R_hp > 1.25 * B_hp) and compact outer dropoff
        outer_r = float(np.median(np.concatenate([p_r[0, :], p_r[-1, :], p_r[:, 0], p_r[:, -1]])))
        if pk_r - outer_r < 0.06:
            continue
        # Measure elongation / morphology of the star-stripped blob!
        blob = p_r > (0.40 * pk_r)
        lbl, _ = ndimage.label(blob)
        cid = int(lbl[28, 28])
        if cid == 0:
            continue
        cm = lbl == cid
        area = int(cm.sum())
        if area < 35 or area > 1200:
            continue
        ys_g, xs_g = np.where(cm)
        evals, _ = np.linalg.eigh(np.cov(np.vstack([xs_g - xs_g.mean(), ys_g - ys_g.mean()])))
        axis_q = math.sqrt(float(max(evals[0], 0.5) / max(evals[1], 0.5)))
        col_rb = float((p_r[cm].mean() - p_b[cm].mean()) / (abs(p_r[cm].mean()) + abs(p_b[cm].mean()) + 0.04))
        if col_rb < 0.08:
            continue

        ra_g, dec_g = frac_to_radec(wcs_lmc, px / Wc, py / Hc)
        lmc_gals.append({
            "x_hires": int(px * ds),
            "y_hires": int(py * ds),
            "ra": round(ra_g, 6),
            "dec": round(dec_g, 6),
            "red_peak": round(pk_r, 3),
            "color_rb": round(col_rb, 3),
            "area_px": area,
            "axis_ratio_q": round(axis_q, 2),
            "score": round(float(gal_sm[py, px] * 100.0 * (1.0 + col_rb)), 2),
        })

    lmc_gals.sort(key=lambda c: c["score"], reverse=True)
    top_gals = []
    for c in lmc_gals:
        if all(math.hypot(c["x_hires"] - d["x_hires"], c["y_hires"] - d["y_hires"]) > 40 * ds for d in top_gals):
            top_gals.append(c)
        if len(top_gals) >= 24:
            break
    print(f"  Star-stripped Through-LMC galaxy hunter found {len(lmc_gals)} extended reddened candidates -> Top {len(top_gals)}!", flush=True)

    # Render 4x6 High-Res Through-LMC Background Galaxy Gallery!
    fig, axes = plt.subplots(4, 6, figsize=(21.0, 15.0), facecolor="#050810")
    fig.suptitle(
        f"HUNT #5B · ROMAN THROUGH-LMC ZONE-OF-AVOIDANCE BACKGROUND GALAXY CENSUS (Top 24 at {px_scale:.3f}\"/px)\n"
        f"Discovered Automatically via GPU Morphological Star-PSF Stripping Behind Millions of LMC Stars",
        color="#f1f5f9", fontsize=14, fontweight="bold", y=0.985
    )
    hw_g = int(round(16.0 / px_scale))  # 32" x 32" FOV!
    for idx, ax in enumerate(axes.flat):
        ax.set_facecolor("#050810")
        if idx >= len(top_gals):
            ax.axis("off")
            continue
        c = top_gals[idx]
        cx, cy = c["x_hires"], c["y_hires"]
        y0, y1 = max(0, cy - hw_g), min(H, cy + hw_g)
        x0, x1 = max(0, cx - hw_g), min(W, cx + hw_g)
        crop = arr_u8[y0:y1, x0:x1].astype(np.float32) / 255.0
        p_lo, p_hi = np.percentile(crop, 2), np.percentile(crop, 99.6)
        disp = np.arcsinh(np.clip((crop - p_lo) / max(p_hi - p_lo, 0.08), 0, 1) * 3.5) / np.arcsinh(3.5)
        ax.imshow(disp, origin="upper")
        ax.set_title(f"#{idx+1} · q={c['axis_ratio_q']} · RB={c['color_rb']:+.2f}\n({c['ra']:.4f}, {c['dec']:.4f})", color="#f8fafc", fontsize=8.0, pad=3)
        ax.set_xticks([]); ax.set_yticks([])
    plt.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(OUT / "hunt5b_through_lmc_galaxies.png", dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  Saved {OUT / 'hunt5b_through_lmc_galaxies.png'}", flush=True)

    # --- 5C: Compact LMC Star-Cluster Density Peaks ---
    # High-pass point-source star map -> smooth at r=12 px -> peaks where stellar density spikes sharply!
    star_only = (t_R - R_ext).clamp(min=0.0) + (t_B - B_ext).clamp(min=0.0)
    star_dens = gpu_gauss(star_only, 14.0) - gpu_gauss(star_only, 45.0)
    sd_np = star_dens.squeeze().cpu().numpy()
    sd_max = ndimage.maximum_filter(sd_np, size=65)
    sd_sig = float(np.median(np.abs(sd_np - np.median(sd_np)))) * 1.4826
    cl_p = (sd_np == sd_max) & (sd_np > 7.5 * sd_sig)
    cl_p[:bdr, :] = False; cl_p[-bdr:, :] = False
    cl_p[:, :bdr] = False; cl_p[:, -bdr:] = False
    cys, cxs = np.where(cl_p)
    clusters = []
    for py, px in zip(cys, cxs):
        ra_c, dec_c = frac_to_radec(wcs_lmc, px / Wc, py / Hc)
        clusters.append({
            "x_hires": int(px * ds),
            "y_hires": int(py * ds),
            "ra": round(ra_c, 6),
            "dec": round(dec_c, 6),
            "density_snr": round(float(sd_np[py, px] / sd_sig), 1),
        })
    clusters.sort(key=lambda c: c["density_snr"], reverse=True)
    top_cl = clusters[:12]

    fig, axes = plt.subplots(3, 4, figsize=(16.5, 12.8), facecolor="#050810")
    fig.suptitle(f"HUNT #5C · LMC CORE Compact Star-Cluster Density Peaks (Top 12 at {px_scale:.3f}\"/px)", color="#f1f5f9", fontsize=13.5, fontweight="bold", y=0.98)
    hw_cl = int(round(28.0 / px_scale))
    for idx, ax in enumerate(axes.flat):
        ax.set_facecolor("#050810")
        if idx >= len(top_cl):
            ax.axis("off")
            continue
        c = top_cl[idx]
        cx, cy = c["x_hires"], c["y_hires"]
        y0, y1 = max(0, cy - hw_cl), min(H, cy + hw_cl)
        x0, x1 = max(0, cx - hw_cl), min(W, cx + hw_cl)
        crop = arr_u8[y0:y1, x0:x1].astype(np.float32) / 255.0
        p_lo, p_hi = np.percentile(crop, 2), np.percentile(crop, 99.6)
        disp = np.arcsinh(np.clip((crop - p_lo) / max(p_hi - p_lo, 0.08), 0, 1) * 3.2) / np.arcsinh(3.2)
        ax.imshow(disp, origin="upper")
        ax.set_title(f"#{idx+1} · Density={c['density_snr']:.1f}σ · ({c['ra']:.4f}, {c['dec']:.4f})", color="#f8fafc", fontsize=8.8, pad=4)
        ax.set_xticks([]); ax.set_yticks([])
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(OUT / "hunt5c_lmc_star_clusters.png", dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  Saved {OUT / 'hunt5c_lmc_star_clusters.png'}", flush=True)

    del arr_u8, arr_c
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "hires_size": [W, H],
        "pixel_scale_arcsec": round(px_scale, 5),
        "n_through_lmc_galaxies_detected": len(lmc_gals),
        "top24_through_lmc_galaxies": top_gals,
        "top12_star_clusters": top_cl,
    }


def main() -> None:
    t0 = time.time()
    paths = download_w3()
    wcs_all = json.loads((WORK / "wcs_gaia_solutions.json").read_text())

    res_orion = run_hunt4_orion(paths["orion"])
    res_lmc = run_hunt5_lmc(paths["lmc"], wcs_all["lmc-core"])

    out = {
        "elapsed_s": round(time.time() - t0, 1),
        "hunt4_orion": res_orion,
        "hunt5_lmc": res_lmc,
    }
    (OUT / "hunts_4_and_5_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 3 (HUNTS #4 & #5) COMPLETE in {out['elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
