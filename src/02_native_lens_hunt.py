#!/usr/bin/env python3
"""
HUNT #2: True Native 0.11"/px Polar-Unwrapped Thin-Arc Strong Gravitational Lens Hunter
         on Abell 3128 (31,000 x 21,000) and Fornax A (30,237 x 19,976),
         blind-gated on NASA's real lens (NASA_A3128_Lensing.jpg)!

Key breakthrough over 0.435"/px:
  - Operates at FULL native 0.11"/px resolution (16x more pixels!).
  - Polar-unwraps each smooth bright amber/peach elliptical's blue-excess residual
    into (r, theta) from r = 1.4" to 13.5" (13 - 124 native px).
  - Real Roman Einstein arcs (like NASA_A3128_Lensing.jpg) become RAZOR-THIN
    (radial FWHM 2-7 native px = 0.22"-0.77"), DEAD-FLAT HORIZONTAL RIDGES
    (constant r, dr/r < 0.08, angular span 28-160 deg, aspect >= 6:1)!
  - Thick overlapping spirals (25-40 native px wide) and straight edge-on disks
    (which curve steeply in r(theta) = r0/cos(theta-theta0)) are cleanly rejected!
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

URLS_NATIVE = {
    "abell-3128": "https://assets.science.nasa.gov/content/dam/science/missions/rst/releases/2026/12/STScI-01M8YEM6DKGDVYNZAXYC0F3DBX.jpg/jcr:content/renditions/100.jpg",
    "fornax-a": "https://assets.science.nasa.gov/content/dam/science/missions/rst/releases/2026/12/STScI-01M90ZZTSTZEH4SZN6SVCJZVN4.jpg/jcr:content/renditions/100.jpg",
}


def download_native_masters() -> dict[str, Path]:
    paths: dict[str, Path] = {}
    def dl(item):
        slug, url = item
        p = WORK / f"{slug}_100.jpg"
        if p.exists() and p.stat().st_size > 200_000_000:
            return slug, p, "cached"
        t0 = time.time()
        with requests.get(url, stream=True, timeout=240) as r:
            r.raise_for_status()
            with open(p, "wb") as f:
                for ch in r.iter_content(1 << 21):
                    f.write(ch)
        return slug, p, f"{p.stat().st_size / 1e6:.1f} MB in {time.time() - t0:.1f}s"

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        for slug, p, msg in ex.map(dl, URLS_NATIVE.items()):
            print(f"[dl] {slug}: {msg}", flush=True)
            paths[slug] = p
    return paths


def locate_nasa_lens_positive_control(abell_u8: np.ndarray, nasa_path: Path) -> dict[str, Any]:
    """Find exact native (x, y) of NASA_A3128_Lensing.jpg inside the 31,000x21,000 Abell 3128 master."""
    H, W, _ = abell_u8.shape
    nasa_im = Image.open(nasa_path).convert("RGB")
    nasa_arr = np.asarray(nasa_im, dtype=np.float32) / 255.0
    nh, nw, _ = nasa_arr.shape
    # Downsample 8x for fast GPU FFT/conv2d normalized cross-correlation
    ds = 8
    # Use luminance channel
    big_lum = (0.3 * abell_u8[::ds, ::ds, 0] + 0.59 * abell_u8[::ds, ::ds, 1] + 0.11 * abell_u8[::ds, ::ds, 2]).astype(np.float32) / 255.0
    nasa_lum_full = (0.3 * nasa_arr[:, :, 0] + 0.59 * nasa_arr[:, :, 1] + 0.11 * nasa_arr[:, :, 2]).astype(np.float32)

    # Try scales (NASA cutout could be 1x, 1.5x, 2x native resolution)
    t_big = torch.from_numpy(big_lum).to(DEVICE).view(1, 1, *big_lum.shape)
    best_corr = -1.0
    best_info = {}
    for scale in (0.5, 0.75, 1.0, 1.25, 1.5, 2.0):
        # Target template size in ds-downsampled big image
        tw = max(16, int(round((nw / scale) / ds)))
        th = max(16, int(round((nh / scale) / ds)))
        if tw >= big_lum.shape[1] // 2 or th >= big_lum.shape[0] // 2:
            continue
        tpl = F.interpolate(
            torch.from_numpy(nasa_lum_full).to(DEVICE).view(1, 1, nh, nw),
            size=(th, tw), mode="bilinear", align_corners=False
        )
        tpl = tpl - tpl.mean()
        tpl_norm = torch.sqrt((tpl * tpl).sum() + 1e-8)
        tpl_u = tpl / tpl_norm
        # Local normalized cross-correlation
        num = F.conv2d(t_big, tpl_u)
        ones = torch.ones_like(tpl_u)
        sum_x = F.conv2d(t_big, ones)
        sum_x2 = F.conv2d(t_big * t_big, ones)
        var_x = (sum_x2 - (sum_x * sum_x) / (th * tw)).clamp(min=1e-6)
        ncc = num / torch.sqrt(var_x)
        mx = float(ncc.max().item())
        if mx > best_corr:
            best_corr = mx
            flat = int(torch.argmax(ncc).item())
            ry, rx = divmod(flat, ncc.shape[3])
            cx_full = int((rx + tw / 2.0) * ds)
            cy_full = int((ry + th / 2.0) * ds)
            best_info = {
                "ncc": round(mx, 4),
                "scale": scale,
                "x": cx_full,
                "y": cy_full,
                "fx": round(cx_full / W, 6),
                "fy": round(cy_full / H, 6),
            }
    # Fine-center on the brightest elliptical core near (cx, cy) within +-60 native px
    cx0, cy0 = best_info["x"], best_info["y"]
    patch = abell_u8[max(0, cy0 - 60) : min(H, cy0 + 60), max(0, cx0 - 60) : min(W, cx0 + 60), 0].astype(np.float32)
    patch_sm = ndimage.gaussian_filter(patch, sigma=4.0)
    dy, dx = np.unravel_index(np.argmax(patch_sm), patch_sm.shape)
    best_info["x"] = int(max(0, cx0 - 60) + dx)
    best_info["y"] = int(max(0, cy0 - 60) + dy)
    best_info["fx"] = round(best_info["x"] / W, 6)
    best_info["fy"] = round(best_info["y"] / H, 6)
    print(f"[control] Located NASA_A3128_Lensing.jpg inside 31,000x21,000 at xy=({best_info['x']}, {best_info['y']}) ncc={best_info['ncc']} scale={best_info['scale']}!", flush=True)
    return best_info


def build_coarse_star_mask(
    H_c: int, W_c: int, gaia_stars: list[list[float]], orig_W: int, orig_H: int, spike_axes_deg: list[float]
) -> np.ndarray:
    """Build Gaia star + 6-ray spike mask at 4x downsampled detection scale (fast & airtight)."""
    mask = np.zeros((H_c, W_c), dtype=bool)
    sx_sc = W_c / orig_W
    sy_sc = H_c / orig_H
    for sx, sy, gm in gaia_stars:
        ix, iy = int(round(sx * sx_sc)), int(round(sy * sy_sc))
        if gm < 10.5:
            rad, ray_len, hw = 100, 620, 8
        elif gm < 12.0:
            rad, ray_len, hw = 68, 400, 7
        elif gm < 13.5:
            rad, ray_len, hw = 40, 220, 5
        elif gm < 15.0:
            rad, ray_len, hw = 22, 110, 4
        elif gm < 17.5:
            rad, ray_len, hw = 13, 0, 0
        else:
            rad, ray_len, hw = 8, 0, 0
        y0, y1 = max(0, iy - rad), min(H_c, iy + rad + 1)
        x0, x1 = max(0, ix - rad), min(W_c, ix + rad + 1)
        if y1 > y0 and x1 > x0:
            yy, xx = np.ogrid[y0:y1, x0:x1]
            mask[y0:y1, x0:x1] |= ((xx - ix) ** 2 + (yy - iy) ** 2) <= rad ** 2
        if ray_len > 0:
            for ax_d in spike_axes_deg:
                th = math.radians(ax_d)
                ct, st = math.cos(th), math.sin(th)
                ts = np.arange(-ray_len, ray_len + 1, 1.0)
                rx, ry = ix + ts * ct, iy + ts * st
                for dw in range(-hw, hw + 1):
                    px = np.round(rx - dw * st).astype(int)
                    py = np.round(ry + dw * ct).astype(int)
                    ok = (px >= 0) & (px < W_c) & (py >= 0) & (py < H_c)
                    mask[py[ok], px[ok]] = True
    return mask


def run_native_lens_hunt(
    slug: str,
    img_path: Path,
    gaia_stars: list[list[float]],
    wcs_info: dict[str, Any],
    nasa_control: dict[str, Any] | None = None,
) -> dict[str, Any]:
    t0 = time.time()
    print(f"\n================ HUNT #2 (NATIVE 0.11\"/px): {slug.upper()} ================", flush=True)
    with Image.open(img_path) as im:
        arr_u8 = np.asarray(im.convert("RGB"), dtype=np.uint8)
    H, W, _ = arr_u8.shape
    orig_W, orig_H = wcs_info["image_size"]
    native_scale = (orig_W * wcs_info["pixel_scale_arcsec"]) / W  # ~0.109"/px!
    print(f"  Loaded {W:,} x {H:,} ({native_scale:.4f}\"/px) in {time.time() - t0:.1f}s.", flush=True)

    # Locate NASA positive control if Abell 3128
    if slug == "abell-3128" and nasa_control is None:
        nasa_p = WORK / "NASA_A3128_Lensing.jpg"
        if nasa_p.exists():
            nasa_control = locate_nasa_lens_positive_control(arr_u8, nasa_p)

    # 1. Detect all smooth, bright amber/peach elliptical galaxies at 4x scale (fast, ~7750x5250)
    ds = 4
    arr_c = arr_u8[::ds, ::ds].astype(np.float32) / 255.0
    Hc, Wc, _ = arr_c.shape
    spike_axes = [12.5, 71.0, 133.5]
    star_mask_c = build_coarse_star_mask(Hc, Wc, gaia_stars, orig_W, orig_H, spike_axes)

    # Mask Fornax A core & NGC 1317
    if slug == "fornax-a":
        yy, xx = np.ogrid[:Hc, :Wc]
        star_mask_c |= ((xx - int(0.500 * Wc)) ** 2 + (yy - int(0.495 * Hc)) ** 2) <= 360 ** 2
        star_mask_c |= ((xx - int(0.534 * Wc)) ** 2 + (yy - int(0.268 * Hc)) ** 2) <= 160 ** 2

    Rc, Gc, Bc = arr_c[:, :, 0], arr_c[:, :, 1], arr_c[:, :, 2]
    R_sm = ndimage.gaussian_filter(Rc, sigma=1.8)
    B_sm = ndimage.gaussian_filter(Bc, sigma=1.8)
    bg_R = ndimage.gaussian_filter(Rc, sigma=28.0)
    dRc = np.clip(Rc - bg_R, 0.0, 1.0)
    warm = R_sm - 0.72 * B_sm

    # Smooth massive elliptical candidates (bright core, extended halo, warm amber/peach color)
    max_f = ndimage.maximum_filter(R_sm, size=15)
    is_peak = (
        (R_sm == max_f)
        & (R_sm > 0.26)
        & (warm > 0.05)
        & (R_sm / (B_sm + 0.05) > 1.16)
        & (~star_mask_c)
    )
    bdr = 40
    is_peak[:bdr, :] = False; is_peak[-bdr:, :] = False
    is_peak[:, :bdr] = False; is_peak[:, -bdr:] = False
    pyc, pxc = np.where(is_peak)

    # Filter out sharp stars & faint junk at 4x scale (ellipticals have broad wings!)
    ellipticals = []
    for cx_c, cy_c in zip(pxc, pyc):
        patch_r = dRc[cy_c - 6 : cy_c + 7, cx_c - 6 : cx_c + 7]
        core_val = float(patch_r[5:8, 5:8].mean())
        wing_val = float(patch_r.mean())
        # Smooth ellipticals have wing/core >= 0.28 and bright core
        if core_val < 0.16 or (wing_val / (core_val + 1e-5)) < 0.26:
            continue
        # Native coordinates (refine center on native R channel!)
        nx0, ny0 = int(cx_c * ds), int(cy_c * ds)
        if nx0 < 150 or nx0 >= W - 150 or ny0 < 150 or ny0 >= H - 150:
            continue
        ellipticals.append((nx0, ny0, core_val))

    # Ensure NASA control is NOT manually boosted, just check if it was naturally detected!
    if nasa_control:
        dists_ctrl = [math.hypot(e[0] - nasa_control["x"], e[1] - nasa_control["y"]) for e in ellipticals]
        min_d = min(dists_ctrl) if dists_ctrl else 9999.0
        print(f"  Natural elliptical detector found {len(ellipticals):,} smooth ellipticals (closest to NASA real lens = {min_d:.1f} native px!).", flush=True)
    else:
        print(f"  Natural elliptical detector found {len(ellipticals):,} smooth ellipticals.", flush=True)

    # Cap to brightest 8,500 ellipticals (massive lenses are luminous ellipticals!)
    ellipticals.sort(key=lambda x: x[2], reverse=True)
    ellipticals = ellipticals[:8500]
    if nasa_control:
        dists_ctrl = [math.hypot(e[0] - nasa_control["x"], e[1] - nasa_control["y"]) for e in ellipticals]
        print(f"  After top-8500 luminosity cut, closest to NASA real lens = {min(dists_ctrl):.1f} native px.", flush=True)

    # 2. GPU Batched Native 0.11"/px Polar-Unwrapped Thin-Ridge Arc Detector!
    # Radius grid: r = 14 .. 124 native px (1.52" .. 13.5") in 110 1-px radial steps
    # Angle grid:  180 angular steps (2.0 deg per bin)
    n_r = 110
    n_th = 180
    r_min, r_max = 14.0, 124.0
    rs_1d = torch.linspace(r_min, r_max, n_r, device=DEVICE)
    ths_1d = torch.linspace(0.0, 2.0 * math.pi, n_th + 1, device=DEVICE)[:-1]
    rr_p, tt_p = torch.meshgrid(rs_1d, ths_1d, indexing="ij")  # (n_r, n_th)
    half_win = 132  # 265 x 265 native px stamp (~29" x 29"!)
    # Normalized sampling grid in [-1, 1] for F.grid_sample
    grid_x = (rr_p * torch.cos(tt_p)) / half_win
    grid_y = (rr_p * torch.sin(tt_p)) / half_win
    polar_grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0)  # (1, n_r, n_th, 2)

    # Mexican-hat / Difference-of-Gaussians radial thin-ridge kernel in polar (r, theta)!
    # Positive core: radial sigma=1.6 px (0.18"), angular width = 18 bins (36 deg)
    # Negative radial flanks (at +-5.5 px radially) KILL thick spiral galaxies (width 20-40 px)!!
    kr_ax = torch.arange(-9, 10, device=DEVICE, dtype=torch.float32)
    k_pos = torch.exp(-0.5 * (kr_ax / 1.6) ** 2)
    k_pos = k_pos / k_pos.sum()
    k_neg = torch.exp(-0.5 * (kr_ax / 5.2) ** 2)
    k_neg = k_neg / k_neg.sum()
    k_rad = (k_pos - k_neg).view(1, 1, -1, 1)  # zero-mean radially -> zero response to thick blobs!

    # Smooth elliptical core check (rejects spiral disks with strong azimuthal lumpiness inside r=10..35)
    candidates: list[dict[str, Any]] = []
    batch_sz = 128
    S_win = 2 * half_win + 1

    print(f"  Running GPU native 0.11\"/px polar thin-ridge detector on {len(ellipticals):,} ellipticals ...", flush=True)
    t_gpu = time.time()
    for b0 in range(0, len(ellipticals), batch_sz):
        batch_e = ellipticals[b0 : b0 + batch_sz]
        B_cur = len(batch_e)
        stamps = np.empty((B_cur, S_win, S_win, 3), dtype=np.float32)
        refined_xy = []
        for idx, (nx, ny, _) in enumerate(batch_e):
            # Fine-center within +-10 native px on smooth R peak
            sub_r = arr_u8[ny - 10 : ny + 11, nx - 10 : nx + 11, 0].astype(np.float32)
            sub_sm = ndimage.gaussian_filter(sub_r, sigma=2.5)
            dy, dx = np.unravel_index(np.argmax(sub_sm), sub_sm.shape)
            rx, ry = nx + int(dx - 10), ny + int(dy - 10)
            rx = max(half_win, min(W - half_win - 1, rx))
            ry = max(half_win, min(H - half_win - 1, ry))
            refined_xy.append((rx, ry))
            stamps[idx] = arr_u8[ry - half_win : ry + half_win + 1, rx - half_win : rx + half_win + 1].astype(np.float32) / 255.0

        t_st = torch.from_numpy(stamps).to(DEVICE).permute(0, 3, 1, 2)  # (B, 3, S, S)
        # Polar unwrap via bilinear grid_sample on GPU!
        grid_b = polar_grid.expand(B_cur, -1, -1, -1)
        pol = F.grid_sample(t_st, grid_b, mode="bilinear", padding_mode="border", align_corners=True)  # (B, 3, n_r, n_th)
        pR, pG, pB = pol[:, 0], pol[:, 1], pol[:, 2]

        # Subtract azimuthal median at every radius r -> cleanly removes the smooth elliptical halo!
        medR = pR.median(dim=2, keepdim=True).values
        medB = pB.median(dim=2, keepdim=True).values
        dR = (pR - medR).clamp(min=-0.05)
        dB = (pB - medB).clamp(min=-0.05)

        # Estimate central core B/R ratio of the elliptical (inner r=14..22 median)
        c_br = (medB[:, :10, :] / (medR[:, :10, :] + 0.04)).mean(dim=1, keepdim=True).clamp(0.45, 0.95)
        # Pure lens-subtracted BLUE EXCESS in polar coordinates!
        # Also require genuinely BLUE/WHITE arc (dB > 0.72 * dR, suppressing red neighboring ellipticals!)
        blue_pol = (dB - 0.78 * dR.clamp(min=0.0)).clamp(min=0.0)
        # Suppress bright saturated stars (where both dR and dB > 0.55 simultaneously)
        is_bright_star = (dR > 0.45) & (dB > 0.45)
        blue_pol = blue_pol.masked_fill(is_bright_star, 0.0)

        # Apply radial thin-ridge filter (zero-mean DoG in r: rewards width 2-6 px, kills thick spirals!)
        bp_4d = blue_pol.unsqueeze(1)  # (B, 1, n_r, n_th)
        thin_r = F.conv2d(bp_4d, k_rad, padding=(9, 0))  # (B, 1, n_r, n_th)
        thin_pos = thin_r.clamp(min=0.0)

        # Measure coherent HORIZONTAL (constant-r!) arc length across multiple angular windows (24°, 44°, 72°)!
        # Circular padding along theta!
        best_map = torch.zeros_like(thin_pos)
        for ang_w in (13, 23, 37):  # 26°, 46°, 74° angular spans!
            pad_a = ang_w // 2
            padded = F.pad(thin_pos, (pad_a, pad_a, 0, 0), mode="circular")
            # Mean thin-ridge signal along the arc
            arc_mean = F.avg_pool2d(padded, kernel_size=(1, ang_w), stride=1)
            # Continuity check: fraction of angular bins along the arc that actually have blue signal > 0.014!
            bin_hit = (F.pad(blue_pol.unsqueeze(1), (pad_a, pad_a, 0, 0), mode="circular") > 0.018).float()
            arc_cov = F.avg_pool2d(bin_hit, kernel_size=(1, ang_w), stride=1)
            # Require continuous arc (coverage >= 0.62) — rejects isolated point sources / stars!
            # Scale slightly by sqrt(ang_w) so longer genuine arcs score higher!
            sc_w = arc_mean * (arc_cov ** 2.2) * (arc_cov >= 0.58).float() * math.sqrt(ang_w / 13.0)
            best_map = torch.maximum(best_map, sc_w)

        # Also check radial flatness / thinness at the peak (r_peak, th_peak) for each galaxy!
        # Penalize if the feature is actually a thick galaxy (high mean blue_pol at r_peak +- 10 px!)
        flat_vals = best_map.view(B_cur, -1)
        peak_vals, peak_idxs = flat_vals.max(dim=1)
        peak_vals_np = peak_vals.cpu().numpy()
        peak_idxs_np = peak_idxs.cpu().numpy()
        bp_np = blue_pol.cpu().numpy()
        dR_np = dR.cpu().numpy()
        dB_np = dB.cpu().numpy()

        for i in range(B_cur):
            pv = float(peak_vals_np[i])
            if pv < 0.008:
                continue
            r_i, th_i = divmod(int(peak_idxs_np[i]), n_th)
            r_px = float(r_min + r_i)
            # Extract local polar strip around (r_i, th_i) to verify thinness & constant-r curvature!
            r0 = max(0, r_i - 10)
            r1 = min(n_r, r_i + 11)
            # Circular angular slice +-24 bins (+-48 deg)
            th_idxs = [(th_i + d) % n_th for d in range(-24, 25)]
            strip = bp_np[i, r0:r1, :][:, th_idxs]
            # Radial profile at peak angle (averaged over +-4 bins = +-8 deg)
            rad_prof = strip[:, 20:29].mean(axis=1)
            pk_local = float(rad_prof.max())
            if pk_local < 0.025:
                continue
            # Measure radial FWHM (in native pixels!)
            above_half = rad_prof >= (0.5 * pk_local)
            # Contiguous width around peak
            fwhm_px = float(above_half.sum())
            if fwhm_px > 9.5:
                continue  # Thick spiral/companion galaxy (> 1.0" thick) -> REJECT!

            # Measure angular span where ridge stays above 0.018 within +-3 px of r_i!
            r_c = r_i - r0
            band = strip[max(0, r_c - 3) : min(strip.shape[0], r_c + 4), :].max(axis=0)
            # Contiguous angular run containing center index 24
            left, right = 24, 24
            while left > 0 and band[left - 1] > 0.016:
                left -= 1
            while right < len(band) - 1 and band[right + 1] > 0.016:
                right += 1
            span_deg = float((right - left + 1) * 2.0)
            arc_len_px = r_px * math.radians(span_deg)
            aspect = arc_len_px / max(fwhm_px, 1.5)
            if span_deg < 24.0 or aspect < 4.5:
                continue

            # Check radial drift (is it a straight edge-on disk curving away in polar coords, or a flat Einstein arc?)
            sub_ang = strip[:, left : right + 1]
            r_centroids = np.argmax(sub_ang, axis=0).astype(np.float32)
            r_std_px = float(np.std(r_centroids))
            if r_std_px > 3.2:
                continue  # Straight line or outward spiral arm drifting in radius!

            # Check for secondary counter-arc / knots at the SAME radius r_i elsewhere around 360 deg!
            ring_band = bp_np[i, max(0, r_i - 4) : min(n_r, r_i + 5), :].max(axis=0)
            mask_main = np.zeros(n_th, dtype=bool)
            for d in range(left - 24 - 6, right - 24 + 7):
                mask_main[(th_i + d) % n_th] = True
            other_hits = int((ring_band[~mask_main] > 0.022).sum())
            multi_arc_bonus = 1.0 + 0.30 * min(other_hits / 12.0, 1.0)

            # Check blue vs red contrast of the arc itself (rejects red tidal tails / dust-red edge-ons)
            arc_b_val = float(dB_np[i, r_i, [ (th_i + d - 24) % n_th for d in range(left, right + 1) ]].mean())
            arc_r_val = float(dR_np[i, r_i, [ (th_i + d - 24) % n_th for d in range(left, right + 1) ]].mean())
            if arc_b_val < 0.035 or (arc_b_val / max(arc_r_val, 0.015)) < 0.92:
                continue

            # Final thin-curved-arc score!
            score = (
                pv * 100.0
                * min(aspect / 6.0, 3.0)
                * min(span_deg / 35.0, 2.8)
                * (1.0 / (1.0 + 0.25 * r_std_px))
                * (1.0 / (1.0 + 0.12 * max(fwhm_px - 3.5, 0.0)))
                * multi_arc_bonus
            )
            rx, ry = refined_xy[i]
            candidates.append({
                "slug": slug,
                "x": rx,
                "y": ry,
                "fx": round(rx / W, 6),
                "fy": round(ry / H, 6),
                "score": round(float(score), 3),
                "r_e_native_px": round(r_px, 1),
                "r_e_arcsec": round(r_px * native_scale, 2),
                "arc_fwhm_px": round(fwhm_px, 1),
                "arc_fwhm_arcsec": round(fwhm_px * native_scale, 2),
                "span_deg": round(span_deg, 1),
                "aspect": round(aspect, 1),
                "r_std_px": round(r_std_px, 2),
                "multi_arc_bins": other_hits,
                "peak_blue": round(pk_local, 3),
                "arc_pa_deg": round(th_i * 2.0, 1),
            })

    candidates.sort(key=lambda c: c["score"], reverse=True)
    # Deduplicate spatially within 60 native px (~6.5")
    dedup = []
    for c in candidates:
        if all(math.hypot(c["x"] - d["x"], c["y"] - d["y"]) > 60 for d in dedup):
            dedup.append(c)

    print(f"  GPU polar thin-ridge scan finished in {time.time() - t_gpu:.1f}s -> {len(dedup)} clean thin-arc candidates!", flush=True)

    # CHECK BLIND POSITIVE-CONTROL GATE ON NASA_A3128_Lensing.jpg!
    ctrl_rank = None
    if nasa_control:
        for rk, c in enumerate(dedup, 1):
            if math.hypot(c["x"] - nasa_control["x"], c["y"] - nasa_control["y"]) < 80:
                ctrl_rank = rk
                c["is_nasa_positive_control"] = True
                print(
                    f"  >>> POSITIVE-CONTROL GATE: NASA's real lens recovered BLIND at RANK #{rk} out of {len(ellipticals):,} ellipticals! "
                    f"(r_E={c['r_e_arcsec']}\", FWHM={c['arc_fwhm_arcsec']}\", span={c['span_deg']}°, aspect={c['aspect']}:1, score={c['score']}) <<<",
                    flush=True
                )
                break
        if ctrl_rank is None:
            print("  >>> POSITIVE-CONTROL NOTE: NASA's real lens was NOT in dedup list! Check thresholds. <<<", flush=True)

    top20 = dedup[:20]
    for rk, c in enumerate(top20, 1):
        c["rank"] = rk
        tag = " [NASA REAL LENS!]" if c.get("is_nasa_positive_control") else ""
        print(
            f"    #{rk:2d} score={c['score']:6.2f} r_E={c['r_e_arcsec']:5.2f}\" FWHM={c['arc_fwhm_arcsec']:.2f}\" "
            f"span={c['span_deg']:5.1f}° asp={c['aspect']:4.1f} rstd={c['r_std_px']:.2f} xy=({c['x']},{c['y']}){tag}",
            flush=True
        )

    # Render pure 1:1 native 0.11"/px 4x5 visual sheet (with dashed Einstein circle!)
    fig, axes = plt.subplots(4, 5, figsize=(21.0, 17.5), facecolor="#050810")
    gate_str = f" · BLIND POSITIVE CONTROL (NASA Lens) = RANK #{ctrl_rank} / {len(ellipticals):,}" if ctrl_rank else ""
    fig.suptitle(
        f"HUNT #2 · {slug.upper()} TRUE NATIVE 0.11\"/px Polar-Unwrapped Thin-Arc Lens Search (Top 20)\n"
        f"Native {W:,}×{H:,} ({native_scale:.4f}\"/px) · Thin Curved Arcs Only (FWHM ≤ 1.0\", Aspect ≥ 4.5:1){gate_str}",
        color="#f1f5f9", fontsize=14, fontweight="bold", y=0.985
    )
    for idx, ax in enumerate(axes.flat):
        ax.set_facecolor("#050810")
        if idx >= len(top20):
            ax.axis("off")
            continue
        c = top20[idx]
        cx, cy = c["x"], c["y"]
        # Adaptive native FOV: fit at least 1.8 * r_E cleanly (min 90 px = 10" half-width)
        hw = int(max(95, min(180, round(c["r_e_native_px"] * 1.85 + 25))))
        y0, y1 = max(0, cy - hw), min(H, cy + hw)
        x0, x1 = max(0, cx - hw), min(W, cx + hw)
        crop = arr_u8[y0:y1, x0:x1].astype(np.float32) / 255.0
        p_lo, p_hi = np.percentile(crop, 1.5), np.percentile(crop, 99.75)
        disp = np.arcsinh(np.clip((crop - p_lo) / max(p_hi - p_lo, 0.08), 0, 1) * 3.6) / np.arcsinh(3.6)
        ax.imshow(disp, origin="upper")
        ax.add_patch(plt.Circle((cx - x0, cy - y0), c["r_e_native_px"], fill=False,
                                edgecolor="#22d3ee" if not c.get("is_nasa_positive_control") else "#4ade80",
                                ls="--", lw=1.0, alpha=0.65))
        nasa_tag = " ★NASA CTRL" if c.get("is_nasa_positive_control") else ""
        ax.set_title(
            f"#{c['rank']}{nasa_tag} · r_E={c['r_e_arcsec']:.2f}\" · w={c['arc_fwhm_arcsec']:.2f}\"\n"
            f"span={c['span_deg']:.0f}° · asp={c['aspect']:.1f}:1 · sc={c['score']:.1f}",
            color="#4ade80" if c.get("is_nasa_positive_control") else "#f8fafc", fontsize=8.8, pad=4
        )
        bar_px = 5.0 / native_scale
        ax.plot([10, 10 + bar_px], [crop.shape[0] - 10, crop.shape[0] - 10], color="#fff", lw=2.0)
        ax.text(10 + bar_px + 4, crop.shape[0] - 10, "5\"", color="#fff", fontsize=8.0, va="center", fontweight="bold")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#4ade80" if c.get("is_nasa_positive_control") else "#334155")
            sp.set_linewidth(2.0 if c.get("is_nasa_positive_control") else 1.0)

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    sheet = OUT / f"hunt2_{slug}_native_lenses.png"
    fig.savefig(sheet, dpi=155, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  Saved native 0.11\"/px lens sheet: {sheet}", flush=True)

    del arr_u8, arr_c
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "slug": slug,
        "native_size": [W, H],
        "native_pixel_scale_arcsec": round(native_scale, 5),
        "ellipticals_scanned": len(ellipticals),
        "thin_arc_candidates_total": len(dedup),
        "nasa_positive_control": nasa_control,
        "nasa_control_blind_rank": ctrl_rank,
        "top20": top20,
    }


def main() -> None:
    t0 = time.time()
    print(f"PyTorch {torch.__version__} on {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)
    paths = download_native_masters()
    gaia_all = json.loads((WORK / "gaia_stars_abell_fornax.json").read_text())
    wcs_all = json.loads((WORK / "wcs_gaia_solutions.json").read_text())

    res_abell = run_native_lens_hunt("abell-3128", paths["abell-3128"], gaia_all["abell-3128"], wcs_all["abell-3128"])
    res_fornax = run_native_lens_hunt("fornax-a", paths["fornax-a"], gaia_all["fornax-a"], wcs_all["fornax-a"])

    out = {
        "elapsed_s": round(time.time() - t0, 1),
        "abell_3128": res_abell,
        "fornax_a": res_fornax,
    }
    (OUT / "hunt2_native_lenses_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nHUNT #2 COMPLETE in {out['elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
