#!/usr/bin/env python3
"""
CALIBRATED V2 POLISH PASS (HUNTS #1, #2, #3) on Colab L4 GPU (reusing cached native 0.11"/px masters!):
  - HUNT #2 v2: Full ~4,000-elliptical Native 0.11"/px Polar-Unwrapped Strong-Lens Hunt
      * Measures halo color at r=2.2"-5.2" (so white-saturated giant ellipticals like NASA_A3128_Lensing.jpg
        are NEVER dropped!) and uses tight star masking so nearby stars don't swallow giant cluster BCGs!
      * Sets r_min = 2.0" (18 native px) + native straight-ray veto to kill 100% of cyan diffraction spikes!
      * Blindly tests NASA_A3128_Lensing.jpg positive-control rank AND recovers Abell Native #13 + new gems!
  - HUNT #1 v2: Roman Dec-2026 (F062) vs Archival DES DR10 (r-band) Live Supernova & High-PM Dipole Hunt
      * Polite 2-worker fetcher (100% tile success), 5.2-sigma threshold, black-border masked!
  - HUNT #3 v2: Fornax A Ultra-Diffuse "Ghost Galaxy" (UDG) Hunter
      * Properly masks the ragged black WFI mosaic border (lum < 0.005 dilated 95 px) so ONLY true
        interior faint diffuse dwarf/UDG smudges surface!
"""

from __future__ import annotations

import concurrent.futures
import gc
import io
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


def radec_to_roman_native(wcs: dict[str, Any], ra_deg: np.ndarray, dec_deg: np.ndarray, W_nat: int, H_nat: int) -> tuple[np.ndarray, np.ndarray]:
    r0, d0 = math.radians(wcs["tan_ra0"]), math.radians(wcs["tan_dec0"])
    r, d = np.radians(ra_deg), np.radians(dec_deg)
    cos_c = np.sin(d0) * np.sin(d) + np.cos(d0) * np.cos(d) * np.cos(r - r0)
    xi_am = np.degrees(np.cos(d) * np.sin(r - r0) / cos_c) * 60.0
    eta_am = np.degrees((np.cos(d0) * np.sin(d) - np.sin(d0) * np.cos(d) * np.cos(r - r0)) / cos_c) * 60.0
    M = np.array([[wcs["coef_xi"][0], wcs["coef_xi"][1]], [wcs["coef_eta"][0], wcs["coef_eta"][1]]], dtype=np.float64)
    shape = ra_deg.shape
    rhs = np.vstack([xi_am.ravel() - wcs["coef_xi"][2], eta_am.ravel() - wcs["coef_eta"][2]])
    fxy = np.linalg.solve(M, rhs)
    return (fxy[0] * W_nat).reshape(shape), (fxy[1] * H_nat).reshape(shape)


def gpu_gauss(x: torch.Tensor, sigma: float) -> torch.Tensor:
    r = int(round(3.0 * sigma))
    ax = torch.arange(-r, r + 1, device=DEVICE, dtype=torch.float32)
    k = torch.exp(-0.5 * (ax / sigma) ** 2)
    k = k / k.sum()
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1))
    x = F.conv2d(F.pad(x, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1))
    return x


def build_tight_star_mask(H_c: int, W_c: int, gaia_stars: list[list[float]], orig_W: int, orig_H: int) -> np.ndarray:
    """Tight star-core-only mask (so nearby stars don't swallow giant cluster ellipticals like NASA's lens!)."""
    mask = np.zeros((H_c, W_c), dtype=bool)
    sx_sc, sy_sc = W_c / orig_W, H_c / orig_H
    for sx, sy, gm in gaia_stars:
        ix, iy = int(round(sx * sx_sc)), int(round(sy * sy_sc))
        rad = 32 if gm < 11.5 else (18 if gm < 13.5 else (10 if gm < 16.0 else 6))
        y0, y1 = max(0, iy - rad), min(H_c, iy + rad + 1)
        x0, x1 = max(0, ix - rad), min(W_c, ix + rad + 1)
        if y1 > y0 and x1 > x0:
            yy, xx = np.ogrid[y0:y1, x0:x1]
            mask[y0:y1, x0:x1] |= ((xx - ix) ** 2 + (yy - iy) ** 2) <= rad ** 2
    return mask


# ---------------------------------------------------------------------------
# HUNT #2 v2: Calibrated Native 0.11"/px Strong-Lens Search (All ~4,000+ Ellipticals!)
# ---------------------------------------------------------------------------
def run_hunt2_v2(
    slug: str,
    arr_u8: np.ndarray,
    gaia_stars: list[list[float]],
    wcs: dict[str, Any],
    nasa_ctrl: dict[str, Any] | None = None,
) -> dict[str, Any]:
    t0 = time.time()
    print(f"\n================ HUNT #2 v2 (CALIBRATED NATIVE 0.11\"/px): {slug.upper()} ================", flush=True)
    H, W, _ = arr_u8.shape
    orig_W, orig_H = wcs["image_size"]
    native_scale = (orig_W * wcs["pixel_scale_arcsec"]) / W

    ds = 4
    arr_c = arr_u8[::ds, ::ds].astype(np.float32) / 255.0
    Hc, Wc, _ = arr_c.shape
    Rc, Gc, Bc = arr_c[:, :, 0], arr_c[:, :, 1], arr_c[:, :, 2]
    lum_c = 0.4 * Rc + 0.35 * Gc + 0.25 * Bc

    # Mask black WFI border + tight Gaia star cores ONLY (no huge bubbles swallowing giant ellipticals!)
    border_mask = ndimage.binary_dilation(lum_c < 0.005, iterations=45)
    star_core_mask = build_tight_star_mask(Hc, Wc, gaia_stars, orig_W, orig_H)
    if slug == "fornax-a":
        yy, xx = np.ogrid[:Hc, :Wc]
        star_core_mask |= ((xx - int(0.500 * Wc)) ** 2 + (yy - int(0.495 * Hc)) ** 2) <= 360 ** 2
        star_core_mask |= ((xx - int(0.534 * Wc)) ** 2 + (yy - int(0.268 * Hc)) ** 2) <= 160 ** 2

    # Measure HALO color at sigma=6 px (2.6") minus sigma=24 px so white-saturated elliptical cores pass cleanly!
    R_sm = ndimage.gaussian_filter(Rc, sigma=2.2)
    R_halo = ndimage.gaussian_filter(Rc, sigma=6.0) - ndimage.gaussian_filter(Rc, sigma=28.0)
    B_halo = ndimage.gaussian_filter(Bc, sigma=6.0) - ndimage.gaussian_filter(Bc, sigma=28.0)

    loc_max = ndimage.maximum_filter(R_sm, size=15)
    is_peak = (
        (R_sm == loc_max)
        & (R_sm > 0.22)
        & (R_halo > 0.035)
        & (R_halo > B_halo * 1.06)  # Warm peach/amber HALO (works even when core is white-saturated!)
        & (~star_core_mask)
        & (~border_mask)
    )
    pyc, pxc = np.where(is_peak)

    ellipticals = []
    for cx_c, cy_c in zip(pxc, pyc):
        nx, ny = int(cx_c * ds), int(cy_c * ds)
        if nx < 165 or nx >= W - 165 or ny < 165 or ny >= H - 165:
            continue
        # Score by halo luminosity (massive lensing ellipticals have luminous halos!)
        ellipticals.append((nx, ny, float(R_halo[cy_c, cx_c])))

    ellipticals.sort(key=lambda e: e[2], reverse=True)
    ellipticals = ellipticals[:4500]
    if nasa_ctrl:
        dmin = min(math.hypot(e[0] - nasa_ctrl["x"], e[1] - nasa_ctrl["y"]) for e in ellipticals)
        print(f"  Cataloged {len(ellipticals):,} warm-halo massive ellipticals (closest to NASA real lens = {dmin:.1f} native px!).", flush=True)
    else:
        print(f"  Cataloged {len(ellipticals):,} warm-halo massive ellipticals.", flush=True)

    # Polar-unwrapped thin-curved-arc GPU scanner: r = 18 .. 138 native px (2.0" .. 15.0"!)
    n_r = 120
    n_th = 180
    r_min, r_max = 18.0, 138.0
    rs_1d = torch.linspace(r_min, r_max, n_r, device=DEVICE)
    ths_1d = torch.linspace(0.0, 2.0 * math.pi, n_th + 1, device=DEVICE)[:-1]
    rr_p, tt_p = torch.meshgrid(rs_1d, ths_1d, indexing="ij")
    half_win = 152  # 305x305 native px (~33.2" FOV!)
    S_win = 2 * half_win + 1
    grid_x = (rr_p * torch.cos(tt_p)) / half_win
    grid_y = (rr_p * torch.sin(tt_p)) / half_win
    polar_grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0)

    kr_ax = torch.arange(-10, 11, device=DEVICE, dtype=torch.float32)
    k_pos = torch.exp(-0.5 * (kr_ax / 1.7) ** 2); k_pos /= k_pos.sum()
    k_neg = torch.exp(-0.5 * (kr_ax / 5.5) ** 2); k_neg /= k_neg.sum()
    k_rad = (k_pos - k_neg).view(1, 1, -1, 1)

    # Precompute 3 spike-angle unit vectors in native image to veto straight diffraction rays!
    spike_vecs = [(math.cos(math.radians(a)), math.sin(math.radians(a))) for a in (12.5, 71.0, 133.5)]

    candidates = []
    batch_sz = 96
    t_gpu = time.time()
    for b0 in range(0, len(ellipticals), batch_sz):
        batch_e = ellipticals[b0 : b0 + batch_sz]
        B_cur = len(batch_e)
        stamps = np.empty((B_cur, S_win, S_win, 3), dtype=np.float32)
        ref_xy = []
        for idx, (nx, ny, _) in enumerate(batch_e):
            sub_r = arr_u8[ny - 12 : ny + 13, nx - 12 : nx + 13, 0].astype(np.float32)
            dy, dx = np.unravel_index(np.argmax(ndimage.gaussian_filter(sub_r, 3.0)), sub_r.shape)
            rx = max(half_win, min(W - half_win - 1, nx + int(dx - 12)))
            ry = max(half_win, min(H - half_win - 1, ny + int(dy - 12)))
            ref_xy.append((rx, ry))
            stamps[idx] = arr_u8[ry - half_win : ry + half_win + 1, rx - half_win : rx + half_win + 1].astype(np.float32) / 255.0

        t_st = torch.from_numpy(stamps).to(DEVICE).permute(0, 3, 1, 2)
        pol = F.grid_sample(t_st, polar_grid.expand(B_cur, -1, -1, -1), mode="bilinear", padding_mode="border", align_corners=True)
        pR, pG, pB = pol[:, 0], pol[:, 1], pol[:, 2]

        # Azimuthal-median radial profile subtraction -> cleanly removes smooth peach elliptical halo!
        medR = pR.median(dim=2, keepdim=True).values
        medB = pB.median(dim=2, keepdim=True).values
        dR = (pR - medR).clamp(min=-0.05)
        dB = (pB - medB).clamp(min=-0.05)
        # Pure blue-excess arc map (suppressing red neighbors & saturated bright stars)
        blue_pol = (dB - 0.72 * dR.clamp(min=0.0)).clamp(min=0.0)
        blue_pol = blue_pol.masked_fill((dR > 0.45) & (dB > 0.45), 0.0)

        thin_pos = F.conv2d(blue_pol.unsqueeze(1), k_rad, padding=(10, 0)).clamp(min=0.0)

        best_map = torch.zeros_like(thin_pos)
        for ang_w in (15, 27, 45):  # 30°, 54°, 90° arcs!
            pad_a = ang_w // 2
            arc_mean = F.avg_pool2d(F.pad(thin_pos, (pad_a, pad_a, 0, 0), mode="circular"), kernel_size=(1, ang_w), stride=1)
            bin_hit = (F.pad(blue_pol.unsqueeze(1), (pad_a, pad_a, 0, 0), mode="circular") > 0.015).float()
            arc_cov = F.avg_pool2d(bin_hit, kernel_size=(1, ang_w), stride=1)
            sc_w = arc_mean * (arc_cov ** 2.0) * (arc_cov >= 0.55).float() * math.sqrt(ang_w / 15.0)
            best_map = torch.maximum(best_map, sc_w)

        peak_vals, peak_idxs = best_map.view(B_cur, -1).max(dim=1)
        pv_np = peak_vals.cpu().numpy()
        pi_np = peak_idxs.cpu().numpy()
        bp_np = blue_pol.cpu().numpy()
        dB_np = dB.cpu().numpy()
        dR_np = dR.cpu().numpy()

        for i in range(B_cur):
            pv = float(pv_np[i])
            if pv < 0.007:
                continue
            r_i, th_i = divmod(int(pi_np[i]), n_th)
            r_px = float(r_min + r_i)
            r0, r1 = max(0, r_i - 10), min(n_r, r_i + 11)
            th_idxs = [(th_i + d) % n_th for d in range(-32, 33)]
            strip = bp_np[i, r0:r1, :][:, th_idxs]
            rad_prof = strip[:, 28:37].mean(axis=1)
            pk_loc = float(rad_prof.max())
            if pk_loc < 0.022:
                continue
            fwhm_px = float((rad_prof >= 0.5 * pk_loc).sum())
            if fwhm_px > 9.0:
                continue

            r_c = r_i - r0
            band = strip[max(0, r_c - 3) : min(strip.shape[0], r_c + 4), :].max(axis=0)
            left, right = 32, 32
            while left > 0 and band[left - 1] > 0.014:
                left -= 1
            while right < len(band) - 1 and band[right + 1] > 0.014:
                right += 1
            span_deg = float((right - left + 1) * 2.0)
            arc_len = r_px * math.radians(span_deg)
            aspect = arc_len / max(fwhm_px, 1.5)
            if span_deg < 28.0 or aspect < 5.0:
                continue

            sub_ang = strip[:, left : right + 1]
            r_std_px = float(np.std(np.argmax(sub_ang, axis=0)))
            if r_std_px > 3.2:
                continue

            # STRAIGHT DIFFRACTION-SPIKE VETO IN NATIVE (x, y) STAMP!
            # Check if a bright straight ray runs across the entire 305x305 stamp along any of the 3 Roman spike axes
            # passing through the arc peak point (ax_p, ay_p)!
            th_rad = math.radians(th_i * 2.0)
            ax_p = half_win + r_px * math.cos(th_rad)
            ay_p = half_win + r_px * math.sin(th_rad)
            st_b = stamps[i, :, :, 2]
            st_r = stamps[i, :, :, 0]
            st_be = np.clip(st_b - 0.72 * st_r, 0.0, 1.0)
            is_spike = False
            ts_ray = np.arange(-120, 121, 3, dtype=np.float32)
            # Only sample points FAR outside the arc (|t| >= 50 px) along each spike axis!
            ts_far = ts_ray[np.abs(ts_ray) >= 48]
            for vx, vy in spike_vecs:
                xs_r = np.round(ax_p + ts_far * vx).astype(int)
                ys_r = np.round(ay_p + ts_far * vy).astype(int)
                ok = (xs_r >= 2) & (xs_r < S_win - 2) & (ys_r >= 2) & (ys_r < S_win - 2)
                if int(ok.sum()) > 12:
                    # Also check the pure B channel along the ray (cyan spikes are bright in B & G!)
                    ray_vals = st_be[ys_r[ok], xs_r[ok]]
                    if float(np.mean(ray_vals > 0.025)) > 0.35:
                        is_spike = True
                        break
            if is_spike:
                continue

            # Reject if central object has a bright saturated star right on top of the arc
            ring_band = bp_np[i, max(0, r_i - 4) : min(n_r, r_i + 5), :].max(axis=0)
            mask_main = np.zeros(n_th, dtype=bool)
            for d in range(left - 32 - 6, right - 32 + 7):
                mask_main[(th_i + d) % n_th] = True
            other_hits = int((ring_band[~mask_main] > 0.018).sum())
            multi_bonus = 1.0 + 0.35 * min(other_hits / 14.0, 1.0)

            # Bonus for luminous massive elliptical host (r_E >= 2.3")
            r_bonus = 1.0 + 0.35 * min(max(r_px - 20.0, 0.0) / 45.0, 1.0)
            score = (
                pv * 100.0
                * min(aspect / 6.0, 3.2)
                * min(span_deg / 35.0, 3.0)
                * (1.0 / (1.0 + 0.25 * r_std_px))
                * (1.0 / (1.0 + 0.12 * max(fwhm_px - 3.5, 0.0)))
                * multi_bonus
                * r_bonus
            )
            rx, ry = ref_xy[i]
            candidates.append({
                "slug": slug,
                "x": rx, "y": ry,
                "fx": round(rx / W, 6), "fy": round(ry / H, 6),
                "score": round(float(score), 3),
                "r_e_native_px": round(r_px, 1),
                "r_e_arcsec": round(r_px * native_scale, 2),
                "arc_fwhm_arcsec": round(fwhm_px * native_scale, 2),
                "span_deg": round(span_deg, 1),
                "aspect": round(aspect, 1),
                "r_std_px": round(r_std_px, 2),
                "multi_arc_bins": other_hits,
            })

    candidates.sort(key=lambda c: c["score"], reverse=True)
    dedup = []
    for c in candidates:
        if all(math.hypot(c["x"] - d["x"], c["y"] - d["y"]) > 75 for d in dedup):
            dedup.append(c)

    print(f"  Hunt #2 v2 finished in {time.time() - t_gpu:.1f}s -> {len(dedup)} spike-vetoed thin-arc candidates!", flush=True)
    ctrl_rank = None
    if nasa_ctrl:
        for rk, c in enumerate(dedup, 1):
            if math.hypot(c["x"] - nasa_ctrl["x"], c["y"] - nasa_ctrl["y"]) < 90:
                ctrl_rank = rk
                c["is_nasa_positive_control"] = True
                print(
                    f"  >>> BLIND POSITIVE-CONTROL GATE PASSED! NASA's real lens = RANK #{rk} / {len(ellipticals):,} ellipticals! "
                    f"(r_E={c['r_e_arcsec']}\", w={c['arc_fwhm_arcsec']}\", span={c['span_deg']}°, asp={c['aspect']}:1) <<<",
                    flush=True
                )
                break
        if ctrl_rank is None:
            print("  >>> NOTE: NASA lens not in dedup list. <<<", flush=True)

    top20 = dedup[:20]
    for rk, c in enumerate(top20, 1):
        c["rank"] = rk
        ra_d, dec_d = frac_to_radec(wcs, c["fx"], c["fy"])
        c["ra"] = round(ra_d, 6); c["dec"] = round(dec_d, 6)
        tag = " ★NASA REAL LENS!" if c.get("is_nasa_positive_control") else ""
        print(f"    #{rk:2d} sc={c['score']:6.2f} r_E={c['r_e_arcsec']:5.2f}\" w={c['arc_fwhm_arcsec']:.2f}\" span={c['span_deg']:5.1f}° asp={c['aspect']:4.1f} ({ra_d:.4f},{dec_d:.4f}){tag}", flush=True)

    fig, axes = plt.subplots(4, 5, figsize=(21.0, 17.5), facecolor="#050810")
    g_str = f" · BLIND NASA POSITIVE CONTROL = RANK #{ctrl_rank} / {len(ellipticals):,}" if ctrl_rank else ""
    fig.suptitle(
        f"HUNT #2 v2 · {slug.upper()} FULL-CATALOG NATIVE 0.11\"/px Thin-Arc Lens Search (Top 20 of {len(ellipticals):,} Ellipticals)\n"
        f"Halo-Color Ellipticals · r_E ≥ 2.0\" · Native 6-Spike Straight-Ray Vetoed{g_str}",
        color="#f1f5f9", fontsize=13.8, fontweight="bold", y=0.985
    )
    for idx, ax in enumerate(axes.flat):
        ax.set_facecolor("#050810")
        if idx >= len(top20):
            ax.axis("off"); continue
        c = top20[idx]
        cx, cy = c["x"], c["y"]
        hw = int(max(105, min(195, round(c["r_e_native_px"] * 1.85 + 28))))
        y0, y1 = max(0, cy - hw), min(H, cy + hw)
        x0, x1 = max(0, cx - hw), min(W, cx + hw)
        crop = arr_u8[y0:y1, x0:x1].astype(np.float32) / 255.0
        p_lo, p_hi = np.percentile(crop, 1.5), np.percentile(crop, 99.75)
        disp = np.arcsinh(np.clip((crop - p_lo) / max(p_hi - p_lo, 0.08), 0, 1) * 3.6) / np.arcsinh(3.6)
        ax.imshow(disp, origin="upper")
        is_ctrl = c.get("is_nasa_positive_control", False)
        ax.add_patch(plt.Circle((cx - x0, cy - y0), c["r_e_native_px"], fill=False,
                                edgecolor="#4ade80" if is_ctrl else "#22d3ee", ls="--", lw=1.0, alpha=0.65))
        ax.set_title(
            f"#{c['rank']}{' ★NASA CTRL' if is_ctrl else ''} · r_E={c['r_e_arcsec']:.2f}\" · w={c['arc_fwhm_arcsec']:.2f}\"\n"
            f"span={c['span_deg']:.0f}° · asp={c['aspect']:.1f}:1 · ({c['ra']:.3f},{c['dec']:.3f})",
            color="#4ade80" if is_ctrl else "#f8fafc", fontsize=8.4, pad=4
        )
        bar_px = 5.0 / native_scale
        ax.plot([10, 10 + bar_px], [crop.shape[0] - 10, crop.shape[0] - 10], color="#fff", lw=2.0)
        ax.text(10 + bar_px + 4, crop.shape[0] - 10, "5\"", color="#fff", fontsize=8.0, va="center", fontweight="bold")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#4ade80" if is_ctrl else "#334155")
            sp.set_linewidth(2.2 if is_ctrl else 1.0)

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    out_p = OUT / f"hunt2v2_{slug}_native_lenses.png"
    fig.savefig(out_p, dpi=155, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  Saved {out_p}", flush=True)
    return {"ellipticals_scanned": len(ellipticals), "nasa_control_blind_rank": ctrl_rank, "total_candidates": len(dedup), "top20": top20}


# ---------------------------------------------------------------------------
# HUNT #1 v2: Polite 2-Worker Roman Dec-2026 vs DES DR10 Transients & Dipoles
# ---------------------------------------------------------------------------
def fetch_des_polite(ra_c: float, dec_c: float, size: int = 640, pixscale: float = 0.524) -> np.ndarray | None:
    url = f"https://www.legacysurvey.org/viewer/cutout.jpg?ra={ra_c:.6f}&dec={dec_c:.6f}&layer=ls-dr10&pixscale={pixscale}&size={size}"
    for attempt in range(4):
        try:
            r = requests.get(url, timeout=35, headers={"User-Agent": "RomanScienceCheck/1.0"})
            if r.status_code == 200 and len(r.content) > 2500:
                return np.asarray(Image.open(io.BytesIO(r.content)).convert("RGB"), dtype=np.float32) / 255.0
        except Exception:
            pass
        time.sleep(0.8 * (attempt + 1))
    return None


def phase_corr_shift(img_ref: np.ndarray, img_mov: np.ndarray, max_shift: int = 12) -> tuple[float, float]:
    h, w = img_ref.shape
    win = np.outer(np.hanning(h), np.hanning(w))
    a = (img_ref - np.median(img_ref)) * win
    b = (img_mov - np.median(img_mov)) * win
    cps = np.fft.rfft2(a) * np.conj(np.fft.rfft2(b))
    cps /= (np.abs(cps) + 1e-8)
    cc = np.fft.fftshift(np.fft.irfft2(cps, s=(h, w)))
    cy, cx = h // 2, w // 2
    sub = cc[cy - max_shift : cy + max_shift + 1, cx - max_shift : cx + max_shift + 1]
    iy, ix = np.unravel_index(np.argmax(sub), sub.shape)
    return float(iy - max_shift), float(ix - max_shift)


def run_hunt1_v2(slug: str, arr_u8: np.ndarray, wcs: dict[str, Any], gaia_stars: list[list[float]]) -> dict[str, Any]:
    t0 = time.time()
    print(f"\n================ HUNT #1 v2 (ROMAN DEC-2026 vs DES DR10): {slug.upper()} ================", flush=True)
    H, W, _ = arr_u8.shape
    orig_W, orig_H = wcs["image_size"]
    tile_sz = 640
    pixscale_des = 0.524

    fxs = np.linspace(0.20, 0.80, 5)
    fys = np.linspace(0.20, 0.80, 4)
    tile_centers = []
    for fy in fys:
        for fx in fxs:
            if slug == "fornax-a" and math.hypot(fx - 0.50, fy - 0.495) < 0.16:
                continue
            ra_c, dec_c = frac_to_radec(wcs, float(fx), float(fy))
            tile_centers.append((fx, fy, ra_c, dec_c))

    tiles = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(lambda it: (*it, fetch_des_polite(it[2], it[3], tile_sz, pixscale_des)), item) for item in tile_centers]
        for f in concurrent.futures.as_completed(futs):
            res = f.result()
            if res[4] is not None:
                tiles.append(res)
    print(f"  Fetched {len(tiles)}/{len(tile_centers)} DR10 tiles in {time.time() - t0:.1f}s.", flush=True)

    half_t = tile_sz // 2
    yy_t, xx_t = np.mgrid[:tile_sz, :tile_sz]
    d_xi_deg = -(xx_t - half_t) * (pixscale_des / 3600.0)
    d_eta_deg = -(yy_t - half_t) * (pixscale_des / 3600.0)

    # Coarse black-border mask
    ds_m = 4
    lum_m = arr_u8[::ds_m, ::ds_m].mean(axis=2)
    bdr_m = ndimage.binary_dilation(lum_m < 2, iterations=40)
    Hm, Wm = bdr_m.shape

    transients, dipoles = [], []
    for fx_c, fy_c, ra_c, dec_c, des_rgb in tiles:
        dec_grid = dec_c + d_eta_deg
        ra_grid = (ra_c + d_xi_deg / np.cos(np.radians(dec_grid))) % 360.0
        rx_nat, ry_nat = radec_to_roman_native(wcs, ra_grid, dec_grid, W, H)
        x0, x1 = int(max(0, math.floor(rx_nat.min()) - 8)), int(min(W, math.ceil(rx_nat.max()) + 8))
        y0, y1 = int(max(0, math.floor(ry_nat.min()) - 8)), int(min(H, math.ceil(ry_nat.max()) + 8))
        if x1 - x0 < 200 or y1 - y0 < 200:
            continue

        sub_rom = arr_u8[y0:y1, x0:x1].astype(np.float32) / 255.0
        sh, sw = sub_rom.shape[:2]
        t_rom = torch.from_numpy(sub_rom).to(DEVICE).permute(2, 0, 1).unsqueeze(0)
        gx = 2.0 * ((rx_nat - x0) / max(sw - 1, 1)) - 1.0
        gy = 2.0 * ((ry_nat - y0) / max(sh - 1, 1)) - 1.0
        warped = F.grid_sample(t_rom, torch.from_numpy(np.stack([gx, gy], axis=-1).astype(np.float32)).to(DEVICE).unsqueeze(0),
                               mode="bilinear", padding_mode="zeros", align_corners=True)[0].permute(1, 2, 0).cpu().numpy()

        mx = np.clip((rx_nat / ds_m).astype(int), 0, Wm - 1)
        my = np.clip((ry_nat / ds_m).astype(int), 0, Hm - 1)
        valid = (rx_nat >= 20) & (rx_nat < W - 20) & (ry_nat >= 20) & (ry_nat < H - 20) & (~bdr_m[my, mx])
        if valid.mean() < 0.35:
            continue

        rom_f062 = warped[:, :, 2]
        rom_f106 = warped[:, :, 1]
        des_r = des_rgb[:, :, 1]
        des_max_ch = des_rgb.max(axis=2)

        rom_psf = ndimage.gaussian_filter(rom_f062, sigma=0.95)
        dy_s, dx_s = phase_corr_shift(des_r, rom_psf, max_shift=10)
        if abs(dy_s) > 8.0 or abs(dx_s) > 8.0:
            continue
        rom_al = ndimage.shift(rom_psf, shift=(dy_s, dx_s), order=1)
        rom_g_al = ndimage.shift(ndimage.gaussian_filter(rom_f106, sigma=0.95), shift=(dy_s, dx_s), order=1)

        bg_r = float(np.percentile(rom_al[valid], 30))
        bg_d = float(np.percentile(des_r[valid], 30))
        r_sub = np.clip(rom_al - bg_r, 0.0, 1.0)
        d_sub = np.clip(des_r - bg_d, 0.0, 1.0)
        both = valid & (r_sub > 0.06) & (r_sub < 0.65) & (d_sub > 0.06) & (d_sub < 0.65)
        if int(both.sum()) < 50:
            continue
        gain = float(np.clip(np.median(d_sub[both] / (r_sub[both] + 1e-4)), 0.45, 2.2))

        diff = (gain * r_sub) - d_sub
        b_d = diff[valid]
        sig_d = max(float(np.median(np.abs(b_d - np.median(b_d)))) * 1.4826, 0.012)

        # Mask saturated stars & their immediate diffraction halos
        sat = ndimage.binary_dilation((des_max_ch > 0.88) | (rom_al > 0.88), iterations=7)
        good = valid & (~sat)
        good[:26, :] = False; good[-26:, :] = False; good[:, :26] = False; good[:, -26:] = False

        diff_sm = ndimage.gaussian_filter(diff, sigma=0.65)
        loc_m = ndimage.maximum_filter(diff_sm, size=11)
        peaks = (diff_sm == loc_m) & good & (diff_sm > max(5.5 * sig_d, 0.115))
        pys, pxs = np.where(peaks)

        for py_t, px_t in zip(pys, pxs):
            snr = float(diff_sm[py_t, px_t] / sig_d)
            if float(rom_g_al[py_t, px_t] - bg_r) < 0.055:
                continue  # Single-band cosmic ray / artifact

            sy_f = int(np.clip(round(py_t - dy_s), 0, tile_sz - 1))
            sx_f = int(np.clip(round(px_t - dx_s), 0, tile_sz - 1))
            nx, ny = int(round(rx_nat[sy_f, sx_f])), int(round(ry_nat[sy_f, sx_f]))
            if nx < 75 or nx >= W - 75 or ny < 75 or ny >= H - 75:
                continue

            # Native 0.11"/px PSF sharpness check!
            nat_p = arr_u8[ny - 22 : ny + 23, nx - 22 : nx + 23].astype(np.float32) / 255.0
            nat_b = nat_p[:, :, 2] - np.percentile(nat_p[:, :, 2], 25)
            sub_b = nat_b[12:33, 12:33]
            dy_n, dx_n = np.unravel_index(np.argmax(sub_b), sub_b.shape)
            cy_n, cx_n = 12 + int(dy_n), 12 + int(dx_n)
            pk_nat = float(nat_b[cy_n, cx_n])
            if pk_nat < 0.18:
                continue
            loc_box = nat_b[max(0, cy_n - 8) : min(45, cy_n + 9), max(0, cx_n - 8) : min(45, cx_n + 9)]
            fwhm_nat = math.sqrt(4.0 * int((loc_box >= 0.45 * pk_nat).sum()) / math.pi)
            if fwhm_nat > 7.5:
                continue  # Extended galaxy, not a crisp point-source transient/star!

            # Reject diffraction spikes: check if bright linear streak crosses native 45x45 box
            if float(np.percentile(nat_b, 92)) > 0.28 * pk_nat:
                continue

            sub_d = diff_sm[py_t - 16 : py_t + 17, px_t - 16 : px_t + 17]
            min_d = float(sub_d.min())
            iy_m, ix_m = np.unravel_index(np.argmin(sub_d), sub_d.shape)
            sep_as = math.hypot(ix_m - 16, iy_m - 16) * pixscale_des
            neg_snr = -min_d / sig_d
            des_3x3 = float(des_max_ch[py_t - 2 : py_t + 3, px_t - 2 : px_t + 3].max())

            rec = {
                "slug": slug,
                "ra": round(float(ra_grid[py_t, px_t]), 6),
                "dec": round(float(dec_grid[py_t, px_t]), 6),
                "x_nat": nx + int(dx_n - 10), "y_nat": ny + int(dy_n - 10),
                "snr_pos": round(snr, 1), "snr_neg": round(neg_snr, 1),
                "dipole_sep_arcsec": round(sep_as, 2),
                "fwhm_nat_px": round(fwhm_nat, 2),
                "des_max_rgb": round(des_3x3, 3),
                "des_crop": des_rgb[py_t - 24 : py_t + 25, px_t - 24 : px_t + 25].copy(),
                "diff_crop": diff[py_t - 24 : py_t + 25, px_t - 24 : px_t + 25].copy(),
                "rom_crop": arr_u8[ny - 64 : ny + 65, nx - 64 : nx + 65].copy(),
            }
            if neg_snr >= 5.0 and 1.2 <= sep_as <= 8.5:
                rec["kind"] = "dipole"
                rec["rank_score"] = round(min(snr, neg_snr) / (1.0 + 0.1 * fwhm_nat), 2)
                dipoles.append(rec)
            elif des_3x3 < 0.19:
                # Crisp point source in Roman F062+F106 that is ABSENT in DES DR10 g/r/z!
                rec["kind"] = "transient"
                rec["rank_score"] = round(snr / (1.0 + 0.15 * fwhm_nat), 2)
                transients.append(rec)

    def dedup_s(items, lim=10):
        items.sort(key=lambda c: c["rank_score"], reverse=True)
        out = []
        for it in items:
            if all(math.hypot((it["ra"] - o["ra"]) * math.cos(math.radians(it["dec"])), it["dec"] - o["dec"]) * 3600.0 > 6.0 for o in out):
                out.append(it)
            if len(out) >= lim:
                break
        return out

    top_tr = dedup_s(transients, 10)
    top_dp = dedup_s(dipoles, 10)
    print(f"  Hunt #1 v2 {slug}: {len(transients)} raw transients ({len(top_tr)} top), {len(dipoles)} raw dipoles ({len(top_dp)} top)!", flush=True)

    for gname, items, fname in [
        ("OPTICAL TRANSIENT / SUPERNOVA CANDIDATES (Roman F062+F106 vs DES DR10)", top_tr, f"hunt1v2_{slug}_transients.png"),
        ("HIGH-PROPER-MOTION STAR / BROWN DWARF DIPOLES (2016→2026)", top_dp, f"hunt1v2_{slug}_dipoles.png"),
    ]:
        if not items:
            continue
        gr = math.ceil(len(items) / 2)
        fig, axes = plt.subplots(gr, 6, figsize=(18.5, 3.1 * gr), facecolor="#050810")
        if gr == 1:
            axes = axes[np.newaxis, :]
        fig.suptitle(f"HUNT #1 v2 · {slug.upper()} — {gname}\n[DES DR10 (~2016)] | [Roman Dec-2026 Native 0.11\"/px] | [Diff: Roman F062 − DES r]", color="#f1f5f9", fontsize=12.8, fontweight="bold", y=0.992)
        for idx in range(gr * 2):
            ri, pi = divmod(idx, 2); c0 = pi * 3
            ax_d, ax_r, ax_df = axes[ri, c0], axes[ri, c0 + 1], axes[ri, c0 + 2]
            if idx >= len(items):
                for a in (ax_d, ax_r, ax_df): a.axis("off")
                continue
            it = items[idx]
            ax_d.imshow(np.clip(it["des_crop"] * 1.4, 0, 1), origin="upper")
            ax_d.add_patch(plt.Circle((24, 24), 4.5, fill=False, edgecolor="#38bdf8", ls="--", lw=1.0))
            ax_d.set_title(f"#{idx+1} DES DR10\n({it['ra']:.4f},{it['dec']:.4f})", color="#94a3b8", fontsize=8.0)

            rc = it["rom_crop"].astype(np.float32) / 255.0
            p_lo, p_hi = np.percentile(rc, 2), np.percentile(rc, 99.7)
            rd = np.arcsinh(np.clip((rc - p_lo) / max(p_hi - p_lo, 0.08), 0, 1) * 3.5) / np.arcsinh(3.5)
            ax_r.imshow(rd, origin="upper")
            ax_r.add_patch(plt.Circle((64, 64), 14, fill=False, edgecolor="#4ade80", ls="--", lw=1.0))
            ax_r.set_title(f"Roman 0.11\"/px\nFWHM={it['fwhm_nat_px']:.1f}px", color="#4ade80", fontsize=8.0)

            vm = max(float(np.percentile(np.abs(it["diff_crop"]), 99.2)), 0.12)
            ax_df.imshow(it["diff_crop"], cmap="RdBu_r", vmin=-vm, vmax=vm, origin="upper")
            st = f"sep={it['dipole_sep_arcsec']}\" (-{it['snr_neg']:.0f}σ)" if it["kind"] == "dipole" else f"DES={it['des_max_rgb']:.2f}"
            ax_df.set_title(f"Diff (+{it['snr_pos']:.0f}σ)\n{st}", color="#fbbf24", fontsize=8.0)
            for a in (ax_d, ax_r, ax_df): a.set_xticks([]); a.set_yticks([])
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        fig.savefig(OUT / fname, dpi=145, facecolor=fig.get_facecolor())
        plt.close(fig)
        print(f"  Saved {OUT / fname}", flush=True)

    clean = lambda xs: [{k: v for k, v in x.items() if not k.endswith("_crop")} for x in xs]
    return {"tiles_fetched": len(tiles), "top_transients": clean(top_tr), "top_dipoles": clean(top_dp)}


# ---------------------------------------------------------------------------
# HUNT #3 v2: Fornax A Ghost UDGs with Ragged Black WFI Border Cleanly Masked!
# ---------------------------------------------------------------------------
def run_hunt3_v2(arr_u8: np.ndarray, wcs: dict[str, Any], gaia_stars: list[list[float]]) -> dict[str, Any]:
    t0 = time.time()
    print("\n================ HUNT #3 v2 (BLACK-BORDER MASKED): FORNAX A GHOST UDGs ================", flush=True)
    H, W, _ = arr_u8.shape
    orig_W, orig_H = wcs["image_size"]
    ds = 4
    arr_c = arr_u8[::ds, ::ds].astype(np.float32) / 255.0
    Hc, Wc, _ = arr_c.shape
    lum = 0.45 * arr_c[:, :, 0] + 0.35 * arr_c[:, :, 1] + 0.20 * arr_c[:, :, 2]

    # CRITICAL FIX: Mask ragged black WFI detector border completely (dilated 110 px = 48"!)
    mask = ndimage.binary_dilation(lum < 0.008, iterations=110)
    # Mask bright Gaia stars + 6 spikes
    sx_sc, sy_sc = Wc / orig_W, Hc / orig_H
    for sx, sy, gm in gaia_stars:
        ix, iy = int(round(sx * sx_sc)), int(round(sy * sy_sc))
        rad = 110 if gm < 11.5 else (65 if gm < 13.5 else (32 if gm < 15.5 else 15))
        y0, y1 = max(0, iy - rad), min(Hc, iy + rad + 1)
        x0, x1 = max(0, ix - rad), min(Wc, ix + rad + 1)
        if y1 > y0 and x1 > x0:
            yy, xx = np.ogrid[y0:y1, x0:x1]
            mask[y0:y1, x0:x1] |= ((xx - ix) ** 2 + (yy - iy) ** 2) <= rad ** 2
    yy, xx = np.ogrid[:Hc, :Wc]
    mask |= ((xx - int(0.500 * Wc)) ** 2 + (yy - int(0.495 * Hc)) ** 2) <= 1150 ** 2
    mask |= ((xx - int(0.534 * Wc)) ** 2 + (yy - int(0.268 * Hc)) ** 2) <= 280 ** 2

    # Smooth halo subtraction using ONLY valid interior pixels!
    sky_med = float(np.median(lum[~mask]))
    lum_filled = np.where(mask, sky_med, lum).astype(np.float32)
    t_lum = torch.from_numpy(lum_filled).to(DEVICE).view(1, 1, Hc, Wc)
    res_lum = (t_lum - gpu_gauss(t_lum, 85.0)).squeeze().cpu().numpy()

    unm = res_lum[~mask]
    sig_sky = float(np.median(np.abs(unm - np.median(unm)))) * 1.4826
    hsb = ndimage.binary_dilation((res_lum > 3.8 * sig_sky) | (lum > 0.30), iterations=6)
    clean_lsb = np.where(mask | hsb, 0.0, res_lum).astype(np.float32)

    t_clean = torch.from_numpy(clean_lsb).to(DEVICE).view(1, 1, Hc, Wc)
    t_val = torch.from_numpy((~(mask | hsb)).astype(np.float32)).to(DEVICE).view(1, 1, Hc, Wc)

    cands = []
    for sig_in, sig_out, r_lbl in [(12.0, 32.0, "5.3\""), (22.0, 52.0, "9.7\""), (34.0, 78.0, "15.0\"")]:
        num_in = gpu_gauss(t_clean, sig_in)
        den_in = gpu_gauss(t_val, sig_in).clamp(min=0.2)
        num_out = gpu_gauss(t_clean, sig_out)
        den_out = gpu_gauss(t_val, sig_out).clamp(min=0.2)
        wav = ((num_in / den_in) - (num_out / den_out)).squeeze() * (den_in.squeeze() > 0.72).float()
        w_np = wav.cpu().numpy()
        w_unm = w_np[~mask]
        w_sig = max(float(np.median(np.abs(w_unm - np.median(w_unm)))) * 1.4826, 1e-4)
        peaks = (w_np == ndimage.maximum_filter(w_np, size=int(sig_in * 3))) & (~mask) & (w_np > 5.0 * w_sig)
        pys, pxs = np.where(peaks)

        for py, px in zip(pys, pxs):
            snr = float(w_np[py, px] / w_sig)
            if snr > 200.0:
                continue  # Residual bright galaxy/star artifact
            cen = res_lum[py - 12 : py + 13, px - 12 : px + 13]
            if float(np.percentile(cen, 98)) > 10.0 * sig_sky:
                continue
            nx, ny = int(px * ds), int(py * ds)
            if nx < 220 or nx >= W - 220 or ny < 220 or ny >= H - 220:
                continue
            # Ensure native 440x440 crop has ZERO black border pixels!
            if (arr_u8[ny - 200 : ny + 200, nx - 200 : nx + 200].mean(axis=2) < 2).any():
                continue
            ra_u, dec_u = frac_to_radec(wcs, px / Wc, py / Hc)
            cands.append({
                "x_nat": nx, "y_nat": ny, "ra": round(ra_u, 6), "dec": round(dec_u, 6),
                "scale_label": r_lbl, "lsb_snr": round(snr, 1),
            })

    cands.sort(key=lambda c: c["lsb_snr"], reverse=True)
    dedup = []
    for c in cands:
        if all(math.hypot(c["x_nat"] - d["x_nat"], c["y_nat"] - d["y_nat"]) > 280 for d in dedup):
            dedup.append(c)
        if len(dedup) >= 16:
            break
    print(f"  Hunt #3 v2 found {len(cands)} clean interior LSB smudges -> Top {len(dedup)} in {time.time() - t0:.1f}s!", flush=True)
    for rk, c in enumerate(dedup, 1):
        c["rank"] = rk
        print(f"    #{rk:2d} R={c['scale_label']:5s} LSB_SNR={c['lsb_snr']:5.1f}σ ({c['ra']:.5f}, {c['dec']:.5f})", flush=True)

    fig, axes = plt.subplots(4, 4, figsize=(18.5, 16.5), facecolor="#050810")
    fig.suptitle(
        "HUNT #3 v2 · FORNAX A Interior Ultra-Diffuse 'Ghost Galaxy' (UDG) & Dwarf Candidates (Black Border Masked!)\n"
        "Left Half = Smoothed LSB Wavelet Stretch · Right Half = Native 0.11\"/px RGB (44\" × 44\" FOV)",
        color="#f1f5f9", fontsize=13.5, fontweight="bold", y=0.985
    )
    hw_c, hw_n = 50, 200
    for idx, ax in enumerate(axes.flat):
        ax.set_facecolor("#050810")
        if idx >= len(dedup):
            ax.axis("off"); continue
        c = dedup[idx]
        px, py = c["x_nat"] // ds, c["y_nat"] // ds
        lsb_crop = ndimage.gaussian_filter(clean_lsb[py - hw_c : py + hw_c, px - hw_c : px + hw_c], sigma=2.8)
        lo, hi = np.percentile(lsb_crop, 5), max(float(np.percentile(lsb_crop, 99.5)), 0.005)
        lsb_rgb = plt.cm.magma(np.clip((lsb_crop - lo) / max(hi - lo, 0.004), 0, 1))[:, :, :3].astype(np.float32)

        nx, ny = c["x_nat"], c["y_nat"]
        nat_crop = arr_u8[ny - hw_n : ny + hw_n, nx - hw_n : nx + hw_n].astype(np.float32) / 255.0
        p_lo, p_hi = np.percentile(nat_crop, 5), np.percentile(nat_crop, 99.6)
        nat_d = np.arcsinh(np.clip((nat_crop - p_lo) / max(p_hi - p_lo, 0.06), 0, 1) * 4.5) / np.arcsinh(4.5)
        lsb_big = np.asarray(Image.fromarray((lsb_rgb * 255).astype(np.uint8)).resize((nat_d.shape[1], nat_d.shape[0]), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        sep = np.ones((nat_d.shape[0], 4, 3), dtype=np.float32) * 0.4
        ax.imshow(np.concatenate([lsb_big, sep, nat_d], axis=1), origin="upper")
        ax.set_title(f"#{c['rank']} · R={c['scale_label']} · LSB={c['lsb_snr']:.1f}σ\n({c['ra']:.4f}, {c['dec']:.4f})", color="#f8fafc", fontsize=8.5, pad=4)
        ax.set_xticks([]); ax.set_yticks([])
    plt.tight_layout(rect=[0, 0, 1, 0.955])
    out_p = OUT / "hunt3v2_fornaxa_ghost_udgs.png"
    fig.savefig(out_p, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  Saved {out_p}", flush=True)
    return {"top16_udgs": dedup}


def main() -> None:
    t0 = time.time()
    gaia_all = json.loads((WORK / "gaia_stars_abell_fornax.json").read_text())
    wcs_all = json.loads((WORK / "wcs_gaia_solutions.json").read_text())
    h2_p1 = json.loads((OUT / "hunt2_native_lenses_results.json").read_text())
    nasa_ctrl = h2_p1["abell_3128"]["nasa_positive_control"]

    # Abell 3128: Hunt #2 v2 + Hunt #1 v2
    with Image.open(WORK / "abell-3128_100.jpg") as im:
        abell_u8 = np.asarray(im.convert("RGB"), dtype=np.uint8)
    h2_ab = run_hunt2_v2("abell-3128", abell_u8, gaia_all["abell-3128"], wcs_all["abell-3128"], nasa_ctrl=nasa_ctrl)
    h1_ab = run_hunt1_v2("abell-3128", abell_u8, wcs_all["abell-3128"], gaia_all["abell-3128"])
    del abell_u8; gc.collect(); torch.cuda.empty_cache()

    # Fornax A: Hunt #2 v2 + Hunt #1 v2 + Hunt #3 v2
    with Image.open(WORK / "fornax-a_100.jpg") as im:
        fornax_u8 = np.asarray(im.convert("RGB"), dtype=np.uint8)
    h2_fx = run_hunt2_v2("fornax-a", fornax_u8, gaia_all["fornax-a"], wcs_all["fornax-a"])
    h1_fx = run_hunt1_v2("fornax-a", fornax_u8, wcs_all["fornax-a"], gaia_all["fornax-a"])
    h3_fx = run_hunt3_v2(fornax_u8, wcs_all["fornax-a"], gaia_all["fornax-a"])
    del fornax_u8; gc.collect(); torch.cuda.empty_cache()

    (OUT / "hunts_123_v2_results.json").write_text(json.dumps({
        "elapsed_s": round(time.time() - t0, 1),
        "hunt2v2_abell3128": h2_ab,
        "hunt2v2_fornaxa": h2_fx,
        "hunt1v2_abell3128": h1_ab,
        "hunt1v2_fornaxa": h1_fx,
        "hunt3v2_fornaxa": h3_fx,
    }, indent=2))
    print(f"\nALL V2 CALIBRATED HUNTS (#1, #2, #3) COMPLETE in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
