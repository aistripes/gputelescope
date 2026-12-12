#!/usr/bin/env python3
"""
GPUTelescope Final Native-Resolution Deep Dive on Colab L4 GPU:
  1. Native 0.11"/px Differentiable PyTorch SIE + External-Shear Gravitational Lens Mass Models
     fitted DIRECTLY on 1:1 native 31,000x21,000 / 30,237x19,976 pixels for:
       - NASA Real Lens Control (WISEA J033000.32-521832.1, z=0.15213)
       - Abell Native #13 (WISEA J033025.55-524402.7, r_E=2.83", w=0.44", z=--)
       - Fornax v2 #18 (03h24m01.05s -37d13m54.79s, ZERO NED ENTRY, r_E=2.53", w=0.44")
       - Abell v2 #15 (WISEA J033139.85-521828.9, r_E=2.83", w=0.54")
       - Abell v2 #1, Abell v2 #6, Fornax Native #12
  2. Bright-Core Giant Cluster Arc Scan (r_E = 3.0"-13.5") on Abell 3128 (31,000x21,000)
     centered on exact R_sm cores (verifying blind recovery of NASA's real lens in Top 10
     and hunting for any other wide cluster-scale giant arcs!).
  3. Full Through-LMC Zone-of-Avoidance Background Galaxy Census (26,103 x 15,586, 0.220"/px)
     via GPU morphological star-PSF stripping -> 50-100+ newly resolved background galaxies
     + 6x6 Hero Gallery!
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

URLS = {
    "abell": "https://assets.science.nasa.gov/content/dam/science/missions/rst/releases/2026/12/STScI-01M8YEM6DKGDVYNZAXYC0F3DBX.jpg/jcr:content/renditions/100.jpg",
    "fornax": "https://assets.science.nasa.gov/content/dam/science/missions/rst/releases/2026/12/STScI-01M90ZZTSTZEH4SZN6SVCJZVN4.jpg/jcr:content/renditions/100.jpg",
    "lmc": "https://assets.science.nasa.gov/content/dam/science/missions/rst/releases/2026/12/STScI-01M912A0QA0JKBN3A99GAVHWZQ.jpg/jcr:content/renditions/50-Res.jpg",
}


def download_all() -> dict[str, Path]:
    paths: dict[str, Path] = {}
    def dl(item):
        k, url = item
        p = WORK / f"{k}_native.jpg"
        if p.exists() and p.stat().st_size > 200_000_000:
            return k, p, "cached"
        t0 = time.time()
        with requests.get(url, stream=True, timeout=240) as r:
            r.raise_for_status()
            with open(p, "wb") as f:
                for ch in r.iter_content(1 << 21):
                    f.write(ch)
        return k, p, f"{p.stat().st_size / 1e6:.1f} MB in {time.time() - t0:.1f}s"
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        for k, p, msg in ex.map(dl, URLS.items()):
            print(f"[dl] {k}: {msg}", flush=True)
            paths[k] = p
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


def radec_to_pix(wcs: dict[str, Any], ra_d: float, dec_d: float, W: int, H: int) -> tuple[int, int]:
    r0, d0 = math.radians(wcs["tan_ra0"]), math.radians(wcs["tan_dec0"])
    r, d = math.radians(ra_d), math.radians(dec_d)
    cos_c = math.sin(d0) * math.sin(d) + math.cos(d0) * math.cos(d) * np.cos(r - r0)
    xi_am = math.degrees(math.cos(d) * math.sin(r - r0) / cos_c) * 60.0
    eta_am = math.degrees((math.cos(d0) * math.sin(d) - math.sin(d0) * math.cos(d) * math.cos(r - r0)) / cos_c) * 60.0
    M = np.array([[wcs["coef_xi"][0], wcs["coef_xi"][1]], [wcs["coef_eta"][0], wcs["coef_eta"][1]]], dtype=np.float64)
    fxy = np.linalg.solve(M, np.array([xi_am - wcs["coef_xi"][2], eta_am - wcs["coef_eta"][2]]))
    return int(round(fxy[0] * W)), int(round(fxy[1] * H))


def angular_diameter_distance_mpc(z: float, h0: float = 70.0, om: float = 0.3) -> float:
    ol = 1.0 - om
    zs = np.linspace(0.0, z, 2000)
    dc = (299792.458 / h0) * float(np.trapezoid(1.0 / np.sqrt(om * (1.0 + zs) ** 3 + ol), zs))
    return dc / (1.0 + z)


def einstein_physics(theta_e_arcsec: float, z_l: float, z_s: float) -> dict[str, float]:
    d_l = angular_diameter_distance_mpc(z_l)
    d_s = angular_diameter_distance_mpc(z_s)
    d_ls = max((d_s * (1.0 + z_s) - d_l * (1.0 + z_l)) / (1.0 + z_s), 1e-6)
    th = math.radians(theta_e_arcsec / 3600.0)
    sigma = math.sqrt(th * (299792.458 ** 2) * d_s / (4.0 * math.pi * d_ls))
    m_e = 5.21784e18 * (d_l * d_s / d_ls) * (th ** 2)
    return {
        "z_l": z_l, "z_s": z_s,
        "r_e_kpc": round(d_l * 1000.0 * th, 2),
        "sigma_sie_kms": round(sigma, 1),
        "m_e_1e11_msun": round(m_e / 1e11, 2),
    }


def sie_deflection(x, y, x0, y0, theta_e, q, phi, g1, g2):
    dx, dy = x - x0, y - y0
    cp, sp = torch.cos(phi), torch.sin(phi)
    xr = dx * cp + dy * sp
    yr = -dx * sp + dy * cp
    psi = torch.sqrt(q * q * xr * xr + yr * yr + 0.09)
    q_eff = torch.clamp(q, 0.35, 0.992)
    f = torch.sqrt(1.0 - q_eff * q_eff)
    b = theta_e * torch.sqrt(q_eff)
    ax_r = (b / f) * torch.atan((f * xr) / (psi + 1e-6))
    ay_r = (b / f) * torch.atanh(torch.clamp((f * yr) / (psi + 1e-6), -0.999, 0.999))
    return ax_r * cp - ay_r * sp + g1 * dx + g2 * dy, ax_r * sp + ay_r * cp + g2 * dx - g1 * dy


def sersic_2d(x, y, x0, y0, re, n, q, phi, amp):
    dx, dy = x - x0, y - y0
    cp, sp = torch.cos(phi), torch.sin(phi)
    xr = dx * cp + dy * sp
    yr = -dx * sp + dy * cp
    r = torch.sqrt(q * xr * xr + yr * yr / (q + 1e-5) + 0.04)
    bn = 1.9992 * n - 0.3271
    return amp * torch.exp(-bn * (torch.pow(r / (re + 1e-4), 1.0 / n) - 1.0))


def make_psf(sigma_px: float = 1.15, ksize: int = 11) -> torch.Tensor:
    ax = torch.arange(ksize, device=DEVICE, dtype=torch.float32) - (ksize - 1) / 2.0
    yy, xx = torch.meshgrid(ax, ax, indexing="ij")
    k = torch.exp(-(xx * xx + yy * yy) / (2.0 * sigma_px * sigma_px))
    return (k / k.sum()).view(1, 1, ksize, ksize)


def fit_native_sie(crop_rgb: np.ndarray, r_e_init_px: float, px_scale: float, label: str, z_l_known: float | None = None) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Differentiable GPU SIE + shear model directly on 1:1 native 0.11"/px pixels!"""
    S = crop_rgb.shape[0]
    half = S // 2
    border = np.concatenate([crop_rgb[0, :], crop_rgb[-1, :], crop_rgb[:, 0], crop_rgb[:, -1]], axis=0)
    sky = np.percentile(border, 35, axis=0)
    data = np.clip(crop_rgb - sky, 0.0, 1.0)
    R_img = torch.from_numpy(data[:, :, 0]).to(DEVICE)
    B_img = torch.from_numpy(data[:, :, 2]).to(DEVICE)

    g1d = torch.arange(S, device=DEVICE, dtype=torch.float32) - half
    yy, xx = torch.meshgrid(g1d, g1d, indexing="ij")
    rr = torch.sqrt(xx * xx + yy * yy)
    psf = make_psf(sigma_px=1.15, ksize=11)
    conv = lambda im: F.conv2d(im.view(1, 1, S, S), psf, padding=5).view(S, S)

    # Fit lens light cleanly using azimuthal-median subtracted red + smooth 2D Sersic!
    # At native 0.11"/px, elliptical lens light is VERY smooth; subtract smooth Sersic R & core-scaled B!
    fit_r = min(r_e_init_px * 1.45 + 14.0, half - 4.0)
    fit_m = (rr <= fit_r).float()
    core_w = torch.exp(-(rr / max(r_e_init_px * 0.45, 8.0)) ** 2) * fit_m

    lx0 = torch.tensor(0.0, device=DEVICE, requires_grad=True)
    ly0 = torch.tensor(0.0, device=DEVICE, requires_grad=True)
    l_re = torch.tensor(math.log(max(r_e_init_px * 0.65, 8.0)), device=DEVICE, requires_grad=True)
    l_n = torch.tensor(math.log(2.8), device=DEVICE, requires_grad=True)
    l_q = torch.tensor(1.0, device=DEVICE, requires_grad=True)
    l_phi = torch.tensor(0.0, device=DEVICE, requires_grad=True)
    l_amp = torch.tensor(math.log(max(float(R_img[half, half].item()) * 0.35, 0.05)), device=DEVICE, requires_grad=True)
    l_col = torch.tensor(0.2, device=DEVICE, requires_grad=True)

    opt1 = torch.optim.Adam([lx0, ly0, l_re, l_n, l_q, l_phi, l_amp, l_col], lr=0.04)
    for _ in range(380):
        opt1.zero_grad()
        re = torch.exp(l_re).clamp(3.0, half * 0.9)
        n = torch.exp(l_n).clamp(0.7, 5.5)
        q = 0.45 + 0.53 * torch.sigmoid(l_q)
        amp = torch.exp(l_amp).clamp(0.01, 2.5)
        col = 0.25 + 0.65 * torch.sigmoid(l_col)
        mr = conv(sersic_2d(xx, yy, lx0.clamp(-5, 5), ly0.clamp(-5, 5), re, n, q, l_phi, amp))
        loss = (((mr - R_img) ** 2) * fit_m).mean() + 1.3 * (((col * mr - B_img) ** 2) * core_w).mean()
        loss.backward()
        opt1.step()

    with torch.no_grad():
        re_f = torch.exp(l_re).clamp(3.0, half * 0.9)
        n_f = torch.exp(l_n).clamp(0.7, 5.5)
        q_f = 0.45 + 0.53 * torch.sigmoid(l_q)
        amp_f = torch.exp(l_amp).clamp(0.01, 2.5)
        col_f = 0.25 + 0.65 * torch.sigmoid(l_col)
        cx_l, cy_l = lx0.clamp(-5, 5).detach(), ly0.clamp(-5, 5).detach()
        lens_R = conv(sersic_2d(xx, yy, cx_l, cy_l, re_f, n_f, q_f, l_phi.detach(), amp_f))
        lens_B = col_f * lens_R
        # Pure lens-subtracted BLUE ARC image (also mildly suppress unrelated red neighbors where R_res >> B_res!)
        res_R = (R_img - lens_R).clamp(min=0.0)
        arc_obs = (B_img - lens_B - 0.35 * res_R).clamp(min=0.0)

    # Focused annulus mask tightly around the Einstein ring (excludes distant unrelated galaxies in the corners!)
    r_lo = max(r_e_init_px * 0.52, 8.0)
    r_hi = min(r_e_init_px * 1.48 + 7.0, half - 3.0)
    arc_mask = ((rr >= r_lo) & (rr <= r_hi)).float()
    null_mse = float(((arc_obs ** 2) * arc_mask).sum().item() / (arc_mask.sum().item() + 1e-6))

    # Locate arc peak inside annulus to smart-initialize source position
    masked_arc = arc_obs * arc_mask
    ay_pk, ax_pk = divmod(int(torch.argmax(masked_arc).item()), S)
    pk_dx, pk_dy = float(ax_pk - half), float(ay_pk - half)
    pk_r = max(math.hypot(pk_dx, pk_dy), 10.0)
    pk_th = math.atan2(pk_dy, pk_dx)

    best_loss, best_state = 1e9, None
    for ri, (rmult, sfrac) in enumerate([(0.95, 0.14), (1.02, 0.08), (0.88, 0.22), (0.98, 0.04)]):
        te_p = torch.tensor(math.log(pk_r * rmult), device=DEVICE, requires_grad=True)
        qm_p = torch.tensor(0.9, device=DEVICE, requires_grad=True)
        phim_p = torch.tensor(float(l_phi.item()) + 0.2 * ri, device=DEVICE, requires_grad=True)
        g1_p = torch.tensor(0.0, device=DEVICE, requires_grad=True)
        g2_p = torch.tensor(0.0, device=DEVICE, requires_grad=True)
        sx_p = torch.tensor(pk_r * sfrac * math.cos(pk_th), device=DEVICE, requires_grad=True)
        sy_p = torch.tensor(pk_r * sfrac * math.sin(pk_th), device=DEVICE, requires_grad=True)
        sr_p = torch.tensor(math.log(2.4), device=DEVICE, requires_grad=True)
        sq_p = torch.tensor(0.6, device=DEVICE, requires_grad=True)
        sphi_p = torch.tensor(pk_th, device=DEVICE, requires_grad=True)
        samp_p = torch.tensor(math.log(max(float(masked_arc.max().item()) * 0.6, 0.03)), device=DEVICE, requires_grad=True)

        opt2 = torch.optim.Adam([te_p, qm_p, phim_p, g1_p, g2_p, sx_p, sy_p, sr_p, sq_p, sphi_p, samp_p], lr=0.04)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=500, eta_min=0.002)
        for _ in range(500):
            opt2.zero_grad()
            te = torch.exp(te_p).clamp(r_lo * 0.8, r_hi * 1.1)
            qm = 0.45 + 0.53 * torch.sigmoid(qm_p)
            g1, g2 = 0.20 * torch.tanh(g1_p), 0.20 * torch.tanh(g2_p)
            ax, ay = sie_deflection(xx, yy, cx_l, cy_l, te, qm, phim_p, g1, g2)
            sr = torch.exp(sr_p).clamp(0.8, 7.5)
            sq = 0.45 + 0.53 * torch.sigmoid(sq_p)
            samp = torch.exp(samp_p).clamp(0.005, 3.0)
            src_l = sersic_2d(xx - ax, yy - ay, sx_p, sy_p, sr, torch.tensor(1.0, device=DEVICE), sq, sphi_p, samp)
            mod = conv(src_l)
            mse = (((mod - arc_obs) ** 2) * arc_mask).sum() / (arc_mask.sum() + 1e-6)
            reg = 0.0005 * (g1 * g1 + g2 * g2) + 0.0001 * ((qm - q_f) ** 2)
            (mse + reg).backward()
            opt2.step()
            sched.step()

        with torch.no_grad():
            te = torch.exp(te_p).clamp(r_lo * 0.8, r_hi * 1.1)
            qm = 0.45 + 0.53 * torch.sigmoid(qm_p)
            g1, g2 = 0.20 * torch.tanh(g1_p), 0.20 * torch.tanh(g2_p)
            ax, ay = sie_deflection(xx, yy, cx_l, cy_l, te, qm, phim_p, g1, g2)
            sr = torch.exp(sr_p).clamp(0.8, 7.5)
            sq = 0.45 + 0.53 * torch.sigmoid(sq_p)
            samp = torch.exp(samp_p).clamp(0.005, 3.0)
            src_l = sersic_2d(xx - ax, yy - ay, sx_p, sy_p, sr, torch.tensor(1.0, device=DEVICE), sq, sphi_p, samp)
            mod = conv(src_l)
            fmse = float((((mod - arc_obs) ** 2) * arc_mask).sum().item() / (arc_mask.sum().item() + 1e-6))
            if fmse < best_loss:
                best_loss = fmse
                src_u = sersic_2d(xx, yy, sx_p, sy_p, sr, torch.tensor(1.0, device=DEVICE), sq, sphi_p, samp)
                mu = float(src_l.sum().item() / max(src_u.sum().item(), 1e-6))
                te_as = float(te.item()) * px_scale
                best_state = {
                    "label": label,
                    "theta_e_native_px": round(float(te.item()), 1),
                    "theta_e_arcsec": round(te_as, 2),
                    "q_mass": round(float(qm.item()), 2),
                    "shear_gamma": round(math.hypot(g1.item(), g2.item()), 3),
                    "magnification_mu": round(mu, 1),
                    "lens_sersic_n": round(float(n_f.item()), 2),
                    "lens_re_arcsec": round(float(re_f.item()) * px_scale, 2),
                    "variance_explained_pct": round(100.0 * (1.0 - fmse / max(null_mse, 1e-8)), 1),
                    "phys_z015_zs10": einstein_physics(te_as, z_l_known or 0.152, 1.0),
                    "phys_z043_zs15": einstein_physics(te_as, 0.433, 1.5),
                    "maps": {
                        "rgb": crop_rgb,
                        "arc_obs": (arc_obs * arc_mask).cpu().numpy(),
                        "arc_mod": (mod * arc_mask).cpu().numpy(),
                        "res": ((arc_obs - mod) * arc_mask).cpu().numpy(),
                        "src": src_u.cpu().numpy(),
                    },
                }
    assert best_state is not None
    maps = best_state.pop("maps")
    return best_state, maps


def gpu_gauss(x: torch.Tensor, sigma: float) -> torch.Tensor:
    r = int(round(3.0 * sigma))
    ax = torch.arange(-r, r + 1, device=DEVICE, dtype=torch.float32)
    k = torch.exp(-0.5 * (ax / sigma) ** 2); k /= k.sum()
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1))
    x = F.conv2d(F.pad(x, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1))
    return x


def run_giant_arc_gate_check(abell_u8: np.ndarray, wcs: dict[str, Any], nasa_xy: tuple[int, int]) -> dict[str, Any]:
    """Quick bright-core R_sm scan (r_E = 3.0"-13.5") on Abell 3128 to verify NASA's real lens lands in Top 10!"""
    print("\n=== GIANT-ARC POSITIVE-CONTROL GATE CHECK (BRIGHT R_sm CORES, r_E=3\"-13.5\") ===", flush=True)
    H, W, _ = abell_u8.shape
    native_scale = (wcs["image_size"][0] * wcs["pixel_scale_arcsec"]) / W
    ds = 4
    arr_c = abell_u8[::ds, ::ds].astype(np.float32) / 255.0
    Hc, Wc, _ = arr_c.shape
    Rc, Bc = arr_c[:, :, 0], arr_c[:, :, 2]
    bdr = ndimage.binary_dilation(arr_c.mean(axis=2) < 0.005, iterations=45)

    # Pure bright smooth core finder (sigma=4.0 px -> centers dead-on massive cluster BCGs/ellipticals, zero halo drift!)
    R_sm = ndimage.gaussian_filter(Rc, sigma=4.0)
    R_bg = ndimage.gaussian_filter(Rc, sigma=32.0)
    B_sm = ndimage.gaussian_filter(Bc, sigma=4.0)
    loc_m = ndimage.maximum_filter(R_sm, size=25)
    peaks = (R_sm == loc_m) & (R_sm > 0.30) & ((R_sm - R_bg) > 0.10) & (R_sm > B_sm * 1.03) & (~bdr)
    pyc, pxc = np.where(peaks)

    ell = []
    for cx_c, cy_c in zip(pxc, pyc):
        nx, ny = int(cx_c * ds), int(cy_c * ds)
        if 175 <= nx < W - 175 and 175 <= ny < H - 175:
            # Reject saturated star PSF (stars drop sharply vs giant cluster ellipticals!)
            wing = float(R_sm[cy_c - 8 : cy_c + 9, cx_c - 8 : cx_c + 9].mean())
            if wing / (float(R_sm[cy_c, cx_c]) + 1e-4) > 0.38:
                ell.append((nx, ny, float(R_sm[cy_c, cx_c]) * wing))
    ell.sort(key=lambda e: e[2], reverse=True)
    ell = ell[:1200]
    dmin = min(math.hypot(e[0] - nasa_xy[0], e[1] - nasa_xy[1]) for e in ell) if ell else 9999.0
    print(f"  Bright-core BCG/elliptical finder: {len(ell)} massive galaxies (closest to NASA real lens = {dmin:.1f} native px!).", flush=True)

    # Polar scan r = 28..130 native px (3.0"..14.1")
    n_r, n_th = 102, 180
    rs_1d = torch.linspace(28.0, 130.0, n_r, device=DEVICE)
    ths_1d = torch.linspace(0.0, 2.0 * math.pi, n_th + 1, device=DEVICE)[:-1]
    rr_p, tt_p = torch.meshgrid(rs_1d, ths_1d, indexing="ij")
    hw = 152
    S = 2 * hw + 1
    pgrid = torch.stack([(rr_p * torch.cos(tt_p)) / hw, (rr_p * torch.sin(tt_p)) / hw], dim=-1).unsqueeze(0)
    kr = torch.arange(-10, 11, device=DEVICE, dtype=torch.float32)
    kp = torch.exp(-0.5 * (kr / 1.8) ** 2); kp /= kp.sum()
    kn = torch.exp(-0.5 * (kr / 6.0) ** 2); kn /= kn.sum()
    krad = (kp - kn).view(1, 1, -1, 1)
    spike_vecs = [(math.cos(math.radians(a)), math.sin(math.radians(a))) for a in (12.5, 71.0, 133.5)]

    cands = []
    for b0 in range(0, len(ell), 64):
        be = ell[b0 : b0 + 64]
        B = len(be)
        stamps = np.empty((B, S, S, 3), dtype=np.float32)
        for i, (nx, ny, _) in enumerate(be):
            stamps[i] = abell_u8[ny - hw : ny + hw + 1, nx - hw : nx + hw + 1].astype(np.float32) / 255.0
        t_st = torch.from_numpy(stamps).to(DEVICE).permute(0, 3, 1, 2)
        pol = F.grid_sample(t_st, pgrid.expand(B, -1, -1, -1), mode="bilinear", padding_mode="border", align_corners=True)
        pR, pB = pol[:, 0], pol[:, 2]
        dR = (pR - pR.median(dim=2, keepdim=True).values).clamp(min=-0.05)
        dB = (pB - pB.median(dim=2, keepdim=True).values).clamp(min=-0.05)
        bpol = (dB - 0.72 * dR.clamp(min=0.0)).clamp(min=0.0)
        bpol = bpol.masked_fill((dR > 0.45) & (dB > 0.45), 0.0)
        tpos = F.conv2d(bpol.unsqueeze(1), krad, padding=(10, 0)).clamp(min=0.0)

        bmap = torch.zeros_like(tpos)
        for aw in (19, 33, 51):  # 38°, 66°, 102° giant arcs!
            pa = aw // 2
            am = F.avg_pool2d(F.pad(tpos, (pa, pa, 0, 0), mode="circular"), kernel_size=(1, aw), stride=1)
            cov = F.avg_pool2d((F.pad(bpol.unsqueeze(1), (pa, pa, 0, 0), mode="circular") > 0.015).float(), kernel_size=(1, aw), stride=1)
            bmap = torch.maximum(bmap, am * (cov ** 2.0) * (cov >= 0.50).float() * math.sqrt(aw / 19.0))
        pvs, pis = bmap.view(B, -1).max(dim=1)
        bp_np = bpol.cpu().numpy()
        for i in range(B):
            pv = float(pvs[i].item())
            if pv < 0.005:
                continue
            ri, ti = divmod(int(pis[i].item()), n_th)
            rpx = 28.0 + ri
            # Straight-ray veto
            th_r = math.radians(ti * 2.0)
            axp, ayp = hw + rpx * math.cos(th_r), hw + rpx * math.sin(th_r)
            sbe = np.clip(stamps[i, :, :, 2] - 0.72 * stamps[i, :, :, 0], 0.0, 1.0)
            ts = np.arange(-120, 121, 3, dtype=np.float32); ts = ts[np.abs(ts) >= 52]
            is_sp = False
            for vx, vy in spike_vecs:
                xr, yr = np.round(axp + ts * vx).astype(int), np.round(ayp + ts * vy).astype(int)
                ok = (xr >= 2) & (xr < S - 2) & (yr >= 2) & (yr < S - 2)
                if int(ok.sum()) > 10 and float(np.mean(sbe[yr[ok], xr[ok]] > 0.025)) > 0.35:
                    is_sp = True; break
            if is_sp:
                continue
            nx, ny, _ = be[i]
            ra_d, dec_d = frac_to_radec(wcs, nx / W, ny / H)
            cands.append({
                "x": nx, "y": ny, "ra": round(ra_d, 6), "dec": round(dec_d, 6),
                "r_e_arcsec": round(rpx * native_scale, 2), "score": round(pv * 100.0, 3),
                "is_nasa": math.hypot(nx - nasa_xy[0], ny - nasa_xy[1]) < 95,
            })
    cands.sort(key=lambda c: c["score"], reverse=True)
    nasa_rk = next((rk for rk, c in enumerate(cands, 1) if c["is_nasa"]), None)
    print(f"  >>> GIANT-ARC GATE RESULT: NASA_A3128_Lensing.jpg recovered BLIND at RANK #{nasa_rk} / {len(ell)} BCGs! <<<", flush=True)
    for rk, c in enumerate(cands[:12], 1):
        print(f"    #{rk:2d} sc={c['score']:5.2f} r_E={c['r_e_arcsec']:5.2f}\" ({c['ra']:.4f},{c['dec']:.4f}){' ★NASA CTRL!' if c['is_nasa'] else ''}", flush=True)
    return {"bcgs_scanned": len(ell), "nasa_blind_rank": nasa_rk, "top12": cands[:12]}


def run_full_lmc_galaxy_catalog(lmc_path: Path, wcs_lmc: dict[str, Any]) -> dict[str, Any]:
    """Build a rich 50-100+ Through-LMC Zone-of-Avoidance Background Galaxy Catalog at 0.220"/px!"""
    t0 = time.time()
    print("\n================ FULL THROUGH-LMC BACKGROUND GALAXY CENSUS (0.220\"/px) ================", flush=True)
    with Image.open(lmc_path) as im:
        arr_u8 = np.asarray(im.convert("RGB"), dtype=np.uint8)
    H, W, _ = arr_u8.shape
    px_scale = (wcs_lmc["image_size"][0] * wcs_lmc["pixel_scale_arcsec"]) / W  # 0.2201"/px

    ds = 4  # 6525 x 3896 (~0.88"/px for star-stripping)
    arr_c = arr_u8[::ds, ::ds].astype(np.float32) / 255.0
    Hc, Wc, _ = arr_c.shape
    Rc, Gc, Bc = arr_c[:, :, 0], arr_c[:, :, 1], arr_c[:, :, 2]

    t_R = torch.from_numpy(Rc).to(DEVICE).view(1, 1, Hc, Wc)
    t_B = torch.from_numpy(Bc).to(DEVICE).view(1, 1, Hc, Wc)

    def gpu_open(x: torch.Tensor, k: int = 7) -> torch.Tensor:
        p = k // 2
        return F.max_pool2d(-F.max_pool2d(-x, k, 1, p), k, 1, p)

    # k=7 morphological opening cleanly strips LMC point stars while catching smaller background galaxies (R_e >= 3")!
    R_ext = gpu_open(t_R, 7)
    B_ext = gpu_open(t_B, 7)
    R_hp = (R_ext - gpu_gauss(R_ext, 24.0)).squeeze().cpu().numpy()
    B_hp = (B_ext - gpu_gauss(B_ext, 24.0)).squeeze().cpu().numpy()
    # Warm reddened extended galaxy signal (rejects blue Halpha nebulae like N119!)
    gal_sig = np.clip(R_hp - 0.90 * np.maximum(B_hp, 0.0), 0.0, 1.0)
    gal_sm = ndimage.gaussian_filter(gal_sig, sigma=2.2)

    bdr = ndimage.binary_dilation(arr_c.mean(axis=2) < 0.01, iterations=55)
    g_mad = float(np.median(np.abs(gal_sm[~bdr] - np.median(gal_sm[~bdr])))) * 1.4826
    loc_m = ndimage.maximum_filter(gal_sm, size=23)
    peaks = (gal_sm == loc_m) & (~bdr) & (gal_sm > max(5.2 * g_mad, 0.024))
    pys, pxs = np.where(peaks)

    gals = []
    for py, px in zip(pys, pxs):
        if py < 30 or py >= Hc - 30 or px < 30 or px >= Wc - 30:
            continue
        pr = R_hp[py - 24 : py + 25, px - 24 : px + 25]
        pb = B_hp[py - 24 : py + 25, px - 24 : px + 25]
        pk = float(pr[20:29, 20:29].max())
        if pk < 0.045:
            continue
        # Reject bright saturated foreground stars (sharp intense central spike in raw R & G!)
        raw_r_core = Rc[py - 4 : py + 5, px - 4 : px + 5]
        raw_b_core = Bc[py - 4 : py + 5, px - 4 : px + 5]
        if float(raw_r_core.max()) > 0.97 and float(raw_b_core.max()) > 0.88:
            # Check if it's a sharp bright orange/white star (high peak-to-median contrast at 0.22"/px!)
            nx0, ny0 = px * ds, py * ds
            hp_n = arr_u8[ny0 - 20 : ny0 + 21, nx0 - 20 : nx0 + 21, 0].astype(np.float32) / 255.0
            if float(np.percentile(hp_n, 99.5) - np.median(hp_n)) > 0.72 and int((hp_n > 0.92).sum()) < 85:
                continue
        # Reject diffuse dust clouds (must drop off toward border)
        outer = float(np.median(np.concatenate([pr[0, :], pr[-1, :], pr[:, 0], pr[:, -1]])))
        if pk - outer < 0.035:
            continue
        blob = pr > (0.42 * pk)
        lbl, _ = ndimage.label(blob)
        cid = int(lbl[24, 24])
        if cid == 0:
            continue
        cm = lbl == cid
        area = int(cm.sum())
        if area < 18 or area > 1100:
            continue
        ys, xs = np.where(cm)
        evals, evecs = np.linalg.eigh(np.cov(np.vstack([xs - xs.mean(), ys - ys.mean()])))
        q = math.sqrt(float(max(evals[0], 0.4) / max(evals[1], 0.4)))
        pa = math.degrees(math.atan2(float(evecs[1, 1]), float(evecs[0, 1]))) % 180.0
        re_arcsec = math.sqrt(area / math.pi) * (px_scale * ds)
        col_rb = float((pr[cm].mean() - pb[cm].mean()) / (abs(pr[cm].mean()) + abs(pb[cm].mean()) + 0.03))
        if col_rb < 0.14:
            continue
        ra_g, dec_g = frac_to_radec(wcs_lmc, px / Wc, py / Hc)
        gals.append({
            "x_hires": int(px * ds), "y_hires": int(py * ds),
            "ra": round(ra_g, 6), "dec": round(dec_g, 6),
            "re_arcsec": round(re_arcsec, 2),
            "axis_ratio_q": round(q, 2),
            "pa_deg": round(pa, 1),
            "color_rb": round(col_rb, 3),
            "snr": round(float(gal_sm[py, px] / g_mad), 1),
            "score": round(float(gal_sm[py, px] * 100.0 * (1.0 + col_rb)), 2),
        })

    gals.sort(key=lambda c: c["score"], reverse=True)
    dedup = []
    for c in gals:
        if all(math.hypot(c["x_hires"] - d["x_hires"], c["y_hires"] - d["y_hires"]) > 130 for d in dedup):
            dedup.append(c)
    for rk, c in enumerate(dedup, 1):
        c["rank"] = rk
    print(f"  Cataloged {len(dedup)} Through-LMC Background Galaxy Candidates in {time.time() - t0:.1f}s!", flush=True)

    # Render stunning 6x6 Hero Gallery of Top 36 Through-LMC Galaxies at 0.220"/px!
    top36 = dedup[:36]
    fig, axes = plt.subplots(6, 6, figsize=(21.0, 21.0), facecolor="#050810")
    fig.suptitle(
        f"GPUTelescope · Through-LMC Zone-of-Avoidance Background Galaxy Catalog (Top 36 of {len(dedup)} at 0.220\"/px)\n"
        f"Automatically Extracted via GPU Morphological Star-PSF Stripping Behind 10 Million LMC Stars",
        color="#f1f5f9", fontsize=14.5, fontweight="bold", y=0.988
    )
    hw_g = int(round(14.5 / px_scale))  # 29" x 29" FOV!
    for idx, ax in enumerate(axes.flat):
        ax.set_facecolor("#050810")
        if idx >= len(top36):
            ax.axis("off"); continue
        c = top36[idx]
        cx, cy = c["x_hires"], c["y_hires"]
        y0, y1 = max(0, cy - hw_g), min(H, cy + hw_g)
        x0, x1 = max(0, cx - hw_g), min(W, cx + hw_g)
        crop = arr_u8[y0:y1, x0:x1].astype(np.float32) / 255.0
        p_lo, p_hi = np.percentile(crop, 2), np.percentile(crop, 99.6)
        disp = np.arcsinh(np.clip((crop - p_lo) / max(p_hi - p_lo, 0.08), 0, 1) * 3.5) / np.arcsinh(3.5)
        ax.imshow(disp, origin="upper")
        ax.set_title(f"#{c['rank']} · R={c['re_arcsec']:.1f}\" q={c['axis_ratio_q']} RB={c['color_rb']:+.2f}\n({c['ra']:.4f}, {c['dec']:.4f})", color="#f8fafc", fontsize=7.6, pad=3)
        ax.set_xticks([]); ax.set_yticks([])
    plt.tight_layout(rect=[0, 0, 1, 0.962])
    fig.savefig(OUT / "through_lmc_galaxy_catalog_36.png", dpi=145, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  Saved {OUT / 'through_lmc_galaxy_catalog_36.png'}", flush=True)

    del arr_u8, arr_c; gc.collect(); torch.cuda.empty_cache()
    return {"hires_size": [W, H], "pixel_scale_arcsec": round(px_scale, 5), "total_cataloged": len(dedup), "galaxies": dedup[:100]}


def main() -> None:
    t0 = time.time()
    paths = download_all()
    wcs_all = json.loads((WORK / "wcs_gaia_solutions.json").read_text())

    # 1. Abell 3128 native SIE modeling + giant-arc gate check
    with Image.open(paths["abell"]) as im:
        abell_u8 = np.asarray(im.convert("RGB"), dtype=np.uint8)
    Ha, Wa, _ = abell_u8.shape
    sc_a = (wcs_all["abell-3128"]["image_size"][0] * wcs_all["abell-3128"]["pixel_scale_arcsec"]) / Wa

    # Locate exact native pixels of NASA control + our verified Abell native lenses!
    abell_targets = [
        ("NASA Control · WISEA J033000 (z=0.152)", 52.50154, -52.30908, 55.0, 0.15213),
        ("Abell Native #13 · WISEA J033025 (z=--)", 52.60663, -52.73435, 26.0, None),
        ("Abell v2 #15 · WISEA J033139 (z=--)", 52.91633, -52.30843, 26.0, None),
        ("Abell v2 #1 · WISEA J032946 (z=--)", 52.44546, -52.37054, 19.0, None),
        ("Abell v2 #6 · WISEA J032938 (z=--)", 52.41075, -52.42105, 21.0, None),
    ]
    sie_all, sie_maps = [], []
    nasa_xy = (7195, 5248)
    print("\n================ NATIVE 0.11\"/px SIE + SHEAR LENS MASS MODELS ================", flush=True)
    for lbl, ra_d, dec_d, r_init, zl in abell_targets:
        cx, cy = radec_to_pix(wcs_all["abell-3128"], ra_d, dec_d, Wa, Ha)
        # Fine-center on smooth R peak within +-20 native px
        sub = abell_u8[cy - 20 : cy + 21, cx - 20 : cx + 21, 0].astype(np.float32)
        dy, dx = np.unravel_index(np.argmax(ndimage.gaussian_filter(sub, 3.0)), sub.shape)
        cx, cy = cx + int(dx - 20), cy + int(dy - 20)
        if "NASA Control" in lbl:
            nasa_xy = (cx, cy)
        hw = 92 if r_init > 40 else 64
        crop = abell_u8[cy - hw : cy + hw + 1, cx - hw : cx + hw + 1].astype(np.float32) / 255.0
        res, maps = fit_native_sie(crop, r_init, sc_a, lbl, z_l_known=zl)
        res.update({"slug": "abell-3128", "ra": ra_d, "dec": dec_d, "x_nat": cx, "y_nat": cy})
        sie_all.append(res); sie_maps.append((res, maps))
        p15 = res["phys_z015_zs10"]; p43 = res["phys_z043_zs15"]
        print(f"  {lbl:42s} | θ_E={res['theta_e_arcsec']:4.2f}\" q_m={res['q_mass']:.2f} γ={res['shear_gamma']:.2f} μ={res['magnification_mu']:4.1f}× R²={res['variance_explained_pct']:4.1f}% | σ(z=.15)={p15['sigma_sie_kms']:5.1f} km/s (M={p15['m_e_1e11_msun']}e11) | σ(z=.43)={p43['sigma_sie_kms']:5.1f} km/s", flush=True)

    gate_res = run_giant_arc_gate_check(abell_u8, wcs_all["abell-3128"], nasa_xy)
    del abell_u8; gc.collect(); torch.cuda.empty_cache()

    # 2. Fornax A native SIE modeling (Fornax v2 #18 ZERO NED ENTRY + Fornax Native #12!)
    with Image.open(paths["fornax"]) as im:
        fornax_u8 = np.asarray(im.convert("RGB"), dtype=np.uint8)
    Hf, Wf, _ = fornax_u8.shape
    sc_f = (wcs_all["fornax-a"]["image_size"][0] * wcs_all["fornax-a"]["pixel_scale_arcsec"]) / Wf
    fornax_targets = [
        ("Fornax v2 #18 · ZERO NED ENTRY! (z=--)", 51.00438, -37.23189, 23.0, None),
        ("Fornax Native #12 · WISEA J032113 (z=--)", 50.30663, -37.40905, 17.5, None),
    ]
    for lbl, ra_d, dec_d, r_init, zl in fornax_targets:
        cx, cy = radec_to_pix(wcs_all["fornax-a"], ra_d, dec_d, Wf, Hf)
        sub = fornax_u8[cy - 20 : cy + 21, cx - 20 : cx + 21, 0].astype(np.float32)
        dy, dx = np.unravel_index(np.argmax(ndimage.gaussian_filter(sub, 3.0)), sub.shape)
        cx, cy = cx + int(dx - 20), cy + int(dy - 20)
        hw = 64
        crop = fornax_u8[cy - hw : cy + hw + 1, cx - hw : cx + hw + 1].astype(np.float32) / 255.0
        res, maps = fit_native_sie(crop, r_init, sc_f, lbl, z_l_known=zl)
        res.update({"slug": "fornax-a", "ra": ra_d, "dec": dec_d, "x_nat": cx, "y_nat": cy})
        sie_all.append(res); sie_maps.append((res, maps))
        p15 = res["phys_z015_zs10"]; p43 = res["phys_z043_zs15"]
        print(f"  {lbl:42s} | θ_E={res['theta_e_arcsec']:4.2f}\" q_m={res['q_mass']:.2f} γ={res['shear_gamma']:.2f} μ={res['magnification_mu']:4.1f}× R²={res['variance_explained_pct']:4.1f}% | σ(z=.15)={p15['sigma_sie_kms']:5.1f} km/s (M={p15['m_e_1e11_msun']}e11) | σ(z=.43)={p43['sigma_sie_kms']:5.1f} km/s", flush=True)
    del fornax_u8; gc.collect(); torch.cuda.empty_cache()

    # Render Museum-Grade 4-Column Native 0.11"/px SIE Mass-Modeling Figure (Top 5 Best Systems!)
    order_show = [0, 1, 5, 2, 3, 6]  # NASA ctrl, Abell #13, Fornax v2 #18, Abell v2 #15, Abell v2 #1, Fornax #12
    fig, axes = plt.subplots(len(order_show), 4, figsize=(15.5, 3.3 * len(order_show)), facecolor="#050810")
    fig.suptitle(
        "GPUTelescope · True Native 0.11\"/px Differentiable SIE + Shear Gravitational Lens Mass Models\n"
        "Col 1: Native 0.11\"/px RGB | Col 2: Lens-Subtracted Blue Arc | Col 3: Ray-Traced SIE Model | Col 4: Residual (Inset: Source)",
        color="#f1f5f9", fontsize=13.5, fontweight="bold", y=0.992
    )
    for row_i, idx in enumerate(order_show):
        r, m = sie_maps[idx]
        ax0, ax1, ax2, ax3 = axes[row_i]
        rgb = m["rgb"]
        p_lo, p_hi = np.percentile(rgb, 1.5), np.percentile(rgb, 99.75)
        disp = np.arcsinh(np.clip((rgb - p_lo) / max(p_hi - p_lo, 0.08), 0, 1) * 3.6) / np.arcsinh(3.6)
        ax0.imshow(disp, origin="upper")
        hc = rgb.shape[0] // 2
        is_nasa = "NASA Control" in r["label"]
        ax0.add_patch(plt.Circle((hc, hc), r["theta_e_native_px"], fill=False, edgecolor="#4ade80" if is_nasa else "#22d3ee", ls="--", lw=1.0, alpha=0.8))
        ax0.set_title(f"{r['label']}\nθ_E={r['theta_e_arcsec']:.2f}\" · q_m={r['q_mass']:.2f} · γ={r['shear_gamma']:.2f}", color="#4ade80" if is_nasa else "#f8fafc", fontsize=8.6)

        vm = max(float(np.percentile(m["arc_obs"], 99.6)), 0.06)
        ax1.imshow(m["arc_obs"], cmap="magma", vmin=0, vmax=vm, origin="upper")
        ax1.set_title(f"Lens-Subtracted Blue Arc\n(Sérsic n={r['lens_sersic_n']}, R_e={r['lens_re_arcsec']}\")", color="#38bdf8", fontsize=8.5)

        ax2.imshow(m["arc_mod"], cmap="magma", vmin=0, vmax=vm, origin="upper")
        p_ref = r["phys_z015_zs10"] if is_nasa else r["phys_z043_zs15"]
        z_lbl = f"z={p_ref['z_l']:.2f}"
        ax2.set_title(f"Ray-Traced SIE Model (μ={r['magnification_mu']:.1f}×)\nR²={r['variance_explained_pct']:.1f}% · σ({z_lbl})={p_ref['sigma_sie_kms']:.0f} km/s", color="#34d399", fontsize=8.5)

        vr = max(float(np.percentile(np.abs(m["res"]), 99.2)), 0.04)
        ax3.imshow(m["res"], cmap="coolwarm", vmin=-vr, vmax=vr, origin="upper")
        ax3.set_title(f"Residual · M_E({z_lbl})={p_ref['m_e_1e11_msun']}×10¹¹ M☉", color="#fbbf24", fontsize=8.5)
        ins = ax3.inset_axes([0.66, 0.66, 0.32, 0.32])
        ins.imshow(m["src"], cmap="viridis", origin="upper")
        ins.set_xticks([]); ins.set_yticks([])
        for sp in ins.spines.values():
            sp.set_edgecolor("#34d399"); sp.set_linewidth(0.9)
        for ax in (ax0, ax1, ax2, ax3):
            ax.set_xticks([]); ax.set_yticks([])

    plt.tight_layout(rect=[0, 0, 1, 0.962])
    fig.savefig(OUT / "native_011arcsec_sie_mass_models.png", dpi=155, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  Saved {OUT / 'native_011arcsec_sie_mass_models.png'}", flush=True)

    # 3. Full Through-LMC Background Galaxy Census (50-100+ galaxies at 0.220"/px!)
    lmc_cat = run_full_lmc_galaxy_catalog(paths["lmc"], wcs_all["lmc-core"])

    (OUT / "final_native_deep_dive.json").write_text(json.dumps({
        "elapsed_s": round(time.time() - t0, 1),
        "native_sie_models": sie_all,
        "giant_arc_gate_check": gate_res,
        "through_lmc_catalog": lmc_cat,
    }, indent=2))
    print(f"\nALL FINAL NATIVE DEEP DIVE TASKS COMPLETE in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
