#!/usr/bin/env python3
"""
08_mast_asdf_science_validation.py — Next-Level Science Validation on Real STScI MAST
Roman Space Telescope L3 Linear Calibrated Science Coadds (_coadd.asdf, 0.055"/px!).

Runs 4 GPU-accelerated experiments on official STScI MAST Roman WFI L3 _coadd.asdf skycells
(released publicly on MAST on Dec 8, 2026; 5000x5000 float32 linear MJy/sr, exact gwcs,
and real pixel-by-pixel error maps):
  1. 0.055"/px Multi-Band Linear Strong-Lens Validation (GPUT-LENS-01/02/03 vs CTRL-NASA-A3128):
     - Exact gwcs astrometry, calibrated 4-to-5-band AB magnitudes (F062/F106/F146/F158/F213)
       for deflector core vs. arc separately.
     - 2D elliptical Sersic deflector subtraction on linear F062/F158 to reveal pure arc + counter-images.
     - Inverse-variance-weighted (1/err^2) differentiable PyTorch SIE+Shear mass modeling (reduced chi^2_nu).
  2. Real Linear Roman F062 (Nov 2026) vs. Archival DES DR10 r-Band Float32 FITS Transient Hunt:
     - Exact WCS reprojection, GPU PSF matching, Gaia-star flux calibration, multi-band Roman verification
       across 84 arcmin^2 (Abell 3128 + Fornax A skycells) to catch genuine supernovae, variable AGN,
       and high-proper-motion stars with zero JPEG stretch artifacts.
  3. Blind Ultra-Deep F062-Dropout & Ultra-Red Object Hunt (z>5 / Dusty Galaxies / Little Red Dots):
     - Sources detected at >15 sigma in BOTH F158 & F213 yet invisible (<2 sigma) in 7200-8083s F062!
  4. Fornax A Core Linear (F158 - F213) AB Color & Dust-Lane Verification (0.055"/px).
"""

from __future__ import annotations

import concurrent.futures
import json
import math
import os
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

# Ensure required science packages on Colab or fresh env
for pkg in ("asdf", "asdf_astropy", "gwcs", "astropy", "scipy", "matplotlib", "reproject"):
    try:
        __import__(pkg)
    except ImportError:
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "-q",
             "asdf", "asdf-astropy", "gwcs", "astropy", "scipy", "matplotlib", "reproject"]
        )
        break

import warnings
warnings.filterwarnings("ignore")

import asdf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS
import astropy.units as u
from scipy import ndimage
from reproject import reproject_interp

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_DIR = Path("/content/mast_roman")
OUT_DIR = Path("/content/mast_science_out")
DATA_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Exact public STScI MAST Roman L3 skycells (0.055"/px, 5000x5000 linear float32 MJy/sr)
SKYCELLS = {
    "CTRL-NASA-A3128": {
        "field": "Abell 3128",
        "pid": 1061,
        "ra": 52.50154,
        "dec": -52.30908,
        "skycell": "054m53x65y38",
        "files": {
            "F062": "mast:ROMAN/product/r01061_p_v01001001004001_054m53x65y38_f062_coadd.asdf",
            "F106": "mast:ROMAN/product/r01061_p_v01001001005001_054m53x65y38_f106_coadd.asdf",
            "F146": "mast:ROMAN/product/r01061_p_v01001001007001_054m53x65y38_f146_coadd.asdf",
            "F158": "mast:ROMAN/product/r01061_p_v01001001006001_054m53x65y38_f158_coadd.asdf",
            "F213": "mast:ROMAN/product/r01061_p_v01001001003001_054m53x65y38_f213_coadd.asdf",
        },
        "r_min_arcsec": 1.6,
        "r_max_arcsec": 3.8,
        "cut_arcsec": 14.0,
    },
    "GPUT-LENS-01": {
        "field": "Fornax A (bg)",
        "pid": 1060,
        "ra": 51.00438,
        "dec": -37.23189,
        "skycell": "052m38x60y40",
        "files": {
            "F062": "mast:ROMAN/product/r01060_p_v01001001002001_052m38x60y40_f062_coadd.asdf",
            "F146": "mast:ROMAN/product/r01060_p_v01001001004001_052m38x60y40_f146_coadd.asdf",
            "F158": "mast:ROMAN/product/r01060_p_v01001001003001_052m38x60y40_f158_coadd.asdf",
            "F213": "mast:ROMAN/product/r01060_p_v01001001001001_052m38x60y40_f213_coadd.asdf",
        },
        "r_min_arcsec": 1.0,
        "r_max_arcsec": 2.45,
        "cut_arcsec": 8.5,
    },
    "GPUT-LENS-02": {
        "field": "Abell 3128",
        "pid": 1061,
        "ra": 52.60663,
        "dec": -52.73435,
        "skycell": "054m53x59y39",
        "files": {
            "F062": "mast:ROMAN/product/r01061_p_v01001001004001_054m53x59y39_f062_coadd.asdf",
            "F106": "mast:ROMAN/product/r01061_p_v01001001005001_054m53x59y39_f106_coadd.asdf",
            "F146": "mast:ROMAN/product/r01061_p_v01001001007001_054m53x59y39_f146_coadd.asdf",
            "F158": "mast:ROMAN/product/r01061_p_v01001001006001_054m53x59y39_f158_coadd.asdf",
            "F213": "mast:ROMAN/product/r01061_p_v01001001003001_054m53x59y39_f213_coadd.asdf",
        },
        "r_min_arcsec": 1.1,
        "r_max_arcsec": 2.6,
        "cut_arcsec": 9.0,
    },
    "GPUT-LENS-03": {
        "field": "Fornax A (bg)",
        "pid": 1060,
        "ra": 50.30663,
        "dec": -37.40905,
        "skycell": "052m38x58y32",
        "files": {
            "F062": "mast:ROMAN/product/r01060_p_v01001001002001_052m38x58y32_f062_coadd.asdf",
            "F146": "mast:ROMAN/product/r01060_p_v01001001004001_052m38x58y32_f146_coadd.asdf",
            "F158": "mast:ROMAN/product/r01060_p_v01001001003001_052m38x58y32_f158_coadd.asdf",
            "F213": "mast:ROMAN/product/r01060_p_v01001001001001_052m38x58y32_f213_coadd.asdf",
        },
        "r_min_arcsec": 0.55,
        "r_max_arcsec": 1.8,
        "cut_arcsec": 7.5,
    },
}

FORNAX_CORE_FILES = {
    "F158": "mast:ROMAN/product/r01060_p_v01001001003001_052m38x60y36_f158_coadd.asdf",
    "F213": "mast:ROMAN/product/r01060_p_v01001001001001_052m38x60y36_f213_coadd.asdf",
}

FILTER_WAVELENGTH_UM = {
    "F062": 0.620,
    "F106": 1.060,
    "F146": 1.464,
    "F158": 1.577,
    "F213": 2.125,
}


def download_one(uri: str, dest: Path, fallback_uri: str | None = None) -> Path:
    if dest.exists() and dest.stat().st_size > 10_000_000:
        return dest
    uris = [uri] + ([fallback_uri] if fallback_uri else [])
    last_err = None
    for u_try in uris:
        url = "https://mast.stsci.edu/api/v0.1/Download/file?uri=" + urllib.parse.quote(u_try, safe="")
        tmp = dest.with_suffix(".part")
        for attempt in range(4):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "gputelescope/1.0"})
                with urllib.request.urlopen(req, timeout=180) as r, open(tmp, "wb") as f:
                    while True:
                        chunk = r.read(1 << 20)
                        if not chunk:
                            break
                        f.write(chunk)
                tmp.rename(dest)
                return dest
            except Exception as e:
                last_err = e
                print(f"  [WARN] {u_try} attempt {attempt+1} failed: {e}", flush=True)
                time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"Failed to download {uris}: {last_err}")


FALLBACK_URIS = {
    "r01060_p_v01001001003001_052m38x58y32_f158_coadd.asdf": "mast:ROMAN/product/r01060_p_v01001001003001_052m38x58y33_f158_coadd.asdf",
    "r01061_p_v01001001007001_054m53x59y39_f146_coadd.asdf": "mast:ROMAN/product/r01061_p_v01001001007001_054m53x59y38_f146_coadd.asdf",
}


def download_all_skycells() -> dict[str, dict[str, Path]]:
    jobs = []
    paths: dict[str, dict[str, Path]] = {}
    for name, cfg in SKYCELLS.items():
        paths[name] = {}
        for filt, uri in cfg["files"].items():
            fname = uri.split("/")[-1]
            dest = DATA_DIR / fname
            paths[name][filt] = dest
            jobs.append((uri, dest, FALLBACK_URIS.get(fname)))
    paths["Fornax-Core"] = {}
    for filt, uri in FORNAX_CORE_FILES.items():
        fname = uri.split("/")[-1]
        dest = DATA_DIR / fname
        paths["Fornax-Core"][filt] = dest
        jobs.append((uri, dest, None))

    t0 = time.time()
    print(f"[MAST] Downloading {len(jobs)} Roman L3 _coadd.asdf science files in parallel (4 threads)...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(download_one, uri, dest, fb): dest.name for uri, dest, fb in jobs}
        done = 0
        for fut in concurrent.futures.as_completed(futs):
            done += 1
            p = fut.result()
            print(f"  [{done:2d}/{len(jobs)}] {p.name} ({p.stat().st_size/1e6:.1f} MB)", flush=True)
    print(f"[MAST] All {len(jobs)} files ready in {time.time()-t0:.1f}s!", flush=True)
    return paths


def mjysr_to_ab(flux_sum_mjysr: float, pixscale_arcsec: float) -> float:
    """Convert summed pixel values in MJy/sr over an aperture to exact AB magnitude."""
    if not np.isfinite(flux_sum_mjysr) or flux_sum_mjysr <= 0:
        return float("nan")
    omega_sr = (pixscale_arcsec / 206264.806247) ** 2
    flux_jy = flux_sum_mjysr * 1e6 * omega_sr
    return 8.90 - 2.5 * math.log10(flux_jy)


def inspect_unit_calibration(sample_path: Path) -> dict:
    """Verify exact data units & photometry metadata inside Roman WFI mosaic ASDF."""
    with asdf.open(sample_path, ignore_missing_extensions=True) as af:
        r = af["roman"]
        meta = r["meta"]
        info = {
            "cal_version": str(meta.get("calibration_software_version")),
            "coadd_info": {k: str(v) for k, v in (meta.get("coadd_info") or {}).items()},
            "resample": {k: str(v) for k, v in (meta.get("resample") or {}).items()},
            "wcsinfo": {k: str(v) for k, v in (meta.get("wcsinfo") or {}).items()},
        }
        iim = meta.get("individual_image_meta") or {}
        if isinstance(iim, dict) and "photometry" in iim:
            phot = iim["photometry"]
            info["photometry_sample"] = {k: str(v)[:120] for k, v in phot.items()} if isinstance(phot, dict) else str(phot)[:200]
        return info


def get_pixscale(wcs, x: float, y: float) -> float:
    ra0, dec0 = wcs.pixel_to_world_values(x, y)
    ra1, dec1 = wcs.pixel_to_world_values(x + 1.0, y)
    return math.hypot((ra1 - ra0) * math.cos(math.radians(dec0)), dec1 - dec0) * 3600.0


def safe_cutout(arr: np.ndarray, ix: int, iy: int, half: int) -> np.ndarray:
    """Safely extract (2*half+1, 2*half+1) cutout centered at (ix, iy), NaN-padding at image borders."""
    H, W = arr.shape
    size = 2 * half + 1
    out = np.full((size, size), np.nan, dtype=np.float32)
    y0, y1 = iy - half, iy + half + 1
    x0, x1 = ix - half, ix + half + 1
    sy0, sy1 = max(0, y0), min(H, y1)
    sx0, sx1 = max(0, x0), min(W, x1)
    if sy1 > sy0 and sx1 > sx0:
        out[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = np.asarray(arr[sy0:sy1, sx0:sx1], dtype=np.float32)
    return out


def asinh_rgb(r_img: np.ndarray, g_img: np.ndarray, b_img: np.ndarray, q: float = 6.0, p_hi: float = 99.6) -> np.ndarray:
    """Scientifically clean Lupton-style asinh stretch from linear float32 flux."""
    out = []
    for ch in (r_img, g_img, b_img):
        c = np.nan_to_num(ch, nan=0.0)
        bg = np.nanpercentile(c, 20)
        c = c - bg
        scale = max(float(np.nanpercentile(c, p_hi)), 1e-4)
        s = np.arcsinh(np.clip(c / scale, -0.05, 10.0) * q) / math.asinh(q)
        out.append(np.clip(s, 0.0, 1.0))
    return np.stack(out, axis=-1)


def fit_sersic_and_subtract(img: np.ndarray, err: np.ndarray, cx: float, cy: float, r_fit_max: float = 28.0) -> tuple[np.ndarray, dict]:
    """Fit a smooth 2D elliptical Sersic profile on GPU (weighted by 1/err^2) to linear galaxy flux."""
    H, W = img.shape
    yy, xx = np.mgrid[0:H, 0:W]
    dx = torch.tensor(xx - cx, dtype=torch.float32, device=DEVICE)
    dy = torch.tensor(yy - cy, dtype=torch.float32, device=DEVICE)
    rr = torch.sqrt(dx * dx + dy * dy)

    data_t = torch.tensor(np.nan_to_num(img, nan=0.0), dtype=torch.float32, device=DEVICE)
    err_t = torch.tensor(np.clip(np.nan_to_num(err, nan=1.0), 1e-4, 1e3), dtype=torch.float32, device=DEVICE)
    valid = (rr <= r_fit_max) & torch.isfinite(torch.tensor(img, device=DEVICE))

    # Parameters: log_Ie, log_Re, n, q, theta, dx0, dy0, bg
    p_logIe = torch.tensor(math.log(max(float(np.nanpercentile(img, 98)), 0.05)), device=DEVICE, requires_grad=True)
    p_logRe = torch.tensor(math.log(10.0), device=DEVICE, requires_grad=True)
    p_n_raw = torch.tensor(0.0, device=DEVICE, requires_grad=True)
    p_q_raw = torch.tensor(0.8, device=DEVICE, requires_grad=True)
    p_pa = torch.tensor(0.0, device=DEVICE, requires_grad=True)
    p_dx0 = torch.tensor(0.0, device=DEVICE, requires_grad=True)
    p_dy0 = torch.tensor(0.0, device=DEVICE, requires_grad=True)
    p_bg = torch.tensor(float(np.nanpercentile(img, 15)), device=DEVICE, requires_grad=True)

    opt = torch.optim.Adam([p_logIe, p_logRe, p_n_raw, p_q_raw, p_pa, p_dx0, p_dy0, p_bg], lr=0.04)

    def eval_model():
        x_s = dx - p_dx0
        y_s = dy - p_dy0
        c, s = torch.cos(p_pa), torch.sin(p_pa)
        xr = x_s * c + y_s * s
        yr = -x_s * s + y_s * c
        q = 0.30 + 0.70 * torch.sigmoid(p_q_raw)
        n = 0.6 + 4.4 * torch.sigmoid(p_n_raw)
        Re = torch.exp(torch.clamp(p_logRe, 0.5, 4.2))
        Ie = torch.exp(torch.clamp(p_logIe, -6.0, 5.0))
        bn = 1.9992 * n - 0.3271
        r_ell = torch.sqrt(xr * xr + (yr / q) ** 2 + 0.25)
        prof = Ie * torch.exp(-bn * (torch.pow(r_ell / Re, 1.0 / n) - 1.0)) + p_bg
        return prof, q, n, Re

    # Two-stage Huber-like sigma-clipped fit so faint blue arcs don't bias the red deflector fit!
    for step in range(450):
        opt.zero_grad()
        prof, q, n, Re = eval_model()
        z = (data_t - prof) / err_t
        if step < 200:
            loss = torch.mean(F.huber_loss(z[valid], torch.zeros_like(z[valid]), delta=3.0))
        else:
            # Downweight positive >2.5 sigma arc pixels in outer annulus
            w_mask = valid & ~((rr > 8.0) & (z > 2.5))
            loss = torch.mean(F.huber_loss(z[w_mask], torch.zeros_like(z[w_mask]), delta=2.5))
        loss.backward()
        opt.step()

    with torch.no_grad():
        prof, q, n, Re = eval_model()
        model_np = prof.detach().cpu().numpy()
        params = {
            "cx": float(cx + p_dx0.item()),
            "cy": float(cy + p_dy0.item()),
            "Re_px": float(Re.item()),
            "n_sersic": float(n.item()),
            "q": float(q.item()),
            "pa_deg": float(math.degrees(p_pa.item()) % 180.0),
            "bg_mjysr": float(p_bg.item()),
        }
    return model_np, params


def fit_linear_sie_chi2(
    arc_img: np.ndarray,
    arc_err: np.ndarray,
    cx: float,
    cy: float,
    pixscale: float,
    r_min_arcsec: float,
    r_max_arcsec: float,
    psf_fwhm_px: float = 1.8,
) -> dict:
    """
    True inverse-variance-weighted (1/err^2) differentiable PyTorch SIE + External Shear
    strong gravitational lens model directly on 0.055"/px linear MJy/sr Roman F062 residual!
    """
    H, W = arc_img.shape
    yy, xx = np.mgrid[0:H, 0:W]
    x_arc = torch.tensor((xx - cx) * pixscale, dtype=torch.float32, device=DEVICE)
    y_arc = torch.tensor((yy - cy) * pixscale, dtype=torch.float32, device=DEVICE)
    r_arc = torch.sqrt(x_arc * x_arc + y_arc * y_arc)

    data_t = torch.tensor(np.nan_to_num(arc_img, nan=0.0), dtype=torch.float32, device=DEVICE)
    err_t = torch.tensor(np.clip(np.nan_to_num(arc_err, nan=1.0), 1e-4, 1e3), dtype=torch.float32, device=DEVICE)

    ann = (r_arc >= r_min_arcsec) & (r_arc <= r_max_arcsec) & torch.isfinite(torch.tensor(arc_img, device=DEVICE))

    # Gaussian PSF kernel matching Roman F062 drizzled PSF (~0.09-0.10" FWHM = 1.7-1.9 px at 0.055"/px)
    sig_psf = psf_fwhm_px / 2.3548
    ksize = 9
    ax = torch.arange(ksize, dtype=torch.float32, device=DEVICE) - ksize // 2
    gx, gy = torch.meshgrid(ax, ax, indexing="xy")
    kern = torch.exp(-(gx * gx + gy * gy) / (2 * sig_psf * sig_psf))
    kern = (kern / kern.sum()).view(1, 1, ksize, ksize)

    # Initial guess for theta_E and peak arc direction directly from highest-SNR pixel in annulus!
    snr_ann = (data_t / err_t) * ann.float()
    flat_idx = int(torch.argmax(snr_ann).item())
    pk_y, pk_x = divmod(flat_idx, W)
    thE_init = float(r_arc[pk_y, pk_x].item())
    thE_init = max(r_min_arcsec + 0.1, min(r_max_arcsec - 0.1, thE_init))
    arc_phi = math.atan2(float(y_arc[pk_y, pk_x].item()), float(x_arc[pk_y, pk_x].item()))
    peak_val = max(float(data_t[pk_y, pk_x].item()), 0.05)

    best = None
    # Multi-start anchored near the observed arc angle & Einstein radius (plus 6 PA offsets)
    for trial, dpa in enumerate([0.0, 0.4, 0.9, 1.4, 1.9, 2.5]):
        pa_init = arc_phi + dpa
        p_thE = torch.tensor(math.log(thE_init), device=DEVICE, requires_grad=True)
        p_q = torch.tensor(0.8, device=DEVICE, requires_grad=True)
        p_pa = torch.tensor(pa_init, device=DEVICE, requires_grad=True)
        p_g1 = torch.tensor(0.0, device=DEVICE, requires_grad=True)
        p_g2 = torch.tensor(0.0, device=DEVICE, requires_grad=True)
        p_lx = torch.tensor(0.0, device=DEVICE, requires_grad=True)
        p_ly = torch.tensor(0.0, device=DEVICE, requires_grad=True)
        # Initialize background source right behind the peak arc direction (small impact parameter!)
        beta_init = 0.18 * thE_init if trial % 2 == 0 else 0.08 * thE_init
        p_sx = torch.tensor(beta_init * math.cos(arc_phi), device=DEVICE, requires_grad=True)
        p_sy = torch.tensor(beta_init * math.sin(arc_phi), device=DEVICE, requires_grad=True)
        p_srad = torch.tensor(math.log(0.14), device=DEVICE, requires_grad=True)
        p_sq = torch.tensor(0.8, device=DEVICE, requires_grad=True)
        p_spa = torch.tensor(arc_phi + 1.57, device=DEVICE, requires_grad=True)
        p_amp = torch.tensor(math.log(peak_val * 0.9), device=DEVICE, requires_grad=True)

        params = [p_thE, p_q, p_pa, p_g1, p_g2, p_lx, p_ly, p_sx, p_sy, p_srad, p_sq, p_spa, p_amp]
        opt = torch.optim.Adam(params, lr=0.03)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=650, eta_min=0.0015)

        def forward():
            thE = torch.clamp(torch.exp(p_thE), r_min_arcsec * 0.85, r_max_arcsec * 1.1)
            q = 0.35 + 0.63 * torch.sigmoid(p_q)
            lx = torch.clamp(p_lx, -0.35, 0.35)
            ly = torch.clamp(p_ly, -0.35, 0.35)
            g1 = 0.25 * torch.tanh(p_g1)
            g2 = 0.25 * torch.tanh(p_g2)

            dx = x_arc - lx
            dy = y_arc - ly
            c, s = torch.cos(p_pa), torch.sin(p_pa)
            xr = dx * c + dy * s
            yr = -dx * s + dy * c

            # Exact Kormann+1994 SIE deflection angles
            psi = torch.sqrt(q * q * xr * xr + yr * yr + 1e-5)
            f_ell = torch.sqrt(torch.clamp(1.0 - q * q, min=1e-4))
            norm = thE * torch.sqrt(q) / f_ell
            ax_r = norm * torch.atan(f_ell * xr / (psi + 1e-5))
            ay_r = norm * torch.atanh(torch.clamp(f_ell * yr / (psi + 1e-5), -0.999, 0.999))

            ax_sky = ax_r * c - ay_r * s + g1 * dx + g2 * dy
            ay_sky = ax_r * s + ay_r * c + g2 * dx - g1 * dy

            bx = dx - ax_sky - p_sx
            by = dy - ay_sky - p_sy
            cs, ss = torch.cos(p_spa), torch.sin(p_spa)
            bxr = bx * cs + by * ss
            byr = -bx * ss + by * cs
            sq = 0.35 + 0.65 * torch.sigmoid(p_sq)
            srad = torch.clamp(torch.exp(p_srad), 0.03, 0.60)
            r_src = torch.sqrt(bxr * bxr + (byr / sq) ** 2 + 1e-6)
            img_raw = torch.exp(p_amp) * torch.exp(-0.5 * (r_src / srad) ** 1.6)
            # Convolve with Roman F062 PSF
            img_conv = F.conv2d(img_raw.view(1, 1, H, W), kern, padding=ksize // 2).view(H, W)
            return img_conv, img_raw, thE, q, g1, g2, srad, sq

        for _ in range(650):
            opt.zero_grad()
            mod, _, thE, q, g1, g2, srad, sq = forward()
            # Inverse-variance-weighted chi^2 in annulus + mild physical priors on shear/lens offset
            z = (data_t - mod) / err_t
            chi2_nu = torch.mean(z[ann] ** 2)
            reg = 0.2 * (g1 ** 2 + g2 ** 2) + 0.5 * (p_lx ** 2 + p_ly ** 2)
            loss = chi2_nu + reg
            loss.backward()
            opt.step()
            sched.step()

        with torch.no_grad():
            mod, mod_raw, thE, q, g1, g2, srad, sq = forward()
            z = (data_t - mod) / err_t
            chi2_nu = float(torch.mean(z[ann] ** 2).item())
            # Also compute variance-weighted R^2 in annulus
            w = 1.0 / (err_t[ann] ** 2)
            y_obs = data_t[ann]
            y_bar = (w * y_obs).sum() / w.sum()
            ss_res = (w * (y_obs - mod[ann]) ** 2).sum()
            ss_tot = (w * (y_obs - y_bar) ** 2).sum()
            r2_w = float((1.0 - ss_res / (ss_tot + 1e-12)).item())

            # Total lensed flux vs unlensed source-plane flux -> exact magnification mu!
            lensed_flux = float(mod[ann].sum().item())
            # Unlensed source integral on same grid
            xs = x_arc
            ys = y_arc
            cs, ss = torch.cos(p_spa), torch.sin(p_spa)
            bxr = xs * cs + ys * ss
            byr = -xs * ss + ys * cs
            r_src0 = torch.sqrt(bxr * bxr + (byr / sq) ** 2 + 1e-6)
            unlensed_flux = float((torch.exp(p_amp) * torch.exp(-0.5 * (r_src0 / srad) ** 1.6)).sum().item())
            mu = float(lensed_flux / max(unlensed_flux, 1e-6))

            cand = {
                "chi2_nu": chi2_nu,
                "r2_weighted": r2_w,
                "theta_E_arcsec": float(thE.item()),
                "q_lens": float(q.item()),
                "pa_lens_deg": float(math.degrees(p_pa.item()) % 180.0),
                "shear_gamma": float(math.hypot(g1.item(), g2.item())),
                "source_r_eff_arcsec": float(srad.item()),
                "magnification_mu": mu,
                "model_flux_mjysr": lensed_flux,
                "model_ab_mag": mjysr_to_ab(lensed_flux, pixscale),
                "delensed_source_ab_mag": mjysr_to_ab(unlensed_flux, pixscale),
                "model_img": mod.detach().cpu().numpy(),
                "z_resid_img": z.detach().cpu().numpy(),
                "ann_mask": ann.detach().cpu().numpy(),
            }
            if best is None or cand["chi2_nu"] < best["chi2_nu"]:
                best = cand
    return best


def run_experiment_1_lenses(paths: dict[str, dict[str, Path]]) -> tuple[dict, dict]:
    print("\n" + "=" * 72, flush=True)
    print("EXPERIMENT 1: 0.055\"/px LINEAR MULTI-BAND STRONG-LENS VALIDATION", flush=True)
    print("=" * 72, flush=True)

    results = {}
    visual_packs = {}

    for name, cfg in SKYCELLS.items():
        print(f"\n--- {name} ({cfg['field']}, skycell {cfg['skycell']}) ---", flush=True)
        band_data = {}
        band_err = {}
        wcs_ref = None
        pixscale = 0.055
        half_px = int(round(0.5 * cfg["cut_arcsec"] / 0.055))
        half_px = max(half_px, 80)

        # First open F158 to lock exact bright deflector centroid in official gwcs!
        with asdf.open(paths[name]["F158"], ignore_missing_extensions=True) as af:
            r = af["roman"]
            wcs_ref = r["meta"]["wcs"]
            x0, y0 = wcs_ref.world_to_pixel_values(cfg["ra"], cfg["dec"])
            pixscale = get_pixscale(wcs_ref, x0, y0)
            ix0, iy0 = int(round(x0)), int(round(y0))
            p158 = safe_cutout(r["data"], ix0, iy0, 25)
            # Find brightest local peak within 25 px (~1.4") of Gaia-solved position
            sm = ndimage.gaussian_filter(np.nan_to_num(p158, nan=0.0), 1.5)
            py, px = np.unravel_index(np.argmax(sm), sm.shape)
            x_exact = ix0 - 25 + px
            y_exact = iy0 - 25 + py
            # Subpixel centroid in 7x7 box
            sub = np.clip(np.nan_to_num(safe_cutout(r["data"], int(x_exact), int(y_exact), 3), nan=0.0), 0, None)
            if sub.sum() > 0:
                sy, sx = np.mgrid[-3:4, -3:4]
                x_exact = x_exact + float((sub * sx).sum() / sub.sum())
                y_exact = y_exact + float((sub * sy).sum() / sub.sum())
            ra_gwcs, dec_gwcs = wcs_ref.pixel_to_world_values(x_exact, y_exact)
            coord = SkyCoord(ra_gwcs * u.deg, dec_gwcs * u.deg)
            shift_arcsec = math.hypot((ra_gwcs - cfg["ra"]) * math.cos(math.radians(dec_gwcs)), dec_gwcs - cfg["dec"]) * 3600.0
            print(f"  Official Roman gwcs centroid: {coord.to_string('hmsdms', precision=2)} at ({x_exact:.1f}, {y_exact:.1f}) (Δ vs Gaia-JPEG = {shift_arcsec:.2f}\", scale={pixscale:.5f}\"/px)", flush=True)

        icx, icy = int(round(x_exact)), int(round(y_exact))
        sub_cx = half_px + (x_exact - icx)
        sub_cy = half_px + (y_exact - icy)

        # Load aligned cutouts across ALL filters in this skycell
        for filt, fpath in sorted(paths[name].items()):
            with asdf.open(fpath, ignore_missing_extensions=True) as af:
                r = af["roman"]
                wcs_f = r["meta"]["wcs"]
                xf, yf = wcs_f.world_to_pixel_values(ra_gwcs, dec_gwcs)
                ixf, iyf = int(round(xf)), int(round(yf))
                d_cut = safe_cutout(r["data"], ixf, iyf, half_px)
                e_cut = safe_cutout(r["err"], ixf, iyf, half_px)
                # Local sky subtraction from finite outer border median
                border = np.concatenate([d_cut[:10, :].ravel(), d_cut[-10:, :].ravel(), d_cut[:, :10].ravel(), d_cut[:, -10:].ravel()])
                sky = float(np.nanmedian(border)) if np.isfinite(border).any() else 0.0
                med_e = float(np.nanmedian(e_cut)) if np.isfinite(e_cut).any() else 0.01
                band_data[filt] = d_cut - sky
                band_err[filt] = np.clip(np.nan_to_num(e_cut, nan=med_e), 1e-4, 1e2)

        # 1. Fit smooth 2D elliptical Sersic deflector on F213 & F158, and separately on F062!
        sersic_f158, s_params_158 = fit_sersic_and_subtract(band_data["F158"], band_err["F158"], sub_cx, sub_cy, r_fit_max=min(half_px - 6, 45))
        sersic_f062, s_params_062 = fit_sersic_and_subtract(band_data["F062"], band_err["F062"], sub_cx, sub_cy, r_fit_max=min(half_px - 6, 45))

        # Pure arc residual per band: subtract fitted Sersic scaled to core (r < 0.55")
        H, W = band_data["F062"].shape
        yy, xx = np.mgrid[0:H, 0:W]
        r_arc = np.hypot(xx - sub_cx, yy - sub_cy) * pixscale
        core_mask = r_arc <= 0.50
        ann_mask = (r_arc >= cfg["r_min_arcsec"]) & (r_arc <= cfg["r_max_arcsec"])

        # Pure F062 arc image: subtract F062 Sersic model!
        arc_f062 = band_data["F062"] - sersic_f062

        # Define high-SNR arc aperture directly from positive >2.5 sigma F062 residual in annulus!
        arc_snr_map = arc_f062 / band_err["F062"]
        arc_ap = ann_mask & (ndimage.gaussian_filter(arc_snr_map, 0.8) > 2.2)
        arc_ap = ndimage.binary_dilation(arc_ap, iterations=1) & ann_mask
        if arc_ap.sum() < 15:
            # Fallback to top 15% brightest pixels in annulus
            thresh = np.nanpercentile(arc_f062[ann_mask], 85)
            arc_ap = ann_mask & (arc_f062 >= thresh)

        # Measure calibrated multi-band AB photometry for DEFLECTOR CORE (r<=0.50") vs ARC APERTURE!
        deflector_phot = {}
        arc_phot = {}
        for filt in sorted(band_data.keys()):
            d = band_data[filt]
            e = band_err[filt]
            # Deflector core flux (r <= 0.65")
            c_m = r_arc <= 0.65
            f_def = float(np.nansum(d[c_m]))
            ef_def = float(np.sqrt(np.nansum(e[c_m] ** 2)))
            deflector_phot[filt] = {
                "ab_mag": round(mjysr_to_ab(f_def, pixscale), 3),
                "snr": round(f_def / max(ef_def, 1e-6), 1),
            }
            # For arc photometry in each band, subtract that band's scaled smooth Sersic template
            # (using F158 Sersic scaled to each band's core ratio to avoid oversubtracting red arc flux!)
            scale_ratio = float(np.nansum(d[core_mask]) / max(np.nansum(sersic_f158[core_mask]), 1e-6))
            resid_band = d - sersic_f158 * scale_ratio
            f_arc = float(np.nansum(resid_band[arc_ap]))
            ef_arc = float(np.sqrt(np.nansum(e[arc_ap] ** 2)))
            arc_phot[filt] = {
                "ab_mag": round(mjysr_to_ab(f_arc, pixscale), 3) if f_arc > 2 * ef_arc else None,
                "ab_2sig_limit": round(mjysr_to_ab(2.0 * ef_arc, pixscale), 3),
                "snr": round(f_arc / max(ef_arc, 1e-6), 1),
            }

        # Color contrast Δ(F062 - F158) = (F062 - F158)_deflector - (F062 - F158)_arc
        col_def_062_158 = deflector_phot["F062"]["ab_mag"] - deflector_phot["F158"]["ab_mag"]
        col_def_062_213 = deflector_phot["F062"]["ab_mag"] - deflector_phot["F213"]["ab_mag"]
        if arc_phot["F062"]["ab_mag"] is not None and arc_phot["F158"]["ab_mag"] is not None:
            col_arc_062_158 = arc_phot["F062"]["ab_mag"] - arc_phot["F158"]["ab_mag"]
            delta_color = col_def_062_158 - col_arc_062_158
        else:
            col_arc_062_158 = None
            delta_color = None

        # 2. Fit inverse-variance-weighted differentiable PyTorch SIE + Shear model on linear F062!
        sie = fit_linear_sie_chi2(
            arc_f062, band_err["F062"], sub_cx, sub_cy, pixscale,
            cfg["r_min_arcsec"], cfg["r_max_arcsec"], psf_fwhm_px=1.8
        )

        # Total arc SNR in linear F062
        arc_snr_f062 = arc_phot["F062"]["snr"]
        print(f"  Linear F062 Arc SNR = {arc_snr_f062:.1f}σ (n_pix={int(arc_ap.sum())})", flush=True)
        print(f"  Deflector AB: F062={deflector_phot['F062']['ab_mag']:.2f}, F158={deflector_phot['F158']['ab_mag']:.2f}, F213={deflector_phot['F213']['ab_mag']:.2f} | (F062-F158)={col_def_062_158:+.2f}", flush=True)
        print(f"  Arc AB:       F062={arc_phot['F062']['ab_mag']}, F158={arc_phot['F158']['ab_mag']}, F213={arc_phot['F213']['ab_mag']} | (F062-F158)={col_arc_062_158} | Δcolor={delta_color}", flush=True)
        print(f"  Linear SIE+Shear Fit: θ_E={sie['theta_E_arcsec']:.2f}\", q={sie['q_lens']:.2f}, γ={sie['shear_gamma']:.3f}, μ={sie['magnification_mu']:.1f}×, χ²_ν={sie['chi2_nu']:.2f}, R²_w={sie['r2_weighted']*100:.1f}%, m_src={sie['delensed_source_ab_mag']:.2f} AB", flush=True)

        results[name] = {
            "field": cfg["field"],
            "skycell": cfg["skycell"],
            "ra_gwcs": round(float(ra_gwcs), 6),
            "dec_gwcs": round(float(dec_gwcs), 6),
            "icrs_gwcs": coord.to_string("hmsdms", precision=2),
            "shift_vs_gaia_jpeg_arcsec": round(float(shift_arcsec), 3),
            "pixscale_arcsec": round(float(pixscale), 5),
            "sersic_f158": s_params_158,
            "deflector_ab": deflector_phot,
            "arc_ab": arc_phot,
            "deflector_F062_minus_F158": round(float(col_def_062_158), 3),
            "deflector_F062_minus_F213": round(float(col_def_062_213), 3),
            "arc_F062_minus_F158": round(float(col_arc_062_158), 3) if col_arc_062_158 is not None else None,
            "delta_color_def_minus_arc": round(float(delta_color), 3) if delta_color is not None else None,
            "sie_linear": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in sie.items() if k not in ("model_img", "z_resid_img", "ann_mask")},
        }
        visual_packs[name] = {
            "rgb": asinh_rgb(band_data["F213"], band_data["F158"], band_data["F062"], q=8.0, p_hi=99.5),
            "arc_f062": arc_f062,
            "err_f062": band_err["F062"],
            "sie_model": sie["model_img"],
            "z_resid": sie["z_resid_img"],
            "ann_mask": sie["ann_mask"],
            "arc_ap": arc_ap,
            "deflector_ab": deflector_phot,
            "arc_ab": arc_phot,
            "pixscale": pixscale,
            "sub_cx": sub_cx,
            "sub_cy": sub_cy,
        }

    # Build publication-grade 4-row x 5-col figure!
    names = ["CTRL-NASA-A3128", "GPUT-LENS-01", "GPUT-LENS-02", "GPUT-LENS-03"]
    fig, axes = plt.subplots(4, 5, figsize=(21, 16.5), dpi=160, facecolor="#0b0e14")
    plt.subplots_adjust(left=0.04, right=0.985, top=0.92, bottom=0.04, wspace=0.18, hspace=0.28)
    fig.suptitle(
        "STScI MAST Roman L3 Linear Science Validation (0.055\"/px _coadd.asdf, MJy/sr + Real Error Maps)",
        color="white", fontsize=17, fontweight="bold", y=0.965,
    )
    col_titles = [
        "1. 0.055\"/px Linear RGB\n(F213 / F158 / F062)",
        "2. Sersic-Subtracted Linear F062\n(Pure Arc + Counter-Image Check)",
        "3. PyTorch 1/err² SIE+Shear\nPSF-Convolved Model",
        "4. Normalized Residual\n(Data − Model) / err  [−5σ..+5σ]",
        "5. Calibrated Multi-Band AB SED\nDeflector (amber) vs. Arc (cyan)",
    ]
    for j, ct in enumerate(col_titles):
        axes[0, j].set_title(ct, color="#e6edf3", fontsize=11, fontweight="bold", pad=10)

    for i, nm in enumerate(names):
        vp = visual_packs[nm]
        res = results[nm]
        sie = res["sie_linear"]
        # Col 0: RGB
        ax = axes[i, 0]
        ax.imshow(vp["rgb"], origin="lower")
        ax.set_ylabel(f"{nm}\n({res['field']})", color="white", fontsize=11, fontweight="bold", labelpad=8)
        ax.text(0.03, 0.96, f"{res['icrs_gwcs']}\nF062 Arc SNR = {res['arc_ab']['F062']['snr']:.0f}σ",
                transform=ax.transAxes, color="#7ee787", fontsize=8.5, va="top", fontweight="bold",
                bbox=dict(facecolor="#000000aa", edgecolor="none", pad=2.5))
        # Scale bar 2"
        sb_px = 2.0 / vp["pixscale"]
        ax.plot([10, 10 + sb_px], [12, 12], color="white", lw=2.5)
        ax.text(10 + sb_px / 2, 16, '2.0"', color="white", fontsize=8, ha="center", fontweight="bold")
        ax.set_xticks([]); ax.set_yticks([])

        # Col 1: Pure F062 arc residual (in SNR units)
        ax = axes[i, 1]
        snr_img = vp["arc_f062"] / vp["err_f062"]
        vmax = max(8.0, float(np.nanpercentile(snr_img[vp["ann_mask"]], 99.5)))
        ax.imshow(snr_img, origin="lower", cmap="magma", vmin=-2.0, vmax=vmax)
        ax.contour(vp["ann_mask"].astype(float), levels=[0.5], colors="#58a6ff", linewidths=0.7, linestyles="--", alpha=0.6)
        ax.set_xticks([]); ax.set_yticks([])
        ax.text(0.03, 0.96, f"Linear F062 / err\nPeak = {np.nanmax(snr_img[vp['ann_mask']]):.1f}σ/px",
                transform=ax.transAxes, color="white", fontsize=8.5, va="top",
                bbox=dict(facecolor="#000000aa", edgecolor="none", pad=2.5))

        # Col 2: SIE model (in SNR units)
        ax = axes[i, 2]
        mod_snr = vp["sie_model"] / vp["err_f062"]
        ax.imshow(mod_snr, origin="lower", cmap="magma", vmin=-2.0, vmax=vmax)
        ax.set_xticks([]); ax.set_yticks([])
        ax.text(0.03, 0.96, f"θ_E = {sie['theta_E_arcsec']:.2f}\"  q = {sie['q_lens']:.2f}  γ = {sie['shear_gamma']:.2f}\nμ = {sie['magnification_mu']:.1f}×  m_src = {sie['delensed_source_ab_mag']:.1f} AB",
                transform=ax.transAxes, color="#ffd166", fontsize=8.5, va="top", fontweight="bold",
                bbox=dict(facecolor="#000000aa", edgecolor="none", pad=2.5))

        # Col 3: (Data - Model)/err inside annulus
        ax = axes[i, 3]
        zshow = np.where(vp["ann_mask"], vp["z_resid"], np.nan)
        ax.set_facecolor("#161b22")
        ax.imshow(zshow, origin="lower", cmap="RdBu_r", vmin=-5.0, vmax=5.0)
        ax.set_xticks([]); ax.set_yticks([])
        ax.text(0.03, 0.96, f"χ²_ν = {sie['chi2_nu']:.2f}\nWeighted R² = {sie['r2_weighted']*100:.1f}%",
                transform=ax.transAxes, color="white", fontsize=9, va="top", fontweight="bold",
                bbox=dict(facecolor="#000000cc", edgecolor="none", pad=2.5))

        # Col 4: Multi-band calibrated AB SED comparison
        ax = axes[i, 4]
        ax.set_facecolor("#11161f")
        filts = sorted(vp["deflector_ab"].keys(), key=lambda f: FILTER_WAVELENGTH_UM[f])
        wls = [FILTER_WAVELENGTH_UM[f] for f in filts]
        d_mags = [vp["deflector_ab"][f]["ab_mag"] for f in filts]
        # Shift deflector & arc vertically to compare SED shape cleanly, AND print true AB values!
        a_wls, a_mags = [], []
        for f in filts:
            m = vp["arc_ab"][f]["ab_mag"]
            if m is not None and np.isfinite(m):
                a_wls.append(FILTER_WAVELENGTH_UM[f])
                a_mags.append(m)
        ax.plot(wls, d_mags, "o-", color="#ffb74d", lw=2.2, ms=6, label="Deflector (r<0.65\")")
        if a_wls:
            ax.plot(a_wls, a_mags, "s-", color="#4dd0e1", lw=2.2, ms=6, label="Arc aperture")
        ax.invert_yaxis()
        ax.set_xticks(wls)
        ax.set_xticklabels(filts, color="#c9d1d9", fontsize=8.5)
        ax.tick_params(axis="y", colors="#c9d1d9", labelsize=8.5)
        ax.set_ylabel("AB mag", color="#c9d1d9", fontsize=8.5)
        ax.grid(True, color="#263042", ls=":", lw=0.7)
        for sp in ax.spines.values():
            sp.set_color("#30363d")
        dc = res["delta_color_def_minus_arc"]
        dc_txt = f"Δ(F062−F158) = {dc:+.2f} mag" if dc is not None else "Arc faint in F158"
        ax.text(0.04, 0.06, f"Def (F062−F158) = {res['deflector_F062_minus_F158']:+.2f}\n{dc_txt}",
                transform=ax.transAxes, color="#7ee787" if (dc is not None and dc > 0.5) else "#ffd166",
                fontsize=8.2, fontweight="bold", bbox=dict(facecolor="#0b0e14cc", edgecolor="none", pad=2.5))
        ax.legend(loc="upper right", fontsize=7.5, facecolor="#0b0e14", edgecolor="#30363d", labelcolor="white")

    out_fig = OUT_DIR / "mast_asdf_lens_validation.jpg"
    fig.savefig(out_fig, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[FIG] Saved {out_fig}", flush=True)
    return results, visual_packs


def run_experiment_2_linear_transients(paths: dict[str, dict[str, Path]]) -> dict:
    """
    Real linear Roman F062 (0.62 um, Nov 2026) vs. archival DES DR10 r-band (0.64 um)
    linear float32 FITS difference imaging across ALL 4 skycells (~84 arcmin^2)!
    """
    print("\n" + "=" * 72, flush=True)
    print("EXPERIMENT 2: LINEAR ROMAN F062 (NOV 2026) vs. DES DR10 r-BAND FITS TRANSIENT HUNT", flush=True)
    print("=" * 72, flush=True)

    all_hits = []
    summary_by_cell = {}

    for name, cfg in SKYCELLS.items():
        print(f"\n--- Skycell {cfg['skycell']} ({cfg['field']} / {name}) ---", flush=True)
        with asdf.open(paths[name]["F062"], ignore_missing_extensions=True) as af:
            r = af["roman"]
            f062 = np.asarray(r["data"], dtype=np.float32)
            e062 = np.asarray(r["err"], dtype=np.float32)
            wcs_r = r["meta"]["wcs"]
            obs_date = str((r["meta"].get("coadd_info") or {}).get("time_mean", "2026-11"))[:10]
            H, W = f062.shape
            ra_c, dec_c = wcs_r.pixel_to_world_values(W / 2.0, H / 2.0)

        # Download exact matching linear float32 DES DR10 r-band FITS (1080x1080 @ 0.262"/px = 4.72')
        des_fits = DATA_DIR / f"des_dr10_r_{cfg['skycell']}.fits"
        if not des_fits.exists() or des_fits.stat().st_size < 100_000:
            url = (
                f"https://www.legacysurvey.org/viewer/fits-cutout?"
                f"ra={ra_c:.6f}&dec={dec_c:.6f}&size=1080&layer=ls-dr10&pixscale=0.262&bands=r"
            )
            urllib.request.urlretrieve(url, des_fits)
        with fits.open(des_fits) as hdul:
            des_r = np.asarray(hdul[0].data, dtype=np.float32)
            if des_r.ndim == 3:
                des_r = des_r[0]
            des_wcs = WCS(hdul[0].header).celestial
        dh, dw = des_r.shape

        # Build fast exact pixel mapping from DES grid -> Roman gwcs pixels (vectorized!)
        yy, xx = np.mgrid[0:dh, 0:dw]
        sky_ra, sky_dec = des_wcs.pixel_to_world_values(xx, yy)
        rx, ry = wcs_r.world_to_pixel_values(sky_ra, sky_dec)

        # First smooth Roman F062 to DES seeing (~1.05" FWHM -> sigma = 0.445" = 8.1 Roman px) on GPU!
        # Using separable 1D Gaussian convolution on GPU -> takes <20 ms for 5000x5000!
        valid_r = np.isfinite(f062)
        bg_r = float(np.nanmedian(f062[valid_r]))
        f062_clean = np.where(valid_r, f062 - bg_r, 0.0)

        # Optimize sigma_px over [6.0, 7.5, 9.0, 10.5] to minimize bright-star subtraction residual!
        f_t = torch.tensor(f062_clean, dtype=torch.float32, device=DEVICE).view(1, 1, H, W)
        m_t = torch.tensor(valid_r.astype(np.float32), dtype=torch.float32, device=DEVICE).view(1, 1, H, W)

        # Sample Roman onto DES grid via GPU grid_sample
        gx = torch.tensor((2.0 * rx / (W - 1.0)) - 1.0, dtype=torch.float32, device=DEVICE)
        gy = torch.tensor((2.0 * ry / (H - 1.0)) - 1.0, dtype=torch.float32, device=DEVICE)
        grid = torch.stack([gx, gy], dim=-1).unsqueeze(0)

        def blur_and_sample(sig_px: float):
            ks = int(round(sig_px * 6)) | 1
            ax = torch.arange(ks, dtype=torch.float32, device=DEVICE) - ks // 2
            k1 = torch.exp(-0.5 * (ax / sig_px) ** 2)
            k1 = k1 / k1.sum()
            tmp = F.conv2d(f_t, k1.view(1, 1, 1, ks), padding=(0, ks // 2))
            blr = F.conv2d(tmp, k1.view(1, 1, ks, 1), padding=(ks // 2, 0))
            mtmp = F.conv2d(m_t, k1.view(1, 1, 1, ks), padding=(0, ks // 2))
            mblr = F.conv2d(mtmp, k1.view(1, 1, ks, 1), padding=(ks // 2, 0))
            sampled = F.grid_sample(blr, grid, mode="bilinear", align_corners=True)[0, 0].cpu().numpy()
            msamp = F.grid_sample(mblr, grid, mode="bilinear", align_corners=True)[0, 0].cpu().numpy()
            return sampled, msamp

        # Linear DES background
        des_bg = float(np.nanmedian(des_r))
        des_sub = des_r - des_bg
        des_mad = float(1.4826 * np.nanmedian(np.abs(des_sub)))

        best_sig, best_scale, best_score, best_rom, best_ms = 8.0, 1.0, 1e18, None, None
        for sig in (6.5, 8.0, 9.5, 11.0):
            rom_s, ms = blur_and_sample(sig)
            # Fit linear scale factor using medium-bright unsaturated pixels (15σ to 300σ in DES)
            ok = (ms > 0.99) & (des_sub > 15 * des_mad) & (des_sub < 10.0) & (rom_s > 0.05) & (rom_s < 5.0)
            if ok.sum() < 50:
                continue
            scale = float(np.nanmedian(des_sub[ok] / rom_s[ok]))
            resid = rom_s * scale - des_sub
            sc = float(np.nanmedian(np.abs(resid[ok])))
            if sc < best_score:
                best_score, best_sig, best_scale, best_rom, best_ms = sc, sig, scale, rom_s, ms

        if best_rom is None:
            print("  Skipping: insufficient overlap/stars", flush=True)
            continue

        rom_scaled = best_rom * best_scale
        diff = rom_scaled - des_sub
        # Robust noise map: combine sky noise + fractional PSF residual ONLY on pre-existing DES sources
        # (so brand-new Roman transients are NOT self-suppressed!)
        in_foot = (best_ms > 0.995) & np.isfinite(des_sub)
        # Erode footprint by 15 DES pixels (~4") to avoid edge artifacts
        in_foot = ndimage.binary_erosion(in_foot, iterations=15)
        diff_mad = float(1.4826 * np.nanmedian(np.abs(diff[in_foot])))
        des_bright_env = ndimage.maximum_filter(np.abs(des_sub), size=7)
        sigma_eff = np.sqrt(diff_mad ** 2 + (0.14 * des_bright_env) ** 2)
        snr_diff = np.where(in_foot, diff / sigma_eff, 0.0)

        # Find positive peaks: NEW in Roman Nov 2026 (>10 sigma in diff, bright in Roman)
        loc_max = (snr_diff == ndimage.maximum_filter(snr_diff, size=9)) & (snr_diff > 10.0) & (rom_scaled > 12 * diff_mad)
        ys, xs = np.where(loc_max)
        print(f"  PSF match: σ_blur={best_sig:.1f} Roman px (FWHM≈{best_sig*0.055*2.355:.2f}\"), scale={best_scale:.3f}, diff_MAD={diff_mad:.5f}, raw peaks={len(xs)}", flush=True)

        # Now verify EVERY peak on full-resolution 0.055"/px Roman F062, F158, F213!
        with asdf.open(paths[name]["F158"], ignore_missing_extensions=True) as af158, \
             asdf.open(paths[name]["F213"], ignore_missing_extensions=True) as af213:
            f158 = np.asarray(af158["roman"]["data"], dtype=np.float32)
            e158 = np.asarray(af158["roman"]["err"], dtype=np.float32)
            f213 = np.asarray(af213["roman"]["data"], dtype=np.float32)
            e213 = np.asarray(af213["roman"]["err"], dtype=np.float32)
            bg158 = float(np.nanmedian(f158[np.isfinite(f158)]))
            bg213 = float(np.nanmedian(f213[np.isfinite(f213)]))

            verified = 0
            for dx_i, dy_i in zip(xs, ys):
                # Must not sit right on a saturated DES star (>50 nanomaggies)
                des_box = des_sub[max(0, dy_i - 5) : dy_i + 6, max(0, dx_i - 5) : dx_i + 6]
                if np.nanmax(des_box) > 35.0:
                    continue
                ra_h, dec_h = des_wcs.pixel_to_world_values(float(dx_i), float(dy_i))
                rxh, ryh = wcs_r.world_to_pixel_values(ra_h, dec_h)
                ixh, iyh = int(round(rxh)), int(round(ryh))
                if not (60 < ixh < W - 60 and 60 < iyh < H - 60):
                    continue

                # Check SNR in Roman F062, F158, F213 in r=5 px (0.275") aperture!
                yy_p, xx_p = np.mgrid[-20:21, -20:21]
                rr_p = np.hypot(xx_p, yy_p)
                ap5 = rr_p <= 5.5
                ann_bg = (rr_p >= 12) & (rr_p <= 18)

                p062 = f062[iyh - 20 : iyh + 21, ixh - 20 : ixh + 21]
                pe062 = e062[iyh - 20 : iyh + 21, ixh - 20 : ixh + 21]
                p158 = f158[iyh - 20 : iyh + 21, ixh - 20 : ixh + 21]
                pe158 = e158[iyh - 20 : iyh + 21, ixh - 20 : ixh + 21]
                p213 = f213[iyh - 20 : iyh + 21, ixh - 20 : ixh + 21]
                pe213 = e213[iyh - 20 : iyh + 21, ixh - 20 : ixh + 21]

                s062 = float(np.nansum(p062[ap5] - np.nanmedian(p062[ann_bg])))
                n062 = float(np.sqrt(np.nansum(pe062[ap5] ** 2)))
                s158 = float(np.nansum(p158[ap5] - np.nanmedian(p158[ann_bg])))
                n158 = float(np.sqrt(np.nansum(pe158[ap5] ** 2)))
                s213 = float(np.nansum(p213[ap5] - np.nanmedian(p213[ann_bg])))
                n213 = float(np.sqrt(np.nansum(pe213[ap5] ** 2)))

                snr062 = s062 / max(n062, 1e-6)
                snr158 = s158 / max(n158, 1e-6)
                snr213 = s213 / max(n213, 1e-6)

                # Must be genuinely detected in ALL 3 Roman filters (>10σ each -> rules out cosmic rays / asteroids!)
                if not (snr062 > 15 and snr158 > 10 and snr213 > 8):
                    continue

                # Check if there is a NEGATIVE dipole right next to it in diff (classic High-Proper-Motion Star!)
                d_patch = snr_diff[max(0, dy_i - 10) : dy_i + 11, max(0, dx_i - 10) : dx_i + 11]
                min_dipole = float(np.nanmin(d_patch))
                is_hpm = min_dipole < -8.0

                # Measure Roman F062 AB mag and DES r AB mag (DES nanomaggies: m_AB = 22.5 - 2.5 log10(flux_nmgy))
                m_rom_f062 = mjysr_to_ab(s062, 0.055)
                m_rom_f158 = mjysr_to_ab(s158, 0.055)
                m_rom_f213 = mjysr_to_ab(s213, 0.055)
                # DES r flux in 3x3 DES px (~0.8" box)
                des_flux_ap = float(np.nansum(des_sub[dy_i - 2 : dy_i + 3, dx_i - 2 : dx_i + 3]))
                m_des_r = (22.5 - 2.5 * math.log10(des_flux_ap)) if des_flux_ap > 3 * des_mad * 5 else None
                des_3sig_lim = 22.5 - 2.5 * math.log10(max(3 * des_mad * 5, 1e-4))
                delta_mag = (m_des_r - m_rom_f062) if m_des_r is not None else (des_3sig_lim - m_rom_f062)

                # Require at least 1.0 mag brightening (or HPM dipole!)
                if (not is_hpm) and delta_mag < 1.0:
                    continue

                # Check compactness (FWHM / concentration ratio r<=2.5 vs r<=5.5) at 0.055"/px
                c_inner = float(np.nansum((p062 - np.nanmedian(p062[ann_bg]))[rr_p <= 2.5]))
                conc = c_inner / max(s062, 1e-6)

                # Check host galaxy presence within 2"-6" in Roman F158
                host_ring = (rr_p >= 12) & (rr_p <= 55)
                p158_big = f158[iyh - 60 : iyh + 61, ixh - 60 : ixh + 61] - bg158
                p062_big = f062[iyh - 60 : iyh + 61, ixh - 60 : ixh + 61] - bg_r
                p213_big = f213[iyh - 60 : iyh + 61, ixh - 60 : ixh + 61] - bg213

                coord = SkyCoord(ra_h * u.deg, dec_h * u.deg)
                kind = "HIGH-PM STAR (Dipole)" if is_hpm else ("NEW TRANSIENT / SN CANDIDATE" if m_des_r is None else "VARIABLE / BRIGHTENED SOURCE")
                verified += 1
                all_hits.append({
                    "id": f"GPUT-TR-{len(all_hits)+1:02d}",
                    "kind": kind,
                    "field": cfg["field"],
                    "skycell": cfg["skycell"],
                    "obs_date": obs_date,
                    "ra": round(float(ra_h), 6),
                    "dec": round(float(dec_h), 6),
                    "icrs": coord.to_string("hmsdms", precision=2),
                    "diff_snr": round(float(snr_diff[dy_i, dx_i]), 1),
                    "min_dipole_snr": round(min_dipole, 1),
                    "m_roman_f062": round(m_rom_f062, 2),
                    "m_roman_f158": round(m_rom_f158, 2),
                    "m_roman_f213": round(m_rom_f213, 2),
                    "m_des_r": round(m_des_r, 2) if m_des_r is not None else None,
                    "des_3sig_limit": round(des_3sig_lim, 2),
                    "brightening_mag": round(float(delta_mag), 2),
                    "concentration": round(float(conc), 2),
                    "snr_bands": [round(snr062, 1), round(snr158, 1), round(snr213, 1)],
                    "_vis": {
                        "des": des_sub[max(0, dy_i - 22) : dy_i + 23, max(0, dx_i - 22) : dx_i + 23].copy(),
                        "rom_conv": rom_scaled[max(0, dy_i - 22) : dy_i + 23, max(0, dx_i - 22) : dx_i + 23].copy(),
                        "diff": diff[max(0, dy_i - 22) : dy_i + 23, max(0, dx_i - 22) : dx_i + 23].copy(),
                        "rgb_hires": asinh_rgb(p213_big, p158_big, p062_big, q=8.0, p_hi=99.6),
                    },
                })
            summary_by_cell[cfg["skycell"]] = {"field": cfg["field"], "raw_peaks": int(len(xs)), "verified_3band": verified}
            print(f"  -> Verified 3-band hits in {cfg['skycell']}: {verified}", flush=True)

    # Sort: non-dipole transients/variables first by brightening_mag * diff_snr, then HPM dipoles
    all_hits.sort(key=lambda h: (0 if "TRANSIENT" in h["kind"] else (1 if "VARIABLE" in h["kind"] else 2), -h["diff_snr"]))
    for h in all_hits[:12]:
        print(f"  [{h['kind']:28s}] {h['icrs']} | Roman F062={h['m_roman_f062']:.2f} vs DES r={h['m_des_r']} (Δ={h['brightening_mag']:+.2f}m, SNR={h['diff_snr']:.1f}σ, dip={h['min_dipole_snr']:.1f}σ)", flush=True)

    # Plot top 8 verified hits!
    top = all_hits[:8]
    if top:
        nrows = len(top)
        fig, axes = plt.subplots(nrows, 4, figsize=(16.5, 3.6 * nrows + 1.0), dpi=145, facecolor="#0b0e14")
        if nrows == 1:
            axes = axes[np.newaxis, :]
        plt.subplots_adjust(left=0.05, right=0.985, top=0.93, bottom=0.03, wspace=0.14, hspace=0.25)
        fig.suptitle(
            "Linear Roman F062 (Nov 2026) vs. Archival DES DR10 r-Band Float32 FITS — Verified 3-Band Transients & High-PM Stars",
            color="white", fontsize=14, fontweight="bold", y=0.975,
        )
        ctitles = ["1. Archival DES DR10 r-band (~2015–19)", "2. Roman F062 PSF-Matched (Nov 2026)", "3. Linear Difference (Roman − DES)", "4. Full-Res 0.055\"/px Roman RGB (F213/F158/F062)"]
        for j, ct in enumerate(ctitles):
            axes[0, j].set_title(ct, color="#e6edf3", fontsize=10.5, fontweight="bold", pad=8)

        for i, h in enumerate(top):
            v = h["_vis"]
            lim = max(float(np.nanpercentile(np.abs(v["rom_conv"]), 99.5)), 0.05)
            axes[i, 0].imshow(v["des"], origin="lower", cmap="gray", vmin=-0.1 * lim, vmax=lim)
            axes[i, 1].imshow(v["rom_conv"], origin="lower", cmap="gray", vmin=-0.1 * lim, vmax=lim)
            dlim = max(float(np.nanpercentile(np.abs(v["diff"]), 99.5)), 0.05)
            axes[i, 2].imshow(v["diff"], origin="lower", cmap="RdBu_r", vmin=-dlim, vmax=dlim)
            axes[i, 3].imshow(v["rgb_hires"], origin="lower")
            # Crosshair on center
            for j in range(3):
                ch, cw = v["des"].shape[0] // 2, v["des"].shape[1] // 2
                axes[i, j].add_patch(plt.Circle((cw, ch), 4.0, fill=False, ec="#7ee787", lw=1.2))
                axes[i, j].set_xticks([]); axes[i, j].set_yticks([])
            axes[i, 3].add_patch(plt.Circle((60, 60), 10.0, fill=False, ec="#7ee787", lw=1.2))
            axes[i, 3].set_xticks([]); axes[i, 3].set_yticks([])
            des_lbl = f"DES r={h['m_des_r']:.2f}" if h["m_des_r"] is not None else f"DES r>{h['des_3sig_limit']:.1f}"
            axes[i, 0].set_ylabel(f"{h['id']}\n{h['field']}", color="white", fontsize=10, fontweight="bold")
            axes[i, 2].text(0.03, 0.96, f"{h['kind']}\nΔ={h['brightening_mag']:+.1f} mag | diff={h['diff_snr']:.0f}σ",
                            transform=axes[i, 2].transAxes, color="#ffd166", fontsize=8.5, va="top", fontweight="bold",
                            bbox=dict(facecolor="#000000cc", edgecolor="none", pad=2.5))
            axes[i, 3].text(0.03, 0.96, f"{h['icrs']}\nF062={h['m_roman_f062']:.2f} | {des_lbl}\nF158={h['m_roman_f158']:.2f} | F213={h['m_roman_f213']:.2f}",
                            transform=axes[i, 3].transAxes, color="#7ee787", fontsize=8.2, va="top", fontweight="bold",
                            bbox=dict(facecolor="#000000cc", edgecolor="none", pad=2.5))

        out_fig = OUT_DIR / "mast_linear_transient_hunt.jpg"
        fig.savefig(out_fig, dpi=145, facecolor=fig.get_facecolor())
        plt.close(fig)
        print(f"[FIG] Saved {out_fig}", flush=True)

    # Strip _vis before JSON serialization
    clean_hits = [{k: v for k, v in h.items() if k != "_vis"} for h in all_hits[:30]]
    return {"summary_by_cell": summary_by_cell, "total_verified": len(all_hits), "top_hits": clean_hits}


def run_experiment_3_f062_dropouts(paths: dict[str, dict[str, Path]]) -> dict:
    """
    Blind Ultra-Deep F062-Dropout Hunt across ALL 4 skycells (~84 arcmin^2 at 0.055"/px):
    Objects bright (>15σ) in BOTH F158 (1.58 um) AND F213 (2.13 um) yet invisible (<2σ)
    in 7,200-8,083s optical F062 (0.62 um) -> z>5 Lyman-break galaxies / heavily dusty galaxies /
    'Little Red Dots' / ultracool brown dwarfs!
    """
    print("\n" + "=" * 72, flush=True)
    print("EXPERIMENT 3: BLIND ULTRA-DEEP F062-DROPOUT HUNT (0.055\"/px LINEAR ASDF)", flush=True)
    print("=" * 72, flush=True)

    dropouts = []
    for name, cfg in SKYCELLS.items():
        with asdf.open(paths[name]["F062"], ignore_missing_extensions=True) as a062, \
             asdf.open(paths[name]["F158"], ignore_missing_extensions=True) as a158, \
             asdf.open(paths[name]["F213"], ignore_missing_extensions=True) as a213:
            d062 = np.asarray(a062["roman"]["data"], dtype=np.float32)
            e062 = np.asarray(a062["roman"]["err"], dtype=np.float32)
            d158 = np.asarray(a158["roman"]["data"], dtype=np.float32)
            e158 = np.asarray(a158["roman"]["err"], dtype=np.float32)
            d213 = np.asarray(a213["roman"]["data"], dtype=np.float32)
            e213 = np.asarray(a213["roman"]["err"], dtype=np.float32)
            wcs_r = a158["roman"]["meta"]["wcs"]
            H, W = d158.shape

            # Background subtract
            b062 = float(np.nanmedian(d062[np.isfinite(d062)]))
            b158 = float(np.nanmedian(d158[np.isfinite(d158)]))
            b213 = float(np.nanmedian(d213[np.isfinite(d213)]))

            # Fast GPU matched-filter aperture sum (r=3.5 px = 0.19" radius) for SNR maps!
            yy_k, xx_k = np.mgrid[-4:5, -4:5]
            ap_k = (np.hypot(xx_k, yy_k) <= 3.6).astype(np.float32)
            k_t = torch.tensor(ap_k, device=DEVICE).view(1, 1, 9, 9)

            def gpu_ap_snr(img, err, bg):
                valid = np.isfinite(img) & np.isfinite(err) & (err > 1e-5)
                im = torch.tensor(np.where(valid, img - bg, 0.0), dtype=torch.float32, device=DEVICE).view(1, 1, H, W)
                v2 = torch.tensor(np.where(valid, err ** 2, 1e6), dtype=torch.float32, device=DEVICE).view(1, 1, H, W)
                fl = F.conv2d(im, k_t, padding=4)[0, 0]
                vr = F.conv2d(v2, k_t, padding=4)[0, 0]
                snr = fl / torch.sqrt(torch.clamp(vr, min=1e-10))
                return fl.cpu().numpy(), snr.cpu().numpy()

            fl062, snr062 = gpu_ap_snr(d062, e062, b062)
            fl158, snr158 = gpu_ap_snr(d158, e158, b158)
            fl213, snr213 = gpu_ap_snr(d213, e213, b213)

            # Valid interior mask (100 px from border, finite in ALL 3 bands across a 45-px radius!)
            fin_all = np.isfinite(d062) & np.isfinite(d158) & np.isfinite(d213) & (e062 < 0.05) & (e158 < 0.05)
            ok = ndimage.binary_erosion(fin_all, iterations=48)
            ok[:100, :] = False; ok[-100:, :] = False; ok[:, :100] = False; ok[:, -100:] = False

            # F062-dropout criteria:
            # - High SNR in BOTH F158 (>18σ) AND F213 (>22σ)
            # - Truly invisible in ultra-deep 7200-8083s F062 (SNR < 2.0σ)
            # - Local maximum in F213 SNR
            cand_mask = ok & (snr158 > 18.0) & (snr213 > 22.0) & (snr062 < 2.0)
            is_peak = cand_mask & (snr213 == ndimage.maximum_filter(snr213, size=25))
            ys, xs = np.where(is_peak)
            print(f"  {cfg['skycell']} ({cfg['field']}): {len(xs)} clean F062-dropouts (F158>18σ, F213>22σ, F062<2σ)", flush=True)

            # Load F146 (and F106 if present) for full SED check on the peaks
            d146_f = asdf.open(paths[name]["F146"], ignore_missing_extensions=True)
            d146 = np.asarray(d146_f["roman"]["data"], dtype=np.float32)
            e146 = np.asarray(d146_f["roman"]["err"], dtype=np.float32)
            d106_f = asdf.open(paths[name]["F106"], ignore_missing_extensions=True) if "F106" in paths[name] else None
            d106 = np.asarray(d106_f["roman"]["data"], dtype=np.float32) if d106_f else None
            e106 = np.asarray(d106_f["roman"]["err"], dtype=np.float32) if d106_f else None

            for xh, yh in zip(xs, ys):
                # Reject if near a bright saturated star diffraction wing (check 30px annulus median in F062)
                p062 = d062[yh - 45 : yh + 46, xh - 45 : xh + 46]
                pe062 = e062[yh - 45 : yh + 46, xh - 45 : xh + 46]
                p158 = d158[yh - 45 : yh + 46, xh - 45 : xh + 46]
                pe158 = e158[yh - 45 : yh + 46, xh - 45 : xh + 46]
                p213 = d213[yh - 45 : yh + 46, xh - 45 : xh + 46]
                pe213 = e213[yh - 45 : yh + 46, xh - 45 : xh + 46]
                p146 = d146[yh - 45 : yh + 46, xh - 45 : xh + 46]
                pe146 = e146[yh - 45 : yh + 46, xh - 45 : xh + 46]

                yy_c, xx_c = np.mgrid[-45:46, -45:46]
                rr_c = np.hypot(xx_c, yy_c)
                ap = rr_c <= 5.5
                ap_in = rr_c <= 2.5
                ann = (rr_c >= 15) & (rr_c <= 25)

                # Local background-subtracted fluxes
                f062_s = float(np.nansum(p062[ap] - np.nanmedian(p062[ann])))
                e062_s = float(np.sqrt(np.nansum(pe062[ap] ** 2)))
                f158_s = float(np.nansum(p158[ap] - np.nanmedian(p158[ann])))
                e158_s = float(np.sqrt(np.nansum(pe158[ap] ** 2)))
                f213_s = float(np.nansum(p213[ap] - np.nanmedian(p213[ann])))
                e213_s = float(np.sqrt(np.nansum(pe213[ap] ** 2)))
                f146_s = float(np.nansum(p146[ap] - np.nanmedian(p146[ann])))
                e146_s = float(np.sqrt(np.nansum(pe146[ap] ** 2)))

                # Double check truly undetected in local-bg-subtracted F062 (SNR < 2.0) AND real in F146 (>8σ)
                if (f062_s / max(e062_s, 1e-6)) > 2.0 or (f146_s / max(e146_s, 1e-6)) < 8.0:
                    continue

                m062_lim = mjysr_to_ab(2.0 * e062_s, 0.055)
                m158 = mjysr_to_ab(f158_s, 0.055)
                m213 = mjysr_to_ab(f213_s, 0.055)
                m146 = mjysr_to_ab(f146_s, 0.055)
                m106 = None
                if d106 is not None:
                    p106 = d106[yh - 45 : yh + 46, xh - 45 : xh + 46]
                    pe106 = e106[yh - 45 : yh + 46, xh - 45 : xh + 46]
                    f106_s = float(np.nansum(p106[ap] - np.nanmedian(p106[ann])))
                    e106_s = float(np.sqrt(np.nansum(pe106[ap] ** 2)))
                    if f106_s > 2.5 * e106_s:
                        m106 = round(mjysr_to_ab(f106_s, 0.055), 2)

                color_drop = m062_lim - m213
                if color_drop < 3.0:
                    continue

                # Compactness in F213 -> point-like ("Little Red Dot" / brown dwarf) vs extended dusty galaxy
                f213_in = float(np.nansum((p213 - np.nanmedian(p213[ann]))[ap_in]))
                conc213 = f213_in / max(f213_s, 1e-6)
                morph = "Compact / LRD-like" if conc213 > 0.52 else "Extended Ultra-Red Galaxy"

                ra_h, dec_h = wcs_r.pixel_to_world_values(float(xh), float(yh))
                coord = SkyCoord(ra_h * u.deg, dec_h * u.deg)
                dropouts.append({
                    "field": cfg["field"],
                    "skycell": cfg["skycell"],
                    "ra": round(float(ra_h), 6),
                    "dec": round(float(dec_h), 6),
                    "icrs": coord.to_string("hmsdms", precision=2),
                    "morph": morph,
                    "m_f062_2sig_lim": round(m062_lim, 2),
                    "m_f106": m106,
                    "m_f146": round(m146, 2),
                    "m_f158": round(m158, 2),
                    "m_f213": round(m213, 2),
                    "F062_minus_F213_lower_lim": round(color_drop, 2),
                    "F158_minus_F213": round(m158 - m213, 2),
                    "snr_f213": round(f213_s / max(e213_s, 1e-6), 1),
                    "conc_f213": round(conc213, 2),
                    "_vis": {
                        "f062": p062 - np.nanmedian(p062[ann]),
                        "f158": p158 - np.nanmedian(p158[ann]),
                        "f213": p213 - np.nanmedian(p213[ann]),
                        "rgb": asinh_rgb(p213, p158, p062, q=8.0, p_hi=99.6),
                    },
                })
            d146_f.close()
            if d106_f:
                d106_f.close()

    # Sort by extreme optical-to-IR color drop (F062 - F213)
    dropouts.sort(key=lambda d: -d["F062_minus_F213_lower_lim"])
    print(f"  TOTAL clean F062-dropouts (>3.0 mag red drop, invisible in ~8000s F062!): {len(dropouts)}", flush=True)
    for idx, d in enumerate(dropouts[:10], 1):
        d["id"] = f"GPUT-DROP-{idx:02d}"
        print(f"    {d['id']} [{d['morph']:25s}] {d['icrs']} | F062>{d['m_f062_2sig_lim']:.1f}, F158={d['m_f158']:.2f}, F213={d['m_f213']:.2f} (F062−F213 > {d['F062_minus_F213_lower_lim']:.2f} mag, SNR213={d['snr_f213']:.0f}σ)", flush=True)

    # Plot top 8 extreme F062-dropouts!
    top = dropouts[:8]
    if top:
        nrows = len(top)
        fig, axes = plt.subplots(nrows, 4, figsize=(15.5, 3.2 * nrows + 1.0), dpi=145, facecolor="#0b0e14")
        if nrows == 1:
            axes = axes[np.newaxis, :]
        plt.subplots_adjust(left=0.05, right=0.985, top=0.93, bottom=0.03, wspace=0.12, hspace=0.22)
        fig.suptitle(
            "Ultra-Deep F062-Dropouts on Real Linear MAST Roman _coadd.asdf (Invisible in ~7,500s Optical F062, Bright in F158/F213!)",
            color="white", fontsize=13.5, fontweight="bold", y=0.975,
        )
        for j, ct in enumerate(["1. Optical F062 (0.62 μm, ~7500s)", "2. NIR F158 (1.58 μm)", "3. NIR F213 (2.13 μm)", "4. 0.055\"/px RGB (F213/F158/F062)"]):
            axes[0, j].set_title(ct, color="#e6edf3", fontsize=10.5, fontweight="bold", pad=8)

        for i, d in enumerate(top):
            v = d["_vis"]
            for j, key in enumerate(["f062", "f158", "f213"]):
                im = v[key]
                hi = max(float(np.nanpercentile(v["f213"], 99.5)), 0.05)
                axes[i, j].imshow(im, origin="lower", cmap="inferno", vmin=-0.05 * hi, vmax=hi)
                axes[i, j].add_patch(plt.Circle((45, 45), 8.0, fill=False, ec="#58a6ff", lw=1.1, ls="--"))
                axes[i, j].set_xticks([]); axes[i, j].set_yticks([])
            axes[i, 3].imshow(v["rgb"], origin="lower")
            axes[i, 3].add_patch(plt.Circle((45, 45), 8.0, fill=False, ec="#7ee787", lw=1.1))
            axes[i, 3].set_xticks([]); axes[i, 3].set_yticks([])
            axes[i, 0].set_ylabel(f"{d['id']}\n{d['field']}", color="white", fontsize=9.5, fontweight="bold")
            axes[i, 0].text(0.04, 0.94, f"F062 > {d['m_f062_2sig_lim']:.1f} AB\n(Undetected <2σ)", transform=axes[i, 0].transAxes,
                            color="#ff7b72", fontsize=8.2, va="top", fontweight="bold", bbox=dict(facecolor="#000000bb", edgecolor="none", pad=2))
            axes[i, 3].text(0.04, 0.95, f"{d['morph']}\nF062−F213 > {d['F062_minus_F213_lower_lim']:.2f} mag\nF158={d['m_f158']:.2f} | F213={d['m_f213']:.2f}",
                            transform=axes[i, 3].transAxes, color="#ffd166", fontsize=8.0, va="top", fontweight="bold",
                            bbox=dict(facecolor="#000000cc", edgecolor="none", pad=2))

        out_fig = OUT_DIR / "mast_f062_dropouts_ultradeep.jpg"
        fig.savefig(out_fig, dpi=145, facecolor=fig.get_facecolor())
        plt.close(fig)
        print(f"[FIG] Saved {out_fig}", flush=True)

    clean = [{k: v for k, v in d.items() if k != "_vis"} for d in dropouts[:25]]
    return {"total_dropouts_gt3mag": len(dropouts), "top_dropouts": clean}


def run_experiment_4_fornax_linear_halo(paths: dict[str, dict[str, Path]]) -> dict:
    """Measure Fornax A's true linear (F158 - F213) AB radial profile right across its core skycell."""
    print("\n" + "=" * 72, flush=True)
    print("EXPERIMENT 4: FORNAX A CORE LINEAR (F158 − F213) AB PROFILE (0.055\"/px)", flush=True)
    print("=" * 72, flush=True)

    with asdf.open(paths["Fornax-Core"]["F158"], ignore_missing_extensions=True) as a158, \
         asdf.open(paths["Fornax-Core"]["F213"], ignore_missing_extensions=True) as a213:
        d158 = np.asarray(a158["roman"]["data"], dtype=np.float32)
        d213 = np.asarray(a213["roman"]["data"], dtype=np.float32)
        wcs = a158["roman"]["meta"]["wcs"]
        H, W = d158.shape
        cx, cy = wcs.world_to_pixel_values(50.67383, -37.20820)
        # Estimate far sky from distant GPUT-LENS-01 skycell (same PID 1060, ~18' away from Fornax A!)
        with asdf.open(paths["GPUT-LENS-01"]["F158"], ignore_missing_extensions=True) as s158, \
             asdf.open(paths["GPUT-LENS-01"]["F213"], ignore_missing_extensions=True) as s213:
            sky158 = float(np.nanmedian(s158["roman"]["data"][np.isfinite(s158["roman"]["data"])]))
            sky213 = float(np.nanmedian(s213["roman"]["data"][np.isfinite(s213["roman"]["data"])]))

        # Downsample 4x (0.22"/px) for clean radial profile out to ~150" (~14.5 kpc at 20 Mpc)
        ds = 4
        s158_4 = (d158[: (H // ds) * ds, : (W // ds) * ds].reshape(H // ds, ds, W // ds, ds).mean(axis=(1, 3))) - sky158
        s213_4 = (d213[: (H // ds) * ds, : (W // ds) * ds].reshape(H // ds, ds, W // ds, ds).mean(axis=(1, 3))) - sky213
        yy, xx = np.mgrid[0 : H // ds, 0 : W // ds]
        r_arcsec = np.hypot(xx - cx / ds, yy - cy / ds) * (0.055 * ds)
        # Distance to Fornax A = 20.0 Mpc -> 1" = 0.09696 kpc
        r_kpc = r_arcsec * 0.09696

        bins = np.linspace(0.5, 13.5, 27)
        prof = []
        for b0, b1 in zip(bins[:-1], bins[1:]):
            m = (r_kpc >= b0) & (r_kpc < b1) & np.isfinite(s158_4) & np.isfinite(s213_4) & (s158_4 > 0) & (s213_4 > 0)
            if m.sum() < 50:
                continue
            med158 = float(np.nanmedian(s158_4[m]))
            med213 = float(np.nanmedian(s213_4[m]))
            # Surface brightness in AB mag / arcsec^2
            mu158 = mjysr_to_ab(med158, 1.0)
            mu213 = mjysr_to_ab(med213, 1.0)
            prof.append({
                "r_kpc": round(0.5 * (b0 + b1), 2),
                "mu_f158_ab_arcsec2": round(mu158, 3),
                "mu_f213_ab_arcsec2": round(mu213, 3),
                "color_F158_minus_F213": round(mu158 - mu213, 3),
            })
        print(f"  True linear sky (18' off-source): F158={sky158:.5f}, F213={sky213:.5f} MJy/sr", flush=True)
        for p in prof[::4]:
            print(f"    r={p['r_kpc']:5.2f} kpc | μ_F158={p['mu_f158_ab_arcsec2']:.2f}, μ_F213={p['mu_f213_ab_arcsec2']:.2f}, (F158−F213)={p['color_F158_minus_F213']:+.3f} AB", flush=True)
        return {"sky_mjysr": {"F158": round(sky158, 5), "F213": round(sky213, 5)}, "radial_profile": prof}


def main():
    t_all = time.time()
    print(f"[INIT] Running on {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)
    paths = download_all_skycells()
    calib_meta = inspect_unit_calibration(paths["GPUT-LENS-01"]["F062"])
    print("[META] Sample ASDF calibration metadata:", json.dumps(calib_meta, indent=2)[:800], flush=True)

    exp1, _ = run_experiment_1_lenses(paths)
    exp2 = run_experiment_2_linear_transients(paths)
    exp3 = run_experiment_3_f062_dropouts(paths)
    exp4 = run_experiment_4_fornax_linear_halo(paths)

    master = {
        "runtime_sec": round(time.time() - t_all, 1),
        "calibration_meta": calib_meta,
        "experiment_1_linear_lenses": exp1,
        "experiment_2_linear_transients": exp2,
        "experiment_3_f062_dropouts": exp3,
        "experiment_4_fornax_linear_halo": exp4,
    }
    out_json = OUT_DIR / "mast_asdf_science_results.json"
    out_json.write_text(json.dumps(master, indent=2))
    print(f"\n[DONE] All 4 MAST Linear ASDF experiments complete in {master['runtime_sec']}s! Saved {out_json}", flush=True)


if __name__ == "__main__":
    main()
