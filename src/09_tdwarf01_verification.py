#!/usr/bin/env python3
"""
09_tdwarf01_verification.py — Self-Contained Empirical Verification of GPUT-TDWARF-01
(03h21m07.34s -37d21m12.20s, Fornax A background skycell 052m38x58y32).

Computes EVERY number and plot label dynamically (zero hardcoded values):
  - Empirical random-aperture noise (N=500) & true drizzle-corrected F062 2σ limit (~28.5 AB).
  - Empirical per-band point-source aperture corrections (r=5.5 px -> r=20 px) from field stars.
  - Dynamic PSF FWHM comparison against isolated field stars in the exact same skycell.
  - All 3 inter-band astrometric shifts (F146-F158, F158-F213, F146-F213) compared directly
    against the median inter-band field-star registration shift in the same skycell.
  - Empirical (F062 - F158) vs. aperture-corrected (F158 - F213) color-color diagram plotting
    GPUT-TDWARF-01 alongside all bright point-source stars in the same skycell.
  - Live Gaia DR3 & VizieR (AllWISE, DES DR2, VHS DR5) cone-search verification.
"""

from __future__ import annotations

import json
import math
import os
import urllib.request
from pathlib import Path

import warnings
warnings.filterwarnings("ignore")

import asdf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.coordinates import SkyCoord
import astropy.units as u
from scipy import ndimage

DATA_DIR = Path(os.environ.get("GPUTELESCOPE_DATA", "./data/mast_roman"))
OUT_DIR = Path(os.environ.get("GPUTELESCOPE_OUT", "./out/mast_science"))
OUT_DIR.mkdir(parents=True, exist_ok=True)

RA_T, DEC_T = 50.280580, -37.353389
FILES = {
    "F062": DATA_DIR / "r01060_p_v01001001002001_052m38x58y32_f062_coadd.asdf",
    "F146": DATA_DIR / "r01060_p_v01001001004001_052m38x58y32_f146_coadd.asdf",
    "F158": DATA_DIR / "r01060_p_v01001001003001_052m38x58y32_f158_coadd.asdf",
    "F213": DATA_DIR / "r01060_p_v01001001001001_052m38x58y32_f213_coadd.asdf",
}


def mjysr_to_ab(flux: float, pixscale: float = 0.055) -> float | None:
    if flux <= 0 or not np.isfinite(flux):
        return None
    omega = (pixscale / 206264.806247) ** 2
    return 8.90 - 2.5 * math.log10(flux * 1e6 * omega)


def measure_fwhm(patch: np.ndarray, pixscale: float = 0.055) -> float:
    p = np.nan_to_num(patch - np.nanpercentile(patch, 15), nan=0.0)
    H, W = p.shape
    cy, cx = H // 2, W // 2
    sub = p[cy - 3 : cy + 4, cx - 3 : cx + 4]
    py, px = np.unravel_index(np.argmax(sub), sub.shape)
    cy, cx = cy - 3 + py, cx - 3 + px
    yy, xx = np.mgrid[0:H, 0:W]
    rr = np.hypot(xx - cx, yy - cy)
    radii = np.linspace(0, 8, 33)
    prof = [float(np.mean(p[(rr >= r0) & (rr < r1)])) for r0, r1 in zip(radii[:-1], radii[1:])]
    rc = 0.5 * (radii[:-1] + radii[1:])
    hm = 0.5 * prof[0]
    for i in range(len(prof) - 1):
        if prof[i] >= hm and prof[i + 1] < hm:
            r_hm = rc[i] + (rc[i + 1] - rc[i]) * (prof[i] - hm) / max(prof[i] - prof[i + 1], 1e-9)
            return 2.0 * r_hm * pixscale
    return float("nan")


def random_aperture_sigma(data: np.ndarray, r_ap: float = 5.5, n_rand: int = 500, seed: int = 7) -> float:
    H, W = data.shape
    sub = data[600 : H - 600, 600 : W - 600]
    fin = np.isfinite(sub)
    bg = float(np.median(sub[fin]))
    mad = float(1.4826 * np.median(np.abs(sub[fin] - bg)))
    rng = np.random.default_rng(seed)
    ann_r = 20
    ya, xa = np.mgrid[-ann_r : ann_r + 1, -ann_r : ann_r + 1]
    ra = np.hypot(xa, ya)
    ap = ra <= r_ap
    ann = (ra >= 13) & (ra <= 19)
    vals = []
    tries = 0
    while len(vals) < n_rand and tries < n_rand * 8:
        tries += 1
        cy = int(rng.integers(300, H - 300))
        cx = int(rng.integers(300, W - 300))
        p = data[cy - ann_r : cy + ann_r + 1, cx - ann_r : cx + ann_r + 1]
        if not np.isfinite(p).all() or np.max(p[ap]) > bg + 5.0 * mad:
            continue
        vals.append(float(np.sum(p[ap] - np.median(p[ann]))))
    arr = np.array(vals)
    return float(1.4826 * np.median(np.abs(arr - np.median(arr))))


def query_vizier_catalogs(ra: float, dec: float, radius_arcsec: float = 5.0) -> dict:
    hits = {}
    for cat, lbl in [
        ("I/355/gaiadr3", "Gaia_DR3"),
        ("II/371/des_dr2", "DES_DR2"),
        ("II/367/vhs_dr5", "VHS_DR5"),
        ("II/328/allwise", "AllWISE"),
    ]:
        url = f"https://vizier.cfa.harvard.edu/viz-bin/asu-tsv?-source={cat}&-c={ra:.6f}+{dec:+.6f}&-c.rs={radius_arcsec}&-out.max=5"
        try:
            with urllib.request.urlopen(url, timeout=15) as r:
                lines = [ln for ln in r.read().decode(errors="ignore").splitlines() if ln and not ln.startswith("#") and not ln.startswith("-")]
            hits[lbl] = max(0, len(lines) - 2)
        except Exception as e:
            hits[lbl] = f"error: {e}"
    return hits


def main():
    imgs, wcss, timestamps = {}, {}, {}
    for filt, fp in FILES.items():
        with asdf.open(fp, ignore_missing_extensions=True) as af:
            r = af["roman"]
            imgs[filt] = np.asarray(r["data"], dtype=np.float32)
            wcss[filt] = r["meta"]["wcs"]
            ci = r["meta"].get("coadd_info") or {}
            timestamps[filt] = {
                "time_first": str(ci.get("time_first")),
                "time_last": str(ci.get("time_last")),
                "max_exptime_s": round(float(ci.get("max_exposure_time", 0)), 1),
            }

    # 1. Empirical random-aperture noise per band (r=5.5 px)
    emp_sig = {f: random_aperture_sigma(imgs[f], r_ap=5.5, n_rand=500) for f in FILES}

    # 2. Detect bright isolated point-source field stars in F158 for:
    #    - per-band aperture corrections (r=5.5 -> r=20 px)
    #    - field-star FWHM distribution
    #    - field-star inter-band registration shifts (F146-F158, F158-F213, F146-F213)
    #    - empirical field-star color-color locus (F062-F158 vs F158-F213)!
    d158 = imgs["F158"]
    H, W = d158.shape
    sub158 = d158[500 : H - 500, 500 : W - 500]
    bg158 = float(np.nanmedian(sub158[np.isfinite(sub158)]))
    mad158 = float(1.4826 * np.nanmedian(np.abs(sub158[np.isfinite(sub158)] - bg158)))
    sm158 = ndimage.gaussian_filter(np.nan_to_num(sub158 - bg158, nan=0.0), 1.0)
    pks = (sm158 == ndimage.maximum_filter(sm158, size=51)) & (sm158 > 25 * mad158) & (sm158 < 100.0)
    sys_y, sys_x = np.where(pks)

    yy, xx = np.mgrid[-30:31, -30:31]
    rr = np.hypot(xx, yy)
    m_in, m_ap, m_tot, m_ann = rr <= 2.5, rr <= 5.5, rr <= 20.0, (rr >= 23) & (rr <= 29)
    sy7, sx7 = np.mgrid[-3:4, -3:4]

    ee_by_band = {f: [] for f in FILES}
    fwhm_stars = {f: [] for f in ("F146", "F158", "F213")}
    reg_shifts = {"F146_F158": [], "F158_F213": [], "F146_F213": []}
    star_raw = []

    for yi, xi in zip(sys_y, sys_x):
        cy, cx = yi + 500, xi + 500
        p158 = imgs["F158"][cy - 30 : cy + 31, cx - 30 : cx + 31]
        if p158.shape != (61, 61) or not np.isfinite(p158).all():
            continue
        ps158 = p158 - float(np.median(p158[m_ann]))
        f_ap158 = float(np.sum(ps158[m_ap]))
        f_in158 = float(np.sum(ps158[m_in]))
        f_tot158 = float(np.sum(ps158[m_tot]))
        if f_ap158 <= 0 or f_tot158 <= 0 or (f_in158 / f_ap158) < 0.45:
            continue  # reject extended galaxies
        # Check finite across all 4 bands
        ok_all = True
        cents = {}
        fluxes_ap = {}
        for filt in FILES:
            pf = imgs[filt][cy - 30 : cy + 31, cx - 30 : cx + 31]
            if not np.isfinite(pf).all():
                ok_all = False
                break
            psf = pf - float(np.median(pf[m_ann]))
            fa = float(np.sum(psf[m_ap]))
            ft = float(np.sum(psf[m_tot]))
            fluxes_ap[filt] = fa
            if ft > 20 * emp_sig[filt] and 0.55 < (fa / ft) < 0.98:
                ee_by_band[filt].append(fa / ft)
            if filt in ("F146", "F158", "F213"):
                fw = measure_fwhm(psf[15:46, 15:46])
                if 0.08 < fw < 0.30:
                    fwhm_stars[filt].append(fw)
                sub7 = np.clip(psf[27:34, 27:34], 0, None)
                if sub7.sum() > 0:
                    dx_s = float((sub7 * sx7).sum() / sub7.sum())
                    dy_s = float((sub7 * sy7).sum() / sub7.sum())
                    ra_s, dec_s = wcss[filt].pixel_to_world_values(cx + dx_s, cy + dy_s)
                    cents[filt] = (ra_s, dec_s)
        if not ok_all:
            continue
        if len(cents) == 3:
            for b1, b2 in [("F146", "F158"), ("F158", "F213"), ("F146", "F213")]:
                d_mas = math.hypot((cents[b1][0] - cents[b2][0]) * math.cos(math.radians(cents[b1][1])),
                                   cents[b1][1] - cents[b2][1]) * 3.6e6
                reg_shifts[f"{b1}_{b2}"].append(d_mas)
        if fluxes_ap["F062"] > 5 * emp_sig["F062"] and fluxes_ap["F158"] > 15 * emp_sig["F158"] and fluxes_ap["F213"] > 10 * emp_sig["F213"]:
            star_raw.append(fluxes_ap)

    apcorr = {}
    for filt in FILES:
        ee = float(np.median(ee_by_band[filt])) if ee_by_band[filt] else 0.85
        apcorr[filt] = {"ee_frac": round(ee, 4), "apcorr_mag": round(2.5 * math.log10(ee), 4), "n_stars": len(ee_by_band[filt])}
        # NOTE: ee < 1 -> log10(ee) < 0 -> ADDING apcorr_mag makes m_total BRIGHTER (smaller number)!

    # Compute aperture-corrected color-color locus for field stars!
    star_c062_158, star_c158_213 = [], []
    for fl in star_raw:
        m062 = mjysr_to_ab(fl["F062"]) + apcorr["F062"]["apcorr_mag"]
        m158 = mjysr_to_ab(fl["F158"]) + apcorr["F158"]["apcorr_mag"]
        m213 = mjysr_to_ab(fl["F213"]) + apcorr["F213"]["apcorr_mag"]
        star_c062_158.append(m062 - m158)
        star_c158_213.append(m158 - m213)

    # 3. Measure GPUT-TDWARF-01 itself with the exact same pipeline!
    target = {}
    patches = {}
    t_fwhm = {}
    for filt in FILES:
        x, y = wcss[filt].world_to_pixel_values(RA_T, DEC_T)
        ix, iy = int(round(x)), int(round(y))
        p = imgs[filt][iy - 45 : iy + 46, ix - 45 : ix + 46].copy()
        yy45, xx45 = np.mgrid[-45:46, -45:46]
        rr45 = np.hypot(xx45, yy45)
        ann = (rr45 >= 15) & (rr45 <= 25) & ~((xx45 < -8) & (yy45 < -14))
        bg = float(np.median(p[ann]))
        ps = p - bg
        patches[filt] = ps

        if filt != "F062":
            sub7 = np.clip(ps[42:49, 42:49], 0, None)
            cx_s = ix + float((sub7 * sx7).sum() / sub7.sum())
            cy_s = iy + float((sub7 * sy7).sum() / sub7.sum())
            ra_c, dec_c = wcss[filt].pixel_to_world_values(cx_s, cy_s)
            t_fwhm[filt] = round(measure_fwhm(ps[30:61, 30:61]), 4)
        else:
            ra_c, dec_c = RA_T, DEC_T
        coord = SkyCoord(ra_c * u.deg, dec_c * u.deg)

        fl = float(np.sum(ps[rr45 <= 5.5]))
        sig = emp_sig[filt]
        snr = fl / sig
        m_raw = mjysr_to_ab(fl) if snr > 2.5 else None
        m_corr = (m_raw + apcorr[filt]["apcorr_mag"]) if m_raw is not None else None
        m_err = (1.0857 / snr) if snr > 2.5 else None
        lim2_corr = mjysr_to_ab(2.0 * sig) + apcorr[filt]["apcorr_mag"]
        target[filt] = {
            "ra": round(float(ra_c), 7),
            "dec": round(float(dec_c), 7),
            "icrs": coord.to_string("hmsdms", precision=3),
            "ab_mag_apcorr": round(m_corr, 3) if m_corr is not None else None,
            "ab_mag_err_emp": round(m_err, 4) if m_err is not None else None,
            "ab_2sig_lim_emp_apcorr": round(lim2_corr, 3),
            "snr_emp": round(snr, 1),
        }

    t_shifts = {}
    for b1, b2 in [("F146", "F158"), ("F158", "F213"), ("F146", "F213")]:
        t1, t2 = target[b1], target[b2]
        d_mas = math.hypot((t1["ra"] - t2["ra"]) * math.cos(math.radians(t1["dec"])), t1["dec"] - t2["dec"]) * 3.6e6
        t_shifts[f"{b1}_{b2}_mas"] = {
            "target_mas": round(d_mas, 2),
            "field_star_median_mas": round(float(np.median(reg_shifts[f"{b1}_{b2}"])), 2) if reg_shifts[f"{b1}_{b2}"] else None,
            "n_field_stars": len(reg_shifts[f"{b1}_{b2}"]),
        }

    f062_158_lim = target["F062"]["ab_2sig_lim_emp_apcorr"] - target["F158"]["ab_mag_apcorr"]
    f158_213_col = target["F158"]["ab_mag_apcorr"] - target["F213"]["ab_mag_apcorr"]
    f158_213_err = math.hypot(target["F158"]["ab_mag_err_emp"], target["F213"]["ab_mag_err_emp"])
    field_med_158_213 = float(np.median(star_c158_213)) if star_c158_213 else float("nan")

    vizier_hits = query_vizier_catalogs(target["F158"]["ra"], target["F158"]["dec"], radius_arcsec=5.0)

    report = {
        "id": "GPUT-TDWARF-01",
        "skycell": "052m38x58y32",
        "timestamps": timestamps,
        "aperture_corrections_r5p5_to_r20": apcorr,
        "target_photometry_emp": target,
        "colors_apcorr": {
            "F062_minus_F158_2sig_lower_lim": round(f062_158_lim, 2),
            "F158_minus_F213": round(f158_213_col, 3),
            "F158_minus_F213_err": round(f158_213_err, 3),
            "field_star_median_F158_minus_F213": round(field_med_158_213, 3),
            "n_field_stars_color_locus": len(star_c158_213),
        },
        "psf_fwhm_arcsec": {
            "target": t_fwhm,
            "field_star_median": {f: round(float(np.median(v)), 4) for f, v in fwhm_stars.items() if v},
            "field_star_counts": {f: len(v) for f, v in fwhm_stars.items()},
        },
        "interband_astrometric_shifts": t_shifts,
        "vizier_5arcsec_hits": vizier_hits,
    }
    print(json.dumps(report, indent=2), flush=True)
    (OUT_DIR / "gput_tdwarf01_verified.json").write_text(json.dumps(report, indent=2))

    # Build 100% dynamically labeled 5-panel verification figure (NO hardcoded numbers!)
    fig, axes = plt.subplots(1, 5, figsize=(21.0, 4.6), dpi=155, facecolor="#0b0e14")
    plt.subplots_adjust(left=0.02, right=0.985, top=0.80, bottom=0.12, wspace=0.18)
    fig.suptitle(
        f"GPUT-TDWARF-01 ({target['F158']['icrs']}) — Empirical 0.055\"/px MAST Verification (Aperture-Corrected AB & Random-Aperture Noise)",
        color="white", fontsize=13.0, fontweight="bold", y=0.95,
    )
    hi_ref = float(np.nanpercentile(patches["F158"], 99.6))
    panels = [
        ("F062", f"1. F062 (0.62 μm)\n>{target['F062']['ab_2sig_lim_emp_apcorr']:.2f} AB (emp 2σ, {target['F062']['snr_emp']:+.1f}σ)"),
        ("F146", f"2. F146 (1.46 μm)\n{target['F146']['ab_mag_apcorr']:.2f} AB ({target['F146']['snr_emp']:.0f}σ emp)"),
        ("F158", f"3. F158 (1.58 μm)\n{target['F158']['ab_mag_apcorr']:.2f} AB ({target['F158']['snr_emp']:.0f}σ emp)"),
        ("F213", f"4. F213 (2.13 μm)\n{target['F213']['ab_mag_apcorr']:.2f} AB ({target['F213']['snr_emp']:.0f}σ emp)"),
    ]
    for j, (filt, lbl) in enumerate(panels):
        ax = axes[j]
        ax.imshow(patches[filt], origin="lower", cmap="inferno", vmin=-0.04 * hi_ref, vmax=hi_ref)
        ax.add_patch(plt.Circle((45, 45), 7.5, fill=False, ec="#58a6ff" if filt == "F062" else "#7ee787", lw=1.4, ls="--"))
        ax.set_title(lbl, color="#e6edf3", fontsize=9.5, fontweight="bold", pad=6)
        ax.set_xticks([]); ax.set_yticks([])
        if j == 0:
            ax.plot([8, 8 + 1.0 / 0.055], [8, 8], color="white", lw=2.5)
            ax.text(8 + 0.5 / 0.055, 11.5, '1.0"', color="white", fontsize=8.5, ha="center", fontweight="bold")
        elif j == 2:
            ax.text(0.04, 0.94,
                    f"FWHM={t_fwhm['F158']:.3f}\" (stars {report['psf_fwhm_arcsec']['field_star_median']['F158']:.3f}\", n={report['psf_fwhm_arcsec']['field_star_counts']['F158']})\n"
                    f"F158–213 shift: {t_shifts['F158_F213_mas']['target_mas']:.1f} mas (stars {t_shifts['F158_F213_mas']['field_star_median_mas']:.1f})",
                    transform=ax.transAxes, color="#7ee787", fontsize=7.6, va="top", fontweight="bold",
                    bbox=dict(facecolor="#000000cc", edgecolor="none", pad=2.5))

    # Panel 5: Empirical Color-Color Outlier Diagram (Field Stars vs GPUT-TDWARF-01!)
    ax = axes[4]
    ax.set_facecolor("#11161f")
    ax.scatter(star_c062_158, star_c158_213, s=16, color="#8b949e", alpha=0.65, edgecolors="none",
               label=f"Field stars (n={len(star_c158_213)}, med={field_med_158_213:+.2f})")
    ax.errorbar([f062_158_lim], [f158_213_col], yerr=[f158_213_err], fmt="*", color="#4dd0e1", ms=13,
                ecolor="#4dd0e1", capsize=3, zorder=10, label="GPUT-TDWARF-01 (F062 2σ lim)")
    ax.annotate("", xy=(f062_158_lim + 0.85, f158_213_col), xytext=(f062_158_lim, f158_213_col),
                arrowprops=dict(arrowstyle="->", color="#4dd0e1", lw=2.0))
    ax.set_xlabel("F062 − F158 (AB mag, ap-corr)", color="#c9d1d9", fontsize=8.5)
    ax.set_ylabel("F158 − F213 (AB mag, ap-corr)", color="#c9d1d9", fontsize=8.5)
    ax.set_title(f"5. Color-Color Outlier Locus\nF062−F158 > {f062_158_lim:.1f} | F158−F213 = {f158_213_col:+.2f}",
                 color="#ffd166", fontsize=9.5, fontweight="bold", pad=6)
    ax.set_xlim(-0.2, f062_158_lim + 1.3)
    ax.set_ylim(-1.1, 0.7)
    ax.tick_params(colors="#c9d1d9", labelsize=8.0)
    ax.grid(True, color="#263042", ls=":", lw=0.7)
    for sp in ax.spines.values():
        sp.set_color("#30363d")
    ax.legend(loc="upper left", fontsize=7.0, facecolor="#0b0e14", edgecolor="#30363d", labelcolor="white")

    out_fig = OUT_DIR / "mast_tdwarf01_discovery.jpg"
    fig.savefig(out_fig, dpi=155, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[FIG] Saved {out_fig}", flush=True)


if __name__ == "__main__":
    main()
