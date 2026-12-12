# 🔭 gputelescope

**We pointed a cheap cloud GPU at NASA's first Roman Space Telescope images and MAST science files. Most of our initial "discoveries" turned out to be wrong — here is how we caught them, and the two candidates that actually survived.**

## ⚡ TL;DR
- **What we did:** On December 7–8, 2026, NASA and STScI released the first images and Level-3 calibrated science coadds (`_coadd.asdf`, `0.055″/px` drizzled linear `MJy/sr`) from the **Nancy Grace Roman Space Telescope**. Using a single NVIDIA L4 GPU on Google Colab (a few dollars of compute), we built custom PyTorch filters — star-strippers, polar arc-hunters, differentiable gravity ray-tracers, and optical-dropout scanners — to explore billions of pixels.
- **What broke under scrutiny:** Almost everything we first got excited about failed closer inspection: `0/12` downsampled lens candidates were real; our second-best native lens (`GPUT-LENS-02`) failed a knot-by-knot color check; our ring lens (`GPUT-LENS-03`) resolved into a barred spiral at `0.055″/px`; our headline Orion "protoplanetary disk" turned out to be a background spiral galaxy; and naive `√(Σerr²)` noise ignored correlated drizzle pixels.
- **What survived:** Two genuinely interesting candidates on real `0.055″/px` STScI MAST linear science files — **`GPUT-LENS-01`** (an uncatalogued tangential blue arc with a color-matched opposite counter-knot) and **`GPUT-TDWARF-01`** (a stationary, point-like optical-dropout outlier sitting far off the field-star color-color locus) — plus ~40 optically-dark ultra-red galaxies and a plausible GLADE2 galaxy-catalog error behind the LMC.

## 🔎 Summary of Candidates & Findings
*(All candidates are photometric and unconfirmed until follow-up spectroscopy — click any row to jump to the evidence, caveats, and figures.)*

| Item | Current Status | Sky Coordinates (ICRS) | Key Evidence & Honest Caveat | Jump To |
|---|---|---|---|---|
| **`GPUT-LENS-01`** | **Promising candidate** *(zero NED entry)* | `03h24m01.05s -37d13m54.09s` *(Fornax A bg)* | Tangential arc (`r=2.52″`, `2.4°` off tangent, `F062−F158 = +0.65 ± 0.04`) and opposite counter-knot (`186.9°`, `+0.43 ± 0.21`) match within `1σ`, both `>1.3 mag` bluer than the red elliptical (`+1.98`). Calibrated SIE drops null `χ²_ν` `2.77 → 0.83` (`R²_w = 69.5%`). *Caveat: arc is nearly straight, so an edge-on blue galaxy remains possible.* | [Lens Audit →](#mast-lenses) |
| **`GPUT-TDWARF-01`** | **Promising candidate** *(point-like outlier)* | `03h21m07.34s -37d21m12.20s` *(Fornax A bg)* | Unresolved PSF (`0.149″` vs. field stars `0.141″`), stationary over 10h (`6.7–17.7 mas`, matching 132-star WCS shifts), invisible in `7,210s` `F062` (`>28.01 AB` emp 2σ), `F158 = 22.58`, `F213 = 22.95` → sits isolated from all 114 field stars at `F062−F158 > 5.43` with blue `F158−F213 = −0.37 ± 0.03`. *Needs Y/J band or spectrum.* | [T-Dwarf →](#tdwarf-01) |
| **`F062`-Dropouts** | **41 extended + 10 compact** | `84 arcmin²` *(Abell 3128 & Fornax A)* | Optically-dark ultra-red galaxies (`F062 > 28.2–28.9 AB` emp 2σ, `F062−F213 > 3.5–6.1 mag`, likely dusty/old `z ~ 1.5–5`). Half of the 10 compact sources cluster in Fornax A's outskirts (`052m38x58y32`), likely Fornax A AGB stars at ~20 Mpc. | [Dropouts →](#f062-dropouts) |
| **Through-LMC Galaxies & GLADE2 Note** | **6 untyped IR galaxies + plausible catalog fix** | LMC bar (`0.22″/px` press mosaic) | GPU star-stripping resolves 6 IR sources (already in 2MASS/WISE/Spitzer, untyped in NED) into background galaxies, and shows `SUMSS J051918-694717` (`Flag1=G` in GLADE2) looks like a young blue LMC star cluster + Hα nebula. | [LMC →](#through-lmc) |
| **Falsification Lab** | **10 documented retractions & bugs** | Downsampling, drizzle noise, `LENS-02/03`, Orion `#4`, Fornax A | Where our own checks (and an independent model audit that re-measured 10 MAST coadds) caught illusions, code bugs, and failed controls. | [Falsification Lab →](#falsification-lab) |

---

### 💡 In Plain English: What Is This Project?
- **Why Roman images are fun for GPUs:** The Nancy Grace Roman Space Telescope shoots with Hubble-class sharpness across **100× Hubble's field of view**. Press mosaics reach **3.2 billion pixels** (`55,320 × 57,844`), and STScI's drizzled Level-3 science tiles (`_coadd.asdf`) run at **`0.055″/px`** — way too big to scan by eye, and ideal for small PyTorch GPU filters that surface the weirdest 0.01% of spots.
- **How we stay honest:** We are hobbyists, not professional astrophysicists. Every time a filter surfaces something exciting, we try to break it — zooming to raw linear pixels, checking neighboring field stars, measuring empirical blank-sky noise, and logging every failure publicly when a "discovery" falls apart.

---

<a id="mast-lenses"></a>
## 1. Gravitational Lens Audit on `0.055″/px` MAST Linear Data

On **December 8, 2026**, STScI opened Roman's Level-3 calibrated science coadds (`_coadd.asdf`, PIDs `1060` Fornax A and `1061` Abell 3128) on MAST: `5,000 × 5,000` `float32` linear `MJy/sr` brightness maps across 4–5 filters (`F062`, `F106`, `F146`, `F158`, `F213`), with mission `gwcs` coordinates and `0.055″/px` drizzled pixels (2× sharper linearly than the `0.11″/px` press mosaics).

We tested our top Level-1 JPEG lens candidates directly on these linear science files (`src/08_mast_asdf_science_validation.py`), using **empirical drizzle-noise calibration**:
- Because drizzled pixels are correlated (`ρ ≈ 0.6`), blank-sky scatter is only `0.49–0.97×` the pipeline `err` array, while circular `r = 5.5 px` aperture noise is **`1.2–2.1×` larger** than naive `√(Σerr²)`.
- We rescaled pixel errors by empirical `k_pix = MAD_sky / median(err)` so blank sky gives `χ²_ν = 1.00`, measured aperture uncertainties from `N = 500` random empty sky apertures, and applied per-band field-star aperture corrections (`r = 5.5 → 20 px`).

![0.055"/px MAST Linear Lens Audit: GPUT-LENS-01 vs GPUT-LENS-02](assets/mast_asdf_lens_validation.jpg)

> **What does this actually mean?** When a heavy foreground galaxy bends light from a single background galaxy behind it, gravity can split that distant galaxy into a stretched curved arc on one side plus a smaller **counter-image** on the opposite side — and because both come from the *exact same* background galaxy, they should have the **same color**. If the blue blobs around a galaxy have different colors, they are almost certainly unrelated galaxies happening to sit nearby.

- **`GPUT-LENS-01` (`03h24m01.05s -37d13m54.09s`, Fornax A bg — no NED entry) — Promising Candidate:**
  - **Best evidence (matched opposite counter-knot):** The primary blue arc sits at `r = 2.52″` within **`2.4°` of purely tangential** with calibrated `(F062 − F158) = +0.65 ± 0.04` (`44.9σ` emp). Almost dead opposite (`186.9°`, `r = 1.84″`) sits a fainter counter-knot with **`(F062 − F158) = +0.43 ± 0.21`** (`7.9σ` emp) — matching the primary arc within **`1.0σ`**, while the foreground elliptical core is **`+1.98 AB`** (`>1.3 mag` redder).
  - **Calibrated SIE+Shear fit (`1.1″–3.2″` annulus):** Cuts the no-lens null `χ²_ν` from **`2.77` down to `0.83`** (`R²_w = 69.5%`, `θ_E = 1.60″`, `q = 0.83`, `γ = 0.02`, annulus magnification `μ_ann = 3.2×`) and reproduces both the arc and counter-knot simultaneously.
  - **Live caveat:** The primary arc is nearly straight rather than strongly curved, so an edge-on blue background galaxy plus a faint unrelated companion remains a plausible alternative until confirmed spectroscopically.
- **`GPUT-LENS-02` (`03h30m25.56s -52d44m02.76s`, Abell 3128) — Retracted:**
  - Our first linear pass accidentally clipped the knots with a `2.6″` annulus. Measuring all three knots directly at `r = 2.90″–3.15″` gives **inconsistent colors**: **`+0.32 ± 0.01`**, **`−0.33 ± 0.07`**, and **`−1.10 ± 0.28`** — pointing to unrelated galaxies, not multiple images of one lensed source.
- **`GPUT-LENS-03` (`03h21m13.61s -37d24m31.72s`, Fornax A bg) — Reclassified:**
  - Looked like a tight `~300°` ring at `0.11″/px`, but at `0.055″/px` clearly resolves two symmetric blue spiral arms winding out of a golden barred core — a compact barred outer-ring spiral galaxy `(R)SB`, not an Einstein ring.
- **NASA Control Lens (`CTRL-NASA-A3128`) — Level-2 Benchmark Failed (Disclosed):**
  - While NASA's official Abell 3128 lens calibrated our Level-1 `0.11″/px` JPEG search, our simple single-Sérsic linear subtraction failed on this bright cluster galaxy near the skycell edge (`χ²_ν = 20.6`, `R²_w = −15.1%`, corrupted arc photometry), so we do not use it as a Level-2 photometric benchmark.

---

<a id="tdwarf-01"></a>
## 2. `GPUT-TDWARF-01` — Point-Like Optical-Dropout Outlier

Scanning `84 arcmin²` of `0.055″/px` MAST linear coadds for objects undetected in ~2 hours of optical `F062` (`0.62 μm`) yet bright in near-infrared (`F146`, `F158`, `F213`) surfaced an unusual unresolved point source at **`03h21m07.338s -37d21m12.201s`** (Fornax A background, skycell `052m38x58y32`, `src/09_tdwarf01_verification.py`):

![GPUT-TDWARF-01 Empirical 0.055"/px MAST Verification](assets/mast_tdwarf01_discovery.jpg)

> **What does this actually mean?** Ordinary stars in this field form a tight diagonal band in the color-color chart on the right: stars that are redder between visible and near-IR (`F062 − F158`, horizontal axis) also get redder between `1.58 μm` and `2.13 μm` (`F158 − F213`, vertical axis). `GPUT-TDWARF-01` breaks that trend completely — it is invisible in deep visible light (`F062 − F158 > 5.43`), yet stays *blue* between `1.58` and `2.13 μm` (`−0.37`), the region occupied by cool **T-dwarf brown dwarfs** whose atmospheric methane (`CH₄`) suppresses `2.13 μm` light.

**Empirical verification (`catalogs/gput_tdwarf01_verified.json`, zero hardcoded plot values):**
- **Aperture-corrected AB photometry (random-aperture noise + `r=5.5→20 px` field-star ap-corr):**
  - `F062` (`0.62 μm`, `7,210s`): **Undetected (`−0.2σ`, empirical 2σ limit `>28.01 AB`)**
  - `F146` (`1.46 μm`, `3,605s`): **`22.61 ± 0.01 AB` (`208σ` emp)**
  - `F158` (`1.58 μm`, `3,605s`): **`22.58 ± 0.01 AB` (`138σ` emp)**
  - `F213` (`2.13 μm`, `4,080s`): **`22.95 ± 0.03 AB` (`42σ` emp)**
  - **Key colors:** **`F062 − F158 > +5.43 AB`** (2σ emp) combined with **`F158 − F213 = −0.367 ± 0.027 AB`** (note: blue field stars already have negative AB `F158 − F213`; the anomaly is the *combination* of the extreme optical break with a blue IR color, far off the 114-star locus in Panel 5).
- **Point-like & stationary over 10 hours:** `F158 FWHM = 0.149″` (field-star median `0.141″`). Observed across `F213` (15:35–17:46 UTC) → `F062` (17:48–21:39 UTC, right in the middle) → `F158` (21:40–23:38 UTC) → `F146` (23:39–01:36 UTC) on Nov 10–11, 2026. All three inter-band centroid shifts (**`6.7`**, **`11.5`**, and **`17.7 mas`**) match the 132-star WCS registration medians (**`9.2`**, **`10.1`**, and **`14.9 mas`**), ruling out asteroids, flares, cosmic rays, and detector persistence.
- **Catalogs & caveats:** Zero matches within `5″` in Gaia DR3, DES DR2, VHS DR5, or AllWISE — though at `H ≈ 22.6 AB` it is fainter than Gaia, VHS, and AllWISE depth anyway. Depending on exact spectral type (early-to-mid vs. late T-dwarf), its brightness corresponds to roughly ~100–250 pc (thin or thick disk at `b ≈ −57°`). A Y- or J-band measurement (e.g., `F106`/`F129`) or spectrum is needed to confirm whether it is a T-dwarf and rule out rarer compact extragalactic interlopers. *(A red `F158 ≈ 21.1` neighbor sits `1.74″` SW.)*

---

<a id="f062-dropouts"></a>
## 3. Optically-Dark `F062`-Dropout Census (`84 arcmin²`)

Using the same empirical random-aperture noise across all four MAST skycells (`F158 > 12σ_emp`, `F213 > 12σ_emp`, `F146 > 6σ_emp`, `F062 < 2σ_emp`, `F062 − F213 > 3.5 mag`), `src/08_mast_asdf_science_validation.py` cataloged **`41` extended optically-dark ultra-red galaxies** plus **`10` compact sources** ([`catalogs/mast_f062_dropouts.csv`](catalogs/mast_f062_dropouts.csv)):

![Extended Optically-Dark Ultra-Red Galaxies on MAST Roman Coadds](assets/mast_f062_dropouts_ultradeep.jpg)

- **Why we split extended vs. compact:** Half of the 10 compact dropouts sit in a single skycell (`052m38x58y32`, in Fornax A's outer halo), where faint compact `F158 = 24–26` sources are 3–10× denser than in the other skycells — making those compact red sources likely **luminous AGB stars belonging to Fornax A** (~20 Mpc away) rather than distant galaxies.
- **The extended red galaxies:** Visually clean optically-dark galaxies (`F062 > 28.2–28.9 AB` emp 2σ, `F062 − F213 > 3.5–6.1 mag`) consistent with dusty star-forming or evolved galaxies anywhere from `z ~ 1.5` to `z ~ 5` (four-band photometry without intermediate Y/J bands cannot separate `z ~ 2` dusty galaxies from `z > 4` Lyman-break galaxies). *(Visual-inspection note: row 1 `GPUT-DRG-01` in the automated plot above is a faint bright-star wing artifact; rows 2–8 are clean extended galaxies up to `106σ` in `F213`.)*

---

## 4. Gigapixel Press-Mosaic Explorations (`0.11″–0.22″/px`)

Before pulling MAST `.asdf` coadds, we plate-solved NASA's gigapixel press mosaics against ESA **Gaia DR3** (`src/01_gaia_astrometry.py`; median star residuals `0.31″` Abell 3128, `0.45″` Fornax A, `0.65″` LMC, `1.78″` Galactic Center; RMS `0.87″–2.44″`, later verified within `0.72″–0.97″` of official Roman `gwcs`) and ran targeted GPU filters:

<a id="through-lmc"></a>
### Through-LMC Background Galaxies & a Plausible GLADE2 Misclassification
Running a GPU morphological star-stripper across NASA's `26,103 × 15,586` (`0.220″/px`) LMC mosaic erased millions of pinpoint foreground stars to reveal background galaxies shining through the LMC bar ([`catalogs/through_lmc_galaxies.csv`](catalogs/through_lmc_galaxies.csv)):

![High-Res 0.22"/px Verification of Through-LMC Leads](assets/lmc_lead1c_misclassification_proof.jpg)

- **Plausible catalog error (`SUMSS J051918-694717 / IRAS 05197-6950`, bottom-left):** Listed as a galaxy (`Flag1 = G`) in GLADE2, but unlike the three golden-red background galaxies (`(R−B)/(R+B) = +0.15 to +0.18`), at `0.22″/px` it appears neutral/violet (`−0.003`) and visually resolves into a **young blue LMC star cluster inside an Hα nebula** (caveat: based on press JPEG morphology; needs checking against dedicated LMC H II catalogs and linear MAST data).
- **Untyped IR galaxies & likely galaxy pair:** Six background galaxies already carrying 2MASS/WISE/Spitzer IDs (but not yet typed as galaxies in NED) resolve clearly as spirals/ellipticals through the LMC bar, alongside `ESO 056-G?104` and `LEDA 3696977` (a likely background galaxy pair at `z ≈ 0.0190`, `Δv = 22 km/s`).

<a id="orion-proplyds"></a>
### `3.2-Gigapixel` Orion (`45 AU/px`): Jets, Silhouettes, and a Retracted "Disk"
In NASA's `55,320 × 57,844` Orion mosaic (`~45 AU/px` at Orion's distance), we tested a Trapezium-pointing vector-alignment filter for protoplanetary disks ("proplyds") plus a shocked-H₂ (`F213`) jet filter (`src/04_orion_proplyds_and_lmc.py`):

| Alignment-Filtered Crops (`assets/orion_native_proplyds.jpg`) | Shocked-H₂ Jet Crops (`assets/orion_native_hh_jets.jpg`) |
|---|---|
| ![Orion Native Crops](assets/orion_native_proplyds.jpg) | ![Orion Native HH Jets](assets/orion_native_hh_jets.jpg) |

- **Honest correction on left `#4` (`align = 0.993`):** We initially celebrated `#4` as an edge-on pink protoplanetary disk. On review, at `45 AU/px` it would span `~12,000 AU` (real Orion proplyds are `100–1,000 AU`), shows a galactic bulge and tapering disk, and `align ≥ 0.993` occurs by chance `7.5%` of the time — it is **almost certainly a background edge-on spiral galaxy** shining through Orion's dust (like `#2`, `#3`, `#6`, and `#8`).
- **What is real here:** Right `#1` is a crisp two-color shocked H₂ + Hα Herbig-Haro bow-shock jet, and the small dark silhouette in left `#10` is a plausible (likely already HST-catalogued) proplyd.

*(We also inspected a DINOv2-flagged violet bubble in the Galactic Center mosaic, `RCW 142 / Sh 2-21`, [`assets/gc_rcw142_gaia_finder.jpg`](assets/gc_rcw142_gaia_finder.jpg). Gaia DR3 stars along that sightline have a median parallax distance of `1.87 kpc`, though parallax-selected stars preferentially sample nearer foreground populations and cannot by themselves settle the `2` vs. `8 kpc` literature debate.)*

---

<a id="falsification-lab"></a>
## 5. The Falsification Lab (Everything We Broke & Fixed)

Honestly, **this is the most useful part of the repo** for anyone applying ML/GPU pipelines to astronomy imagery. Full 10-entry record: [`catalogs/falsification_ledger.json`](catalogs/falsification_ledger.json).

### 1. How `4×` Downsampling Fooled `DINOv2`, PyTorch Ray-Tracing, and `Gemma-4` (`0/12` Real Lenses)
Our first lens hunt ran on `4×`-downsampled mosaics (`0.435″/px`) and produced a dozen textbook-looking lens candidates (`R² = 51–84%` in SIE fitting). Zooming 16× in area to NASA's native `0.11″/px` masters debunked **every single one (`0/12`)** into overlapping spiral+edge-on galaxy pairs and face-on spirals:

![Downsampling Illusion Debunked at 0.11"/px](assets/downsampling_illusion_011_debunk.jpg)

### 2. How a `+0.071` Red Sky Pedestal Created a Fake Halo U-Turn in Fornax A
Our polar-unwrapped merger-shell analysis of Fornax A (`NGC 1316`) initially showed a striking symmetric U-shaped color inversion at `40.5 kpc` on both opposite sides. Measuring `181,200` empty far-sky pixels (`r > 95 kpc`) revealed a `+0.071` red pedestal in the press JPEG's "black" background — subtracting it erased the U-turn completely (`+0.003 E / +0.012 W`), leaving a monotonic negative halo gradient out to `~62 kpc`:

![Fornax A Far-Sky Pedestal Falsification](assets/fornax_sky_pedestal_falsification.jpg)

### 3. Six More Bugs & Retractions Caught During Level-2 Audit
- **Correlated drizzle noise (`χ²_ν` & `σ`):** Drizzled Roman pixels correlate with neighbors (`ρ ≈ 0.6`), making raw blank-sky `χ²_ν ≈ 0.25` instead of `1.0` and causing naive `√(Σerr²)` to underestimate aperture noise by `1.2–2.1×`. Fixed in `src/08` and `src/09` via empirical `k_pix` rescaling and `N=500` random empty-aperture noise.
- **Vega-vs-AB & PSF aperture-correction bias on `GPUT-TDWARF-01`:** Our first draft called `F158 − F213 = −0.48 AB` a "36% CH₄ dip" without noting that AB offsets already make ordinary stars negative here and without correcting for wider `F213` PSF wings (`~0.11 mag` bias; corrected color is `−0.37 ± 0.03 AB`).
- **`GPUT-LENS-02` retracted:** Initial `2.6″` annulus missed the knots (`2.90″–3.15″`), which turned out to have three different colors (`+0.32`, `−0.33`, `−1.10`).
- **`GPUT-LENS-03` reclassified:** Resolved into a barred outer-ring spiral at `0.055″/px`.
- **NASA control Level-2 fit failed (`χ²_ν = 20.6, R²_w = −15%`):** Single-Sérsic subtraction broke on this complex bright cluster galaxy near a skycell border.
- **Roman-vs-DES linear supernova search (`0` verified SNe across `84 arcmin²`):** Every `>10σ` peak in linear `Roman F062 − DES r` (using pixel-ratio median flux matching) resolved visually into Roman's 6-ray diffraction spikes (absent in DES's 4-ray PSF) or a saturated `14.3`-mag star. Reliable SN completeness requires spike masking + fake-source injection/recovery.

---

## 📂 Repository Layout & Reproduction

```text
gputelescope/
├── README.md                              # You are here
├── assets/                                # Web-optimized figures (<700 KB each)
├── catalogs/                              # Verbatim script outputs & synced CSV/JSON tables
│   ├── mast_asdf_science_results.json     # Verbatim output of src/08 (empirical noise, LENS-01/02, dropouts)
│   ├── gput_tdwarf01_verified.json        # Verbatim output of src/09 (ap-corr AB, 114-star locus, 132-star shifts)
│   ├── mast_f062_dropouts.csv             # 41 extended + 10 compact empirical F062-dropouts
│   ├── native_lens_candidates.{csv,json}  # Synced Level-1 & Level-2 lens candidate table
│   ├── through_lmc_galaxies.{csv,json}    # Through-LMC galaxy catalog + GLADE2 note
│   ├── wcs_gaia_solutions.json            # Gaia DR3 plate-solving coefficients
│   └── falsification_ledger.json          # Complete 10-entry falsification & bug ledger
├── src/                                   # Portable Python / PyTorch / ASDF scripts (no hardcoded paths)
│   ├── 01_gaia_astrometry.py              # Gaia DR3 blind star-triangle plate solving
│   ├── 02_native_lens_hunt.py             # Native 0.11"/px polar-unwrapped thin-arc lens hunter
│   ├── 03_native_sie_and_lmc_census.py    # Level-1 SIE ray-tracing + LMC star-stripping
│   ├── 04_orion_proplyds_and_lmc.py       # 3.2-GP Orion alignment/jet crops + Hi-Res LMC
│   ├── 05_calibrated_v2_hunts.py          # Level-1 Roman-vs-DES JPEG diff + Fornax UDG test
│   ├── 06_fornax_falsification_and_ned.py # Sky-pedestal falsification & NED/VizieR cross-matching
│   ├── 07_vlm_referee_gemma4.py           # Blind Gemma-4-26B-A4B-it referee via CUDA llama-server
│   ├── 08_mast_asdf_science_validation.py # Empirical 0.055"/px STScI MAST _coadd.asdf pipeline
│   └── 09_tdwarf01_verification.py        # Self-contained empirical verification of GPUT-TDWARF-01
├── pyproject.toml                         # Dependencies (includes lz4, asdf, gwcs, torch, astropy)
└── LICENSE                                # MIT
```

```bash
# Install dependencies (includes lz4 for compressed MAST .asdf files)
git clone https://github.com/aistripes/gputelescope.git
cd gputelescope
uv sync

# Run the empirically calibrated STScI MAST 0.055"/px linear science pipeline (~5 min on L4 GPU)
# Optional: set GPUTELESCOPE_DATA and GPUTELESCOPE_OUT to customize cache/output dirs
uv run python src/08_mast_asdf_science_validation.py
uv run python src/09_tdwarf01_verification.py
```

---

## 🙏 Credits & Data Sources
- **Imagery & Science Data:** NASA, STScI, Caltech/IPAC — **Nancy Grace Roman Space Telescope First Images** (Dec 7, 2026) and **MAST Level-3 WFI `_coadd.asdf` science coadds** (Dec 8, 2026, PIDs `1060` & `1061`).
- **Astrometry & Catalogs:** ESA **Gaia DR3**, **NASA/IPAC Extragalactic Database (NED)**, **VizieR (CDS/CfA)**, and **DESI Legacy Imaging Surveys DR10**.
- **Open Models Used:** Meta `facebook/dinov2-large`, Google `google/gemma-4-26B-A4B-it`, Thinking Machines `Inkling-2-Mini`, Alibaba `Qwen3.8-27B`, Ai2 `Molmo3-8B`.

---

## 📬 Contact
Spotted another bug, want to check `GPUT-LENS-01` or `GPUT-TDWARF-01` on deeper data, or have a sharper GPU filter idea? Open a [GitHub Issue](https://github.com/aistripes/gputelescope/issues) or email **aistripes@pm.me**.
