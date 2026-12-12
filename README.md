# 🔭 gputelescope

**Pointing consumer GPUs, vision models, and differentiable physics at NASA's brand-new gigapixel Roman Space Telescope images — and ruthlessly fact-checking our own finds.**

On **December 7, 2026**, NASA released the First Images from the **Nancy Grace Roman Space Telescope**. Unlike Hubble (razor-sharp, tiny straw-like view) or wide ground telescopes (wide view, blurry through Earth's atmosphere), Roman gives you **Hubble-class sharpness (`0.11″/px`) across 100× the sky** — producing single images up to **3.2 gigapixels (`55,320 × 57,844`)** that are literally impossible to inspect by hand.

This repository is a hobbyist-built **"GPU telescope"** experiment: what happens when you take a standard cloud GPU (one NVIDIA L4 on Google Colab — total compute cost **~2.5 Compute Units / a couple of dollars**), build custom PyTorch image filters, star-strippers, self-supervised vision embeddings (`DINOv2-Large`), differentiable ray-tracing, and open vision-language referees (`Gemma-4-26B`), and let them explore billions of pixels?

> **Honest disclaimer up front:** We are hobbyists looking at public NASA/STScI stretched press mosaics (8-bit JPEGs), *not* raw calibrated telescope science files (`MAST FITS`). Everything interesting we found is a **candidate** until checked on raw linear FITS and spectra — and half the fun of this project was catching our own illusions when we zoomed in 16×!

### 💡 In Plain English: What Is This Project Actually Doing?
- **Why these photos are wild:** Imagine a camera as sharp as the Hubble Space Telescope, except every snapshot captures **100× more sky** — like switching from looking through a drinking straw to looking through a panoramic windshield. A single image can pack **3.2 billion pixels**, way too big for a human to pan around by hand.
- **What a "GPU lens" is:** Instead of squinting at billions of pixels ourselves, we write small GPU programs in PyTorch that act like smart digital filters — stripping away foreground stars, unwrapping galaxies into polar coordinates, or running tiny physics simulations — to surface the weirdest 0.01% of spots worth zooming into with our own eyes.
- **What "uncatalogued / zero NED entry" means:** NASA keeps a giant master phonebook of known space objects called **NED**. When we find a strange object with "no NED entry" or no listed distance (`z = --`), it means no earlier catalog recorded it there yet. That does *not* guarantee an official discovery (press JPEGs aren't raw scientific frames, and telescope teams are still analyzing the data!), *but* it means we've pinned down an exact sky address worth checking once raw data opens up.

👉 **[Open the Interactive Visual Presentation](https://aistripes.github.io/gputelescope/)** *(hosted on GitHub Pages — or open [`docs/index.html`](docs/index.html) locally; click any image to zoom, browse the coordinate catalogs, and inspect every experiment).*

---

## 🧭 What We Built ("GPU Lenses")

Instead of just feeding downsampled thumbnails to an AI and hoping for the best, we built **five concrete GPU processing tools** that let us see things invisible to the naked eye:

1. **Star-Map Plate Solving (`src/01_gaia_astrometry.py`)** — NASA's public JPEGs don't include sky coordinates. We matched bright stars in each mosaic against the European Space Agency's **Gaia DR3** star catalog to lock pixel `(x, y)` to exact sky coordinates `(RA, Dec)` within **`0.31″–0.65″`** (about 3–6 native pixels!).
2. **Hexagonal Diffraction-Spike Auto-Masking (`src/02_native_lens_hunt.py`)** — Bright stars in Roman have crisp 6-ray "snowflake" spikes from the telescope's support struts. Our code automatically measures those exact angles (`12.5°`, `71°`, `133.5°`) and masks out thousands of foreground stars and their rays.
3. **Polar-Unwrapped Thin-Arc Lens Hunter (`src/02_native_lens_hunt.py`)** — Takes every smooth amber galaxy in a `31,000 × 21,000` mosaic, subtracts its smooth glow, and unwraps the pixels around it into polar `(radius, angle)` coordinates. A curved **gravitational lens arc** (light from a distant blue galaxy bent around a foreground amber galaxy's gravity) turns into a **razor-thin, dead-flat horizontal line** — while spiral arms and straight edge-on galaxies bend away and get rejected.
4. **Differentiable PyTorch Ray-Tracing (`src/03_native_sie_and_lmc_census.py`)** — A physics simulator written in PyTorch (`Singular Isothermal Ellipsoid + external shear`) that bends light from a tiny virtual background galaxy through a virtual gravity well and optimizes the lens mass via gradient descent until the simulated arc matches Roman's real `0.11″/px` pixels.
5. **Morphological Star-Stripping (`src/04_orion_proplyds_and_lmc.py`)** — In NASA's *"Ten Million Suns"* image of the Large Magellanic Cloud (LMC), millions of tiny pinpoint stars hide distant galaxies behind them. A simple GPU morphological opening filter erases pinpoint stars cleanly while leaving smooth extended background galaxies glowing right through.

---

## ✨ What Popped Out (The Coolest Verified Finds)

### 1. Native `0.11″/px` Gravitational Lens Candidates (Calibrated Against NASA's Own Lens)
When massive amber elliptical galaxies sit right in front of much more distant blue star-forming galaxies, gravity acts like the bottom of a wineglass — stretching the distant galaxy into a delicate, razor-thin curved blue arc (**"Einstein arc"**).

> **What does this actually mean?** Einstein predicted that heavy objects bend empty space itself. When two galaxies line up almost perfectly along our line of sight, the closer heavy galaxy acts as a **natural zoom lens** (`Mag μ = 4×–7×` means the distant background galaxy appears 4 to 7 times brighter and larger!). In the chart below, **`R²`** is simply how closely our PyTorch gravity simulator reproduced Roman's real pixels from a single tiny background dot (higher = cleaner match), and **Residual** is what's left over after subtracting our simulation (blank white = spot-on!).

We calibrated our GPU ray-tracer on **NASA's official Abell 3128 lens highlight** (`WISEA J033000.32-521832.1`, top row below) and then ran it at **full native `0.11″/px` resolution** on the cleanest thin-arc candidates our polar hunter surfaced across **Abell 3128 (`31,000 × 21,000`)** and **Fornax A (`30,237 × 19,976`)**:

![Native 0.11"/px Differentiable SIE Gravitational Lens Mass Models](assets/native_sie_mass_models.jpg)

| Catalog ID | Field | Sky Coordinates (ICRS) | NASA NED Match | Fitted Arc Radius | Fit Quality ($R^2$) | Magnification | What You're Seeing |
|---|---|---|---|---:|---:|---:|---|
| `CTRL-NASA-A3128` | Abell 3128 | `03h30m00.37s -52d18m32.70s` | `WISEA J033000.32-521832.1` (`z=0.152`) | `5.63″` | `36.3%` | `7.6×` | **Benchmark:** NASA's official Abell 3128 lens highlight. |
| **`GPUT-LENS-01`** | Fornax A *(bg)* | `03h24m01.05s -37d13m54.79s` | **None (Uncatalogued in NED!)** | **`1.73″`** | **`65.6%`** | `4.7×` | Smooth golden galaxy + razor-thin `0.44″` curved blue arc on lower-left; cleanest residual of the whole run. |
| **`GPUT-LENS-02`** | Abell 3128 | `03h30m25.59s -52d44m03.66s` | `WISEA J033025.55-524402.7` (`z=--`) | **`1.71″`** | **`60.0%`** | `3.9×` | Smooth peach elliptical wrapped by 3 segmented blue arc knots on the right + faint counter-knot on the left. |
| **`GPUT-LENS-03`** | Fornax A *(bg)* | `03h21m13.59s -37d24m32.59s` | `WISEA J032113.66-372431.5` (`z=--`) | **`1.09″`** | **`55.7%`** | `5.7×` | Near-complete `~300°` electric-blue ring around a golden core (either a super-tight Einstein ring or a tiny star-forming ring). |

Full table with estimated lensing masses & velocity dispersions: [`catalogs/native_lens_candidates.csv`](catalogs/native_lens_candidates.csv).

---

### 2. Galaxies Shining *Through* 10 Million Stars — Plus a Catalog Misclassification Caught Red-Handed!
Looking through the dense central bar of the Large Magellanic Cloud (our neighboring dwarf galaxy, ~160,000 light-years away) is like trying to spot distant streetlights through a snowstorm. Roman's near-infrared camera slices straight through the dust.

> **What does this actually mean?** Because the LMC is packed with millions of stars, older blurry sky surveys couldn't tell what lay behind it — and sometimes even confused a compact glowing star nursery *inside* the LMC for a distant galaxy millions of light-years away. By erasing pinpoint stars on a GPU, we can peek straight through the "snowstorm" to spot hidden background galaxies (and fix an old catalog mistake!).

Running our GPU star-stripper across the **`26,103 × 15,586` (`0.220″/px`)** LMC mosaic pulled out **10 crisp background galaxies** shining straight through the LMC bar — including **6 previously unclassified galaxies** (5 of which aren't even labeled as galaxies in NASA's NED database yet!):

![Through-LMC Background Galaxies Pulled Out via GPU Star-PSF Stripping](assets/through_lmc_galaxies_verified.jpg)

Even cooler, zooming in `18.9×` on four bright sources behind the LMC bar **caught a real catalog error** ([`catalogs/through_lmc_galaxies.csv`](catalogs/through_lmc_galaxies.csv)):

![High-Res 0.22"/px Verification of Through-LMC Leads Solving Lead #1c](assets/lmc_lead1c_misclassification_proof.jpg)

- **Top Left & Top Right (`ESO 056- G?104` & `LEDA 3696977`):** Two confirmed background galaxies ~260 million light-years away whose measured speeds differ by just `22 km/s` (`z = 0.01908` vs `0.019006`) — a **physically bound galaxy pair** photobombed by millions of LMC stars.
- **Bottom Right (`2MASX 05195387-6911583`, `z = --`):** Previously just an unclassified infrared dot — Roman resolves it into a sharp golden tilted background spiral.
- **Bottom Left (`SUMSS J051918-694717 / IRAS 05197-6950`) — Misclassification Solved!** Listed as a **galaxy (`Flag1 = G`)** in the widely used GLADE2 galaxy catalog. Unlike the three real background galaxies (which all look golden-red through LMC dust, `(R−B)/(R+B) = +0.15 to +0.18`), this object is neutral/violet (`−0.003`) — and at `0.22″/px` it visibly resolves into a **young blue LMC star cluster sitting inside a glowing violet-pink hydrogen nebula**!

---

### 3. Hunting Baby Solar Systems & Supersonic Jets in `3.2-Gigapixel` Orion (`45 AU` per Pixel!)
At Orion's distance (~1,340 light-years), a single native pixel in Roman's `55,320 × 57,844` Orion mosaic spans only **~45 AU** — roughly the size of Pluto's orbit!

> **What does this actually mean?** `1 AU` is the distance from Earth to the Sun, so **every tiny pixel in this photo is roughly as wide as our entire solar system**. Inside Orion, giant hot stars blast out fierce ultraviolet radiation that erodes nearby newborn planetary systems into little glowing teardrop shapes ("proplyds") whose tails point straight away from the central stars like wind socks. Meanwhile, newborn stars also fire supersonic streams of gas ("Herbig-Haro jets") that smash into surrounding dust and make it glow bright crimson and blue.

Because blistering ultraviolet radiation from the central Trapezium stars (`θ¹ Ori C`) blows away the gas around nearby newborn stars, **protoplanetary disks ("proplyds")** form tiny cometary teardrops whose tails always point **radially away** from the Trapezium. We wrote a vector-alignment GPU filter to hunt for tiny teardrops pointing straight back at the Trapezium (yellow arrow in each corner), plus a shocked-hydrogen (`F213` red) filter for supersonic protostellar jets:

| Vector-Aligned Proplyds & Disks (`45 AU/px`) | Shocked-H₂ Protostellar Bow-Shocks (`45 AU/px`) |
|---|---|
| ![Orion Native Proplyds](assets/orion_native_proplyds.jpg) | ![Orion Native Herbig-Haro Jets](assets/orion_native_hh_jets.jpg) |

Highlights visible right in those 1:1 native crops:
- **Left `#4` (`align = 0.993`):** A razor-sharp **edge-on pink protoplanetary disk / outflow** sliced by a dark central dust lane!
- **Left `#10`:** Classic **dark-silhouette proplyd & glowing ionized teardrop** right inside Orion's blue core.
- **Right `#1`:** A dramatic **two-color shocked H₂ (red) + Hα (blue) Herbig-Haro bow-shock jet** carving through dark dust.
- **Unexpected bonus (`Left #3 & #8`):** Distant spiral and edge-on **background galaxies** shining straight through the dusty edges of the Orion Nebula!

---

### 4. Solving a Galactic Center Distance Mystery with Gaia Parallaxes
Our blind `DINOv2-Large` anomaly hunter flagged a vivid violet bubble erupting out of a pitch-black dust cloud in Roman's Galactic Center mosaic (`l = 0.5815°, b = −0.8688°`, [`assets/gc_rcw142_gaia_finder.jpg`](assets/gc_rcw142_gaia_finder.jpg)). Matching it to VizieR identified it as **`RCW 142 / Sh 2-21 / WISE G000.583-00.871`**, an object whose distance had been debated between `~8 kpc` (near the Galactic Center) and `~2 kpc` (a much closer foreground spiral arm). Querying ESA **Gaia DR3 parallaxes** for stars inside the cavity gave a median distance of **`1.87 kpc`** (with a hot blue inner star at `2.42 kpc`), cleanly backing the **~2 kpc foreground Sagittarius-arm** interpretation.

---

## 🧪 The Falsification Lab (Where Our Own Checks Humbled Our AI!)

Honestly, **this might be the most valuable part of the repo** for anyone using AI/ML on astronomy images. Every time we got excited about a shiny result, we tried to break it — and **caught two huge illusions before making any false claims**:

> **What does this actually mean?** Modern AI vision models are *very* good at finding cool patterns — including patterns that aren't actually real! A compressed JPEG's slightly reddish "black" background (a *sky pedestal*) or a `4×`-shrunk thumbnail can trick both neural networks and physics fitters into seeing dramatic discoveries that vanish the second you zoom all the way in or subtract the background tint. Good hobbyist science means testing your favorite finds until they break — and keeping only what survives.

### Illusion #1: How `4×` Downsampling Fooled `DINOv2`, PyTorch Ray-Tracing, *and* `Gemma-4-26B` (0/10 Real Lenses!)
Our first lens search ran on NASA's `4×`-downsampled mosaics (`0.435″/px`) and returned 10 jaw-dropping "gravitational lens" candidates that got `R² = 51–84%` in our SIE ray-tracer and high scores from `Gemma-4-26B`.

Before telling anyone, we downloaded NASA's **true native `0.11″/px` masters (`16×` more pixels)** and zoomed into all 10 candidates. **Every single one (0/10) resolved into ordinary overlapping galaxies or tight spiral arms!**

![Native 0.11"/px Verification Debunking Downsampled 0.435"/px Lens Illusions](assets/downsampling_illusion_011_debunk.jpg)

- Look at top-left (`Abell L2`): at `0.435″/px` it looked like an amber elliptical with a textbook blue Einstein arc — at `0.11″/px` it is a **tilted blue spiral overlapping a vertical red edge-on disk**!
- Look at bottom-row `#2` (`Fornax #5`): what looked like a `270°` blue Einstein ring resolved into a **gorgeous face-on 2-arm spiral galaxy**!
- **The lesson:** Real Roman Einstein arcs (like NASA's control lens) are only **`2–5` native pixels (`0.2″–0.5″`) thick**. Downsampling smears real arcs into noise while blurring thick overlapping spirals into convincing fake arcs. That lesson led directly to **Hunt #2 at true `0.11″/px`** above!

### Illusion #2: How a Subtle Red Sky Pedestal Created a Fake "U-Shaped" Halo Inversion in Fornax A
Our polar-unwrapped merger-shell analysis of **Fornax A (NGC 1316)** initially showed a spooky symmetric **U-shaped color inversion** right at `40.5 kpc` on both opposite sides of the galaxy.

When we measured `181,200` empty far-sky pixels (`r > 95 kpc`), we caught the culprit: the press mosaic's "black" sky had a slight **red pedestal (`+0.071`)**. Subtracting that pedestal and clipping out faint background galaxies **completely erased the U-turn** (`+0.003 E / +0.012 W`), leaving the **real physical signal**: a smooth, monotonically bluer two-slope halo gradient out to `~62 kpc` (`SNR = 3`) plus a West shell brightness plateau at `38–44 kpc`:

![Fornax A Far-Sky Pedestal Subtraction Falsification](assets/fornax_sky_pedestal_falsification.jpg)

We also tested **Roman Dec-2026 vs. Archival DES DR10 difference imaging** for live supernovae (returned `0` clean hits on 8-bit stretched JPEGs — needs raw linear FITS!) and **Fornax A ultra-diffuse ghost-galaxy lifting** (limited by `2,000-px`-long rainbow diffraction wings from `G < 10` stars). Every single null result and limit is documented in [`catalogs/falsification_ledger.json`](catalogs/falsification_ledger.json).

---

## 📂 Repository Layout

```text
gputelescope/
├── README.md                              # You are here
├── docs/
│   └── index.html                         # Interactive GitHub Pages visual presentation & catalog explorer
├── assets/                                # Web-optimized high-resolution figures (all <900 KB)
├── catalogs/                              # Machine-readable CSV & JSON tables with Gaia-DR3 RA/Dec
│   ├── native_lens_candidates.{csv,json}  # Native 0.11"/px SIE-modeled strong-lens candidates
│   ├── through_lmc_galaxies.{csv,json}    # 10 verified through-LMC galaxies + GLADE2 misclassification
│   ├── wcs_gaia_solutions.json            # Sub-arcsecond Gaia DR3 plate-solving coefficients
│   └── falsification_ledger.json          # Transparent record of debunked & limited experiments
├── src/                                   # Reproducible PyTorch / Astropy scripts (auto-fetch public NASA URLs)
│   ├── 01_gaia_astrometry.py              # Gaia DR3 blind star-triangle plate solving
│   ├── 02_native_lens_hunt.py             # Native 0.11"/px polar-unwrapped thin-arc lens hunter
│   ├── 03_native_sie_and_lmc_census.py    # GPU differentiable SIE ray-tracing + LMC star-stripping
│   ├── 04_orion_proplyds_and_lmc.py       # 3.2-GP Orion proplyd/HH-jet hunter + Hi-Res LMC
│   ├── 05_calibrated_v2_hunts.py          # Roman-vs-DES difference imaging + Fornax UDG lift
│   ├── 06_fornax_falsification_and_ned.py # Sky-pedestal falsification & NED/VizieR cross-matching
│   └── 07_vlm_referee_gemma4.py           # Blind Gemma-4-26B-A4B-it referee via CUDA llama-server
├── pyproject.toml                         # Dependencies (PyTorch, Astropy, Astroquery, SciPy, Pillow)
└── LICENSE                                # MIT
```

---

## 🚀 Reproducing the Experiments

No massive image files are checked into this repo — the scripts stream NASA's public `assets.science.nasa.gov` Roman First Images directly.

```bash
# 1. Clone and install dependencies (using uv)
git clone https://github.com/aistripes/gputelescope.git
cd gputelescope
uv sync

# 2. Plate-solve the mosaics against ESA Gaia DR3 (runs locally on CPU in ~30s)
uv run python src/01_gaia_astrometry.py

# 3. Run the native 0.11"/px GPU lens hunt & SIE mass modeling (best on an L4/A100 GPU, ~3 min)
uv run python src/02_native_lens_hunt.py
uv run python src/03_native_sie_and_lmc_census.py

# 4. Run the 3.2-GP Orion proplyd/jet hunt & Hi-Res LMC census (~90s on GPU)
uv run python src/04_orion_proplyds_and_lmc.py
```

---

## 🙏 Credits & Data Sources
- **Imagery:** NASA, STScI, Caltech/IPAC — **Nancy Grace Roman Space Telescope First Images** (released December 7, 2026).
- **Astrometry & Catalogs:** ESA **Gaia DR3**, **NASA/IPAC Extragalactic Database (NED)**, **VizieR (CDS/CfA)**, and **DESI Legacy Imaging Surveys DR10**.
- **Open Models Used:** Meta `facebook/dinov2-large`, Google `google/gemma-4-26B-A4B-it`, Thinking Machines `Inkling-2-Mini`, Alibaba `Qwen3.8-27B`, Ai2 `Molmo3-8B`.
