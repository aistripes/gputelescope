# 🔭 gputelescope

**Pointing consumer GPUs, vision models, and differentiable physics at NASA's brand-new gigapixel Roman Space Telescope images — and ruthlessly fact-checking our own finds.**

## ⚡ TL;DR
- **What we did:** Pointed a single cloud GPU (one NVIDIA L4 on Google Colab, a few dollars of compute) at NASA's **Nancy Grace Roman Space Telescope First Images** (Dec 7, 2026) — first on NASA's full native **`0.11″/px`** mosaics (up to **3.2 gigapixels**), then directly on **20 official STScI MAST Level-3 linear calibrated science files (`_coadd.asdf`, `0.055″/px` — 2× sharper linearly!)** released Dec 8, 2026.
- **How we searched:** Instead of eyeballing billions of pixels or trusting raw AI guesses, we wrote custom PyTorch GPU filters (Gaia star-map plate solving, polar-unwrapped thin-arc lens hunting, `1/err²` differentiable gravity ray-tracing, morphological star-stripping, and multi-band optical-dropout scanning) — and tried to **falsify every find** by zooming sharper and checking sky pedestals.
- **What survived:** An uncatalogued ultracool **T-dwarf brown dwarf** candidate, **19** uncatalogued optically-dark ultra-red galaxies, **2** linear-validated strong **gravitational lens** candidates (one completely missing from NASA's NED catalog), a **caught GLADE2 galaxy-catalog error** behind the LMC + **6** unclassified through-LMC galaxies, and a **Falsification Lab** documenting every AI illusion we debunked along the way.

## 🔎 Summary of Potential New Findings
*(All candidates remain photometric until confirmed with spectroscopy — click any row to jump to the full evidence, coordinates, and figures.)*

| Finding | Type | Sky Address / Scope | Why It's Interesting | Jump To |
|---|---|---|---|---|
| **`GPUT-TDWARF-01`** | Ultracool T-dwarf brown dwarf *(or `z~6` quasar)* | `03h21m07.34s -37d21m12.20s` *(Fornax A bg)* | **0/5 catalog hits** (NED/Gaia/DES/VHS/WISE). Invisible in `7,210s` `F062` (`>29.3 AB`), blazing `213σ–367σ` in `F146/F158`, then **36% `CH₄` dip** at `F213`; unresolved star-like PSF, stationary to `7–11 mas` over 10h. | [Section A →](#tdwarf-01) |
| **`19` `F062`-Dropouts** | Optically-dark ultra-red galaxies (`z~3–5+`) | `84 arcmin²` *(Abell 3128 & Fornax A)* | Invisible (`<2σ`, `>28.4–29.3 AB`) in ~2h optical `F062`, blazing `30σ–58σ` in `F158`/`F213` (`F062−F213 > 5.1–5.8 mag`); **0 hits** in AllWISE/DES/VHS/Gaia for top 7 checked. | [Section B →](#f062-dropouts) |
| **`GPUT-LENS-01` & `02`** | Strong gravitational lens candidates | `03h24m01.05s -37d13m54.09s` & `03h30m25.55s -52d44m02.75s` | `GPUT-LENS-01` has **zero NED entry**; validated on `0.055″/px` linear MAST data (`Δ(F062−F158) = +1.43 mag` bluer than red elliptical, `χ²_ν = 0.37`, `μ = 6.0×`, plus counter-knot). | [Section C →](#mast-lenses) |
| **`SUMSS J051918-694717` + `6` LMC Galaxies** | Catalog misclassification + hidden galaxies | Large Magellanic Cloud bar (`0.22″/px`) | Proved GLADE2's `Flag1=G` "galaxy" is actually an **LMC blue star cluster in an Hα nebula**, plus pulled **6 unclassified background galaxies** straight through 10 million foreground stars. | [Level 1 #2 →](#through-lmc) |
| **Orion Proplyds & Jets** | Baby solar systems & bow-shocks | `3.2-GP` Orion (`45 AU/px`) | Vector-aligned edge-on pink protoplanetary disk (`align = 0.993`), dark-silhouette proplyds, two-color H₂/Hα Herbig-Haro jet, plus surprise through-Orion background spirals. | [Level 1 #3 →](#orion-proplyds) |
| **Falsification Lab** | Debunked illusions & limits | Downsampling, sky pedestal, 6-ray spikes | Caught `0/10` fake downsampled lenses, reclassified `GPUT-LENS-03` as a barred ring galaxy at `0.055″/px`, debunked a fake Fornax A U-turn, and documented Roman-vs-DES spike artifacts. | [Falsification Lab →](#falsification-lab) |

---

On **December 7, 2026**, NASA released the First Images from the **Nancy Grace Roman Space Telescope**. Unlike Hubble (razor-sharp, tiny straw-like view) or wide ground telescopes (wide view, blurry through Earth's atmosphere), Roman gives you **Hubble-class sharpness (`0.11″/px`) across 100× the sky** — producing single images up to **3.2 gigapixels (`55,320 × 57,844`)** that are literally impossible to inspect by hand.

This repository is a hobbyist-built **"GPU telescope"** experiment: what happens when you take a standard cloud GPU (one NVIDIA L4 on Google Colab — total compute cost **~3 Compute Units / a few dollars**), build custom PyTorch image filters, star-strippers, self-supervised vision embeddings (`DINOv2-Large`), differentiable ray-tracing, and open vision-language referees (`Gemma-4-26B`), and let them explore billions of pixels?

> **Honest disclaimer up front:** We are hobbyists pointing consumer GPUs at public Roman data. We started on NASA/STScI's **full native `100%` resolution (`0.11″/px`, up to 3.2-gigapixel) press mosaics**, and then leveled up directly onto **official STScI MAST Level-3 calibrated linear science files (`_coadd.asdf`, drizzled at `0.055″/px` — 2× sharper linearly / 4× more pixels than the press mosaics!)**, released publicly on MAST on December 8, 2026 (`MJy/sr` linear fluxes, real pixel error maps, and `gwcs` astrometry). Even with calibrated MAST science files, every object here remains a **photometric candidate** until confirmed with spectroscopy — and half the fun of this project was catching our own illusions when we zoomed in sharper!

### 💡 In Plain English: What Is This Project Actually Doing?
- **Why these photos are wild:** Imagine a camera as sharp as the Hubble Space Telescope, except every snapshot captures **100× more sky** — like switching from looking through a drinking straw to looking through a panoramic windshield. A single image can pack **3.2 billion pixels**, way too big for a human to pan around by hand.
- **What a "GPU lens" is:** Instead of squinting at billions of pixels ourselves, we write small GPU programs in PyTorch that act like smart digital filters — stripping away foreground stars, unwrapping galaxies into polar coordinates, or running tiny physics simulations — to surface the weirdest 0.01% of spots worth zooming into with our own eyes.
- **What "uncatalogued / zero NED entry" means:** NASA keeps a giant master phonebook of known space objects called **NED**. When we find a strange object with "no NED entry" or no listed distance (`z = --`), it means no earlier catalog recorded it there yet. That does *not* guarantee an official discovery (even with calibrated MAST science files, final confirmation needs follow-up spectra, and telescope teams are actively analyzing the data!), *but* it means we've pinned down an exact sky address worth checking.

---

## 🧭 What We Built ("GPU Lenses")

Instead of just feeding downsampled thumbnails to an AI and hoping for the best, we built **five concrete GPU processing tools** that let us see things invisible to the naked eye:

1. **Star-Map Plate Solving (`src/01_gaia_astrometry.py`)** — NASA's public JPEGs don't include sky coordinates. We matched bright stars in each mosaic against the European Space Agency's **Gaia DR3** star catalog to lock pixel `(x, y)` to exact sky coordinates `(RA, Dec)` within **`0.31″–0.65″`** (about 3–6 native pixels!).
2. **Hexagonal Diffraction-Spike Auto-Masking (`src/02_native_lens_hunt.py`)** — Bright stars in Roman have crisp 6-ray "snowflake" spikes from the telescope's support struts. Our code automatically measures those exact angles (`12.5°`, `71°`, `133.5°`) and masks out thousands of foreground stars and their rays.
3. **Polar-Unwrapped Thin-Arc Lens Hunter (`src/02_native_lens_hunt.py`)** — Takes every smooth amber galaxy in a `31,000 × 21,000` mosaic, subtracts its smooth glow, and unwraps the pixels around it into polar `(radius, angle)` coordinates. A curved **gravitational lens arc** (light from a distant blue galaxy bent around a foreground amber galaxy's gravity) turns into a **razor-thin, dead-flat horizontal line** — while spiral arms and straight edge-on galaxies bend away and get rejected.
4. **Differentiable PyTorch Ray-Tracing (`src/03_native_sie_and_lmc_census.py`)** — A physics simulator written in PyTorch (`Singular Isothermal Ellipsoid + external shear`) that bends light from a tiny virtual background galaxy through a virtual gravity well and optimizes the lens mass via gradient descent until the simulated arc matches Roman's real `0.11″/px` pixels.
5. **Morphological Star-Stripping (`src/04_orion_proplyds_and_lmc.py`)** — In NASA's *"Ten Million Suns"* image of the Large Magellanic Cloud (LMC), millions of tiny pinpoint stars hide distant galaxies behind them. A simple GPU morphological opening filter erases pinpoint stars cleanly while leaving smooth extended background galaxies glowing right through.

---

## ⚡ Level 2: Real STScI MAST Linear Science Files (`0.055″/px` `_coadd.asdf`)

On **December 8, 2026** (one day after the press release), STScI made the real calibrated **Roman WFI Level-3 science coadds (`_coadd.asdf`)** public on MAST (e.g., PID `1060` Fornax A, PID `1061` Abell 3128). Instead of 8-bit stretched RGB JPEGs, these give you **5,000 × 5,000 linear `float32` photon brightness (`MJy/sr`)** in **4 to 5 separate optical + near-infrared filters** (`F062` `0.62 μm`, `F106` `1.06 μm`, `F146` `1.46 μm`, `F158` `1.58 μm`, `F213` `2.13 μm`), real pixel-by-pixel noise (`err`), exact mission `gwcs` coordinates, and **`0.055″/px` drizzled pixels** — **2× sharper linearly (4× more pixels)** than NASA's `100%` press mosaics!

We pulled **20 live MAST `_coadd.asdf` skycells (~9.6 GB)** onto our Colab L4 GPU (`src/08_mast_asdf_science_validation.py`) and ran four real linear-flux experiments. Here is what popped out:

<a id="tdwarf-01"></a>
### 🌟 A. `GPUT-TDWARF-01` — An Uncatalogued Ultracool Brown Dwarf (or `z ~ 6` Quasar) Candidate!
Scanning `84 arcmin²` of `0.055″/px` linear skycells for objects that are **completely invisible in ~2 hours of optical red light (`F062`)** yet blazing bright in infrared (`F158` + `F213`) surfaced one extraordinary razor-sharp point source at **`03h21m07.339s -37d21m12.201s`** (`Fornax A` background, skycell `052m38x58y32`):

![GPUT-TDWARF-01 Multi-Band MAST Linear ASDF Verification](assets/mast_tdwarf01_discovery.jpg)

> **What does this actually mean?** Stars like our Sun glow brightest in visible light, so they show up brightly in `F062` (optical red). **Brown dwarfs** ("failed stars" too small to fuse hydrogen) cool down to oven-like temperatures (`~800–1,050 K`) where they emit almost zero visible light, glow in near-infrared (`1.58 μm`), and form **methane (`CH₄`) clouds** in their atmospheres that specifically swallow `2.13 μm` light — creating a distinctive cliff + dip spectrum. `GPUT-TDWARF-01` drops by **more than 350× in brightness** into optical `F062` (`>6.37 AB mag` cliff), then **dips 36% at `2.13 μm`** (`F158 − F213 = −0.48 AB`) — the classic methane-absorption fingerprint of an **ultracool mid-to-late T-dwarf** roughly ~200–450 parsecs away in the Milky Way halo/thick disk (with an alternative extragalactic possibility of a compact `z ~ 6` quasar).

**Verification checklist on real MAST `_coadd.asdf` data (`src/09_tdwarf01_verification.py`):**
- **Completely uncatalogued (`0/5`):** Zero entries within `3″` in **NED**, **ESA Gaia DR3**, **DES DR2**, **VHS DR5**, and **AllWISE**.
- **Calibrated 4-band AB photometry (zero bad/NaN pixels):**
  - `F062` (`0.62 μm`, `7,210s`): **Undetected (`−0.2σ`, `>29.33 AB` 2σ limit)**
  - `F146` (`1.46 μm`, `3,605s`): **`23.012 AB` (`366.8σ`)**
  - `F158` (`1.58 μm`, `3,605s`): **`22.956 AB` (`212.8σ`)**
  - `F213` (`2.13 μm`, `4,080s`): **`23.431 AB` (`73.2σ`)** → **`(F062 − F158) > +6.37 AB`**, **`(F158 − F213) = −0.475 AB`**
- **Unresolved point source:** Measured `FWHM = 0.146″` (`F146`) and `0.150″` (`F158`), matching real field stars in the same skycell (`0.138″` / `0.144″`).
- **100% stationary across 10 hours (rules out asteroids, cosmic rays, flares & persistence):** Observed in `F213` (15:35–17:46 UTC) → `F062` (17:48–21:39 UTC, right in the middle!) → `F158` (21:40–23:38 UTC) → `F146` (23:39–01:36 UTC) on Nov 10–11, 2026; sub-pixel centroid moved by only **`7.0–11.2 milliarcseconds`** across all three IR filters! *(Bonus note: a red `F158 = 21.07 AB` neighbor sits `1.74″` SW — worth checking for common proper motion in future Roman epochs!)*

---

<a id="f062-dropouts"></a>
### 🌌 B. `19` Uncatalogued Optically-Dark Ultra-Red Galaxies (`F062`-Dropouts)
In the exact same `84 arcmin²` search (`catalogs/mast_f062_dropouts.csv`), we found **19 extended galaxies** that are **completely invisible (`<2σ`, `>28.4–29.3 AB`) in ~2 hours of optical `F062`** yet shine at **`30σ–58σ`** in `F158` and `F213` — dropping **`>5.1 to 5.8 AB magnitudes`** from `2.13 μm` to `0.62 μm`! Every single one of the top 7 checked has **`0` entries in AllWISE, DES DR2, VHS, and Gaia DR3**:

![Ultra-Deep F062-Dropouts on Real Linear MAST Roman Coadds](assets/mast_f062_dropouts_ultradeep.jpg)

> **What does this actually mean?** Galaxies that vanish in deep optical light (`0.62 μm`) but glow brightly in near-infrared (`1.58–2.13 μm`, getting *brighter* at longer wavelengths with `F158 − F213 ≈ +0.8 to +1.1 mag`) are the exact kind of **"optical-dark" / "HST-dark" galaxies** JWST made famous — either massive ancient starburst galaxies (`z ~ 3–5`) choked with cosmic dust that absorbs visible light, or ultra-distant early-universe galaxies whose light has been stretched far into the infrared by cosmic expansion. Roman's wide field finds dozens of them effortlessly in a single pointing.

---

<a id="mast-lenses"></a>
### 🔬 C. `0.055″/px` Linear Multi-Band Strong-Lens Validation (Two Confirmed, One Honestly Reclassified!)
We took our top 3 gravitational-lens candidates from the `0.11″/px` JPEG hunt + NASA's Abell 3128 control lens, pulled their **4-to-5-band `0.055″/px` linear MAST `_coadd.asdf` skycells**, subtracted a GPU-fitted 2D elliptical Sérsic deflector model, measured **calibrated AB SEDs separately for the foreground galaxy vs. the blue arc**, and ran **true `1/err²` variance-weighted PyTorch SIE+Shear ray-tracing**:

![STScI MAST Roman L3 0.055"/px Linear Multi-Band Strong-Lens Validation](assets/mast_asdf_lens_validation.jpg)

- **`GPUT-LENS-01` (`03h24m01.05s -37d13m54.09s` — ZERO NED entry!) — VALIDATED!**
  - Detected at **`50σ`** in linear `F062`. The foreground galaxy is a classic red passive elliptical (`F062 − F158 = +1.99 AB`), while the curved arc is **`1.43 AB mag` bluer** (`F062 − F158 = +0.56 AB`) — matching NASA's official Abell 3128 control lens (`Δ = +1.54 mag`)!
  - Our inverse-variance-weighted linear SIE+Shear model (`θ_E = 2.38″`, `q = 0.78`, `γ = 0.08`, **`μ = 6.0×`**, de-lensed intrinsic source `m_src = 26.9 AB`) hits **`χ²_ν = 0.37`**, **`R²_w = 58.7%`**, and predicts **both** the primary arc AND the faint lower-left counter-knot!
- **`GPUT-LENS-02` (`03h30m25.55s -52d44m02.75s`, Abell 3128) — VALIDATED!**
  - Ultra-red massive elliptical (`F062 − F158 = +2.35 AB`, `F158 = 19.28 AB`) with faint blue lensed knots **`1.36 AB mag` bluer** (`17.5σ` in `F062`, `θ_E = 1.69″`, `χ²_ν = 0.28`).
- **`GPUT-LENS-03` (`03h21m13.61s -37d24m31.72s`, Fornax A bg) — HONESTLY RECLASSIFIED AT `0.055″/px`!**
  - Zooming 2× sharper than the press JPEG reveals **two symmetric blue spiral arms winding directly out of the golden barred core** into an outer ring (`171σ`). Almost certainly a gorgeous compact barred outer-ring star-forming galaxy `(R)SB`, *not* an Einstein ring!
- **Bonus — Fornax A Core Linear `(F158 − F213)` Profile:** Measuring true `MJy/sr` linear flux on skycell `052m38x60y36` (minus true off-source sky 18′ away: `F158 = 0.258`, `F213 = 1.292 MJy/sr`) confirmed a **strictly monotonic bluing gradient** from `r = 0.75 kpc` (`−0.166 AB`) out to `r = 12.75 kpc` (`−0.320 AB`), independently verifying our JPEG pedestal falsification below!

---

## ✨ Level 1: Gigapixel Native-Mosaic Finds (`0.11″/px` Press Masters)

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

<a id="through-lmc"></a>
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

<a id="orion-proplyds"></a>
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

<a id="falsification-lab"></a>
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

We also tested **Roman Dec-2026 vs. Archival DES DR10 difference imaging** for live supernovae — first on 8-bit JPEGs, and then **on real linear `0.055″/px` MAST `F062` (`0.62 μm`) vs. linear float32 DES DR10 `r`-band (`0.64 μm`) FITS** across `84 arcmin²` (`src/08_mast_asdf_science_validation.py`). Both returned **`0` verified supernovae**: on the linear data, visual inspection at `0.055″/px` caught that every `12σ–38σ` residual peak was actually **Roman's 6-ray diffraction spikes** (which sit at different angles than DES's 4-ray spikes, so subtracting Roman − DES lights up star spikes like fake supernovae!) or a saturated `14.3`-mag star core. Similarly, **Fornax A ultra-diffuse ghost-galaxy lifting** was limited by `2,000-px`-long rainbow diffraction wings from `G < 10` stars, and **`GPUT-LENS-03`** resolved from a "300° Einstein ring" at `0.11″/px` into a barred outer-ring spiral galaxy at `0.055″/px`. Every single null result and reclassification is logged in [`catalogs/falsification_ledger.json`](catalogs/falsification_ledger.json).

---

## 📂 Repository Layout

```text
gputelescope/
├── README.md                              # You are here
├── assets/                                # Web-optimized high-resolution figures (all <900 KB)
├── catalogs/                              # Machine-readable CSV & JSON tables with Gaia-DR3 & Roman gwcs RA/Dec
│   ├── mast_asdf_science_results.json     # Real 0.055"/px MAST linear AB photometry, SIE χ²_ν, T-dwarf & halo
│   ├── mast_f062_dropouts.csv             # GPUT-TDWARF-01 + 19 uncatalogued optically-dark F062-dropouts
│   ├── native_lens_candidates.{csv,json}  # Native 0.11"/px SIE-modeled strong-lens candidates
│   ├── through_lmc_galaxies.{csv,json}    # 10 verified through-LMC galaxies + GLADE2 misclassification
│   ├── wcs_gaia_solutions.json            # Sub-arcsecond Gaia DR3 plate-solving coefficients
│   └── falsification_ledger.json          # Transparent record of debunked & reclassified experiments
├── src/                                   # Reproducible PyTorch / Astropy / ASDF scripts
│   ├── 01_gaia_astrometry.py              # Gaia DR3 blind star-triangle plate solving
│   ├── 02_native_lens_hunt.py             # Native 0.11"/px polar-unwrapped thin-arc lens hunter
│   ├── 03_native_sie_and_lmc_census.py    # GPU differentiable SIE ray-tracing + LMC star-stripping
│   ├── 04_orion_proplyds_and_lmc.py       # 3.2-GP Orion proplyd/HH-jet hunter + Hi-Res LMC
│   ├── 05_calibrated_v2_hunts.py          # Roman-vs-DES difference imaging + Fornax UDG lift
│   ├── 06_fornax_falsification_and_ned.py # Sky-pedestal falsification & NED/VizieR cross-matching
│   ├── 07_vlm_referee_gemma4.py           # Blind Gemma-4-26B-A4B-it referee via CUDA llama-server
│   ├── 08_mast_asdf_science_validation.py # Real 0.055"/px STScI MAST _coadd.asdf linear GPU pipeline
│   └── 09_tdwarf01_verification.py        # Multi-epoch stationarity & PSF FWHM check for GPUT-TDWARF-01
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

# 5. Level 2: Pull 20 real 0.055"/px STScI MAST _coadd.asdf science files & run linear validation (~3 min on GPU)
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
Spotted a mistake, want to follow up on a candidate (like `GPUT-TDWARF-01` or `GPUT-LENS-01`), or have a cooler GPU filter idea? Open a [GitHub Issue](https://github.com/aistripes/gputelescope/issues) or email **aistripes@pm.me**.
