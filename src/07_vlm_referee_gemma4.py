#!/usr/bin/env python3
"""
Phase 3 Colab GPU Blind VLM Lens & Morphology Referee (Google Gemma-4-26B-A4B-it via CUDA 13 llama-server).

Independently grades all 36 GPU-discovered lens candidates (24 Abell 3128 + 12 Fornax A)
using their side-by-side (Roman RGB | Elliptical-Subtracted Blue Residual) stamps,
plus critically referees the GPU SIE mass-modeling diagnostic panel and Through-LMC Sersic fits!
"""

from __future__ import annotations

import base64
import concurrent.futures
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

WORK = Path(os.environ.get("GPUTELESCOPE_WORK", "./work"))
OUT = WORK / "out"
LLAMA_DIR = WORK / "llama_cuda13"
LLAMA_BIN = LLAMA_DIR / "llama-server"


def log(msg: str) -> None:
    print(f"[referee] [{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def b64_img(path: Path) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def ensure_llama_and_deps() -> None:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "openai", "huggingface_hub"])
    LLAMA_DIR.mkdir(parents=True, exist_ok=True)
    if not LLAMA_BIN.exists():
        log("Downloading Unsloth CUDA 13 portable llama-server ...")
        url = "https://github.com/unslothai/llama.cpp/releases/download/b12649-mix-c7059d6/app-b12649-mix-c7059d6-linux-x64-cuda13-portable.tar.gz"
        tar_path = WORK / "llama_c13.tar.gz"
        subprocess.check_call(["curl", "-fSL", "-o", str(tar_path), url])
        subprocess.check_call(["tar", "-xzf", str(tar_path), "-C", str(LLAMA_DIR)])
        os.chmod(LLAMA_BIN, 0o755)


def wait_server(port: int, timeout_s: int = 180) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(2)
    raise RuntimeError("llama-server failed to start in time")


def main() -> None:
    t0 = time.time()
    ensure_llama_and_deps()
    from huggingface_hub import hf_hub_download
    from openai import OpenAI

    repo = "unsloth/gemma-4-26B-A4B-it-GGUF"
    log(f"Downloading {repo} (UD-Q4_K_M + mmproj-F16) ...")
    model_path = hf_hub_download(repo_id=repo, filename="gemma-4-26B-A4B-it-UD-Q4_K_M.gguf")
    mmproj_path = hf_hub_download(repo_id=repo, filename="mmproj-F16.gguf")

    port = 8089
    cmd = [
        str(LLAMA_BIN),
        "-m", model_path,
        "--mmproj", mmproj_path,
        "--alias", "gemma-4-26b",
        "--host", "127.0.0.1",
        "--port", str(port),
        "-ngl", "99",
        "-c", "16384",
        "-np", "2",
        "-fa", "on",
        "-ctk", "q8_0",
        "-ctv", "q8_0",
        "-b", "2048",
        "-ub", "512",
    ]
    log("Booting llama-server (Gemma-4-26B-A4B-it, 2x continuous batching) ...")
    srv_log = open(OUT / "llama_referee.log", "w")
    proc = subprocess.Popen(cmd, stdout=srv_log, stderr=srv_log)
    try:
        wait_server(port)
        log("llama-server READY!")
        client = OpenAI(base_url=f"http://127.0.0.1:{port}/v1", api_key="local")

        master = json.loads((OUT / "colab_deep_dive_results.json").read_text())
        all_cands = []
        for key in ("experiment_a_abell3128", "experiment_a_fornax_a"):
            for c in master[key]["top_candidates"]:
                all_cands.append(c)

        sys_prompt = (
            "You are a skeptical, world-class extragalactic astrophysicist refereeing strong gravitational lens "
            "candidates from NASA's Nancy Grace Roman Space Telescope (Blue=F062, Red=F158+F213). "
            "Each image shows TWO side-by-side panels of the SAME centered amber elliptical galaxy: "
            "LEFT = stretched Roman RGB, RIGHT = elliptical-light-subtracted BLUE residual map. "
            "Be STRICT and HONEST! Distinguish true strong gravitational lenses (detached, thin, curved blue tangential arc "
            "or Einstein ring wrapping symmetrically around a smooth amber/red elliptical galaxy) from spiral arms, "
            "star-forming rings, interacting mergers, unrelated companion galaxies, foreground stars, or straight diffraction spikes. "
            "Respond ONLY with a valid JSON object with keys: "
            "{\"grade\": \"A\"|\"B\"|\"C\"|\"F\", \"confidence\": 1-10, \"class\": \"Strong Lens\"|\"Probable Lens\"|\"Spiral/Ring\"|\"Merger\"|\"Companion\"|\"Artifact/Spike\", \"rationale\": \"one concise sentence\"}."
        )

        def grade_one(c: dict[str, Any]) -> dict[str, Any]:
            sp = Path(c["stamp_file"])
            user_txt = (
                f"Target field: {c['slug']} | Candidate #{c['rank']} | Measured arc radius r_E={c['r_e_arcsec']}\" "
                f"| tangentiality={c['tang']} | DINOv2 prototype sim={c['dino_lens_sim']:+.3f}. "
                f"Grade strictly as A (definite/classic strong lens arc/ring), B (plausible tight lens candidate, needs spectroscopy), "
                f"C (intrinsic spiral/ring/merger/companion, NOT lensing), or F (diffraction spike/star/noise artifact)."
            )
            t_req = time.time()
            resp = client.chat.completions.create(
                model="gemma-4-26b",
                temperature=0.1,
                max_tokens=220,
                messages=[
                    {"role": "system", "content": sys_prompt},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": user_txt},
                            {"type": "image_url", "image_url": {"url": b64_img(sp)}},
                        ],
                    },
                ],
            )
            raw = resp.choices[0].message.content or ""
            toks = resp.usage.completion_tokens if resp.usage else 0
            dt = max(time.time() - t_req, 0.05)
            parsed = {"grade": "?", "confidence": 0, "class": "ParseError", "rationale": raw[:200]}
            m = re.search(r"\{[^{}]*\}", raw, flags=re.S)
            if m:
                try:
                    parsed = json.loads(m.group(0))
                except Exception:
                    pass
            return {
                "slug": c["slug"],
                "rank": c["rank"],
                "x": c["x"],
                "y": c["y"],
                "r_e_arcsec": c["r_e_arcsec"],
                "tang": c["tang"],
                "dino_lens_sim": c["dino_lens_sim"],
                "vlm": parsed,
                "tok_per_s": round(toks / dt, 1),
            }

        log(f"Refereeing {len(all_cands)} GPU candidates in 2x parallel with Gemma-4-26B-A4B-it ...")
        t_batch = time.time()
        verdicts = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            for v in ex.map(grade_one, all_cands):
                verdicts.append(v)
                log(f"  {v['slug']} #{v['rank']:02d} -> Grade {v['vlm'].get('grade')} ({v['vlm'].get('confidence')}/10, {v['vlm'].get('class')}) | {v['vlm'].get('rationale', '')[:90]}")

        log(f"Graded all {len(verdicts)} candidates in {time.time() - t_batch:.1f}s!")

        # Also get Gemma-4's critical scientific review of the SIE lens models AND the Through-LMC Sersic fits!
        from PIL import Image
        import io
        def png_to_jpg_b64(p: Path, max_side: int = 1280) -> str:
            with Image.open(p) as im:
                sc = min(1.0, max_side / max(im.size))
                if sc < 1.0:
                    im = im.resize((int(im.width * sc), int(im.height * sc)), Image.Resampling.LANCZOS)
                buf = io.BytesIO()
                im.convert("RGB").save(buf, format="JPEG", quality=88)
            return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

        sie_summary_txt = "\n".join(
            f"- {r['label']}: theta_E={r['theta_e_arcsec']}\", q_m={r['q_mass']}, shear={r['shear_gamma']}, "
            f"mu={r['magnification_mu']}x, R^2={r['variance_explained_pct']}%, "
            f"sigma(z=.43)={r['mass_if_z043_zs15']['sigma_sie_kms']} km/s (M_E={r['mass_if_z043_zs15']['m_e_1e11_msun']}e11 Msun), "
            f"sigma(z=.06)={r['mass_if_z006_zs10']['sigma_sie_kms']} km/s"
            for r in master["experiment_b_sie_models"]
        )
        lmc_summary_txt = "\n".join(
            f"- {r['label']}: R_e={r['re_arcsec']}\", Sersic n={r['sersic_n']}, q={r['axis_ratio_q']} (i~{r['inclination_deg']} deg), "
            f"(R-B)/(R+B)={r['color_rb_index']:+.3f}, R^2={r['variance_explained_pct']}%"
            for r in master["experiment_c_lmc_sersic"]
        )

        log("Running Gemma-4 scientific referee critique of SIE lens models & LMC Sersic models ...")
        r_sie = client.chat.completions.create(
            model="gemma-4-26b",
            temperature=0.2,
            max_tokens=900,
            messages=[
                {"role": "user", "content": [
                    {"type": "text", "text": (
                        "You are an expert gravitational-lensing astrophysicist reviewing these GPU differentiable SIE + shear "
                        "mass models fitted to NASA Roman Abell 3128 & Fornax A lens candidates:\n" + sie_summary_txt +
                        "\n\nInspect the 4-column diagnostic image (RGB | Lens-Subtracted Blue Arc | SIE Model | Residual + Source Inset). "
                        "1) Which 2-4 systems show the most physically convincing gravitational lensing residuals & velocity dispersions (sigma_SIE ~ 180-380 km/s)? "
                        "2) Does the sigma_SIE comparison favor lenses sitting in Abell 3128 (z=0.060) or in the z~0.433 background cluster? "
                        "3) Which modeled systems look more like non-lensing impostors (spirals/companions/mergers)? Be concise and rigorous."
                    )},
                    {"type": "image_url", "image_url": {"url": png_to_jpg_b64(OUT / "gpu_sie_lens_models.png", 1300)}},
                ]},
            ],
        ).choices[0].message.content

        r_lmc = client.chat.completions.create(
            model="gemma-4-26b",
            temperature=0.2,
            max_tokens=700,
            messages=[
                {"role": "user", "content": [
                    {"type": "text", "text": (
                        "You are an extragalactic & ISM astrophysicist reviewing GPU 2D Sersic models fitted to 4 through-LMC sources:\n"
                        + lmc_summary_txt +
                        "\n\nInspect the 3-column figure (Data RGB | 2D Sersic Model | Residual). "
                        "1) For Lead #1c (SUMSS J051918-694717 / IRAS 05197-6950, 12.8 mJy @ 843 MHz, z=None), do the Sersic fit, blue color, and residual "
                        "favor a background compact starburst/AGN galaxy (possible 3rd member of the z=0.0190 pair) OR a foreground LMC compact H II region/nebula? "
                        "2) What physical insights emerge from the Sersic model & residual of Lead #2b (2MASX 05195387-6911583 edge-on galaxy) and Lead #1a (ESO 056-G?104)?"
                    )},
                    {"type": "image_url", "image_url": {"url": png_to_jpg_b64(OUT / "gpu_lmc_sersic_models.png", 1200)}},
                ]},
            ],
        ).choices[0].message.content

        out_data = {
            "model": "google/gemma-4-26B-A4B-it (UD-Q4_K_M + mmproj-F16)",
            "elapsed_s": round(time.time() - t0, 1),
            "candidate_verdicts": verdicts,
            "sie_referee_critique": r_sie,
            "lmc_sersic_referee_critique": r_lmc,
        }
        (OUT / "gemma4_lens_referee.json").write_text(json.dumps(out_data, indent=2))
        log(f"ALL VLM REFEREEING COMPLETE in {out_data['elapsed_s']}s -> {OUT / 'gemma4_lens_referee.json'}")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
        srv_log.close()


if __name__ == "__main__":
    main()
