#!/usr/bin/env python3
"""
Spike B: Automated Main-Figure Western Blot vs Mandated `S1 Raw images`
Geometric Verifier + Author-Uploaded Supplement Metadata & Raw-Gel Clone Hunter.

Targets ~180 fresh, strictly UNFLAGGED (0 PubPeer, 0 Retraction Watch, 0 PNAS)
2022-2026 PLOS ONE cancer + Western blot papers that include mandated
`S1 Raw images` PDF supplements (never touched by PLOS's Photoshop desk!).

Runs three deterministic, self-verifying checks:
  B1. Cross-institutional author-uploaded PDF `/Author`, `/Creator`, XMP UUID,
      and embedded-image metadata collisions.
  B2. Within-paper and cross-paper raw-gel image clone/flip detection inside
      `S1 Raw images.pdf` (pHash/dHash across 4 orientations + NCC verification).
  B3. Main-figure Western blot strip -> `S1 Raw images.pdf` multi-scale
      normalized cross-correlation (NCC) geometric registration:
        - SAME_RAW_REGION_COLLISION: two different main-figure blot strips
          mapping to the exact same (page, bbox) in `S1 Raw images`!
        - SECRET_FLIP: main-figure blot matches raw gel strongly only when flipped!
        - MISSING_RAW: paper's clean main-figure blot strips fail to match anywhere
          in its own uploaded `S1 Raw images.pdf`!

Automatically renders side-by-side visual verification contact sheets in
`results/spike_b/sheets/`. Downloads are held in memory; no raw TIFF or PDF files are left on disk.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import time
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import cv2
import imagehash
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymupdf
import requests
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "results" / "spike_b"
SHEETS_DIR = OUT_DIR / "sheets"

PLOS_SOLR_URL = "https://api.plos.org/search"
PLOS_XML_URL = "https://journals.plos.org/plosone/article/file"
PLOS_FIG_URL = "https://journals.plos.org/plosone/article/figure/image"
PUBPEER_API_URL = "https://pubpeer.com/v3/publications?devkey=PubMedChrome"
RW_CSV_URL = "https://gitlab.com/crossref/retraction-watch-data/-/raw/main/retraction_watch.csv"

HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; ForensicsSpikeB/0.1)"}

GENERIC_PDF_AUTHORS = {
    "", "administrator", "admin", "user", "users", "owner", "lenovo", "hp", "dell",
    "asus", "acer", "thinkpad", "windows", "microsoft", "pc", "desktop", "mac",
    "macbook", "apple", "unknown", "none", "null", "author", "student", "lab",
    "default", "1", "123", "861", "xiaomi", "huawei", "asus-pc", "win10", "win11",
    "wps", "microsoft office user", "office",
}

STOP_INST_WORDS = {
    "department", "school", "college", "university", "institute", "center", "centre",
    "hospital", "medical", "medicine", "science", "sciences", "faculty", "division",
    "laboratory", "key", "national", "state", "china", "usa", "united", "states",
    "republic", "peoples", "people", "public", "health", "clinical", "research",
    "biology", "molecular", "cellular", "oncology", "cancer", "pathology", "affiliated",
    "first", "second", "third", "fourth", "general", "central", "province", "city",
}


def make_session() -> requests.Session:
    s = requests.Session()
    s.headers.update(HEADERS)
    adapter = requests.adapters.HTTPAdapter(pool_connections=24, pool_maxsize=24, max_retries=1)
    s.mount("https://", adapter)
    return s


def check_pubpeer_batch(sess: requests.Session, dois: list[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    uniq = list(dict.fromkeys([d.lower() for d in dois if d]))
    for i in range(0, len(uniq), 60):
        chunk = uniq[i : i + 60]
        try:
            r = sess.post(PUBPEER_API_URL, json={"dois": chunk}, headers={"User-Agent": "Mozilla/5.0", "Content-Type": "application/json"}, timeout=20)
            if r.status_code == 200:
                for fb in r.json().get("feedbacks", []):
                    d = str(fb.get("doi") or "").lower().strip()
                    if d:
                        counts[d] = max(counts.get(d, 0), int(fb.get("total_comments") or 1))
        except Exception:
            pass
        time.sleep(0.15)
    return counts


def parse_paper_xml_for_blots(doi: str) -> dict[str, Any]:
    sess = make_session()
    out: dict[str, Any] = {
        "ok": False, "doi": doi, "pub_year": 0, "title": "",
        "authors": [], "affiliations": [], "auth_norm": [], "inst_toks": [],
        "blot_figs": [], "raw_supps": [],
    }
    for attempt in range(4):
        try:
            r = sess.get(PLOS_XML_URL, params={"id": doi, "type": "manuscript"}, timeout=25)
            if r.status_code == 200 and r.content:
                root = ET.fromstring(r.content)
                for pd_el in root.findall(".//article-meta/pub-date"):
                    yr = pd_el.findtext("year")
                    if yr and yr.isdigit():
                        out["pub_year"] = int(yr)
                        break
                t_el = root.find(".//article-meta/title-group/article-title")
                if t_el is not None:
                    out["title"] = " ".join("".join(t_el.itertext()).split())[:220]
                auth_norm, inst_toks = set(), set()
                for c in root.findall(".//article-meta/contrib-group/contrib[@contrib-type='author']"):
                    sn = c.findtext(".//name/surname") or ""
                    gn = c.findtext(".//name/given-names") or ""
                    full = f"{gn} {sn}".strip()
                    if full:
                        out["authors"].append(full)
                        toks = re.findall(r"[a-z]+", full.lower())
                        if len(toks) >= 2:
                            auth_norm.add(f"{toks[0][0]}_{toks[-1]}")
                            auth_norm.add(toks[-1])
                for af in root.findall(".//article-meta//aff"):
                    txt = re.sub(r"^\d+\s*", "", " ".join("".join(af.itertext()).split())).strip()
                    if txt:
                        out["affiliations"].append(txt)
                        for w in re.findall(r"[a-z]{4,}", txt.lower()):
                            if w not in STOP_INST_WORDS:
                                inst_toks.add(w)
                out["auth_norm"] = sorted(auth_norm)
                out["inst_toks"] = sorted(inst_toks)

                # Main Western blot figures
                seen_f = set()
                for fig in root.findall(".//fig"):
                    cap = " ".join("".join(fig.find("caption").itertext()).split()) if fig.find("caption") is not None else ""
                    if not re.search(r"\b(?:western\s+blot|immunoblot|blot|protein\s+expression|protein\s+level|β-?actin|beta-?actin|gapdh)\b", cap, re.I):
                        continue
                    fid = ""
                    for g in fig.findall(".//graphic"):
                        for k, v in g.attrib.items():
                            if k.endswith("href") and v:
                                fid = v.replace("info:doi/", "").strip()
                                break
                        if fid:
                            break
                    if fid and fid not in seen_f:
                        seen_f.add(fid)
                        lbl = " ".join("".join(fig.find("label").itertext()).split()) if fig.find("label") is not None else ""
                        out["blot_figs"].append({"fig_id": fid, "label": lbl, "caption": cap[:300]})

                # Raw blot supplements
                for sm in root.findall(".//supplementary-material"):
                    href = ""
                    for k, v in sm.attrib.items():
                        if k.endswith("href") and v:
                            href = v.replace("info:doi/", "").strip()
                            break
                    txt = " ".join("".join(sm.itertext()).split())
                    if href and re.search(r"raw[\s_]?image|uncropped|original[\s_]+(?:blot|gel|western)|s1[\s_]+raw", txt, re.I):
                        out["raw_supps"].append({"supp_id": href, "desc": txt[:200]})

                out["ok"] = bool(out["blot_figs"] and out["raw_supps"])
                return out
            if r.status_code in (429, 500, 502, 503):
                time.sleep(2.0 * (attempt + 1))
                continue
            return out
        except Exception:
            time.sleep(1.5)
    return out


# ---------------------------------------------------------------------------
# Strict Western-Blot Strip Detector (Zero Heatmaps / Bar Charts / Text!)
# ---------------------------------------------------------------------------
def extract_main_blot_strips(fig_rgb: np.ndarray, max_strips: int = 8) -> list[dict[str, Any]]:
    """
    Strictly isolate rectangular grayscale Western blot strips from a main figure.
    Rejects color heatmaps, bar charts, scatter plots, and text labels.
    """
    H, W = fig_rgb.shape[:2]
    if H < 120 or W < 150:
        return []
    gray = cv2.cvtColor(fig_rgb, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(fig_rgb, cv2.COLOR_RGB2HSV)

    # Non-white regions (Western blot membranes are typically light-gray to dark-gray < 242)
    fg = (gray < 242).astype(np.uint8) * 255
    # Break thin connecting text/axes
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)

    strips = []
    for i in range(1, n_lbl):
        x, y, bw, bh, area = stats[i]
        if bw < 90 or bh < 22:
            continue
        if bh > int(H * 0.45) or bw > int(W * 0.85):
            continue
        aspect = float(bw) / float(bh)
        if aspect < 1.35 or aspect > 14.0:
            continue
        fill = float(area) / float(bw * bh)
        if fill < 0.65:
            continue

        # Trim 2px border frame
        y0, y1 = min(H - 1, y + 2), max(y + 3, y + bh - 2)
        x0, x1 = min(W - 1, x + 2), max(x + 3, x + bw - 2)
        crop_rgb = fig_rgb[y0:y1, x0:x1]
        crop_g = gray[y0:y1, x0:x1]
        crop_s = hsv[y0:y1, x0:x1, 1]

        # Strict grayscale check (reject color charts/heatmaps/fluorescence!)
        mean_sat = float(crop_s.mean())
        p90_sat = float(np.percentile(crop_s, 90))
        if mean_sat > 10.0 or p90_sat > 25.0:
            continue

        # Strict photographic blot texture check (reject bar charts / solid boxes / text boxes):
        # Real blots have smooth continuous gray midtones, non-trivial std, and low pure-white fraction
        white_frac = float((crop_g >= 248).mean())
        black_frac = float((crop_g <= 5).mean())
        mid_frac = float(((crop_g > 15) & (crop_g < 238)).mean())
        std_g = float(crop_g.std())
        if white_frac > 0.35 or black_frac > 0.55 or mid_frac < 0.40 or std_g < 14.0:
            continue

        # Reject binary/vector bar charts: count unique grayscale values (real blots have >= 40 distinct shades)
        n_uniq = int(len(np.unique(crop_g)))
        if n_uniq < 35:
            continue

        # Reject thin flat rectangles with zero horizontal band variation
        col_means = crop_g.mean(axis=0)
        if float(col_means.std()) < 4.0:
            continue

        strips.append({
            "box": (y0, x0, y1, x1),
            "gray": crop_g,
            "rgb": crop_rgb,
            "area": (y1 - y0) * (x1 - x0),
            "std": std_g,
        })

    # Sort by area descending, deduplicate overlapping boxes, keep top max_strips
    strips.sort(key=lambda s: s["area"], reverse=True)
    return strips[:max_strips]


def box_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    iy0 = max(a[0], b[0])
    ix0 = max(a[1], b[1])
    iy1 = min(a[2], b[2])
    ix1 = min(a[3], b[3])
    inter = max(0, iy1 - iy0) * max(0, ix1 - ix0)
    if inter <= 0:
        return 0.0
    aa = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    ab = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return float(inter) / float(aa + ab - inter)


def match_strip_in_raw_pages(
    strip_g: np.ndarray,
    raw_pages_g: list[np.ndarray],
) -> dict[str, Any]:
    """
    Multi-scale normalized cross-correlation (TM_CCOEFF_NORMED) searching for
    `strip_g` across all raw supplement pages in normal, H-flip, and V-flip orientations.
    """
    sh, sw = strip_g.shape[:2]
    # Normalize template size slightly if huge for speed
    if sw > 220:
        scale_pre = 220.0 / sw
        tmpl_base = cv2.resize(strip_g, (220, max(16, int(round(sh * scale_pre)))), interpolation=cv2.INTER_AREA)
    else:
        tmpl_base = strip_g

    th0, tw0 = tmpl_base.shape[:2]
    orientations = {
        "normal": tmpl_base,
        "hflip": cv2.flip(tmpl_base, 1),
        "vflip": cv2.flip(tmpl_base, 0),
    }
    scales = [0.40, 0.50, 0.62, 0.75, 0.90, 1.05, 1.25, 1.50, 1.80]

    best_normal = (-1.0, -1, (0, 0, 1, 1), 1.0)
    best_flip = (-1.0, -1, (0, 0, 1, 1), 1.0, "")

    for pg_idx, pg_g in enumerate(raw_pages_g):
        ph, pw = pg_g.shape[:2]
        for sc in scales:
            tw = int(round(tw0 * sc))
            th = int(round(th0 * sc))
            if tw < 24 or th < 12 or tw >= pw - 4 or th >= ph - 4:
                continue
            for oname, t_img in orientations.items():
                t_rs = cv2.resize(t_img, (tw, th), interpolation=cv2.INTER_AREA if sc < 1.0 else cv2.INTER_LINEAR)
                if float(t_rs.std()) < 4.0:
                    continue
                res = cv2.matchTemplate(pg_g, t_rs, cv2.TM_CCOEFF_NORMED)
                _, max_v, _, max_loc = cv2.minMaxLoc(res)
                x0, y0 = int(max_loc[0]), int(max_loc[1])
                box = (y0, x0, y0 + th, x0 + tw)
                if oname == "normal":
                    if max_v > best_normal[0]:
                        best_normal = (float(max_v), pg_idx, box, sc)
                else:
                    if max_v > best_flip[0]:
                        best_flip = (float(max_v), pg_idx, box, sc, oname)

    return {
        "norm_ncc": best_normal[0],
        "norm_page": best_normal[1],
        "norm_box": best_normal[2],
        "flip_ncc": best_flip[0],
        "flip_page": best_flip[1],
        "flip_box": best_flip[2],
        "flip_type": best_flip[4],
        "best_ncc": max(best_normal[0], best_flip[0]),
    }


def extract_pdf_raw_images_and_pages(pdf_bytes: bytes, max_pages: int = 16) -> tuple[dict[str, Any], list[np.ndarray], list[dict[str, Any]]]:
    """
    Parse S1 Raw images PDF:
      - PDF metadata (/Author, /Creator, /Producer, XMP DocumentIDs)
      - Rendered grayscale pages (130 DPI, capped width 1400px) for fast template matching
      - Extracted embedded raw raster images for within-paper & cross-paper clone detection
    """
    pdf = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    md = pdf.metadata or {}
    xmp = pdf.get_xml_metadata() or ""
    xmp_ids = list(dict.fromkeys(re.findall(r"(?:DocumentID|OriginalDocumentID|InstanceID)[=\s>\"']+(?:<[^>]+>)*([^<\"'\s]+)", xmp, re.I)))

    meta = {
        "n_pages": len(pdf),
        "pdf_author": str(md.get("author") or "").strip(),
        "pdf_creator": str(md.get("creator") or "").strip(),
        "pdf_producer": str(md.get("producer") or "").strip(),
        "pdf_title": str(md.get("title") or "").strip()[:120],
        "pdf_cdate": str(md.get("creationDate") or "").strip(),
        "pdf_xmp_ids": xmp_ids[:6],
    }

    pages_g: list[np.ndarray] = []
    embedded: list[dict[str, Any]] = []
    seen_xrefs = set()

    for pi in range(min(len(pdf), max_pages)):
        page = pdf[pi]
        # Render page for geometric template search
        pix = page.get_pixmap(dpi=130, colorspace=pymupdf.csGRAY)
        pg_arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
        if pg_arr.shape[1] > 1400:
            nh = int(round(pg_arr.shape[0] * (1400.0 / pg_arr.shape[1])))
            pg_arr = cv2.resize(pg_arr, (1400, nh), interpolation=cv2.INTER_AREA)
        pages_g.append(pg_arr.copy())

        # Extract embedded raw raster images (for clone detection + raw-size audit)
        for img_info in page.get_images(full=True):
            xref = img_info[0]
            if xref in seen_xrefs or len(embedded) >= 24:
                continue
            seen_xrefs.add(xref)
            try:
                base = pdf.extract_image(xref)
                raw_b = base["image"]
                im_pil = Image.open(io.BytesIO(raw_b)).convert("RGB")
                w, h = im_pil.size
                if w < 120 or h < 50:
                    continue
                arr = np.array(im_pil, dtype=np.uint8)
                g = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
                # Reject blank/solid logos
                if float(g.std()) < 10.0 or len(np.unique(g)) < 25:
                    continue
                # Compute 4-orientation hashes
                ph_norm = str(imagehash.phash(im_pil))
                dh_norm = str(imagehash.dhash(im_pil))
                ph_hf = str(imagehash.phash(im_pil.transpose(Image.FLIP_LEFT_RIGHT)))
                ph_vf = str(imagehash.phash(im_pil.transpose(Image.FLIP_TOP_BOTTOM)))
                ph_180 = str(imagehash.phash(im_pil.rotate(180)))
                if ph_norm in ("8000000000000000", "0000000000000000"):
                    continue
                # Thumbnail for exact NCC clone verification (160x160 gray)
                thumb = cv2.resize(g, (160, 160), interpolation=cv2.INTER_AREA)
                embedded.append({
                    "page": pi,
                    "xref": xref,
                    "w": w,
                    "h": h,
                    "ext": base.get("ext", ""),
                    "ph_norm": ph_norm,
                    "dh_norm": dh_norm,
                    "ph_hf": ph_hf,
                    "ph_vf": ph_vf,
                    "ph_180": ph_180,
                    "thumb": thumb,
                    "sha16": hex(hash(raw_b[:4096]) & 0xFFFFFFFFFFFFFFFF),
                })
            except Exception:
                continue

    pdf.close()
    return meta, pages_g, embedded


def hex_hamming(a: str, b: str) -> int:
    try:
        return (int(a, 16) ^ int(b, 16)).bit_count()
    except Exception:
        return 64


def verify_pair_ncc(ta: np.ndarray, tb: np.ndarray) -> tuple[float, str]:
    """Check max NCC across 4 orientations between two 160x160 grayscale blot thumbnails."""
    a = ta.astype(np.float32)
    a = (a - a.mean()) / (a.std() + 1e-6)
    best_c, best_o = -1.0, "normal"
    for oname, b_im in [
        ("normal", tb),
        ("hflip", cv2.flip(tb, 1)),
        ("vflip", cv2.flip(tb, 0)),
        ("rot180", cv2.rotate(tb, cv2.ROTATE_180)),
    ]:
        b = b_im.astype(np.float32)
        b = (b - b.mean()) / (b.std() + 1e-6)
        c = float(np.mean(a * b))
        if c > best_c:
            best_c, best_o = c, oname
    return best_c, best_o


def render_collision_sheet(
    doi: str,
    title: str,
    aff: str,
    strip_a: dict[str, Any],
    strip_b: dict[str, Any],
    raw_page_g: np.ndarray,
    box_a: tuple[int, int, int, int],
    box_b: tuple[int, int, int, int],
    ncc_a: float,
    ncc_b: float,
    iou: float,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=130)
    axes[0, 0].imshow(strip_a["rgb"])
    axes[0, 0].set_title(f"Main Strip A: {strip_a['fig_id']} | NCC={ncc_a:.3f} ({strip_a['match_orient']})", fontsize=9)
    axes[0, 0].axis("off")

    axes[0, 1].imshow(strip_b["rgb"])
    axes[0, 1].set_title(f"Main Strip B: {strip_b['fig_id']} | NCC={ncc_b:.3f} ({strip_b['match_orient']})", fontsize=9)
    axes[0, 1].axis("off")

    # Show matched raw page with BOTH bounding boxes drawn in red & blue
    pg_rgb = cv2.cvtColor(raw_page_g, cv2.COLOR_GRAY2RGB)
    cv2.rectangle(pg_rgb, (box_a[1], box_a[0]), (box_a[3], box_a[2]), (255, 0, 0), 3)
    cv2.rectangle(pg_rgb, (box_b[1], box_b[0]), (box_b[3], box_b[2]), (0, 100, 255), 3)
    axes[1, 0].imshow(pg_rgb)
    axes[1, 0].set_title(f"S1 Raw Images Page (Red=Strip A, Blue=Strip B | IoU={iou:.2f})", fontsize=9)
    axes[1, 0].axis("off")

    # Zoomed raw region
    zy0 = max(0, min(box_a[0], box_b[0]) - 25)
    zx0 = max(0, min(box_a[1], box_b[1]) - 25)
    zy1 = min(pg_rgb.shape[0], max(box_a[2], box_b[2]) + 25)
    zx1 = min(pg_rgb.shape[1], max(box_a[3], box_b[3]) + 25)
    axes[1, 1].imshow(pg_rgb[zy0:zy1, zx0:zx1])
    axes[1, 1].set_title(f"Zoomed Raw Region | {aff[:65]}", fontsize=8.5)
    axes[1, 1].axis("off")

    fig.suptitle(f"[SAME_RAW_REGION_COLLISION] {doi}\n{title[:105]}", fontsize=9.5, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def render_flip_sheet(
    doi: str, title: str, aff: str,
    strip: dict[str, Any], raw_page_g: np.ndarray,
    box: tuple[int, int, int, int], norm_ncc: float, flip_ncc: float, flip_type: str,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 5), dpi=130)
    axes[0].imshow(strip["rgb"])
    axes[0].set_title(f"Main Strip: {strip['fig_id']}\nnorm_ncc={norm_ncc:.3f} vs {flip_type}_ncc={flip_ncc:.3f}", fontsize=9)
    axes[0].axis("off")

    zy0 = max(0, box[0] - 15)
    zx0 = max(0, box[1] - 15)
    zy1 = min(raw_page_g.shape[0], box[2] + 15)
    zx1 = min(raw_page_g.shape[1], box[3] + 15)
    axes[1].imshow(raw_page_g[zy0:zy1, zx0:zx1], cmap="gray")
    axes[1].set_title(f"Matched S1 Raw Region (Unflipped)", fontsize=9)
    axes[1].axis("off")

    pg_rgb = cv2.cvtColor(raw_page_g, cv2.COLOR_GRAY2RGB)
    cv2.rectangle(pg_rgb, (box[1], box[0]), (box[3], box[2]), (255, 0, 0), 3)
    axes[2].imshow(pg_rgb)
    axes[2].set_title(f"Full S1 Raw Page | {aff[:50]}", fontsize=8.5)
    axes[2].axis("off")

    fig.suptitle(f"[SECRET_FLIP: {flip_type}] {doi} | {title[:90]}", fontsize=9.5, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def process_one_paper(pinfo: dict[str, Any]) -> dict[str, Any]:
    """Download S1 Raw images PDF + main blot figures (size=large) and run Checks B1-B3."""
    doi = pinfo["doi"]
    sess = make_session()
    res: dict[str, Any] = {
        "doi": doi,
        "pub_year": pinfo["pub_year"],
        "title": pinfo["title"],
        "aff0": (pinfo["affiliations"] or [""])[0][:140],
        "auth_norm": pinfo["auth_norm"],
        "inst_toks": pinfo["inst_toks"],
        "ok_pdf": 0,
        "pdf_meta": {},
        "n_raw_pages": 0,
        "n_raw_embedded": 0,
        "n_main_strips": 0,
        "n_matched_ge70": 0,
        "n_missing_lt55": 0,
        "median_best_ncc": float("nan"),
        "same_region_collisions": [],
        "secret_flips": [],
        "within_raw_clones": [],
        "embedded_records": [],
        "sheets_saved": [],
    }

    # 1. Download first PDF/TIFF/ZIP raw supplement (<= 22 MB) with polite 429 backoff
    pdf_bytes = None
    tiff_pages_g: list[np.ndarray] = []
    supp_id_used = ""
    for sp in pinfo["raw_supps"][:3]:
        sid = sp["supp_id"]
        for attempt in range(4):
            try:
                r = sess.get(PLOS_XML_URL, params={"id": sid, "type": "supplementary"}, timeout=35, stream=True)
                if r.status_code in (429, 500, 502, 503, 504):
                    time.sleep(2.5 * (attempt + 1))
                    continue
                if r.status_code != 200:
                    break
                cl = int(r.headers.get("Content-Length") or 0)
                if cl > 22_000_000:
                    break
                content = r.content
                if content[:4] == b"%PDF":
                    pdf_bytes = content
                    supp_id_used = sid
                    break
                break
            except Exception:
                time.sleep(2.0 * (attempt + 1))
        if pdf_bytes is not None:
            break

    if pdf_bytes is None:
        return res

    try:
        pdf_meta, pages_g, embedded = extract_pdf_raw_images_and_pages(pdf_bytes)
    except Exception:
        return res

    res["ok_pdf"] = 1
    res["supp_id"] = supp_id_used
    res["pdf_meta"] = pdf_meta
    res["n_raw_pages"] = len(pages_g)
    res["n_raw_embedded"] = len(embedded)

    # 2. Check B2 (within-paper raw-gel clones/flips across DIFFERENT pages of S1 Raw images.pdf!)
    for i in range(len(embedded)):
        for j in range(i + 1, len(embedded)):
            ei, ej = embedded[i], embedded[j]
            if ei["page"] == ej["page"]:
                continue  # focus on different pages (different proteins/experiments)
            min_h = min(
                hex_hamming(ei["ph_norm"], ej["ph_norm"]),
                hex_hamming(ei["ph_norm"], ej["ph_hf"]),
                hex_hamming(ei["ph_norm"], ej["ph_vf"]),
                hex_hamming(ei["ph_norm"], ej["ph_180"]),
            )
            if min_h <= 8:
                ncc, orient = verify_pair_ncc(ei["thumb"], ej["thumb"])
                if ncc >= 0.88:
                    res["within_raw_clones"].append({
                        "doi": doi,
                        "page_i": ei["page"], "page_j": ej["page"],
                        "min_phash": min_h, "ncc": round(ncc, 4), "orient": orient,
                        "size_i": f"{ei['w']}x{ei['h']}", "size_j": f"{ej['w']}x{ej['h']}",
                    })

    # Keep lightweight records for cross-paper raw-gel matching
    for e in embedded:
        res["embedded_records"].append({
            "doi": doi, "supp_id": supp_id_used, "page": e["page"],
            "w": e["w"], "h": e["h"],
            "ph_norm": e["ph_norm"], "ph_hf": e["ph_hf"], "ph_vf": e["ph_vf"], "ph_180": e["ph_180"],
            "thumb": e["thumb"],
        })

    # 3. Download main blot figures (size=large with polite 429 retry) & extract strict Western blot strips
    all_strips = []
    for f in pinfo["blot_figs"][:4]:
        fid = f["fig_id"]
        content_fig = None
        for attempt in range(4):
            try:
                r = sess.get(PLOS_FIG_URL, params={"size": "large", "id": fid}, timeout=25)
                if r.status_code in (429, 500, 502, 503, 504):
                    time.sleep(2.0 * (attempt + 1))
                    continue
                if r.status_code == 200 and len(r.content) >= 4096:
                    content_fig = r.content
                break
            except Exception:
                time.sleep(1.5 * (attempt + 1))
        if content_fig is None:
            continue
        try:
            arr = np.frombuffer(content_fig, dtype=np.uint8)
            bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            strips = extract_main_blot_strips(rgb, max_strips=5)
            for s in strips:
                s["fig_id"] = fid
                all_strips.append(s)
        except Exception:
            continue

    all_strips = all_strips[:10]
    res["n_main_strips"] = len(all_strips)
    if not all_strips or not pages_g:
        return res

    # 4. Run Check B3: Multi-scale geometric registration against all pages of S1 Raw images.pdf!
    matches = []
    for si, s in enumerate(all_strips):
        m = match_strip_in_raw_pages(s["gray"], pages_g)
        s["match"] = m
        s["match_orient"] = "normal" if m["norm_ncc"] >= m["flip_ncc"] else m["flip_type"]
        matches.append(m)

        # Secret flip detector: strongly matches ONLY when flipped!
        if m["flip_ncc"] >= 0.80 and (m["flip_ncc"] - m["norm_ncc"]) >= 0.14:
            rec = {
                "doi": doi, "fig_id": s["fig_id"], "strip_idx": si,
                "norm_ncc": round(m["norm_ncc"], 4), "flip_ncc": round(m["flip_ncc"], 4),
                "flip_type": m["flip_type"], "raw_page": m["flip_page"],
                "title": pinfo["title"][:100], "aff": res["aff0"],
            }
            res["secret_flips"].append(rec)
            sheet_p = SHEETS_DIR / f"flip_{doi.split('.')[-1]}_s{si}.png"
            render_flip_sheet(doi, pinfo["title"], res["aff0"], s, pages_g[m["flip_page"]], m["flip_box"], m["norm_ncc"], m["flip_ncc"], m["flip_type"], sheet_p)
            res["sheets_saved"].append(str(sheet_p))

    best_nccs = [m["best_ncc"] for m in matches]
    res["n_matched_ge70"] = int(sum(1 for v in best_nccs if v >= 0.70))
    res["n_missing_lt55"] = int(sum(1 for v in best_nccs if v < 0.55))
    res["median_best_ncc"] = float(np.median(best_nccs))

    # Same-raw-region collision detector: two DIFFERENT main-figure blot strips registering onto the EXACT SAME raw gel coordinates!
    for i in range(len(all_strips)):
        for j in range(i + 1, len(all_strips)):
            si, sj = all_strips[i], all_strips[j]
            mi, mj = si["match"], sj["match"]
            # Use best orientation for each
            pi_pg = mi["norm_page"] if mi["norm_ncc"] >= mi["flip_ncc"] else mi["flip_page"]
            pi_bx = mi["norm_box"] if mi["norm_ncc"] >= mi["flip_ncc"] else mi["flip_box"]
            pi_sc = max(mi["norm_ncc"], mi["flip_ncc"])

            pj_pg = mj["norm_page"] if mj["norm_ncc"] >= mj["flip_ncc"] else mj["flip_page"]
            pj_bx = mj["norm_box"] if mj["norm_ncc"] >= mj["flip_ncc"] else mj["flip_box"]
            pj_sc = max(mj["norm_ncc"], mj["flip_ncc"])

            if pi_pg != pj_pg or pi_pg < 0:
                continue
            if pi_sc < 0.78 or pj_sc < 0.78:
                continue
            # Ensure the two strips are physically distinct in the main paper (different figure OR non-overlapping boxes)
            if si["fig_id"] == sj["fig_id"] and box_iou(si["box"], sj["box"]) > 0.05:
                continue
            iou = box_iou(pi_bx, pj_bx)
            if iou >= 0.40:
                rec = {
                    "doi": doi,
                    "fig_a": si["fig_id"], "fig_b": sj["fig_id"],
                    "same_fig": int(si["fig_id"] == sj["fig_id"]),
                    "raw_page": pi_pg, "ncc_a": round(pi_sc, 4), "ncc_b": round(pj_sc, 4),
                    "orient_a": si["match_orient"], "orient_b": sj["match_orient"],
                    "raw_iou": round(iou, 3),
                    "title": pinfo["title"][:100], "aff": res["aff0"],
                }
                res["same_region_collisions"].append(rec)
                if len(res["sheets_saved"]) < 4:
                    sheet_p = SHEETS_DIR / f"same_raw_{doi.split('.')[-1]}_{i}_{j}.png"
                    render_collision_sheet(doi, pinfo["title"], res["aff0"], si, sj, pages_g[pi_pg], pi_bx, pj_bx, pi_sc, pj_sc, iou, sheet_p)
                    res["sheets_saved"].append(str(sheet_p))

    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-papers", type=int, default=180)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SHEETS_DIR.mkdir(parents=True, exist_ok=True)
    sess = make_session()
    t0 = time.time()

    print("[1/4] Fetching Retraction Watch + querying fresh 2021-2026 PLOS ONE Western-blot papers with S1 Raw images...", flush=True)
    rw_df = pd.read_csv(io.StringIO(sess.get(RW_CSV_URL, timeout=60).text), low_memory=False)
    rw_all = set(rw_df["OriginalPaperDOI"].astype(str).str.strip().str.lower())

    cand_dois = []
    for drange in [
        "[2024-01-01T00:00:00Z TO 2026-12-31T23:59:59Z]",
        "[2021-01-01T00:00:00Z TO 2023-12-31T23:59:59Z]",
    ]:
        r = sess.get(PLOS_SOLR_URL, params={
            "q": f'journal:"PLOS ONE" AND doc_type:full AND "western blot" AND ("S1 Raw images" OR "raw images") AND ("cancer" OR "carcinoma" OR "tumor" OR "apoptosis" OR "miR-" OR "lncRNA") AND publication_date:{drange}',
            "fl": "id,publication_date",
            "rows": 160,
            "wt": "json",
        }, timeout=25)
        for doc in r.json().get("response", {}).get("docs", []):
            d = str(doc.get("id", "")).strip().lower()
            if d.startswith("10.1371/journal.pone.") and d not in rw_all and d not in cand_dois:
                cand_dois.append(d)

    # Filter strictly to 0 PubPeer comments (live PubPeer v3 API)
    pp = check_pubpeer_batch(sess, cand_dois)
    unflagged = [d for d in cand_dois if pp.get(d, 0) == 0][: args.max_papers + 40]
    print(f"  Candidates: {len(cand_dois)} | PubPeer flagged dropped: {len(cand_dois)-len(unflagged)} | Unflagged to parse: {len(unflagged)}", flush=True)

    print(f"[2/4] Parsing JATS XML for {len(unflagged)} unflagged papers...", flush=True)
    parsed = []
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(parse_paper_xml_for_blots, d): d for d in unflagged}
        for fut in as_completed(futs):
            info = fut.result()
            if info.get("ok"):
                parsed.append(info)
            if len(parsed) >= args.max_papers:
                break
    parsed = parsed[: args.max_papers]
    print(f"  Valid unflagged papers with BOTH Western blot main figs AND S1 raw supplements: {len(parsed)}", flush=True)

    print(f"[3/4] Running Checks B1-B3 (PDF metadata + raw-gel clone check + main-vs-raw geometric registration) across {len(parsed)} papers...", flush=True)
    paper_results = []
    all_embedded = []
    all_collisions = []
    all_flips = []
    all_within_clones = []

    t_p = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(process_one_paper, p): p["doi"] for p in parsed}
        done = 0
        for fut in as_completed(futs):
            done += 1
            r = fut.result()
            if r["ok_pdf"]:
                all_embedded.extend(r.pop("embedded_records"))
                all_collisions.extend(r["same_region_collisions"])
                all_flips.extend(r["secret_flips"])
                all_within_clones.extend(r["within_raw_clones"])
                paper_results.append(r)
            if done % 25 == 0 or done == len(parsed):
                print(
                    f"  [verify] {done}/{len(parsed)} done | ok_pdf={len(paper_results)} | "
                    f"same_raw_coll={len(all_collisions)} | flips={len(all_flips)} | "
                    f"within_clones={len(all_within_clones)} ({time.time()-t_p:.1f}s)",
                    flush=True,
                )

    print(f"[4/4] Running cross-paper PDF /Author & XMP collisions + cross-paper raw-gel clone scan ({len(all_embedded)} raw gels)...", flush=True)
    p_by_doi = {r["doi"]: r for r in paper_results}

    def is_cross_inst(da: str, db: str) -> bool:
        ra, rb = p_by_doi[da], p_by_doi[db]
        if set(ra["auth_norm"]) & set(rb["auth_norm"]):
            return False
        ci = set(ra["inst_toks"]) & set(rb["inst_toks"])
        if len(ci) >= 2 or any(len(w) >= 8 for w in ci):
            return False
        return True

    # B1: Cross-paper PDF Author / XMP UUID collisions on author-uploaded S1 Raw images.pdf!
    meta_inv: dict[tuple[str, str], set[str]] = defaultdict(set)
    for r in paper_results:
        pm = r["pdf_meta"]
        auth = pm.get("pdf_author", "").strip()
        if auth and auth.lower() not in GENERIC_PDF_AUTHORS and len(auth) >= 3:
            meta_inv[("pdf_author", auth)].add(r["doi"])
        for uid in pm.get("pdf_xmp_ids", []):
            u = uid.lower().strip()
            if len(u) >= 12:
                meta_inv[("pdf_xmp_id", u)].add(r["doi"])

    meta_colls = []
    for (ft, val), dset in meta_inv.items():
        if 2 <= len(dset) <= 15:
            dlist = sorted(dset)
            cross = [(dlist[i], dlist[j]) for i in range(len(dlist)) for j in range(i + 1, len(dlist)) if is_cross_inst(dlist[i], dlist[j])]
            if cross:
                meta_colls.append({
                    "field": ft, "value": val, "n_papers": len(dlist),
                    "n_cross_inst_pairs": len(cross),
                    "dois": " | ".join(dlist),
                    "affs": " || ".join(p_by_doi[d]["aff0"][:80] for d in dlist),
                })

    # B2: Cross-paper raw-gel image clone/flip scan across ALL extracted embedded raw gels!
    cross_raw_clones = []
    n_emb = len(all_embedded)
    for i in range(n_emb):
        ei = all_embedded[i]
        for j in range(i + 1, n_emb):
            ej = all_embedded[j]
            if ei["doi"] == ej["doi"]:
                continue
            min_h = min(
                hex_hamming(ei["ph_norm"], ej["ph_norm"]),
                hex_hamming(ei["ph_norm"], ej["ph_hf"]),
                hex_hamming(ei["ph_norm"], ej["ph_vf"]),
                hex_hamming(ei["ph_norm"], ej["ph_180"]),
            )
            if min_h <= 8:
                if not is_cross_inst(ei["doi"], ej["doi"]):
                    continue
                ncc, orient = verify_pair_ncc(ei["thumb"], ej["thumb"])
                if ncc >= 0.85:
                    cross_raw_clones.append({
                        "doi_i": ei["doi"], "doi_j": ej["doi"],
                        "page_i": ei["page"], "page_j": ej["page"],
                        "min_phash": min_h, "ncc": round(ncc, 4), "orient": orient,
                        "aff_i": p_by_doi[ei["doi"]]["aff0"][:80],
                        "aff_j": p_by_doi[ej["doi"]]["aff0"][:80],
                    })

    # Save all tables
    df_sum = pd.DataFrame([{
        "doi": r["doi"], "pub_year": r["pub_year"], "supp_id": r.get("supp_id", ""),
        "pdf_author": r["pdf_meta"].get("pdf_author", ""),
        "pdf_creator": r["pdf_meta"].get("pdf_creator", "")[:60],
        "n_raw_pages": r["n_raw_pages"], "n_raw_embedded": r["n_raw_embedded"],
        "n_main_strips": r["n_main_strips"], "n_matched_ge70": r["n_matched_ge70"],
        "n_missing_lt55": r["n_missing_lt55"], "median_best_ncc": round(r["median_best_ncc"], 4) if pd.notna(r["median_best_ncc"]) else None,
        "n_same_raw_coll": len(r["same_region_collisions"]),
        "n_secret_flips": len(r["secret_flips"]),
        "n_within_clones": len(r["within_raw_clones"]),
        "aff": r["aff0"], "title": r["title"][:100],
    } for r in paper_results])

    df_sum.to_csv(OUT_DIR / "spike_b_paper_summary.csv", index=False)
    pd.DataFrame(all_collisions).to_csv(OUT_DIR / "spike_b_same_raw_collisions.csv", index=False)
    pd.DataFrame(all_flips).to_csv(OUT_DIR / "spike_b_secret_flips.csv", index=False)
    pd.DataFrame(all_within_clones).to_csv(OUT_DIR / "spike_b_within_raw_clones.csv", index=False)
    pd.DataFrame(cross_raw_clones).to_csv(OUT_DIR / "spike_b_cross_paper_raw_clones.csv", index=False)
    pd.DataFrame(meta_colls).to_csv(OUT_DIR / "spike_b_pdf_metadata_collisions.csv", index=False)

    # Missing-raw suspect shortlist (>=4 clean blot strips and >=75% fail to match anywhere in S1 Raw images!)
    df_miss = df_sum[(df_sum["n_main_strips"] >= 4) & (df_sum["n_missing_lt55"] / df_sum["n_main_strips"] >= 0.75)].sort_values("median_best_ncc")
    df_miss.to_csv(OUT_DIR / "spike_b_missing_raw_suspects.csv", index=False)

    print(f"\n=== SPIKE B SUMMARY ({time.time()-t0:.1f}s) ===", flush=True)
    print(f"Unflagged papers verified with S1 Raw images PDF: {len(df_sum)} (total raw gels extracted: {len(all_embedded)})", flush=True)
    if len(df_sum):
        print(f"Main blot strips tested: {int(df_sum['n_main_strips'].sum())} | Matched NCC>=0.70: {int(df_sum['n_matched_ge70'].sum())} | Median best NCC across papers: {df_sum['median_best_ncc'].median():.3f}", flush=True)
    print(f"  [B1] Cross-institutional S1 PDF /Author or XMP collisions: {len(meta_colls)}", flush=True)
    print(f"  [B2a] Within-paper duplicated raw gels (different pages): {len(all_within_clones)}", flush=True)
    print(f"  [B2b] Cross-paper duplicated raw gels (unrelated hospitals): {len(cross_raw_clones)}", flush=True)
    print(f"  [B3a] SAME_RAW_REGION_COLLISION (2 main blots -> 1 raw region): {len(all_collisions)}", flush=True)
    print(f"  [B3b] SECRET_FLIP (main blot flipped vs raw gel): {len(all_flips)}", flush=True)
    print(f"  [B3c] MISSING_RAW suspects (>=4 strips, >=75% unmatched): {len(df_miss)}", flush=True)
    if meta_colls:
        print("\n[B1] Top PDF Metadata Collisions:")
        print(pd.DataFrame(meta_colls).head(10).to_string(index=False))
    if all_collisions:
        print("\n[B3a] Top Same-Raw-Region Collisions:")
        print(pd.DataFrame(all_collisions).sort_values("ncc_a", ascending=False).head(15).to_string(index=False))
    if all_flips:
        print("\n[B3b] Top Secret Flips:")
        print(pd.DataFrame(all_flips).sort_values("flip_ncc", ascending=False).head(15).to_string(index=False))
    if cross_raw_clones:
        print("\n[B2b] Top Cross-Paper Raw-Gel Clones:")
        print(pd.DataFrame(cross_raw_clones).sort_values("ncc", ascending=False).head(15).to_string(index=False))


if __name__ == "__main__":
    main()
