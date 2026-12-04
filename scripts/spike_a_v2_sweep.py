#!/usr/bin/env python3
"""
Spike A v2: Fixed Cross-Paper Adobe XMP Provenance & DocumentAncestors Sweep.

Fixes every defect found during adversarial review of the initial XMP prototype:
  1. Exact TIFF IFD0 tag-700 (XMP) offset/length parser: issues a surgical follow-up
     HTTP Range request whenever XMP extends past the initial 32 KB window (or when
     IFD0 sits at the tail of the TIFF), eliminating silent truncation of large
     multi-paper ancestor hubs.
  2. All figures per paper (`.g001`..`.g015`, stopping on first 404), not just g001-g003.
  3. Unified role-agnostic, prefix-stripped, hyphen-stripped UUID index across
     DocumentID, OriginalDocumentID, stRef:documentID, stRef:originalDocumentID,
     and photoshop:DocumentAncestors (so DocumentID -> Ancestor links always collide).
  4. Strict full-name + non-common-surname author overlap check (never bare "Liu").
  5. Explicit separation of author CreateDate/software/timezone vs PLOS production
     `+05:30` batch re-saves, plus true denominator tracking (papers with surviving
     author XMP and papers with parseable DocumentAncestors).
  6. Separate positive-control reporting (Retraction Watch + PNAS-SD02 paper-mill
     papers) and explicit PubPeer error tracking (-1 on API error vs 0 verified).
"""

from __future__ import annotations

import argparse
import datetime
import io
import json
import random
import re
import struct
import threading
import time
import uuid
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pandas as pd
import requests

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "results" / "spike_a_v2"

PLOS_SOLR_URL = "https://api.plos.org/search"
PLOS_XML_URL = "https://journals.plos.org/plosone/article/file"
PLOS_FIG_URL = "https://journals.plos.org/plosone/article/figure/image"
PUBPEER_API_URL = "https://pubpeer.com/v3/publications?devkey=PubMedChrome"
PNAS_SD02_URL = "https://pmc-oa-opendata.s3.amazonaws.com/PMC12358853.1/pnas.2420092122.sd02.xlsx"
RW_CSV_URL = "https://gitlab.com/crossref/retraction-watch-data/-/raw/main/retraction_watch.csv"

HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; ForensicsSpikeAv2/0.2)"}

# Normalized (lowercase, prefix-stripped, hyphen-stripped) universal software template UUIDs
KNOWN_DEFAULT_UUIDS = {
    "5d20892493bfdb11914a8590d31508c8",   # Adobe Illustrator Basic RGB default (Dec 2006)
    "65e6390686cf11dba6e2d887ceacb407",  # Adobe Illustrator Print default (Dec 2006)
    "9e3e5c9a8c81db118734db58fdde4ba7",  # Adobe Illustrator CMYK/Web default (Dec 2006)
    "faf5bdd5ba3d11daad31d33d75182f1b",  # Windows Photo Gallery default (2006)
    "01801174072068118c14972362a67d04",  # Common Illustrator CS template
}

ANCHOR_MASTER_0250603 = "0180117407206811822ab4a9b591d3a4"

STOP_INST_WORDS = {
    "department", "school", "college", "university", "institute", "center", "centre",
    "hospital", "medical", "medicine", "science", "sciences", "faculty", "division",
    "laboratory", "key", "national", "state", "china", "usa", "united", "states",
    "republic", "peoples", "people", "public", "health", "clinical", "research",
    "biology", "molecular", "cellular", "oncology", "cancer", "pathology", "affiliated",
    "first", "second", "third", "fourth", "general", "central", "province", "city",
    "academy", "chinese", "ministry", "education", "provincial", "municipal", "surgery",
    "internal", "pediatrics", "neurology", "cardiology", "pharmacology", "biochemistry",
    "genetics", "immunology", "microbiology", "biomedical", "engineering", "technology",
}

RE_ORIG_DOC = re.compile(r"(?:xmpMM:OriginalDocumentID|stRef:originalDocumentID)[=\s>\"']+(?:<[^>]+>)*([^<\"'\s]+)", re.I)
RE_DOC_ID = re.compile(r"(?:xmpMM:DocumentID|stRef:documentID)[=\s>\"']+(?:<[^>]+>)*([^<\"'\s]+)", re.I)
RE_ANCESTOR_BLOCK = re.compile(r"<photoshop:DocumentAncestors>.*?</photoshop:DocumentAncestors>", re.S | re.I)
RE_RDF_LI = re.compile(r"<rdf:li[^>]*>([^<]+)</rdf:li>", re.I)
RE_CREATE_DATE = re.compile(r"xmp:CreateDate[=\s>\"']+([^<\"'\s]+)", re.I)
RE_MODIFY_DATE = re.compile(r"xmp:ModifyDate[=\s>\"']+([^<\"'\s]+)", re.I)
RE_CREATOR_TOOL = re.compile(r"xmp:CreatorTool[=\s>\"']+([^<\"']+)", re.I)
RE_HISTORY_ITEM = re.compile(
    r"<rdf:li[^>]*parseType=\"Resource\"[^>]*>(.*?)</rdf:li>", re.S | re.I
)
RE_STEVT_ACTION = re.compile(r"stEvt:action[=\s>\"']+([^<\"'\s]+)", re.I)
RE_STEVT_WHEN = re.compile(r"stEvt:when[=\s>\"']+([^<\"'\s]+)", re.I)
RE_STEVT_AGENT = re.compile(r"stEvt:softwareAgent[=\s>\"']+([^<\"']+)", re.I)

_TLS = threading.local()


def get_session() -> requests.Session:
    s = getattr(_TLS, "sess", None)
    if s is None:
        s = requests.Session()
        s.headers.update(HEADERS)
        adapter = requests.adapters.HTTPAdapter(pool_connections=16, pool_maxsize=16, max_retries=0)
        s.mount("https://", adapter)
        _TLS.sess = s
    return s


def norm_uid(raw: str) -> str:
    s = raw.strip().lower()
    s = re.sub(r"^(?:xmp\.did:|xmp\.iid:|adobe:docid:photoshop:|uuid:)", "", s)
    s = s.replace("-", "")
    return s


def decode_ms_uuidv1_year(norm_hex: str) -> tuple[int | None, str]:
    """Decode Windows little-endian CoCreateGuid / RFC-4122 big-endian v1 timestamp if valid."""
    if not re.fullmatch(r"[0-9a-f]{32}", norm_hex):
        return None, ""
    epoch = datetime.datetime(1582, 10, 15, tzinfo=datetime.timezone.utc)
    # Try Windows little-endian first (Photoshop Windows & Illustrator templates)
    for mode in ("le", "be"):
        try:
            u = uuid.UUID(bytes_le=bytes.fromhex(norm_hex)) if mode == "le" else uuid.UUID(hex=norm_hex)
            if u.version == 1:
                ts = epoch + datetime.timedelta(microseconds=u.time / 10)
                if 1995 <= ts.year <= 2030:
                    return ts.year, ts.strftime("%Y-%m-%dT%H:%M:%SZ")
        except Exception:
            pass
    return None, ""


def locate_tiff_xmp_tag(head: bytes, sess: requests.Session, final_url: str) -> tuple[int, int, str]:
    """
    Parse TIFF IFD0 to locate Tag 700 (0x02BC, XMP).
    Returns (xmp_offset, xmp_length, note).
    If IFD0 itself is past `len(head)`, fetches IFD0 via a small Range request.
    """
    if len(head) < 8:
        return -1, 0, "short"
    magic = head[:4]
    if magic == b"II*\x00":
        endian = "<"
    elif magic == b"MM\x00*":
        endian = ">"
    else:
        return -1, 0, "not_tiff"

    ifd0_off = struct.unpack(endian + "I", head[4:8])[0]
    if ifd0_off == 0:
        return -1, 0, "no_ifd0"

    if ifd0_off + 2 <= len(head):
        ifd_buf = head
        base_off = 0
    else:
        # Tail IFD0: fetch 4 KB starting at ifd0_off
        try:
            r = sess.get(final_url, headers={**HEADERS, "Range": f"bytes={ifd0_off}-{ifd0_off + 4095}"}, timeout=15)
            if r.status_code not in (200, 206) or len(r.content) < 2:
                return -1, 0, f"tail_ifd_err_{r.status_code}"
            ifd_buf = r.content
            base_off = ifd0_off
        except Exception:
            return -1, 0, "tail_ifd_exc"

    rel = ifd0_off - base_off
    if rel + 2 > len(ifd_buf):
        return -1, 0, "ifd_oob"
    n_entries = struct.unpack(endian + "H", ifd_buf[rel : rel + 2])[0]
    need = rel + 2 + n_entries * 12
    if need > len(ifd_buf):
        try:
            r = sess.get(final_url, headers={**HEADERS, "Range": f"bytes={ifd0_off}-{ifd0_off + 2 + n_entries * 12 + 16}"}, timeout=15)
            if r.status_code in (200, 206):
                ifd_buf = r.content
                base_off = ifd0_off
                rel = 0
            else:
                return -1, 0, "ifd_trunc"
        except Exception:
            return -1, 0, "ifd_trunc_exc"

    for i in range(n_entries):
        pos = rel + 2 + i * 12
        if pos + 12 > len(ifd_buf):
            break
        tag, dtype, count, val_or_off = struct.unpack(endian + "HHII", ifd_buf[pos : pos + 12])
        if tag == 700:  # XMP tag (XMLPacket)
            # dtype 1 = BYTE, 2 = ASCII, 7 = UNDEFINED (1 byte per element)
            if count > 4:
                return val_or_off, count, "tag700"
            return -1, 0, "tag700_tiny"
    return -1, 0, "no_tag700"


def parse_xmp_packet(xmp_bytes: bytes) -> dict[str, Any]:
    txt = xmp_bytes.decode("utf-8", "ignore")
    complete = int("</x:xmpmeta>" in txt or "</rdf:RDF>" in txt)

    orig_ids = list(dict.fromkeys([m.strip() for m in RE_ORIG_DOC.findall(txt) if len(m.strip()) >= 12]))
    doc_ids = list(dict.fromkeys([m.strip() for m in RE_DOC_ID.findall(txt) if len(m.strip()) >= 12]))

    ancestors = []
    for blk in RE_ANCESTOR_BLOCK.findall(txt):
        for li in RE_RDF_LI.findall(blk):
            s = li.strip()
            if len(s) >= 12:
                ancestors.append(s)
    # Also handle truncated-safe fallback (shouldn't trigger with tag700, but keep safe)
    ancestors = list(dict.fromkeys(ancestors))

    cdates = RE_CREATE_DATE.findall(txt)
    mdates = RE_MODIFY_DATE.findall(txt)
    ctools = RE_CREATOR_TOOL.findall(txt)

    history_events = []
    for blk in RE_HISTORY_ITEM.findall(txt):
        act = RE_STEVT_ACTION.findall(blk)
        wh = RE_STEVT_WHEN.findall(blk)
        ag = RE_STEVT_AGENT.findall(blk)
        if act or wh:
            history_events.append({
                "action": act[0] if act else "",
                "when": wh[0] if wh else "",
                "agent": ag[0][:60] if ag else "",
            })

    create_date = cdates[0] if cdates else (history_events[0]["when"] if history_events else "")
    modify_date = mdates[0] if mdates else (history_events[-1]["when"] if history_events else "")
    create_tz = ""
    m_tz = re.search(r"([+-]\d\d:\d\d|Z)$", create_date)
    if m_tz:
        create_tz = m_tz.group(1)

    # Check if this file was purely created/rebuilt by PLOS's +05:30 production shop
    # (CreateDate is +05:30 AND no non-+05:30 history event AND no ancestors)
    has_non_vendor_history = any(
        ev.get("when") and not ev["when"].endswith("+05:30") for ev in history_events
    )
    vendor_only = int((create_tz == "+05:30") and not has_non_vendor_history and len(ancestors) == 0)

    return {
        "has_xmp": 1,
        "xmp_complete": complete,
        "xmp_bytes": len(xmp_bytes),
        "orig_doc_ids": orig_ids,
        "doc_ids": doc_ids,
        "ancestors": ancestors,
        "n_ancestors": len(ancestors),
        "create_date": create_date,
        "create_tz": create_tz,
        "modify_date": modify_date,
        "creator_tool": ctools[0][:80] if ctools else "",
        "first_agent": history_events[0]["agent"] if history_events else "",
        "last_agent": history_events[-1]["agent"] if history_events else "",
        "n_history": len(history_events),
        "vendor_only": vendor_only,
    }


def fetch_figure_xmp_exact(sess: requests.Session, fig_id: str) -> dict[str, Any]:
    """Fetch exact full XMP packet for one PLOS figure via Range + TIFF tag 700."""
    url = f"{PLOS_FIG_URL}?size=original&id={fig_id}"
    for attempt in range(5):
        try:
            r = sess.get(url, headers={**HEADERS, "Range": "bytes=0-32767"}, timeout=20, allow_redirects=True)
            if r.status_code == 404:
                return {"has_xmp": 0, "http_status": 404}
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep((2.0 * (attempt + 1)) + random.uniform(0.2, 0.8))
                continue
            if r.status_code not in (200, 206) or len(r.content) < 64:
                return {"has_xmp": 0, "http_status": r.status_code}

            head = r.content
            final_url = r.url  # direct Cloudflare R2 signed URL for instant follow-up Range if needed!
            xmp_off, xmp_len, note = locate_tiff_xmp_tag(head, sess, final_url)
            fetched_extra = 0

            if xmp_off >= 0 and xmp_len > 0:
                if xmp_off + xmp_len <= len(head):
                    xmp_raw = head[xmp_off : xmp_off + xmp_len]
                elif xmp_len <= 2_500_000:
                    # Surgical Range fetch directly from R2 URL for exact XMP packet!
                    r2 = sess.get(final_url, headers={**HEADERS, "Range": f"bytes={xmp_off}-{xmp_off + xmp_len - 1}"}, timeout=25)
                    if r2.status_code in (200, 206) and len(r2.content) > 0:
                        xmp_raw = r2.content
                        fetched_extra = len(xmp_raw)
                    else:
                        xmp_raw = b""
                else:
                    return {"has_xmp": 0, "http_status": r.status_code, "note": f"xmp_too_large_{xmp_len}"}
                if xmp_raw:
                    info = parse_xmp_packet(xmp_raw)
                    info["http_status"] = r.status_code
                    info["xmp_note"] = note
                    info["fetched_extra"] = fetched_extra
                    return info

            # Fallback: scan `head` for <x:xmpmeta> in case of non-TIFF or unlisted XMP
            start = head.find(b"<x:xmpmeta")
            if start < 0:
                start = head.find(b"<rdf:RDF")
            if start >= 0:
                end = head.find(b"</x:xmpmeta>", start)
                xmp_raw = head[start : end + 12] if end > start else head[start:]
                info = parse_xmp_packet(xmp_raw)
                info["http_status"] = r.status_code
                info["xmp_note"] = f"fallback_{note}"
                info["fetched_extra"] = 0
                return info

            return {"has_xmp": 0, "http_status": r.status_code, "xmp_note": note}
        except Exception:
            time.sleep(1.5 * (attempt + 1))
    return {"has_xmp": 0, "http_status": -1}


def harvest_paper_all_figs(doi: str, source: str, is_rw: int, is_pnas: int, max_figs: int = 15) -> list[dict[str, Any]]:
    sess = get_session()
    recs = []
    consec_404 = 0
    for g in range(1, max_figs + 1):
        fid = f"{doi}.g{g:03d}"
        info = fetch_figure_xmp_exact(sess, fid)
        st = info.get("http_status", -1)
        if st == 404:
            consec_404 += 1
            if consec_404 >= 1:
                break
            continue
        consec_404 = 0
        recs.append({
            "doi": doi,
            "source": source,
            "fig_id": fid,
            "is_rw": is_rw,
            "is_pnas": is_pnas,
            **info,
        })
    return recs


def query_plos_dois(sess: requests.Session, query: str, max_rows: int = 500, sort: str = "publication_date desc") -> list[tuple[str, str]]:
    out = []
    start = 0
    while len(out) < max_rows:
        batch = min(200, max_rows - len(out))
        r = sess.get(PLOS_SOLR_URL, params={
            "q": query,
            "fl": "id,publication_date",
            "rows": batch,
            "start": start,
            "sort": sort,
            "wt": "json",
        }, timeout=25)
        if r.status_code != 200:
            break
        docs = r.json().get("response", {}).get("docs", [])
        if not docs:
            break
        for doc in docs:
            d = str(doc.get("id", "")).strip().lower()
            yr = str(doc.get("publication_date", ""))[:4]
            if d.startswith("10.1371/journal.pone."):
                out.append((d, yr))
        start += batch
        if len(docs) < batch:
            break
    return out


def fetch_xml_identity(doi: str) -> dict[str, Any]:
    sess = get_session()
    out: dict[str, Any] = {
        "doi": doi,
        "pub_year": 0,
        "pub_date": "",
        "received_date": "",
        "title": "",
        "authors": [],
        "affiliations": [],
        "full_auth_norm": set(),
        "orcids": set(),
        "inst_toks": set(),
        "ack": "",
        "xml_ok": 0,
    }
    for attempt in range(5):
        try:
            r = sess.get(PLOS_XML_URL, params={"id": doi, "type": "manuscript"}, timeout=20)
            if r.status_code == 200 and r.content:
                root = ET.fromstring(r.content)
                out["xml_ok"] = 1
                for pd_el in root.findall(".//article-meta/pub-date"):
                    yr = pd_el.findtext("year")
                    mo = pd_el.findtext("month") or "01"
                    dy = pd_el.findtext("day") or "01"
                    if yr and yr.isdigit():
                        out["pub_year"] = int(yr)
                        out["pub_date"] = f"{yr}-{int(mo):02d}-{int(dy):02d}"
                        break
                rec_el = root.find(".//article-meta/history/date[@date-type='received']")
                if rec_el is not None:
                    yr = rec_el.findtext("year") or ""
                    mo = rec_el.findtext("month") or "01"
                    dy = rec_el.findtext("day") or "01"
                    if yr.isdigit():
                        out["received_date"] = f"{yr}-{int(mo):02d}-{int(dy):02d}"
                t_el = root.find(".//article-meta/title-group/article-title")
                if t_el is not None:
                    out["title"] = " ".join("".join(t_el.itertext()).split())[:220]
                for c in root.findall(".//article-meta/contrib-group/contrib[@contrib-type='author']"):
                    sn = (c.findtext(".//name/surname") or "").strip()
                    gn = (c.findtext(".//name/given-names") or "").strip()
                    full = f"{gn} {sn}".strip()
                    if full:
                        out["authors"].append(full)
                        # Strict full-name normalization (order-insensitive tokens, never bare surname!)
                        toks = sorted(re.findall(r"[a-z]+", full.lower()))
                        if len(toks) >= 2:
                            out["full_auth_norm"].add("_".join(toks))
                        # Also joined given+surname without hyphens/spaces
                        gn_clean = re.sub(r"[^a-z]", "", gn.lower())
                        sn_clean = re.sub(r"[^a-z]", "", sn.lower())
                        if gn_clean and sn_clean:
                            out["full_auth_norm"].add(f"{gn_clean}_{sn_clean}")
                    for cid in c.findall(".//contrib-id[@contrib-id-type='orcid']"):
                        if cid.text:
                            out["orcids"].add(cid.text.strip().lower())
                for af in root.findall(".//article-meta//aff"):
                    txt = re.sub(r"^\d+\s*", "", " ".join("".join(af.itertext()).split())).strip()
                    if txt:
                        out["affiliations"].append(txt)
                        for w in re.findall(r"[a-z]{4,}", txt.lower()):
                            if w not in STOP_INST_WORDS:
                                out["inst_toks"].add(w)
                ack_el = root.find(".//back/ack")
                if ack_el is not None:
                    out["ack"] = " ".join("".join(ack_el.itertext()).split())[:300]
                return out
            if r.status_code in (429, 500, 502, 503):
                time.sleep(2.0 * (attempt + 1) + random.uniform(0.2, 0.7))
        except Exception:
            time.sleep(1.5)
    return out


def check_pubpeer_batch(sess: requests.Session, dois: list[str]) -> tuple[dict[str, int], bool]:
    """Return (counts_dict, api_ok). Unknown/error DOIs get -1, never silently 0."""
    counts: dict[str, int] = {}
    uniq = list(dict.fromkeys([d.lower() for d in dois if d]))
    all_ok = True
    for i in range(0, len(uniq), 60):
        chunk = uniq[i : i + 60]
        ok = False
        for attempt in range(3):
            try:
                r = sess.post(
                    PUBPEER_API_URL,
                    json={"dois": chunk},
                    headers={"User-Agent": "Mozilla/5.0", "Content-Type": "application/json"},
                    timeout=20,
                )
                if r.status_code == 200:
                    for d in chunk:
                        counts[d] = 0
                    for fb in r.json().get("feedbacks", []):
                        d = str(fb.get("doi") or "").lower().strip()
                        if d:
                            counts[d] = max(counts.get(d, 0), int(fb.get("total_comments") or 1))
                    ok = True
                    break
            except Exception:
                pass
            time.sleep(1.0 * (attempt + 1))
        if not ok:
            all_ok = False
            for d in chunk:
                counts[d] = -1
        time.sleep(0.15)
    return counts, all_ok


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rw-cap", type=int, default=450, help="Max Retraction Watch PLOS ONE 2017+ image/mill papers")
    parser.add_argument("--wild-cap", type=int, default=1400, help="Max 2018-2022 wild PLOS ONE oncology/blot papers")
    parser.add_argument("--max-figs", type=int, default=15)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--smoke", action="store_true", help="Fast 20-paper smoke test including 0200845, 0250603, 0188844")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sess = get_session()
    t0 = time.time()

    print("[1/5] Loading Retraction Watch + PNAS-SD02 positive controls + 2018-2022 PLOS ONE sweep corpus...", flush=True)
    rw_df = pd.read_csv(io.StringIO(sess.get(RW_CSV_URL, timeout=60).text), low_memory=False)
    rw_df["doi_clean"] = rw_df["OriginalPaperDOI"].astype(str).str.strip().str.lower()
    rw_all = set(rw_df["doi_clean"])
    rw_plos = rw_df[rw_df["doi_clean"].str.startswith("10.1371/journal.pone.")].copy()
    rw_plos_img = rw_plos[rw_plos["Reason"].astype(str).str.contains("Image|Paper Mill|Duplication|Manipulation", case=False, na=False)].copy()
    # Extract numeric suffix so we target >= 0165000 (~late 2016+ where PLOS retains Photoshop XMP)
    rw_plos_img["num"] = rw_plos_img["doi_clean"].str.extract(r"pone\.(\d+)").astype(float)
    rw_plos_img = rw_plos_img[rw_plos_img["num"] >= 165000].sort_values("num", ascending=False)

    pnas_df = pd.read_excel(io.BytesIO(sess.get(PNAS_SD02_URL, timeout=60).content), skiprows=1)
    pnas_df.columns = ["doi", "source"] + list(pnas_df.columns[2:])
    pnas_df["doi_clean"] = pnas_df["doi"].astype(str).str.strip().str.lower()
    pnas_all = set(pnas_df["doi_clean"])

    paper_source: dict[str, str] = {}
    # Always include the two anchor papers + 0188844 (a retracted >36KB XMP hub)
    paper_source["10.1371/journal.pone.0200845"] = "anchor_0200845"
    paper_source["10.1371/journal.pone.0250603"] = "anchor_0250603"
    paper_source["10.1371/journal.pone.0188844"] = "rw_anchor_0188844"

    if args.smoke:
        for d in rw_plos_img["doi_clean"].unique()[:8]:
            paper_source.setdefault(d, "rw_retracted")
        for _, row in pnas_df[pnas_df["doi_clean"].str.startswith("10.1371/journal.pone.")].head(4).iterrows():
            paper_source.setdefault(row["doi_clean"], f"pnas_{row['source']}")
        docs = query_plos_dois(sess, 'journal:"PLOS ONE" AND doc_type:full AND "western blot" AND publication_date:[2019-01-01T00:00:00Z TO 2021-12-31T23:59:59Z]', max_rows=10)
        for d, _ in docs:
            if len(paper_source) < 20:
                paper_source.setdefault(d, "wild_smoke")
    else:
        # 1a. Retraction Watch PLOS ONE 2017+ image/mill positive controls
        added_rw = 0
        for d in rw_plos_img["doi_clean"].unique():
            if added_rw >= args.rw_cap:
                break
            if d not in paper_source:
                paper_source[d] = "rw_retracted"
                added_rw += 1

        # 1b. ALL PNAS-SD02 PLOS ONE papers (known paper-mill benchmark)
        added_pnas = 0
        for _, row in pnas_df[pnas_df["doi_clean"].str.startswith("10.1371/journal.pone.")].iterrows():
            d = row["doi_clean"]
            if d not in paper_source:
                paper_source[d] = f"pnas_{row['source']}"
                added_pnas += 1
        print(f"  Positive controls: {added_rw} RW-retracted (2017+) + {added_pnas} PNAS-SD02 PLOS ONE papers", flush=True)

        # 1c. Targeted 2018-2022 PLOS ONE oncology / Western blot / circRNA / miRNA / lncRNA / Transwell sweep
        # Split evenly across 5 years (2018, 2019, 2020, 2021, 2022) - the exact era of 0250603's 2019 master!
        per_yr = args.wild_cap // 5
        for yr in (2018, 2019, 2020, 2021, 2022):
            q = (
                f'journal:"PLOS ONE" AND doc_type:full AND ("western blot" OR "transwell" OR "circRNA" OR "lncRNA" OR "miR-") '
                f'AND ("cancer" OR "carcinoma" OR "tumor" OR "melanoma" OR "gastric" OR "apoptosis" OR "metastasis") '
                f'AND publication_date:[{yr}-01-01T00:00:00Z TO {yr}-12-31T23:59:59Z]'
            )
            docs = query_plos_dois(sess, q, max_rows=per_yr + 80, sort="score desc")
            added = 0
            for d, _ in docs:
                if d not in paper_source:
                    paper_source[d] = f"wild_{yr}"
                    added += 1
                    if added >= per_yr:
                        break
            print(f"  Added {added} papers from wild_{yr} (total={len(paper_source)})", flush=True)

    print(f"[2/5] Harvesting ALL figures with exact TIFF tag-700 XMP reads for {len(paper_source)} papers ({args.workers} workers)...", flush=True)
    all_records: list[dict[str, Any]] = []
    t_h = time.time()
    n_papers = len(paper_source)
    done_papers = 0
    extra_fetches = 0
    truncated = 0

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {
            ex.submit(
                harvest_paper_all_figs,
                d,
                src,
                int(d in rw_all),
                int(d in pnas_all),
                args.max_figs,
            ): d
            for d, src in paper_source.items()
        }
        for fut in as_completed(futs):
            done_papers += 1
            recs = fut.result()
            for r in recs:
                if r.get("fetched_extra", 0) > 0:
                    extra_fetches += 1
                if r.get("has_xmp") and not r.get("xmp_complete", 1):
                    truncated += 1
            all_records.extend(recs)
            if done_papers % 50 == 0 or done_papers == n_papers:
                xmp_n = sum(1 for r in all_records if r.get("has_xmp"))
                anc_n = sum(1 for r in all_records if r.get("n_ancestors", 0) > 0)
                print(
                    f"  [harvest] {done_papers}/{n_papers} papers | figs={len(all_records)} | xmp={xmp_n} | "
                    f"with_anc={anc_n} | tag700_extra={extra_fetches} | trunc={truncated} ({time.time()-t_h:.1f}s)",
                    flush=True,
                )

    jsonl_path = OUT_DIR / ("smoke_harvest.jsonl" if args.smoke else "spike_a_v2_harvest.jsonl")
    with open(jsonl_path, "w") as f:
        for r in all_records:
            f.write(json.dumps(r) + "\n")

    # Compute exact informative denominators!
    papers_seen = set(r["doi"] for r in all_records)
    papers_with_xmp = set(r["doi"] for r in all_records if r.get("has_xmp"))
    papers_with_author_xmp = set(r["doi"] for r in all_records if r.get("has_xmp") and not r.get("vendor_only"))
    papers_with_anc = set(r["doi"] for r in all_records if r.get("n_ancestors", 0) > 0)
    pos_ctrl_papers = {d for d in papers_seen if d in rw_all or d in pnas_all}
    pos_ctrl_author_xmp = pos_ctrl_papers & papers_with_author_xmp
    pos_ctrl_anc = pos_ctrl_papers & papers_with_anc

    print(f"\n[3/5] Denominators & Role-Agnostic Unified UUID Indexing...", flush=True)
    print(
        f"  Papers with >=1 fig: {len(papers_seen)} | with XMP: {len(papers_with_xmp)} | "
        f"with non-vendor XMP: {len(papers_with_author_xmp)} | with DocumentAncestors: {len(papers_with_anc)}",
        flush=True,
    )
    print(
        f"  Positive controls (RW/PNAS): {len(pos_ctrl_papers)} total | "
        f"{len(pos_ctrl_author_xmp)} non-vendor XMP | {len(pos_ctrl_anc)} with DocumentAncestors",
        flush=True,
    )

    # Extract 0250603's full ancestor set + master ID for explicit hub-hunting check
    anchor_0250603_ids = {ANCHOR_MASTER_0250603}
    for r in all_records:
        if r["doi"] == "10.1371/journal.pone.0250603":
            for fld in ("orig_doc_ids", "doc_ids", "ancestors"):
                for u in r.get(fld, []):
                    nu = norm_uid(u)
                    if nu and nu not in KNOWN_DEFAULT_UUIDS:
                        anchor_0250603_ids.add(nu)

    # Unified role-agnostic inverted index: norm_uid -> doi -> set of (role, fig_id)
    inv: dict[str, dict[str, list[tuple[str, str]]]] = defaultdict(lambda: defaultdict(list))
    for r in all_records:
        if not r.get("has_xmp"):
            continue
        doi = r["doi"]
        fid = r["fig_id"]
        for role, key in (("orig_doc_id", "orig_doc_ids"), ("doc_id", "doc_ids"), ("ancestor", "ancestors")):
            for raw in r.get(key, []):
                nu = norm_uid(raw)
                if len(nu) < 16 or nu in KNOWN_DEFAULT_UUIDS:
                    continue
                inv[nu][doi].append((role, fid))

    raw_collisions = []
    dropped_templates = []
    all_coll_dois = set()

    for nu, doi_map in inv.items():
        n_p = len(doi_map)
        if n_p < 2:
            continue
        yr_v1, ts_v1 = decode_ms_uuidv1_year(nu)
        # Filter pre-2008 software templates OR high-frequency defaults (>25 papers)
        if (yr_v1 is not None and yr_v1 <= 2007) or n_p > 25:
            dropped_templates.append({
                "norm_uid": nu,
                "n_papers": n_p,
                "uuidv1_ts": ts_v1,
                "reason": "pre_2008_template" if (yr_v1 is not None and yr_v1 <= 2007) else "freq_gt_25",
                "sample_dois": " | ".join(sorted(doi_map.keys())[:5]),
            })
            continue
        raw_collisions.append((nu, doi_map, ts_v1))
        all_coll_dois.update(doi_map.keys())

    tmpl_csv = OUT_DIR / ("smoke_dropped_templates.csv" if args.smoke else "dropped_templates.csv")
    pd.DataFrame(dropped_templates).to_csv(tmpl_csv, index=False)
    print(
        f"  Candidate non-template collisions (2..25 papers): {len(raw_collisions)} IDs across {len(all_coll_dois)} papers "
        f"(dropped {len(dropped_templates)} templates)",
        flush=True,
    )

    print(f"[4/5] Verifying authors, affiliations, acknowledgments, and live PubPeer for {len(all_coll_dois)} colliding papers...", flush=True)
    id_info: dict[str, dict[str, Any]] = {}
    if all_coll_dois:
        with ThreadPoolExecutor(max_workers=5) as ex:
            futs = {ex.submit(fetch_xml_identity, d): d for d in all_coll_dois}
            for fut in as_completed(futs):
                d = futs[fut]
                id_info[d] = fut.result()
        pp_counts, pp_ok = check_pubpeer_batch(sess, list(all_coll_dois))
    else:
        pp_counts, pp_ok = {}, True
    print(f"  PubPeer API status: {'OK' if pp_ok else 'DEGRADED'}", flush=True)

    # Also record per-paper create/modify metadata for fast confound triage
    paper_meta: dict[str, dict[str, Any]] = {}
    for r in all_records:
        d = r["doi"]
        if d not in paper_meta:
            paper_meta[d] = {
                "create_tzs": set(),
                "create_dates": [],
                "first_agents": set(),
                "n_figs_xmp": 0,
                "max_anc": 0,
            }
        if r.get("has_xmp"):
            paper_meta[d]["n_figs_xmp"] += 1
            if r.get("create_tz"):
                paper_meta[d]["create_tzs"].add(r["create_tz"])
            if r.get("create_date"):
                paper_meta[d]["create_dates"].append(r["create_date"])
            if r.get("first_agent"):
                paper_meta[d]["first_agents"].add(r["first_agent"])
            paper_meta[d]["max_anc"] = max(paper_meta[d]["max_anc"], r.get("n_ancestors", 0))

    verified_rows = []
    # Build paper-pair graph for connected-component analysis
    cross_pair_edges: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)

    for nu, doi_map, ts_v1 in sorted(raw_collisions, key=lambda x: len(x[1])):
        dois = sorted(doi_map.keys())
        role_summary = {}
        for d in dois:
            roles = sorted(set(role for role, _ in doi_map[d]))
            role_summary[d] = "+".join(roles)

        has_doc_to_anc = (
            any("doc_id" in role_summary[d] or "orig_doc_id" in role_summary[d] for d in dois)
            and any("ancestor" in role_summary[d] for d in dois)
        )
        has_doc_to_doc = sum(1 for d in dois if "doc_id" in role_summary[d] or "orig_doc_id" in role_summary[d]) >= 2
        edge_class = (
            "DOC_TO_DOC" if has_doc_to_doc else ("DOC_TO_ANCESTOR" if has_doc_to_anc else "ANCESTOR_TO_ANCESTOR")
        )

        cross_pairs = []
        for i in range(len(dois)):
            for j in range(i + 1, len(dois)):
                da, db = dois[i], dois[j]
                ia, ib = id_info.get(da, {}), id_info.get(db, {})
                if not ia.get("xml_ok") or not ib.get("xml_ok"):
                    continue
                shared_auth = bool(ia.get("full_auth_norm", set()) & ib.get("full_auth_norm", set()))
                shared_orcid = bool(ia.get("orcids", set()) & ib.get("orcids", set()))
                common_inst = ia.get("inst_toks", set()) & ib.get("inst_toks", set())
                shared_inst = (len(common_inst) >= 2) or any(len(w) >= 8 for w in common_inst)
                if not shared_auth and not shared_orcid and not shared_inst:
                    cross_pairs.append((da, db))
                    cross_pair_edges[(da, db)].append({
                        "norm_uid": nu,
                        "edge_class": edge_class,
                        "roles": f"{role_summary[da]} <-> {role_summary[db]}",
                        "uuidv1_ts": ts_v1,
                    })

        n_rw = sum(1 for d in dois if d in rw_all)
        n_pnas = sum(1 for d in dois if d in pnas_all)
        n_pp = sum(1 for d in dois if pp_counts.get(d, 0) > 0)
        n_unflagged = sum(1 for d in dois if d not in rw_all and d not in pnas_all and pp_counts.get(d, -1) == 0)

        verified_rows.append({
            "norm_uid": nu,
            "edge_class": edge_class,
            "uuidv1_ts": ts_v1,
            "in_0250603_lineage": int(nu in anchor_0250603_ids),
            "n_papers": len(dois),
            "n_cross_inst_pairs": len(cross_pairs),
            "n_rw_papers": n_rw,
            "n_pnas_papers": n_pnas,
            "n_pubpeer_papers": n_pp,
            "n_unflagged_papers": n_unflagged,
            "roles": " | ".join(f"{d.split('.')[-1]}:{role_summary[d]}" for d in dois),
            "dois": " | ".join(dois),
            "pub_dates": " | ".join(id_info.get(d, {}).get("pub_date", "") for d in dois),
            "create_tzs": " | ".join(",".join(sorted(paper_meta.get(d, {}).get("create_tzs", set()))) for d in dois),
            "pubpeer_counts": " | ".join(str(pp_counts.get(d, -1)) for d in dois),
            "sources": " | ".join(paper_source.get(d, "") for d in dois),
            "affiliations": " || ".join((id_info.get(d, {}).get("affiliations") or [""])[0][:90] for d in dois),
            "titles": " || ".join(id_info.get(d, {}).get("title", "")[:80] for d in dois),
        })

    df_coll = pd.DataFrame(verified_rows)
    if len(df_coll):
        df_coll = df_coll.sort_values(
            ["n_cross_inst_pairs", "edge_class", "n_papers"],
            ascending=[False, False, True],
        )
    coll_csv = OUT_DIR / ("smoke_collisions.csv" if args.smoke else "spike_a_v2_collisions.csv")
    df_coll.to_csv(coll_csv, index=False)

    # Paper-pair summary table (collapses multiple shared UUIDs between the same pair of unrelated papers!)
    pair_rows = []
    for (da, db), edges in sorted(cross_pair_edges.items(), key=lambda kv: -len(kv[1])):
        ia, ib = id_info.get(da, {}), id_info.get(db, {})
        edge_classes = Counter(e["edge_class"] for e in edges)
        pair_rows.append({
            "doi_a": da,
            "doi_b": db,
            "n_shared_ids": len(edges),
            "edge_classes": dict(edge_classes),
            "sample_uids": " | ".join(e["norm_uid"] for e in edges[:5]),
            "pub_a": ia.get("pub_date", ""),
            "pub_b": ib.get("pub_date", ""),
            "tz_a": ",".join(sorted(paper_meta.get(da, {}).get("create_tzs", set()))),
            "tz_b": ",".join(sorted(paper_meta.get(db, {}).get("create_tzs", set()))),
            "rw_a": int(da in rw_all),
            "rw_b": int(db in rw_all),
            "pnas_a": int(da in pnas_all),
            "pnas_b": int(db in pnas_all),
            "pp_a": pp_counts.get(da, -1),
            "pp_b": pp_counts.get(db, -1),
            "src_a": paper_source.get(da, ""),
            "src_b": paper_source.get(db, ""),
            "aff_a": (ia.get("affiliations") or [""])[0][:100],
            "aff_b": (ib.get("affiliations") or [""])[0][:100],
            "title_a": ia.get("title", "")[:90],
            "title_b": ib.get("title", "")[:90],
        })
    df_pairs = pd.DataFrame(pair_rows)
    pairs_csv = OUT_DIR / ("smoke_cross_pairs.csv" if args.smoke else "spike_a_v2_cross_pairs.csv")
    df_pairs.to_csv(pairs_csv, index=False)

    # Check 0250603 hub specifically
    hits_0250603 = df_coll[df_coll["in_0250603_lineage"] == 1] if len(df_coll) else pd.DataFrame()
    pos_ctrl_cross_dois = set()
    for (da, db) in cross_pair_edges:
        if da in pos_ctrl_papers:
            pos_ctrl_cross_dois.add(da)
        if db in pos_ctrl_papers:
            pos_ctrl_cross_dois.add(db)

    summary = {
        "elapsed_sec": round(time.time() - t0, 1),
        "smoke": args.smoke,
        "papers_targeted": len(paper_source),
        "papers_with_figs": len(papers_seen),
        "figures_probed": len(all_records),
        "figures_with_xmp": sum(1 for r in all_records if r.get("has_xmp")),
        "figures_with_ancestors": sum(1 for r in all_records if r.get("n_ancestors", 0) > 0),
        "tag700_extra_fetches": extra_fetches,
        "truncated_xmp_count": truncated,
        "papers_with_xmp": len(papers_with_xmp),
        "papers_with_non_vendor_xmp": len(papers_with_author_xmp),
        "papers_with_ancestors": len(papers_with_anc),
        "pos_ctrl_total": len(pos_ctrl_papers),
        "pos_ctrl_non_vendor_xmp": len(pos_ctrl_author_xmp),
        "pos_ctrl_with_ancestors": len(pos_ctrl_anc),
        "pos_ctrl_in_cross_inst_pairs": len(pos_ctrl_cross_dois),
        "total_non_template_colliding_ids": len(df_coll),
        "cross_inst_colliding_ids": int((df_coll["n_cross_inst_pairs"] > 0).sum()) if len(df_coll) else 0,
        "cross_inst_paper_pairs": len(df_pairs),
        "hits_in_0250603_lineage": len(hits_0250603),
        "dropped_templates_count": len(dropped_templates),
        "pubpeer_api_ok": pp_ok,
    }
    summary_path = OUT_DIR / ("smoke_summary.json" if args.smoke else "spike_a_v2_summary.json")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")

    print(f"\n[5/5] === SPIKE A v2 SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    if len(df_pairs):
        print("\nTOP CROSS-INSTITUTIONAL PAPER PAIRS:", flush=True)
        print(
            df_pairs[["doi_a", "doi_b", "n_shared_ids", "edge_classes", "pub_a", "pub_b", "rw_a", "rw_b", "pp_a", "pp_b"]]
            .head(25)
            .to_string(index=False),
            flush=True,
        )


if __name__ == "__main__":
    main()
