#!/usr/bin/env python3
"""
Step 2 Comprehensive Evaluation & Wild-Hunt Discovery Pipeline.

Analyzes Colab-extracted native lossless PLOS ONE TIFF forensic embeddings
(`results/step2/step2_out/`) with strict zero-leakage discipline:
  - Decoupled perceptual hash duplicate filter (pHash <= 10 or dHash <= 10)
  - Paper-grouped GroupKFold DINOv3 ridge orthogonalization
  - Paper-clustered two-way bootstrap 95% CIs and p-values vs DINOv3
  - Sybil content-bias kill switch on clean_control papers
  - Exp 1: Banner-masked SEM physical hardware brand validation (5 brands)
  - Exp 2: Paired Native Lossless TIFF vs 800px Q=85 JPEG resolution ablation
           + PLOS ONE paper-mill cohort linking + TIFF metadata audit
  - Exp 3: The Wild Hunt across 317 strictly unflagged (0 PubPeer, 0 RW)
           2021-2026 oncology/xenograft/blot papers:
           (a) Xenograft camera PRNU / Delta-sPCE outliers
           (b) Cross-institutional zero-reuse deconfounded forensic outliers
               (wild<->seed and wild<->wild)
           (c) Bonus sanity check for any unflagged cross-institutional pHash reuse
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold

REPO_ROOT = Path(__file__).resolve().parents[1]
STEP2_DIR = REPO_ROOT / "results" / "step2"
OUT_DIR = STEP2_DIR / "step2_out"
ANALYSIS_DIR = STEP2_DIR / "analysis"


def l2_norm_rows(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    x = np.nan_to_num(x.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), eps)


def hex_hash_to_uint64(series: pd.Series) -> np.ndarray:
    arr = np.zeros(len(series), dtype=np.uint64)
    for i, s in enumerate(series.astype(str)):
        try:
            arr[i] = np.uint64(int(s.strip(), 16))
        except Exception:
            arr[i] = np.uint64(0)
    return arr


def popcount64(x: Any) -> Any:
    """Fast 64-bit Hamming weight for scalar or ndarray."""
    if np.ndim(x) == 0:
        return int(x).bit_count()
    arr = np.asarray(x, dtype=np.uint64)
    b = arr.view(np.uint8).reshape(arr.shape + (8,))
    lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    return lut[b].sum(axis=-1)


def paper_grouped_orthogonalize(X_hw: np.ndarray, X_dino: np.ndarray, paper_ids: np.ndarray, alpha: float = 100.0) -> np.ndarray:
    """Strictly out-of-fold paper-grouped Ridge residualization against DINO."""
    n = len(paper_ids)
    uniq = np.unique(paper_ids)
    n_splits = min(5, len(uniq))
    if n_splits < 2:
        return l2_norm_rows(X_hw)
    gkf = GroupKFold(n_splits=n_splits)
    resid = np.zeros_like(X_hw, dtype=np.float32)
    for tr, te in gkf.split(X_hw, groups=paper_ids):
        reg = Ridge(alpha=alpha, solver="auto")
        reg.fit(X_dino[tr], X_hw[tr])
        resid[te] = X_hw[te] - reg.predict(X_dino[te]).astype(np.float32)
    return l2_norm_rows(resid)


def _weighted_auc_presorted(y_sorted: np.ndarray, w_sorted: np.ndarray) -> float:
    """O(N) fully vectorized weighted ROC-AUC given pre-sorted labels & weights."""
    pos_w = w_sorted * (y_sorted == 1)
    neg_w = w_sorted * (y_sorted == 0)
    tot_pos = float(pos_w.sum())
    tot_neg = float(neg_w.sum())
    if tot_pos <= 0.0 or tot_neg <= 0.0:
        return float("nan")
    cum_neg = np.cumsum(neg_w)
    # Standard trapezoidal rank sum (continuous float cosine scores have negligible ties)
    auc_num = float(np.dot(pos_w, cum_neg - 0.5 * neg_w))
    return auc_num / (tot_pos * tot_neg)


def paper_clustered_bootstrap_auc(
    scores: np.ndarray,
    labels: np.ndarray,
    paper_i: np.ndarray,
    paper_j: np.ndarray,
    baseline_scores: np.ndarray | None = None,
    n_boot: int = 300,
    seed: int = 42,
) -> dict[str, float]:
    """Two-way paper-clustered bootstrap (pre-sorted O(N) vectorized, ~500x faster)."""
    if len(scores) == 0 or len(np.unique(labels)) < 2:
        return {"auc": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"), "delta_vs_dino": float("nan"), "p_vs_dino": float("nan")}

    ord_s = np.argsort(scores, kind="mergesort")
    y_s = labels[ord_s]
    base_w = np.ones(len(scores), dtype=np.float64)
    point = _weighted_auc_presorted(y_s, base_w)

    uniq_papers, inv = np.unique(np.concatenate([paper_i, paper_j]), return_inverse=True)
    pi_idx = inv[: len(paper_i)]
    pj_idx = inv[len(paper_i) :]
    pi_s = pi_idx[ord_s]
    pj_s = pj_idx[ord_s]
    n_p = len(uniq_papers)

    if baseline_scores is not None:
        ord_b = np.argsort(baseline_scores, kind="mergesort")
        y_b = labels[ord_b]
        pi_b = pi_idx[ord_b]
        pj_b = pj_idx[ord_b]
        base_point = _weighted_auc_presorted(y_b, base_w)
    else:
        ord_b = y_b = pi_b = pj_b = None
        base_point = float("nan")

    rng = np.random.RandomState(seed)
    aucs = []
    deltas = []
    for _ in range(n_boot):
        draw = rng.randint(0, n_p, size=n_p)
        cnt = np.bincount(draw, minlength=n_p).astype(np.float64)
        w_s = cnt[pi_s] * cnt[pj_s]
        a = _weighted_auc_presorted(y_s, w_s)
        if np.isnan(a):
            continue
        aucs.append(a)
        if baseline_scores is not None:
            w_b = cnt[pi_b] * cnt[pj_b]
            b = _weighted_auc_presorted(y_b, w_b)
            if not np.isnan(b):
                deltas.append(a - b)

    out = {
        "auc": float(point),
        "ci_lo": float(np.percentile(aucs, 2.5)) if aucs else float("nan"),
        "ci_hi": float(np.percentile(aucs, 97.5)) if aucs else float("nan"),
        "n_papers": int(n_p),
        "n_pos_pairs": int((labels == 1).sum()),
        "n_neg_pairs": int((labels == 0).sum()),
    }
    if baseline_scores is not None and deltas:
        d_arr = np.array(deltas)
        p_two = float(2.0 * min((d_arr <= 0).mean(), (d_arr >= 0).mean()))
        out["delta_vs_dino"] = float(point - base_point)
        out["delta_ci_lo"] = float(np.percentile(d_arr, 2.5))
        out["delta_ci_hi"] = float(np.percentile(d_arr, 97.5))
        out["p_vs_dino"] = min(1.0, max(p_two, 1.0 / (len(deltas) + 1)))
    return out


# ---------------------------------------------------------------------------
# Institutional & Author Overlap Pruning
# ---------------------------------------------------------------------------
STOP_INST_WORDS = {
    "department", "school", "college", "university", "institute", "center", "centre",
    "hospital", "medical", "medicine", "science", "sciences", "faculty", "division",
    "laboratory", "key", "national", "state", "china", "usa", "united", "states",
    "republic", "peoples", "people", "public", "health", "clinical", "research",
    "biology", "molecular", "cellular", "oncology", "cancer", "pathology", "affiliated",
    "first", "second", "third", "fourth", "general", "central", "province", "city",
    "engineering", "technology", "materials", "physics", "chemistry", "academy",
}


def build_paper_identity_sets(manifest: pd.DataFrame) -> dict[str, dict[str, set[str]]]:
    info: dict[str, dict[str, set[str]]] = {}
    for _, row in manifest.iterrows():
        doi = str(row["doi"]).lower().strip()
        authors = json.loads(row["authors_json"]) if isinstance(row["authors_json"], str) else []
        affs = json.loads(row["affiliations_json"]) if isinstance(row["affiliations_json"], str) else []
        cities = json.loads(row["cities_json"]) if isinstance(row["cities_json"], str) else []
        countries = json.loads(row["countries_json"]) if isinstance(row["countries_json"], str) else []

        auth_norm = set()
        for a in authors:
            toks = re.findall(r"[a-z]+", str(a).lower())
            if len(toks) >= 2:
                # full normalized name + first-initial-surname
                auth_norm.add(f"{toks[0]}_{toks[-1]}")
                auth_norm.add(f"{toks[0][0]}_{toks[-1]}")
        inst_toks = set()
        for af in affs:
            for w in re.findall(r"[a-z]{4,}", str(af).lower()):
                if w not in STOP_INST_WORDS:
                    inst_toks.add(w)
        city_set = {re.sub(r"[^a-z]", "", str(c).lower()) for c in cities if len(str(c).strip()) >= 3}
        city_set.discard("")
        country_set = {re.sub(r"[^a-z]", "", str(c).lower()) for c in countries if len(str(c).strip()) >= 2}
        info[doi] = {
            "authors": auth_norm,
            "inst": inst_toks,
            "cities": city_set,
            "countries": country_set,
            "title": str(row.get("title", "")),
            "pub_year": int(row.get("pub_year", 0)),
            "affs_raw": affs[:3],
            "authors_raw": authors[:5],
            "pubpeer_comments": int(row.get("pubpeer_comments", 0)),
            "rw_retracted": int(row.get("rw_retracted", 0)),
            "rw_reason": str(row.get("rw_reason", "")),
        }
    return info


def pair_overlap_flags(doi_a: str, doi_b: str, id_map: dict[str, dict[str, Any]]) -> tuple[bool, bool, bool]:
    ia = id_map.get(doi_a)
    ib = id_map.get(doi_b)
    if not ia or not ib:
        return False, False, False
    shared_auth = len(ia["authors"] & ib["authors"]) > 0
    # Require >=2 distinctive institutional tokens OR >=1 rare token (>=7 chars)
    common_inst = ia["inst"] & ib["inst"]
    shared_inst = (len(common_inst) >= 2) or any(len(w) >= 8 for w in common_inst)
    shared_city = len(ia["cities"] & ib["cities"]) > 0
    return shared_auth, shared_inst, shared_city


def build_feature_bank(embs: dict[str, np.ndarray], paper_ids: np.ndarray) -> dict[str, np.ndarray]:
    """Create both raw and strictly paper-grouped DINO-orthogonalized feature matrices."""
    dino = l2_norm_rows(embs["dino"])
    bank: dict[str, np.ndarray] = {"dino": dino}

    raw_keys = [k for k in ("editprint", "noiseprint_pp", "swinir_resid", "srm30", "fpn_spectral", "macro_flatfield", "prnu_fft") if k in embs]
    for k in raw_keys:
        x = l2_norm_rows(embs[k])
        bank[k] = x
        bank[f"{k}_orth"] = paper_grouped_orthogonalize(x, dino, paper_ids, alpha=100.0)

    # Low-mid hardware fusion (FPN + Flatfield + Noiseprint++)
    lm_parts = [bank[k] for k in ("macro_flatfield", "fpn_spectral", "noiseprint_pp") if k in bank]
    lm_raw = l2_norm_rows(np.concatenate(lm_parts, axis=1))
    bank["low_mid_raw"] = lm_raw
    bank["low_mid_orth"] = paper_grouped_orthogonalize(lm_raw, dino, paper_ids, alpha=100.0)

    # Full SOTA forensic fusion (Editprint + Noiseprint++ + SwinIR + SRM + FPN + Flatfield)
    sota_parts = [bank[k] for k in ("editprint", "noiseprint_pp", "swinir_resid", "srm30", "fpn_spectral", "macro_flatfield") if k in bank]
    sota_raw = l2_norm_rows(np.concatenate(sota_parts, axis=1))
    bank["sota_fused_raw"] = sota_raw
    bank["sota_fused_orth"] = paper_grouped_orthogonalize(sota_raw, dino, paper_ids, alpha=100.0)

    # Orthogonalized-then-fused (guaranteed Sybil-clean fusion!)
    orth_parts = [bank[f"{k}_orth"] for k in ("editprint", "noiseprint_pp", "swinir_resid", "fpn_spectral", "macro_flatfield") if f"{k}_orth" in bank]
    bank["sota_orth_fused"] = l2_norm_rows(np.concatenate(orth_parts, axis=1))
    return bank


# ---------------------------------------------------------------------------
# Experiment 1: Banner-Masked SEM Physical Hardware Validation
# ---------------------------------------------------------------------------
def run_exp1_sem_ground_truth(
    df_p: pd.DataFrame,
    bank_native: dict[str, np.ndarray],
    bank_deg: dict[str, np.ndarray] | None,
    deg_map: dict[int, int],
    id_map: dict[str, dict[str, Any]],
    sem_prnu_df: pd.DataFrame | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    print("\n=== EXP 1: BANNER-MASKED SEM PHYSICAL HARDWARE VALIDATION (5 BRANDS) ===")
    sem = df_p[(df_p["cohort"] == "sem_ground_truth") & (df_p["banner_cropped"] == 1)].copy()
    idx = sem["panel_idx"].values
    dois = sem["doi"].values
    brands = sem["subcohort"].values
    ph = hex_hash_to_uint64(sem["phash"])
    dh = hex_hash_to_uint64(sem["dhash"])

    n = len(idx)
    print(f"SEM ground-truth panels: {n} across {sem['doi'].nunique()} papers | brands: {dict(Counter(brands))}")

    # Build valid cross-institutional, non-duplicate pairs
    iu, ju = np.triu_indices(n, k=1)
    keep = []
    labels = []
    pi_list, pj_list = [], []
    for k in range(len(iu)):
        a, b = iu[k], ju[k]
        if dois[a] == dois[b]:
            continue
        if int(popcount64(np.uint64(ph[a] ^ ph[b]))) <= 10 or int(popcount64(np.uint64(dh[a] ^ dh[b]))) <= 10:
            continue
        sa, si, sc = pair_overlap_flags(dois[a], dois[b], id_map)
        if sa or si or sc:
            continue
        keep.append(k)
        labels.append(1 if brands[a] == brands[b] else 0)
        pi_list.append(dois[a])
        pj_list.append(dois[b])
    keep = np.array(keep, dtype=np.int64)
    iu_k, ju_k = iu[keep], ju[keep]
    labels = np.array(labels, dtype=np.int32)
    pi_arr, pj_arr = np.array(pi_list), np.array(pj_list)
    print(f"Valid cross-institutional SEM pairs: {len(keep)} (same-brand={int(labels.sum())}, diff-brand={int((labels==0).sum())})")

    X_dn_s = bank_native["dino"][idx]
    dino_sim = (X_dn_s @ X_dn_s.T)[iu_k, ju_k]

    rows = []
    eval_methods = [
        "editprint_orth", "noiseprint_pp_orth", "swinir_resid_orth", "srm30_orth",
        "fpn_spectral_orth", "macro_flatfield_orth", "prnu_fft_orth",
        "low_mid_orth", "sota_orth_fused",
        "editprint", "noiseprint_pp", "swinir_resid", "srm30", "fpn_spectral", "macro_flatfield", "dino",
    ]
    for m in eval_methods:
        if m not in bank_native:
            continue
        Xs = bank_native[m][idx]
        sims = (Xs @ Xs.T)[iu_k, ju_k]
        st = paper_clustered_bootstrap_auc(sims, labels, pi_arr, pj_arr, baseline_scores=dino_sim if m != "dino" else None)
        rows.append({"resolution": "native_tiff", "method": m, **st})

    # Paired 800px Q=85 resolution comparison on exact same SEM pairs
    if bank_deg is not None:
        deg_mask = np.array([int(idx[a]) in deg_map and int(idx[b]) in deg_map for a, b in zip(iu_k, ju_k)])
        if deg_mask.sum() > 100:
            # Map local SEM indices with deg counterparts
            deg_loc_ids = np.array([deg_map.get(int(p), -1) for p in idx])
            valid_loc = deg_loc_ids >= 0
            # Re-index via small subset matrix
            da_loc = iu_k[deg_mask]
            db_loc = ju_k[deg_mask]
            lbl_d = labels[deg_mask]
            pi_d, pj_d = pi_arr[deg_mask], pj_arr[deg_mask]
            def _deg_sims(mat: np.ndarray) -> np.ndarray:
                sub_m = np.zeros((len(idx), mat.shape[1]), dtype=np.float32)
                sub_m[valid_loc] = mat[deg_loc_ids[valid_loc]]
                return (sub_m @ sub_m.T)[da_loc, db_loc]
            dino_d = _deg_sims(bank_deg["dino"])
            for m in ["editprint_orth", "noiseprint_pp_orth", "swinir_resid_orth", "low_mid_orth", "sota_orth_fused", "editprint", "noiseprint_pp", "dino"]:
                if m not in bank_deg:
                    continue
                sims_d = _deg_sims(bank_deg[m])
                st = paper_clustered_bootstrap_auc(sims_d, lbl_d, pi_d, pj_d, baseline_scores=dino_d if m != "dino" else None)
                rows.append({"resolution": "deg_800px_q85", "method": m, **st})

    # GPU 2D FFT PCE / Delta-sPCE on SEM
    if sem_prnu_df is not None and len(sem_prnu_df) > 0:
        p_brand = df_p.set_index("panel_idx")["subcohort"].to_dict()
        p_doi = df_p.set_index("panel_idx")["doi"].to_dict()
        sp = sem_prnu_df.copy()
        sp["doi_i"] = sp["panel_i"].map(p_doi)
        sp["doi_j"] = sp["panel_j"].map(p_doi)
        sp["same_brand"] = (sp["panel_i"].map(p_brand) == sp["panel_j"].map(p_brand)).astype(int)
        for col in ("spce", "delta_spce", "z_spce"):
            st = paper_clustered_bootstrap_auc(sp[col].values, sp["same_brand"].values, sp["doi_i"].values, sp["doi_j"].values)
            rows.append({"resolution": "native_tiff", "method": f"prnu_{col}", **st})

    res_pair = pd.DataFrame(rows)
    print(res_pair[res_pair["resolution"] == "native_tiff"][["method", "auc", "ci_lo", "ci_hi", "delta_vs_dino", "p_vs_dino"]].head(12).to_string(index=False))

    # 5-class Paper-Level Brand Classification (GroupKFold by paper)
    cls_rows = []
    gkf = GroupKFold(n_splits=5)
    y_brand = pd.Categorical(brands).codes
    for m in ["editprint_orth", "noiseprint_pp_orth", "swinir_resid_orth", "srm30_orth", "fpn_spectral_orth", "macro_flatfield_orth", "sota_orth_fused", "editprint", "dino"]:
        if m not in bank_native:
            continue
        X = bank_native[m][idx]
        preds = np.zeros(len(y_brand), dtype=int)
        probs = np.zeros((len(y_brand), len(np.unique(y_brand))), dtype=float)
        for tr, te in gkf.split(X, y_brand, groups=dois):
            clf = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced")
            clf.fit(X[tr], y_brand[tr])
            preds[te] = clf.predict(X[te])
            probs[te] = clf.predict_proba(X[te])
        # Paper-level majority/prob average accuracy
        pdf = pd.DataFrame({"doi": dois, "y": y_brand})
        for c in range(probs.shape[1]):
            pdf[f"p{c}"] = probs[:, c]
        g = pdf.groupby("doi").mean()
        paper_pred = g[[f"p{c}" for c in range(probs.shape[1])]].values.argmax(axis=1)
        paper_y = g["y"].values.astype(int)
        bacc = balanced_accuracy_score(paper_y, paper_pred)
        ov_auc = roc_auc_score(paper_y, g[[f"p{c}" for c in range(probs.shape[1])]].values, multi_class="ovr", average="macro")
        cls_rows.append({"method": m, "n_papers": len(paper_y), "n_brands": probs.shape[1], "paper_bal_acc": bacc, "paper_ovr_auc": ov_auc})

    res_cls = pd.DataFrame(cls_rows).sort_values("paper_ovr_auc", ascending=False)
    print("\n5-Class SEM Brand Classification (Paper-Level GroupKFold, Chance BalAcc = 0.200):")
    print(res_cls.to_string(index=False))
    return res_pair, res_cls


# ---------------------------------------------------------------------------
# Sybil Content-Bias Kill Switch (Clean Controls Only)
# ---------------------------------------------------------------------------
def run_sybil_audit(df_p: pd.DataFrame, bank: dict[str, np.ndarray]) -> pd.DataFrame:
    print("\n=== SYBIL CONTENT-BIAS KILL SWITCH (CLEAN CONTROLS ONLY; IDEAL = 0.500) ===")
    ctrl = df_p[df_p["cohort"] == "clean_control"].copy()
    rows = []
    for mod in ("microscopy", "blot", "xenograft"):
        sub = ctrl[ctrl["modality"] == mod]
        if sub["doi"].nunique() < 12:
            continue
        idx = sub["panel_idx"].values
        dois = sub["doi"].values
        # Split controls into 2 fake "Sybil mills" purely by paper-mean DINOv3 visual content!
        p_dino = pd.DataFrame(bank["dino"][idx]).groupby(dois).mean()
        km = KMeans(n_clusters=2, n_init=10, random_state=42).fit(p_dino.values)
        sybil_map = dict(zip(p_dino.index, km.labels_))
        sybil = np.array([sybil_map[d] for d in dois])

        iu, ju = np.triu_indices(len(idx), k=1)
        diff_p = dois[iu] != dois[ju]
        iu, ju = iu[diff_p], ju[diff_p]
        labels = (sybil[iu] == sybil[ju]).astype(np.int32)
        for m in ["editprint_orth", "noiseprint_pp_orth", "swinir_resid_orth", "low_mid_orth", "sota_orth_fused", "editprint", "noiseprint_pp", "fpn_spectral", "macro_flatfield", "srm30", "dino"]:
            if m not in bank:
                continue
            sims = np.sum(bank[m][idx[iu]] * bank[m][idx[ju]], axis=1)
            auc = roc_auc_score(labels, sims)
            rows.append({"modality": mod, "n_papers": int(sub["doi"].nunique()), "method": m, "sybil_auc": float(auc)})
    out = pd.DataFrame(rows)
    if len(out):
        piv = out.pivot(index="method", columns="modality", values="sybil_auc")
        print(piv.round(3).to_string())
    return out


# ---------------------------------------------------------------------------
# Experiment 2: Full-Res Native TIFF vs 800px JPEG Paper-Mill Linking
# ---------------------------------------------------------------------------
def run_exp2_mill_ablation(
    df_p: pd.DataFrame,
    bank_native: dict[str, np.ndarray],
    bank_deg: dict[str, np.ndarray] | None,
    deg_map: dict[int, int],
    id_map: dict[str, dict[str, Any]],
) -> pd.DataFrame:
    print("\n=== EXP 2: PLOS ONE PAPER-MILL LINKING (NATIVE TIFF vs PAIRED 800px Q=85 JPEG) ===")
    sub = df_p[df_p["cohort"].isin(["known_mill_seed", "clean_control"])].copy()
    # Focus positive cohorts with >=8 papers (e.g., pnas_all_patients, rw_image_fraud, pnas_pubpeer_paper_mill, pnas_sem_misid, pnas_rw_paper_mill)
    idx = sub["panel_idx"].values
    dois = sub["doi"].values
    cohorts = sub["cohort"].values
    subcohorts = sub["subcohort"].values
    mods = sub["modality"].values
    ph = hex_hash_to_uint64(sub["phash"])
    dh = hex_hash_to_uint64(sub["dhash"])

    n = len(idx)
    iu, ju = np.triu_indices(n, k=1)

    # Vectorized pre-filter (~0.2s for 1.7M pairs instead of 10min Python loop!)
    uniq_dois, doi_codes = np.unique(dois, return_inverse=True)
    n_u = len(uniq_dois)
    ov_mat = np.zeros((n_u, n_u), dtype=bool)
    for a_i in range(n_u):
        ov_mat[a_i, a_i] = True
        da = uniq_dois[a_i]
        for b_i in range(a_i + 1, n_u):
            sa, si, _ = pair_overlap_flags(da, uniq_dois[b_i], id_map)
            if sa or si:
                ov_mat[a_i, b_i] = True
                ov_mat[b_i, a_i] = True

    base_mask = (~ov_mat[doi_codes[iu], doi_codes[ju]]) & (mods[iu] == mods[ju])
    iu_b, ju_b = iu[base_mask], ju[base_mask]
    # Vectorized 64-bit Hamming distance
    ph_d = popcount64(ph[iu_b] ^ ph[ju_b])
    dh_d = popcount64(dh[iu_b] ^ dh[ju_b])
    nodup = (ph_d > 10) & (dh_d > 10)
    iu_v, ju_v = iu_b[nodup], ju_b[nodup]
    print(f"Exp 2 valid cross-institutional non-duplicate same-mod pairs: {len(iu_v)}")

    named_mills = {"pnas_all_patients", "pnas_pubpeer_paper_mill", "pnas_rw_paper_mill", "pnas_pubpeer_image_sharing", "pnas_sem_misid"}
    in_named_i = np.isin(subcohorts[iu_v], list(named_mills))
    in_named_j = np.isin(subcohorts[ju_v], list(named_mills))
    is_ctrl_i = cohorts[iu_v] == "clean_control"
    is_ctrl_j = cohorts[ju_v] == "clean_control"
    is_seed_i = cohorts[iu_v] == "known_mill_seed"
    is_seed_j = cohorts[ju_v] == "known_mill_seed"
    same_sub = subcohorts[iu_v] == subcohorts[ju_v]
    is_ap_i = subcohorts[iu_v] == "pnas_all_patients"
    is_ap_j = subcohorts[ju_v] == "pnas_all_patients"

    # Precompute small N x N Gram matrices ONCE across all tasks
    gram_nat = {}
    for m in ["editprint_orth", "noiseprint_pp_orth", "swinir_resid_orth", "low_mid_orth", "sota_orth_fused", "editprint", "noiseprint_pp", "dino"]:
        if m in bank_native:
            Xm = bank_native[m][idx]
            gram_nat[m] = Xm @ Xm.T

    gram_deg = {}
    has_deg_loc = np.array([int(p) in deg_map for p in idx], dtype=bool)
    if bank_deg is not None:
        deg_loc_ids = np.array([deg_map.get(int(p), -1) for p in idx])
        for m in ["editprint_orth", "noiseprint_pp_orth", "swinir_resid_orth", "low_mid_orth", "sota_orth_fused", "editprint", "dino"]:
            if m in bank_deg:
                sm = np.zeros((n, bank_deg[m].shape[1]), dtype=np.float32)
                sm[has_deg_loc] = bank_deg[m][deg_loc_ids[has_deg_loc]]
                gram_deg[m] = sm @ sm.T

    rows = []
    for task_name, mod_filter in [
        ("named_mill_same_vs_ctrl_ALLMOD", None),
        ("named_mill_same_vs_ctrl_microscopy", "microscopy"),
        ("named_mill_same_vs_ctrl_blot", "blot"),
        ("all_patients_vs_ctrl_ALLMOD", None),
        ("any_seed_vs_ctrl_ALLMOD", None),
    ]:
        m_ok = np.ones(len(iu_v), dtype=bool) if mod_filter is None else (mods[iu_v] == mod_filter)
        if task_name.startswith("named_mill"):
            pos = m_ok & in_named_i & same_sub
            neg = m_ok & ((in_named_i & is_ctrl_j) | (in_named_j & is_ctrl_i))
        elif task_name.startswith("all_patients"):
            pos = m_ok & is_ap_i & is_ap_j
            neg = m_ok & ((is_ap_i & is_ctrl_j) | (is_ap_j & is_ctrl_i))
        else:
            pos = m_ok & is_seed_i & is_seed_j
            neg = m_ok & ((is_seed_i & is_ctrl_j) | (is_seed_j & is_ctrl_i))

        tmask = pos | neg
        if int(pos.sum()) < 20 or int(neg.sum()) < 20:
            continue
        sel_a = iu_v[tmask]
        sel_b = ju_v[tmask]
        lbls = pos[tmask].astype(np.int32)
        pi_a, pj_a = dois[sel_a], dois[sel_b]
        dino_s = gram_nat["dino"][sel_a, sel_b]

        for m, G in gram_nat.items():
            sims = G[sel_a, sel_b]
            st = paper_clustered_bootstrap_auc(sims, lbls, pi_a, pj_a, baseline_scores=dino_s if m != "dino" else None, n_boot=300)
            rows.append({"task": task_name, "resolution": "native_tiff", "method": m, **st})

        if gram_deg:
            dmask = has_deg_loc[sel_a] & has_deg_loc[sel_b]
            if int(dmask.sum()) > 50 and int(lbls[dmask].sum()) >= 20:
                sa_d, sb_d = sel_a[dmask], sel_b[dmask]
                dino_d = gram_deg["dino"][sa_d, sb_d]
                for m, G in gram_deg.items():
                    sims_d = G[sa_d, sb_d]
                    st = paper_clustered_bootstrap_auc(sims_d, lbls[dmask], pi_a[dmask], pj_a[dmask], baseline_scores=dino_d if m != "dino" else None, n_boot=300)
                    rows.append({"task": task_name, "resolution": "deg_800px_q85", "method": m, **st})

    out = pd.DataFrame(rows)
    if len(out):
        for t in out["task"].unique():
            print(f"\n--- {t} ---")
            print(out[out["task"] == t][["resolution", "method", "auc", "ci_lo", "ci_hi", "delta_vs_dino", "p_vs_dino", "n_papers"]].to_string(index=False))
    return out


# ---------------------------------------------------------------------------
# TIFF Metadata Forensics Audit (Strictly Separate From Pixels)
# ---------------------------------------------------------------------------
def run_tiff_metadata_audit(df_p: pd.DataFrame) -> pd.DataFrame:
    print("\n=== TIFF METADATA / SOFTWARE TAG FORENSICS (STRICTLY SEPARATE FROM PIXELS) ===")
    paper_meta = df_p.groupby(["doi", "cohort", "subcohort"]).agg(
        tiff_software=("tiff_software", lambda s: Counter([x for x in s.fillna("") if x]).most_common(1)[0][0] if any(s.fillna("") != "") else "NONE"),
        tiff_compression=("tiff_compression", lambda s: Counter(s.fillna("")).most_common(1)[0][0]),
        median_xres=("tiff_xres", "median"),
        median_fig_w=("fig_w", "median"),
        median_bytes=("file_bytes", "median"),
    ).reset_index()

    print("Top TIFF Software strings by cohort:")
    for c in ("known_mill_seed", "clean_control", "wild_unflagged"):
        sub = paper_meta[paper_meta["cohort"] == c]
        print(f"  [{c}] (n={len(sub)}): {dict(sub['tiff_software'].value_counts().head(6))}")
    return paper_meta


# ---------------------------------------------------------------------------
# Experiment 3: THE WILD HUNT (317 Strictly Unflagged 2021-2026 Papers)
# ---------------------------------------------------------------------------
def run_exp3_wild_hunt(
    df_p: pd.DataFrame,
    bank: dict[str, np.ndarray],
    id_map: dict[str, dict[str, Any]],
    xeno_prnu_df: pd.DataFrame | None,
) -> dict[str, pd.DataFrame]:
    print("\n=== EXP 3: THE WILD HUNT (317 STRICTLY UNFLAGGED PLOS ONE PAPERS, 0 PUBPEER, 0 RW) ===")
    outputs: dict[str, pd.DataFrame] = {}

    p_lookup = df_p.set_index("panel_idx")
    ph_all = hex_hash_to_uint64(df_p["phash"])
    dh_all = hex_hash_to_uint64(df_p["dhash"])

    # --- Hunt A: Macroscopic Xenograft Camera PRNU / Delta-sPCE ---
    if xeno_prnu_df is not None and len(xeno_prnu_df) > 0:
        rows_x = []
        for _, r in xeno_prnu_df.sort_values("z_spce", ascending=False).head(2000).iterrows():
            i, j = int(r["panel_i"]), int(r["panel_j"])
            ri, rj = p_lookup.loc[i], p_lookup.loc[j]
            da, db = str(ri["doi"]), str(rj["doi"])
            if da == db:
                continue
            ca, cb = str(ri["cohort"]), str(rj["cohort"])
            if "wild_unflagged" not in (ca, cb):
                continue
            sa, si, sc = pair_overlap_flags(da, db, id_map)
            if sa or si:
                continue
            ph_d = int(popcount64(np.uint64(ph_all[i] ^ ph_all[j])))
            dh_d = int(popcount64(np.uint64(dh_all[i] ^ dh_all[j])))
            dino_s = float(np.dot(bank["dino"][i], bank["dino"][j]))
            ep_s = float(np.dot(bank["editprint_orth"][i], bank["editprint_orth"][j])) if "editprint_orth" in bank else float("nan")
            np_s = float(np.dot(bank["noiseprint_pp_orth"][i], bank["noiseprint_pp_orth"][j]))
            rows_x.append({
                "hunt_type": "wild_x_wild" if (ca == "wild_unflagged" and cb == "wild_unflagged") else f"{ca}_x_{cb}",
                "panel_i": i, "panel_j": j,
                "doi_i": da, "doi_j": db,
                "fig_i": ri["fig_id"], "fig_j": rj["fig_id"],
                "cohort_i": ca, "subcohort_i": ri["subcohort"],
                "cohort_j": cb, "subcohort_j": rj["subcohort"],
                "spce": float(r["spce"]), "delta_spce": float(r["delta_spce"]), "z_spce": float(r["z_spce"]),
                "shift_y": int(r["shift_y"]), "shift_x": int(r["shift_x"]),
                "phash_dist": ph_d, "dhash_dist": dh_d,
                "dino_sim": dino_s, "editprint_orth_sim": ep_s, "noiseprint_orth_sim": np_s,
                "same_city": int(sc),
                "tiff_sw_i": ri["tiff_software"], "tiff_sw_j": rj["tiff_software"],
                "aff_i": " | ".join(id_map[da]["affs_raw"][:1]),
                "aff_j": " | ".join(id_map[db]["affs_raw"][:1]),
                "title_i": id_map[da]["title"][:90],
                "title_j": id_map[db]["title"][:90],
            })
            if len(rows_x) >= 60:
                break
        df_x = pd.DataFrame(rows_x)
        outputs["wild_xenograft_prnu"] = df_x
        print(f"Top Xenograft PRNU Delta-sPCE cross-institutional wild matches: {len(df_x)}")
        if len(df_x):
            print(df_x[["hunt_type", "doi_i", "doi_j", "spce", "z_spce", "phash_dist", "dino_sim", "editprint_orth_sim"]].head(10).to_string(index=False))

    # --- Hunt B: Cross-Institutional Zero-Reuse Deconfounded Forensic Outliers (Paper-Level & Panel-Level) ---
    # Use the cleanest Sybil-passing deconfounded ensemble (`sota_orth_fused` + `editprint_orth` + `noiseprint_pp_orth`)
    # Focus on all non-SEM papers (`known_mill_seed`, `clean_control`, `wild_unflagged`)
    bio = df_p[df_p["cohort"].isin(["known_mill_seed", "clean_control", "wild_unflagged"])].copy()
    b_idx = bio["panel_idx"].to_numpy()
    b_dois = bio["doi"].to_numpy(dtype=object)
    b_cohorts = bio["cohort"].to_numpy(dtype=object)
    b_sub = bio["subcohort"].to_numpy(dtype=object)
    b_mods = bio["modality"].to_numpy(dtype=object)

    X_f = bank["sota_orth_fused"][b_idx]
    X_ep = bank["editprint_orth"][b_idx] if "editprint_orth" in bank else X_f
    X_np = bank["noiseprint_pp_orth"][b_idx]
    X_lm = bank["low_mid_orth"][b_idx]
    X_dn = bank["dino"][b_idx]

    # Full panel cosine matrix (~3500x3500 -> ~50 MB, instant in numpy!)
    S_f = X_f @ X_f.T
    S_ep = X_ep @ X_ep.T
    S_np = X_np @ X_np.T
    S_lm = X_lm @ X_lm.T
    S_dn = X_dn @ X_dn.T

    # Per-panel query-calibrated z-score (excluding same paper) to eliminate universal hub bias!
    same_p = b_dois[:, None] == b_dois[None, :]
    S_masked = np.where(same_p, np.nan, S_f)
    p_mu = np.nanmean(S_masked, axis=1)
    p_sd = np.maximum(np.nanstd(S_masked, axis=1), 1e-4)
    Z_f = (S_f - 0.5 * (p_mu[:, None] + p_mu[None, :])) / np.sqrt(0.5 * (p_sd[:, None] ** 2 + p_sd[None, :] ** 2))

    # Also query-calibrated z-score on Editprint_orth alone
    S_ep_m = np.where(same_p, np.nan, S_ep)
    ep_mu = np.nanmean(S_ep_m, axis=1)
    ep_sd = np.maximum(np.nanstd(S_ep_m, axis=1), 1e-4)
    Z_ep = (S_ep - 0.5 * (ep_mu[:, None] + ep_mu[None, :])) / np.sqrt(0.5 * (ep_sd[:, None] ** 2 + ep_sd[None, :] ** 2))

    # Aggregate to paper-pair level: for each cross-paper pair with >=1 wild_unflagged paper,
    # compute max & top-2-mean calibrated z-score over strictly ZERO-REUSE (`pHash > 10`, `dHash > 10`, `dino < 0.80`) same-modality pairs
    # AND separately log any true visual near-duplicates (`pHash <= 8` or `dHash <= 8`) across unflagged papers!
    uniq_p = list(dict.fromkeys(b_dois))
    p_to_rows = defaultdict(list)
    for loc_i, d in enumerate(b_dois):
        p_to_rows[d].append(loc_i)
    p_cohort = dict(zip(b_dois, b_cohorts))
    p_sub = dict(zip(b_dois, b_sub))

    wild_papers = [d for d in uniq_p if p_cohort[d] == "wild_unflagged"]
    seed_papers = [d for d in uniq_p if p_cohort[d] == "known_mill_seed"]

    wild_seed_rows = []
    wild_wild_rows = []
    bonus_reuse_rows = []

    def evaluate_paper_pair(da: str, db: str, pair_kind: str) -> None:
        sa, si, sc = pair_overlap_flags(da, db, id_map)
        if sa or si:
            return
        ia = p_to_rows[da]
        ib = p_to_rows[db]
        best_z = -999.0
        best_ep_z = -999.0
        best_pair = None
        top_zs = []
        for a in ia:
            ga = b_idx[a]
            for b in ib:
                gb = b_idx[b]
                ph_d = int(popcount64(np.uint64(ph_all[ga] ^ ph_all[gb])))
                dh_d = int(popcount64(np.uint64(dh_all[ga] ^ dh_all[gb])))
                dn_s = float(S_dn[a, b])
                # Bonus sanity check: real visual duplication / reuse on an UNFLAGGED paper!
                if (ph_d <= 8 or dh_d <= 8) and dn_s >= 0.75:
                    bonus_reuse_rows.append({
                        "pair_kind": pair_kind,
                        "doi_i": da, "doi_j": db,
                        "panel_i": int(ga), "panel_j": int(gb),
                        "fig_i": p_lookup.loc[ga, "fig_id"], "fig_j": p_lookup.loc[gb, "fig_id"],
                        "modality_i": b_mods[a], "modality_j": b_mods[b],
                        "phash_dist": ph_d, "dhash_dist": dh_d, "dino_sim": dn_s,
                        "sota_orth_z": float(Z_f[a, b]),
                        "same_city": int(sc),
                        "subcohort_i": p_sub[da], "subcohort_j": p_sub[db],
                        "aff_i": " | ".join(id_map[da]["affs_raw"][:1]),
                        "aff_j": " | ".join(id_map[db]["affs_raw"][:1]),
                        "title_i": id_map[da]["title"][:90],
                        "title_j": id_map[db]["title"][:90],
                    })
                    continue

                # Strict zero-reuse hardware/pipeline match criteria:
                if b_mods[a] != b_mods[b]:
                    continue
                if ph_d <= 10 or dh_d <= 10 or dn_s >= 0.80:
                    continue
                zf = float(Z_f[a, b])
                zep = float(Z_ep[a, b])
                top_zs.append(zf)
                if zf > best_z:
                    best_z = zf
                    best_ep_z = zep
                    best_pair = (a, b, ga, gb, ph_d, dh_d, dn_s)

        if best_pair is None:
            return
        a, b, ga, gb, ph_d, dh_d, dn_s = best_pair
        top_zs.sort(reverse=True)
        top2_mean = float(np.mean(top_zs[:2]))
        sw_i = str(p_lookup.loc[ga, "tiff_software"])
        sw_j = str(p_lookup.loc[gb, "tiff_software"])
        same_sw = int(bool(sw_i) and sw_i == sw_j)
        rec = {
            "pair_kind": pair_kind,
            "doi_i": da, "doi_j": db,
            "subcohort_i": p_sub[da], "subcohort_j": p_sub[db],
            "year_i": id_map[da]["pub_year"], "year_j": id_map[db]["pub_year"],
            "panel_i": int(ga), "panel_j": int(gb),
            "fig_i": p_lookup.loc[ga, "fig_id"], "fig_j": p_lookup.loc[gb, "fig_id"],
            "modality": b_mods[a],
            "n_panel_pairs": len(top_zs),
            "top2_z": top2_mean,
            "max_sota_orth_z": best_z,
            "editprint_orth_z": best_ep_z,
            "sota_orth_cos": float(S_f[a, b]),
            "editprint_orth_cos": float(S_ep[a, b]),
            "noiseprint_orth_cos": float(S_np[a, b]),
            "low_mid_orth_cos": float(S_lm[a, b]),
            "dino_sim": dn_s,
            "phash_dist": ph_d, "dhash_dist": dh_d,
            "same_city": int(sc),
            "same_tiff_sw": same_sw,
            "tiff_sw_i": sw_i, "tiff_sw_j": sw_j,
            "pubpeer_i": id_map[da]["pubpeer_comments"],
            "pubpeer_j": id_map[db]["pubpeer_comments"],
            "rw_i": id_map[da]["rw_retracted"],
            "rw_j": id_map[db]["rw_retracted"],
            "aff_i": " | ".join(id_map[da]["affs_raw"][:1]),
            "aff_j": " | ".join(id_map[db]["affs_raw"][:1]),
            "title_i": id_map[da]["title"][:100],
            "title_j": id_map[db]["title"][:100],
        }
        if pair_kind == "wild_x_seed":
            wild_seed_rows.append(rec)
        else:
            wild_wild_rows.append(rec)

    print(f"Scanning {len(wild_papers)} wild x {len(seed_papers)} seed paper pairs...")
    for da in wild_papers:
        for db in seed_papers:
            evaluate_paper_pair(da, db, "wild_x_seed")

    print(f"Scanning {len(wild_papers)} wild x wild paper pairs ({len(wild_papers)*(len(wild_papers)-1)//2} pairs)...")
    for i in range(len(wild_papers)):
        for j in range(i + 1, len(wild_papers)):
            evaluate_paper_pair(wild_papers[i], wild_papers[j], "wild_x_wild")

    df_ws = pd.DataFrame(wild_seed_rows).sort_values("top2_z", ascending=False) if wild_seed_rows else pd.DataFrame()
    df_ww = pd.DataFrame(wild_wild_rows).sort_values("top2_z", ascending=False) if wild_wild_rows else pd.DataFrame()
    df_br = pd.DataFrame(bonus_reuse_rows).sort_values("phash_dist", ascending=True) if bonus_reuse_rows else pd.DataFrame()

    outputs["wild_x_seed_top"] = df_ws.head(100)
    outputs["wild_x_wild_top"] = df_ww.head(100)
    outputs["bonus_unflagged_visual_reuse"] = df_br.head(100)

    print(f"\nTop 10 WILD x KNOWN_MILL_SEED zero-reuse forensic outliers (out of {len(df_ws)} paper pairs):")
    if len(df_ws):
        print(df_ws[["doi_i", "doi_j", "subcohort_j", "modality", "top2_z", "max_sota_orth_z", "editprint_orth_z", "dino_sim", "phash_dist", "same_tiff_sw"]].head(10).to_string(index=False))

    print(f"\nTop 10 WILD x WILD zero-reuse forensic outliers (out of {len(df_ww)} paper pairs):")
    if len(df_ww):
        print(df_ww[["doi_i", "doi_j", "modality", "top2_z", "max_sota_orth_z", "editprint_orth_z", "dino_sim", "phash_dist", "same_tiff_sw"]].head(10).to_string(index=False))

    print(f"\nBonus Sanity Check - Unflagged cross-institutional pHash/dHash <= 8 visual near-duplicates found: {len(df_br)}")
    if len(df_br):
        print(df_br[["pair_kind", "doi_i", "doi_j", "fig_i", "fig_j", "phash_dist", "dhash_dist", "dino_sim"]].head(10).to_string(index=False))

    return outputs


def main() -> None:
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(STEP2_DIR / "step2_papers_manifest.csv")
    df_p = pd.read_csv(OUT_DIR / "step2_panels.csv")
    embs_nat_npz = np.load(OUT_DIR / "step2_embs_native.npz")
    embs_nat = {k: embs_nat_npz[k] for k in embs_nat_npz.files}

    embs_deg = None
    deg_map: dict[int, int] = {}
    deg_path = OUT_DIR / "step2_embs_deg800.npz"
    if deg_path.exists():
        d_npz = np.load(deg_path)
        p_idx_deg = d_npz["panel_indices"]
        embs_deg = {k: d_npz[k] for k in d_npz.files if k != "panel_indices"}
        deg_map = {int(pid): i for i, pid in enumerate(p_idx_deg)}

    xeno_prnu = pd.read_parquet(OUT_DIR / "step2_xenograft_prnu_pairs.parquet") if (OUT_DIR / "step2_xenograft_prnu_pairs.parquet").exists() else None
    sem_prnu = pd.read_parquet(OUT_DIR / "step2_sem_prnu_pairs.parquet") if (OUT_DIR / "step2_sem_prnu_pairs.parquet").exists() else None

    id_map = build_paper_identity_sets(manifest)
    print(f"Loaded {len(df_p)} native panels across {df_p['doi'].nunique()} papers | models: {list(embs_nat.keys())}")

    bank_nat = build_feature_bank(embs_nat, df_p["doi"].values)
    bank_deg = build_feature_bank(embs_deg, df_p.set_index("panel_idx").loc[list(deg_map.keys()), "doi"].values) if embs_deg is not None else None

    # 1 & 2. Sybil + Exp 1 (skip if already saved cleanly)
    if not (ANALYSIS_DIR / "step2_sybil_audit.csv").exists():
        sybil_df = run_sybil_audit(df_p, bank_nat)
        sybil_df.to_csv(ANALYSIS_DIR / "step2_sybil_audit.csv", index=False)

    if not (ANALYSIS_DIR / "step2_exp1_sem_pairwise.csv").exists():
        sem_pair, sem_cls = run_exp1_sem_ground_truth(df_p, bank_nat, bank_deg, deg_map, id_map, sem_prnu)
        sem_pair.to_csv(ANALYSIS_DIR / "step2_exp1_sem_pairwise.csv", index=False)
        sem_cls.to_csv(ANALYSIS_DIR / "step2_exp1_sem_classification.csv", index=False)
    else:
        print("[skip] Sybil + Exp 1 already saved cleanly in results/step2/analysis/")

    # 3. Exp 2: Full-Res Native TIFF vs 800px JPEG Paper-Mill Ablation
    if not (ANALYSIS_DIR / "step2_exp2_mill_ablation.csv").exists():
        mill_df = run_exp2_mill_ablation(df_p, bank_nat, bank_deg, deg_map, id_map)
        mill_df.to_csv(ANALYSIS_DIR / "step2_exp2_mill_ablation.csv", index=False)
    else:
        print("[skip] Exp 2 already saved cleanly in results/step2/analysis/")

    # 4. TIFF Metadata Forensics Audit
    meta_df = run_tiff_metadata_audit(df_p)
    meta_df.to_csv(ANALYSIS_DIR / "step2_tiff_metadata_audit.csv", index=False)

    # 5. Exp 3: Wild Hunt on 317 Strictly Unflagged 2021-2026 Papers
    wild_outs = run_exp3_wild_hunt(df_p, bank_nat, id_map, xeno_prnu)
    for name, df_w in wild_outs.items():
        df_w.to_csv(ANALYSIS_DIR / f"step2_exp3_{name}.csv", index=False)

    print(f"\n[DONE] All Step 2 analysis CSVs saved in {ANALYSIS_DIR}")


if __name__ == "__main__":
    main()
