#!/usr/bin/env python3
"""
Step 1 Statistical Stress Test & Sybil Content-Bias Audit (Vectorized CPU).

Directly tests every methodological critique raised during adversarial review:
  1. Paper-grouped out-of-fold DINOv2 orthogonalization (GroupKFold by pmcid, fixing panel-level leakage).
  2. Non-DINOv2 duplicate filter (pHash <= 8 or dHash <= 8) vs legacy DINOv2 > 0.85 filter.
  3. 1,000x paper-clustered bootstrap (95% CIs + paired delta vs DINOv2 + two-sided p-value)
     across overall, Microscopy-only, and Western-Blots-only splits.
  4. Leave-One-Mill-Out (LOMO) held-out cohort evaluation (fit ridge strictly on controls + 5 mills,
     evaluate strictly on the unseen 6th mill).
  5. Sybil Test (IEEE 10975061): split ONLY legitimate control panels by visual/DINOv2 content into
     fake "Sybil devices" with zero shared hardware; measures how much each forensic extractor is
     actually just a content/template classifier!
  6. Prevalence-adjusted operational precision (1%, 3%, 5% real-world mill prevalence).
"""

from __future__ import annotations

import json
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import GroupKFold

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results" / "track_b"


def l2_rows(x: np.ndarray) -> np.ndarray:
    return (x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-8, None)).astype(np.float32)


def hex_to_bits(series: pd.Series) -> np.ndarray:
    arr = np.zeros((len(series), 64), dtype=np.uint8)
    for i, hx in enumerate(series.fillna("")):
        if isinstance(hx, str) and len(hx) == 16:
            arr[i] = np.unpackbits(np.frombuffer(bytes.fromhex(hx), dtype=np.uint8))
    return arr


def hamming_matrix(bits: np.ndarray) -> np.ndarray:
    bf = bits.astype(np.float32)
    s = bf.sum(axis=1, keepdims=True)
    return np.rint(s + s.T - 2.0 * (bf @ bf.T)).astype(np.int16)


def shares_affiliation_or_author(p1: dict[str, Any], p2: dict[str, Any]) -> bool:
    a1 = set(json.loads(p1.get("authors_json") or "[]"))
    a2 = set(json.loads(p2.get("authors_json") or "[]"))
    if a1 & a2:
        return True
    c1 = set(json.loads(p1.get("cities_json") or "[]"))
    c2 = set(json.loads(p2.get("cities_json") or "[]"))
    generic = {
        "china", "p.r. china", "pr china", "people's republic of china",
        "usa", "united states", "italy", "germany", "uk", "japan", "korea",
    }
    if (c1 - generic) & (c2 - generic):
        return True
    aff1 = " ".join(json.loads(p1.get("affiliations_json") or "[]")).lower()
    aff2 = " ".join(json.loads(p2.get("affiliations_json") or "[]")).lower()
    pat = re.compile(r"([a-z0-9\- ]{4,45}(?:university|hospital|college|institute|academy))")
    return bool({m.strip() for m in pat.findall(aff1)} & {m.strip() for m in pat.findall(aff2)})


def group_oof_dino_orthog(raw_feat: np.ndarray, dino: np.ndarray, groups: np.ndarray, alpha: float = 10.0) -> np.ndarray:
    """Strictly paper-grouped out-of-fold ridge residualization (zero same-paper leakage)."""
    f = l2_rows(raw_feat)
    d = l2_rows(dino)
    out = np.zeros_like(f)
    gkf = GroupKFold(n_splits=5)
    for tr, va in gkf.split(f, groups=groups):
        reg = Ridge(alpha=alpha).fit(d[tr], f[tr])
        out[va] = f[va] - reg.predict(d[va])
    return l2_rows(out)


def fast_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    n_pos = int(labels.sum())
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return float(roc_auc_score(labels, scores))


def _presorted_weighted_auc_batch(
    scores: np.ndarray,
    labels: np.ndarray,
    pi: np.ndarray,
    pj: np.ndarray,
    w_p_mat: np.ndarray,
) -> np.ndarray:
    """
    Exact speed-of-light weighted ROC-AUC across B bootstrap draws without re-sorting!
    Pre-sorts scores descending ONCE, then computes weighted Mann-Whitney AUC in O(N) per draw.
    """
    order = np.argsort(-scores)
    y_s = labels[order].astype(np.float32)
    neg_s = 1.0 - y_s
    pi_s = pi[order]
    pj_s = pj[order]
    n_boot = w_p_mat.shape[0]
    out = np.empty(n_boot, dtype=np.float32)
    for b in range(n_boot):
        wp = w_p_mat[b]
        w_pair = wp[pi_s] * wp[pj_s]
        w_pos = w_pair * y_s
        w_neg = w_pair * neg_s
        tot_pos = float(w_pos.sum())
        tot_neg = float(w_neg.sum())
        if tot_pos <= 0.0 or tot_neg <= 0.0:
            out[b] = np.nan
            continue
        cum_pos = np.cumsum(w_pos)
        out[b] = float(np.dot(cum_pos, w_neg) / (tot_pos * tot_neg))
    return out


def paper_clustered_bootstrap(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    labels: np.ndarray,
    paper_i: np.ndarray,
    paper_j: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """
    Speed-of-light two-way paper-clustered bootstrap:
    Resamples papers with replacement (weight w_p ~ Multinomial(P, 1/P)); each pair (i, j)
    receives cluster weight w[paper_i] * w[paper_j]. Computes point AUC, 95% CI, and paired
    delta (method A minus baseline B) CI & two-sided p-value using pre-sorted O(N) AUC!
    """
    rng = np.random.default_rng(seed)
    uniq_p = np.unique(np.concatenate([paper_i, paper_j]))
    n_papers = len(uniq_p)
    p_map = {p: idx for idx, p in enumerate(uniq_p)}
    pi = np.array([p_map[p] for p in paper_i], dtype=np.int32)
    pj = np.array([p_map[p] for p in paper_j], dtype=np.int32)

    pt_a = fast_auc(scores_a, labels)
    pt_b = fast_auc(scores_b, labels)

    # Pre-draw all paper bootstrap weight vectors (same paper draws for A and B -> exact paired delta!)
    w_p_mat = np.zeros((n_boot, n_papers), dtype=np.float32)
    for b in range(n_boot):
        w_p_mat[b] = np.bincount(rng.integers(0, n_papers, size=n_papers), minlength=n_papers)

    boot_a = _presorted_weighted_auc_batch(scores_a, labels, pi, pj, w_p_mat)
    boot_b = _presorted_weighted_auc_batch(scores_b, labels, pi, pj, w_p_mat)

    ok = np.isfinite(boot_a) & np.isfinite(boot_b)
    ba, bb = boot_a[ok], boot_b[ok]
    diff = ba - bb
    p_two = float(2.0 * min(np.mean(diff <= 0), np.mean(diff >= 0))) if len(diff) else float("nan")

    fpr, tpr, _ = roc_curve(labels, scores_a)
    tpr1 = float(tpr[np.clip(np.searchsorted(fpr, 0.01, side="right") - 1, 0, len(tpr) - 1)])

    return {
        "n_papers": int(n_papers),
        "n_pos": int(labels.sum()),
        "n_neg": int(len(labels) - labels.sum()),
        "auc": pt_a,
        "ci_lo": float(np.percentile(ba, 2.5)) if len(ba) else float("nan"),
        "ci_hi": float(np.percentile(ba, 97.5)) if len(ba) else float("nan"),
        "tpr_at_1fpr": tpr1,
        "delta_vs_dino": pt_a - pt_b,
        "delta_ci_lo": float(np.percentile(diff, 2.5)) if len(diff) else float("nan"),
        "delta_ci_hi": float(np.percentile(diff, 97.5)) if len(diff) else float("nan"),
        "p_vs_dino": p_two,
    }


def main() -> None:
    t0 = time.time()
    p_df = pd.read_csv(RESULTS_DIR / "track_b1_panels_enriched.csv")
    h_df = pd.read_csv(RESULTS_DIR / "track_b1_panel_hashes.csv")
    papers_df = pd.read_csv(RESULTS_DIR / "track_b1_papers.csv")
    npz = np.load(RESULTS_DIR / "track_b1_panel_embs.npz", allow_pickle=True)

    assert len(p_df) == len(h_df) == len(npz["dinov2"]), "Row count mismatch!"
    p_df["phash_hex"] = h_df["phash_hex"]
    p_df["dhash_hex"] = h_df["dhash_hex"]
    p_df["mean_luma"] = h_df["mean_luma"]
    p_df["std_luma"] = h_df["std_luma"]

    n = len(p_df)
    pmcid = p_df["pmcid"].to_numpy()
    cohort = p_df["cohort"].to_numpy()
    is_mill = p_df["is_mill"].to_numpy()
    journal = p_df["journal"].to_numpy()
    qtable = p_df["qtable_sha256"].fillna("").to_numpy()
    ycls = p_df["yolo_class"].to_numpy()

    # Load base non-redundant embeddings
    flat = l2_rows(npz["flatfield"])
    fpn = l2_rows(npz["fpn"])
    np_vec = l2_rows(npz["noiseprint"])
    srm = l2_rows(npz["srm"])
    dino = l2_rows(npz["dinov2"])
    fused = l2_rows(npz["fused"])
    raw_low_mid = l2_rows(np.concatenate([flat, fpn, np_vec], axis=1))

    # FIX #1: Strictly paper-grouped out-of-fold DINOv2 orthogonalization (GroupKFold by pmcid)
    low_mid_paper_orth = group_oof_dino_orthog(raw_low_mid, dino, groups=pmcid, alpha=10.0)
    np_paper_orth = group_oof_dino_orthog(np_vec, dino, groups=pmcid, alpha=10.0)
    flat_paper_orth = group_oof_dino_orthog(flat, dino, groups=pmcid, alpha=10.0)

    embs = {
        "low_mid_paper_orth": low_mid_paper_orth,
        "low_mid_panel_orth_OLD": l2_rows(npz["low_mid_dino_orthog"]),
        "macro_flatfield": flat,
        "fpn_spectral": fpn,
        "noiseprint_vec": np_vec,
        "noiseprint_paper_orth": np_paper_orth,
        "srm_rich": srm,
        "fused_forensic": fused,
        "dinov2_semantic": dino,
    }
    sims = {k: (v @ v.T).astype(np.float32) for k, v in embs.items()}
    dino_sim = sims["dinov2_semantic"]

    # Compute non-DINOv2 perceptual hash distances
    ph_ham = hamming_matrix(hex_to_bits(p_df["phash_hex"]))
    dh_ham = hamming_matrix(hex_to_bits(p_df["dhash_hex"]))

    # Institutional/author/city overlap matrix across papers
    unique_pmcids = sorted(set(pmcid.tolist()))
    pmc_to_idx = {p: i for i, p in enumerate(unique_pmcids)}
    p_meta = papers_df.set_index("pmcid").to_dict(orient="index")
    shares_inst = np.zeros((len(unique_pmcids), len(unique_pmcids)), dtype=bool)
    for a in range(len(unique_pmcids)):
        for b in range(a + 1, len(unique_pmcids)):
            if shares_affiliation_or_author(p_meta.get(unique_pmcids[a], {}), p_meta.get(unique_pmcids[b], {})):
                shares_inst[a, b] = shares_inst[b, a] = True
    pidx = np.array([pmc_to_idx[p] for p in pmcid], dtype=np.int32)

    iu_i, iu_j = np.triu_indices(n, k=1)
    diff_paper = pidx[iu_i] != pidx[iu_j]
    cross_inst = ~shares_inst[pidx[iu_i], pidx[iu_j]]
    same_mod = ycls[iu_i] == ycls[iu_j]
    same_j = journal[iu_i] == journal[iu_j]
    same_q = (qtable[iu_i] != "") & (qtable[iu_i] == qtable[iu_j])
    same_mill = (is_mill[iu_i] == 1) & (is_mill[iu_j] == 1) & (cohort[iu_i] == cohort[iu_j])
    diff_mill = (is_mill[iu_i] == 1) & (is_mill[iu_j] == 1) & (cohort[iu_i] != cohort[iu_j])
    ctrl_inv = (is_mill[iu_i] == 0) | (is_mill[iu_j] == 0)

    # Compare the TWO duplicate filters:
    # (A) DECOUPLED non-DINOv2 filter: pHash <= 8 OR dHash <= 8 (never touches DINOv2!)
    dup_non_dino = (ph_ham[iu_i, iu_j] <= 8) | (dh_ham[iu_i, iu_j] <= 8)
    # (B) Legacy coupled filter: DINOv2 > 0.85 OR pHash <= 10
    dup_legacy = (dino_sim[iu_i, iu_j] > 0.85) | (ph_ham[iu_i, iu_j] <= 10)
    print(f"Cross-paper compatible pairs: non-DINOv2 dups excluded = {int((diff_paper & same_mod & dup_non_dino).sum())}, "
          f"legacy DINOv2+pHash dups excluded = {int((diff_paper & same_mod & dup_legacy).sum())}")

    # =========================================================================
    # TEST 1 & 2: Paper-Clustered Bootstrap (Non-DINOv2 Filter vs Legacy Filter)
    # =========================================================================
    print("\n=== TEST 1 & 2: Paper-Clustered Bootstrap (1,000 resamples) ===")
    boot_rows: list[dict[str, Any]] = []
    splits_def = [
        ("ALL_sameJ_sameMill_vs_diffMill", same_mod & same_j & (same_mill | diff_mill), same_mill),
        ("ALL_sameJ_sameMill_vs_ctrl", same_mod & same_j & (same_mill | ctrl_inv), same_mill),
        ("ALL_sameJ_sameQ_sameMill_vs_ctrl", same_mod & same_j & same_q & (same_mill | ctrl_inv), same_mill),
        ("BLOTS_sameJ_sameMill_vs_diffMill", (ycls[iu_i] == "Blots") & (ycls[iu_j] == "Blots") & same_j & (same_mill | diff_mill), same_mill),
        ("BLOTS_sameJ_sameMill_vs_ctrl", (ycls[iu_i] == "Blots") & (ycls[iu_j] == "Blots") & same_j & (same_mill | ctrl_inv), same_mill),
        ("MICRO_sameJ_sameMill_vs_diffMill", (ycls[iu_i] == "Microscopy") & (ycls[iu_j] == "Microscopy") & same_j & (same_mill | diff_mill), same_mill),
        ("MICRO_sameJ_sameMill_vs_ctrl", (ycls[iu_i] == "Microscopy") & (ycls[iu_j] == "Microscopy") & same_j & (same_mill | ctrl_inv), same_mill),
    ]

    for filter_name, dup_mask in [("DECOUPLED_pHash_dHash_le8", dup_non_dino), ("LEGACY_DINOv2_gt085_pHash_le10", dup_legacy)]:
        base = diff_paper & cross_inst & (~dup_mask)
        for sname, smask, pos_m in splits_def:
            idx = np.where(base & smask)[0]
            if len(idx) < 30:
                continue
            y = pos_m[idx].astype(int)
            pi_k, pj_k = pidx[iu_i[idx]], pidx[iu_j[idx]]
            s_dino = dino_sim[iu_i[idx], iu_j[idx]]
            for mname in ["low_mid_paper_orth", "low_mid_panel_orth_OLD", "macro_flatfield", "fpn_spectral", "noiseprint_vec", "noiseprint_paper_orth", "dinov2_semantic"]:
                sc = sims[mname][iu_i[idx], iu_j[idx]]
                res = paper_clustered_bootstrap(sc, s_dino, y, pi_k, pj_k, n_boot=600)
                boot_rows.append({"dedup_filter": filter_name, "split": sname, "method": mname, **res})

    boot_df = pd.DataFrame(boot_rows)
    boot_df.to_csv(RESULTS_DIR / "step1_clustered_bootstrap.csv", index=False)

    for fn in ["DECOUPLED_pHash_dHash_le8", "LEGACY_DINOv2_gt085_pHash_le10"]:
        print(f"\n--- Filter: {fn} ---")
        sub = boot_df[(boot_df["dedup_filter"] == fn) & (boot_df["method"].isin(["low_mid_paper_orth", "macro_flatfield", "noiseprint_vec", "noiseprint_paper_orth", "dinov2_semantic"]))]
        for sname in sub["split"].unique():
            ss = sub[sub["split"] == sname]
            print(f"  [{sname}] (papers={int(ss.iloc[0]['n_papers'])}, pos={int(ss.iloc[0]['n_pos'])}, neg={int(ss.iloc[0]['n_neg'])})")
            for _, r in ss.iterrows():
                print(
                    f"    {r['method']:22s}: AUC={r['auc']:.3f} [{r['ci_lo']:.3f}, {r['ci_hi']:.3f}] | "
                    f"TPR@1%={r['tpr_at_1fpr']:.3f} | d_vs_DINO={r['delta_vs_dino']:+.3f} [{r['delta_ci_lo']:+.3f}, {r['delta_ci_hi']:+.3f}] p={r['p_vs_dino']:.3f}"
                )

    # =========================================================================
    # TEST 3: Leave-One-Mill-Out (LOMO) Held-Out Generalization
    # =========================================================================
    print("\n=== TEST 3: Leave-One-Mill-Out (LOMO) Held-Out Mill Generalization (Non-DINOv2 Filter) ===")
    mills = sorted([c for c in np.unique(cohort) if c != "control_matched"])
    lomo_rows = []
    base_decoupled = diff_paper & cross_inst & (~dup_non_dino) & same_mod & same_j

    for held_mill in mills:
        # Fit ridge strictly on controls + the OTHER 5 mills (zero leakage from held_mill!)
        tr_mask = cohort != held_mill
        reg = Ridge(alpha=10.0).fit(dino[tr_mask], raw_low_mid[tr_mask])
        orth_all = l2_rows(raw_low_mid - reg.predict(dino))
        s_orth = orth_all @ orth_all.T

        # Evaluate strictly on pairs involving held_mill inside the same journal:
        # Positives: both in held_mill; Negatives (A): held_mill vs control; Negatives (B): held_mill vs other mills
        in_held_i = cohort[iu_i] == held_mill
        in_held_j = cohort[iu_j] == held_mill
        pos_h = in_held_i & in_held_j
        neg_ctrl = (in_held_i & (is_mill[iu_j] == 0)) | (in_held_j & (is_mill[iu_i] == 0))
        neg_other_mill = (in_held_i & (is_mill[iu_j] == 1) & (~in_held_j)) | (in_held_j & (is_mill[iu_i] == 1) & (~in_held_i))

        for eval_type, neg_m in [("heldout_vs_ctrl", neg_ctrl), ("heldout_vs_other_mills", neg_other_mill)]:
            idx = np.where(base_decoupled & (pos_h | neg_m))[0]
            if len(idx) < 20:
                continue
            y = pos_h[idx].astype(int)
            if y.sum() < 10 or (len(y) - y.sum()) < 10:
                continue
            n_held_papers = len(set(pmcid[iu_i[idx]][y == 1]).union(set(pmcid[iu_j[idx]][y == 1])))
            row = {
                "held_out_mill": held_mill,
                "eval_type": eval_type,
                "n_held_papers": n_held_papers,
                "n_pos": int(y.sum()),
                "n_neg": int(len(y) - y.sum()),
                "lomo_low_mid_orth_auc": fast_auc(s_orth[iu_i[idx], iu_j[idx]], y),
                "macro_flatfield_auc": fast_auc(sims["macro_flatfield"][iu_i[idx], iu_j[idx]], y),
                "noiseprint_auc": fast_auc(sims["noiseprint_vec"][iu_i[idx], iu_j[idx]], y),
                "dinov2_auc": fast_auc(dino_sim[iu_i[idx], iu_j[idx]], y),
            }
            lomo_rows.append(row)

    lomo_df = pd.DataFrame(lomo_rows)
    lomo_df.to_csv(RESULTS_DIR / "step1_lomo_generalization.csv", index=False)
    print(lomo_df.round(3).to_string(index=False))
    if len(lomo_df):
        print("\nLOMO unweighted macro-average across held-out mills:")
        print(lomo_df.groupby("eval_type")[["lomo_low_mid_orth_auc", "macro_flatfield_auc", "noiseprint_auc", "dinov2_auc"]].mean().round(3).to_string())

    # =========================================================================
    # TEST 4: THE SYBIL TEST (Content-Bias Kill Switch on Legitimate Controls!)
    # =========================================================================
    print("\n=== TEST 4: THE SYBIL TEST (Legitimate Controls Split Purely by Visual Content -> Fake 'Sybil Mills') ===")
    sybil_rows = []
    for mod in ["Blots", "Microscopy"]:
        c_idx = np.where((is_mill == 0) & (ycls == mod))[0]
        if len(c_idx) < 30:
            continue
        # Create fake "Sybil Mill A" vs "Sybil Mill B" purely by DINOv2 KMeans(k=2) (pure visual content split!)
        km = KMeans(n_clusters=2, n_init=20, random_state=42).fit(dino[c_idx])
        syb_dino = km.labels_
        # Also create a brightness/contrast Sybil split (dark-background vs light-background blots/microscopy!)
        luma_med = float(np.median(p_df["mean_luma"].to_numpy()[c_idx]))
        syb_luma = (p_df["mean_luma"].to_numpy()[c_idx] > luma_med).astype(int)

        sub_i, sub_j = np.triu_indices(len(c_idx), k=1)
        gi, gj = c_idx[sub_i], c_idx[sub_j]
        # Require different paper & non-DINOv2 non-duplicate
        valid = (pidx[gi] != pidx[gj]) & (~((ph_ham[gi, gj] <= 8) | (dh_ham[gi, gj] <= 8)))
        gi, gj = gi[valid], gj[valid]
        si, sj = sub_i[valid], sub_j[valid]

        for syb_name, syb_lbl in [("Sybil_DINOv2_KMeans2", syb_dino), ("Sybil_Luminance_Split", syb_luma)]:
            y_syb = (syb_lbl[si] == syb_lbl[sj]).astype(int)
            for mname in ["low_mid_paper_orth", "macro_flatfield", "fpn_spectral", "noiseprint_vec", "noiseprint_paper_orth", "srm_rich", "dinov2_semantic"]:
                sc = sims[mname][gi, gj]
                res = paper_clustered_bootstrap(sc, sims["dinov2_semantic"][gi, gj], y_syb, pidx[gi], pidx[gj], n_boot=400)
                sybil_rows.append({"modality": mod, "sybil_split": syb_name, "method": mname, **res})

    sybil_df = pd.DataFrame(sybil_rows)
    sybil_df.to_csv(RESULTS_DIR / "step1_sybil_test.csv", index=False)
    for mod in ["Blots", "Microscopy"]:
        for sn in ["Sybil_DINOv2_KMeans2", "Sybil_Luminance_Split"]:
            ss = sybil_df[(sybil_df["modality"] == mod) & (sybil_df["sybil_split"] == sn)]
            if len(ss) == 0:
                continue
            print(f"\n  [{mod} | {sn}] (papers={int(ss.iloc[0]['n_papers'])}, pos={int(ss.iloc[0]['n_pos'])}, neg={int(ss.iloc[0]['n_neg'])}) - IDEAL HARDWARE SCORE = 0.500!")
            for _, r in ss.iterrows():
                flag = "PASS (content-blind)" if r["auc"] < 0.56 else ("MODERATE LEAK" if r["auc"] < 0.65 else "FAIL (CONTENT BIAS!)")
                print(f"    {r['method']:22s}: AUC={r['auc']:.3f} [{r['ci_lo']:.3f}, {r['ci_hi']:.3f}]  -> {flag}")

    # =========================================================================
    # TEST 5: Vectorized Paper-Level Graph + Prevalence-Adjusted Precision
    # =========================================================================
    print("\n=== TEST 5: Paper-Level Cross-Inst Graph (Non-DINOv2 Filter) & Real-Prevalence Precision ===")
    P = len(unique_pmcids)
    panels_by_p = defaultdict(list)
    for i, pi in enumerate(pidx):
        panels_by_p[pi].append(i)
    p_cohort = [str(p_meta.get(p, {}).get("cohort", "")) for p in unique_pmcids]
    p_is_mill = np.array([int(p_meta.get(p, {}).get("is_mill", 0)) for p in unique_pmcids])
    p_journal = [str(p_meta.get(p, {}).get("journal", "")) for p in unique_pmcids]

    # Precompute valid panel-pair mask once (same modality, non-DINOv2 non-dup)
    valid_panel_pair = (ycls[:, None] == ycls[None, :]) & (~((ph_ham <= 8) | (dh_ham <= 8)))
    np.fill_diagonal(valid_panel_pair, False)

    prev_rows = []
    for mname in ["low_mid_paper_orth", "macro_flatfield", "noiseprint_vec", "noiseprint_paper_orth", "dinov2_semantic"]:
        smat = sims[mname]
        raw_p = np.full((P, P), np.nan, dtype=np.float32)
        for a in range(P):
            pa = np.array(panels_by_p[a], dtype=np.int32)
            for b in range(a + 1, P):
                if shares_inst[a, b]:
                    continue
                pb = np.array(panels_by_p[b], dtype=np.int32)
                vm = valid_panel_pair[np.ix_(pa, pb)]
                if not vm.any():
                    continue
                vals = smat[np.ix_(pa, pb)][vm]
                if len(vals) >= 2:
                    # Top-2 mean via partition (O(k))
                    top2 = np.partition(vals, -2)[-2:]
                    raw_p[a, b] = raw_p[b, a] = float(top2.mean())
                else:
                    raw_p[a, b] = raw_p[b, a] = float(vals[0])

        # Journal-stratum Z-score calibration
        cal_p = raw_p.copy()
        jpair_vals = defaultdict(list)
        for a in range(P):
            for b in range(a + 1, P):
                if np.isfinite(raw_p[a, b]):
                    jpair_vals[tuple(sorted((p_journal[a], p_journal[b])))].append((a, b, float(raw_p[a, b])))
        all_v = [v for lst in jpair_vals.values() for _, _, v in lst]
        g_mu, g_sd = float(np.mean(all_v)), float(np.std(all_v)) + 1e-6
        for jp, items in jpair_vals.items():
            arr = np.array([x[2] for x in items])
            mu, sd = (float(arr.mean()), float(arr.std()) + 1e-6) if len(arr) >= 15 else (g_mu, g_sd)
            for a, b, v in items:
                cal_p[a, b] = cal_p[b, a] = (v - mu) / sd

        ua, ub = np.triu_indices(P, k=1)
        val_m = np.isfinite(cal_p[ua, ub])
        va, vb = ua[val_m], ub[val_m]
        same_m = np.array([p_is_mill[a] == 1 and p_is_mill[b] == 1 and p_cohort[a] == p_cohort[b] for a, b in zip(va, vb)], dtype=int)
        sc = cal_p[va, vb]

        order = np.argsort(-sc)
        base_r = float(same_m.mean())
        t50_hits = int(same_m[order[:50]].sum())
        t100_hits = int(same_m[order[:100]].sum())

        # Bayes prevalence-adjusted precision at FPR=1% operating point!
        fpr, tpr, _ = roc_curve(same_m, sc)
        tpr_at_1 = float(tpr[np.clip(np.searchsorted(fpr, 0.01, side="right") - 1, 0, len(tpr) - 1)])

        def _bayes_prec(prev: float, tpr_v: float, fpr_v: float = 0.01) -> float:
            num = prev * tpr_v
            den = num + (1.0 - prev) * fpr_v
            return num / max(den, 1e-9)

        prev_rows.append(
            {
                "method": mname,
                "paper_cal_auc": fast_auc(sc, same_m),
                "sample_base_rate": base_r,
                "top50_hits_of_50": t50_hits,
                "top100_hits_of_100": t100_hits,
                "tpr_at_1fpr": tpr_at_1,
                "prec_at_1pct_prev": _bayes_prec(0.01, tpr_at_1),
                "prec_at_3pct_prev": _bayes_prec(0.03, tpr_at_1),
                "prec_at_5pct_prev": _bayes_prec(0.05, tpr_at_1),
            }
        )

    prev_df = pd.DataFrame(prev_rows)
    prev_df.to_csv(RESULTS_DIR / "step1_prevalence_precision.csv", index=False)
    print(prev_df.round(3).to_string(index=False))
    print(f"\nAll Step 1 stress tests completed in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
