"""
Evaluation Metrics & Anti-Leakage Audits for Hardware-Noise Fingerprinting.

Computes:
  1. Pairwise verification (ROC-AUC, TPR@1%FPR, TPR@5%FPR, AP) across scientifically stratified splits:
     - all_cross_bio: same physical lab/unit (different biology/channel/plate) vs different unit (same biology/channel)
     - same_model_diff_unit: THE HARD CONTROL! Same exact camera/microscope model (e.g., Opera Phenix source_3 vs source_4,
       CV8000 source_6 vs source_10, iPhone 5c D05 vs D14 vs D18) - proves physical sensor instance vs camera model!
     - cross_model: different camera/microscope models imaging the same biological assay
     - same_lab_cross_exp: positive control on JUMP-CP source_7 vs source_13 (same physical lab, Compound vs CRISPR)
  2. Global ANN/Cosine Retrieval: Recall@1, Recall@5, mAP (excluding same-plate/same-well trivial neighbors when applicable)
  3. Content-Leakage Audit:
     - 5-fold Stratified CV linear probe accuracy predicting `instrument_id` vs predicting `biology_label`
     - Leakage Ratio = (bio_acc - chance) / (inst_acc - chance)
     - Spearman rank correlation between forensic similarity matrix and DINOv2 semantic similarity matrix
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder


def pairwise_metrics(scores: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    """Compute ROC-AUC, AP, TPR@1%FPR, TPR@5%FPR for binary pair arrays."""
    mask = np.isfinite(scores)
    scores = scores[mask]
    labels = labels[mask].astype(int)
    n_pos = int((labels == 1).sum())
    n_neg = int((labels == 0).sum())
    if n_pos < 5 or n_neg < 5:
        return {
            "n_pos": n_pos,
            "n_neg": n_neg,
            "roc_auc": float("nan"),
            "ap": float("nan"),
            "tpr_at_1fpr": float("nan"),
            "tpr_at_5fpr": float("nan"),
        }
    auc = float(roc_auc_score(labels, scores))
    ap = float(average_precision_score(labels, scores))
    fpr, tpr, _ = roc_curve(labels, scores)

    def _tpr_at(target_fpr: float) -> float:
        idx = np.searchsorted(fpr, target_fpr, side="right") - 1
        idx = int(np.clip(idx, 0, len(tpr) - 1))
        return float(tpr[idx])

    return {
        "n_pos": n_pos,
        "n_neg": n_neg,
        "roc_auc": auc,
        "ap": ap,
        "tpr_at_1fpr": _tpr_at(0.01),
        "tpr_at_5fpr": _tpr_at(0.05),
    }


def retrieval_metrics(
    sim_matrix: np.ndarray,
    labels: np.ndarray,
    exclude_same_group: np.ndarray | None = None,
) -> dict[str, float]:
    """
    Compute Recall@1, Recall@5, and mAP from an (N, N) similarity matrix.
    If exclude_same_group is provided (e.g., same biological channel or same plate/well),
    matches from the exact same group are masked out so retrieval MUST cross biological boundaries!
    """
    n = sim_matrix.shape[0]
    r1_list, r5_list, ap_list = [], [], []
    for i in range(n):
        valid = np.ones(n, dtype=bool)
        valid[i] = False
        if exclude_same_group is not None:
            # Exclude same-label items that also share the exact same biology/plate group
            same_grp = (labels == labels[i]) & (exclude_same_group == exclude_same_group[i])
            valid &= ~same_grp

        idx = np.where(valid)[0]
        y_true = (labels[idx] == labels[i]).astype(int)
        if y_true.sum() == 0:
            continue
        s = sim_matrix[i, idx]
        order = np.argsort(-s)
        y_sorted = y_true[order]

        r1_list.append(float(y_sorted[0]))
        r5_list.append(float(y_sorted[:5].max()))
        # AP
        precisions = np.cumsum(y_sorted) / (np.arange(len(y_sorted)) + 1.0)
        ap_list.append(float((precisions * y_sorted).sum() / y_sorted.sum()))

    if not r1_list:
        return {"recall_at_1": float("nan"), "recall_at_5": float("nan"), "map": float("nan"), "n_queries": 0}
    return {
        "recall_at_1": float(np.mean(r1_list)),
        "recall_at_5": float(np.mean(r5_list)),
        "map": float(np.mean(ap_list)),
        "n_queries": len(r1_list),
    }


def linear_probe_audit(embeddings: np.ndarray, target_labels: np.ndarray, n_splits: int = 5) -> dict[str, float]:
    """5-fold Stratified CV linear probe accuracy & chance baseline."""
    le = LabelEncoder()
    y = le.fit_transform(target_labels)
    classes, counts = np.unique(y, return_counts=True)
    if len(classes) < 2 or counts.min() < 2:
        return {"acc": float("nan"), "chance": float("nan"), "n_classes": int(len(classes))}
    k = min(n_splits, int(counts.min()))
    clf = LogisticRegression(max_iter=1000, C=1.0)
    cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=42)
    scores = cross_val_score(clf, embeddings, y, cv=cv, scoring="accuracy")
    chance = float(counts.max() / len(y))
    return {"acc": float(scores.mean()), "std": float(scores.std()), "chance": chance, "n_classes": int(len(classes))}


def semantic_leakage_spearman(forensic_sim: np.ndarray, dino_sim: np.ndarray) -> float:
    """Spearman rank correlation between off-diagonal forensic similarity and DINOv2 semantic similarity."""
    iu = np.triu_indices(forensic_sim.shape[0], k=1)
    a = forensic_sim[iu]
    b = dino_sim[iu]
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 10:
        return float("nan")
    rho, _ = spearmanr(a[m], b[m])
    return float(rho)


def build_track_a_pair_splits(df: pd.DataFrame) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """
    Build scientifically stratified upper-triangle pair indices and binary ground-truth labels
    for a single Track A dataset (A0_VISION, A1_JUMP, or A2_MIDOGPP).
    Returns dict[split_name] -> (pair_indices (M, 2), labels (M,)).
    """
    n = len(df)
    iu_i, iu_j = np.triu_indices(n, k=1)
    inst = df["instrument_id"].to_numpy()
    model = df["instrument_model"].to_numpy()
    lab = df["lab_id"].to_numpy()
    bio = df["biology_label"].to_numpy()
    cohort = df["plate_or_cohort"].to_numpy()

    same_inst = inst[iu_i] == inst[iu_j]
    same_lab = lab[iu_i] == lab[iu_j]
    same_model = model[iu_i] == model[iu_j]
    same_bio = bio[iu_i] == bio[iu_j]
    same_cohort = cohort[iu_i] == cohort[iu_j]

    splits: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    pairs_all = np.stack([iu_i, iu_j], axis=1)

    # 1. Overall hardware verification (all pairs, excluding identical well/plate same-bio trivial pairs)
    #    Positives: same physical lab (different biology if multi-biology exists, else different image)
    #    Negatives: different physical lab
    has_multi_bio = len(np.unique(bio)) > 1
    if has_multi_bio:
        pos_cross_bio = same_inst & (~same_bio)
        neg_same_bio = (~same_lab) & same_bio
        mask = pos_cross_bio | neg_same_bio
        splits["hard_cross_bio_vs_same_bio"] = (pairs_all[mask], pos_cross_bio[mask].astype(int))

        # 2. THE GOLD-STANDARD HARD CONTROL: Same Camera/Microscope Model, Different Physical Unit!
        pos_sm = same_inst & (~same_bio)
        neg_sm = (~same_lab) & same_model & same_bio
        # Restrict positives to models that actually have >=2 different physical labs
        models_multi_lab = set()
        for m_val, g in df.groupby("instrument_model"):
            if g["lab_id"].nunique() >= 2:
                models_multi_lab.add(m_val)
        in_multi = np.array([m in models_multi_lab for m in model])
        pos_sm = pos_sm & in_multi[iu_i]
        mask_sm = pos_sm | neg_sm
        splits["same_model_diff_unit_hard"] = (pairs_all[mask_sm], pos_sm[mask_sm].astype(int))

        # 3. Same-Model, Same-Biology (even stricter: same bio for positives too, different plate/well!)
        pos_sm_sb = same_inst & same_bio & (~same_cohort) & in_multi[iu_i]
        mask_sm_sb = pos_sm_sb | neg_sm
        splits["same_model_same_bio_diff_plate"] = (pairs_all[mask_sm_sb], pos_sm_sb[mask_sm_sb].astype(int))
    else:
        # VISION: natural_scene vs natural_scene across same-model physical cameras
        pos_all = same_inst & (~same_cohort | True)
        neg_all = ~same_lab
        splits["all_units"] = (pairs_all, same_inst.astype(int))

        # Exact same camera model (iPhone 5c D05 vs D14 vs D18; iPhone 6 D06 vs D15)
        mask_sm = same_model
        splits["same_model_diff_unit_hard"] = (pairs_all[mask_sm], same_inst[mask_sm].astype(int))

    # 4. Cross-Model verification (different camera/microscope models, same biology)
    neg_cm = (~same_lab) & (~same_model) & (same_bio if has_multi_bio else True)
    pos_cm = same_inst & ((~same_bio) if has_multi_bio else True)
    mask_cm = pos_cm | neg_cm
    splits["cross_model"] = (pairs_all[mask_cm], pos_cm[mask_cm].astype(int))

    # 5. JUMP-CP Special Positive Control: source_7 vs source_13 (SAME physical lab, different experiments!)
    is_7_13 = ((inst[iu_i] == "source_7") & (inst[iu_j] == "source_13")) | (
        (inst[iu_i] == "source_13") & (inst[iu_j] == "source_7")
    )
    if is_7_13.sum() >= 5:
        neg_other = (~same_lab) & (
            (inst[iu_i] == "source_7")
            | (inst[iu_j] == "source_7")
            | (inst[iu_i] == "source_13")
            | (inst[iu_j] == "source_13")
        )
        mask_713 = is_7_13 | neg_other
        splits["jump_source7_vs_13_same_lab"] = (pairs_all[mask_713], is_7_13[mask_713].astype(int))

    return splits
