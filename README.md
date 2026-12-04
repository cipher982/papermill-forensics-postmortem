# Paper-Mill Forensics Post-Mortem

This repository documents a negative result. We tried to build a blind, scalable method to link unrelated scientific papers back to shared paper mills without relying on duplicated photos. First we pushed hard on camera sensor-noise forensics and recent neural forensic models at full publisher resolution. When that broke down in the wild, we pivoted to two deterministic, zero-GPU metadata and raw-blot checks. After adversarial review and a 1,791-paper verification sweep, both pivots broke down too.

We are publishing this post-mortem, the code, and the aggregate result tables so other researchers and integrity sleuths can see what failed, why it failed, and which traps to avoid.

## Fairness Note on Cited Papers

Several unflagged open-access PLOS ONE papers are named below strictly to explain specific false positives, software templates, and benign workflow confounds we encountered. None of those unflagged papers showed confirmed misconduct in our checks.

## Summary of Outcomes

| Track | Hypothesis | Dataset Tested | Outcome |
|---|---|---|---|
| Phase 1A: Controlled microscopy | Sensor noise separates identical-model microscopes across degradations | 575 microscopy images (JUMP-CP, MIDOG++) | Works on pixel-aligned lossless images (0.997-0.9998 AUC at T0), collapses to 0.501 on random crops |
| Phase 1B: PMC Open Access mills | Deconfounded noise residuals link known paper mills across institutions | 285 papers, 3,145 panels (6 named mills + controls) | Statistically above chance (0.674 AUC vs 0.479 DINOv2), but `low_mid_paper_orth` reached only 2.1-6.2% precision at 1-3% prevalence |
| Phase 2: Native PLOS ONE TIFFs + GPU | Full native lossless resolution + 2026 forensic models enable blind wild hunting | 724 papers, 4,514 native TIFF panels, 317 unflagged oncology papers | Parked. Publisher Photoshop re-baking and vector grids dominate top outliers; 0 wild catches |
| Pivot Spike B: Raw vs main Western blots | Matching main-figure blots to `S1 Raw images.pdf` catches hidden duplication | 71 unflagged 2021-2026 PLOS ONE papers (418 strips vs 985 raw gels) | Parked. 3 initial flags dropped to 0 confirmed misconduct cases on full-res review |
| Pivot Spike A v2: Adobe XMP lineage | Shared Photoshop `DocumentID` / `DocumentAncestors` link hidden mill clusters | 1,791 PLOS ONE papers targeted, 1,748 harvested (11,135 figures, 275 known retracted/mill controls) | Parked. 0/275 positive-control recall; downloading public TIFFs pollutes `DocumentAncestors` |

## 1. The Initial Idea

Most image-integrity tools (such as ImageTwin and Proofig) look for visual reuse: the same Western blot band, microscopy field, or tumor photo pasted into two different figures. A paper mill that runs real bench work on one shared microscope or gel imager, then sells distinct datasets to unrelated hospitals, leaves no duplicated pixels for visual matchers to find.

Digital camera forensics offered a possible angle. Every physical image sensor has tiny manufacturing defects (photo-response non-uniformity, or PRNU), fixed-pattern row/column banding, and optical flat-field vignetting. If a faint trace of that hardware or imaging pipeline survives publication, you could link scientifically distinct papers from unrelated institutions without any pixel overlap.

## 2. Experimental Design and the AI-Forward Push

### Phase 1A: Controlled Ground Truth and Content Leakage

Before touching real paper mills, we tested whether hardware attribution works under publishing degradations on controlled microscopy corpora: raw 16-bit fluorescence images from JUMP-CP (different physical units of the exact same Opera Phenix and Yokogawa CV8000 microscope models) and 8-bit brightfield H&E scanner crops from MIDOG++. We passed 575 images through six deterministic degradation stages (`T0` raw 16-bit through `T4` 0.25x resize + JPEG Q=60) in `src/degradation.py` and `src/extractors.py`.

![Track A hardware fingerprint survival across publishing degradations](figures/fig1_track_a_degradation_curves.png)

Three results shaped everything after:

1. Classical wavelet PRNU separated different physical units of the exact same microscope model at 0.9998 ROC-AUC (Opera Phenix) and 0.9972 ROC-AUC (Yokogawa CV8000) on pixel-aligned 16-bit lossless images (`T0`; 8-bit lossless `T0b` stayed nearly identical at 0.992 vs 0.994 pooled).
2. Random unaligned cropping (`T1`) dropped pixel-aligned PRNU straight to chance (0.501 AUC).
3. Fused shift-invariant noise embeddings (`Noiseprint++`, `SRM-30`, 1D FPN) leaked biological content (0.40-0.46 Spearman correlation with `DINOv2` embeddings; 62-73% biological channel probe accuracy). Fitting out-of-fold ridge regression from `DINOv2` to each forensic vector and taking the residual (`DINOv2`-orthogonalization) removed biological leakage (-0.003 Spearman correlation) and raised cross-biology hardware verification by 12-14 ROC-AUC points.

### Phase 1B: Real PMC Paper Mills and the Stress Test

Next we tested 285 PubMed Central Open Access (PMC OA) papers (3,145 panels across 6 named paper mills from Richardson et al., PNAS 2025, https://pmc.ncbi.nlm.nih.gov/articles/PMC12358853/, plus journal- and year-matched controls).

Early results looked artificially strong because `Noiseprint++` picked up journal compression pipelines (0.593-0.650 AUC separating legitimate control papers by journal alone) and raw blot extractors picked up visual layout similarity. In `scripts/run_step1_stress_test.py`, we added three hard checks:

- Decoupled perceptual-hash deduplication (`pHash <= 8` or `dHash <= 8`) so visual similarity filtering did not leak into `DINOv2` comparisons.
- Paper-grouped `GroupKFold` orthogonalization so panels from the same paper never appeared in both training and test folds.
- A "Sybil test" on legitimate control papers only: splitting clean controls into two fake mills purely by `DINOv2` visual clusters (`KMeans(k=2)`). Raw blot extractors failed badly (0.630-0.789 AUC on fake mills), while paper-grouped orthogonalized residuals sat at chance (0.493-0.512).

Under those strict controls, `noiseprint_paper_orth` reached 0.674 ROC-AUC (95% CI [0.573, 0.781], `p = 0.010` vs `DINOv2` 0.479) and `low_mid_paper_orth` reached 0.610 ROC-AUC (95% CI [0.558, 0.661], `p = 0.023`) separating same-mill from different-mill pairs inside the same journal. In Leave-One-Mill-Out testing, orthogonalized `low_mid` features (`lomo_low_mid_orth`) generalized to unseen wet-lab mills (0.725 on `contractor` vs other mills) and dropped to 0.405 on the `tadpole` mill, which is known to use digitally pasted templates with no shared camera.

Operational precision remained too low to deploy. PMC OA serves figures capped at 800 px wide lossy JPEGs (median panel size 134x106 px). At 1-3% real-world paper-mill prevalence, paper-level precision for the strongest orthogonalized model (`low_mid_paper_orth`) was only 2.1-6.2% (`noiseprint_paper_orth`: 1.1-3.2%).

### Phase 2: Full-Resolution Native PLOS ONE TIFFs and 2026 Models on GPU

Instead of guessing whether 800 px JPEGs were the only bottleneck, we pushed the AI-forward design as far as open-access data allows. PLOS ONE serves native lossless TIFFs (`size=original`) inside a single journal, which eliminates cross-journal compression confounds and increases pixels per panel by about 15.6x (median 601x376 px).

On a cloud NVIDIA L4 GPU, we processed 2,475 native TIFF figures across 724 PLOS ONE papers (4,514 native panels plus 2,001 paired 800 px Q=85 degraded copies of the exact same panels) with eight model families:

- `Editprint` (CVPR 2026, all 359 pretrained tensors)
- `Noiseprint++` (GRIP-UNINA 17-layer DnCNN)
- `SwinIR-M-noise15` denoiser residual
- `SRM-30` high-pass rich model, 1D row/column FPN, and low-frequency flat-field
- Classical wavelet PRNU with GPU 2D FFT `Delta-sPCE`
- `DINOv3` (`vit_base_patch16_dinov3.lvd1689m`) for semantic baselines and paper-grouped ridge orthogonalization

We included two decisive evaluations in `scripts/run_step2_analysis.py`:

1. **Physical microscope ground truth:** 137 PLOS ONE scanning electron microscopy (SEM) papers (564 native panels across JEOL, Zeiss, Hitachi, FEI, and TESCAN) with the bottom 22% text/scale banner cropped off.
2. **Blind wild hunt:** 317 strictly unflagged 2021-2026 PLOS ONE oncology, xenograft, and Western-blot papers (zero PubPeer comments, zero Retraction Watch hits).

## 3. Why Blind Hardware-Noise Hunting Failed

Even at full native TIFF resolution with 2026 forensic models inside a single journal, blind hunting across published figures failed for three concrete reasons:

1. **Publisher-side Photoshop re-baking scrubs raw camera traces.** Auditing native TIFF `Software` tags across all 724 PLOS ONE papers revealed that PLOS ONE's production contractors batch-process and re-save submitted figures through Windows Adobe Photoshop before publishing `size=original` TIFFs (for example, 238 of 292 papers in 2026, or 81.5%, were re-saved by `Adobe Photoshop 27.1 (Windows)`). Our top blind wild-hunt outlier cluster (`z = 4.46-4.70`) linked a Yale University Medical School paper to two completely unrelated papers simply because PLOS's 2025 production desk saved all three through `Adobe Photoshop CS5.1 Windows`.
2. **Vector graphics trigger extreme PRNU false positives.** Visual inspection of the top xenograft `Delta-sPCE` outliers (`sPCE = 259.5` and `133.3`) showed computer-generated gene-expression heatmaps and BioRender diagrams. Uniform flat-color grids create artificial periodic peaks in 2D FFT correlation.
3. **The surviving residual is too weak for low-prevalence search.** On banner-masked SEM panels, blind pairwise manufacturer linking sat near chance (`srm30_orth` highest at 0.521 AUC; `editprint_orth` 0.500; `noiseprint_pp_orth` 0.499), and 5-class out-of-fold balanced accuracy reached 0.283 for `srm30_orth` (0.290 best overall for `noiseprint_pp_orth`) vs 0.200 chance. On unconditioned native Western blots (85 papers, `named_mill_same_vs_ctrl_blot`), `low_mid_orth` reached 0.631 AUC vs 0.566 for `DINOv3` (`p = 0.133`). Conditioned on identical PLOS Photoshop `Software` tags across all modalities (14,599 pairs), `DINOv3` dropped to chance (0.509) while orthogonalized residuals stayed between 0.541 and 0.567. A faint non-content trace survives, but mid-0.50s AUC cannot separate real mills from noise in a blind search. Visual inspection of top wild-hunt outliers across 317 unflagged papers yielded zero confirmed catches.

At this point we ran an independent multi-model adversarial review of Phase 2. Every reviewer agreed that blind sensor-noise hunting on published figures was a dead end and should be parked.

## 4. The Pivot: Two Deterministic, Zero-GPU Checks

Rather than tuning neural embeddings further, we pivoted to two deterministic checks that need zero GPU compute and produce human-verifiable evidence:

1. **Spike B (Main-figure Western blots vs mandated `S1 Raw images.pdf`):** PLOS ONE requires authors to upload uncropped raw blot images as a supplementary PDF. In `scripts/spike_b_raw_blot_verifier.py`, we pulled 71 unflagged 2021-2026 PLOS ONE Western-blot papers (418 main-figure strips against 985 raw gel images), registered each main strip onto the raw supplement via multi-scale normalized cross-correlation (NCC), and screened for within-paper and cross-paper raw-gel clones and shared PDF metadata.
2. **Spike A (Cross-paper Adobe XMP `DocumentID` and `DocumentAncestors` graph):** Adobe Photoshop writes document UUIDs and a `photoshop:DocumentAncestors` list into embedded XMP metadata whenever layers are copied or pasted between files. Because TIFF headers sit near the start of the file, partial HTTP Range requests can harvest XMP across thousands of figures without downloading full images.

Initial runs of Spike A (602 papers) and Spike B (71 papers) looked promising on first pass: Spike B surfaced 3 apparent blot-reuse candidates, and Spike A surfaced a cross-institutional XMP link between two unflagged cancer papers from hospitals 2,500 km apart with zero author overlap (https://doi.org/10.1371/journal.pone.0200845 and https://doi.org/10.1371/journal.pone.0250603).

We then ran two adversarial reviews of the Spike A and Spike B results and checked each objection against the raw files and full-resolution images.

## 5. Why Both Deterministic Pivots Also Failed

### Spike B: Three Apparent Catches Collapsed to Zero

1. **Full-resolution subtraction refuted the headline blot match.** On https://doi.org/10.1371/journal.pone.0294227 (Fig 7B vs Fig 7D beta-actin), our initial review saw a 0.956 correlation on a low-res contact sheet and called it a duplicated 2-lane strip. An adversarial reviewer challenged the band outlines and asked for the full-resolution native TIFF (`1500x817`). Downloading the native TIFF, zooming 3x, and computing the pixel difference map showed visibly opposite tilts on both bands. They are distinct lane pairs from the 4-lane raw gel labeled "Fig 7B and Fig 7D" in the supplement. Two thick black bands inside a white rectangle correlate around 0.946 naturally (0.928 even when horizontally flipped), so raw pixel NCC fails on saturated 2-lane loading controls.
2. **Legitimate shared loading controls explained the second flag.** Checking the JATS XML captions for https://doi.org/10.1371/journal.pone.0342423 showed that Fig 3D and Fig 4D measured different pathways from the exact same mouse auditory cortex tissue lysates across the same three groups. Reusing one GAPDH loading control for the same lysates is standard practice.
3. **Openly labeled reuse explained the third flag.** On https://doi.org/10.1371/journal.pone.0326224, the authors themselves labeled the same film scan for both Fig 2B and Fig 3B in `S1 Raw images.pdf`, and both figures used the same MCF-7 clozapine lysate batch. A 2010 date written on the film in a 2025 paper is unusual, not concealed manipulation.
4. **Raw-specific detectors added no value.** Cross-paper raw clone detection returned zero rows, and the PDF metadata detector collided on the literal string `application/pdf` due to a parser bug.

### Spike A v2: Fixed 1,791-Paper Sweep Proved Zero Recall and a Benign Download Confound

Adversarial review exposed real engineering bugs in our first Spike A script: it truncated XMP packets past 36 KB (silently dropping large multi-paper hubs as zero ancestors), sampled only the first 3 figures per paper, indexed `DocumentID` and `DocumentAncestors` in separate buckets so doc-to-ancestor links could never join, and used bare surnames for author matching (which treated unrelated authors named "Liu" as the same person).

We fixed every bug in `scripts/spike_a_v2_sweep.py`:

- Exact TIFF IFD0 Tag-700 parsing with a surgical follow-up Range request whenever an XMP packet extends past 32 KB (`547` oversized XMP packets recovered intact, `0` truncations, including 565 ancestors from retracted https://doi.org/10.1371/journal.pone.0188844).
- All figures per paper (`.g001` through `.g015`, stopping on first 404).
- Role-agnostic, prefix-stripped, hyphen-stripped UUID indexing across all document ID and ancestor fields.
- Full-name and ORCID author matching, plus explicit separation of PubPeer API errors from verified zeros.

We targeted **1,791 PLOS ONE papers** and harvested figures from **1,748** of them (`11,135` figures probed, `10,550` with XMP, `902` papers retaining non-vendor XMP, `262` carrying any `DocumentAncestors`): `275` known retracted or PNAS-SD02 paper-mill positive controls, `1,471` stratified 2018-2022 oncology/blot papers, and `2` unflagged anchor papers. Full summary metrics are in `results/spike_a_v2/spike_a_v2_summary.json`.

Three findings stopped Spike A:

1. **Zero recall on positive controls (0 / 275).** Not one of the 275 known retracted or PNAS-SD02 paper-mill papers (`160` retaining non-vendor XMP, `31` carrying `DocumentAncestors`) collided with any other paper.
2. **A benign open-access download confound explained the `0250603` hub.** https://doi.org/10.1371/journal.pone.0250603 had its own master ID (`xmp.did:0180117407206811822AB4A9B591D3A4`) appear in zero other papers. Instead, `0250603` (Photoshop CS6 Mac master created May 2019, published April 2021) carried `DocumentID` ancestors from **three** already-published 2018 PLOS ONE cancer papers:
   - https://doi.org/10.1371/journal.pone.0195956 (Karolinska Institutet, Stockholm, Sweden; published April 2018; Western blots; zero overlapping authors or affiliations)
   - https://doi.org/10.1371/journal.pone.0200716 (Peking Union Medical College, Beijing, China; published July 26, 2018; colony formation and Transwell)
   - https://doi.org/10.1371/journal.pone.0200845 (Southwest Medical University, Sichuan, China; published July 27, 2018; Transwell invasion)

   We checked 10 non-cancer papers processed by PLOS's `+05:30` production desk on the exact same morning (`2021-04-19`): zero had any ancestors. That rules out publisher-side contamination. SIFT and multi-scale blot NCC checks between all three 2018 figures and `0250603` found no copied panels or bands. Because published PLOS ONE TIFFs keep their original XMP `DocumentID`s, downloading already-published figures to inspect layout, typography, or panel sizing inside a reused Photoshop file permanently copies innocent papers (including a Swedish lab at Karolinska Institutet) into `photoshop:DocumentAncestors`.
3. **All other hits were built-in Adobe templates.** One cross-institutional `DocumentID` collision (https://doi.org/10.1371/journal.pone.0193427 and https://doi.org/10.1371/journal.pone.0193625) proved on raw XMP inspection to be Adobe Illustrator CS4's built-in Chinese-locale "Print" (`打印`) template from April 2008 (`xmp.did:F87F11740720681197A5C6DA8C2593EE`). A second `DocumentID` collision (https://doi.org/10.1371/journal.pone.0217452 from the Medical College of Wisconsin and https://doi.org/10.1371/journal.pone.0229315 from the University of Wisconsin-Madison) also traced on raw XMP inspection to a built-in Adobe Illustrator CC template (`xmp.did:1b6690ed-28a8-c141-9479-b6a9cf6be651`, history dating from 2008 to 2013). That left zero genuine non-template `DocumentID` collisions across the entire sweep.

## 6. Takeaways

1. **Publisher production pipelines are the main wall for blind image forensics.** Even journals that serve "original" lossless TIFFs run figures through Adobe Photoshop batch desks before publication. Hardware-noise attribution requires true pre-typesetting raw files (submission portals, BioImage Archive, Zenodo, or Mendeley Data) rather than published figure exports.
2. **Always test a Sybil split and real positive controls early.** Splitting clean controls by visual content immediately catches hidden semantic leakage in forensic extractors. Measuring recall over known retracted papers that actually retain XMP metadata prevents extrapolating from one anecdote.
3. **Adversarial review and full-res inspection stop false accusations.** Full-resolution TIFF pixel subtraction and raw XMP checks against same-day controls caught the false positives on a 2-lane blot strip, a Swedish cancer lab, and built-in Illustrator templates.
4. **Photoshop `DocumentAncestors` is not proof of private file sharing.** When a journal leaves author XMP intact in published TIFFs, public downloads can seed `DocumentAncestors` just like private templates. A cross-paper XMP hit is only meaningful if the shared ID predates publication of the source file, links multiple papers to a single master `DocumentID`, or matches across unpublished pre-submission files.

## 7. Repository Layout and Reproduction

- `src/degradation.py` - Deterministic publishing degradation harness (`T0` to `T4`).
- `src/extractors.py` - PRNU, 1D FPN, macro flat-field, `Noiseprint++`, `SRM-30`, and `DINOv2` feature extractors.
- `src/eval_metrics.py` - Stratified hardware verification splits and content-leakage audit utilities.
- `scripts/spike_a_v2_sweep.py` - Standalone TIFF Tag-700 full-XMP harvester and cross-paper UUID collision scanner (runs directly against public PLOS ONE, Retraction Watch, and PubPeer APIs).
- `scripts/spike_b_raw_blot_verifier.py` - Standalone main-figure Western blot vs `S1 Raw images.pdf` registration and clone checker (runs directly against public PLOS ONE APIs).
- `scripts/run_step1_stress_test.py` - Archived Phase 1B stress-test analysis (reads pre-extracted PMC panel embeddings, omitted from git due to size).
- `scripts/run_step2_analysis.py` - Archived Phase 2 full-resolution PLOS ONE TIFF analysis (reads pre-extracted GPU panel embeddings, omitted from git due to size).
- `results/step1/`, `results/step2/`, `results/spike_a_v2/` - Aggregate benchmark CSVs, template filter log, and Spike A v2 summary JSON.

To reproduce the Spike A v2 smoke test (20 PLOS ONE papers, zero GPU) using `uv`:

```bash
uv run python scripts/spike_a_v2_sweep.py --smoke --workers 6
```

## License

MIT (`LICENSE`).
