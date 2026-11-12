# PF-ERI Project PRD

This is the single project-wide PRD for PF-ERI. It owns the goal, scope, R1-R6 deliverables, definitions, data roles, decision metrics and the active protocol. Closed stages, their decisions and artifact references are recorded in the [canonical result record](results.md).

**Status (2026-11-12).** No accepted evidence model, M+E+policy system, locked comparison or scientific benefit exists. The active phase is defined below. Earlier development lines are closed or paused; their protocols, previous PRD text and code are preserved at commit `b9d46dd`, and their final reports in `outputs/archive/closed_stage_reports.json`.

## Goal

**Long-term goal.** Enable a wildlife identity-recognition system to make reliable same/different decisions from the visual evidence actually present in a photograph pair, and to abstain and request review when that evidence is insufficient, while controlling false merges and false splits.

**Research question.** With equal inputs and explicitly accounted supervision and computation, does a pair-level evidence assessment increase identity-decision coverage at declared false-merge and false-split limits beyond matcher confidence, image-quality or single-image identifiability filtering, and an equally resourced learned risk model? Training a model tests this question; it is not itself a contribution.

**Practical motivation.** Re-identification methods developed on targeted surveys transfer poorly to ordinary camera traps (Sarah Huebner, Smithsonian; [scenario note](../local_data/reference/mentor/PF-ERI_Pair-Level_Real-World_Validation_Sarah_Huebner.md), [transcript](../local_data/reference/mentor/Sarah-transcript.txt) lines 79-85). Practitioners already filter images for matchability (Wildbook), and faculty feedback asks why human and automated decisions disagree. A useful contribution must explain where matcher errors come from and show whether pair-level evidence reduces them better than existing filtering.

## Current phase (through 2026-11-30)

The phase answers two questions on CzechLynx with fixed MiewID:

- **Q1, failure decomposition.** What fraction of fixed-matcher errors on ordinary camera-trap pairs occur in evidence-limited pairs (opposite or non-lateral sides, limited visibility or unreadable flank pattern), what fraction are background-associated, and what fraction remain as residual model errors?
- **Q2, pair-level evidence gate.** Does a gate that uses pair evidence (side compatibility, visibility, flank-pattern readability) give higher coverage at the declared error limits than matcher confidence, single-image identifiability and an equally resourced learned risk model without evidence supervision?

In this phase the evidence model E is the image-attribute evidence model: per-image estimates of visible side, body visibility and flank-pattern readability, combined into pair evidence. Region-level anatomical correspondence and detail readability remain part of the long-term definition but are not estimated in this phase.

**Phase deliverables.** (1) A labelled image-attribute reference set and a side/visibility estimator evaluated against it. (2) The Q1 decomposition with uncertainty. (3) The Q2 gate comparison with risk-coverage curves and the declared operating points. (4) A runnable pair demonstration that reports the matcher proposal, pair evidence and an accept-or-review decision. (5) A professor-facing account and manuscript draft. A negative or inconclusive Q2 result is a valid outcome and is reported as such.

## Scope and fixed conditions

- **Species and data.** Eurasian lynx in [CzechLynx](https://arxiv.org/abs/2506.04931): ordinary monitoring cameras on roads, trails, ridges and marking sites, with no paired-camera design (only 113 of 18,782 encounters span more than one trap). Provider identity labels are the identity reference; they are expert-curated, not independently verified, and are never used as evidence labels.
- **Matcher.** Fixed pinned MiewID-msv3 on the dataset-mask bounding-box native RGB crop; its threshold is the frozen value `0.22459454708274787` from the earlier TUNE selection. Overlap between its training data and CzechLynx is UNKNOWN.
- **Inference inputs.** Predictors receive only the two images and their dataset masks: no identity, source, trap, location, date or human answer. Trap identity is used only to define the background-associated analysis category.
- **Outputs.** The evidence result (per-image attributes, pair category, method and version, UNKNOWN with reason) and the identity result (matcher score, proposal, accept or review) are separate records. Input and runtime failures are recorded separately from both.
- **Evidence semantics.** UNKNOWN is a valid state and is never converted to NO. Insufficient evidence does not establish different identity, and low similarity between opposite sides does not establish different identity. Human references and automatic estimates are separate fields.
- **Out of scope.** Paired-survey transfer data, other species, catalog-level clustering, linked multi-image identities and deployment. Targeted-to-ordinary transfer is approximated only within CzechLynx and reported as an approximation.

## Deliverables R1-R6

| Result | Completion criterion | Current phase |
|---|---|---|
| R1 — Task, data and supervision | Channel and rubric, pair population, identity and evidence references, data roles, exposure treatment and role counts are specified; evidence UNKNOWN and disagreement stay distinct from identity labels. | Required: specified in this PRD and the labelling protocol. |
| R2 — Trained evidence model E | A saved checkpoint, executable inference, configuration and training procedure reproduce E's outputs; evidence validity is scored only against human references, with unlabeled coverage reported separately. | Required for the image-attribute E (side/visibility estimator). |
| R3 — Working M + E + policy system | For an admitted pair the system records evidence outputs, matcher score and proposal, the accept-or-review decision and explicit failures. | Required as the demonstration. |
| R4 — Fair locked comparison | Comparators, supervision access, operating points, cost accounting and uncertainty method are fixed before evaluation; selection uses training and validation roles only. | Required for the held-out evaluation in this phase; not an independent confirmation. |
| R5 — Complete empirical answer | Every evaluation pair is accounted for (correct, false merge, false split, abstention, failure) with class-specific coverage, dependence-aware uncertainty and costs. | Required at development level. |
| R6 — Reproducible package | Code, data roles, configuration, checkpoints and saved per-pair predictions regenerate every reported number. | Required. |

A trained checkpoint, a working system and a scientific benefit are separate acceptance states.

## Data roles

| Role | Identities with usable images | Usable images (masks present, recorded-use images removed) | Use |
|---|---|---|---|
| FIT | 91 (of 96 earlier FIT groups) | 8,868 | Training of the side estimator, learned gate and learned risk comparator; human training labels. |
| TUNE | 48 (of 48 earlier TUNE groups) | 4,171 | Validation: model, threshold and operating-rule selection; human test labels for the side estimator. Exposed earlier through matcher-threshold selection. |
| HOLDOUT | 172 (of 175 identities never assigned to FIT or TUNE) | 25,564 | Evaluation, scored once after every rule, model and threshold is frozen. |

Recorded-use images are the 1,157 images listed in the exposure registry preserved at `b9d46dd:configs/recorded_exposure.json`; they are excluded from every role. HOLDOUT identities appeared in earlier project inventories and MiewID-training overlap is UNKNOWN, so HOLDOUT results are a held-out development evaluation, not independent confirmation. No HOLDOUT image is used for labelling, training, selection or threshold setting before the frozen evaluation.

## Decision metrics and operating points

For a set of pairs and an accept rule: the false-merge rate is the number of accepted different-identity pairs proposed SAME divided by the number of accepted different-identity pairs; the false-split rate is the number of accepted same-identity pairs proposed DIFFERENT divided by the number of accepted same-identity pairs; class coverage is the fraction of each identity class that is accepted. Pairs not accepted are routed to review, never counted as correct.

- **Primary analysis.** Risk-coverage curves for each class and each method on HOLDOUT.
- **Operating points.** Coverage at a false-merge rate of at most 0.05 and a false-split rate of at most 0.10, both satisfied simultaneously, with each method's accept threshold chosen on TUNE. Rationale: a false merge hides an individual and corrupts the catalog until discovered, whereas a false split creates a duplicate that later linking can repair, so the false-merge limit is stricter; both limits are far below the matcher's unfiltered TUNE rates (16.1% false merges, 44% false splits). These values are frozen here, before any gate is trained.
- **Uncertainty.** Identity-grouped bootstrap intervals, plus the frequency with which the Q2 conclusion reverses in identity subsamples.
- **Advance rule for Q2.** The pair-level gate advances only if, on HOLDOUT and in each source with support, its coverage at the operating points exceeds that of matcher confidence, of single-image identifiability and of the learned risk comparator, with the 95% interval of each coverage difference excluding zero. Otherwise the result is NO_ADVANTAGE, or INCONCLUSIVE when the intervals are too wide to exclude a practically relevant gain of 0.05 coverage.

## Failure decomposition and pair-level evidence gate

**Prior art and transfer limits.** [Süßle et al.](https://arxiv.org/abs/2406.13588) predict the visible flank of lynx from camera traps at 88.7% accuracy using labels derived from pose datasets; a side estimator is therefore a reused tool, not a contribution. Wildbook assigns viewpoint labels and a single-image Census Annotation identifiability score ([GZCD card](https://huggingface.co/datasets/imageomics/GZCD)); single-image identifiability filtering is therefore a required control. [Rueda-Toicen et al.](https://arxiv.org/abs/2604.09690) report background reliance (MiewID-MSv2 background/foreground mAP ratio 0.52) and flank-collapse diagnostics for jaguar re-ID; whether MiewID-msv3 behaves the same on lynx is an empirical question here. The candidate contribution is the pair-level decomposition and gate comparison on fixed MiewID, not the side estimator, the diagnostics or selective prediction as such.

**Preliminary observation (exposed development pairs; dependent rows; not an effect estimate).** On the earlier 3,840 nominated pairs at the frozen threshold, different-identity false merges occur in 29/98 same-trap FIT pairs (29.6%) versus 447/2,764 different-site pairs (16.2%), and 4/17 versus 102/659 in TUNE. Same-identity false splits occur in 40-65% of pairs at every site relation. Only 55 of the 288 images have provider pose, so these rows cannot separate side from background.

**Definitions.** Per image, for the animal in the mask box: visible side LEFT (the animal's own left flank faces the camera; oblique views count when that flank is clearly the main visible surface), RIGHT (symmetric), FRONT (head and chest toward the camera, neither flank substantially visible), REAR (hindquarters toward the camera, neither flank substantially visible), OTHER (no dominant flank, for example top-down) or UNKNOWN (view not judgeable); body visibility MOST (about three quarters or more of the body in frame and unoccluded), PARTIAL (roughly a quarter to three quarters), MINIMAL (less than about a quarter) or UNKNOWN; flank pattern region visible YES (torso spots or marbling between shoulder and hip discernible over a meaningful area at the displayed resolution), NO (torso flank not visible or its pattern not discernible) or UNKNOWN. A pair is SAME_FLANK when both images have the same LEFT or RIGHT side with flank YES; OPPOSITE_FLANK when both are lateral with flank YES on opposite sides; otherwise LIMITED (non-lateral, flank NO or MINIMAL visibility) or UNKNOWN. A matcher error in a non-SAME_FLANK pair is an evidence-limited error. An error is background-associated when the pair shares a trap or when replacing both backgrounds with a constant fill reverses the matcher proposal. Remaining errors are residual model errors. These are operational categories, not proof of the cause of any single error.

**Human annotation protocol.** One annotator (the owner) labels 1,000 images in the keyboard page (`scripts/prepare_review.py`): all 288 images of the earlier nominated population, then images split evenly across the three sources with per-group and per-encounter caps. The 400-image test subset is drawn only from TUNE groups and keeps each source's natural pose share; the 600-image training subset is drawn from FIT groups, with its non-nominated fill restricted to images without provider pose, because pose images already carry weak side labels. Forty test images are re-labelled in a later session for intra-rater agreement; no second annotator is available. Estimated owner time is 2.5-3 hours. Stop and revise the taxonomy, without changing earlier labels, if more than 40% of the first 200 test labels have UNKNOWN side.

**Side and visibility estimator.** Train small heads on frozen pinned DINOv2-S image features of the mask crop, using LEFT/RIGHT weak labels from provider nose and tailbase positions (nose left of tailbase gives LEFT) plus the human training labels. Evaluate on the human test subset with identity-grouped bootstrap intervals, against the pose rule and the majority class. Use estimated attributes for HOLDOUT strata and gates only if the 95% lower bound of lateral LEFT/RIGHT accuracy is at least 0.80; this keeps estimator error from dominating stratum assignment. Otherwise restrict Q1 to human-labelled pairs and report Q2 as not evaluable with the estimator.

**Pair population.** Score pairs with the fixed MiewID user-locally from cached per-image features: within each role, all same-identity pairs from different encounters up to a per-identity cap, and different-identity pairs sampled within source to match them, with sampling, caps, compute budget and command fixed in this section before scoring.

**Gate comparison.** Methods, all using the same images, masks and frozen features: (a) matcher confidence alone; (b) image quality (the weaker image's native crop-quality measure); (c) single-image identifiability (the weaker image's estimated visibility and flank score); (d) the rule-based pair gate (SAME_FLANK with adequate visibility); (e) a learned pair gate using the estimated pair evidence and the matcher score; (f) the learned risk comparator, with the same features, score and capacity as (e) but trained on matcher errors only, without evidence supervision. (e) and (f) are trained on FIT and selected on TUNE. The decision metrics, operating points and advance rule above apply.

**Diagnostics.** Background reliance (MiewID score with mask-based constant-fill backgrounds versus original) and mirror similarity, user-locally, on FIT and TUNE pairs.

**Compute.** All model loading, feature extraction, inference and training are owner-local; the agent supplies commands with time and memory ceilings. No download is required.

**Claim boundaries.** Results are development-level on CzechLynx, Eurasian lynx and fixed MiewID. They do not establish independent confirmation, transfer from paired surveys or region-level anatomical evidence validity.
