# PF-ERI

Active GitHub repository: [Dean-999/PF-ERI](https://github.com/Dean-999/PF-ERI). The previous repository is retained read-only at [Dean-999/PF-ERI-archive](https://github.com/Dean-999/PF-ERI-archive). Both repositories are private.

## Question

**Main finding (revised 2026-11-25).** A widely used wildlife re-identification matcher, MiewID, largely recognises which flank of a lynx it sees rather than which lynx. Within a flank it separates same from different animals with probability about 0.91; across flanks, an animal's opposite flank and a stranger's same flank are indistinguishable (about 0.5). This flank shortcut concentrates false merges in same-flank comparisons, the comparisons practitioners trust. PF-ERI now asks how strong the shortcut is, what it costs identity decisions, and whether re-scoring that targets it reduces the cost. The study uses Eurasian lynx in [CzechLynx](https://arxiv.org/abs/2506.04931) ordinary camera-trap images, provider identity references and fixed MiewID. The [project PRD](docs/prd.md) owns the definitions, R1-R6 deliverables and protocol; the [result record](docs/results.md) owns closed-stage decisions.

**How the question changed.** The project began by asking whether a pair-level evidence gate lets the fixed matcher make more reliable decisions than image-quality, matcher-confidence or learned-risk filtering. That gate did not hold a 5% false-merge limit on held-out identities (Q2 LIMIT_VIOLATED), nor under risk-controlled rule selection. The pair-level view is what exposed the flank shortcut: it appears only when pairs are separated by their flank relation, and no single-image quality measure can see it.

**Results.** All on development-level evidence; nothing is independently confirmed.
- **Flank shortcut.** Present on development identities, on 151 held-out identities (0.551 [0.496, 0.607] against a same-flank control of 0.909), with human flank labels and between different traps. Absent from a general-purpose DINOv2 backbone.
- **Cost.** On held-out identities, 46% of distinct lynx photographed on the same flank pass the matcher's threshold, and the pair-level gate reaches 8.9% false merges.
- **Remedy (Q4, SUPPORTED).** A linear head on frozen features, trained with same-flank strangers as hard negatives, lowers same-flank false merges from 45.9% to 38.5% at unchanged recall, and the gate's false-merge rate from 8.9% to 5.6%.
- **Verification below 5%.** Not reachable with the 146 development identities (Q5); it needs lynx identities not used here.
- **Earlier stages.** P1 SUPPORTED, S1 ADOPTED, Q1 COMPLETED and P4 SUPPORTED (see the [result record](docs/results.md)).

## Repository layout

- `src/pferi/matcher.py`: pinned MiewID and DINOv2 loading and features, native crop quality, saved pair-component contracts.
- `src/pferi/mask_qa/`: mask decoding and measurement.
- `src/pferi/data/core.py`: source table IO, stable image identifiers, configuration loading.
- `src/pferi/data/image_attributes.py` and `src/pferi/data/review_page.py`: blinded image-attribute labelling sessions (side, body visibility, flank pattern) and collection of exported answers.
- `src/pferi/io.py`: atomic JSON writes.
- `scripts/prepare_review.py`: labelling-session preparation and collection CLI.
- `src/pferi/pair_scoring.py` and `scripts/score_pairs.py`: pair population plan, owner-local feature extraction, parity check and pair scoring.
- `src/pferi/p1_check.py` and `scripts/check_p1.py`: the P1 discriminability check and the shared identity bootstrap.
- `src/pferi/side_estimator.py` and `scripts/estimate_sides.py`: stage S1 side, visibility and flank estimator, FIT cross-fit, checkpoint save and verification (R2).
- `src/pferi/q1_decomposition.py` and `scripts/decompose_q1.py`: the Q1 failure decomposition.
- `src/pferi/q2_gate.py`, `src/pferi/q2_learned.py`, `scripts/compare_gates.py` and `scripts/fit_q2_learned.py`: the Q2 gate comparison, learned gates and the P4 learning curve.
- `src/pferi/pair_demo.py` and `scripts/demo_pair.py`: the pair demonstration (R3).
- `src/pferi/flank_shortcut.py`, `scripts/flank_shortcut.py` and `scripts/plot_flank_shortcut.py`: the flank-shortcut statistic, its robustness analyses and the manuscript figures.
- `src/pferi/leopard_replication.py`, `src/pferi/melops_replication.py` and their scripts: second-species replications.
- `src/pferi/q3_gate.py` and `scripts/q3_gate.py`: risk-controlled gate selection (Q3, Q3b).
- `src/pferi/q4_rescoring.py` and `scripts/q4_rescoring.py`: flank-aware re-scoring heads (Q4); `src/pferi/q5_development.py` and `scripts/q5_development.py`: development partitions below the 5% limit (Q5).
- `manuscript/`: the LaTeX manuscript draft (`tectonic main.tex`).
- `scripts/build_review_archive.py`: the anonymous code-and-data material for peer review, written to `outputs/submission/review_repository/` and shared with reviewers as an anonymised repository.
- `src/pferi/reproduction.py` and `scripts/reproduce.py`: the stage-wise reproduction checker (R6).
- `configs/resources.yaml`: local resource locations.
- `docs/`: [PRD](docs/prd.md), [result record](docs/results.md), [faculty and researcher feedback](docs/mentor_feedback.md), and `sources/` literature and migration ledgers.
- `local_data/` (excluded from Git): `czechlynx/` native images and provider table, `huggingface/` pinned model files, `annotations/` labelling sessions, legacy human annotation sources and `archived_human_answers.json` (answers, packets and preparations of closed review tasks), `external/` downloaded external candidate datasets, `reference/` meeting sources and the pre-migration source snapshot.
- `outputs/` (excluded from Git): `m2/risk_preparation/` holds the frozen fixed-M scores and error targets; `m2/pair_scoring/`, `m2/p1_check/`, `m2/side_estimator/`, `m2/q1/` and `m2/q2/` hold the current phase's artifacts, and `m2/reproduction/manifest.json` is the latest reproduction record; `archive/` holds `closed_stage_reports.json` (final reports and run receipts of retired lines), `mask_census.json` and `external_sources.json`.

## Commands

Run from the repository root with the existing environment.

```sh
OMP_NUM_THREADS=1 .venv/bin/python -m pytest -q
.venv/bin/python scripts/prepare_review.py image-attributes-prepare
.venv/bin/python scripts/prepare_review.py image-attributes-collect local_data/annotations/image_attributes --answers <exported JSON files>
```

Reproduction (owner-local, about 45 minutes with both options): every model-free stage is regenerated from the canonical upstream artifacts into the dedicated folder and compared with its canonical output. Feature extraction is not rerun; its parity check is the evidence for that step.

```sh
.venv/bin/python scripts/reproduce.py --scratch outputs/m2/reproduction --include-holdout --include-learned
.venv/bin/python scripts/demo_pair.py --pair-id HOLDOUT_foe_carpaths_DIFF_00770
```

The four labelling sessions are prepared under `local_data/annotations/image_attributes/sessions/session_{1..4}/index.html`. Real model loading, inference and training are run by the owner locally from supplied commands.

## Retired development lines

The repository was cleaned on 2026-11-11. Each line below is closed or paused; its code, scripts, tests, configuration and full protocol text are preserved at commit `b9d46dd`, and its final reports and run receipts are kept in `outputs/archive/closed_stage_reports.json` (other artifacts were deleted on 2026-11-12). Details are in the result record.

| Line | Closing decision | Report keys |
| --- | --- | --- |
| Regional crossing costs and exact batch certificates | COMPUTATION_REPAIR_REQUIRED (single-pair and batch runtime) | `correspondence_profile/`, `correspondence_batch_profile/`, `spatial_interface/` |
| Matched spatial-risk comparison (crossing-cost features) | MIXED_OR_NO_DESCRIPTIVE_LEAD | `spatial_risk/` |
| Score-anchored relation screen | NO_INCREMENT_UNDER_FIXED_RELATION_SCREEN | `relation_screen/` |
| Global fixed-M risk diagnostic | MIXED_OR_INCONCLUSIVE_GLOBAL_CONDITION | `risk_preparation/`, `risk_training/` |
| Point transfer (saved cost, selector, fine grid, foreground, local window) | Mixed descriptive results; NO_CONSISTENT_DEVELOPMENT_GAIN for fine grid, foreground and window | `saved_point_*`, `saved_fine_grid_comparison/`, `foreground_point_comparison/`, `window_point_comparison/` |
| Cached correspondence adapters and teacher preservation | NO_CONSISTENT_DEVELOPMENT_GAIN; NO_SELECTED_PRESERVATION | `correspondence_learning/` |
| Late-block DINOv2 backbone adaptation | SOFTWARE_IMPLEMENTED_VALIDATION_INCOMPLETE; PAUSED | `correspondence_learning/backbone/capacity.json` |
| Image-factor auxiliary encoder | NO_IMPROVEMENT_UNDER_FIXED_RUN | `auxiliary_training/` |
| Legacy rating probe | NO_ADVANCE_UNDER_FIXED_PROBE | `legacy_probe/` |
| Partial source-agreement evidence model | NO_ADVANTAGE_UNDER_FIXED_PARTIAL_CONDITION | `evidence_partial/`, `evidence_development/` |
| Annotation producer, XFeat/AnimalPose components, semantic correspondence | Producer quality FAIL; EXECUTION_COMPLETED_MEASUREMENT_UNVALIDATED; runtime hold | `producer_*`, `component_check/` |
| Human evidence-reference qualification (witness, measurability, recovery) | INCONCLUSIVE or NOT_READY_WITH_CURRENT_SOURCES | `reference_witness*`; answers in `local_data/annotations/archived_human_answers.json` |

The old project repository is retained at `/Users/dshen/Desktop/scientific project/PF-ERI project/PF-ERI`. Its historical outputs live there under `outputs/`; the duplicate copy formerly in `local_data/history/outputs/` was removed on 2026-11-11 after a full checksum match. `local_data/reference/pre_migration_source/` keeps the captured pre-migration source snapshot.
