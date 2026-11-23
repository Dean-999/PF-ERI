# PF-ERI

Active GitHub repository: [Dean-999/PF-ERI](https://github.com/Dean-999/PF-ERI). The previous repository is retained read-only at [Dean-999/PF-ERI-archive](https://github.com/Dean-999/PF-ERI-archive). Both repositories are private.

## Question

PF-ERI asks whether explicit pair-level evidence assessment lets a fixed wildlife identity matcher make more reliable identity decisions, at the same false-merge and false-split constraints, than image-quality filtering, matcher-confidence filtering or ordinary learned risk prediction. The first study is limited to Eurasian lynx in [CzechLynx](https://arxiv.org/abs/2506.04931) ordinary camera-trap images, unlinked photographs, provider identity references and fixed MiewID. The [project PRD](docs/prd.md) owns the definitions, R1-R6 deliverables and protocol; the [result record](docs/results.md) owns closed-stage decisions.

**Current phase (through 2026-11-30).** The [PRD](docs/prd.md#current-phase-through-2026-11-30) defines two questions on CzechLynx with fixed MiewID: (Q1) what fraction of matcher errors on ordinary camera-trap pairs are evidence-limited (opposite or non-lateral sides, limited visibility), background-associated or residual model errors; (Q2) whether a pair-level evidence gate gives higher coverage at a false-merge rate of at most 0.05 and a false-split rate of at most 0.10 than matcher confidence, image quality, single-image identifiability and an equally resourced learned risk model. Models are trained on FIT identities, selected on TUNE and evaluated once on 165 held-out identities. The motivation is the practitioner gap recorded with Sarah Huebner (Smithsonian): re-identification developed on targeted surveys transfers poorly to ordinary camera traps.

Phase results: P1 SUPPORTED, the side and visibility estimator S1 ADOPTED, Q1 COMPLETED and Q2 LIMIT_VIOLATED on HOLDOUT with P4 SUPPORTED (see the [result record](docs/results.md)). A development-level M+E+policy demonstration exists. No scientific benefit of the pair-level gate is established, and no result is independently confirmed.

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
