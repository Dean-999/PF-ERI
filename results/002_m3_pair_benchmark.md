# PF-ERI result record

## Current conclusion

The active project remains at task/construct/data-role qualification (R1, stage A). The first real legacy-rating probe completed training and closed with NO_ADVANCE_UNDER_FIXED_PROBE: its structural head did not outperform the constant control under the frozen descriptive advance rule. Its trained fold heads and reproducible report exist, but no accepted complete E, learned acceptance policy or learned-method confirmation result exists. The full-component measurability/cost check remains closed with INCONCLUSIVE, the six-pair familiarization with REPAIR_REQUIRED, and the bounded existing-source assessment with NOT_READY_WITH_CURRENT_SOURCES. Qualified anatomical/detail references, full-E supervision and confirmation capacity remain open. A/R1 and R6 remain incomplete; R2-R5 remain undelivered.

## First real legacy-rating probe

**Disposition (2026-10-19): NO_ADVANCE_UNDER_FIXED_PROBE; this bounded development probe is closed.** The user-local run completed without recorded technical failure. This is successful execution and an exploratory failure to meet the prespecified advance rule, not acceptance of the complete evidence model, a statistically established null effect, or rejection of the evidence mechanism.

The unchanged [plan](../outputs/m2/legacy_probe/plan.json), [execution record](../outputs/m2/legacy_probe/run.json), [saved predictions](../outputs/m2/legacy_probe/predictions.json) and [generated report](../outputs/m2/legacy_probe/report.json) bind the actual inputs, configuration and implementation. The run began at `2026-10-19T23:55:46.862772+00:00`, used the frozen MiewID encoder on 305 saved enhanced full frames, and fitted three structural heads and three quality controls for 100 epochs each, plus three fitting-only constant controls. The learned heads have 21,526 and 56 parameters respectively. Recorded encoder wall time was 45.085 seconds and head-stage wall time 1.151 seconds, below their 7,200/3,600-second ceilings. These phase times exclude installation and unrecorded setup/reporting overhead. No additional annotation was commissioned; historical annotation effort remains UNKNOWN.

All three methods have predictions for the same 92 distinct out-of-fold pairs, 56 provider-SAME and 36 provider-DIFFERENT: 276 predictions, with zero missing predictions or recorded technical failures. The five-field macro-MAE is computed separately against each original assessor; no consensus target is substituted. Lower MAE and viewpoint log loss are better.

| Method | Assessor A macro-MAE | Assessor B macro-MAE | Assessor A viewpoint log loss | Assessor B viewpoint log loss |
|---|---:|---:|---:|---:|
| Structural head | 0.206850 | 0.244346 | 1.153227 | 1.116967 |
| Quality-only head | 0.209405 | 0.247312 | 1.142714 | 1.081671 |
| Fitting-only constant | 0.196957 | 0.237283 | 1.119124 | 1.087280 |

The structural head has slightly lower overall MAE than the quality-only head but higher MAE than the constant for both assessors. Its DIFFERENT-stratum MAE is higher than both controls for each assessor, and its viewpoint log loss is also higher than both controls for each assessor. The frozen advance conditions therefore fail. Decreasing training loss does not establish held-out improvement, and this observation alone does not identify whether representation, supervision, sample support or fitting choices caused the result.

The remaining 68 original pairs are all provider-DIFFERENT and never receive validation predictions under this allocation; they are not silently included in the 92-pair estimate. The third validation fold has no incompatible-viewpoint reference from either assessor. Historical exposure, descriptor/rank selection, enhanced-image conditions, unassessed near duplicates and unvalidated dependence-aware precision restrict the result. The legacy ratings are not independently qualified current anatomical/detail targets. No identity acceptance policy, false-merge/false-split constrained comparison, practical coverage gain or semantic-attribution claim was evaluated.

**Verification and preservation:** the report regenerates exactly from saved predictions without model loading; all 11 recorded artifact hashes match, including six checkpoints and three constant controls. Independent read-only recalculation checks the reported MAE and decision. The actual user environment passes 155 software tests; these checks are not additional model experiments. The run records Git base `c690afb7cb4cdf0bc5bead453db78fd14ca08383` and uncommitted implementation hashes. Those production-source bytes and the pre-closure protocol were subsequently preserved in local Git snapshot `569588ba06dfc4f4c1f4ad2954fcddc4cb2cf28e`, verified against the recorded hashes; this is a post-run recovery snapshot, not a claim that execution used a clean checkout of that commit. The plan and its original Git/hash fields were not rewritten. Prediction SHA-256 is `edc3b09f765bb81e1d16a9f215a1bc3aed14f958c58d56c2cae6490d37cd84dc`; report SHA-256 is `6884c057d9b9c7366055634b16881c039fd9002274c4f5c916c751ba0055286f`. No checkpoint was loaded or real model forward/training repeated by an agent during this audit.

**Action:** retain the artifacts and close this fixed representation/probe without searching another seed, epoch or architecture on these validation outcomes. Any further development needs a source-supported diagnosis and an explicitly bounded prospective decision; this result authorizes no new fitting or annotation batch. A/R1 and R6 remain incomplete and R2-R5 undelivered. A trained component, a functioning complete identity system and scientific benefit remain separate acceptance states.

## Full-component measurability and cost check

**Disposition (2026-10-19): INCONCLUSIVE; this bounded check is closed.** The prespecified necessary advance condition for every retained component is not met: neither assessor supplied a raw common-extent NO judgment among cases they marked same-side YES with both flank regions located. Adopting B's submitted records for the three requested cases does not fill that conditional state. This is a reference-support limitation of this small check, not evidence that anatomical correspondence is inherently unmeasurable, that E cannot learn, or that PF-ERI has no value. No additional review, replacement cases or automatic annotation expansion is requested to close it.

The [preparation receipt](../local_data/learning/measurability/private/preparation.json), generated at commit `a1e069f` with seed `20261020`, records 12 selected/delivered pairs, 24 native crops and 18 qualification-only DEVELOPMENT identities, with no capacity gaps or preparation failures. The [collection receipt](../local_data/learning/measurability/private/collected/collection.json) binds two original first-export files, each containing 12 COMPLETE judgments. The user confirmed independent completion before first export. One case was recognized by assessor B; it is retained descriptively and excluded from the primary blinded subset of 11 cases. Neither recorded use nor this blinding record certifies absence of historical access or checkpoint overlap.

The frozen [raw-answer summary](../local_data/learning/measurability/private/collected/summary.json), SHA-256 `d54d99814f0d7c25cb8973cd39ba2f24c31383421c5cb58c78ddcffe2f1df323`, is generated by `scripts/prepare_review.py summarize` from those bound original exports. In the primary subset, all six categorical components agree in 7/11 cases. This is agreement, not accuracy. Filtering its case records by both assessors' prior-exposure NO, then separately by each assessor's same-side YES and both visibility YES, gives the following **raw**, unqualified common-extent support:

| Assessor | YES | NO | UNKNOWN |
|---|---:|---:|---:|
| assessor_a | 4 | 0 | 0 |
| assessor_b | 3 | 0 | 1 |

Common-extent NO forced by an opposite-side judgment is excluded from this conditional check. A NO where a flank region was not located likewise does not supply a visible same-side non-overlap example. No reference label is inferred from an identity label, rectangle, image quality, agreement or missing state. The observed absence does not establish the population prevalence of that state.

The [joint-review source](../local_data/learning/measurability/private/collected/joint_review.json), SHA-256 `0894014e74523b615a90fc73b646da4990fb39c9e05e0263cca084eed782be43`, preserves the user's statement verbatim and records adoption of B for the immediately preceding three requests: A1/B10, A5/B8 and A11/B1. No choice is inferred for the other nine cases. Case-specific anatomical rationale and joint duration were not provided. The choice is retained as a joint selection, without promoting it to qualified evidence truth. All 12 cases in the immutable [collected bundle](../local_data/learning/measurability/private/collected/learning.json) remain UNADJUDICATED with null resolutions and zero qualified training targets. Missing rationale and time stay missing, rather than becoming scientific UNKNOWN or zero cost.

The logged independent session wall times are 12.45 minutes for A and 9.08 for B, both below the 45-minute independent ceiling. They include displayed/idle time, do not measure attention, and exclude the unrecorded joint review. Joint/total-budget compliance and resolved-label throughput are therefore not established. Reasons such as image clarity or a bare side conclusion do not by themselves document anatomical correspondence; this record does not infer that the categorical answers are wrong.

**Action and acceptance boundary:** retain the direct-supervision candidate on HOLD. The next step is an explicit supervision/scope decision supported by actual targets and an independent reference plan, with a supervision-limited stop remaining valid; it is not another automatic random review batch. No evidence-model training, identity-utility comparison or reserve consumption follows from this check. A/R1 and R6 remain incomplete; R2-R5 remain undelivered. The original exports, preparation, raw summary and earlier closed artifacts are unchanged. The raw summary remains reproducible through the existing read-only command; source choices and the analytical disposition remain separate from its raw statistics.

## Existing-source supervision admission

**Disposition (2026-10-18): NOT_READY_WITH_CURRENT_SOURCES; this bounded assessment is closed.** The question was whether the configured local annotations and the real/synthetic public release CSV schemas support the required lateral-coat outputs with scalable training supervision and independently qualified evidence references. The inspected resources do not establish that complete route. This is a supervision-limited preparation outcome, not a failed E experiment, proof that no useful weak supervision is possible, or acceptance of R1.

The [metadata audit](../local_data/learning/supervision_audit.json), generated by `scripts/inspect_resources.py --supervision` at commit `1bcebdd8a553afcffc5c52a59ed7ee517163f372`, records 39,760 nonblank mask fields and 5,206 nonempty pose dictionaries containing 94,651 finite points, with implementation/input bindings. These are annotation-capacity counts, not qualified evidence-target counts. The inspected local resources and the two CSV headers linked by the [official release](https://zenodo.org/records/17592004) do not expose usable image-bound flank-region, readability, pair-side or common-extent references. The [release-header capture](../local_data/learning/source_release_headers.json) preserves the exact first lines and retrieval scope. The real header matches the local export; neither captured header exposes viewpoint. No CSV data rows were parsed or retained, no image archives were downloaded, and provider-declared full-file checksums were not independently verified.

Whole-body masks remain usable for the admitted crop condition, and provider identities remain identity/risk-supervision references. Pose and quality fields remain candidate auxiliary or weak signals. The [paper](https://arxiv.org/html/2506.04931v2#S2.SS4) reports viewpoint annotation, so a separate private/CVAT or other export may exist; absence from the inspected CSV schemas does not prove global absence. Source pose naming/coordinate semantics, real-image local detail validity and inter-image anatomical extent remain unsupported for the proposed evidence targets. The six collected cases still have no resolved references and were not relabeled.

**Action and acceptance boundary:** the [PRD](../prd/pferi.md#minimum-experiment-admission-decision) now gives each candidate output its training/reference admission condition and fixes the source-first, then bounded measurement-trial order. No new review packet, annotation, automatic target generator, pose pipeline or trained model was created. Another round of generic photograph review cannot substitute for a concrete training route. R1/R6 remain incomplete and R2-R5 undelivered; the evidence mechanism's identity-coverage benefit is still untested.

## First six-pair familiarization exercise

**Disposition (2026-10-18): REPAIR_REQUIRED; this bounded exercise is closed.** This is a development substage outcome, not acceptance of step 6c, construct qualification or R1. The planned independent pass and bounded rationale clarification have ended; no further answers or replacement labels are requested for this exercise. The candidate instructions did not establish the required separation between local visibility, detail sufficiency and anatomical correspondence. This does not establish that the evidence mechanism is ineffective.

The saved [collection receipt](../local_data/learning/qualification/private/collected/collection.json) binds both original exports and the canonical mapped [judgments](../local_data/learning/qualification/private/collected/learning.json). Each assessor completed six cases, with no missing/incomplete judgments or technical preparation failures; all prior-exposure responses were NO. The user confirmed independent completion without discussion, answer sharing or private-reference access before the original exports. The [descriptive summary](../local_data/learning/qualification/private/collected/summary.json) was generated by `scripts/prepare_review.py summarize` at commit `233931631ee185530bf198d7c8feeae8f4b6b375`. Its SHA-256 is `b8a70cb0b83fffd11d9ea7efffe107212a3b62e653cc3330d5727c1cdeb147b5`. It replays the raw mappings and reports all six source/provider-class strata, one case per stratum.

| Component | Exact categorical agreement / supported comparisons |
|---|---:|
| Flank visibility (image pairs of judgments) | 10 / 12 |
| Detail, both regions located (image pairs of judgments) | 10 / 10 |
| Same anatomical side (photograph pairs) | 5 / 6 |
| Common anatomical extent (photograph pairs) | 5 / 6 |

The raw detail count is 12/12; two image comparisons have structural detail UNKNOWN because no flank region was located by either assessor. The table separates the 10 comparisons with both regions located. All six categorical components agree in 4/6 cases. These are descriptive agreement counts, including agreement on UNKNOWN, not accuracy estimates or population-level reference validation.

| Assessor | Derived USABLE | Derived UNUSABLE | Derived UNKNOWN | Session wall minutes |
|---|---:|---:|---:|---:|
| assessor_a | 0 | 3 | 3 | 24.45 |
| assessor_b | 0 | 5 | 1 | 7.29 |

The candidate derived state agrees in 4/6 cases. Zero USABLE judgments supplies no positive usable example in this exercise; it does not establish channel-wide unusability. Timers include displayed/idle time and do not measure attention or justify annotation-throughput projections. The added clarification time was not recorded, so compliance with its two-minute ceiling cannot be verified.

The [post-export clarification source](../local_data/learning/qualification/private/collected/clarification.json), SHA-256 `82b43c6c7c0847308016ce604d89fa03585b12b907d34aaedc3513ce44c91aae`, preserves all six Chinese responses verbatim and binds the collection receipt. These are user-relayed post-export reasons; independent collection of the clarification itself is not established. They are separate from the original judgments and supply no replacement categorical labels or jointly supported resolution:

- A1/B1: both report a small visible flank portion; B additionally invokes insufficient comparison material. This is consistent with visibility YES if that portion can be anatomically localized; comparison sufficiency is a separate question. The text supplies no revised region or same-side basis and does not itself adjudicate the original categories.
- A6/B5: reasons describe differing direction or a frontal view with no visible side. Those descriptions do not establish opposite anatomical sides or nonoverlapping extent. The visibility category is not adjudicated from text.
- A5/B2: both repeat flank overexposure. That may describe a detail problem but supplies no anatomical basis for the submitted same-side/common-extent YES.

**Action and acceptance boundary:** the [PRD](../prd/pferi.md#r1-preparation-observable-target-and-data-contract) now makes the existing component boundaries more explicit and directs instruction repair plus supervision-source feasibility work before another photograph review. No frozen packet, original export, summary or collected judgment was rewritten. All six references remain UNADJUDICATED with null resolutions and no evidence targets, including the four categorically agreeing cases. No automatic new batch, bulk labeling, diagnostic, model loading/inference or training is started. R1/R6 remain incomplete and R2-R5 undelivered.

The collection/summary implementation passed 85 synthetic/software tests at its acceptance, with independent review. At this exercise closure the saved summary is checked by regenerating its nonvolatile content and rechecking original/artifact bindings; these checks support record integrity, not scientific reference validity.

## First implementation batch — steps 0-5

**Decision (2026-10-18): accepted for the bounded engineering scope.** The baseline is recoverable at commit `7dd522cda6ad16b4223b5ab7cb135ce4722b9752`; the accepted code and tests are at `9e6310103d71b90161ab6801b7ae970134ef1a53`. README, the single [project-wide PRD](../prd/pferi.md) and this result record now separate planned work, stage conclusions and R1-R6 delivery status. No additional progress document was created.

The [resource inspector](../scripts/inspect_resources.py) now uses exposure-specific local names and documents the legacy inventory fields as historical use, not learning assignments. Public interfaces, schemas and counts are unchanged; no partition or evidence annotation was created. Inspection of the retained matcher and native quality primitives found no coupling requiring a change. No reachable retired observer scheduler, annotation-writing entry point or old UI was found in the active code and documented commands, so no replacement or deletion was needed. Historical reads remain available.

- Validation: 39 tests passed with `.venv/bin/python -m pytest -q -p no:cacheprovider`; both documented inspectors retained their baseline output. [Inventory tests](../tests/test_inventory.py) and [matcher tests](../tests/test_common_matcher.py) check fixture paths and bytes on successful and rejected inspection, include a valid saved failed component, and guard model/feature execution and project writers. Independent code review accepted the change with no actionable finding.
- Saved-artifact check: the archived [matcher component](../local_data/history/outputs/m3/common_matcher_runs/run_component_check/result.json) remains COMPLETED, cosine 0.2865849698334703, identity verification NOT_ASSESSED and scientific status UNVALIDATED. This verifies stored artifacts, not new inference.
- Preservation: 1,448 selected protected files covering captured source, mentor sources, resource bindings, native metadata and the two inspected historical run trees retained their content bindings. Twelve cache entries retained their recorded file sizes/modification times or symlink targets. The source repository retained its recorded HEAD and dirty status; the [migration receipt](../sources/migration.json) was unchanged. Raw resources, cache and archived outputs remain outside Git. This batch did not rehash the full raw image collection or model weights.

Real model loading, training, new inference and locked comparison were not performed. Software checks do not establish extraction equivalence, evidence validity or scientific benefit. R1 and R6 remain incomplete; R2-R5 remain undelivered. The batch closes here; the next activity is step 6 / R1 qualification under the existing PRD.

## Resource migration

The clean active repository is `/Users/dshen/Desktop/scientific project/PF-ERI`. The source repository remains at `/Users/dshen/Desktop/scientific project/PF-ERI project/PF-ERI`, on `codex/evidence-conditioned-identity`, HEAD `672381b34e2c98b3779c00989888a0412254cd06`. Its dirty working state was captured before migration; the HEAD alone does not identify that state. [The migration receipt](../sources/migration.json) records source hashes, source status and asset destinations.

Native images, source/derived tables, saved historical outputs and the pinned MiewID cache were copied using APFS copy-on-write with independent inodes. Every regular file in the listed asset groups passed source/destination SHA-256 comparison. Captured source was separately checked against its original hashes. Model snapshot symlinks remain within the migrated cache. The original source hashes, Git HEAD and dirty status were unchanged at verification. No old Git directory, environment, retired UI, observer scheduler or old experiment CLI entered the active implementation. The original repository remains the historical Git record.

The native metadata inspector reports 39,760 image rows, 319 global official identities and 39,760 available image files. Source counts are 6,822 Bohemia, 17,997 Carpaths and 14,941 SNPA images; identities may span sources. Of these, 39,340 rows satisfy the retained metadata/mask-presence criteria. Metadata eligibility does not establish visual usability, mask validity or identity correctness.

The recorded-use union is 1,027 images across 293 identities. The other 26 identities contain 2,761 images, of which 2,740 satisfy those metadata criteria. The 38,733 image IDs without recorded use also include images belonging to previously used identities; they are not an independent-identity reserve. Historical access and checkpoint overlap remain UNKNOWN. No partition was selected or evidence annotation created. The provider's official identities support provider-expert-curated benchmarking; independent field validation is not established.

The faculty record and available Sarah meeting TXT/SRT and user-supplied summary were migrated. The 14 temporary email screenshots are unavailable locally; their existing transcriptions are retained without fresh source-image verification. Advice and project adoption decisions remain separate.

## Closed historical prototype

The following table is generated from the exact archived [run result](../local_data/history/outputs/m3/identity_comparison_runs/run_raw_fixed/result.json), rather than from a selected subset. The run is COMPLETED with terminal disposition STOP_OBSERVER_EXPANSION. It evaluated 24 pairs after a 12-pair calibration cohort. It concerns a pretrained observer/rule prototype, not the planned trained E.

| Condition | Accepted | Correct accepted | False merges | False splits | Abstentions | Technical failures | Total |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 24 | 13 | 9 | 2 | 0 | 0 | 24 |
| B | 24 | 13 | 9 | 2 | 0 | 0 | 24 |
| C | 24 | 13 | 9 | 2 | 0 | 0 | 24 |
| D | 1 | 1 | 0 | 0 | 16 | 7 | 24 |

A is direct matching, B quality selection, C confidence selection, and D the closed observer condition. The table uses their originally selected operating points; B/C selector families and their test-set tradeoff curves are a separate descriptive analysis in the archived result. Those curve points are not newly adopted policies. D's 16 abstentions comprise 15 UNKNOWN and one unusable state; its seven technical failures remain failures. The stopped route must not be retuned or its cohort reused as a fresh test. It does not resolve whether a qualified learned evidence model can help.

Historical [protocols and full result record](../local_data/history/source/results/002_m3_pair_benchmark.md), [source snapshot](../local_data/history/source/README.md), and all outputs retain their original bytes. Relative paths inside captured documents refer to their original layout and may not resolve in the archive. Historical hashes were not rewritten to claim current implementation equivalence. Some past executable states were uncommitted, so artifact verification is not a promise of complete historical model replay.

## Migration validation

- Clean-environment tests: 35 passed. They cover native mask handling, matcher contract/normalization/persistence and metadata inventory/read-only inspection. Matcher tests substitute deterministic test features; no real model was loaded.
- Live resource inspection: all 39,760 image paths available, recorded exposure bindings consistent, NO_PARTITION_SELECTED and Evidence annotations NOT_READY.
- Saved component inspection: COMPLETED, cosine 0.2865849698334703, identity_verification NOT_ASSESSED, scientific_status UNVALIDATED. This rechecks stored native crops, features and artifact bindings; it does not rerun inference.
- Python compilation and staged whitespace checks passed. Active documentation links resolve except the 14 explicitly disclosed unavailable temporary screenshots. Six migrated model-cache symlinks resolve inside this repository.
- Ten migrated matcher function ASTs match captured source after the atomic-writer import move; the atomic writer body is unchanged. The retained source/mask/measurement primitives are copied unchanged.

Independent read-only review accepted the bounded migration with no blocking finding. The reviewer reran all 35 tests and both inspectors, and independently confirmed the 51 source/snapshot hashes and original Git state. Real model runtime remains intentionally unverified.

Real model loading, training, new inference, evidence labels and scientific comparisons were not performed. The next work remains R1 qualification in the [project-wide PRD](../prd/pferi.md).
