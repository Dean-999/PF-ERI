# PF-ERI

Active GitHub repository: [Dean-999/PF-ERI](https://github.com/Dean-999/PF-ERI). The previous repository is retained read-only at [Dean-999/PF-ERI-archive](https://github.com/Dean-999/PF-ERI-archive). Both repositories are private. This repository starts from the clean migration baseline; the archive retains its existing remote history, while additional uncommitted source state remains preserved locally as recorded in `sources/migration.json`.

PF-ERI aims to develop and validate a learnable two-image evidence model that enables an identity-recognition system to make more reliable decisions from the visual evidence available in each photograph pair, while controlling false merges and false splits. The research question is whether explicit pair-evidence assessment provides higher identity-decision coverage under the same error constraints than image-quality filtering, matcher-confidence filtering and ordinary learned risk prediction. The study must separately establish whether evidence can be learned, whether its predictions improve identity decisions and whether the gain justifies additional annotation and computation.

The [selected algorithmic strategy](prd/pferi.md#algorithm-contract-and-evidence-required-for-its-claims) is ambiguity-aware partial region correspondence: compute lower and upper region-evidence support over all partial alignments within a declared cost budget of the optimum. The primary mechanism comparison uses a single optimal alignment with identical upstream inputs, supervision and resources. Region-conditioned heads remain the development baseline and input-dependency constraints. The [method and proof note](prd/innovation.md#9-selected-algorithm-support-bounds-under-correspondence-ambiguity) specifies the optimization, derivations and limitations. The numerical kernel is implemented; anatomical cost/query producers, learned integration, independent evidence validity and identity utility remain unverified. Data audits, auxiliary tasks and packaging support the method; the original fixed-M question, two risk constraints and R1-R6 remain unchanged.

The intended system is a trainable two-image evidence model **E**, a fixed identity matcher **M** and a validation-calibrated acceptance policy. Evidence results record the channel, regions, detail readability in both images, anatomical correspondence and state (usable, unusable, UNKNOWN). Identity results separately record the matcher score, acceptance status and conclusion (same, different, abstain); input and runtime failures are recorded separately. Usable evidence can support either same- or different-individual decisions. Insufficient evidence in one channel does not establish different identity or exclude other identity evidence in the photographs.

The first study is conditional on Eurasian lynx, unlinked photographs, one declared visual evidence channel, provider-curated identity references and fixed MiewID. The channel and evidence supervision still need qualification. Supported bilateral or multiview association is a separate later condition.

**Current manual-annotation authority (2026-10-26):** the owner clarified that `/Users/dshen/Desktop/v3/`, registered as `owner_supplied_task15i_development_screen`, replaces older versions of the same Task15I batch only. Other independent annotation tasks may be checked and reused. The separate 500-image Phase 4, 500-image Phase 6 and 160-pair two-assessor structural resources are registered as original-task candidate supervision; Phase 7 is their derived image index, not extra samples. Superseded Task15I responses remain excluded. Source authority does not establish target transfer, independent evaluation or full-E training admission. External originals and frozen archives remain unchanged.

## Fixed deliverables and current state

The [project-wide PRD](prd/pferi.md) defines the overall goals and acceptance criteria; the [result record](results/002_m3_pair_benchmark.md) contains consolidated stage-level results after stage closure, not routine progress or intermediate checks. The six deliverables are fixed; completion of one does not establish another.

| Deliverable | Current state |
|---|---|
| R1 — Task, data and supervision | In progress: source/input contracts, component/risk mathematics and candidate budget scenarios are specified. The completed producer run and six-pair human exports are preserved; qualified full-E targets/references, learning roles and condition-specific numerical budgets remain open. |
| R2 — Trained evidence model E | Complete E is not implemented/trained as an accepted end-to-end model; no complete-E checkpoint exists. Historical structural-rating heads were trained for a different target and closed with NO_ADVANCE. |
| R3 — Working M + E + policy system | Fixed M, producer/review tooling and trained development risk comparators exist. Complete E and the calibrated learned acceptance policy are not delivered. |
| R4 — Fair locked comparison | Comparator/input/supervision requirements and sensitivity calculations specified; operating targets, protected allocation and a valid uncertainty procedure are not frozen. No locked comparison executed. |
| R5 — Complete empirical answer | Full-E learnability, incremental identity utility and net annotation/compute benefit have not been demonstrated. Historical observer/probe results remain separate. |
| R6 — Reproducible research package | Producer engineering delivery, locked dependencies, saved diagnostic evidence and review/logic-processing code exist. The full trained-study package remains incomplete. |

**Verified engineering scope (2026-10-26):** the frozen [producer delivery](outputs/m2/producer_final/README.md) is ENGINEERING_ACCEPTED with 338 passed / 0 failed / 0 skipped tests recorded for Python 3.11 and 3.12; those are release-time checks, not a fresh full-suite result for the current dirty workspace. The [returned real-GPU synthetic smoke](</Users/dshen/Downloads/pferi-final-smoke-results.zip>) is COMPLETED with 2/2 VALID and quality PASS. The [real-photo diagnostic](outputs/m2/producer_reference_check/producer-reference-run/report.json) is COMPLETED with 10/48 VALID and quality FAIL. The [candidate constrained decoder](outputs/m2/producer_constraints/qualification.json) is CPU PASS_WITH_LIMITS, with `runtime_admitted=false`; its recorded software check has 145 passing tests and does not verify CUDA integration.

The current work is **R1 / stage A (1) specification**, under the [evidence-based route and stage A exit](prd/pferi.md#evidence-based-route-and-stage-a-exit). Human availability supports small independent reviews; bulk manual classification/annotation is not a default prerequisite. The private interchange importer and six-pair anonymous review workflow are available, but the first exercise is closed with REPAIR_REQUIRED. Source masks and available pose annotations are reused only for their supported tasks; marking readability and anatomical correspondence still require qualified references. Automatic/weak training targets remain separate from independent evaluation, and adequate supervision within the small-review constraint is not yet established. Qualification-only DEVELOPMENT roles are explicit in the generated private bundle; training, validation and evaluation roles remain unassigned. Provider official individual labels are accepted for provider-label identity benchmarking; they are not evidence-sufficiency labels or independently established field truth.

The [research basis and minimum standards](prd/pferi.md#research-basis-and-minimum-standards) connects primary literature to the model, comparator matrix, four separate data budgets and R1-R6 checklist. The existing [source record](sources/pferi_strategy_research.json) retains selected original works/reports, reading limits, retrieval provenance and reproducible sample-size scenarios. No universal minimum number of E training pairs is established: published image totals, mined pair rows and independent accepted test decisions are different units. Illustrative risk/power calculations are conditional and do not freeze project targets or establish confirmation capacity. Exact MiewID checkpoint-use terms remain unresolved; the PRD records the provider/card discrepancy and the owner-directed, single internal execution exception below. That exception does not authorize demo distribution or change historical results.

The [minimum paired training specification](prd/pferi.md#minimum-paired-training-specification) fixes the conditional E/risk responsibilities, masked categorical objectives, protected data roles and run-admission checklist. Its [algorithm contract](prd/pferi.md#algorithm-contract-and-evidence-required-for-its-claims) separates region selection, region-bound assessment and two-risk acceptance; joint selection and algorithmic novelty remain unverified candidates under the fixed core question. The ID-joined legacy check found seven B-zero shared-region ratings with positive A ratings (0.15-0.30); these are disputed old-rubric observations, not current extent negatives. Two user-confirmed positive relations remain development observations. Source inspection located 500 Phase 4 packet JPGs in the original repository and a pre-pooling boundary in the pinned timm implementation; neither is yet a qualified current-E input/target or runtime check. The metadata inspector reports 18,782 encounter groups, including 22 spanning multiple official IDs. Training stays on HOLD until region/detail supervision, reference applicability, runtime/native-detail access, role capacity and numeric budgets are supported; no model or split was created.

The [producer/reference diagnostic](prd/pferi.md#proposed-producerreference-diagnostic) has a matching [completed real-GPU run](outputs/m2/producer_reference_check/producer-reference-run/report.json): 24 pairs / 48 calls, 10 VALID and 38 INVALID_OUTPUT, quality gate FAIL. This verifies execution, not anatomical correctness or automatic-label admission. The fixed six-pair stream has two preserved first exports; the owner declined another assessor pass. Four [mechanical conditional adjustments](outputs/m2/producer_reference_check/components/private/logic.json) preserve raw observations and exclude structural states from conditional support; the separate B completion is an owner relay. No joint seal or training targets were created. PRIMARY `region_support` is null by design and cannot invalidate primary judgments; missing saved regions remain distinct. The [current full-E admission decision](prd/pferi.md#minimum-experiment-admission-decision) is HOLD_UNDER_CURRENT_RESOURCES: region/target supervision, protected independent references, data roles/M-error support and numerical risk/cost allocations remain unqualified. Existing manual observations remain candidate supervision, not discarded data. No further review, model run or placeholder trainer is requested. The original retired Producer 1 cohort and its 0/48 result remain unchanged; the later CPU constraint qualification does not revise either executed run.

The [implementation sequence and responsibility map](prd/pferi.md#implementation-sequence-and-repository-ownership) fixes steps 0-10. The [first batch, steps 0-5, passed its engineering acceptance](results/002_m3_pair_benchmark.md#first-implementation-batch--steps-0-5): the baseline is preserved, document/data/matcher boundaries checked and read-only entry points verified. Already-correct parts remain unchanged. Steps 6-10 depend on qualified supervision and evaluation capacity; refactoring does not complete R2-R5.

The [current supervision decision](prd/pferi.md#minimum-experiment-admission-decision) keeps the component-specific route and adds a reference-basis gate to the existing producer/reference diagnostic. The owner package supports its original whole-pair reviewability task; aggregate labels, CLIP/VLM concepts, pose/correspondence and quality proxies do not yet qualify E components. The owner-confirmed reviewer resource and frozen visible-support checklist provide the diagnostic procedure; empirical reference yield and validity are outcomes to test. Agreement and two-YES/two-NO occupancy cannot certify anatomical accuracy. The owner authorized this single bounded diagnostic on 2026-10-23 under the unchanged budgets; full-E training and automatic label export remain on HOLD.

The [minimum experiment admission decision](prd/pferi.md#minimum-experiment-admission-decision) holds unspecified real training and the unqualified complete-E route. The goal and R1-R6 remain fixed; a component model is an intermediate result. Exploratory components need their own qualified targets, development roles/reference plan and budget; final confirmation capacity is a separate gate. The [supervision route](prd/pferi.md#selected-supervision-and-independent-evaluation-route) keeps independent references suggestion-free and chooses qualified source/direct/assisted training signals per component, without requiring bulk human training labels by default. Adequate supervision for every required output remains unestablished. Its bounded full-component check [closed with INCONCLUSIVE](results/002_m3_pair_benchmark.md#full-component-measurability-and-cost-check), without another batch or additional assessor work. The [component supervision and input contract](prd/pferi.md#component-supervision-and-input-contract) now binds every required E output to its observable meaning, supported source use, conditional target eligibility, crop coordinates and independent check. No full-E target producer is qualified: the categorical extractor has no training caller or region loss, and the legacy numeric head remains a separate contract. The [detail/extent supervision decision](prd/pferi.md#detail-and-extent-supervision-decision) identifies semantic geometry and crop quality as auxiliary/control candidates, without selecting a default next experiment; neither supplies complete E labels. The [four-route comparison](prd/pferi.md#selected-supervision-and-independent-evaluation-route) selects a hybrid use of existing/automatic signals and small independent references. The immediate shared gap is qualified region-bound detail/extent references and their actual cost. The separate two-case recovery [closed with INCONCLUSIVE](results/002_m3_pair_benchmark.md#targeted-recovery-of-existing-evidence-references), without supported anatomical resolutions; its supplements remain separate from the earlier batches. Missing adjudication and absent conditional extent-NO support are separate problems; even successful recovery cannot complete the latter or accept R1. Future pose/correspondence setup and label savings remain unmeasured. Full-E admission still requires independent region-bound detail/extent references and their cost; an auxiliary component has its own narrower target/reference gate. The recovery is closed; further review batches and training remain unadmitted. The prepared [relative-detail component trial](prd/pferi.md#relative-detail-component-trial) remains deferred. No trained-E or identity-utility conclusion follows from this check.

The [source follow-up and reusable-method assessment](prd/pferi.md#source-and-automatic-component-admission) found public mask/pose annotations but no separate viewpoint/region export in the inspected release. Of 5,206 pose-bearing rows, 2,080 are provider pose-TRAIN and 3,126 pose-TEST; these are not PF-ERI roles. Public model/output contracts have been assessed; their availability does not establish evidence-reference validity or require retraining existing backbones. A bounded public-thread check found no answer to the demonstrated missing-export/protocol question. The prepared author request is retained only as an optional, unsent draft; it is not the default next action or a prerequisite for otherwise admitted development. The owner directed work to continue with existing materials. No email, new annotation task, model run or spending follows from that direction alone.

The [legacy resource reuse decision](prd/pferi.md#legacy-resource-reuse-decision) records the structural/image-factor targets, image conditions and provenance limits. The owner-authorized independent-task imports are available for checking original-task supervision; old fitted coefficients and closed scientific results are not current E deliverables. [sources/migration.json](sources/migration.json) separates active per-task registration from superseded Task15I provenance.

The PRD also fixes the shared crop/features/quality interface and the version-specific pose boundary. Existing M extraction/replay remains canonical; E and learned risk must share admitted upstream information. The official AnimalPose config/checkpoint pairing is documented, but pose runtime and transfer are unverified. Cached model weights and successful saved-score inspection do not establish fresh inference or a qualified evidence model. The bounded legacy-rating probe below has its own enhanced-full-frame condition and does not replace this primary system contract.

The [pattern-overlay adoption decision](prd/pferi.md#detail-and-extent-supervision-decision) defers marking extraction/alignment/overlap scoring as an active module and retains it only as a conditional local-matching comparator. Similarity under estimated masks and registration does not supply E's anatomical labels. No new implementation, experiment or changed M input is admitted; a narrowly claimed identity comparator can later use its own target/reference and budget gate.

The [sample/resource planning section](prd/pferi.md#how-many-pairs-are-actually-required) now separates symmetric/asymmetric risk scenarios, positive useful-gain margins and the no-identity-reuse capacity illustration. The [current public-source check](prd/pferi.md#source-and-automatic-component-admission) inspected CzechLynx, AP-10K and Leopard ID 2022: geometry/viewpoint candidates do not directly replace the missing detail/common-extent references. New GPU and human-work budgets are owner-undecided, not zero or unlimited. No scenario is frozen, no source is imported, and no experiment or additional annotation is authorized by this planning work.

The elected [core-reuse condition](prd/pferi.md) adds single-scale known-warp triplets, direct/W-bipath objective terms and within-group RankIQA ranking through `pferi.auxiliary_objectives`. These are tensor primitives with pinned source/license records, not a new trained model. The existing original-task auxiliary training run remains closed. Real auxiliary weights, sampling and full-E admission are unchanged. The separate 23-video EIDC feasibility check is elected but technically blocked before content inspection because reliable continuous-video viewing is unavailable; no candidate or reference labels follow from that preflight.

```python
from pferi.auxiliary_objectives import (
    make_warp_triplet, warp_consistency_terms, rank_iqa_loss,
)
```

The geometry API uses one common pixel grid and backward `target_prime -> target` flow; masks encode geometric in-view validity. `warp_consistency_terms` receives an explicit scalar `objective` callback and returns separate terms, so this API chooses no empirical loss weights. `rank_iqa_loss` takes same-source/distortion score rows ordered best-to-worst and requires an explicit margin; it does not define categorical detail targets. Check the tensor contracts without loading a model:

```sh
.venv/bin/python -m pytest -q tests/test_auxiliary_objectives.py
```

The single-model semantic-correlation profile uses the existing six original/translated FIT cases and the source-pinned `PWarpCSFNet_SS/spair` raw-correlation adapter. It preserves both complete 400-by-400 similarity matrices and target features; it creates no anatomy labels, decoded flow, certified PF-ERI costs or trained E. The old XFeat/AnimalPose entry point, frozen implementation hashes and saved results remain unchanged. The [source and runtime contract](prd/pferi.md) limits the user-local check to one CPU initialization, six paired forwards, 600 cumulative seconds, 4 GiB observed RSS and 512 MiB outputs.

The author-linked checkpoint is staged under `local_data/engineering/semantic_correspondence/` and its observed full-file digest is bound in `assets.json`; it has not been tensor-loaded or used by a model. The selected weight grant remains UNKNOWN in the inspected sources, so the current preflight reports BLOCKED. Read-only preflight:

```sh
.venv/bin/python scripts/check_semantic_correspondence.py preflight \
  --plan outputs/m2/component_check/plan \
  --assets local_data/engineering/semantic_correspondence/assets.json
```

Only after the source gate is supported and preflight returns `STATIC_READY_RUNTIME_UNVERIFIED`, the already elected user-local command is:

```sh
.venv/bin/python scripts/check_semantic_correspondence.py run \
  --plan outputs/m2/component_check/plan \
  --assets local_data/engineering/semantic_correspondence/assets.json \
  --output outputs/m2/component_check/semantic_run
```

The run refuses an existing output directory. The same entry point's `report --run outputs/m2/component_check/semantic_run` regenerates a report from saved, hash-bound arrays without loading a model. A completed runtime check does not establish cross-individual anatomical correspondence, readable marking detail or identity utility.

The [per-image SFNet API](src/pferi/semantic_correspondence.py) also exposes `extract_sfnet_features` and `correlate_sfnet_features`: reuse eval-mode feature records across pairs while retaining both full raw correlations. It does not write a persistent cache or load weights automatically. The [query-fusion module](src/pferi/evidence.py), `QueryFeatureFusion`, consumes detached DINO `[B,1024,384]` and SFNet `[B,400,2048]` features with separate query masses on their own grids. It preserves the 2,432 normalized pooled input coordinates and adds a trainable residual branch; the default 32-wide branch has 78,912 parameters. This returns features, not E categories or a trained checkpoint. Actual region/source bindings, cross-task roles and a training budget remain required by the [fusion software contract](prd/pferi.md). Historical preflight/run artifacts retain their recorded implementation bindings; a saved receipt is not a current-code check after an adapter change.

## Local use

Active repository: `/Users/dshen/Desktop/scientific project/PF-ERI`.

```sh
cd '/Users/dshen/Desktop/scientific project/PF-ERI'
uv sync --extra test
.venv/bin/python scripts/inspect_resources.py
.venv/bin/python scripts/inspect_matcher.py
.venv/bin/python -m pytest -q
```

The inspectors read metadata or saved component artifacts; they do not load models, edit labels or select a cohort. The resource inspector preserves source row order and checks recorded image-to-identity bindings. Its legacy inventory names `development_image_ids` and `recorded_development` describe recorded historical use, not current training/validation assignments. Metadata capacity is not confirmation readiness. The saved matcher inspector checks the component contract and artifact hashes; it does not reproduce historical inference.

The resource inspector additionally reports known `(source, encounter)` groups, multi-image/multi-identity groups, missing encounters and identities with at least two recorded encounters by recorded-exposure status. These counts use all raw provider rows before metadata-eligibility filtering; they are not eligible-learning counts, independent-sample counts, identity links or a proposed split. Absence of recorded exposure does not establish absence of historical access or checkpoint overlap.

The three selected external sources are registered in `configs/resources.yaml`. Acquire the public EIDC release and inventory all three through the existing import entry point:

```sh
.venv/bin/python scripts/import_resources.py --external --fetch-eidc
```

Raw media and catalogue bytes stay under `local_data/external/eidc_chornobyl/`; acquisition bindings and first failures are retained there. Directory listings and publisher HTML are saved as HTTP-response snapshots. Server-transformed HTML can differ from the listed file size; that difference is recorded, while raw-media and catalogue size mismatches stop acquisition. The generated inventory is `outputs/m2/external_sources/report.json`. Its EIDC `media_reference_index` traces each actual media path back to original row numbers and first/last endpoint references. Repeated references are counted separately from unique files; these links assign no animal identity. EIDC data require the attribution **“Contains data supplied by UK Centre for Ecology & Hydrology.”** and citation of [the original dataset](https://doi.org/10.5285/c099d04e-72e0-4ee9-ac72-11dc004ec1f6). The acquisition uses four requests at most, a 60-second socket timeout (not a total request-duration limit) and an 8-GiB advertised-file ceiling, with no automatic retries.

For author deliveries, place the unmodified Bavarian package under `local_data/external/bavarian_flank/` and Zagreb package under `local_data/external/crolynx_zagreb/`, or update their registered roots. Then run `scripts/import_resources.py --external` to inventory without network acquisition. The configuration lists the original images, label definitions and linkage records to request. Missing packages remain explicitly awaiting delivery; supplied files require schema qualification before label use. Zagreb currently includes the authors' public analysis workbook, recorded with its URL/hash in `sources/pferi_strategy_research.json`; raw photos and an image-instance crosswalk remain outstanding. The owner accepts EIDC event/individual annotations and Zagreb review annotations as provider-reported source data. The inventory exposes their source-annotation admission separately from full-E/confirmation status. EIDC keeps its catalogue row units; the Zagreb parser preserves workbook row/column coordinates and keeps reference identity values separate from AI outputs. Raw quality codes/comments are not converted to PF-ERI evidence labels. Intake creates no training targets, provider masks, learning roles or independent test set, and runs no models.

To inspect available supervision metadata without creating labels or learning roles:

```sh
.venv/bin/python scripts/inspect_resources.py --supervision
```

This optional JSON mode reports raw mask-canvas/pose/coat-pattern coverage, source and recorded-identity groups, missing/empty/malformed annotations, and finite coordinates outside their declared canvas. It records input bindings, the Git base revision and actual implementation-file hashes (including uncommitted source changes), writes no files, and cannot be combined with `--learning-bundle` or `--legacy-resources`. The default text inspector is unchanged. A saved `local_data/learning/supervision_audit.json` is captured stdout, not a learning bundle; regenerate to a fresh file. A present keypoint, a missing keypoint and an independently qualified evidence label have different meanings. See the [source and automatic-component admission rules](prd/pferi.md#source-and-automatic-component-admission) for permitted reuse and remaining gaps.

The authoritative [Task15I manual-annotation package](local_data/learning/legacy/owner_supplied/task15i_development_screen/) contains 1,600 development pairs and 3,200 accepted first-pass responses. Its nine files remain byte-identical to the owner-supplied package, including eight verified checksum entries. Raw decisions preserve `review_ready`, `not_review_ready` and `uncertain`. The supplied binary outcome is ready only when both responses are `review_ready`; it is not an E component or identity target.

The saved P3/P5 Brier arithmetic reproduces (0.19490913 / 0.18904623). One exact rendered-content group crosses folds 0 and 4, despite zero endpoint-ID crossings; preserve the original report and this interpretation limit separately. No refitting or corrected performance is claimed. These are historical reviewability results, not E or identity-utility results.

```sh
.venv/bin/python scripts/import_resources.py --source-id owner_supplied_task15i_development_screen
.venv/bin/python scripts/inspect_resources.py --readiness-resources local_data/learning/legacy
```

Both readiness CLI modes explicitly select this owner Task15I source, with no fallback to archived reviewer CSVs. The separate `legacy_candidate_supervision_resources_2026-10-19` registration permits checked restoration of the independent structural/image-factor tasks through the same importer. Inspect them with `.venv/bin/python scripts/inspect_resources.py --legacy-resources local_data/learning/legacy`; this preserves original targets, both assessors and input conditions without creating current region-bound E targets or assigning roles. The broader historical readiness import remains retired. Older saved capacity/replay records and closed probe results retain their historical meaning; no fit or model run follows from source restoration.

The [original-task auxiliary interface](prd/pferi.md#original-task-auxiliary-supervision-interface) recovers Phase 4 packet JPEGs byte-for-byte through the same importer and emits original image-factor targets with explicit source/input masks. It retains Phase 4 version differences and unavailable Phase 6 displays as blocked records, preserving all original labels. The mask records source availability; a training caller must still apply learning-role/fold restrictions. The existing structural and owner Task15I target readers remain separate.

```sh
.venv/bin/python scripts/import_resources.py --source-id legacy_candidate_supervision_resources_2026-10-19
.venv/bin/python scripts/inspect_resources.py --legacy-resources local_data/learning/legacy --legacy-auxiliary > local_data/learning/legacy_auxiliary.json
```

The generated [auxiliary dataset](local_data/learning/legacy_auxiliary.json) retains 1,000 records: 386 Phase 4 images have source/input-qualified masks; 114 retain unresolved version differences. All 500 exact Phase 4 packet JPEGs are restored. Phase 6 retains its 500 records with masked targets because its reviewed inputs are unverified. The source mask is not a learning-role allocation or independent-reference qualification.

This preparation runs no models. The generated dataset keeps original full-image tasks and input conditions distinct from current E's region-bound targets; source/identity/encounter fields support dependency control and are not predictor features.

### Reused local-matching component

The optional XFeat adapter reuses the [original sparse extractor and matcher](https://github.com/verlab/accelerated_features/tree/e92685f57f8318b18725c5c8c0bd28c7fe188d9a) at a fixed commit. Its packaged core, Apache license and adaptation provenance are under `src/pferi/_vendor/xfeat/`; PF-ERI's input/output boundary is in `src/pferi/local_matching.py`. The original acquisition reference remains separate under `local_data/engineering/visual_reuse/xfeat/`. Only sparse extraction and mutual-nearest-neighbor matching are supported by this adapter; no weights are distributed.

```sh
uv sync --extra local-matching --extra test
.venv/bin/python -m pytest -q tests/test_local_matching.py
```

For a separately specified user-local component run, `checkpoint_path` must name an existing local XFeat checkpoint and `crops` must contain admitted PIL RGB crops, each at least 32 pixels wide and high:

```python
from pferi.local_matching import (
    load_xfeat, extract_xfeat_features, match_xfeat_features,
)

extractor = load_xfeat(checkpoint_path)
features = extract_xfeat_features(extractor, crops)
matches = match_xfeat_features(extractor, features[0], features[1])
```

Extract each image once and reuse its record across pair queries. Inputs are converted once to float32 BCHW in [0,1]. Keypoints refer to the delivered crop's pixel `(x,y)` frame, with its native width/height retained; they are not full-photo coordinates. The upstream extractor resizes dimensions down to multiples of 32 and rescales output points back. Its device choice is CUDA when available, otherwise CPU; no MPS path is claimed. `NO_KEYPOINTS`, `NO_MATCHES` and `MATCHED` describe local-matching outcomes, not evidence states or identity decisions. Matching preserves the upstream strict cosine-cutoff rule; cutoffs at or below zero disable its score filter. Reported descriptor dot products are uncalibrated upstream cosine scores.

Importing the adapter loads no model and downloads no checkpoint. Feature records are in-memory component outputs; bind checkpoint identity, extraction settings and image inputs in a run manifest before persisting or combining records across extraction configurations. Software checks use injected extractors and constructed tensors; actual checkpoint loading, runtime and PF-ERI benefit remain unverified. This interface does not reopen an existing experiment or complete E. See the [implementation-selection and preparation contract](prd/pferi.md#selected-supervision-and-independent-evaluation-route).

An additional matcher reuses the Apache-2.0 Kornia v0.9.0 SNN/SMNN core with the same extracted records, without another encoder or a Kornia installation:

```python
from pferi.local_matching import match_smnn_xfeat_features

ratio_matches = match_smnn_xfeat_features(features[0], features[1])
```

This separately versioned CPU-float32 mode requires mutual matches and both directional nearest/second-nearest L2 ratios to pass an inclusive cutoff, default 0.95. Its `distance_ratios` are the larger directional ratio, with lower values indicating more distinctive nearest matches; they are neither XFeat cosine scores nor calibrated probabilities. Fewer than two descriptors on either side returns `INSUFFICIENT_NEIGHBORS`; undefined zero-over-zero ratios yield no retained match. The result covers selected matches only, not a complete ambiguity map. Distance storage grows with the product of descriptor counts. The [retained core and provenance](src/pferi/_vendor/kornia_matching/) document the supported subset and adaptations.

### AnimalPose anatomy interface

`src/pferi/pose.py` adapts MMPose's supplied-box API for the original AnimalPose20 keypoint order. It requires a separately provisioned MMPose runtime and explicit local config/checkpoint files. The default project environment is not qualified for MMPose; the separately qualified CPU environment is described below. No framework or model weights are bundled. Use the inspected official AnimalPose config and preserve its local base-config assets. Configs are caller-trusted executable inputs; the wrapper does not retrieve configs or checkpoints.

```python
from pferi.pose import load_animalpose, extract_animalpose_keypoints

pose_model = load_animalpose(config_path, checkpoint_path, device="cpu")
pose_records = extract_animalpose_keypoints(pose_model, crops)
```

The adapter validates the exact 20-point taxonomy and configured BGR-to-RGB preprocessing. Each native PIL RGB crop is passed as a copied BGR array with the original API's full-image box. Returned points already use the delivered-crop pixel frame; they are not inverse-transformed again. Finite out-of-frame predictions are retained with `in_frame=False`. Records preserve point names and model scores without deriving side, visibility, evidence states or identity labels; the model's `keypoints_visible` alias is not used. Record the config, checkpoint, runtime and source bindings before persisting formal-run features. Adapter unit checks use injected APIs and constructed arrays; the separate runtime qualification below also checks actual API imports and a CPU operator, without loading a model:

```sh
.venv/bin/python -m pytest -q tests/test_pose.py tests/test_local_matching.py
```

### Six-crop component compatibility check

The authorized next check binds six already exposed FIT crops from distinct groups, creates one fixed `(8,8)` translation per crop, and measures conditional coordinate consistency. It makes no new M call, training update or evidence annotation. Preparation and static preflight load no model:

```sh
.venv/bin/python scripts/check_components.py prepare --output outputs/m2/component_check/plan
.venv/bin/python scripts/check_components.py preflight
```

Preflight exits with code 2 and `BLOCKED` when modules or the asset manifest are missing. Module presence alone does not establish binary/API compatibility. Keep MMPose in a separately qualified compatible CPU runtime; do not assume it works with the project's Torch environment or install it as an implicit part of this check.

The [six-group input plan](outputs/m2/component_check/plan/plan.json) is prepared and its native/translated pixels and valid masks have been checked. The historical [project-environment preflight](outputs/m2/component_check/preflight.json) remains `BLOCKED` and unchanged. The unmodified [isolated setup](outputs/m2/component_check/setup.json) failed at a Torch header compilation error. The separately authorized [upstream-header condition](outputs/m2/component_check/header_repair/run.json) now closes `QUALIFIED_SOFTWARE_ONLY`: MMCV compiled with [PyTorch's official six-line repair](https://github.com/pytorch/pytorch/commit/e8662e836a84a6a72deda4ab0d3c0ff4f996ffab), and actual MMPose API imports, the paired AnimalPose config/20-name taxonomy and a native CPU NMS check passed. The initially omitted declared MMDetection dependency was installed once as 3.2.0, preserving the failed import and original deadline. The original Python 3.12/Torch 2.8 environment, lockfile, FIT plan and earlier receipts remain unchanged.

The isolated runtime has CPython 3.11.15, Torch 2.1.2, torchvision 0.16.2, NumPy 1.26.4, MMCV 2.1.0, MMEngine 0.10.7 and MMPose 1.3.2. Both selected checkpoints and their [asset manifest](local_data/engineering/component_runtime/asset_manifest.json) are provisioned. Neither checkpoint was loaded during setup; both were subsequently loaded in the owner-local run below. The same-version Torch reinstall during MMPose installation restored the original runtime header after the successful build. The receipt separately binds the repaired build input, original/restored header and identical retained/installed native extension; do not reapply the patch or rebuild. The [resolved dependencies](local_data/engineering/component_runtime/dependencies.freeze) and [software qualification](local_data/engineering/component_runtime/qualification.json) describe this local condition.

All 98 related software tests passed in the isolated runtime. An additional `pip check` fails on Torch's installed x86-64 wheel tag. Read-only comparison against the SHA-256-verified [official PyPI ARM64 wheel](https://pypi.org/project/torch/2.1.2/#files) established that the wrong tag is present upstream: installed WHEEL metadata and three core native binaries match the official archive exactly, and those binaries are ARM64. Dependency requirements have no missing/conflicting packages. This packaging-metadata failure is retained; it is not a passing package check or a guarantee of model execution. No metadata was rewritten.

`python scripts/setup_components.py` owns isolated setup and refuses an existing runtime or receipt. Its 1,800-second setup budget is separate from the model check; this condition is closed and must not be rerun. The [fresh static preflight](outputs/m2/component_check/runtime_preflight.json) reports `STATIC_READY_RUNTIME_UNVERIFIED`, zero model calls and CPU selection. That static status remains separate from the actual API/operator qualification. AnimalPose checkpoint-specific terms remain UNKNOWN; local file hashes do not supply a publisher license or anatomical validation.

The owner completed the [six-crop real run](outputs/m2/component_check/run/run.json); its [report](outputs/m2/component_check/run/report.json) records `EXECUTION_COMPLETED_MEASUREMENT_UNVALIDATED`. The recorded interval is 9.31 seconds, including the first report generation but excluding final rewrites and terminal rendering. Both backends produced twelve records. XFeat MNN per-crop median/P90 translation residuals span 0.146-0.614 / 0.838-2.125 pixels with 67.22-92.47% retained-detection support; SMNN medians/P90s span 0.146-0.614 / 0.838-1.350 pixels with 59.11-91.48% support. Both XFeat matchers still retain a worst residual of 226.898 pixels. AnimalPose medians/P90s span 6.157-11.314 / 12.815-44.216 pixels, with a largest eligible point residual of 335.031 pixels. These are conditional fixed-translation diagnostics; natural-pair correspondence, anatomical accuracy and identity benefit remain unvalidated. See the [stage result](results/002_m3_pair_benchmark.md#six-crop-real-component-execution-and-translation-consistency) for exact supports, resource observations, verification and limits.

The subsequent [pose-source applicability check](results/002_m3_pair_benchmark.md#six-crop-pose-source-reference-applicability) verifies the official metadata lineage and operational source-raster/crop mapping. Three of six crops have 48 source points; 47 are inside the delivered crop, including eleven unambiguous midline reference candidates. The other three lack pose annotations. Full laterality/joint-alias semantics and anatomical accuracy remain unqualified. That source-qualification stage computed no prediction errors. The subsequent [saved-point agreement diagnostic](outputs/m2/component_check/source_agreement/report.json) now reports per-image median errors of 28.956, 19.931 and 27.731 pixels, with a largest discrepancy of 108.626 pixels, using only the eleven in-crop midline candidates. The [stage result](results/002_m3_pair_benchmark.md#saved-midline-point-source-agreement) preserves the initial software-contract failure/correction, resource accounting and validation. No new model output or training was generated. These are descriptive agreements with model-assisted provider annotations, not independent anatomical accuracy or acceptance of the pose component.

The following is the completed owner invocation, retained for provenance; do not rerun it or reuse its output directory. Its provisioned manifest has exactly `xfeat_checkpoint`, `animalpose_config` and `animalpose_checkpoint`, each with `path`, `sha256`, `source_url`, `revision` and `license`:

```sh
local_data/engineering/component_runtime/environment/bin/python scripts/check_components.py run \
  --plan outputs/m2/component_check/plan \
  --assets local_data/engineering/component_runtime/asset_manifest.json \
  --output outputs/m2/component_check/run
```

Replay the completed report without model calls:

```sh
local_data/engineering/component_runtime/environment/bin/python scripts/check_components.py report --run outputs/m2/component_check/run
```

Use that qualified runtime's Python for preflight/run. The first attempt is preserved and output directories cannot be reused. Each backend has a 600-second subprocess ceiling within a 1,800-second overall acceptance ceiling, 4 GiB observed RSS and 512 MiB output budget. RSS/output polling can miss transient excursions; the overall check cannot interrupt parent-side blocking filesystem operations. These limits are resource choices, not speed predictions. Raw arrays, resolved pose config, source/config/implementation bindings, runtime versions, logs and named-point diagnostics remain available for model-free replay. Empty matches and unsupported denominators stay explicit. `COMPLETED` means execution completed; anatomical accuracy, evidence validity and identity benefit remain unestablished. See the [full protocol and limitations](prd/pferi.md).

### Annotation inventory and completed uses

Annotation inventory and the input of one experiment are different counts. The completed-run manifests establish the following uses; preparation alone is not counted as model training.

| Annotation family | Registered amount | Completed use | In the current three-head partial fit |
|---|---:|---|---|
| [Task15I reviewability](local_data/learning/legacy/owner_supplied/task15i_development_screen/) | 1,600 pairs / 3,200 responses | Supplied historical P3/P5 development-screen outputs and Brier arithmetic were inspected; this does not establish a new component-E fit | No |
| [Independent structural ratings](local_data/learning/legacy/work/pferi_v2/gpu/measurement_feasibility/structural_oracle_responses/) | 160 pairs / two assessor tables | The [legacy-probe plan](outputs/m2/legacy_probe/plan.json) binds both response files; all 160 pairs appear in the union of fitting folds, with 92 distinct out-of-fold validation pairs | No |
| [Phase 4 image factors](local_data/learning/legacy/data/labels/czechlynx/czechlynx_mechanism_visual_factors_full_annotated.csv) | 500 images | The [returned auxiliary plan](outputs/m2/auxiliary_training/observed/run/plan.json) selects 386: 306 fit / 80 validation, for the completed 20-epoch DINOv2 run. The other 114 retain unresolved source-version differences | No |
| [Phase 6 image factors](local_data/learning/legacy/data/labels/czechlynx/czechlynx_phase6_unique_500_v2_balanced_image_annotation_v1.csv) | 500 images | Retained in the auxiliary dataset with masked targets; zero selected in the returned run because reviewed-input bindings remain unverified | No |
| [Current component judgments](outputs/m2/evidence_binding/audit.json) | 48 assessor observations / 24 cases / 72 manual-region positions | The [partial-fit run](outputs/m2/evidence_partial/run/run.json) uses 26 FIT / 22 CHECK observations, retaining original targets/masks; common extent is untrained | Yes |

The Phase 4 auxiliary run predicts the original pattern-visibility, visible-side, side-evidence-quality, body-fraction, blur and occlusion categories. The structural run predicts its original fractions/viewpoint ratings. Their original task meanings and inputs must remain explicit when considering reuse. The current partial fit pins the frozen MiewID encoder; the returned DINOv2 auxiliary delta is not connected to this fit. Transfer from that already trained auxiliary representation into region-bound E has not been evaluated. Limited supervision in this particular partial fit therefore does not establish a lack of annotations across the project.

### Fixed-M risk data preparation

The immediate implementation priority is the [development-data preparation contract](prd/pferi.md#minimum-paired-training-specification): bind native inputs, identity references and M scores before fitting the direct-risk comparator. The [CLI](scripts/prepare_risk.py) prepares data and replays reports; it has no training command. The [generated source catalog](outputs/m2/risk_preparation/catalog/report.json) describes available metadata dependency groups and assigns no roles. Source metadata eligibility is not image/detail validity or independent-test certification.

The retained catalog contains 39,760 images / 319 identities in 303 known-metadata dependency groups, with 39,340 metadata-eligible images. Synthetic and metadata integration checks passed; full independent orchestration review remains incomplete because the review provider hit its usage limit. The [stage result](results/002_m3_pair_benchmark.md#fixed-m-identity-error-data-preparation) records this validation gap. No real pair selection, score pool or trained risk head is delivered by the catalog.

Generate a catalog without image decoding or a model (use `report` to inspect the retained catalog instead of overwriting it):

```sh
.venv/bin/python scripts/prepare_risk.py catalog --output outputs/m2/risk_preparation/catalog
.venv/bin/python scripts/prepare_risk.py report --run outputs/m2/risk_preparation/catalog
```

The bounded [nomination design](configs/risk_nomination.json), [actual nomination](outputs/m2/risk_preparation/nomination/report.json) and [raw-input-bound plan](outputs/m2/risk_preparation/plan/report.json) are now retained. Three sources each contribute 32 FIT and 16 TUNE components; one identity per component contributes two images from distinct known encounters. The original source catalog remains unchanged.

| Role | Represented identities / components | Unique images | SAME pairs | DIFFERENT pairs | Total pairs |
|---|---:|---:|---:|---:|---:|
| FIT | 96 | 192 | 96 | 2,976 | 3,072 |
| TUNE | 48 | 96 | 48 | 720 | 768 |

All within-source cross-pairs of the two image sets are retained. SAME weights are 31 in FIT and 15 in TUNE; DIFFERENT weights are 1. Each source/role has equal total reference-class weight, and each image has exactly equal weighted occurrence in SAME and DIFFERENT pairs. This is a bounded source/class-balanced development mixture, not deployment prevalence, new-individual testing or a sample-size guarantee. The 3,840 dependent edges use only 288 distinct images. The declared single user-local extraction ceiling is 600 seconds including loading, without a completion guarantee or automatic retry.

The owner completed the real [score extraction](outputs/m2/risk_preparation/scores/report.json): all 288 images and 3,840 pairs were scored, with a saved feature array of shape `(288, 2152)`. The recorded extraction interval is 67.532488 seconds, excluding work before its initial run timestamp. The [derived target report](outputs/m2/risk_preparation/targets/report.json) freezes the TUNE-only threshold at 0.22459454708274787. FIT contains 49 false DIFFERENT and 497 false SAME proposals; TUNE contains 21 and 116, respectively. Both proposal classes have correct and incorrect cases in every source. These are observed development counts, not independent trials or demonstrated learning capacity. No risk model is fitted; full independent acceptance remains incomplete. See the [stage result](results/002_m3_pair_benchmark.md#native-score-extraction-and-error-support).

The nomination and plan already exist; inspect them through `report`. The generating commands below document reproduction and must not overwrite the retained directories:

```sh
.venv/bin/python scripts/prepare_risk.py nominate --design configs/risk_nomination.json --output outputs/m2/risk_preparation/nomination
.venv/bin/python scripts/prepare_risk.py report --run outputs/m2/risk_preparation/nomination
.venv/bin/python scripts/prepare_risk.py report --run outputs/m2/risk_preparation/plan
```

A frozen selection JSON uses schema `pferi.risk_pair_selection.1` and exactly these other fields: `group_roles` maps catalog group IDs to `FIT` or `TUNE`; `pairs` contains objects with `pair_id`, `image_a`, `image_b` and a positive finite `weight`; `extraction_max_seconds` is an explicit integer from 1 through 600. The group assignment and pair population must be supplied under the admitted development protocol. There is no automatic random split, all-pairs expansion, default weight or default extraction budget. Both endpoints of each pair must have the same assigned role. The dependency closure includes unselected/ineligible provider rows. Known selected source-byte or decoded-native-crop duplicates cannot cross roles. Calibration and locked-test roles are outside this development interface.

Prepare an explicit selection without loading a model:

```sh
.venv/bin/python scripts/prepare_risk.py prepare --selection outputs/m2/risk_preparation/nomination/selection.json --output outputs/m2/risk_preparation/plan
```

This saves source/mask bindings and identity-derived SAME/DIFFERENT references. Scores, M proposals and error targets remain pending. It never converts identity references into anatomical E labels. The old full-frame legacy cache does not satisfy this native mask-crop condition, and preserved history is not an active training source.

The following extraction is **user-local only**, after the actual selection and extraction condition are admitted. It uses the pinned offline MiewID cache, unchanged native mask-box crop and processor, CPU/float32 inference, and batches of at most eight unique images. The declared process cap includes model loading; reaching it does not admit a partial cache or trigger a retry. The score and target directories now exist: use `report` to inspect them; the generating commands document reproduction and must not be rerun against retained outputs.

```sh
.venv/bin/python scripts/prepare_risk.py extract --plan outputs/m2/risk_preparation/plan --output outputs/m2/risk_preparation/scores
.venv/bin/python scripts/prepare_risk.py targets --scores outputs/m2/risk_preparation/scores --output outputs/m2/risk_preparation/targets
.venv/bin/python scripts/prepare_risk.py report --run outputs/m2/risk_preparation/targets
```

`targets` requires both identity-reference classes in TUNE and chooses the M proposal threshold with minimum weighted TUNE identity-classification error, breaking objective ties by the smallest threshold. FIT labels cannot select it. It then derives `proposal = 1[score >= threshold]` and `error_target = 1[proposal != identity_reference]`. This is a nominated M proposal rule, not the final acceptance-policy calibration. Reports retain role/proposal/error support and distinguish synthetic checks from photographic data. No risk model is fitted; `training_run_admitted` remains false, and no two-risk benefit or anatomical validity is established.

All output directories must be fresh. Metadata commands have a 60-second public process cap; extraction uses the explicit plan ceiling. Failed or timed-out stages cannot supply completed scores or targets. Private injected APIs support synthetic checks and are not a general process-containment interface. Run evidence and reports stay under `outputs/m2/risk_preparation`; only closed stage conclusions belong in the canonical result record.

### Risk-learning software

The [risk owner](src/pferi/risk.py) implements the [bounded software slice](prd/pferi.md#minimum-paired-training-specification): saved-feature/target binding, FIT-only weighted standardization and constant priors, proposal-conditioned logistic/shallow heads, weighted BCE with explicit weight-only L2, full-batch fitting with a cooperative deadline, and separate proposal-wise descriptive metrics. The [tests](tests/test_risk.py) use synthetic tensors and temporary synthetic caches. The real saved cache has been read through the adapter without model loading, forward passes or fitting; its global matrix is 3,840 by 4,315 and its score-only matrix is 3,840 by 1. The [software stage](results/002_m3_pair_benchmark.md#risk-learning-software-slice) passed its scoped independent review and 237 relevant tests; this does not close the earlier extraction-orchestration review gap. The library deadline checks operations before/after work; it is not a hard process-containment interface.

| Diagnostic | Input coordinates | Hidden units | Trainable parameters |
|---|---:|---:|---:|
| Score-only logistic | 1 | None | 4 |
| Global logistic | 4,315 | None | 8,632 |
| Global shallow ReLU | 4,315 | 16 | 69,090 |

Global inputs use unit-normalized MiewID mean/absolute difference, exact M cosine, and mean/absolute differences of the existing native Laplacian, contrast, clipping and two crop dimensions. The frozen M proposal routes one of two error logits; identity/source/group labels are not input features. These are global diagnostic controls, not the primary spatial-risk comparator or the proposed correspondence-ambiguity contribution. The separate bounded trial below owns the user-local execution condition; this software slice supplies no trained photographic checkpoint or calibration claim.

The adapter is read-only:

```python
from pferi.risk import load_risk_learning_data

data = load_risk_learning_data(
    "outputs/m2/risk_preparation/scores",
    "outputs/m2/risk_preparation/targets",
    feature_kind="global",
)
```

Numerical metrics preserve deterministic constant priors: a contradicted zero/one prior has infinite BCE. Risk curves accept whole equal-logit groups, and zero accepted support has undefined risk. They report weighted development quantities, without treating reused or weighted pair rows as independent calibration trials. A tested counterexample explicitly shows that lower BCE can lose every positive low-risk prefix; empirical advancement still requires the PRD's two-risk coverage comparisons.

### Bounded global-risk diagnostic

The owner-local [run](outputs/m2/risk_training/run/run.json) is now computationally COMPLETED and scientifically closed as **MIXED_OR_INCONCLUSIVE_GLOBAL_CONDITION** under the frozen development rule. Three trained diagnostic checkpoints and [saved predictions](outputs/m2/risk_training/run/predictions.npz) exist. The selected `global_shallow` improves five of six nominated TUNE risk/coverage points versus score-only, but worsens SAME at 25% coverage from 1.5355% to 5.3743%; its TUNE probability loss is also worse than both controls in both proposal classes. See the [full generated report](outputs/m2/risk_training/run/report.json) and [stage result](results/002_m3_pair_benchmark.md#first-real-global-risk-diagnostic). This does not establish spatial-mechanism or independently confirmed benefit.

The actual [source-bound plan](outputs/m2/risk_training/plan/plan.json) and [preparation report](outputs/m2/risk_training/plan/report.json) are retained. Scoped independent review and 252 relevant tests passed; see the [preparation result](results/002_m3_pair_benchmark.md#bounded-global-risk-diagnostic-preparation). Preparation verified the real sources and runtime controls without creating a head or starting a photographic fit. The plan already exists: use `report` to inspect it, and do not rerun its generating command against that directory.

The [frozen configuration](configs/risk_training.json) and [prospective protocol](prd/pferi.md#minimum-paired-training-specification) nominate one CPU/float64, single-thread diagnostic on the saved 288-image / 3,840-pair cache. It uses the unchanged pair list, weights and M threshold, with no backbone calls. This local condition requires macOS 15+ with the recorded Accelerate NumPy build. The CLI sets vendor thread caps before numerical imports, verifies Accelerate single-thread mode through its public set/get API on the calling thread, and records Torch intra-op count one; it does not claim a measured total OS thread count. Score-only and global logistic controls use L-BFGS for at most 200 iterations / 1,000 optimizer evaluations; the ReLU-16 global candidate uses 200 Adam updates. L2 is 0.001, the seed is 20261030, each fit has a 60-second cooperative ceiling, and the public command gives its worker a 240-second hard process ceiling including imports, validation, fitting, prediction and saving. Parent preflight and timeout-status bookkeeping are outside that timer. These are stopping limits, not a runtime forecast or inherited auxiliary-training budget.

The [orchestration](src/pferi/risk_training.py) and [thin CLI](scripts/train_risk.py) own metadata preparation, user-local fitting, saved safetensors/standardizers/predictions, and read-only report replay. Preparation never fits or constructs a head. Both logistic controls must meet the nominated final-gradient screen; otherwise the comparison is optimization-inconclusive. The two global candidates are selected by TUNE risk at three fixed coverages in each proposal class, with explicit independent random acceptance at a boundary score group. Selection and comparison retain every method's results. TUNE is exposed development, not calibration or independent testing.

Run these commands from the repository root. `prepare` requires a fresh output; once the plan exists, inspect it through `report` rather than rerunning its generation:

```sh
.venv/bin/python scripts/train_risk.py prepare --config configs/risk_training.json --output outputs/m2/risk_training/plan
.venv/bin/python scripts/train_risk.py report --run outputs/m2/risk_training/plan
```

The fitting command is **user-local only** and has already been executed for this frozen condition. The retained run directory must not be overwritten or automatically retried; use `report` to inspect it:

```sh
.venv/bin/python scripts/train_risk.py run --plan outputs/m2/risk_training/plan --output outputs/m2/risk_training/run
.venv/bin/python scripts/train_risk.py report --run outputs/m2/risk_training/run
```

Failed or timed-out outputs remain non-promotable and cannot restore a completed checkpoint; inspect the retained failure instead of automatically retrying. Metadata/report commands have 60-second process caps. Reports preserve infinite deterministic-prior BCE as an explicit metric state, and their replay loads no model. Computational completion, diagnostic comparative disposition and scientific validity are separate fields.

The active saved features are global. The retained DINO interface artifact covers one manually cropped pair and only coarse 4-by-4 costs; it is not an admitted spatial cache for this nomination. A later primary spatial comparison still needs a pinned local producer, automatic/native input binding, retained local descriptors, matched information/capacity and its own workload/acceptance freeze. This diagnostic cannot validate anatomy, complete E, the correspondence-ambiguity mechanism or two-risk generalization.

### Existing-label transfer into partial E

The [transfer preparation report](outputs/m2/evidence_transfer/report.json) binds the returned auxiliary run to its original 386 selected records (306 FIT / 80 development-validation) and the closed partial-E manifests. All 13 older field types remain auxiliary tasks; none is converted into a current E target. Phase 4 source-version conflicts and Phase 6 input masks remain intact. The six current component fields retain their original source states and resolution status.

The canonical [evidence model](src/pferi/evidence.py) now accepts an explicit `FrozenDinoEvidenceEncoder` and `dinov2_evidence_processor`. A caller can use the already initialized pinned DINO backbone directly, or first restore the returned delta with the existing strict loader, then wrap its backbone:

```python
# User-local integration; auxiliary_model is an initialized ImageFactorAuxiliaryEncoder.
load_auxiliary_checkpoint(auxiliary_model, checkpoint_directory, expected_model_spec)
encoder = FrozenDinoEvidenceEncoder(auxiliary_model.backbone)
evidence = RegionFactorizedEvidence(
    (dinov2_evidence_processor, encoder), 16, active_heads=PARTIAL_EVIDENCE_HEADS,
)
```

The two prospective DINO conditions share post-layernorm CLS features, 384 dimensions, native-region sampling before the 448-square transform, the same partial loss and 25,929 trainable E-head parameters. DINO heads use checkpoint schema 3 with feature-family/dimension and upstream-specification checks; the original MiewID schemas 1/2 remain supported. Future callers must bind the initialization condition and auxiliary tensor digest, where applicable, in the evidence checkpoint model specification; a backbone revision alone does not distinguish base and adapted weights. The historical 144,385-parameter MiewID heads are a separate reference, not a capacity-matched auxiliary-transfer control. Synthetic software checks establish this interface; the real returned delta has not been loaded into E or evaluated through it.

Current E CHECK overlaps auxiliary FIT by one provider image ID, nine identities and two known source-scoped encounters. Provider-image overlap does not establish pixel equality: packet JPEG bytes, provider-file bytes and decoded native-crop RGB hashes are different domains. The current allocation cannot certify transfer to new individuals. The prospective base-versus-auxiliary comparison would measure the checkpoint as a whole, without isolating label semantics from extra training or exposure.

Reproduce the metadata-only report on stdout without changing frozen artifacts:

```sh
.venv/bin/python scripts/inspect_resources.py --evidence-transfer outputs/m2/auxiliary_training/observed/run --evidence-run outputs/m2/evidence_partial/run --auxiliary-dataset local_data/learning/legacy_auxiliary.json
```

This stage authorizes no additional inference, optimization or annotation. A prospective evaluation condition and explicit resource budget remain required before real transfer evaluation.

### Auxiliary encoder preparation for ModelScope

The [first real auxiliary run](results/002_m3_pair_benchmark.md#first-real-image-factor-auxiliary-run) has returned: 20 epochs, a final trainable delta and a reproducible report, with **NO_IMPROVEMENT_UNDER_FIXED_RUN** under the frozen log-loss rule (1.515596 versus fitting prior 0.875733). The [preserved return and audit](outputs/m2/auxiliary_training/observed/audit.json) match the original schema-1 release. This confirms a completed recorded one-shot auxiliary run; it does not validate the newer resume/NAS coordination protocol or complete E. Do not repeat the closed run or start another output path to satisfy newer engineering gates. The operating commands below describe the software procedure; they are not a renewed authorization for optimization.

The [fixed auxiliary protocol](prd/pferi.md#bounded-auxiliary-encoder-training-preparation) still uses DINOv2-S at the pinned revision, 448 input, 20 epochs, batch size 4, AdamW learning rate 0.0001/weight decay 0.01 and seed 20261026. The identity-held-out allocation remains 306 fitting/80 development-validation images (99/25 identities), with unchanged targets, masks and unsupported classes. This is an auxiliary encoder; **full E training remains HOLD**.

The actual owner-reported `/mnt/workspace` mount is NFSv3 `nolock,local_lock=all,hard,proto=tcp`. Storage is accepted independently of remote locking. `flock` is only a local parent/worker guard. A persistent NAS owner claim and manual fencing policy protect cross-client admission; read the canonical [concurrency/crash design](prd/pferi.md#ownership-and-crash-recovery-on-nfsv3-nolock) and [NFS safety assessment](prd/pferi.md#nfsv3-safety-assessment-and-qualification). Real cross-client semantics and NAS restart persistence remain unverified until the following gates pass. Local tests never create a production qualification receipt.

The one approved logical job has at most **900 seconds per accepted session and 7,200 cumulative program seconds**. Unknown/unreported sessions consume their full reservations. The immutable authorization is anchored at the actual NAS mount root; another output path, renamed/copied job or nested `--persistent-root` cannot renew it. Do not delete authorization/owner/grant records or use an older bundle to bypass this limit. Other exports/programs and idle/storage charges are outside this program's enforcement. There is no guarantee 20 epochs fit the allowance. Exhaustion pauses the job; no automatic retry or extension is authorized.

Build locally without model loading:

```sh
.venv/bin/python scripts/train_auxiliary.py check
.venv/bin/python scripts/train_auxiliary.py package --output outputs/m2/auxiliary_training/coordination/upload.zip
```

On ModelScope, keep the previous bundle/run untouched. Extract this ZIP into a fresh persistent source folder such as `/mnt/workspace/pferi-auxiliary-source`, then use its **Terminal**, not Notebook cell state. Reuse the already checked Python 3.11 `.venv`/PyTorch 2.8.0+cu128/Transformers 4.57.1 environment; invoke its interpreter consistently. The commands below assume that environment is selected:

```sh
cd /mnt/workspace/pferi-auxiliary-source
export PFERI_NAS_ROOT=/mnt/workspace
export PFERI_AUX_RUN=/mnt/workspace/pferi-auxiliary/job
python -m pip install -e '.[auxiliary,test]'
python -m pip check
python scripts/train_auxiliary.py check --persistent-root "$PFERI_NAS_ROOT"
```

`check` loads no model. Before NAS qualification, its storage check may pass while `coordination_qualification.status` is `NOT_QUALIFIED`; that does not admit training. It checks every supplied image hash and the fixed allocation. The owner reports CUDA/matrix multiplication passed; this does not qualify DINOv2 memory use or resume. Optional environment-only confirmation (user-local):

```sh
python -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0)); x=torch.ones((2,2),device="cuda"); print((x@x).cpu())'
```

Before running any model, inspect `mount` and the actual DSW console's **scheduled stop**, workspace **idle/timeout policies**, administrator overrides and NAS retention. [Alibaba storage guidance](https://help.aliyun.com/zh/pai/read-and-write-dataset-data), [stop settings](https://help.aliyun.com/zh/pai/dsw-idle-and-timed-shutdown) and the [DSW FAQ](https://help.aliyun.com/zh/pai/faq-about-dsw) distinguish browser disconnection from instance stop. `nohup` survives a browser/terminal disconnect; it cannot prevent cloud shutdown. A `hard` NFS call can outlive a Python timer while blocked in the kernel. Do not switch mount options or remount under this procedure.

Verify a harmless NAS file survives an ordinary instance stop/start and retain platform evidence. Preserve the source, environment record and entire job on NAS, never `/tmp`. Save the checked environment once; the shell refuses to overwrite an existing record:

```sh
(set -C; python -m pip freeze --all > "$PFERI_NAS_ROOT/pferi-auxiliary-environment.txt")
```

If the environment is lost, restore the same Python/image/driver and saved packages; pip cannot restore the platform itself:

```sh
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu128 -r "$PFERI_NAS_ROOT/pferi-auxiliary-environment.txt"
python -m pip check
```

The CUDA 12.8 index is documented for [PyTorch 2.8.0](https://pytorch.org/get-started/previous-versions/). Package/runtime/source/profile mismatches remain visible failures; do not edit bindings to bypass them. The shipped CPU-only regression tests may be repeated without model downloads or GPU use:

```sh
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m pytest -q tests/test_auxiliary_execution.py tests/test_auxiliary_coordination.py tests/test_auxiliary_validation.py tests/test_auxiliary_state.py tests/test_auxiliary_training.py tests/test_evidence_model.py
```

**Required NAS qualification:** use two genuinely independent Linux/NFS clients, confirmed by the operator, mounting this same export with the same options and source. Two terminals or containers on one kernel are insufficient. The second client can be an existing CPU-only client with base package dependencies; no GPU is needed. If none is accessible, stop here: remote qualification is BLOCKED and this task does not authorize purchasing one. On the first client:

```sh
python scripts/train_auxiliary.py coordination-probe --persistent-root /mnt/workspace --probe-id pferi-owner-qualification --participant a --max-seconds 120
```

Start concurrently on the second independent client:

```sh
python scripts/train_auxiliary.py coordination-probe --persistent-root /mnt/workspace --probe-id pferi-owner-qualification --participant b --max-seconds 120
```

Use that shared probe ID only once; preserve failures/partial publications. The bounded five-round test verifies contention while the winner owns, normal release and reverse handover exclusion, distinct client/kernel boot identities, matching source/options and retained owner histories. It publishes a receipt only from complete matching evidence. Do not copy a receipt from local tests. Timeouts, stale claims, NFS errors or mismatches remain failures; do not automatically rerun to obtain PASS. Before training, additionally exercise scratch namespace interruption/client-stop recovery and confirm external fencing/quiescence procedures; local success cannot substitute for this platform check. Re-run:

```sh
python scripts/train_auxiliary.py check --persistent-root "$PFERI_NAS_ROOT"
```

Only after the qualification and restart checks succeed, launch the one authorized job into its **new** target directory:

```sh
nohup python -u scripts/train_auxiliary.py train --output "$PFERI_AUX_RUN" --persistent-root "$PFERI_NAS_ROOT" --max-seconds 900 >> "$PFERI_NAS_ROOT/pferi-auxiliary-launcher.log" 2>&1 < /dev/null &
```

The worker inherits the local lock fd and persistent owner token. Each attempt gets its own immutable grant, logs/progress and exit/result record. It ends 70 seconds before the grant deadline (10 seconds termination plus 60 seconds parent finalization), with a further 60 second margin before starting another epoch. Inspect saved state and progress without loading models:

```sh
python scripts/train_auxiliary.py status --run "$PFERI_AUX_RUN"
tail -n 40 "$PFERI_AUX_RUN"/attempts/attempt_*/stdout.log
```

`RUNNING` and an `ACTIVE` owner are saved records, not liveness proofs. Status separately reports whether ownership blocks admission. After a **clean epoch-boundary pause**, with no active claim, continue the same job/source/environment/NAS:

```sh
nohup python -u scripts/train_auxiliary.py resume --run "$PFERI_AUX_RUN" --persistent-root "$PFERI_NAS_ROOT" --max-seconds 900 >> "$PFERI_NAS_ROOT/pferi-auxiliary-launcher.log" 2>&1 < /dev/null &
```

If the remaining allowance is below 900 seconds, choose only an explicitly requested remainder above 70 seconds; a small remainder may not fit another epoch. A complete/exhausted/over-budget job cannot start another session. Source acquisition or training failure is retained, with no CPU/precision/model fallback or validation-based selection.

After an **instance shutdown, parent/worker crash, forced timeout or NFS error**, do not assume `resume` can take over. The persistent claim deliberately remains. First externally fence every prior writer, ensure it cannot resume and obtain proof that pending NAS I/O is quiescent. A browser disconnect, stale timestamp, absent local PID or unreachable host is insufficient. If the platform cannot establish those facts, leave the job BLOCKED and seek an adequate platform fencing mechanism; do not delete a claim or start another path.

Read the exact known owner from `status`. Create a separate `recovery-evidence.json` containing these fields; the default false flags below deliberately refuse recovery:

```json
{
  "expected_owner_token": "COPY_EXACT_KNOWN_OWNER_TOKEN",
  "job_root": "/mnt/workspace/pferi-auxiliary/job",
  "client_identity": {
    "client_id": "COPY_OWNER_CLIENT_HASH",
    "boot_id_sha256": "COPY_OWNER_BOOT_HASH",
    "hostname_sha256": "COPY_OWNER_HOST_HASH",
    "pid_namespace_sha256": "COPY_OWNER_NAMESPACE_HASH"
  },
  "operator": "IDENTIFY_THE_RESPONSIBLE_OPERATOR",
  "platform_fencing_reference": "RETAIN_THE_ACTUAL_PLATFORM_PROOF",
  "io_quiescence_reference": "RETAIN_THE_ACTUAL_NAS_QUIESCENCE_PROOF",
  "all_prior_writers_fenced": false,
  "pending_io_quiescent": false
}
```

Only after those facts are externally established, record true flags and run:

```sh
python scripts/train_auxiliary.py recover-ownership --run "$PFERI_AUX_RUN" --evidence /mnt/workspace/recovery-evidence.json --expected-token EXACT_KNOWN_OWNER_TOKEN
```

The command rejects an inherited local holder, wrong/unknown/partial owner or unbound evidence, preserves the attestation and archives the matching claim. It labels external claims as `OPERATOR_ATTESTATION_NOT_PLATFORM_VERIFIED`; it cannot independently authenticate console/provider actions. Then inspect status/budget/checkpoints and qualification again before the same resume command. Never remove `execution.lock`, owner history, pending fragments, grants or `.pferi-auxiliary-authorization`. Unknown ownership or lost authorization requires explicit forensic/platform and owner decisions, not guessed repair or an automatic new job.

Full resume state is in `$PFERI_AUX_RUN/checkpoints/epoch_0000/` through `epoch_0020/`, with `state.pt`/`manifest.json`. Each committed epoch binds trainable weights, AdamW, all RNG/shuffle states, history and exact source/data/config/model. Resume restores after the last committed epoch; only an uncommitted partial epoch may repeat. A post-rename failure does not erase a published epoch. The final portable safetensors delta is in the completing attempt's `checkpoint/`, distinct from optimizer/RNG resume state. No pretrained weights are bundled; the pinned HF snapshot must be accessible or cached.

Accept real execution only when 20 epochs are committed, status is `COMPLETED`, final validation/delta/curves/report/terminal records verify, and budget is compliant. Lower held-out loss than the fitting-only constant is descriptive only; negative results can be complete too. Verify and export under the same exclusive ownership:

```sh
python scripts/train_auxiliary.py report --run "$PFERI_AUX_RUN"
python scripts/train_auxiliary.py export-results --run "$PFERI_AUX_RUN" --output /mnt/workspace/pferi-auxiliary-results.zip
```

Export refuses an existing ZIP and preserves all attempts/checkpoints and coordination evidence. It is an offline point-in-time snapshot, including the exporter's current claim; it is not live ownership, a portable authorization or permission to restart elsewhere. Preserve the NAS root authorization separately and keep using the original job. The [generated engineering audit](outputs/m2/auxiliary_training/coordination/audit.html) separates local PASS from untested infrastructure and BLOCKED training readiness. No real GPU optimization is performed by the agent, and no formal E HOLD is removed.

### Bounded legacy-rating probe

The first user-local real run is [closed with NO_ADVANCE_UNDER_FIXED_PROBE](results/002_m3_pair_benchmark.md#first-real-legacy-rating-probe). Its six learned checkpoints, three constant controls and saved predictions exist, and its report regenerates without model loading. The structural head did not outperform the constant control under the frozen advance rule. This probe predicts legacy structural ratings on saved enhanced full frames. It produces neither current lateral-coat evidence states nor identity decisions, and it does not implement the primary learned identity-risk comparator. Complete E remains unaccepted.

Historical metadata command for the closed probe, subject to its frozen source/audit bindings; this is not the current auxiliary-data or full-E training-admission check:

```sh
.venv/bin/python scripts/legacy_probe.py check
```

Historical user-local execution command, retained for provenance. The completed output directory is protected from overwrite; this closed probe does not request another training run:

```sh
uv sync --extra test --extra matcher
.venv/bin/python scripts/legacy_probe.py train --config configs/legacy_probe.yaml --output outputs/m2/legacy_probe
```

The output directory must not exist. The command verifies the capacity audit and inputs, snapshots `plan.json`, extracts each reviewed image once into `features.npz`, and fits three evidence and three quality heads for 100 epochs, plus three constant controls. Quality scaling uses distinct fitting images only; a feature with zero fitting variance uses unit scale. It saves fold checkpoints, original validation targets and predictions, descriptive results, costs and the evolving execution/failure record in `run.json`. Encoder extraction is capped at two hours and head work at one additional hour; failures remain visible, with partial predictions retained and no automatic retry, replacement or resume. Original annotations and the exposure ledger are read-only. An incomplete run cannot advance. Do not change seeds, allocations or hyperparameters in response to these validation results.

Rebuild the report from saved predictions without model loading; this prints JSON and does not rewrite the run:

```sh
.venv/bin/python scripts/legacy_probe.py report --run outputs/m2/legacy_probe
```

For inference, use reviewed-image IDs from `plan.json` with a recorded fold's evidence head:

```sh
.venv/bin/python scripts/legacy_probe.py predict --run outputs/m2/legacy_probe --fold fold_1 --left '<left-image-id>' --right '<right-image-id>'
```

Inference reads the bound feature cache and checkpoint and prints the five fraction estimates and three viewpoint probabilities. It supports the cached reviewed images only; a new combination may contain fitting images and is not automatically a held-out prediction. New photographs, native-crop transfer, an ensemble, identity acceptance and a complete-E acceptance claim are outside this probe. The 92 retained validation pairs exclude 68 DIFFERENT pairs, and one fold lacks incompatible-viewpoint references. Near duplicates and dependence-aware inferential precision remain unqualified. R1/A and R6 remain incomplete; R2-R5 remain undelivered. With test-only dependencies, tensor tests skip explicitly; a runtime with the declared Torch version is needed to exercise them.

To validate an explicitly supplied private bundle, run `.venv/bin/python scripts/inspect_resources.py --learning-bundle /absolute/path/to/learning.json` using the [interchange contract](prd/pferi.md#private-learning-interchange-format). The importer checks provider ID/path bindings, draft roles, case/reference states and annotation structure without writing files. It reports structural checks only: source/crop pixels, blinding, assessor qualification and scientific reference validity remain unverified. Default resource inspection does not create or assign a learning bundle. The private bundle contains identity mappings and must not be delivered to assessors.

### Small independent qualification review

The local preparation is available at `local_data/learning/qualification/`, generated from commit `9f507b2`. Both packets contain six cases, with 12 native crops verified and no preparation failures. The nine assigned identities are DEVELOPMENT for qualification only. Both returned original exports are bound in `private/collected/collection.json`; each contains six COMPLETE judgments. Independent completion without pre-export discussion or private-reference access was confirmed by the user. All six evidence references remain UNADJUDICATED, with no automatic training targets. The bounded clarification is saved separately in `private/collected/clarification.json`. The reusable page template now explains the small-patch, frontal-view and anatomical-overlap distinctions more explicitly; frozen packets and exports remain unchanged, and the repaired instructions have not been independently qualified. The [six-pair exercise closed with REPAIR_REQUIRED](results/002_m3_pair_benchmark.md#first-six-pair-familiarization-exercise); instruction repair and supervision-source feasibility precede any further photograph review. No training/evaluation partition or scientific utility result has been established. The active exposure ledger records the selected images while the preparation retains its original selection snapshot.

```sh
.venv/bin/python scripts/prepare_review.py prepare
.venv/bin/python scripts/prepare_review.py inspect local_data/learning/qualification
.venv/bin/python scripts/prepare_review.py record-exposure local_data/learning/qualification
```

These commands document preparation of the completed exercise. Use `inspect` and `summarize` for read-only verification; preserve its packets and answers rather than reopening it to replace responses. Preparation uses the [frozen six-pair recipe](prd/pferi.md#first-qualification-exercise), source masks and exact native RGB crops, without model execution. It refuses to overwrite existing output. Inspection verifies source/crop parity and artifact bindings; explicit exposure registration preserves the preparation's selection snapshot. These checks do not qualify evidence references.

The separate assessor ZIPs and first-download exports belong to the closed exercise. Do not redistribute packets, request replacement answers or reopen the session. Keep original JSON unchanged and private mappings private; the retained delivery protocol is in the PRD.

Historical collection command (already completed; do not recollect or overwrite):

```sh
.venv/bin/python scripts/prepare_review.py collect local_data/learning/qualification \
  --answers /absolute/path/to/assessor_a_answers.json /absolute/path/to/assessor_b_answers.json
```

Generate a private descriptive summary from the saved collection and hash-verified original exports:

```sh
.venv/bin/python scripts/prepare_review.py summarize local_data/learning/qualification/private/collected
```

The read-only command replays the original answer mapping and reports completion, categorical agreement with explicit denominators, structural versus located detail UNKNOWN, assessor-derived channel states, timing and source/provider-class strata. Its JSON contains private case/reference information and verbatim reasons; do not include it in assessor handouts. Missing or incomplete answers do not enter agreement denominators. Agreement, including agreement on UNKNOWN, is not evidence accuracy or automatic adjudication. The command prints JSON to stdout and writes no files; capture it with shell redirection to a fresh file when a saved summary is needed. Do not overwrite a saved report. Original exports at the receipt's recorded paths are required for regeneration. Timing includes displayed/idle time rather than observed attention.

Collection validates packet bindings, maps the randomized display sides back to the canonical pair and retains independent judgments without automatic adjudication. Unstarted, incomplete, explicit UNKNOWN and technical-failure cases remain distinct. The original exports and preparation are unchanged. Qualification observations enter the canonical result record only when that defined stage closes; material preparation does not complete R1.

### Full-component measurability and cost check

This is the authorized, bounded follow-up to the repaired rubric, using the [PRD's fixed recipe](prd/pferi.md#selected-supervision-and-independent-evaluation-route). It checks whether all retained evidence components admit anatomically supported judgments within small review; it is not an identity task or a model evaluation. The independent ceiling is 45 minutes per assessor including instructions/export, followed only after both original exports are saved by at most 15 minutes of joint resolution. Stop earlier if needed; no replacement cases or automatic extension are allowed.

The [full-component check closed with INCONCLUSIVE](results/002_m3_pair_benchmark.md#full-component-measurability-and-cost-check). Its materials under `local_data/learning/measurability/` contain 12 selected/delivered pairs, 24 native crops and 18 qualification-only DEVELOPMENT identities, with no preparation failures. Both original exports are bound in `private/collected/collection.json`; each contains 12 COMPLETE judgments and independence before first export was confirmed. The raw summary retains one recognized case outside the 11-case primary blinded subset. Neither assessor supplies a common-extent NO among declared same-side, both-visible cases, so the necessary component-support condition is not met. The joint source records the user's choice of B for the three requested cases; anatomical reasons and joint duration remain unprovided. All 12 references remain UNADJUDICATED with no qualified training targets. No more assessor work is requested for this check, and training remains on HOLD. Source snapshots, original exports and recorded exposure are preserved.

The following commands document the completed preparation and registration. Use `inspect` for read-only verification; do not regenerate or redistribute the closed first exercise:

```sh
.venv/bin/python scripts/prepare_review.py prepare --protocol measurability
.venv/bin/python scripts/prepare_review.py inspect local_data/learning/measurability
.venv/bin/python scripts/prepare_review.py record-exposure local_data/learning/measurability
```

Read the saved original-answer summary without editing judgments or generating resolutions:

```sh
.venv/bin/python scripts/prepare_review.py summarize local_data/learning/measurability/private/collected
```

Preparation refuses to overwrite existing material. Deliver only the respective `local_data/learning/measurability/assessor_a.zip` or `assessor_b.zip`. Each assessor extracts their own archive and opens `index.html`; opening it starts the session timer. Do not start the other assessor's page, share answers before both first exports, reload to change answers, or deliver `private/`. Preserve the first downloaded JSON unchanged. Keep any later joint anatomical rationale and its duration separate from those exports. Source masks define the native crop only; no identity answer, model suggestion or enhancement is requested. Private PRD/exposure snapshots and producer hashes identify generation provenance; inspection does not require current producer hashes to match, but still checks the canonical native-crop pixels. A future crop-contract change needs an explicit compatibility decision. Inspection does not qualify the references or complete A/R1.

### Targeted recovery of existing evidence references

**Closed with INCONCLUSIVE; do not reopen or redistribute the assessor pages.** The [stage conclusion](results/002_m3_pair_benchmark.md#targeted-recovery-of-existing-evidence-references) records two reused development cases, four text-complete supplements, owner-attested independence and missing anatomical resolutions/joint duration. Clear patterns do not establish same-side anatomy, and a general flank label does not identify the shared torso portion. Zero qualified complete-case references or training targets were established; A/R1 remains incomplete. No additional clarification round, replacement cases or model run is requested.

Verify preserved material without starting a session:

```sh
.venv/bin/python scripts/prepare_review.py recovery-inspect local_data/learning/reference_recovery
```

The saved [collection](local_data/learning/reference_recovery/private/collected/collection.json) preserves both first exports, and the separate [human follow-up](local_data/learning/reference_recovery/private/collected/joint_review.json) preserves later statements. The generated raw summary retains its pre-follow-up PENDING status; the canonical result record owns the analytical stage closure. Preparation/collection commands remain available for traceability and refuse to overwrite saved material; they are not authorization to resume this closed exercise. No original answers, regions, protocol snapshots or generated summaries were rewritten.

### Relative-detail component trial

**Deferred; do not distribute or start the prepared exercise.** Its three-image blur/sham comparison would probe relative detail only; it does not resolve the complete supervision route or establish real-pair utility. Resumption requires a decision-relevant rationale and explicit user authorization under the [PRD](prd/pferi.md#relative-detail-component-trial). The retained protocol and original artifacts remain unchanged.

Local handouts were prepared from commit `e9b7399`, with three selected/delivered cases and no preparation failures; no assessor exports have been collected. Native-crop, blur/sham, source and archive checks passed at preparation. The synthetic HTTP browser flow and downloaded JSON were exercised; the extracted-file launch remains unverified. Preparation does not close the trial or complete R1. Inspect preserved material without starting a session:

```sh
.venv/bin/python scripts/prepare_review.py detail-inspect local_data/learning/detail_trial
```

Keep private mappings private and retain the recorded exposure. The original six-pair exercise stays closed. Deferral is a planning decision, not a human-trial outcome; it adds no stage result.

Real model loading, inference and training are user-local operations. Optional runtime dependencies are available through `uv sync --extra matcher`; installing them is not a model run. No complete-E training or identity experiment command exists until its specification is qualified. Do not use archived run scripts as current commands.

### Full-library processing coverage and saved features

The [processing report](outputs/m2/processing_coverage/report.json) is generated from the [per-image ledger](outputs/m2/processing_coverage/ledger.json) under the [resource-accounting contract](prd/pferi.md#full-library-processing-coverage-and-cache-reuse). All 39,760 provider photographs (319 identities) have a row; all source files are currently available. The configured historical measurement table covers all 39,760 images, with its original status preserved as reported and current validity explicitly not revalidated. This is no claim of new per-image inference or native-crop quality measurement.

The 300-image historical native-crop MiewID cache passes exact current-source checksum, mask rectangle, dimensions and RGB crop-pixel checks, and its pinned model/processor contract matches. Their saved verification remains historical; current loading requires a ledger bound to the current configuration. The separate 305-image probe cache has explicit provider crosswalks but uses LEGACY_ENHANCED_FULL_FRAME, so it remains historical computation and cannot supply native-input features. The other 39,460 images have no compatible **registered** MiewID feature; no record claims that no other historical computation ever occurred. Source masks are only decode-checked for native-cache candidates, with valid/invalid/absent/unchecked states separate; pose presence is not validated pose accuracy. This ledger indexes the two explicitly configured MiewID caches and source measurements, not every archived model family or the Qwen proposal outputs.

The current `configs/resources.yaml` registers only the native retrieval cache and historical measurement table, with `learning_bundles: []`; it names the owner package as the sole manual-annotation source. The six-/twelve-pair bundles and legacy probe cache are not configured as processing-ledger inputs. Their closed artifacts and original exposure records remain preserved. Explicitly named human-review folders can now supply source-component development targets through the separate command below; no formal E learning split has been assigned.

The saved processing ledger/report above bind the earlier configuration and remain unchanged. They are historical snapshots; the strict feature loader rejects the changed configuration. Generate a fresh ledger under the existing accounting protocol before current feature use, without overwriting this snapshot. The example below describes the loader interface, not a currently valid ledger invocation. Training remains HOLD.

Read the saved report without modifying files or loading a model:

```sh
.venv/bin/python scripts/inspect_resources.py --processing-report outputs/m2/processing_coverage
```

Generation requires a fresh output directory and refuses to overwrite existing artifacts. It verifies the registered native-cache candidates, not every uncached image's pixels, and never runs a model, edits exposure or writes evidence answers:

```sh
.venv/bin/python scripts/inspect_resources.py --processing-output outputs/m2/processing_coverage
```

A consumer can request verified global features in an explicit image order:

```python
from pathlib import Path
from pferi.data.processing import load_processing_features

features = load_processing_features(
    Path("outputs/m2/processing_coverage"),
    ["18025_lynx_148", "19846_lynx_148"],
)
```

The returned matrix is N x 2152, float64 and L2-normalized. The loader rechecks the saved ledger, cache provenance, provider metadata and requested current native inputs. Missing/incompatible/changed inputs raise errors; it neither loads a model nor silently computes replacement features. Global vectors do not supply E's spatial region path, evidence supervision or an identity acceptance decision. Keep the ledger private because it contains source/identity mappings. Generated artifacts remain excluded from Git; other machines need the bound local resources. This resource audit is engineering progress and adds no stage conclusion to the result record.

Inspect existing human E judgments against their current native pixels and original manual regions:

```sh
.venv/bin/python scripts/inspect_resources.py \
  --evidence-binding local_data/learning/qualification local_data/learning/measurability \
  --component-folder outputs/m2/producer_reference_check/components
```

This prints the private JSON [binding audit](outputs/m2/evidence_binding/audit.json) without models or source writes. It retains historical configuration drift and reports partial states, reference-conditional candidate support, unique image/identity/acquisition counts and exposure. Original manual regions are sampled directly from native pixels using floor/ceil exclusive bounds; the fixed-M 440 x 440 projection is separate. Candidate support does not admit training targets; complete E remains HOLD. See the [audit contract](prd/pferi.md#existing-human-region-binding-audit).

The executable source-to-region-to-target-to-loss check uses those same human records under the [source-development protocol](prd/pferi.md#source-judgment-component-development):

```sh
.venv/bin/python scripts/inspect_resources.py \
  --evidence-development local_data/learning/qualification local_data/learning/measurability \
  --component-folder outputs/m2/producer_reference_check/components
```

The [saved check](outputs/m2/evidence_development/check.json) binds actual native body/region pixels and partial source targets to per-component CE and gradients from synthetic logits. It loads no encoder and performs no optimizer step. `load_evidence_development` returns reusable PIL RGB inputs, source metadata, original normalized regions and six target fields; `make_evidence_targets` encodes YES/NO/UNKNOWN as 0/1/2 and excluded fields as masked -100; `evidence_component_loss` returns six component means, denominators and their equal mean. The whole-batch consumer raises if any required component has zero observations. Single-assessor development targets remain separate from independently qualified references.

`RegionFactorizedEvidence(models, hidden_dimension=...)` now implements the assisted-region forward condition in the [algorithm contract](prd/pferi.md#algorithm-contract-and-evidence-required-for-its-claims). Supply the existing `(processor, MiewID model)` tuple and source-development `data["samples"]`; construction does not load weights. The frozen encoder embeds whole native crops and exact native reference patches using the supplied processor. `miewid_processor()` exposes the exact existing resize/normalization without loading weights. Visibility consumes only same-image context; detail consumes same-image context, patch features and normalized coordinates; same-side uses symmetric whole-image features; extent uses symmetric context/patch/coordinate features when both regions exist. No source labels, identities or assessor metadata enter the forward path. This is a trainable evidence predictor on supplied regions, not automatic complete E or a trained checkpoint.

The forward returns `{"logits": ..., "available": ...}` with shapes N x 6 x 3 and N x 6. Missing-region detail/extent slots are unavailable NaNs, not UNKNOWN predictions. Pass the entire structured result to `evidence_component_loss`, which rejects observed targets without computed inputs. An output consumer must check availability before softmax/argmax. For accumulation over a logical batch, use `normalization_counts=targets["mask"].sum(dim=0)` on every chunk, sum/backpropagate the chunk totals and update parameters once after all chunks. Counts describe admitted target observations, not computed availability; chunk loss terms are contributions to the full objective. The default whole-batch call is unchanged. CPU tests with synthetic encoders cover native pixels, partner/batch independence, exchange symmetry, frozen state, head gradients and full/chunk equivalence. A synthetic checkerboard also exercises the actual processor and shows the loss from global resizing before local inspection; it does not establish readability of wildlife markings. The real checkpoint runtime, preservation of diagnostic detail on actual photographs, automatic localization, independent evaluation and E experiment budget remain unverified or unselected.

### Grouped source-state capacity

The [grouping-feasibility contract](prd/pferi.md#first-assisted-region-e-condition) checks the frozen binding audit and source-development check against their bound provider metadata, with no image decoding, model, optimization fit or role assignment:

```sh
python scripts/inspect_resources.py --config configs/resources.yaml \
  --evidence-group-capacity outputs/m2/evidence_binding/audit.json \
  --evidence-development-check outputs/m2/evidence_development/check.json
```

This prints JSON only. It verifies source-target/region/image bindings and saved counts, rejects metadata/config drift, and builds known dependency closure using the complete provider table. Shared identities, source-scoped encounters, both endpoints of each retained case, repeated assessors and known byte-identical source images stay together. Unannotated provider rows can create bridges; unknown encounters are never merged as one event. The ledger separates unknown acquisition at observed endpoints, in their metadata dependency closure and across the whole provider table. Known-feasible support with relevant unknown acquisition is inconclusive about independence; unrelated unknown rows do not automatically block the known-constraint check. Near duplicates and unrecorded dependencies remain outside this metadata evidence.

The report counts observed positions and supporting groups for all six slots and four actual shared heads, pooling the A/B slots only where weights are shared. It performs exact two-color support checks for all seven visibility/detail/side head subsets and the unchanged full six-slot condition. Two groups per state are necessary but not sufficient jointly. Missing/single-group states and genuine joint conflicts are distinguished from known-feasible support and missing-acquisition uncertainty. Group membership/state incidence is reported without a role partition; the [saved report](outputs/m2/evidence_group_capacity/report.json) and [stage result](results/002_m3_pair_benchmark.md#existing-source-grouping-capacity) remain development capacity evidence, not independent semantic references, a split manifest or training admission. The CLI preserves source judgments and earlier artifacts; reproduction must preserve the saved report.

### Injected evidence-head fitting and saved reports

The [training software contract](prd/pferi.md#first-assisted-region-e-condition) is implemented through `pferi.evidence_training.run_evidence_training(models, data, output_dir, *, model_spec, config)`. It accepts an explicitly supplied `(processor, encoder)` and performs no pretrained-model loading. The current source loader returns `training_run_admitted=False`; the run entry rejects that input before encoder execution, fitting or output creation. Admission must come from a separately specified and authorized data/role condition; the API does not establish reference validity. This software is a source-agreement fitting path, not an admitted photographic E experiment.

Supply all configuration fields explicitly: `hidden_dimension`, `seed`, `steps`, `chunk_size`, `learning_rate`, `weight_decay` and `max_seconds`. The PRD nominates width 16, seed 0, 100 full-batch updates, chunks up to eight, learning rate 0.001, weight decay 0.01 and 600 seconds; these are conditional resource choices. Synthetic tests use small explicit configurations. The four evidence heads are float32 and placed on the encoder's device; non-float32 encoders are rejected at construction. The encoder stays frozen/evaluation-only. Each update accumulates the existing six-component objective across all chunks before one AdamW step; the seed controls local head initialization without changing caller CPU RNG state. Step history records pre-update losses; saved fitting metrics use terminal predictions.

`fit_region_evidence` and `save_region_evidence_checkpoint` / `load_region_evidence_checkpoint` live in the existing evidence module. Checkpoints contain only visibility/detail/side/extent head tensors plus version, width, classes and the caller's upstream model binding. Restoration validates all tensors before copying any, and checkpoint/run paths must be fresh. Encoder weights and optimizer/resume state are not serialized. Reconstruct the declared upstream encoder and matching-width `RegionFactorizedEvidence`, then pass it with the expected model specification to the checkpoint loader.

A successful injected run saves `run.json`, `checkpoint.pt` and `report.json`. The run binds exact input pixels/regions/targets, source and configuration provenance, Git/current implementation, terminal logits/availability and checkpoint digest. Uncomputed logits are stored as null, while applicable UNKNOWN remains a supervised class. Report regeneration uses that exact saved record without model execution: per-component fitting CE, state support/confusion, excluded and unavailable counts, and macro fitting CE. It creates no held-out, anatomical-validity or fixed-M benefit claim; absent states are explicit. Failure/timeout is recorded and reraised, and a failed output directory is not reused. Cooperative deadline checks cannot interrupt a blocked encoder call and exclude caller-side loading; a future real experiment still requires its separately admitted runtime and whole-process cap.

The default full-mode CLI workflow provides source checking and report regeneration:

```sh
python scripts/train_evidence.py check --config configs/resources.yaml \
  --review-folder local_data/learning/qualification \
  --review-folder local_data/learning/measurability \
  --component-folder outputs/m2/producer_reference_check/components
python scripts/train_evidence.py report --run /absolute/path/to/saved-run
```

The check reads bound sources and prints counts/HOLD; it creates no roles or training outputs. The report command prints regenerated JSON without replacing saved artifacts. The default real-source loader remains unadmitted. The separately scoped partial workflow below supplies resource-gated user-local commands; it does not admit a full-mode fit. CPU synthetic tests cover the fitting/checkpoint/report chain; actual encoder runtime, marking readability and scientific generalization require their own evidence.

### Partial source-agreement workflow

The first partial condition is **closed with NO_ADVANTAGE_UNDER_FIXED_PARTIAL_CONDITION**: the real interface probe passed and the 100-update internal fit produced a [trained heads-only checkpoint](outputs/m2/evidence_partial/run/checkpoint.pt), but all three CHECK CEs were worse than their FIT-only priors. The [saved report](outputs/m2/evidence_partial/run/report.json) and [stage result](results/002_m3_pair_benchmark.md#first-partial-source-agreement-fit) retain the complete outcome. The one probe/fit authorization is consumed; preserve the saved artifacts and do not rerun these commands.

The saved [post hoc diagnosis](outputs/m2/evidence_partial/diagnosis.json) identifies same-input assessor disagreements, CHECK state collapse/high-confidence errors, sparse negative-state support and cohort-composition mismatch. Its empirical FIT bounds are conditional input/label constraints, not semantic truth or population Bayes error; nonzero score AUCs do not overturn the failed original criterion. Read-only reproduction loads no encoder or checkpoint tensors and preserves all training artifacts:

```sh
.venv/bin/python scripts/train_evidence.py diagnose --run outputs/m2/evidence_partial/run
```


The [partial condition](prd/pferi.md#first-assisted-region-e-condition) fits shared visibility, detail and same-side heads only. All six original source targets and masks remain recorded; common extent has no head weights, predictions or loss and reports `NOT_TRAINED`. The equal mean of the three pooled task CEs differs explicitly from the default six-slot loss. Width 16 gives **144,385 trainable parameters**; partial checkpoint schema 2 records active heads and objective, while default full-mode schema 1 stays supported. Frozen features are encoded once per role in chunks of at most eight observations and retained only in memory. CHECK labels never update parameters or select a checkpoint.

One metadata-only preparation has frozen [plan.json](outputs/m2/evidence_partial/plan.json) and its initial [readiness.json](outputs/m2/evidence_partial/readiness.json). The fixed rule takes the lexicographically first CHECK combination of ten of the 21 known dependency groups that supports all nine pooled head/state combinations in each role; the other eleven groups are FIT. Alternate assessor observations stay together, and all source cases remain. These are exposed development roles with unadjudicated judgments, not independent semantic references or a protected test. Preparation refuses an existing output directory; do not regenerate the saved plan. Its original command is:

```sh
.venv/bin/python scripts/train_evidence.py prepare --config configs/resources.yaml \
  --audit outputs/m2/evidence_binding/audit.json \
  --development-check outputs/m2/evidence_development/check.json \
  --capacity outputs/m2/evidence_group_capacity/report.json \
  --output outputs/m2/evidence_partial
```

Readiness reads metadata without loading weights. The ordinary launch path requires an applicable exact-checkpoint use basis. The owner has separately authorized the agent to execute **one internal 120-second probe and, if it passes, one 600-second / 100-update partial fit** while the owner contacts the rights holder. The canonical source record binds this instruction to the immutable plan/configuration, exact model, two execution-code amendments and canonical output path; all other source/scientific implementation bindings remain unchanged. Rights status stays UNRESOLVED. This one execution exception does not cover demonstration, distribution, retries or full E. The canonical [source record](sources/pferi_strategy_research.json) keeps licensor evidence and owner execution authorization separate; the owner instruction supplies no licensor permission. The ordinary rights-qualified path still requires the pinned revision, all four declared use scopes and bound supporting documents. The [official provider statement](https://www.wildme.org/miewid.html) restricts model licensing to its hosted applications; the inspected pinned card/API supplies no affirmative basis for the proposed local uses. No author contact or replacement backbone was introduced.

```sh
.venv/bin/python scripts/train_evidence.py readiness --plan outputs/m2/evidence_partial
# This fixed internal execution requires either the bound owner exception or applicable rights evidence:
.venv/bin/python scripts/train_evidence.py probe --plan outputs/m2/evidence_partial
.venv/bin/python scripts/train_evidence.py train --plan outputs/m2/evidence_partial \
  --output outputs/m2/evidence_partial/run
.venv/bin/python scripts/train_evidence.py report --run outputs/m2/evidence_partial/run
```

Preparation, probe and fitting have hard child-process caps of 60, 120 and 600 seconds respectively. The probe uses the first canonical FIT observation with an original region; it checks actual 440-square preprocessing, float32 CPU embeddings and legacy/tensor interface parity, with zero optimizer steps. It does not assess marking readability. The plan and runtime receipt bind implementation hashes, including the actual matcher/source-loading code, and dependency versions; changes invalidate eligibility. A qualified receipt is required before the one fixed seed-0, 100-update, head-only AdamW fit (learning rate 0.001, weight decay 0.01). There is no parameter sweep, retry or intermediate checkpoint selection. Timeout/failure records remain visible; a saved but incomplete checkpoint is marked ineligible and its report has no accepted checkpoint.

Reports evaluate saved float32 logits in float64. Each head must have strictly lower CHECK CE than its own FIT-only class-frequency prior for the descriptive screen to pass; equality or worse in any head yields `NO_ADVANTAGE_UNDER_FIXED_PARTIAL_CONDITION`. Incomplete runs cannot pass. Even a pass would establish only source agreement under this condition, not independent anatomy, full E, identity benefit or a demonstrated algorithmic contribution. See the [preparation result](results/002_m3_pair_benchmark.md#partial-source-agreement-preparation-and-software) and the subsequent [completed negative fit](results/002_m3_pair_benchmark.md#first-partial-source-agreement-fit).

### Partial-correspondence evidence bounds

The support-interval numerical core is `pferi.correspondence.partial_transport_evidence`. It consumes explicit cost/support matrices and capacity vectors, solves three sparse HiGHS linear programs, and returns a baseline plan/support, minimum cost, lower/upper support and endpoint plans. It does not load an encoder, fit a model, infer anatomical labels or replace M. Install the optional numerical/test dependencies in the intended environment:

```sh
uv sync --extra test --extra correspondence
.venv/bin/python -m pytest tests/test_correspondence.py -q
```

The install command describes a numerical-only environment; it does not select a real-model runtime. A small exact example has two equally cheap alignments but different support for the queried region pair:

```python
from pferi.correspondence import partial_transport_evidence

result = partial_transport_evidence(
    costs=[[0.0, 0.0], [0.0, 0.0]],
    support=[[1.0, 0.0], [0.0, 0.0]],
    row_capacity=[0.5, 0.5], col_capacity=[0.5, 0.5],
    rejection_cost=1.0, ambiguity_budget=0.0,
)
assert result["lower"] == 0.0
assert result["upper"] == 0.5
```

Capacities keep their supplied units; zero and unequal totals are legal. Costs must be finite/nonnegative, support must be in [0,1], rejection cost positive and ambiguity budget nonnegative. Inputs are never normalized or clipped automatically, and solver failures raise errors with their stage. Returned bounds use numerical solver tolerances. A positive ambiguity budget is rejected if it disappears or if its represented increment differs by more than the explicitly set HiGHS primal feasibility tolerance (1e-7) at the float64 optimal-cost scale. They are conditional optimization bounds, not confidence intervals, probabilities, semantic UNKNOWN/NO states or an identity decision. Query-independent geometry costs and the actual-region/native-to-token mapping must be qualified before applying the kernel to photographs. Existing region-level labels do not provide dense correspondence or per-token readability truth; no photograph experiment or training run is supplied by this numerical example.

The [screened variant and proof](prd/innovation.md#911-screened-solver-with-a-support-error-budget) add `screened_partial_transport_evidence` in the same module. Its mask uses only costs, capacities, rejection/ambiguity controls and a caller-declared support-error budget. It removes forced-zero edges and sufficiently expensive positive-reduced-cost edges, while retaining negative-cost competitors and zero-cost ties. All three LPs use retained variables; if none remain, the result is analytic.

```python
from pferi.correspondence import (
    screened_partial_transport_evidence,
    verify_screened_partial_transport_evidence,
)

problem = dict(
    costs=[[0.0, 4.0], [4.0, 0.0]],
    support=[[0.0, 1.0], [0.0, 0.0]],
    row_capacity=[0.5, 0.5], col_capacity=[0.5, 0.5],
    rejection_cost=1.0, ambiguity_budget=0.2, screening_error_budget=0.1,
)
screened = screened_partial_transport_evidence(**problem)
assert screened["retained_edges"] == 2
assert screened["total_edges"] == 4
assert screened["screening_error_bound"] <= 0.1
assert verify_screened_partial_transport_evidence(screened, **problem)
```

Its `lower`/`upper` form a certified outer enclosure for the mathematical interval of the validated float64 coefficient problem. `exact_certificate` retains rational strings; scalar bounds are rounded outward. The implementation constructs a feasible rational cost candidate and evaluates box-corrected Lagrangian bounds from solver multipliers, so floating-point budget cancellation can widen the enclosure without making it falsely narrow. Invalid candidates or unsuccessful solves still raise errors. No original-set endpoint plans are returned.

The [versioned witness and solver-free verifier](prd/innovation.md#913-solver-free-verification-of-the-certificate) expose the rational primal plan and multipliers. Verification checks exact feasibility and reconstructs the claims from the supplied original problem without running an LP. Invalid witnesses raise errors. The witness is JSON-compatible; convert the result's `retained_mask` array with `.tolist()` when serializing the complete result. Verification shares the producer's mathematical formulas and does not authenticate input provenance or solver history.

`screening_error_bound` accounts only for screening, not additional certificate looseness; `cost_optimality_gap` is a numerical optimization diagnostic, not correspondence confidence. Retained-edge/LP-call counts describe actual computation; they do not prove a runtime speedup. No reduction is guaranteed when costs do not satisfy the screen. These certificates concern supplied arrays, not anatomical validity, uncertainty calibration or learned identity utility. The full solver remains the reference implementation and keeps its existing numerical API.

**Selected extension: regional evidence crossing costs.** Instead of choosing an ambiguity budget first, `partial_transport_query_gaps` bounds the additional matching cost required to put a declared region query's support below or above a threshold. Its [definition, proof and prior-art boundary](prd/innovation.md#919-selected-instantiation-regional-evidence-crossing-cost) separate query-specific evidence stability from whole-assignment ambiguity. This is the selected candidate mechanism for a later matched spatial-risk comparison, not an established photographic benefit.

```python
from pferi.correspondence import (
    partial_transport_query_gaps, verify_partial_transport_query_gaps,
)

problem = dict(
    costs=[[3.0]], support=[[1.0]],
    row_capacity=[1.0], col_capacity=[1.0],
    rejection_cost=1.0, threshold=0.5,
)
crossings = partial_transport_query_gaps(**problem)
assert crossings["up"]["gap"]["lower_exact"] == "1/2"
assert crossings["up"]["gap"]["upper_exact"] == "1/2"
assert verify_partial_transport_query_gaps(crossings, **problem)
```

The producer solves the base cost, maximum query support and each certified-feasible crossing event, retaining all original edges. Positive-reduced-cost edges can be needed by an upward event even when absent from the unconstrained optimum. Results contain exact rational primal/dual witnesses and outward gap bounds; the verifier needs no solver. `FINITE`, `INFEASIBLE` and `UNKNOWN_FEASIBILITY` distinguish a bounded gap, a certified impossible event and unresolved event feasibility. These states are not anatomical labels or calibrated confidence. The [closed software stage](results/002_m3_pair_benchmark.md#regional-evidence-crossing-cost-selection-and-kernel) passed independent review; costs and queries still require photographic qualification under the [selected local strategy](prd/pferi.md). No population spatial cache or new real-model run is supplied by this extension.

**Bounded raw spatial interface check.** `scripts/check_spatial_input.py` owns the six-crop native-input qualification specified in the [selected local protocol](prd/pferi.md). Model-free preparation selects the minimum/maximum crop aspect ratio per source, with exact ratios and image-ID ties, from the completed native-score crop metadata. It binds the crop/source boxes, decoded RGB, pinned local DINO files, processor footprints and code. It does not select images using prediction scores, error targets or identity labels.

The [software/preparation stage](results/002_m3_pair_benchmark.md#bounded-raw-spatial-interface-preparation) passed 146 relevant tests and independent review. The owner-local [extraction](outputs/m2/spatial_interface/run/run.json) is now COMPLETED: one pinned model load, three batches of two and a finite `(6,1024,384)` float32 [raw cache](outputs/m2/spatial_interface/run/patch_features.npz), totaling 9 MiB. Model-free report replay and separate saved-array/coordinate checks passed; see the [interface result](results/002_m3_pair_benchmark.md#first-real-bounded-raw-spatial-interface). The retained [prepared plan](outputs/m2/spatial_interface/plan/plan.json) and extraction output already exist. The following commands document the reproducible workflow; do not rerun preparation or extraction over these directories. Use the report command to inspect the completed run.

```sh
.venv/bin/python scripts/check_spatial_input.py prepare \
  --scores outputs/m2/risk_preparation/scores \
  --output outputs/m2/spatial_interface/plan
```

Preparation is a one-time command for a fresh directory. When the bound plan already exists, inspect it with `report --run outputs/m2/spatial_interface/plan`; do not prepare over it. Real extraction is user-local only:

```sh
.venv/bin/python scripts/check_spatial_input.py extract \
  --plan outputs/m2/spatial_interface/plan \
  --output outputs/m2/spatial_interface/run
.venv/bin/python scripts/check_spatial_input.py report \
  --run outputs/m2/spatial_interface/run
```

Extraction has one local-only model load, batches of two, at most six crops and a hard 120-second worker ceiling including validation/loading/persistence. It saves image IDs and `(N,1024,384)` float32 patch tokens after the backbone's final layer normalization, without CLS, pooling or additional feature normalization. Input pixels retain the existing ImageNet normalization. Synthetic producers are identified separately. Failed or timed-out work cannot leave an accepted token cache; existing output folders are refused. Report replay verifies the exact saved plan, features and coordinate bindings without loading a model. Six raw grids occupy 9 MiB before archive overhead; this is not a population-scale transport or training budget. The check can establish input/cache readiness only. Resizing full native crops to 448 square can lose marking detail, and contextual tokens are not local receptive fields; anatomy, readability and identity utility remain unevaluated.

**Elected single-pair numeric profile.** The [matched local-risk protocol](prd/pferi.md) specifies one model-free profile on the existing FIT pair `fit_snpa_0016_0021`. It averages raw token blocks to an 8-by-8 processor grid, retains the complete 64-by-64 cost matrix, and checks sixteen quadrant-pair queries plus one global-mass query. Reversed certificates are transposed and verified without additional optimization. The documented command has a hard 60-second child-worker watchdog and at most 68 LP calls; it does not load an encoder, fit a risk head or evaluate identity utility.

The elected [profile](outputs/m2/correspondence_profile/report.json) is now COMPLETED with **COMPUTATION_REPAIR_REQUIRED**: all 17 queries/68 LPs and 34 gap features passed their numerical checks, but pair-body time was 8.7032 seconds versus the fixed 0.46875-second screen. Standalone and read-back verification accounted for 74.31% of that time. See the [closed stage result](results/002_m3_pair_benchmark.md#single-pair-regional-crossing-cost-profile). The following production command is retained for reproducibility; its output already exists and must not be overwritten. Use report replay to inspect it. Population extraction and risk training remain unadmitted.

```sh
.venv/bin/python scripts/inspect_resources.py \
  --correspondence-profile outputs/m2/spatial_interface/run \
  --profile-targets outputs/m2/risk_preparation/targets \
  --profile-output outputs/m2/correspondence_profile
.venv/bin/python scripts/inspect_resources.py \
  --correspondence-profile-report outputs/m2/correspondence_profile
```

The producing command requires a fresh output directory; use report replay after a run exists. Pair-body timing includes construction, kernel calls, exact verification, lossless witness persistence and read-back. Imports/source setup and the measured parent receipt are reported separately. Correct numerical output that exceeds the fixed 0.46875-second pair-body planning screen requires a computational repair before any population proposal. The profile retains complete witnesses and never changes the price, grid, thresholds or tolerance to obtain a favorable outcome. A pass on this one correct-negative pair cannot establish M-error discrimination, anatomy or population runtime.

**Fixed-query batch software.** The [batch collection module](src/pferi/correspondence_batch.py) shares one base solve across the same seventeen queries and replaces maximum-support solves with capacity-cut proofs and feasible witnesses. It uses 35 LP calls instead of 68, keeps all 4,096 cost edges, stores nonzero primal entries and evaluates dual residuals with exact integers. The [derivation](prd/innovation.md#920-exact-fixed-query-batch-certification) and [software protocol](prd/pferi.md) specify its fixed scope. For a supplied finite nonnegative 64-by-64 cost array:

```python
from pferi.correspondence_batch import (
    fixed_query_batch_gaps, verify_fixed_query_batch_gaps,
)

batch = fixed_query_batch_gaps(costs)
assert verify_fixed_query_batch_gaps(batch, costs)
```

The verifier makes no solver calls. `reference_query_results(batch, costs)` materializes the original dense certificate schema for slow independent reference checks. The [closed software stage](results/002_m3_pair_benchmark.md#fixed-query-batch-certificate-software-repair) passed 255 relevant tests and independent review. The existing profile CLI and frozen run continue to use the unchanged reference implementation. The separately elected [batch profile](outputs/m2/correspondence_batch_profile/report.json) completed once with **COMPUTATION_REPAIR_REQUIRED**: pair-body time was 0.985165 seconds against the unchanged 0.46875-second screen. All 35 observed LP calls, 17 queries and 34 features passed full exact verification and lossless read-back. The kernel/certificate phase alone took 0.664443 seconds, already above the screen. The [closed runtime result](results/002_m3_pair_benchmark.md#single-pair-batch-runtime-qualification) records the phase times and limits. The historical/current observations are descriptive; they do not establish a controlled speedup, population throughput or identity benefit. Population work and fitting remain unadmitted.

The dedicated [batch profiler](src/pferi/correspondence_batch_profile.py) and [CLI](scripts/profile_correspondence_batch.py) preserve every historical implementation binding. The producing command below is retained for reproducibility; its default output already exists and must not be overwritten or retried. The declared host/processor must match the current workstation and the fixed software tuple in the PRD. Use report replay for the completed run:

```sh
.venv/bin/python scripts/profile_correspondence_batch.py \
  --spatial-run outputs/m2/spatial_interface/run \
  --targets outputs/m2/risk_preparation/targets \
  --declared-hostname "$(.venv/bin/python -c 'import socket; print(socket.gethostname())')" \
  --declared-processor "$(.venv/bin/python -c 'import platform; print(platform.processor())')"
.venv/bin/python scripts/profile_correspondence_batch.py \
  --report outputs/m2/correspondence_batch_profile
```

Pair-body timing includes construction, all solving/certificate work, exact checks in both orientations, hashes, writes and full read-back. Imports, source validation and initial receipt setup are separately measured. Child wall and the parent timing endpoint are separate: the latter stops after the first completed parent receipt/report publication and excludes the final timing-receipt persistence, stdout and process exit.

**Matched spatial-risk scientific comparison.** The owner directed the project to defer engineering optimization and continue testing whether regional crossing-cost features improve fixed-M error ranking. The original timing failures remain recorded. The [frozen comparison protocol](prd/pferi.md) retains the same 288 images, 3,840 dependent FIT/TUNE pairs, M threshold, weights and exposed-development interpretation. All arms receive the same raw tokens/positions, complete costs and 46 shared scalar features; the candidate adds 32 regional gap features. The controls include direct prediction, a wider predictor and global-mass gaps. This controls input access and declared capacity/selection opportunity, with the additional optimization cost reported separately.

The [mathematical/model core](src/pferi/spatial_risk.py) and [tests](tests/test_spatial_risk.py) implement the four arms:

| Arm | Hidden width | Parameters |
|---|---:|---:|
| Direct | 16 | 73,538 |
| Wider direct | 32 | 149,122 |
| Global-mass gaps | 16 | 73,570 |
| Regional crossing gaps | 16 | 74,050 |

The three width-16 arms share their initial common weights and logits, with zero added-feature weights. FIT-only moments use endpoint incidence weights over the raw 384 channels; fixed token x/y centers are appended unchanged. Endpoint reversal, proposal routing and shared-image gradient accumulation are tested. These are software properties, not evidence of identification benefit.

The [full-cohort preparation owner](src/pferi/spatial_risk_preparation.py) has produced a [bound plan](outputs/m2/spatial_risk/plan/plan.json) and [model-free report](outputs/m2/spatial_risk/plan/report.json) for all 288 endpoints: 192 FIT and 96 TUNE images, 3,072 FIT and 768 TUNE pairs. All 885 input bindings, native/processor footprints and 13 implementation files are bound. The [closed preparation result](results/002_m3_pair_benchmark.md#matched-spatial-risk-software-and-full-cohort-plan) records acceptance and limits. The owner has now completed and qualified the [full raw cache](outputs/m2/spatial_risk/cache/report.json): 288 finite float32 grids, one model load, 144 batches of two and 432 MiB of raw tokens. All six earlier cached image grids match exactly. The subsequent fixed spatial-risk comparison is now closed with MIXED_OR_NO_DESCRIPTIVE_LEAD.

The following producing command is retained for reproducibility; the accepted cache already exists and must not be overwritten or retried. Use `report` to inspect it. From the repository root, the extraction was run once locally. It loads the pinned DINOv2-S/14 once on CPU float32, uses batches of two and retains finite raw `(288,1024,384)` tokens without extra pooling or feature normalization. The child watchdog is 600 seconds, cooperative RSS limit 4 GiB and total output limit 8 GiB; raw tokens alone occupy 432 MiB. Existing outputs are refused, and failure does not authorize an automatic retry.

```sh
.venv/bin/python scripts/prepare_spatial_risk.py extract \
  --plan outputs/m2/spatial_risk/plan \
  --output outputs/m2/spatial_risk/cache
.venv/bin/python scripts/prepare_spatial_risk.py report \
  --run outputs/m2/spatial_risk/cache
```

The accepted complete cache satisfies the scientific comparison's input dependency. The [joint feature stage](src/pferi/spatial_risk_features.py), [fixed-fit and report owner](src/pferi/spatial_risk_training.py), [single CLI](scripts/train_spatial_risk.py) and their [feature](tests/test_spatial_risk_features.py)/[comparison](tests/test_spatial_risk_training.py) tests are now accepted at software scope. See the [closed software result](results/002_m3_pair_benchmark.md#matched-spatial-risk-comparison-orchestration). The owner subsequently completed the full feature job and all twelve real fits. The [closed development comparison](results/002_m3_pair_benchmark.md#matched-spatial-risk-development-comparison) and [generated report](outputs/m2/spatial_risk/comparison/report.json) record MIXED_OR_NO_DESCRIPTIVE_LEAD: risk changes are mixed, and regional-crossing probability losses are worse than same-width direct-16 in eleven of twelve cells. All arms show large FIT/TUNE loss gaps; scientific benefit is not accepted. Saved-prediction diagnosis localizes more than 98% of regional TUNE BCE to same-individual pairs, with mean implied same-identity probability dropping from 97–98% on FIT same pairs to 9.6–11.3% on TUNE same pairs. Checked target/row/role bindings and independent FIT-only moments agree; the causal reason for poor transfer remains unresolved.

The following producing command was executed once locally and is retained for reproducibility; completed outputs already exist and must not be overwritten or retried. It reused the accepted cache, generated all 3,840 complete feature/certificate bundles, fitted the four arms for all three seeds, and produced the comparison report. The fixed limits are a 7,200-second feature child, twelve sequential fit children at 300 seconds each, and a 60-second metrics worker. Cooperative RSS remains 4 GiB per checked process and total generated spatial-risk output 8 GiB, including atomic writes. These are phase ceilings, not a measured end-to-end completion forecast; parent preflight/bookkeeping is outside child timers. The command stops on the first failed dependency and refuses existing producing outputs, with no automatic retry or resume.

```sh
.venv/bin/python scripts/train_spatial_risk.py run \
  --cache outputs/m2/spatial_risk/cache \
  --features-output outputs/m2/spatial_risk/features \
  --output outputs/m2/spatial_risk/comparison
```

The feature run retains full forward/transposed sparse certificates and exact read-back checks, independently counts all 134,400 LP calls and saves common FIT-only moments once. Original labels/weights/roles stay in their bound source artifacts. Fitting retains every seed/arm checkpoint and prediction array, initial/final objectives and gradient diagnostics. The report preserves all paired differences, prior global references, per-source metrics and leave-one-TUNE-group-out sensitivity. For a completed comparison, `scripts/train_spatial_risk.py report --run outputs/m2/spatial_risk/comparison` regenerates metrics from saved predictions without a model and returns an unchanged matching report; a mismatch fails visibly.

Observed feature generation took 67.49 minutes; the fitting parent took 7.79 minutes, for 75.28 minutes combined before separate startup/final-report overhead. The report passed model/solver-disabled replay and independent numerical formulas over all 6,240 overall/source/group-deletion scalar metrics. This fixed comparison is closed without a descriptive advantage; no further fit or tuning is admitted by its completion. Anatomical E validity, independent generalization and final fixed-risk policy benefit remain separate requirements. TUNE is exposed and pair rows are dependent; the report does not provide p-values or population confidence bounds.

The [score-anchored relation screen](prd/pferi.md#proposed-score-anchored-relation-screen) is closed with **NO_INCREMENT_UNDER_FIXED_RELATION_SCREEN**. The owner completed all sixteen fits across four identity-group folds inside the original FIT cohort: 3,072 available pair rows / 96 groups and 768 distinct held-out check rows. The [generated report](outputs/m2/relation_screen/run/report.json) and [consolidated result](results/002_m3_pair_benchmark.md#score-anchored-relation-screen-development-outcome) retain every arm, fold, source and group-deletion summary. Regional correction R is worse than each of S/C/G at all six aggregate risk points and all four class-wise BCE/Brier values: 18/18 risk and 12/12 proper-score comparisons regress. Shared and global corrections also regress against score-only S on every aggregate risk/proper-score cell.

All sixteen fits meet the fixed objective/stationarity criterion; the maximum final gradient infinity norm is 2.512e-7. Independent arithmetic over saved logits agrees with 20,000 overall/fold/source/group-deletion risk and proper-score values, and guarded model/solver-disabled public replay returns the identical report without changing artifacts. All 96 fixed-prediction single-group deletions retain worse R-versus-S risk at every coverage/class point. These are dependent, exposed-development checks, not independent confirmations. The previous [software acceptance](results/002_m3_pair_benchmark.md#score-anchored-relation-screen-software-and-bound-plan) remains distinct from this negative scientific result. The recorded 66.46-second parent sample includes preflight and all sixteen import-inclusive fit children but is taken before the report worker starts; complete command wall time is unavailable. No additional fit, tuning, full-FIT refit or TUNE prediction is admitted.

Saved-logit report replay remains available without model execution:

```sh
.venv/bin/python scripts/check_relation_screen.py report \
  --run outputs/m2/relation_screen/run
```

This negative result closes the fixed additive condition without rejecting all regional evidence methods or accepting complete E, prospective generalization or deployment utility. The [mathematical construction](prd/innovation.md#61-fixed-matcher-error-supervision-and-proper-probability-learning) guarantees convexity of the fixed-offset correction, not held-out benefit.

The [native-region query adapter](prd/innovation.md#914-from-actual-native-regions-to-a-region-pair-query) connects an existing normalized ROI to an explicit integer partition of the delivered native RGB crop:

```python
from PIL import Image
from pferi.matcher import native_region_grid

grid = native_region_grid(
    Image.new("RGB", (7, 5)), [0.3, 0.2, 0.8, 0.9], (2, 3),
)
assert grid["region_bbox_xyxy_exclusive"] == [2, 1, 6, 5]
assert grid["region_pixel_counts"].sum() == 16
```

For two available regions, `numpy.outer(grid_a["region_fraction"], grid_b["region_fraction"])` defines the support query, with their `capacity` vectors supplied separately. Integer cell/intersection counts conserve native pixels; the returned fractions are float64 projections. An absent region remains uncomputed. This geometric grid does not establish encoder token receptive fields, preserve detail through an eventual feature extractor, or supply qualified anatomical costs. The source-to-query integration test uses synthetic costs and creates no training labels.

The [bounded feature-cost interface](prd/innovation.md#915-primary-source-comparison-and-the-cost-construction-decision) now connects delivered native crops to a pinned DINOv2-S/14 base. `dinov2_correspondence_input` preserves the delivered orientation, resizes the full RGB crop to 448 square, and records the native footprints of its 32 by 32 patch partition. `extract_dinov2_patch_features` accepts an injected frozen backbone and requires 1,024 finite float32 patch tokens of dimension 384, excluding CLS. The local-only loader requests the exact base revision and safetensors; it never applies the auxiliary delta or downloads weights automatically. M's path is unchanged.

`dinov2_patch_costs` has no ROI or identity argument. It pools raw tokens into the existing 4 by 4 integer native grid using cell/token intersection-area weights, then L2-normalizes in float64 and computes 16 by 16 squared-Euclidean costs. This handles partial token footprints on non-square images; simply averaging eight-token blocks would describe a different partition. Zero pooled vectors and invalid tensors raise errors. The helper returns descriptors and pooling weights for verification. Contextualized tokens are not restricted receptive fields, and this aggregation has not been shown to retain the required anatomical distinctions or marking detail.

The preflight requires the declared `auxiliary` runtime for tensor preprocessing; extraction also requires `correspondence`. From the repository root, inspect one existing observation without loading a model or writing an output:

```sh
.venv/bin/python scripts/inspect_resources.py \
  --correspondence-source local_data/learning/qualification \
  --correspondence-case e484f15b76d5bc75a18cf9a53975fb0e \
  --correspondence-assessor assessor_a
```

The report is `MODEL_FREE_INPUT_PREFLIGHT`, with no costs or encoder calls. It includes exact source/ROI bindings and the expected token geometry. `base_snapshot_directory_present` checks only the cache directory, not checkpoint completeness or loadability. Missing regions produce `MISSING_REGION` and no support query; other source targets and exclusions remain intact.

**User-local extraction only.** In the designated environment with the declared `auxiliary` and `correspondence` dependencies, obtain the pinned base if it is not already cached. This separate download command performs no inference and has no claim to the extraction time ceiling:

```sh
.venv/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('facebook/dinov2-small', revision='ed25f3a31f01632728cabb09d1542f84ab7b0056', cache_dir='local_data/huggingface/hub', allow_patterns=['config.json', 'model.safetensors'])"
```

Run the same exact observation with explicit extraction and a fresh output directory:

```sh
.venv/bin/python scripts/inspect_resources.py \
  --correspondence-source local_data/learning/qualification \
  --correspondence-case e484f15b76d5bc75a18cf9a53975fb0e \
  --correspondence-assessor assessor_a \
  --extract-correspondence \
  --correspondence-output outputs/m2/correspondence_input
```

This launches one offline CPU worker, one two-image batch, and a 120-second subprocess ceiling including startup/source reload. It refuses an existing output directory and never retries or changes models. A successful `report.json` retains source/config/implementation provenance, runtime versions, costs, capacities, region query and token geometry; `worker.stderr.txt` preserves worker diagnostics. No transport controls or semantic thresholds are selected, and no LP or optimizer runs. Status `FEATURE_COST_INTERFACE_ONLY` leaves anatomy, marking resolution and identity utility `NOT_EVALUATED`. The hard memory/reference/metric freeze for the later scientific diagnostic is still outstanding; this runtime interface check cannot admit E training or establish benefit. Agents execute neither the download nor the pretrained extraction command.

### Authorized producer/reference diagnostic

The [frozen PRD procedure](prd/pferi.md#proposed-producerreference-diagnostic) governs one preparation at `local_data/learning/producer_reference_check/` and its portable `outputs/m2/producer_reference_check/producer.zip`. The one prepared cohort contains 24 selected/valid pairs and 48 native crops, with no capacity or crop failures; its development exposure is registered. The [returned real-model run](outputs/m2/producer_reference_check/producer-reference-run/run.json) completed on 2026-10-25 on NVIDIA A10 with the pinned model/stack; the [saved reproducible report](outputs/m2/producer_reference_check/producer-reference-run/report.json) records quality FAIL and exit code 2: 10/48 VALID, 38/48 invalid outputs, no failed/unrun calls, and no observed generation cap. Twenty-eight calls lack `extent_basis`; 15 have coordinate errors, overlapping on five calls (17 coordinate-error occurrences). Only one pair is valid in both orders; its categorical agreement cannot establish general order stability. The fixed blind stream retains six cases and the challenge stratum is empty. The producer-retention gate fails under these fixed settings; no retry, prompt repair or automatic labels are admitted. The existing direct-reference feasibility branch remains separate. No human pages or judgments have been created; E training remains HOLD. The executed input/software package and returned artifacts are preserved unchanged. Do not regenerate the input, change seeds or inspect predictions before a blind primary review. The owner package remains the sole existing manual source; prospective diagnostic references are separate development artifacts, not admitted training targets.

Use the ModelScope **Terminal**, not a Python notebook cell. Extract `producer.zip` into an empty directory and enter its `pferi-producer/` folder. The following commands use Python 3.11 and one isolated `.venv`; if reusing the environment that passed the smoke, replace `.venv/bin/python` consistently with that environment's interpreter. Shell activation in a different notebook cell does not select the interpreter for these commands.

For a fresh environment, install the included exact dependencies explicitly within the two-hour setup ceiling. Count setup from before installation; the runtime clock starts later and cannot account for earlier manual work. Stop if the combined setup allowance is exhausted:

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install --require-hashes --requirement requirements-producer.txt
.venv/bin/python -m pip check
```

Run the environment-only check and require `ready: true` before the actual attempt:

```sh
.venv/bin/python scripts/run_annotation_producer.py preflight
```

Preflight loads no weights and does not guarantee model fit. Stop if it fails; keep the error instead of changing the pinned model, precision or package versions. Run the bundled CLI from this extracted folder; project installation with `pip install .` is unnecessary because the CLI imports its sibling source tree. The cache below reuses `PFERI_CACHE_DIR` when set, or the same home-cache default as the accepted synthetic wrapper; it has no placeholder path. ModelScope hosts the session; this CLI still retrieves the fixed Hugging Face revision and does not use the ModelScope model SDK or a substituted revision. Keep the cache outside input and output. This shell block preserves the first attempt, its log and exit status, including failures:

```sh
(
run_dir=producer-reference-run
cache_dir=${PFERI_CACHE_DIR:-${HOME:-.}/.cache/pferi}
if [ -e "$run_dir" ] || [ -L "$run_dir" ] || [ -e "$run_dir.attempt.log" ] || [ -L "$run_dir.attempt.log" ] || [ -e "$run_dir.attempt.exitcode" ] || [ -L "$run_dir.attempt.exitcode" ]; then
  echo "Refusing to reuse diagnostic output or logs." >&2
  exit 1
fi
mkdir "$run_dir.attempt" || exit 1
.venv/bin/python scripts/run_annotation_producer.py run --input producer_input \
  --output "$run_dir" --cache-dir "$cache_dir" >"$run_dir.attempt.log" 2>&1
run_status=$?
echo "$run_status" >"$run_dir.attempt.exitcode"
cat "$run_dir.attempt.log"
exit "$run_status"
)
```

After the attempt returns or is interrupted, keep the output and attempt files, including failures. To collect the existing files for download without the model cache, run from the same folder:

```sh
.venv/bin/python -m zipfile -c producer-reference-results.zip producer-reference-run*
```

Return `producer-reference-results.zip`; do not inspect case predictions before a blind primary review. No retry, prompt change, alternate orientation or extra cohort is admitted. A runtime failure stops before human delivery. A completed run with invalid outputs can still support the fixed blind stream, while only valid bidirectional cases can enter the challenge stratum. The one-hour inference and three-hour total machine ceilings remain caps; vendor operations may overrun a cooperative deadline before returning.

After checking the returned run, prepare the two blind packets locally with `component-prepare`, collect both first exports with `component-collect --phase primary`, and seal the human resolution with `component-seal --phase primary`. Only then can `component-audit-prepare` expose fixed proposal regions within each assessor's remaining time. Audit collection/sealing stay separate; `component-summarize` generates accounting from the bound artifacts. Do not reload or reopen a review page: its clock is session-local. Report interruptions and stop rather than resetting the allowance. No human page is prepared or distributed before the matching run is available, and no software seal invents a human resolution.

The owner authorized an untimed continuation of the same six assignments on 2026-10-25. For this continuation, the timing, no-reopening and first-download-lock instructions above are superseded. Reopen each assessor's own original answers with:

```sh
.venv/bin/python scripts/prepare_review.py component-reopen \
  outputs/m2/producer_reference_check/components \
  --answers /path/to/assessor_a.json /path/to/assessor_b.json
```

Deliver the separate `continuation/assessor_a.zip` and `continuation/assessor_b.zip` under that component folder. Extract and open `index.html`; existing answers and saved regions are restored, blanks remain blank, and editing/exporting has no timer or export freeze. Keep the original exports and historical packets unchanged. Continuation exports have their own schema and source-export binding; they are revisions, not fresh independent judgments or evidence of satisfying the former time/cost ceiling. Reopening does not resolve anatomical contradictions or admit E training.

The owner subsequently declined another assessor pass. Use `component-logic outputs/m2/producer_reference_check/components` with the same CLI to generate `private/logic.json` from the preserved original exports. It applies only the existing conditional rules to a derived view, logs every state adjustment and retains missing regions, draft answers and unresolved anatomical judgments. Structural states do not supply independent UNKNOWN examples or conditional extent-NO support. No re-review, label guessing, joint resolution or training follows from this processing.

### Producer constraint qualification

The [generated CPU qualification](outputs/m2/producer_constraints/qualification.json) is `PASS_WITH_LIMITS`, with `runtime_admitted=false`. The separate `check-constraints` command uses hash-bound local tokenizer/processor metadata, synthetic images and CPU token masks; it never loads model weights or calls a model. The existing `run` and `smoke` commands remain on the executed producer condition. The returned run, upload ZIP, prompt and 10/48 result remain unchanged.

The candidate adapter retains the slow tokenizer, verifies ordinary-token bytes, uses the full model vocabulary and both generation EOS IDs, and excludes non-EOS special IDs that text decoding would discard. Schema tests cover required fields, types, enums, nulls and frame-axis bounds; the independent validator still rejects shape-correct relational contradictions, zero-area regions and whitespace-only reasons. The numeric backend permits at most six decimal places in fixed-point form and rejects exponent notation; no existing coordinate is rounded. CPU checks do not establish CUDA integration, anatomical correctness or label validity. The optional TVM DLPack allocator warning is retained in [the check log](outputs/m2/producer_constraints/check.log); it did not prevent CPU masking.

For reproduction, use a fresh isolated Python 3.11 environment and install the [hash-pinned qualification requirements](outputs/m2/producer_constraints/requirements.txt). When selecting project extras, combine `producer` and `constraints`; the constraint extra alone is not the fixed producer stack. With that environment's Python, run from the repository root:

```sh
python scripts/run_annotation_producer.py check-constraints \
  --tokenizer-dir local_data/huggingface/annotation_producer_tokenizer \
  --run-record outputs/m2/producer_reference_check/producer-reference-run/run.json
```

This prints a report and returns nonzero if a check fails. It is not a new ModelScope inference command. A separately specified user-local GPU compatibility check remains the next admission decision; no new photographs, assessor work, automatic labels or E training are admitted here.

### Annotation producer validation and runtime gates

Producer 1 is retired from new inference. The original 24-pair archive and upload package are preserved unchanged; the returned diagnostic remains execution COMPLETED with 0/48 VALID. The executed source hashes match the returned source archive. The original strict JSON decoder rejected complete Markdown envelopes before reaching the required-field/coordinate checks; removing an envelope does not supply missing fields, repair invalid coordinates or establish annotation accuracy. The user-reported offline format audit is a hypothesis analysis, not replacement predictions. Concrete animal judgments, coordinates and reasons are not shown during this repair.

The [version boundary](prd/pferi.md#producer-engineering-repair-and-version-boundary) keeps the version-1 parser and report helpers frozen. Producer 2 lives in the canonical runtime, with the separate strict validation module `src/pferi/producer_validation.py` and distinct versioned run/config/prediction/report schemas. No duplicate model pipeline or version-numbered source filenames are introduced.

| Behavior | Producer 1 historical interpretation | Producer 2 engineering contract |
|---|---|---|
| Output transport | Bare JSON object only | Bare object or exactly one complete lowercase `json` fence; no prose/multiple blocks or JSON repair |
| Fields and coordinates | Strict required fields and actual-frame bounds | Same required fields/bounds; all safely assessable errors classified without filling or correcting values |
| Side/visibility ambiguity | Frozen existing formal rules | Same rules plus a separate protocol-review flag; no automatic anatomical relabeling |
| Execution and quality | COMPLETED did not imply valid predictions | Execution status and independent output-contract gate; failed gate yields nonzero CLI status |
| Generation diagnostics | Decoded text and elapsed time only | Token counts, EOS/cap/time observations, effective parameters and conservative stop description |
| Historical regeneration | Original saved statuses | Dispatch by exact saved versions; no reparsing old answers with the other validator |
| Model provenance | Pinned revision and processor/config file hashes | Also record the safetensors index and referenced shard hashes within the setup budget |
| Runtime check | Environment-only preflight | Separate environment preflight and synthetic-image smoke; tests inject mocked generation without weights |

The version-2 gate is a strict engineering screen: a completed nonempty plan, every planned orientation valid, no observed generation limit, real-model termination metadata present, and categorical order consistency. It admits no scientific labels or training. Synthetic test success never certifies a real model/backend. Challenge selection distinguishes lack of valid bidirectional candidates from valid outputs that do not meet the fixed enrichment condition; stream and challenge remain separate. Errors expose generic categories/known field paths, not raw model values.

The original input manifest and crop checksums are denied for new real runs. Do not rerun, retune, repair-prompt or select a preferable orientation on those cases. Do not apply the supplied candidate parser patch blindly: changing a shared producer constant and parser without report dispatch would change historical interpretation. No E trainer or evidence targets are created by this repair. The complete-E trainer remains undelivered; the canonical two-pass collection software is implemented and requires a matching completed prospective run before real delivery.

Read-only operations after code repair:

```sh
.venv/bin/python scripts/run_annotation_producer.py report /absolute/path/to/saved_run
.venv/bin/python scripts/run_annotation_producer.py quality /absolute/path/to/saved_run
```

Report regeneration success is an operation result. The separate quality command returns 0 for a passed version-2 engineering gate, 2 for a failed gate and 3 for a legacy run without a version-2 gate. Unknown/mismatched saved versions fail visibly. Reports write no files and never load weights. Historical reports keep their original 0/48 result.

Software checks, including an optional private original-archive invariance check, use synthetic or saved artifacts only:

```sh
.venv/bin/python -m pytest -q
PFERI_ORIGINAL_RUN_ZIP=/absolute/path/to/pferi-producer-diagnostic.zip \
PFERI_ORIGINAL_SOURCE_TAR=/absolute/path/to/pferi-producer-source-only.tar.gz \
.venv/bin/python -m pytest tests/test_producer_history.py -q
```

The three independent acceptance states remain parser correctness, software reliability and empirical scientific label validity. The first two have automated verification; the third still requires executed scientific checks and independent references under the bounded authorization. Region/detail/extent supervision, reference applicability, formal data roles and training budgets remain open.

**Returned real-GPU synthetic smoke: execution-chain PASS.** The supplied result supports the synthetic runtime path; it does not validate animal judgments. The engineering release retains its original pre-return NOT EXECUTED / NOT VERIFIED status as historical provenance. No repeat smoke or supplementary-log request is required before preparing the authorized diagnostic. First qualify an isolated runtime against the pinned packages and exact Qwen snapshot. The question is whether that environment can load and generate compliant output and complete diagnostics within the existing setup/runtime ceilings; it has no animal labels and cannot qualify the evidence task. Retain the first attempt and stop rather than adding retries or changing precision/model/prompt. A failed smoke leads to an environment/backend decision; a passed smoke permits proposing a separately allocated diagnostic, not automatic bulk labeling. The historical run metadata records NVIDIA A10 and successful version-1 model loading. The smoke does not establish real-photo schema yield or anatomical correctness. The following smoke commands are retained for interface documentation; do not run another smoke under the current authorization:

```sh
python scripts/run_annotation_producer.py preflight
python scripts/run_annotation_producer.py smoke \
  --output outputs/m2/producer_smoke --cache-dir /absolute/path/to/model_cache
```

Keep case-level predictions hidden from future assessors. Download the entire output directory after any future run or failure; preserve the input/source archive and private mappings separately. Setup ceilings include installation and weight hashing; vendor operations can overrun a cooperative deadline before returning. ModelScope or Colab can host a user-local run, subject to actual runtime compatibility; paths are explicit CLI arguments. The [ModelScope cookbook](https://github.com/modelscope/ms-cookbook/blob/main/content/chapters/chapter-04.md) describes its Notebook resources, not a GPU/model-fit guarantee.

The [final engineering release](outputs/m2/producer_final/README.md) records the independent engineering/GPU/research/training states, exact checks, defects and remaining limits. Its source package includes the lockfile, hash-pinned dependency exports and synthetic producer tests; its generated reports share one verification record. The canonical `scripts/build_producer_release.py` builds that delivery from a pre-hardening source/protection baseline, verification evidence and JUnit XML. It refuses an existing destination and preserves the previous repair package. `SIDE_WITHOUT_TWO_LOCATED_REGIONS` remains a review flag with Research Decision Required, not a newly rejected or automatically corrected scientific label.

The supported execution interface is the bundled CLI with its sibling `src/pferi` tree. After ordinary installation, the CLI explicitly imports that shipped source rather than a stale installed copy, preserving the actual source/provenance binding. An extracted bundle without its own Git marker uses its recorded source commit rather than inheriting an unrelated parent checkout. Source-less installed API calls to run/smoke fail before creating output; installed parsing and saved-report readers remain available. The verified clean-install profile is Python 3.11 with the frozen producer/test exports and `setuptools==84.0.0` for the build. CPU execution covers software tests and read-only inspection; the fixed real model path requires CUDA/BF16. Version-2 failures now retain a stable execution stage as well as the original exception, and the standalone smoke wrapper uses an atomic persistent claim to preserve one first attempt even under concurrent launches.

## Anatomical witness preparation

The elected [reference-creation condition](prd/pferi.md) uses the frozen development FIT plan, original-frame mask contacts and conservative prior E-review exclusions. It nominates at most four pairs per geometric stratum with seed `20261030`, without cross-case endpoint/group reuse or model calls. Geometry is a nomination proxy, not an anatomical label. Historical plan/config bindings are retained separately from current inputs.

```bash
.venv/bin/python scripts/prepare_review.py witness-nominate \
  --plan outputs/m2/risk_preparation/plan --output outputs/m2/reference_witness
.venv/bin/python scripts/prepare_review.py witness-regions \
  --nomination outputs/m2/reference_witness/nomination \
  --output outputs/m2/reference_witness_regions
```

Both commands refuse an existing output and preserve a failed attempt. The first step has 120-second / 1-GiB observed RSS / 10-MiB output ceilings; lossless packet packaging has separate 120-second / 1-GiB / 64-MiB ceilings. The resource monitor samples every 0.1 seconds; it is not a hard memory-allocation limit. Give only `outputs/m2/reference_witness_regions/regions/assessor_a/` to A and only the sibling `assessor_b/` to B. Each receives exactly one randomly assigned endpoint per nominated pair; neither may see the other's folder before both original region exports are sealed. The private files contain source/pair mappings. This first phase shows shuffled individual native crops and exports region proposals, support, uncertainty, prior exposure and consumed time. It creates no qualified reference or training target. Each assessor's setup and individual phases share that person's 45-minute allowance. Actual assessors are required; do not substitute model/agent answers. Freeze both original exports and their exact regions before preparing any independent component/pair phase. No pair packet or full-E training is admitted by these preparation commands.

After both original region exports return, seal them and prepare the independent review:

```bash
.venv/bin/python scripts/prepare_review.py witness-collect \
  --preparation outputs/m2/reference_witness_regions/regions \
  --answers path/to/assessor_a.json path/to/assessor_b.json \
  --output outputs/m2/reference_witness_collection
.venv/bin/python scripts/prepare_review.py witness-review \
  --collection outputs/m2/reference_witness_collection \
  --output outputs/m2/reference_witness_review
```

Give A only `outputs/m2/reference_witness_review/review/assessor_a/` and B only the sibling `assessor_b/`. Both review the exact same frozen regions. Each page carries that person's previously consumed time, locks individual image observations before pair judgments, and exports unfinished work explicitly. Region rejection and unavailable evidence do not become extent-NO labels. Keep both first independent JSON exports unchanged before discussion. These are source observations awaiting witness qualification, not automatically admitted training targets.

After the independent reviews return, preserve both exports and generate the final joint summary:

```bash
.venv/bin/python scripts/prepare_review.py witness-review-collect \
  --preparation outputs/m2/reference_witness_review/review \
  --answers path/to/assessor_a_review.json path/to/assessor_b_review.json \
  --output outputs/m2/reference_witness_review_collection
```

`collection.json` preserves the source records and exact export copies; `report.json` summarizes that same collection. `joint.html` is a self-contained, read-only view of the same frozen regions and both original judgments, including the original display mappings. It is for the already planned final joint discussion, at most 15 elapsed minutes with both assessors present, including reading and recording the outcome. Return the joint case conclusions, anatomical reasons and actual elapsed joint time; retain unresolved cases. No additional individual rating form, new regions, automatic relabeling or training targets follow from this collection.

## Cached-feature correspondence learning

The [adapter models](src/pferi/correspondence_learning.py), [bound references](src/pferi/data/correspondence_training.py), [training/checkpoint/report owner](src/pferi/correspondence_training.py) and [single CLI](scripts/train_correspondence.py) implement the [fixed model-development conditions](prd/pferi.md). A model takes cached crop descriptors and a supplied source query token and predicts a target location; it is not complete E or an identity decision system.

The candidate is a shared identity-initialized 384/96/384 residual bottleneck with 74,208 parameters. Controls include a larger 147,840-parameter linear residual map and raw backbone descriptors. Training uses nose/throat references from the original 234 FIT pairs; the primary transfer check uses withers/tailbase on the original 46 TUNE pairs, with disjoint endpoint groups. The elected six-fit condition completed and closed with NO_CONSISTENT_DEVELOPMENT_GAIN; [the canonical result](results/002_m3_pair_benchmark.md#cached-correspondence-adapter-model-and-training-delivery) records its checkpoints and transfer failures.

The original plan/run artifacts remain immutable. The source-only `outputs/m2/correspondence_learning/implementation.zip` preserves their exact original implementation. Replay the completed report through that archive without model loading or changing the report:

```sh
.venv/bin/python scripts/train_correspondence.py report --condition original
```

The [dense response-preservation objective](src/pferi/correspondence_distillation.py) is now integrated into the same fitter. A [prepared preservation plan](outputs/m2/correspondence_learning/preservation/plan.json) binds the original cohort, inputs, prior controls and current implementation. It selects coefficients 0, 1 and 10 for both learned arms in three group-disjoint FIT folds using nose/throat references only. Every fold starts from identity. Selection must choose a positive bottleneck coefficient and strictly beat the raw validation baseline before any TUNE forwarding or full-FIT refit; otherwise it stops. If admitted, six refits retain all three seeds and four controls for the bottleneck, with the prespecified source/direction/group transfer gates.

The [preservation software admission](results/002_m3_pair_benchmark.md#preservation-model-comparison-admission) is accepted. Lead validation passed 97 focused tests and the full repository suite (1,561 passed, 2 skipped); the same independent reviewer resumed after the usage-limit interruption and accepted the complete path, independently passing all 97 focused tests and exact original-report replay. The owner subsequently completed all eighteen real selection fits, closing [NO_SELECTED_PRESERVATION](results/002_m3_pair_benchmark.md#fit-only-preservation-model-selection-outcome). Both arms select coefficient 10, but the best bottleneck validation CE is 5.333000 versus raw 4.876460, with all six source/fold cells worse than raw. The predefined gate therefore stops before full-FIT refits or TUNE evaluation. Eighteen fold checkpoints exist; no preservation model is accepted for downstream use. Preserve the completed outputs and do not repeat preparation or training on these paths. Replay the saved report without model loading:

```sh
.venv/bin/python scripts/train_correspondence.py report --condition preservation \
  --plan outputs/m2/correspondence_learning/preservation/plan.json \
  --output outputs/m2/correspondence_learning/preservation/run
```

The preservation condition allowed at most eighteen selection fits and six conditional refits, with a summed stage/child budget of 6,360 seconds (106 minutes), excluding process/control overhead. The completed selection ran for 1,314.56 seconds (21 minutes 54.56 seconds) from start to completion receipt, before final report serialization. Timeouts stop the sequence with visible incomplete progress. Completed jobs retain safetensors, separate supervised/preservation/joint curves and exact reload checks. Report replay verifies saved artifacts and recomputes metrics without loading a model. No new backbone weights, downloads, feature extraction, human annotations or pseudo-coordinate truth are introduced. Successful fitting or preservation of teacher responses would still require the frozen transfer comparison; exposed TUNE cannot establish independent confirmation or fixed-M utility.

## Repository layout and sources

- `src/pferi/data/`: source inventory, learning-record validation and anonymous qualification materials.
- `src/pferi/data/evidence.py`: private learning-bundle validation, categorical target availability and structural summaries.
- `src/pferi/matcher.py`: pinned MiewID features, native crop quality and saved pair-component contracts.
- `src/pferi/local_matching.py` and `src/pferi/pose.py`: optional local-feature matching and AnimalPose20 input/output boundaries; these estimates are not evidence references.
- `src/pferi/mask_qa/` and `src/pferi/stage1/measure.py`: retained native measurement primitives.
- `scripts/`: resource/saved-component inspectors and explicit offline review preparation/collection.
- `configs/resources.yaml` and `configs/recorded_exposure.json`: local resource locations, reference status and documented use.
- `sources/` and [MENTOR_FEEDBACK.md](MENTOR_FEEDBACK.md): research and faculty source records, with advice distinguished from project decisions.
- `local_data/czechlynx/`: migrated native images and source/derived tables, kept distinct and excluded from Git.
- `sources/migration.json`: source snapshot provenance and migration verification.
- `local_data/reference/`: meeting sources, excluded from Git.
- `local_data/learning/legacy/`: selected legacy images, original annotations and lineage/protocol sources for candidate supervised reuse, excluded from Git.
- `local_data/history/`: unchanged historical outputs and captured source, excluded from Git and outside the active implementation.

The old repository is retained at `/Users/dshen/Desktop/scientific project/PF-ERI project/PF-ERI`. Its Git history, old pipelines and environments were not imported into the active repository. Historical outputs retain original hashes and paths. Some historical implementation states were uncommitted; a saved result passing its artifact checks does not establish exact historical executable replay. Raw images, model caches and research archives are local resources, not source-control payloads. Fresh clones require those separately supplied resources; see `sources/migration.json` for the required resources and captured source state.
