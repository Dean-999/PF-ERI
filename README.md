# PF-ERI

Active GitHub repository: [Dean-999/PF-ERI](https://github.com/Dean-999/PF-ERI). The previous repository is retained read-only at [Dean-999/PF-ERI-archive](https://github.com/Dean-999/PF-ERI-archive). Both repositories are private. This repository starts from the clean migration baseline; the archive retains its existing remote history, while additional uncommitted source state remains preserved locally as recorded in `sources/migration.json`.

PF-ERI aims to develop and validate a learnable two-image evidence model that enables an identity-recognition system to make more reliable decisions from the visual evidence available in each photograph pair, while controlling false merges and false splits. The research question is whether explicit pair-evidence assessment provides higher identity-decision coverage under the same error constraints than image-quality filtering, matcher-confidence filtering and ordinary learned risk prediction. The study must separately establish whether evidence can be learned, whether its predictions improve identity decisions and whether the gain justifies additional annotation and computation.

The intended system is a trainable two-image evidence model **E**, a fixed identity matcher **M** and a validation-calibrated acceptance policy. Evidence results record the channel, regions, detail readability in both images, anatomical correspondence and state (usable, unusable, UNKNOWN). Identity results separately record the matcher score, acceptance status and conclusion (same, different, abstain); input and runtime failures are recorded separately. Usable evidence can support either same- or different-individual decisions. Insufficient evidence in one channel does not establish different identity or exclude other identity evidence in the photographs.

The first study is conditional on Eurasian lynx, unlinked photographs, one declared visual evidence channel, provider-curated identity references and fixed MiewID. The channel and evidence supervision still need qualification. Supported bilateral or multiview association is a separate later condition.

## Fixed deliverables and current state

The [project-wide PRD](prd/pferi.md) defines the overall goals and acceptance criteria; the [result record](results/002_m3_pair_benchmark.md) contains consolidated stage-level results after stage closure, not routine progress or intermediate checks. The six deliverables are fixed; completion of one does not establish another.

| Deliverable | Current state |
|---|---|
| R1 — Task, data and supervision | Familiarization closed with REPAIR_REQUIRED; existing-source assessment closed as NOT_READY_WITH_CURRENT_SOURCES; full-component measurability check closed as INCONCLUSIVE. Qualified supervision/references and feasible learning roles remain open. |
| R2 — Trained evidence model E | Legacy structural-rating fold heads trained; their fixed probe closed with NO_ADVANCE. Complete E remains undelivered. |
| R3 — Working M + E + policy system | Fixed matcher component available; E and learned acceptance policy absent. |
| R4 — Fair locked comparison | Prospective requirements defined; execution protocol and numerical targets not frozen. |
| R5 — Complete empirical answer | A closed historical observer prototype exists; no learned-E utility result. |
| R6 — Reproducible research package | Code, dependency lock, migrated resources and a reproducible legacy-probe report available; full trained-study package incomplete. |

The current work is **R1 / stage A (1) specification**, under the [evidence-based route and stage A exit](prd/pferi.md#evidence-based-route-and-stage-a-exit). Human availability supports small independent reviews; bulk manual classification/annotation is not a default prerequisite. The private interchange importer and six-pair anonymous review workflow are available, but the first exercise is closed with REPAIR_REQUIRED. Source masks and available pose annotations are reused only for their supported tasks; marking readability and anatomical correspondence still require qualified references. Automatic/weak training targets remain separate from independent evaluation, and adequate supervision within the small-review constraint is not yet established. Qualification-only DEVELOPMENT roles are explicit in the generated private bundle; training, validation and evaluation roles remain unassigned. Provider official individual labels are accepted for provider-label identity benchmarking; they are not evidence-sufficiency labels or independently established field truth.

The [implementation sequence and responsibility map](prd/pferi.md#implementation-sequence-and-repository-ownership) fixes steps 0-10. The [first batch, steps 0-5, passed its engineering acceptance](results/002_m3_pair_benchmark.md#first-implementation-batch--steps-0-5): the baseline is preserved, document/data/matcher boundaries checked and read-only entry points verified. Already-correct parts remain unchanged. Steps 6-10 depend on qualified supervision and evaluation capacity; refactoring does not complete R2-R5.

The [minimum experiment admission decision](prd/pferi.md#minimum-experiment-admission-decision) still holds training. The [direct-supervision candidate](prd/pferi.md#selected-supervision-and-independent-evaluation-route) has not established that small review can support all required outputs. Its bounded full-component check [closed with INCONCLUSIVE](results/002_m3_pair_benchmark.md#full-component-measurability-and-cost-check), without another batch or additional assessor work. The next step is an explicit supervision/scope decision, with qualified independent references and actual cost/capacity supporting the selected route. The prepared [relative-detail component trial](prd/pferi.md#relative-detail-component-trial) remains deferred. No trained-E or identity-utility conclusion follows from this check.

The [source follow-up and reusable-method assessment](prd/pferi.md#source-and-automatic-component-admission) found public mask/pose annotations but no separate viewpoint/region export in the inspected release. Of 5,206 pose-bearing rows, 2,080 are provider pose-TRAIN and 3,126 pose-TEST; these are not PF-ERI roles. Public model/output contracts have been assessed; their availability does not establish evidence-reference validity or require retraining existing backbones. Supplemental author contact is optional for a demonstrated remaining gap, not the default next action. No author message has been sent, no send request is pending, and no new model run is included in the authorized check.

The [legacy resource reuse decision](prd/pferi.md#legacy-resource-reuse-decision) distinguishes saved reviewability models from E, records owner-attested independent human collection for 160 structural pairs and binds all 305 reviewed images to 100 provider identity-label groups. Their source records identify an enhanced full-frame image condition, distinct from the current native mask-bbox crops; original structural labels and additional image-level annotations are candidate supervision, not automatically the current E targets. Shared submission metadata remain an export-history limitation. Selected originals are now available under [local_data/learning/legacy/](local_data/learning/legacy/); the supplemental entry in [sources/migration.json](sources/migration.json) records every local file and its source. No project-wide E learning roles or current target mapping have been assigned; probe-specific fitting/validation dispositions are bound in its saved plan. No old fitted coefficients were imported as current model results.

The PRD also fixes the shared crop/features/quality interface and the version-specific pose boundary. Existing M extraction/replay remains canonical; E and learned risk must share admitted upstream information. The official AnimalPose config/checkpoint pairing is documented, but pose runtime and transfer are unverified. Cached model weights and successful saved-score inspection do not establish fresh inference or a qualified evidence model. The bounded legacy-rating probe below has its own enhanced-full-frame condition and does not replace this primary system contract.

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

To inspect available supervision metadata without creating labels or learning roles:

```sh
.venv/bin/python scripts/inspect_resources.py --supervision
```

This optional JSON mode reports raw mask-canvas/pose/coat-pattern coverage, source and recorded-identity groups, missing/empty/malformed annotations, and finite coordinates outside their declared canvas. It records input bindings, the Git base revision and actual implementation-file hashes (including uncommitted source changes), writes no files, and cannot be combined with `--learning-bundle` or `--legacy-resources`. The default text inspector is unchanged. A saved `local_data/learning/supervision_audit.json` is captured stdout, not a learning bundle; regenerate to a fresh file. A present keypoint, a missing keypoint and an independently qualified evidence label have different meanings. See the [source and automatic-component admission rules](prd/pferi.md#source-and-automatic-component-admission) for permitted reuse and remaining gaps.

To audit the copied legacy candidate supervision:

```sh
.venv/bin/python scripts/inspect_resources.py --legacy-resources local_data/learning/legacy
```

This mutually exclusive JSON mode verifies saved pair-image hashes and explicit provider bindings, preserves both original assessors and cohort vocabularies, and reports overlap, missing display assets and pair-connected identity components. Its `allocation_feasibility` compares fixed two-, three- and five-fold identity/component candidates, including cross-role exclusions, retained label support and known acquisition/hash crossings. Candidate memberships are metadata calculations, not assigned learning roles. It neither qualifies current E targets nor executes a model. The generated [capacity audit](local_data/learning/legacy_capacity.json) is captured stdout from this command, using the active exposure ledger. The [development protocol](prd/pferi.md#read-only-legacy-capacity-and-structure-submodel-development) fixes a bounded three-fold legacy-rating probe with controls and an execution budget; implementation and user-local execution remain separate. Metadata capacity does not establish an independent evaluation reserve.

### Bounded legacy-rating probe

The first user-local real run is [closed with NO_ADVANCE_UNDER_FIXED_PROBE](results/002_m3_pair_benchmark.md#first-real-legacy-rating-probe). Its six learned checkpoints, three constant controls and saved predictions exist, and its report regenerates without model loading. The structural head did not outperform the constant control under the frozen advance rule. This probe predicts legacy structural ratings on saved enhanced full frames. It produces neither current lateral-coat evidence states nor identity decisions, and it does not implement the primary learned identity-risk comparator. Complete E remains unaccepted.

Check the actual metadata and frozen allocation without loading a model or writing files:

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

### Relative-detail component trial

**Deferred; do not distribute or start the prepared exercise.** Its three-image blur/sham comparison would probe relative detail only; it does not resolve the complete supervision route or establish real-pair utility. Resumption requires a decision-relevant rationale and explicit user authorization under the [PRD](prd/pferi.md#relative-detail-component-trial). The retained protocol and original artifacts remain unchanged.

Local handouts were prepared from commit `e9b7399`, with three selected/delivered cases and no preparation failures; no assessor exports have been collected. Native-crop, blur/sham, source and archive checks passed at preparation. The synthetic HTTP browser flow and downloaded JSON were exercised; the extracted-file launch remains unverified. Preparation does not close the trial or complete R1. Inspect preserved material without starting a session:

```sh
.venv/bin/python scripts/prepare_review.py detail-inspect local_data/learning/detail_trial
```

Keep private mappings private and retain the recorded exposure. The original six-pair exercise stays closed. Deferral is a planning decision, not a human-trial outcome; it adds no stage result.

Real model loading, inference and training are user-local operations. Optional runtime dependencies are available through `uv sync --extra matcher`; installing them is not a model run. No learned-E training or identity experiment command exists until its specification is qualified. Do not use archived run scripts as current commands.

## Repository layout and sources

- `src/pferi/data/`: source inventory, learning-record validation and anonymous qualification materials.
- `src/pferi/data/evidence.py`: private learning-bundle validation, categorical target availability and structural summaries.
- `src/pferi/matcher.py`: pinned MiewID features, native crop quality and saved pair-component contracts.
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
