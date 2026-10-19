# PF-ERI

Active GitHub repository: [Dean-999/PF-ERI](https://github.com/Dean-999/PF-ERI). The previous repository is retained read-only at [Dean-999/PF-ERI-archive](https://github.com/Dean-999/PF-ERI-archive). Both repositories are private. This repository starts from the clean migration baseline; the archive retains its existing remote history, while additional uncommitted source state remains preserved locally as recorded in `sources/migration.json`.

PF-ERI aims to develop and validate a learnable two-image evidence model that enables an identity-recognition system to make more reliable decisions from the visual evidence available in each photograph pair, while controlling false merges and false splits. The research question is whether explicit pair-evidence assessment provides higher identity-decision coverage under the same error constraints than image-quality filtering, matcher-confidence filtering and ordinary learned risk prediction. The study must separately establish whether evidence can be learned, whether its predictions improve identity decisions and whether the gain justifies additional annotation and computation.

The intended system is a trainable two-image evidence model **E**, a fixed identity matcher **M** and a validation-calibrated acceptance policy. Evidence results record the channel, regions, detail readability in both images, anatomical correspondence and state (usable, unusable, UNKNOWN). Identity results separately record the matcher score, acceptance status and conclusion (same, different, abstain); input and runtime failures are recorded separately. Usable evidence can support either same- or different-individual decisions. Insufficient evidence in one channel does not establish different identity or exclude other identity evidence in the photographs.

The first study is conditional on Eurasian lynx, unlinked photographs, one declared visual evidence channel, provider-curated identity references and fixed MiewID. The channel and evidence supervision still need qualification. Supported bilateral or multiview association is a separate later condition.

## Fixed deliverables and current state

The [project-wide PRD](prd/pferi.md) defines the overall goals and acceptance criteria; the [result record](results/002_m3_pair_benchmark.md) contains consolidated stage-level results after stage closure, not routine progress or intermediate checks. The six deliverables are fixed; completion of one does not establish another.

| Deliverable | Current state |
|---|---|
| R1 — Task, data and supervision | Familiarization closed with REPAIR_REQUIRED; existing-source assessment closed as NOT_READY_WITH_CURRENT_SOURCES. Evidence supervision/references, assessors, diagnostic budget and data roles remain unqualified. |
| R2 — Trained evidence model E | Not started; no trained PF-ERI evidence checkpoint. |
| R3 — Working M + E + policy system | Fixed matcher component available; E and learned acceptance policy absent. |
| R4 — Fair locked comparison | Prospective requirements defined; execution protocol and numerical targets not frozen. |
| R5 — Complete empirical answer | A closed historical observer prototype exists; no learned-E utility result. |
| R6 — Reproducible research package | Clean code, dependency lock and migrated resources available; trained-experiment package incomplete. |

The current work is **R1 / stage 1 preparation**, under the [candidate evidence rubric and qualification gates](prd/pferi.md#r1-preparation-observable-target-and-data-contract). Human availability supports small independent reviews; bulk manual classification/annotation is not a default prerequisite. The private interchange importer and six-pair anonymous review workflow are available. Each of two assessors may review up to six pairs or 30 minutes, with earlier stopping allowed. This is candidate-rubric familiarization before construct qualification, the diagnostic or model development. Source masks and available pose annotations are reused only for their supported tasks; marking readability and anatomical correspondence still require qualified references. Automatic/weak training targets remain separate from independent evaluation, and adequate supervision within the small-review constraint is not yet established. Qualification-only DEVELOPMENT roles are explicit in the generated private bundle; training, validation and evaluation roles remain unassigned. Provider official individual labels are accepted for provider-label identity benchmarking; they are not evidence-sufficiency labels or independently established field truth.

The [implementation sequence and responsibility map](prd/pferi.md#implementation-sequence-and-repository-ownership) fixes steps 0-10. The [first batch, steps 0-5, passed its engineering acceptance](results/002_m3_pair_benchmark.md#first-implementation-batch--steps-0-5): the baseline is preserved, document/data/matcher boundaries checked and read-only entry points verified. Already-correct parts remain unchanged. Steps 6-10 depend on qualified supervision and evaluation capacity; refactoring does not complete R2-R5.

The [minimum experiment admission decision](prd/pferi.md#minimum-experiment-admission-decision) holds the complete lateral-coat training route: the available annotations and inspected public CSV schemas do not provide an admitted training/reference path for every required output. The [relative-detail component trial](prd/pferi.md#relative-detail-component-trial) tests one concrete weak-signal assumption within a small review budget; it does not release the full-channel hold. This is a limit of the current resources, not a negative model-utility result.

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

This optional JSON mode reports raw mask-canvas/pose/coat-pattern coverage, source and recorded-identity groups, missing/empty/malformed annotations, and finite coordinates outside their declared canvas. It records input bindings, the Git base revision and actual implementation-file hashes (including uncommitted source changes), writes no files, and cannot be combined with `--learning-bundle`. The default text inspector is unchanged. A saved `local_data/learning/supervision_audit.json` is captured stdout, not a learning bundle; regenerate to a fresh file. A present keypoint, a missing keypoint and an independently qualified evidence label have different meanings. See the [source and automatic-component admission rules](prd/pferi.md#source-and-automatic-component-admission) for permitted reuse and remaining gaps.

To validate an explicitly supplied private bundle, run `.venv/bin/python scripts/inspect_resources.py --learning-bundle /absolute/path/to/learning.json` using the [interchange contract](prd/pferi.md#private-learning-interchange-format). The importer checks provider ID/path bindings, draft roles, case/reference states and annotation structure without writing files. It reports structural checks only: source/crop pixels, blinding, assessor qualification and scientific reference validity remain unverified. Default resource inspection does not create or assign a learning bundle. The private bundle contains identity mappings and must not be delivered to assessors.

### Small independent qualification review

The local preparation is available at `local_data/learning/qualification/`, generated from commit `9f507b2`. Both packets contain six cases, with 12 native crops verified and no preparation failures. The nine assigned identities are DEVELOPMENT for qualification only. Both returned original exports are bound in `private/collected/collection.json`; each contains six COMPLETE judgments. Independent completion without pre-export discussion or private-reference access was confirmed by the user. All six evidence references remain UNADJUDICATED, with no automatic training targets. The bounded clarification is saved separately in `private/collected/clarification.json`. The reusable page template now explains the small-patch, frontal-view and anatomical-overlap distinctions more explicitly; frozen packets and exports remain unchanged, and the repaired instructions have not been independently qualified. The [six-pair exercise closed with REPAIR_REQUIRED](results/002_m3_pair_benchmark.md#first-six-pair-familiarization-exercise); instruction repair and supervision-source feasibility precede any further photograph review. No training/evaluation partition or scientific utility result has been established. The active exposure ledger records the selected images while the preparation retains its original selection snapshot.

```sh
.venv/bin/python scripts/prepare_review.py prepare
.venv/bin/python scripts/prepare_review.py inspect local_data/learning/qualification
.venv/bin/python scripts/prepare_review.py record-exposure local_data/learning/qualification
```

These commands document preparation of the completed exercise. Use `inspect` and `summarize` for read-only verification; preserve its packets and answers rather than reopening it to replace responses. Preparation uses the [frozen six-pair recipe](prd/pferi.md#first-qualification-exercise), source masks and exact native RGB crops, without model execution. It refuses to overwrite existing output. Inspection verifies source/crop parity and artifact bindings; explicit exposure registration preserves the preparation's selection snapshot. These checks do not qualify evidence references.

Give `local_data/learning/qualification/assessor_a.zip` to one assessor and `assessor_b.zip` to the other. Each assessor extracts their own ZIP and opens its `index.html` locally; no server or installation is required. Share only these packets, never `private/` or the learning bundle. Review independently, stop at six cases or 30 minutes (earlier is allowed), and add a short note to any started unfinished case. Download once before closing: there is no autosave, and the first download freezes the session. Keep the original JSON unchanged; re-downloads contain identical answers. Do not reload/restart or discuss cases before both original exports have been saved.

Collect the two original exports into a separate private collection:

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

### Relative-detail component trial

The separate single-image perturbation trial uses three fresh development images, one per source, with one fixed-blur comparison and one pixel-identical sham per case. Two independent assessors inspect local marking detail, each for up to three cases or 10 minutes, with earlier stopping allowed. No identity answer, usable/unusable label or model run is involved. Its ordinal answers are not imported as pair-evidence targets, and same-session native-context ratings are not independent real-image validation. The [PRD](prd/pferi.md#relative-detail-component-trial) freezes selection, transformation, budget and advance/repair/stop criteria before generation.

Local handouts are prepared from commit `e9b7399`, with three selected/delivered cases and no preparation failures; independent exports and a trial decision are pending. Native-crop, blur/sham, source and archive checks pass. The synthetic HTTP browser flow and downloaded JSON were exercised; direct `file://` browser automation was rejected by the browser URL policy, so the documented extracted-file launch remains a user-local validation check. This preparation does not close the trial or complete R1.

```sh
.venv/bin/python scripts/prepare_review.py detail-prepare
.venv/bin/python scripts/prepare_review.py detail-inspect local_data/learning/detail_trial
.venv/bin/python scripts/prepare_review.py detail-record-exposure local_data/learning/detail_trial
```

Preparation refuses to overwrite existing material. Give only `local_data/learning/detail_trial/assessor_a.zip` to A and `assessor_b.zip` to B. Extract and open `index.html` locally; never share `private/`. All scientific fields start blank; prior recognition unlocks a case, and native 100% inspection is available. Download the original JSON before closing and by 10 minutes. The first download freezes the entire session; no autosave or network submission occurs. Keep unfinished cases with a note, and do not discuss cases until both first exports are saved. Over-ceiling exports remain in the record but cannot satisfy the advance condition. Preserve each original unchanged. The original six-pair exercise stays closed.

After both exports are available, inspect them without writing or adjudicating:

```sh
.venv/bin/python scripts/prepare_review.py detail-summarize local_data/learning/detail_trial \
  --answers /absolute/path/to/assessor_a_answers.json /absolute/path/to/assessor_b_answers.json
```

The private JSON summary binds original files and reports per-condition comparisons, missing/incomplete/technical cases and categorical flags. Anatomical-basis review remains necessary before a trial decision; no automatic training targets or evidence-validity result are produced. Keep preparation progress out of the result record until this bounded human trial closes.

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
- `local_data/history/`: unchanged historical outputs and captured source, excluded from Git and outside the active implementation.

The old repository is retained at `/Users/dshen/Desktop/scientific project/PF-ERI project/PF-ERI`. Its Git history, old pipelines and environments were not imported into the active repository. Historical outputs retain original hashes and paths. Some historical implementation states were uncommitted; a saved result passing its artifact checks does not establish exact historical executable replay. Raw images, model caches and research archives are local resources, not source-control payloads. Fresh clones require those separately supplied resources; see `sources/migration.json` for the required resources and captured source state.
