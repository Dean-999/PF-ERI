# PF-ERI

PF-ERI studies whether a learned assessment of the identity evidence available in a specific photograph pair improves reliable wildlife identity decisions. The target is higher decision coverage under declared false-merge and false-split constraints, beyond image quality, matcher confidence and a learned risk selector.

The intended system is a trainable two-image evidence model **E**, a fixed identity matcher **M** and a validation-calibrated acceptance policy. Evidence state (usable, unusable, UNKNOWN) and identity conclusion (same, different, abstain) remain separate. Usable evidence does not establish matching identity. Insufficient evidence does not establish different identity.

The first study is conditional on Eurasian lynx, unlinked photographs, one declared visual evidence channel, provider-curated identity references and fixed MiewID. The channel and evidence supervision still need qualification. Supported bilateral or multiview association is a separate later condition.

## Fixed deliverables and current state

The [active PRD](prd/002_m3_pair_benchmark.md) defines acceptance; the [result record](results/002_m3_pair_benchmark.md) records observations. The six deliverables are fixed; completion of one does not establish another.

| Deliverable | Current state |
|---|---|
| R1 — Task, data and supervision | Raw resources and recorded-use inventory available; evidence rubric, references, assessors and data roles not yet qualified. |
| R2 — Trained evidence model E | Not started; no trained PF-ERI evidence checkpoint. |
| R3 — Working M + E + policy system | Fixed matcher component available; E and learned acceptance policy absent. |
| R4 — Fair locked comparison | Prospective requirements defined; execution protocol and numerical targets not frozen. |
| R5 — Complete empirical answer | A closed historical observer prototype exists; no learned-E utility result. |
| R6 — Reproducible research package | Clean code, dependency lock and migrated resources available; trained-experiment package incomplete. |

The next research step is **R1 / stage 1**, not another observer run: qualify the observable evidence target and assessor process, allocate development/validation roles, and justify comparison/precision requirements. Provider official individual labels are accepted for provider-label identity benchmarking; they are not evidence-sufficiency labels or independently established field truth.

## Local use

Active repository: `/Users/dshen/Desktop/scientific project/PF-ERI`.

```sh
cd '/Users/dshen/Desktop/scientific project/PF-ERI'
uv sync --extra test
.venv/bin/python scripts/inspect_resources.py
.venv/bin/python scripts/inspect_matcher.py
.venv/bin/python -m pytest -q
```

The inspectors read metadata or saved component artifacts; they do not load models, edit labels or select a cohort. The resource inspector preserves source row order and checks recorded image-to-identity bindings. Metadata capacity is not confirmation readiness. The saved matcher inspector checks the component contract and artifact hashes; it does not reproduce historical inference.

Real model loading, inference and training are user-local operations. Optional runtime dependencies are available through `uv sync --extra matcher`; installing them is not a model run. No learned-E training or identity experiment command exists until its specification is qualified. Do not use archived run scripts as current commands.

## Repository layout and sources

- `src/pferi/data/`: source handling and metadata-only inventory.
- `src/pferi/matcher.py`: pinned MiewID features, native crop quality and saved pair-component contracts.
- `src/pferi/mask_qa/` and `src/pferi/stage1/measure.py`: retained native measurement primitives.
- `scripts/`: read-only resource and saved-component inspectors.
- `configs/resources.yaml` and `configs/recorded_exposure.json`: local resource locations, reference status and documented use.
- `sources/` and [MENTOR_FEEDBACK.md](MENTOR_FEEDBACK.md): research and faculty source records, with advice distinguished from project decisions.
- `local_data/czechlynx/`: migrated native images and source/derived tables, kept distinct and excluded from Git.
- `sources/migration.json`: source snapshot provenance and migration verification.
- `local_data/reference/`: meeting sources, excluded from Git.
- `local_data/history/`: unchanged historical outputs and captured source, excluded from Git and outside the active implementation.

The old repository is retained at `/Users/dshen/Desktop/scientific project/PF-ERI project/PF-ERI`. Its Git history, old pipelines and environments were not imported into the active repository. Historical outputs retain original hashes and paths. Some historical implementation states were uncommitted; a saved result passing its artifact checks does not establish exact historical executable replay. Raw images, model caches and research archives are local resources, not source-control payloads. Fresh clones require those separately supplied resources; see `sources/migration.json` for the required resources and captured source state.
