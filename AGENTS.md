# Repository rules

- Use English exclusively in project files, including documentation, user-interface text, comments, and other authored text. Chat replies may use Chinese. Preserve source data, identifiers, and frozen research artifacts in their original form.
- README.md is the canonical project-level description.
- Maintain one project-wide PRD at docs/prd.md and one canonical result record at docs/results.md.
- Keep goals, definitions, protocols, acceptance criteria, and planned work in the PRD. Update the result record only when a defined stage closes with an acceptance, stop, negative, or inconclusive decision. Consolidate that stage's conclusion, acceptance status, key metrics, failures, limitations, and exact artifact links into one entry; an individual edit, commit, check, or intermediate trial is not a stage result. Keep routine progress in conversation/Git and preserve detailed run evidence in generated artifacts; do not copy it into the PRD or create another progress log. Update the PRD only when findings change the plan, definition, method, or acceptance criteria.
- Do not create Markdown documents outside README.md, AGENTS.md, the project-wide PRD, and its canonical result record unless the PRD explicitly requires one. A problem, failed check, corrected mistake or changed approach is not a reason for a new document: fix the canonical implementation or document in place, and record the issue, known cause, action and outcome in the existing run log or relevant Git commit history. Keep uncommitted progress in the conversation; do not create separate problem reports, fix reports, parallel plans or one-off log files. Preserve frozen artifacts and correct generated outputs through their generating code.
- Versioning belongs in Git history, not filenames.
- Do not create filenames containing final, revised, latest, new, v2, v3, fixed, or copy.
- Before creating a file, decide whether its content belongs in:
  1. README.md
  2. AGENTS.md
  3. the active PRD
  4. the canonical result record
  5. code, config, tests, or generated output
- Do not create empty scaffolding or duplicate files for one scientific task.
- Do not overwrite frozen research artifacts.
- Generated outputs must be reproducible from code, config, and source manifest.
- Formal results may not depend on manually executed notebook state.
- Notebooks are exploratory only.
- Source annotations and derived estimates must remain separate.
- UNKNOWN is a valid scientific state. Missing or unreliable information must not be guessed or silently imputed.
- Derived fields should record method, status, and version where appropriate.
- Do not commit the full raw wildlife image dataset.
- Do not change scientific definitions silently; update the active PRD when definitions change.
- Prefer one canonical implementation over duplicate scripts. Do not create parallel experimental pipelines without explicit justification.
- Generate each report programmatically from the same artifact it summarizes.
- Do not manually edit generated outputs.

## Evidence before implementation

- Before acting on an uncertain premise, state it explicitly to the user. Separate verified local facts, findings from primary sources, proposed transfers to this project, and untested hypotheses; cite the supporting source or artifact and its limits. Do not present plausibility, professor endorsement, repeated agent agreement, or software checks as scientific validation or 100% confidence.
- Before selecting any research algorithm, model, or scientific method, require strong evidence and very high, defensible confidence that the choice is appropriate for the stated question and conditions. Inspect relevant primary research, theoretical assumptions, supervision, evaluation protocols, and available implementations. Compare credible alternatives, check which assumptions transfer to PF-ERI, and actively seek counterexamples or evidence that would change the choice. Treat near-certainty as a standard for the strength of the justification. Report only the confidence the evidence warrants, and assess empirical performance on PF-ERI separately.
- For every proposed new method, repeatedly ask “Do I have 100% confidence in this strategy for its stated purpose?” Use the question to challenge the justification. Identify material ways the strategy could fail, specify a repair or a discriminating check for each, and reassess after obtaining the relevant evidence. Continue this loop only while a concrete check can resolve a decision-critical uncertainty. Pause or reject the strategy when that uncertainty cannot be resolved.
- Preserve negative and inconclusive outcomes. Do not retroactively change metrics or thresholds, omit counterevidence, or keep rerunning comparisons to defend a preferred method.
- Do not start another experiment, model pipeline, annotation batch or review tool merely because it is feasible. First specify in the existing PRD the decision it can change, the evidence and alternatives considered, required supervision and independent references, workload/compute budget, and advance/repair/stop criteria.
- If an essential assumption, reference, or comparison lacks sufficient support, pause the dependent work and state what evidence could resolve the gap. Continue authorized read-only research and ordinary reversible checks. A bounded experiment to resolve the gap requires an explicit proposal and user authorization; do not infer authorization from a previous failed trial or an open-ended request to continue. Reuse valid authorization for an already specified experiment.
- Literature justifies a method choice, not its success on PF-ERI. Where empirical uncertainty remains, explain what observation would resolve it and what claims remain unavailable. Do not run indefinite trial/review loops or demand unattainable certainty as a substitute for a supported decision.

## Before creating a file

Ask:

1. Does this belong in README?
2. Does this belong in AGENTS?
3. Does this belong in the active PRD?
4. Does this belong in the canonical result record?
5. Can this be represented as code, config, test, or generated output?

If yes, do not create another documentation file.

## Reproducibility and scientific integrity

- Record pipeline version, Git commit, generation time, input manifest hash, config hash, and schema version for every formal M2 run.
- Keep source annotations distinct from algorithmic estimates, including body side and viewpoint.
- Do not treat current derived metadata as ground truth.
- Do not convert an unmeasurable value into a negative finding; preserve UNKNOWN and explicit failure states.
- Freeze definitions and evaluation rules before formal evaluation.

## Code and output conventions

- Keep executable entry points in scripts/ and reusable logic in src/pferi/.
- Do not put reusable pipeline logic only in a script.
- Use stable output filenames under outputs/m2/; retired-line reports live in outputs/archive/closed_stage_reports.json. Use Git and run metadata for version history.
- An audit or report must be generated from the exact output run it summarizes.
- Keep exploratory work in notebooks/exploratory/ and make no final result depend on notebook execution order.

## graphify

- For structural relationships, dependencies, execution paths, or cross-file questions, use `graphify query "<question>"`, `graphify path "<A>" "<B>"`, or `graphify explain "<concept>"` when `graphify-out/graph.json` exists. Use source files for precise implementation details.
- Build or refresh the local structural index with `graphify update . --no-cluster` after meaningful code changes when graph freshness matters. This mode avoids additional Markdown reports and does not perform semantic extraction of research images or papers.
- Keep generated graph artifacts under `graphify-out/`, excluded from Git. If graphify fails or is unavailable, report the limitation and continue with source inspection.

## Clean-project migration

- This is the active PF-ERI repository. The source repository is retained unchanged at /Users/dshen/Desktop/scientific project/PF-ERI project/PF-ERI.
- Keep six fixed deliverables R1-R6 in the project-wide PRD. A trained checkpoint, a functioning system and scientific benefit are separate acceptance states.
- local_data/reference/pre_migration_source is a preserved pre-migration source snapshot, not an active implementation or training reference; do not edit it. Historical outputs are read from the source repository's outputs/ directory; the duplicate local copy was removed after a full checksum match.
- Official identity labels are benchmark references; they are not pair-evidence labels. Missing evidence annotations are not UNKNOWN training targets.
- Real model loading, inference and training are user-local operations. Supply commands; do not execute them as an agent.
- Do not create placeholder evidence models or claim that resource migration establishes identity accuracy or evidence validity.
- Preserve historical input/implementation hashes; do not rewrite them to describe this repository.
