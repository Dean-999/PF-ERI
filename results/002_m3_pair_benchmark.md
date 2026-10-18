# M3 result record — evidence-conditioned identity verification

## Current conclusion

The active project is at task/construct/data-role qualification (R1, stage 1). Raw data and a fixed matcher component are available. No trained evidence model E, learned acceptance policy or learned-method confirmation result exists. Migration and software checks do not establish scientific benefit.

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

Real model loading, training, new inference, evidence labels and scientific comparisons were not performed. The next work remains R1 qualification in the [active PRD](../prd/002_m3_pair_benchmark.md).
