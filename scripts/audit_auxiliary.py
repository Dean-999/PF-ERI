"""Generate source-bound JSON and HTML engineering reports from saved release evidence."""

from __future__ import annotations

import argparse
import hashlib
import html
import json
from pathlib import Path
import xml.etree.ElementTree as ET
from zipfile import ZipFile


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def generate(evidence_path: Path, output: Path) -> dict:
    evidence_path = evidence_path.resolve(strict=True)
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    if evidence.get("schema_version") != "pferi.auxiliary_release_evidence.1":
        raise ValueError("unsupported release evidence schema")
    root = Path(evidence["source_root"]).resolve(strict=True)
    for name, value in evidence["implementation_sha256"].items():
        if digest(root / name) != value:
            raise ValueError(f"implementation changed after verification: {name}")
    tests = []
    for run in evidence["test_runs"]:
        xml_path = Path(run["junit"])
        suites = list(ET.parse(xml_path).getroot().iter("testsuite"))
        if not suites:
            raise ValueError(f"no test suites in {xml_path}")
        counts = {key: sum(int(suite.get(key, "0")) for suite in suites)
                  for key in ("tests", "failures", "errors", "skipped")}
        passed = (run["exit_code"] == 0 and counts["tests"] > 0
                  and not any(counts[key] for key in ("failures", "errors", "skipped")))
        tests.append({**run, "counts": counts, "status": "PASS" if passed else "FAIL",
                      "junit_sha256": digest(xml_path)})
    required = {"full_python311", "full_python312", "auxiliary", "extracted_auxiliary"}
    if {run["kind"] for run in tests} != required:
        raise ValueError("release evidence must contain both full suites, auxiliary and extracted suites")
    preservation = json.loads(Path(evidence["preservation"]).read_text(encoding="utf-8"))
    for name, value in preservation["before_sha256"].items():
        if digest(Path(name)) != value:
            raise ValueError(f"protected input or historical output changed: {name}")
    archive = Path(evidence["package"]["path"])
    if digest(archive) != evidence["package"]["sha256"]:
        raise ValueError("upload ZIP changed after package verification")
    with ZipFile(archive) as bundled:
        manifest = json.loads(bundled.read("manifest.json"))
        if set(bundled.namelist()) != set(manifest["files"]) | {"manifest.json"}:
            raise ValueError("ZIP membership differs from its source manifest")
        for name, value in manifest["files"].items():
            if hashlib.sha256(bundled.read(name)).hexdigest() != value:
                raise ValueError(f"ZIP member hash mismatch: {name}")
    software = all(run["status"] == "PASS" for run in tests)
    checks = evidence["command_checks"]
    software = software and all(item["exit_code"] == item["expected_exit_code"] for item in checks)
    source_invariants = evidence["scientific_invariants"]
    if source_invariants["before"] != source_invariants["after"]:
        raise ValueError("scientific configuration changed")
    matrix = [
        ("Local software correctness", "PASS" if software else "FAIL", "Full repository and auxiliary suites; negative cases assert preserved state."),
        ("NFSv3 coordination", "NOT TESTED", "Target mount accepted by local reproduction; real NAS namespace/error behavior needs qualification."),
        ("Cross-client mutual exclusion", "NOT TESTED", "Local process tests and simulated clients do not prove independent NAS clients; training is gated."),
        ("Parent/worker lifecycle", "PASS" if software else "FAIL", "Inherited local fd plus persistent owner, child lifecycle and abnormal retention tests."),
        ("Checkpoint durability", "PASS" if software else "FAIL", "Local fsync/rename/readback/crash-boundary tests; actual NAS restart remains separate."),
        ("Resume equivalence", "PASS" if software else "FAIL", "Synthetic CPU cuts 1, 7, 19 through 20; exact weights, optimizer, RNG and shuffle. CUDA is unverified."),
        ("Budget enforcement", "PASS" if software else "FAIL", "900/7200 fixed, singleton authorization per actual NAS mount root; unknown sessions charged in full. Hard kernel I/O is not a physical wall-time guarantee."),
        ("Data/source integrity", "PASS", f"{len(preservation['before_sha256'])} protected hashes unchanged; fixed data/masks/split/model."),
        ("CUDA runtime compatibility", "NOT TESTED", "Owner reports CUDA/matrix multiplication PASS; actual DINOv2 optimization/resume not executed by this audit."),
        ("NAS restart durability", "NOT TESTED", "No actual cloud instance stop/restart was performed."),
        ("Packaging integrity", "PASS" if software else "FAIL", "Real ZIP extraction, isolated ordinary installation, dependency check, CLI and shipped tests."),
        ("Final training readiness", "BLOCKED", "Require actual two-independent-client qualification, restart persistence checks and user-local gated A10 execution."),
    ]
    status = "READY_FOR_GATED_MODELSCOPE_VALIDATION" if software else "LOCAL_SOFTWARE_QUALIFICATION_FAILED"
    result = {
        "schema_version": "pferi.auxiliary_production_audit.1", "status": status,
        "evidence_sha256": digest(evidence_path), "test_runs": tests,
        "command_checks": checks, "scientific_invariants": source_invariants,
        "budget": {"session_seconds": 900, "cumulative_seconds": 7200, "epochs": 20,
                   "scope": "ONE_LOGICAL_JOB_PER_NAS_MOUNT_ROOT_NOT_ACCOUNT_WIDE_SPENDING"},
        "acceptance_matrix": [{"property": name, "status": state, "evidence_and_limit": note}
                              for name, state, note in matrix],
        "defects": evidence["defects"], "package": evidence["package"],
        "preservation": {"file_count": len(preservation["before_sha256"]), "changed": 0,
                         "manifest_sha256": digest(Path(evidence["preservation"]))},
        "source_hashes": evidence["implementation_sha256"],
        "design": "prd/pferi.md#ownership-and-crash-recovery-on-nfsv3-nolock",
        "instructions": "README.md#auxiliary-encoder-preparation-for-modelscope",
        "real_infrastructure_checklist": [
            "Confirm two genuinely independent Linux/NFS clients, not two terminals or containers on one kernel.",
            "Run both bounded coordination-probe participants against the same export/options/source; preserve every failure and owner record.",
            "Exercise scratch namespace network loss and client stop; never recover before all prior writers are externally fenced and pending I/O is quiescent.",
            "Verify a harmless NAS file survives a real DSW stop/restart; retain platform evidence.",
            "Check existing .venv/CUDA and actual auto-stop policies; Python/nohup cannot stop platform shutdown.",
            "Only after gates pass, run the one authorized fixed job within 900/7200; inspect report before accepting completion.",
        ],
        "full_E_training": "HOLD_UNCHANGED", "agent_started_GPU_training": False,
    }
    output.mkdir(parents=True, exist_ok=True)
    json_target = output / "audit.json"
    html_target = output / "audit.html"
    if json_target.exists() or html_target.exists():
        raise FileExistsError("audit outputs already exist; preserve prior audit artifacts")
    esc = lambda text: html.escape(str(text))
    rows = "".join(f"<tr><td>{esc(name)}</td><td>{esc(state)}</td><td>{esc(note)}</td></tr>"
                   for name, state, note in matrix)
    test_rows = "".join(f"<tr><td>{esc(run['kind'])}</td><td>{esc(run['status'])}</td><td>{esc(run['counts'])}</td></tr>"
                        for run in tests)
    defects = "".join("<tr>" + "".join(f"<td>{esc(item.get(key, ''))}</td>" for key in
                                      ("id", "cause", "paths", "fix", "regression", "limit")) + "</tr>"
                      for item in result["defects"])
    document = f'''<!doctype html><html lang="en"><meta charset="utf-8"><title>PF-ERI Auxiliary Production Audit</title>
<style>body{{font:16px system-ui;max-width:1280px;margin:32px auto;padding:0 20px;color:#17212b}}table{{border-collapse:collapse;width:100%;margin:20px 0}}td,th{{text-align:left;vertical-align:top;padding:10px;border:1px solid #ccd3d9}}th{{background:#edf2f5}}code{{overflow-wrap:anywhere}}</style>
<h1>PF-ERI Auxiliary Production Audit</h1><p><strong>{esc(status)}</strong></p>
<p>Fixed DINOv2-S auxiliary task. Full E remains HOLD. No real GPU training or real NAS qualification was executed.</p>
<p>Upload SHA-256: <code>{esc(result['package']['sha256'])}</code>. Fixed 20 epochs; 900 seconds per session; 7200 cumulative seconds for one logical job.</p>
<h2>Acceptance matrix</h2><table><tr><th>Property</th><th>Status</th><th>Evidence and limit</th></tr>{rows}</table>
<h2>Executed tests</h2><table><tr><th>Suite</th><th>Status</th><th>Counts</th></tr>{test_rows}</table>
<h2>Defects and disposition</h2><table><tr><th>ID</th><th>Root cause</th><th>Affected paths</th><th>Fix</th><th>Regression evidence</th><th>Remaining limit</th></tr>{defects}</table>
<h2>Real infrastructure gates</h2><ol>{''.join('<li>'+esc(item)+'</li>' for item in result['real_infrastructure_checklist'])}</ol>
<p>Read the canonical PRD for coordination/fencing design and README for exact commands. Machine-readable evidence, retained logs and source hashes are in audit.json and the referenced verification inputs.</p></html>'''
    with json_target.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    with html_target.open("x", encoding="utf-8") as handle:
        handle.write(document)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = generate(args.evidence, args.output)
    print(json.dumps({"status": report["status"], "output": str(args.output)}))
    return 0 if report["status"] == "READY_FOR_GATED_MODELSCOPE_VALIDATION" else 1


if __name__ == "__main__":
    raise SystemExit(main())
