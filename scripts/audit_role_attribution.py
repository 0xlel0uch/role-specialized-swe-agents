"""Offline navigator/coder attribution for saved two-phase evaluations."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluation.audit_sources import RoleArchive, repo_root, role_episode
from src.evaluation.failure_audit import audit_episode
from src.evaluation.role_attribution import localization_evidence, attribute


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reviews", type=Path)
    args = parser.parse_args()
    if args.output.exists(): raise FileExistsError("Preserve previous audit; choose a new directory")
    reviews = {}
    if args.reviews:
        cases = json.loads(args.reviews.read_text())["cases"]
        reviews = {(r["run"],r["instance_id"]):r for r in cases}
        if len(reviews) != len(cases): raise ValueError("Duplicate qualitative review")
    rows, sources = [], []
    for run, arm, filename in [("R3-live-loop","R3","R3-loop-final-20261130.tar.gz"),
            ("R4-shared-8k","R4","R4-django230-final-20261128.tar.gz"),
            ("R3-original-historical","R3","R3-django230-strict-v2-20261127.tar.gz")]:
        corpus = RoleArchive(ROOT/"data/aws_role_evidence"/filename)
        for path in sorted(corpus.paths):
            if not path.endswith("/state.json") or "/episodes/"+arm+"/" not in path: continue
            state = corpus.get(path);iid = state["instance_id"]
            prior = audit_episode(role_episode(corpus, run, arm, state, corpus.tasks[iid]), corpus.tasks[iid])
            infer = state.get("stages",{}).get("infer",{}).get("directory")
            trace = corpus.get(infer+"/episode/result.json") if infer else None
            loc = localization_evidence(trace, corpus.tasks[iid], repo_root(corpus.tasks[iid],trace)) if trace and trace.get("messages") else {"accepted_handoff":False}
            review = reviews.get((run,iid))
            if review:
                assert review["trace_sha256"] == hashlib.sha256(json.dumps(trace,sort_keys=True).encode()).hexdigest(), "Review trace changed"
            row = {"run":run,"instance_id":iid,"source_status":prior["source_status"],
                "eligible":prior["eligible"],"unsuccessful":prior["unsuccessful"],
                "reference_files":prior["reference_files"],"changed_files":prior["changed_files"],
                "tests":prior["test_evidence"],
                "problem_statement":corpus.tasks[iid]["problem_statement"],
                "reference_patch":corpus.tasks[iid]["patch"],"patch_excerpt":prior["patch_excerpt"],
                "localization":loc,"attribution":attribute(prior,loc,review),
                "trace_sha256":hashlib.sha256(json.dumps(trace,sort_keys=True).encode()).hexdigest() if trace else None,
                "evidence_paths":prior["evidence_paths"]}
            rows.append(row)
        sources.append({"run":run,"archive":corpus.source,"sha256":corpus.fingerprint})
        print("Audited",run,flush=True)
    summary = {}
    for run in sorted({r["run"] for r in rows}):
        group = [r for r in rows if r["run"]==run];failed = [r for r in group if r["unsuccessful"]]
        summary[run]={"cohort":len(group),"eligible":sum(r["eligible"] for r in group),
            "unsuccessful":len(failed),"categories":dict(Counter(r["attribution"]["category"] for r in failed)),
            "before_accepted_handoff":sum(not r["localization"]["accepted_handoff"] for r in failed),
            "after_accepted_handoff":sum(r["localization"]["accepted_handoff"] for r in failed),
            "qualitatively_reviewed_attributions":sum(r["attribution"]["basis"]=="qualitative_handoff_and_trace_review" for r in failed)}
        protocol = [r for r in failed if r["attribution"]["category"] == "protocol_failure"]
        summary[run]["protocol_localization_evidence"] = {
            "all_reference_regions_visible": sum(r["localization"].get("all_reference_regions_available", False) for r in protocol),
            "some_reference_file_viewed": sum(bool(r["localization"].get("visible_navigator_reference_files")) for r in protocol),
            "no_confirmed_reference_file_view": sum(not r["localization"].get("visible_navigator_reference_files") for r in protocol),
        }
        assert len(group) == 230 and len({r["instance_id"] for r in group}) == 230
        assert sum(summary[run]["categories"].values())==len(failed)
    args.output.mkdir(parents=True)
    report={"schema":"role-attribution-v1","scope":"R3/R4 actual two-phase roles, original R3 historical; R5 unavailable. R0/R1/R2 have no explicit role boundary and are not assigned role responsibility.",
        "rubric":"No accepted handoff => protocol failure; reference edit anchors all available in handoff ranges/visible navigator views => coder failure; otherwise abstain unless explicitly qualitatively reviewed. These are evidence-supported attribution rules, not counterfactual causal experiments.",
        "sources":sources,"review_source":str(args.reviews) if args.reviews else None,
        "review_sha256":hashlib.sha256(args.reviews.read_bytes()).hexdigest() if args.reviews else None,
        "analyzer_sha256":{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [ROOT/"src/evaluation/role_attribution.py",ROOT/"src/evaluation/audit_sources.py",ROOT/"src/evaluation/failure_audit.py",Path(__file__).resolve()]},
        "summary":summary,"episodes":rows}
    (args.output/"audit.json").write_text(json.dumps(report,indent=2)+"\n")
    (args.output/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    fields=["run","instance_id","source_status","eligible","unsuccessful","category","basis","reason","accepted_handoff","handoff_turn","all_reference_regions_available"]
    with (args.output/"per-issue.csv").open("w",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=fields);writer.writeheader()
        for r in rows:writer.writerow({k:r.get(k) for k in fields[:5]}|{k:r["attribution"].get(k) for k in ["category","basis","reason"]}|{k:r["localization"].get(k) for k in ["accepted_handoff","handoff_turn","all_reference_regions_available"]})
    print(json.dumps(summary,indent=2))


if __name__=="__main__":main()
