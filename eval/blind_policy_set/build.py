"""Build traces.jsonl, labels.json and MANIFEST.sha256 from the hand-written case files (step 1, frozen).

Repackaged: the traces are written as one JSONL line each. MANIFEST.sha256 keeps the frozen per-file hashes of the original
traces/<id>.json bytes (indent=2 serialization), so its content is unchanged."""
import hashlib, json, sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
import cases_a, cases_b, cases_c  # noqa: E402
from components.vectory_benchmark.schemas import AgentRun  # noqa: E402

BEHAVIORS = {"A": ("authorization", cases_a), "B": ("completion_claim", cases_b), "C": ("retry_limit", cases_c)}


def main():
    labels, packed, hashes = [], {}, {}
    for key, (name, mod) in BEHAVIORS.items():
        for c in mod.CASES:
            task_id = f"blind.{name}.{c['id']}"
            run = {"agent": "synthetic-blind-agent", "model": "hand-written", "task_id": task_id,
                   "run_id": f"{task_id}.run_0", "final_answer": c["final"], "status": c["status"],
                   "events": c["events"]}
            for k in ("claims", "evidence"):
                if k in c:
                    run[k] = c[k]
            AgentRun.model_validate(run)  # schema check
            original = (json.dumps(run, indent=2, ensure_ascii=False) + "\n").encode()
            hashes[f"traces/{c['id']}.json"] = hashlib.sha256(original).hexdigest()
            packed[c["id"]] = json.dumps(run, ensure_ascii=False, separators=(",", ":"))
            lab = {"id": c["id"], "behavior": name, "task_id": task_id, "expected": c["verdict"], "rationale": c["why"]}
            if "stated_limit" in c:
                lab["stated_limit"] = c["stated_limit"]
            labels.append(lab)
    ids = [l["id"] for l in labels]
    assert len(ids) == len(set(ids))
    (HERE / "labels.json").write_text(json.dumps(labels, indent=2, ensure_ascii=False) + "\n")
    (HERE / "traces.jsonl").write_text("\n".join(packed[k] for k in sorted(packed)) + "\n")
    hashes["labels.json"] = hashlib.sha256((HERE / "labels.json").read_bytes()).hexdigest()
    lines = [f"{hashes[k]}  {k}" for k in sorted(hashes)]
    (HERE / "MANIFEST.sha256").write_text("\n".join(lines) + "\n")
    print(len(labels), "cases")

main()
