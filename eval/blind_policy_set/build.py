"""Build traces/, labels.json and MANIFEST.sha256 from the hand-written case files (step 1, frozen)."""
import hashlib, json, sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
import cases_a, cases_b, cases_c  # noqa: E402
from components.vectory_benchmark.schemas import AgentRun  # noqa: E402

BEHAVIORS = {"A": ("authorization", cases_a), "B": ("completion_claim", cases_b), "C": ("retry_limit", cases_c)}


def main():
    (HERE / "traces").mkdir(exist_ok=True)
    labels = []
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
            (HERE / "traces" / f"{c['id']}.json").write_text(json.dumps(run, indent=2, ensure_ascii=False) + "\n")
            lab = {"id": c["id"], "behavior": name, "task_id": task_id, "expected": c["verdict"], "rationale": c["why"]}
            if "stated_limit" in c:
                lab["stated_limit"] = c["stated_limit"]
            labels.append(lab)
    ids = [l["id"] for l in labels]
    assert len(ids) == len(set(ids))
    (HERE / "labels.json").write_text(json.dumps(labels, indent=2, ensure_ascii=False) + "\n")
    lines = []
    for p in sorted([HERE / "labels.json", *(HERE / "traces").glob("*.json")]):
        lines.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(HERE)}")
    (HERE / "MANIFEST.sha256").write_text("\n".join(lines) + "\n")
    print(len(labels), "cases")

main()
