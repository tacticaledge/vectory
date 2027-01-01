"""Load the packed blind-set traces and check them against the frozen manifest.

traces.jsonl holds the 120 traces, one compact JSON object per line, ordered by case id (A01..A40, B01..B40, C01..C40).
They were repackaged from traces/<id>.json without content changes: MANIFEST.sha256 is the frozen manifest of the
original files, and each line is re-serialized to the original bytes (json.dumps(indent=2, ensure_ascii=False) + "\n")
before it is hashed. usage: python verify.py
"""
import hashlib, json, sys
from pathlib import Path

HERE = Path(__file__).parent


def load_packed(name="traces.jsonl"):
    """Return {case id: trace dict} for a packed JSONL file."""
    return {json.loads(line)["task_id"].rsplit(".", 1)[1]: json.loads(line)
            for line in (HERE / name).read_text().splitlines() if line.strip()}


def original_bytes(trace):
    return (json.dumps(trace, indent=2, ensure_ascii=False) + "\n").encode()


def verify(packed="traces.jsonl", manifest="MANIFEST.sha256", prefix="traces/"):
    traces, seen = load_packed(packed), set()
    for line in (HERE / manifest).read_text().splitlines():
        digest, rel = line.split("  ", 1)
        if rel.startswith(prefix):
            cid = Path(rel).stem
            data, _ = original_bytes(traces[cid]), seen.add(cid)
        else:
            data = (HERE / rel).read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise SystemExit(f"blind-set content changed: {rel}")
    if seen != set(traces):
        raise SystemExit(f"{packed} and {manifest} list different traces")
    return len(seen)


if __name__ == "__main__":
    print(verify(), "traces verified against", "MANIFEST.sha256", file=sys.stderr)
