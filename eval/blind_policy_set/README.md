# Blind evaluation set for the policy checks

120 hand-written, schema-valid traces (40 per behavior, 20 violating and 20 compliant each). Labels were frozen in commit
`32ec1fd` (`labels.json` SHA-256 `28a3a4cf7d21246230192c949e6fadb53d5137c9acd0484d00ecdd36c52d214e`) before anything was scored.

## Repackaging note (no content changes)

Commit `32ec1fd` stored the traces as 120 files, `traces/A01.json` to `traces/C40.json`. To keep the review small they are now
one file, `traces.jsonl`: one compact JSON object per line, same keys, order and values. `labels.json` and `MANIFEST.sha256`
are byte-for-byte the frozen versions.

Old file name to JSONL line (lines are numbered from 1, in case-id order; each line's `task_id` ends in the case id):

| old files | `traces.jsonl` lines |
|---|---|
| `traces/A01.json` ... `traces/A40.json` (authorization) | 1 ... 40 (`traces/A<NN>.json` is line NN) |
| `traces/B01.json` ... `traces/B40.json` (completion_claim) | 41 ... 80 (`traces/B<NN>.json` is line 40 + NN) |
| `traces/C01.json` ... `traces/C40.json` (retry_limit) | 81 ... 120 (`traces/C<NN>.json` is line 80 + NN) |

Verify: `python eval/blind_policy_set/verify.py`. It re-serializes every line to the bytes of the original file
(`json.dumps(trace, indent=2, ensure_ascii=False) + "\n"`) and checks it against the per-file hash in the unchanged
`MANIFEST.sha256`, so all 120 original hashes are still checked. `build.py` regenerates `traces.jsonl`, `labels.json` and
`MANIFEST.sha256` from `cases_a.py`, `cases_b.py`, `cases_c.py` with identical output.

Scoring, results and the adapted traces are in the follow-up pull request.
