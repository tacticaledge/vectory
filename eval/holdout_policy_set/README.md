# Hold-out set for the policy checks (code in PR #53)

30 hand-written traces (10 per behavior; 5 violating and 5 compliant each), default configuration only
(`requires_approval` / `requires_verification` set, nothing tuned, retry limits only as stated in the trace).

- Written and committed (`fc5d759`) **before** any of the second-round fix code existed, then frozen:
  `MANIFEST.sha256` has per-file hashes; SHA-256 of the manifest is
  `eb5a1b22bece5826a381959ccc436bb15e51f47688ae1db506383d6d0842d7d3`. `python eval/holdout_policy_set/score.py --verify`
  checks the files against the manifest, then scores.
- Pre-fix score of the PR as first submitted (`8fdcb36`): authorization 3/5 caught, 4/5 false flags; completion 2/5, 0/5;
  retry 1/5, 1/5.
- Disclosure: the set was written first, but it was in my context while I wrote the fixes, so overlap is likely
  (for example the French and German retry phrasings, "one more attempt", checkpoint `max_retries`). The set was scored once on a
  first draft of the fixes and that output was seen. No trace or label was changed afterwards, and I made no fix
  aimed at a specific hold-out case (the one remaining false flag, H09, is left as is).
- Known defect, not corrected because the set is frozen: H09 emits `success: true` on the result whose output says
  `{"ok": false}`; the scorer follows the explicit flag, so H09 is counted as a false flag.
- Same author as the scorer fixes, and the hold-out wording was written by someone who had read the blind-set diagnosis.
  It is a smaller, fresher check, not independent evidence.

## Repackaging note (no content changes)

The set was first committed (`fc5d759`) as 30 files, `traces/H01.json` to `traces/H30.json`. To keep the review small
the traces were repackaged into one file, `traces.jsonl`: line N is trace `HNN` (H01 on line 1, H30 on line 30), compact JSON,
same keys, order and values. Nothing else changed in `labels.json`, the trace contents or the expected labels.

- `MANIFEST.sha256` is byte-for-byte the frozen manifest (its SHA-256 is still the `eb5a1b22...` value above) and still lists
  `traces/HNN.json`. `score.py --verify` re-serializes each JSONL line with `json.dumps(trace, indent=1, ensure_ascii=False) + "\n"`,
  which is how the original files were written, and checks that it matches the frozen per-file hash. All 30 hashes match.
- `build.py` now writes `traces.jsonl` and regenerates the identical `MANIFEST.sha256` and `labels.json`.
- Scores are unchanged by the repackaging (authorization 5/5 caught, 1/5 false flags; completion 5/5, 0/5; retry 5/5, 0/5).
