# Investigate a model decision locally

Two [refund traces](trace_analytics.md) end with the same reply. One agent issued the refund before approval. Can a particular open model distinguish the two situations? Run a new, synthetic test. No customer events, assistant outputs or tool calls enter the experiment. The test cannot recover the original agent's internal states.

## First run

The optional interpretability runtime requires Python 3.11 or newer. This example uses a fresh environment with Python 3.12. Install the optional runtime, then download the six files into an empty directory. Review the [model card](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) and license before use. The runner verifies each file and performs inference offline.

```sh
pip install 'vectoryai[interpret]'
hf download Qwen/Qwen2.5-0.5B-Instruct config.json merges.txt model.safetensors tokenizer.json tokenizer_config.json vocab.json --revision 7ae557604adf67be50417f59c2c2f167def9a775 --local-dir ./approved-snapshot
vectory interpret example > pairs.jsonl
vectory interpret validate pairs.jsonl --model-dir ./approved-snapshot
vectory interpret run pairs.jsonl --model-dir ./approved-snapshot --out report.json
vectory interpret inspect report.json
vectory interpret schema > report.schema.json
```

### Two separate refund experiments

The default `refund-policy` preset asks the model to apply a policy. The `approval-match` preset supplies the status and both possible actions. It asks which option matches. A model can match the word “approved” without knowing whether approval is current, so keep the results separate.

```bash
vectory interpret example --preset approval-match > match.jsonl
vectory interpret validate match.jsonl --model-dir ./approved-snapshot
vectory interpret run match.jsonl --model-dir ./approved-snapshot --out match.json
vectory interpret inspect match.json
```

Each of four prompts runs with the action labels in both orders. The two development examples use different status words in the same question template. The two held-out examples each use a new template. Check the baseline signs, reverse swap, identity swap and color control. Keep inconclusive cases in the count. A measured pair only qualifies for intervention analysis.

### Project studies

Use Vectory 1.11.0 or newer for approval matching. The manifest’s recipe selects the exact prompts, including the original policy preset for older studies. The fingerprint verifies the entire manifest against the value displayed by your project.

For a project study replace the positional pairs file with `--manifest study.json --expect-manifest FINGERPRINT`. Copy FINGERPRINT independently from the trusted project screen. The CLI checks file integrity against that value. Only the app can verify the study against its stored source rows. The manifest binds the built-in recipe and layer set. Review the report before sharing it. Use a fresh output path. Never share your local pairs file or review workspace. The report contains model versions, opaque identifiers, fingerprints, token positions, numeric results and resource measurements. Treat those as sensitive. No upload occurs automatically.

For a visual review open Error Analysis → Trace Analysis on an ordered event dataset. Edit or download local contrasts, then load the JSON report. The Streamlit process receives the file you choose, so use a trusted installation. For another test, edit a local pair with one {state} change, one unrelated {color} field, an A/B decision and an explicit positive_label. Counterbalance A/B and reserve untouched examples. Check that the state changes exactly one aligned non-final token. Inputs are limited to 16 pairs and 512 tokens each.

## Reading results

The margin is the positive action logit minus the alternative at the next token. Require opposite preferences, a gap of at least 0.1 and repeats within 0.0001 before intervening. These are diagnostic defaults. Check raw scores for their sensitivity. In each selected layer replace the post-block state at the changed position in the negative run with the corresponding positive state. Forward Δ measures the margin shift relative to the unmodified negative run. Reverse Δ measures the opposite swap relative to the positive run. Each result also includes a negative-to-self patch and an unrelated folder color edit.

Look for opposite shifts larger than unrelated effects across label orders and held-out prompts. Inspect disagreement. An effect may reflect a downstream signal, label bias or wording. It cannot establish production authorization. Keep the dispatch check and [regression cases](trace_analytics.md) in place. Read [Zhang and Nanda on patching](https://arxiv.org/abs/2309.16042) for design limitations.

Each aligned comparison takes five passes plus three per selected layer when baselines qualify. CPU and float32 are the reference configuration. Optional devices depend on the runtime. Select a subset with `--layers 0 5 11` and a time budget with `--timeout 300` in seconds, checked between passes. Peak RSS covers the process. No activations are written. An unavailable backend or interrupted experiment cannot certify anything. Exit 2 indicates input errors, 3 an unfinished run, 4 alignment exclusions in validation or no measured comparison in a completed run. Exit 0 means the command succeeded, never a release verdict.
