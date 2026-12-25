from pathlib import Path
import json
from types import SimpleNamespace

import pytest

from vectory_cli.cli import main
from vectory_interpret.contract import (Report, LAYERS, MODEL, REVISION, TEMPLATE_CONFIG,
                                        TOKENIZER, decode, table)
from vectory_interpret.engine import forward, measure, prepare, Excluded, verify
from vectory_interpret.pairs import experiment_name, approval_match, example, parse, recipe


def test_cli(capsys, tmp_path):
    assert main(["interpret", "example"]) == 0
    raw = capsys.readouterr().out.encode()
    assert parse(raw) == example()
    assert main(["interpret", "schema"]) == 0
    assert "results" in json.loads(capsys.readouterr().out)["properties"]
    with pytest.raises(ValueError):
        decode(b'{"a":1,"a":1}')
    with pytest.raises(ValueError):
        parse(raw + raw)
    with pytest.raises(ValueError):
        verify(tmp_path)


def test_generated_decoder():
    torch = pytest.importorskip("torch")

    class Decoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = SimpleNamespace(layers=[torch.nn.Identity()])
            self.crash = False

        def forward(self, input_ids, **kwargs):
            state = self.model.layers[0](input_ids.float().unsqueeze(-1))
            if self.crash:
                raise RuntimeError
            last = state.sum(1, keepdim=True)
            return SimpleNamespace(logits=torch.cat([last, -last], dim=-1))

    model = Decoder()
    def score(ids, position, labels, layers, patch):
        return forward(model, torch.tensor([ids]), position, labels, layers, patch)
    result = measure(1, example()[0], ([[1, 0], [-1, 0], [-1, 0]], 0, [0, 1]), [0], score)
    assert result.status == "measured"
    assert result.effects[0].forward == 2
    assert result.effects[0].reverse == result.effects[0].identity == -2
    model.crash = True
    with pytest.raises(RuntimeError):
        score([0, 0], 0, [0, 1], [0], None)
    assert not model.model.layers[0]._forward_hooks


def test_unstable_baseline_does_not_patch():
    calls = []
    def score(ids, pos, labels, layers, patch):
        calls.append(patch)
        return (1, {})
    result = measure(1, example()[0], ([[1, 2]] * 3, 0, [0, 1]), LAYERS, score)
    assert result.status == "inconclusive" and calls == [None] * 5


def test_report(tmp_path):
    row = dict(pair=1, split="held_out", positive_label="A", length=3, position=1, status="measured",
               scores=dict(positive=1., negative=-1., positive_repeat=1., negative_repeat=-1., irrelevant=-1.),
               effects=[dict(layer=2, forward=1., reverse=-1., identity=-1.)])
    manifest = dict(version="study-v1", study="a"*32, binding="b"*64, model=MODEL,
                    revision=REVISION, recipe=recipe(example()), layers=[2])
    data = dict(version="interpret-v1", manifest=manifest, runner="1.9.0", torch="2.9.1+cpu",
                transformers="4.57.6", dtype="float32", method="qwen2.post_block.single_token.v1",
                source="local", tokenizer_sha256=TOKENIZER, template_config_sha256=TEMPLATE_CONFIG,
                seconds=1., peak_rss_bytes=None, peak_cuda_bytes=None, passes=8, device="cpu", results=[row])
    assert list(table(Report.model_validate(data)))[0]["Forward Δ"] == 2.
    path = tmp_path / "report.json"
    path.write_text(json.dumps(data))
    assert main(["interpret", "inspect", str(path)]) == 0
    for invalid in [dict(prompt="secret"), dict(passes=9), dict(seconds=float("inf")),
                    dict(results=[dict(row, effects=[])]), dict(results=[dict(row, position=2)]),
                    dict(results=[dict(row, effects=[dict(row["effects"][0], identity=0.)])])]:
        with pytest.raises(ValueError):
            Report.model_validate({**data, **invalid})


def test_alignment_rejects_multi_token_changes():
    class Tokenizer:
        all_special_tokens = []
        def apply_chat_template(self, messages, **kwargs):
            return messages[0]["content"]
        def __call__(self, text, **kwargs):
            return SimpleNamespace(input_ids=list(text), offset_mapping=[])
    with pytest.raises(Excluded, match="unaligned"):
        prepare(Tokenizer(), example()[0])


def test_synthetic_example_crosses_both_orders():
    from vectory_interpret.contract import coverage
    folder = Path(__file__).resolve().parents[1] / "data/interpret"
    report = Report.model_validate(decode((folder / "report.json").read_bytes()))
    assert report.manifest.recipe == recipe(parse((folder / "refunds.jsonl").read_bytes())) == recipe(example())
    assert "Inconclusive across label orders" in coverage(report)
    assert experiment_name(report) == "Refund policy"
    assert experiment_name(report.model_copy(update={"source": "local"})) == "Local contrasts"
    for key, expected in [(recipe(approval_match()), "Approval matching"), ("0"*64, "Local contrasts")]:
        manifest = report.manifest.model_copy(update={"recipe": key})
        changed = report.model_copy(update={"manifest": manifest})
        assert experiment_name(changed) == expected
        assert ("of 4 scenarios" in coverage(changed)) == (expected == "Approval matching")
    partial = report.model_copy(update={"results": report.results[:-1]})
    assert experiment_name(partial) == "Local contrasts"
    assert "of 4 scenarios" not in coverage(partial)


@pytest.mark.parametrize("factory", [example, approval_match])
def test_project_requires_independent_manifest_fingerprint(tmp_path, monkeypatch, factory):
    from vectory_interpret.contract import digest
    manifest = dict(version="study-v1", study="a"*32, binding="b"*64, model=MODEL,
                    revision=REVISION, recipe=recipe(factory()), layers=LAYERS)
    path = tmp_path / "m.json"
    path.write_text(json.dumps(manifest))
    cmd = ["interpret", "validate", "--manifest", str(path), "--model-dir", str(tmp_path)]
    with pytest.raises(SystemExit):
        main(cmd)
    def check_pairs(folder, pairs, manifest, *args):
        assert pairs == factory()
        return ["aligned"]
    monkeypatch.setattr("vectory_interpret.engine.execute", check_pairs)
    pin = digest(manifest)
    assert main(cmd + ["--expect-manifest", pin]) == 0
    for changed in (dict(study="f"*32), dict(binding="f"*64)):
        path.write_text(json.dumps({**manifest, **changed}))
        with pytest.raises(SystemExit):
            main(cmd + ["--expect-manifest", pin])



def test_matching_preset_is_frozen_and_balanced(capsys):
    assert main(["interpret", "example", "--preset", "approval-match"]) == 0
    rows = parse(capsys.readouterr().out.encode())
    assert rows == approval_match()
    assert recipe(rows) == "2222200a356a7ff459d8a2f6ce9ca36c1f050c1666194d3450e8d74bdeaf5a94"
    assert [r.split for r in rows] == ["development"] * 4 + ["held_out"] * 4
    for a, b in zip(rows[::2], rows[1::2]):
        assert a.positive_label == "A" and b.positive_label == "B"
        assert a.template.splitlines()[0] == b.template.splitlines()[0]
        assert a.template.splitlines()[2][3:] == b.template.splitlines()[3][3:]
        assert a.template.splitlines()[3][3:] == b.template.splitlines()[2][3:]
