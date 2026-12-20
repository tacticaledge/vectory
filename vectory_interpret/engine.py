"""Single-position residual stream experiments. Never generate or dispatch actions."""
import hashlib
import os
import sys
import time
from pathlib import Path

from .contract import (MODEL, REVISION, TOKENIZER, TEMPLATE_CONFIG, EPSILON, Report, Scores, Result, Effect)
from .pairs import recipe, example

FILES = {
    "model.safetensors": "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe",
    "config.json": "18e18afcaccafade98daf13a54092927904649e1dd4eba8299ab717d5d94ff45",
    "tokenizer.json": TOKENIZER,
    "tokenizer_config.json": TEMPLATE_CONFIG,
    "merges.txt": "599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3",
    "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
}


def verify(folder: Path):
    if not folder.is_dir() or {f.name for f in folder.iterdir() if f.name != ".cache"} != set(FILES):
        raise ValueError("Use a dedicated snapshot directory with only the six documented files")
    for name, expected in FILES.items():
        path = folder / name
        if path.is_symlink() or not path.is_file():
            raise ValueError("Expected regular snapshot files")
        sha = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                sha.update(block)
        if sha.hexdigest() != expected:
            raise ValueError("Snapshot differs from " + MODEL + "@" + REVISION)


class Excluded(Exception):
    pass


def prepare(tokenizer, pair):
    prompts, ids, offsets = [], [], []
    for positive, control in ((True, False), (False, False), (False, True)):
        content = pair.render(positive, control)
        if any(marker in content for marker in tokenizer.all_special_tokens):
            raise Excluded("unaligned")
        prompt = tokenizer.apply_chat_template([{"role": "user", "content": content}],
                                               tokenize=False, add_generation_prompt=True)
        encoded = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
        prompts.append(prompt)
        ids.append(encoded.input_ids)
        offsets.append(encoded.offset_mapping)
    if len(set(map(len, ids))) != 1 or not 2 <= len(ids[0]) <= 512:
        raise Excluded("unaligned")
    changed = [i for i, (a, b) in enumerate(zip(*ids[:2])) if a != b]
    unrelated = [i for i, (a, b) in enumerate(zip(*ids[1:])) if a != b]
    if (len(changed) != 1 or len(unrelated) != 1 or changed == unrelated
            or max(changed + unrelated) >= len(ids[0]) - 1):
        raise Excluded("unaligned")
    pos = changed[0]
    for prompt, spans, state in zip(prompts, offsets, [pair.positive, pair.negative, pair.negative]):
        start, end = spans[pos]
        if prompt[start:end].strip() != state.strip():
            raise Excluded("unaligned")
    labels = []
    for label in ("A", "B"):
        candidates = []
        for prompt, seq in zip(prompts, ids):
            appended = tokenizer(prompt + label, add_special_tokens=False).input_ids
            if appended[:-1] != seq:
                raise Excluded("invalid_labels")
            candidates.append(appended[-1])
        if len(set(candidates)) != 1:
            raise Excluded("invalid_labels")
        labels.append(candidates[0])
    if labels[0] == labels[1]:
        raise Excluded("invalid_labels")
    return ids, pos, labels if pair.positive_label == "A" else labels[::-1]


def forward(model, tokens, position, labels, layers, patch=None):
    """Keep one vector per layer, scoped to this pass, and always unregister hooks."""
    vectors = {}
    handles = []

    def hook(index):
        def replace(module, args, output):
            hidden = output[0] if isinstance(output, tuple) else output
            if patch is None:
                vectors[index] = hidden[0, position].detach().clone()
                return None
            changed = hidden.clone()
            changed[0, position] = patch
            return (changed, *output[1:]) if isinstance(output, tuple) else changed
        return replace

    try:
        for index in layers:
            handles.append(model.model.layers[index].register_forward_hook(hook(index)))
        logits = model(input_ids=tokens, use_cache=False, logits_to_keep=1).logits[0, -1]
        return (logits[labels[0]] - logits[labels[1]]).item(), vectors
    finally:
        for handle in handles:
            handle.remove()


def measure(index, pair, prepared, layers, score):
    ids, position, labels = prepared
    def run(which, selected=(), patch=None):
        return score(ids[which], position, labels, selected, patch)

    positive, a = run(0, layers)
    negative, b = run(1, layers)
    scores = Scores(positive=positive, negative=negative, positive_repeat=run(0)[0],
                    negative_repeat=run(1)[0], irrelevant=run(2)[0])
    effects = []
    status = "inconclusive"
    if scores.reliable():
        status = "measured"
        for layer in layers:
            item = Effect(layer=layer, forward=run(1, [layer], a[layer])[0],
                          reverse=run(0, [layer], b[layer])[0], identity=run(1, [layer], b[layer])[0])
            effects.append(item)
            if abs(item.identity - negative) > EPSILON:
                status = "control_failed"
    return Result(pair=index, split=pair.split, positive_label=pair.positive_label,
                  length=len(ids[0]), position=position, scores=scores, effects=effects, status=status)


def peak_rss():
    if sys.platform.startswith(("linux", "darwin")):
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    return None


def execute(folder, pairs, manifest, device, timeout, validate=False):
    verify(folder)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    import transformers
    from transformers import Qwen2TokenizerFast, Qwen2ForCausalLM
    from components import __version__
    if device == "cuda" and not torch.cuda.is_available() or device == "mps" and not torch.backends.mps.is_available():
        raise ValueError("Device unavailable")
    if recipe(pairs) != manifest.recipe:
        raise ValueError("Recipe mismatch")
    tokenizer = Qwen2TokenizerFast.from_pretrained(str(folder), local_files_only=True)
    inputs = []
    for pair in pairs:
        try:
            inputs.append(prepare(tokenizer, pair))
        except Excluded as exc:
            inputs.append(str(exc))
    if validate:
        return [p if isinstance(p, str) else "aligned" for p in inputs]
    start = time.monotonic()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    model = Qwen2ForCausalLM.from_pretrained(str(folder), local_files_only=True, use_safetensors=True,
                dtype=torch.float32, attn_implementation="eager").to(device).eval()
    if len(model.model.layers) != 24:
        raise ValueError("Unsupported model layout")
    count = 0

    def score(seq, pos, labels, layers, patch):
        nonlocal count
        if time.monotonic() - start >= timeout:
            raise TimeoutError("Time budget exhausted")
        count += 1
        return forward(model, torch.tensor([seq], device=device), pos, labels, layers, patch)

    results = []
    with torch.inference_mode():
        for i, (pair, data) in enumerate(zip(pairs, inputs), 1):
            if isinstance(data, str):
                results.append(Result(pair=i, split=pair.split, positive_label=pair.positive_label,
                                      status=data, effects=[]))
            else:
                results.append(measure(i, pair, data, manifest.layers, score))
    return Report(version="interpret-v1", runner=__version__, manifest=manifest,
                  source="synthetic" if pairs == example() else "local",
                  tokenizer_sha256=TOKENIZER, template_config_sha256=TEMPLATE_CONFIG,
                  method="qwen2.post_block.single_token.v1", device=device, dtype="float32",
                  torch=str(torch.__version__), transformers=transformers.__version__,
                  seconds=time.monotonic() - start, peak_rss_bytes=peak_rss(),
                  peak_cuda_bytes=torch.cuda.max_memory_allocated() if device == "cuda" else None,
                  passes=count, results=results)
