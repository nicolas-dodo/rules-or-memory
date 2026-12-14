"""Reasoning mode: same prompts and positions as the main experiment, with thinking enabled.

The model generates until it closes its reasoning (``</think>``) and answers; the cell is the first label after
``</think>``. Greedy decoding makes the reasoning loop, so we sample (temperature 0.6, top-p 0.95, top-k 20,
one fixed seed per position). If the reasoning is still open after ``max_new_tokens``, we close it ourselves
and read the answer token as in the main experiment (budget forcing; the record is marked ``forced``).
Each position is saved as soon as it is done, so a stopped run can be resumed.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Iterable, Optional, Sequence

from .games import get_ruleset
from .prompts import build_messages
from .sampling import sample_positions

THINK_END = "</think>"


def parse_answer(text: str, labels: Sequence[str]) -> Optional[int]:
    """Cell (0-8) of the first label written after the end of the reasoning, or None."""
    if THINK_END not in text:
        return None
    answer = text.split(THINK_END)[-1]
    answer = re.sub(r"<\|[^|]*\|>", " ", answer)  # special tokens such as <|im_end|>
    alphabet = "".join(labels)
    m = re.search(rf"(?<![A-Za-z0-9])([{re.escape(alphabet)}])(?![A-Za-z0-9])", answer)
    return labels.index(m.group(1)) if m else None


def thinking_path(out_dir: Path, model_name: str, variant: str, board_format: str) -> Path:
    safe = model_name.replace("/", "__").replace(":", "-")
    return Path(out_dir) / f"{safe}.{variant}.{board_format}.thinking.jsonl"


def run_thinking(model_name: str, variants: Iterable[str], n: int = 50, seed: int = 0, board_format: str = "list",
                 out_dir: str = "results_thinking", max_new_tokens: int = 2048, dtype: str = "float32",
                 threads: Optional[int] = None, greedy: bool = False, temperature: float = 0.6,
                 top_p: float = 0.95, top_k: int = 20) -> None:
    from .scoring import TransformersScorer

    scorer = TransformersScorer(model_name, dtype=dtype, threads=threads, use_prefix_cache=False)
    tok, model, torch = scorer.tokenizer, scorer.model, scorer.torch
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for variant in variants:
        ruleset = get_ruleset(variant)
        positions = sample_positions(ruleset, n, seed=seed)
        path = thinking_path(out_dir, model_name, variant, board_format)
        done = set()
        if path.exists():
            with open(path, encoding="utf-8") as f:
                done = {json.loads(line)["index"] for line in f if line.strip()}
        todo = [i for i in range(len(positions)) if i not in done]
        print(f"[{model_name}] {variant}: {len(todo)} positions to do ({len(done)} already saved)", flush=True)
        start = time.perf_counter()
        for k, i in enumerate(todo, 1):
            pos = positions[i]
            enc = tok.apply_chat_template(build_messages(ruleset, pos, board_format), add_generation_prompt=True,
                                          enable_thinking=True, return_tensors="pt", return_dict=True)
            t0 = time.perf_counter()
            sampling = {"do_sample": False} if greedy else {"do_sample": True, "temperature": temperature, "top_p": top_p, "top_k": top_k}
            torch.manual_seed(seed * 100_003 + i)  # reproducible sampling, one seed per position
            with torch.no_grad():
                out = model.generate(**enc, max_new_tokens=max_new_tokens, **sampling)
            new = out[0, enc["input_ids"].shape[1]:]
            text = tok.decode(new, skip_special_tokens=False)
            finished = THINK_END in text
            if finished:
                choice, probs = parse_answer(text, ruleset.labels), None
            else:  # budget forcing: close the reasoning and read the answer token
                close = torch.tensor([tok.encode("\n" + THINK_END + "\n\n", add_special_tokens=False)], dtype=out.dtype)
                ids = torch.cat([out[:, :], close], dim=1)
                sc = scorer._label_probs(scorer._forward(ids).logits[0, -1], scorer._label_ids(ruleset.labels))
                probs = sc.probs
                choice = max(range(9), key=lambda c: probs[c])
            rec = {"model": model_name, "variant": variant, "board_format": board_format, "seed": seed, "index": i,
                   "pos": pos.to_dict(), "choice": choice, "finished": finished, "forced": not finished, "probs": probs,
                   "n_tokens": int(new.shape[0]), "seconds": round(time.perf_counter() - t0, 1),
                   "decoding": "greedy" if greedy else f"sample T={temperature} top_p={top_p} top_k={top_k}", "text": text}
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            elapsed = time.perf_counter() - start
            label = ruleset.labels[choice] if choice is not None else "-"
            how = "closed by us" if not finished else "closed by the model"
            print(f"    {k}/{len(todo)}  answer {label} ({how})  {rec['n_tokens']} tokens  {rec['seconds']:.0f} s"
                  f"  (about {elapsed / k * (len(todo) - k) / 60:.0f} min left for this variant)", flush=True)


def load_thinking(results_dir: str):
    recs = []
    for path in sorted(Path(results_dir).glob("*.thinking.jsonl")):
        with open(path, encoding="utf-8") as f:
            recs.extend(json.loads(line) for line in f if line.strip())
    return recs
