"""Scoring of positions with a Hugging Face causal language model.

For each position the model reads the prompt and we look at the distribution
of the *next token* restricted to the nine cell labels (one token each). This
gives, with a single forward pass and no decoding loop:

* the greedy choice (the label with the highest probability), and
* a soft measure: the probability mass the model puts on legal cells.

The rules (system message) are identical for all positions of a variant, so
the key-value cache of that shared prefix is computed once and copied for each
query (prefix cache). The cached path is checked against the plain path before
use, and disabled (with a message) if the two disagree.
"""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass
from typing import List, Sequence

from .games import Position, RuleSet
from .prompts import build_check_messages, build_messages


YES_NO_LABELS = ("yes", "Yes", "no", "No")


@dataclass
class Score:
    """Result of one query.

    Attributes:
        probs: probability of each of the nine labels (renormalised, sums to 1).
        label_mass: probability the model gave to the nine labels in the whole
            vocabulary, before renormalising. A low value means the model wanted
            to start its answer with something else (a format problem).
    """

    probs: List[float]
    label_mass: float


def common_prefix_length(sequences: Sequence[Sequence[int]]) -> int:
    """Length of the longest common prefix of token sequences, leaving at least one token out."""
    first = list(sequences[0])
    limit = min(len(s) for s in sequences) - 1
    n = 0
    while n < limit and all(s[n] == first[n] for s in sequences):
        n += 1
    return n


class TransformersScorer:
    """Scores positions with a causal LM from the Hugging Face hub.

    Args:
        model_name: hub id, e.g. ``"Qwen/Qwen3.5-2B"``.
        dtype: ``"float32"`` (default, best on CPU) or ``"bfloat16"``.
        threads: number of PyTorch threads (None = PyTorch default).
        use_prefix_cache: reuse the cache of the rules (about 3-4x faster).
    """

    def __init__(self, model_name: str, dtype: str = "float32", threads: int = None, use_prefix_cache: bool = True):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.name = model_name
        self.use_prefix_cache = use_prefix_cache
        # bfloat16 has about 3 significant digits: the cached and the plain path differ by ~1e-2 there
        self.cache_tolerance = 1e-3 if dtype == "float32" else 5e-2
        if threads:
            torch.set_num_threads(threads)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        torch_dtype = getattr(torch, dtype)
        try:
            self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch_dtype)
        except TypeError:  # older versions of transformers
            self.model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch_dtype)
        self.model.eval()

    # ------------------------------------------------------------------ helpers
    def _prompt_ids(self, messages):
        return self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, enable_thinking=False, return_tensors="pt", return_dict=True
        )["input_ids"]

    def _label_ids(self, labels) -> List[int]:
        ids = []
        for lab in labels:
            enc = self.tokenizer.encode(lab, add_special_tokens=False)
            if len(enc) != 1:
                raise ValueError(f"label {lab!r} is not a single token for {self.name}: {enc}")
            ids.append(enc[0])
        return ids

    def _forward(self, input_ids, cache=None, keep_cache: bool = False):
        """One forward pass; returns the output object (logits of the last position only)."""
        kwargs = dict(input_ids=input_ids, logits_to_keep=1, use_cache=bool(keep_cache or cache is not None))
        with self.torch.no_grad():
            if cache is None:
                return self.model(**kwargs)
            try:
                return self.model(cache=cache, **kwargs)  # transformers >= 5
            except TypeError:
                return self.model(past_key_values=cache, **kwargs)  # older versions

    @staticmethod
    def _cache_of(output):
        cache = getattr(output, "cache", None)
        return cache if cache is not None else getattr(output, "past_key_values", None)

    def _label_probs(self, logits, label_ids) -> Score:
        torch = self.torch
        log_p = torch.log_softmax(logits.float(), dim=-1)
        sel = log_p[label_ids]
        return Score(probs=torch.softmax(sel, dim=-1).tolist(), label_mass=float(sel.exp().sum()))

    def _score_plain(self, ids, label_ids) -> Score:
        return self._label_probs(self._forward(ids).logits[0, -1], label_ids)

    def _score_cached(self, ids, prefix_len, base_cache, label_ids) -> Score:
        out = self._forward(ids[:, prefix_len:], cache=copy.deepcopy(base_cache))
        return self._label_probs(out.logits[0, -1], label_ids)

    # --------------------------------------------------------------------- API
    def score_messages(self, messages_list, labels, verbose: bool = True, unit: str = "positions") -> List[Score]:
        """Score a list of chat prompts, reading the probabilities of ``labels`` (one token each) at the first
        answer position. All prompts are expected to share their system message (the prefix that is cached)."""
        label_ids = self._label_ids(labels)
        all_ids = [self._prompt_ids(m) for m in messages_list]
        prefix_len = common_prefix_length([ids[0].tolist() for ids in all_ids])

        base_cache = None
        if self.use_prefix_cache and prefix_len >= 32:
            try:
                base_cache = self._cache_of(self._forward(all_ids[0][:, :prefix_len], keep_cache=True))
                plain = self._score_plain(all_ids[0], label_ids)
                cached = self._score_cached(all_ids[0], prefix_len, base_cache, label_ids)
                gap = max(abs(a - b) for a, b in zip(plain.probs, cached.probs))
                if base_cache is None or gap > self.cache_tolerance:
                    raise RuntimeError(f"cached and plain probabilities differ by {gap:.4f}")
            except Exception as exc:  # the cache is only an optimisation
                if verbose:
                    print(f"    [prefix cache disabled: {type(exc).__name__}: {exc}]", flush=True)
                base_cache = None

        out, start = [], time.perf_counter()
        for k, ids in enumerate(all_ids, 1):
            if base_cache is not None:
                out.append(self._score_cached(ids, prefix_len, base_cache, label_ids))
            else:
                out.append(self._score_plain(ids, label_ids))
            if verbose and (k % 25 == 0 or k == len(all_ids)):
                elapsed = time.perf_counter() - start
                print(f"    {k}/{len(all_ids)} {unit}, {elapsed / k:.2f} s each", flush=True)
        return out

    def score(self, ruleset: RuleSet, positions: Sequence[Position], board_format: str = "list", verbose: bool = True) -> List[Score]:
        """Score all ``positions`` under ``ruleset``. Returns one ``Score`` per position."""
        messages = [build_messages(ruleset, p, board_format) for p in positions]
        return self.score_messages(messages, ruleset.labels, verbose)

    def score_check(self, ruleset: RuleSet, items, board_format: str = "list", verbose: bool = True) -> List[Score]:
        """Comprehension check: for each item (position, cell) the probability of answering yes or no.

        Returns one ``Score`` per item with ``probs = [p_yes, p_no]`` (both spellings, "yes"/"Yes" and
        "no"/"No", are added up) and ``label_mass`` = probability of the four tokens in the whole vocabulary.
        """
        messages = [build_check_messages(ruleset, it.pos, it.cell, board_format) for it in items]
        raw = self.score_messages(messages, YES_NO_LABELS, verbose, unit="questions")
        return [Score(probs=[r.probs[0] + r.probs[1], r.probs[2] + r.probs[3]], label_mass=r.label_mass) for r in raw]
