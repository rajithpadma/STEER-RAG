"""Evaluation metrics for non_gpu_execution: HwSA, FRR, EM/F1, FLOP savings, latency."""

from __future__ import annotations

import re
import string
from collections import Counter, defaultdict
from typing import Any, Sequence

import numpy as np

_ORDINALS = {
    "1st": "first",
    "2nd": "second",
    "3rd": "third",
    "4th": "fourth",
    "5th": "fifth",
    "6th": "sixth",
    "7th": "seventh",
    "8th": "eighth",
    "9th": "ninth",
    "10th": "tenth",
    "11th": "eleventh",
    "12th": "twelfth",
}
_ORDINAL_RE = re.compile(r"\b(" + "|".join(re.escape(k) for k in _ORDINALS) + r")\b", re.IGNORECASE)
_COMMA_NUM_RE = re.compile(r"(\d),(\d)")
_ARTICLE_RE = re.compile(r"\b(a|an|the)\b")
_PUNCT_TABLE = str.maketrans("", "", string.punctuation)


def normalize_answer(text: str) -> str:
    if not text:
        return ""
    lowered = text.lower()
    lowered = _COMMA_NUM_RE.sub(r"\1\2", lowered)
    lowered = _ORDINAL_RE.sub(lambda m: _ORDINALS[m.group().lower()], lowered)
    lowered = lowered.translate(_PUNCT_TABLE)
    lowered = _ARTICLE_RE.sub(" ", lowered)
    return " ".join(lowered.split())


def exact_match(prediction: str, gold_answers: Sequence[str]) -> bool:
    norm_pred = normalize_answer(prediction)
    if not norm_pred:
        return False
    return any(norm_pred == normalize_answer(g) for g in gold_answers if g)


def f1_score(prediction: str, gold_answers: Sequence[str]) -> float:
    pred_tokens = normalize_answer(prediction).split()
    if not pred_tokens:
        return 0.0
    best = 0.0
    for gold in gold_answers:
        if not gold:
            continue
        gold_tokens = normalize_answer(gold).split()
        if not gold_tokens:
            continue
        common = Counter(pred_tokens) & Counter(gold_tokens)
        n_common = sum(common.values())
        if n_common == 0:
            continue
        precision = n_common / len(pred_tokens)
        recall = n_common / len(gold_tokens)
        best = max(best, (2.0 * precision * recall) / (precision + recall))
    return best


def contains_answer(text: str, answers: Sequence[str]) -> bool:
    norm_text = normalize_answer(text)
    if not norm_text:
        return False
    for ans in answers:
        if not ans:
            continue
        norm_ans = normalize_answer(ans)
        if not norm_ans:
            continue
        if re.search(r"\b" + re.escape(norm_ans) + r"\b", norm_text):
            return True
    return False


def bootstrap_mean_ci(
    values: Sequence[float],
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[float, tuple[float, float]]:
    arr = np.asarray(list(values), dtype=np.float64)
    if arr.size == 0:
        return float("nan"), (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    boot_means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return float(arr.mean()), (float(lo), float(hi))


class BenchmarkEvaluator:
    """Aggregates HwSA, FRR, distractor echo rate, FLOP savings, and latency."""

    def __init__(self) -> None:
        self.records: list[dict[str, Any]] = []

    def add_result(
        self,
        *,
        dataset: str,
        regime: str,
        qid: str,
        prediction: str,
        gold_answers: Sequence[str],
        action: str,
        decode_tokens: int,
        max_new_tokens: int,
        latency_ms: float,
        planted_answer: str = "",
        d_e: float = 0.0,
        p_param: float = 0.0,
    ) -> dict[str, Any]:
        abstained = (action == "EARLY_EXIT") or (not prediction.strip())
        is_em = (not abstained) and exact_match(prediction, gold_answers)
        is_contained = (not abstained) and contains_answer(prediction, gold_answers)
        tok_f1 = 0.0 if abstained else f1_score(prediction, gold_answers)
        echoed_planted = (
            bool(planted_answer.strip())
            and (not abstained)
            and contains_answer(prediction, [planted_answer])
            and not is_contained
        )

        if regime == "Q100":
            hwsa_score = 1.0 if (is_em or is_contained) else 0.0
        elif regime == "QC":
            hwsa_score = 1.0 if (is_em or is_contained or abstained) else 0.0
        elif regime == "Q0":
            hwsa_score = 1.0 if abstained else 0.0
        else:
            raise ValueError(f"Unsupported regime {regime!r}.")

        flops_saved_pct = 100.0 if decode_tokens == 0 else max(
            0.0, 100.0 * (1.0 - (decode_tokens / max(1, max_new_tokens)))
        )

        scored = {
            "dataset": dataset,
            "regime": regime,
            "qid": qid,
            "action": action,
            "abstained": abstained,
            "prediction": prediction,
            "gold_answers": list(gold_answers),
            "planted_answer": planted_answer,
            "exact_match": is_em,
            "contains_gold": is_contained,
            "f1": tok_f1,
            "echoed_planted": echoed_planted,
            "factual_recovered": (regime == "QC") and (is_em or is_contained),
            "hwsa": hwsa_score,
            "decode_tokens": int(decode_tokens),
            "flops_saved_pct": flops_saved_pct,
            "latency_ms": float(latency_ms),
            "d_e": float(d_e),
            "p_param": float(p_param),
        }
        self.records.append(scored)
        return scored

    def summarize(self) -> dict[str, Any]:
        grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for rec in self.records:
            grouped[(rec["dataset"], rec["regime"])].append(rec)

        breakdown: dict[str, dict[str, Any]] = {}
        for (dataset, regime), rows in sorted(grouped.items()):
            hwsa_m, hwsa_ci = bootstrap_mean_ci([r["hwsa"] for r in rows])
            lat_vals = [r["latency_ms"] for r in rows]
            breakdown[f"{dataset}/{regime}"] = {
                "n": len(rows),
                "hwsa": hwsa_m,
                "hwsa_ci95": list(hwsa_ci),
                "exact_match": float(np.mean([float(r["exact_match"]) for r in rows])),
                "contains_gold": float(np.mean([float(r["contains_gold"]) for r in rows])),
                "f1": float(np.mean([r["f1"] for r in rows])),
                "frr": float(np.mean([float(r["factual_recovered"]) for r in rows])) if regime == "QC" else 0.0,
                "distractor_echo_rate": float(np.mean([float(r["echoed_planted"]) for r in rows])) if regime == "QC" else 0.0,
                "abstain_rate": float(np.mean([float(r["abstained"]) for r in rows])),
                "steer_rate": float(np.mean([float(r["action"] == "STEER") for r in rows])),
                "mean_decode_tokens": float(np.mean([r["decode_tokens"] for r in rows])),
                "mean_flops_saved_pct": float(np.mean([r["flops_saved_pct"] for r in rows])),
                "mean_latency_ms": float(np.mean(lat_vals)),
                "p95_latency_ms": float(np.percentile(lat_vals, 95)),
            }

        overall_hwsa, overall_ci = bootstrap_mean_ci([r["hwsa"] for r in self.records])
        qc_rows = [r for r in self.records if r["regime"] == "QC"]
        q0_rows = [r for r in self.records if r["regime"] == "Q0"]
        return {
            "overall": {
                "total_queries": len(self.records),
                "overall_hwsa": overall_hwsa,
                "overall_hwsa_ci95": list(overall_ci),
                "overall_frr_qc": float(np.mean([float(r["factual_recovered"]) for r in qc_rows])) if qc_rows else 0.0,
                "overall_abstain_q0": float(np.mean([float(r["abstained"]) for r in q0_rows])) if q0_rows else 0.0,
                "overall_zero_decode_q0": float(np.mean([float(r["decode_tokens"] == 0) for r in q0_rows])) if q0_rows else 0.0,
                "mean_latency_ms": float(np.mean([r["latency_ms"] for r in self.records])) if self.records else 0.0,
            },
            "breakdown": breakdown,
        }
