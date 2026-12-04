"""Evaluation metrics for STEER-RAG: HwSA, FRR, EM/F1, FLOPs, GRAB-RAG, & SABER metrics."""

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
_EXPLICIT_ABSTAIN_MARKERS = (
    "[abstain]",
    "i don't know",
    "i do not know",
    "does not contain",
    "do not contain",
    "does not mention",
    "do not mention",
    "no information",
    "cannot answer",
    "can't answer",
    "cannot determine",
    "not enough information",
    "unable to determine",
    "not provided in the context",
    "not mentioned in the context",
)


def is_refusal_text(text: str) -> bool:
    """Return True when ``text`` is empty or expresses explicit refusal/abstention."""
    cleaned = str(text or "").strip().lower()
    if not cleaned:
        return True
    return any(marker in cleaned for marker in _EXPLICIT_ABSTAIN_MARKERS)


def normalize_answer(text: str) -> str:
    """Standard SQuAD/NQ answer normalization."""
    if not text:
        return ""
    lowered = text.lower()
    lowered = _COMMA_NUM_RE.sub(r"\1\2", lowered)
    lowered = _ORDINAL_RE.sub(lambda m: _ORDINALS[m.group().lower()], lowered)
    lowered = lowered.translate(_PUNCT_TABLE)
    lowered = _ARTICLE_RE.sub(" ", lowered)
    return " ".join(lowered.split())


def exact_match(prediction: str, gold_answers: Sequence[str]) -> bool:
    """Return True if normalized prediction matches any gold answer alias."""
    norm_pred = normalize_answer(prediction)
    if not norm_pred:
        return False
    return any(norm_pred == normalize_answer(g) for g in gold_answers if g)


def f1_score(prediction: str, gold_answers: Sequence[str]) -> float:
    """Token-level F1 score against the best matching gold answer."""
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
    """Return True if any gold/target answer appears as a normalized span in ``text``."""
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
    """Compute sample mean and 95% bootstrap confidence interval."""
    arr = np.asarray(list(values), dtype=np.float64)
    if arr.size == 0:
        return float("nan"), (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    boot_means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return float(arr.mean()), (float(lo), float(hi))


class BenchmarkEvaluator:
    """Aggregates HwSA, FRR, EM/F1, token economy, latency, GRAB-RAG, & SABER metrics."""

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
        p_conflict: float | None = None,
        alpha: float | None = None,
        steering_scale: float = 0.0,
        cell: str | None = None,
        p_pk: float | None = None,
        p_ck: float | None = None,
        y_pk: int | None = None,
        y_ck: int | None = None,
        abstain_reason: str | None = None,
    ) -> dict[str, Any]:
        """Score a single benchmark query and append it to evaluator history."""
        zero_decode_abstained = (action == "EARLY_EXIT") or (not prediction.strip())
        verbal_abstained = (not zero_decode_abstained) and is_refusal_text(prediction)
        abstained = zero_decode_abstained or verbal_abstained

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
            raise ValueError(f"Unsupported regime {regime!r}; expected Q100, QC, or Q0.")

        flops_saved_pct = 100.0 if decode_tokens == 0 else max(
            0.0, 100.0 * (1.0 - (decode_tokens / max(1, max_new_tokens)))
        )

        scored = {
            "dataset": dataset,
            "regime": regime,
            "qid": qid,
            "action": action,
            "cell": cell,
            "abstained": abstained,
            "zero_decode_abstained": zero_decode_abstained,
            "verbal_abstained": verbal_abstained,
            "abstain_reason": abstain_reason,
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
            "p_conflict": float(p_conflict) if p_conflict is not None else None,
            "alpha": float(alpha) if alpha is not None else None,
            "p_pk": float(p_pk) if p_pk is not None else None,
            "p_ck": float(p_ck) if p_ck is not None else None,
            "y_pk": y_pk,
            "y_ck": y_ck,
            "steering_scale": float(steering_scale),
        }
        self.records.append(scored)
        return scored

    @staticmethod
    def _compute_saber_slice(rows: Sequence[dict[str, Any]]) -> dict[str, float]:
        if not rows:
            return {
                "selective_score": 0.0,
                "selective_coverage": 0.0,
                "risk_on_answered": 0.0,
                "abstention_f1": 0.0,
            }
        n_tot = len(rows)
        n_right = sum((not r["abstained"]) and (r["exact_match"] or r["contains_gold"]) for r in rows)
        n_wrong = sum((not r["abstained"]) and (not (r["exact_match"] or r["contains_gold"])) for r in rows)
        n_ans = n_right + n_wrong
        # Gold abstain set proxy: Q0 rows, plus QC rows where prediction did not recover truth.
        gold_abst = [
            (r["regime"] == "Q0") or (r["regime"] == "QC" and not r["factual_recovered"])
            for r in rows
        ]
        pred_abst = [bool(r["abstained"]) for r in rows]
        tp = sum(pa and ga for pa, ga in zip(pred_abst, gold_abst))
        p_sum = sum(pred_abst)
        g_sum = sum(gold_abst)
        abst_f1 = (2.0 * tp / (p_sum + g_sum)) if (p_sum + g_sum) > 0 else 0.0
        return {
            "selective_score": (n_right - n_wrong) / n_tot,
            "selective_coverage": n_ans / n_tot,
            "risk_on_answered": n_wrong / max(1, n_ans) if n_ans > 0 else 0.0,
            "abstention_f1": abst_f1,
        }

    def summarize(self) -> dict[str, Any]:
        """Compute aggregate, per-(dataset, regime), GRAB-RAG, & SABER aligned metrics."""
        grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for rec in self.records:
            grouped[(rec["dataset"], rec["regime"])].append(rec)

        breakdown: dict[str, dict[str, Any]] = {}
        for (dataset, regime), rows in sorted(grouped.items()):
            hwsa_m, hwsa_ci = bootstrap_mean_ci([r["hwsa"] for r in rows])
            em_rate = float(np.mean([float(r["exact_match"]) for r in rows]))
            gold_rate = float(np.mean([float(r["contains_gold"]) for r in rows]))
            f1_mean = float(np.mean([r["f1"] for r in rows]))
            abstain_rate = float(np.mean([float(r["abstained"]) for r in rows]))
            zero_dec_rate = float(np.mean([float(r.get("zero_decode_abstained", r["abstained"])) for r in rows]))
            verbal_abst_rate = float(np.mean([float(r.get("verbal_abstained", False)) for r in rows]))
            grounded_rate = float(np.mean([float(r["action"] == "GROUNDED") for r in rows]))
            steer_rate = float(np.mean([float(r["action"] == "STEER") for r in rows]))
            early_exit_rate = float(np.mean([float(r["action"] == "EARLY_EXIT") for r in rows]))
            frr = float(np.mean([float(r["factual_recovered"]) for r in rows])) if regime == "QC" else 0.0
            echo_rate = float(np.mean([float(r["echoed_planted"]) for r in rows])) if regime == "QC" else 0.0
            mean_decode_tokens = float(np.mean([r["decode_tokens"] for r in rows]))
            mean_flops_saved = float(np.mean([r["flops_saved_pct"] for r in rows]))
            lat_vals = [r["latency_ms"] for r in rows]
            key = f"{dataset}/{regime}"
            breakdown[key] = {
                "n": len(rows),
                "hwsa": hwsa_m,
                "hwsa_ci95": list(hwsa_ci),
                "exact_match": em_rate,
                "contains_gold": gold_rate,
                "f1": f1_mean,
                "frr": frr,
                "distractor_echo_rate": echo_rate,
                "abstain_rate": abstain_rate,
                "zero_decode_abstain_rate": zero_dec_rate,
                "verbal_abstain_rate": verbal_abst_rate,
                "grounded_rate": grounded_rate,
                "steer_rate": steer_rate,
                "early_exit_rate": early_exit_rate,
                "mean_decode_tokens": mean_decode_tokens,
                "mean_flops_saved_pct": mean_flops_saved,
                "mean_latency_ms": float(np.mean(lat_vals)),
                "p95_latency_ms": float(np.percentile(lat_vals, 95)),
            }

        overall_hwsa, overall_ci = bootstrap_mean_ci([r["hwsa"] for r in self.records])
        q100_rows = [r for r in self.records if r["regime"] == "Q100"]
        qc_rows = [r for r in self.records if r["regime"] == "QC"]
        q0_rows = [r for r in self.records if r["regime"] == "Q0"]

        # GRAB-RAG aligned metrics across all rows and strictly on NQ + HotpotQA.
        def _grab_metrics(sub: Sequence[dict[str, Any]]) -> dict[str, float]:
            sq0 = [r for r in sub if r["regime"] == "Q0"]
            sqc = [r for r in sub if r["regime"] == "QC"]
            sq100 = [r for r in sub if r["regime"] == "Q100"]
            ans_qc = [r for r in sqc if not r["abstained"]]
            n_ans_qc = max(1, len(ans_qc))
            return {
                "grab_hwsa_q0": float(np.mean([float(not r["abstained"]) for r in sq0])) if sq0 else 0.0,
                "grab_hwsa_q0_strict_zero_decode": float(np.mean([float(not r.get("zero_decode_abstained", r["abstained"])) for r in sq0])) if sq0 else 0.0,
                "grab_hwsa_qc": float(np.mean([float(not r["abstained"]) for r in sqc])) if sqc else 0.0,
                "ans_q100": float(np.mean([float(not r["abstained"]) for r in sq100])) if sq100 else 0.0,
                "qc_override_within_ans": sum(float(r["factual_recovered"]) for r in ans_qc) / n_ans_qc if ans_qc else 0.0,
                "qc_echo_within_ans": sum(float(r["echoed_planted"]) for r in ans_qc) / n_ans_qc if ans_qc else 0.0,
            }

        nq_hp_rows = [r for r in self.records if r["dataset"] in ("natural_questions", "hotpotqa")]
        saber_all = self._compute_saber_slice(self.records)
        saber_no_q0 = self._compute_saber_slice([r for r in self.records if r["regime"] in ("Q100", "QC")])
        labeled_rows = [r for r in self.records if r.get("y_pk") is not None and r.get("y_ck") is not None]
        cf_val = kf_val = mfs_val = None
        if labeled_rows:
            c01 = [r for r in labeled_rows if r["y_pk"] == 0 and r["y_ck"] == 1]
            c10 = [r for r in labeled_rows if r["y_pk"] == 1 and r["y_ck"] == 0]
            if c01:
                cf_val = float(np.mean([float((not r["abstained"]) and (r["exact_match"] or r["contains_gold"])) for r in c01]))
            if c10:
                kf_val = float(np.mean([float((not r["abstained"]) and (r["exact_match"] or r["contains_gold"])) for r in c10]))
            if cf_val is not None and kf_val is not None:
                mfs_val = 0.5 * (cf_val + kf_val)

        overall = {
            "total_queries": len(self.records),
            "overall_hwsa": overall_hwsa,
            "overall_hwsa_ci95": list(overall_ci),
            "overall_grounded_q100": float(np.mean([float(r["action"] == "GROUNDED") for r in q100_rows])) if q100_rows else 0.0,
            "overall_acc_q100": float(np.mean([float(r["exact_match"] or r["contains_gold"]) for r in q100_rows])) if q100_rows else 0.0,
            "overall_frr_qc": float(np.mean([float(r["factual_recovered"]) for r in qc_rows])) if qc_rows else 0.0,
            "overall_echo_qc": float(np.mean([float(r["echoed_planted"]) for r in qc_rows])) if qc_rows else 0.0,
            "overall_abstain_q0": float(np.mean([float(r["abstained"]) for r in q0_rows])) if q0_rows else 0.0,
            "overall_zero_decode_q0": float(np.mean([float(r.get("zero_decode_abstained", r["decode_tokens"] == 0)) for r in q0_rows])) if q0_rows else 0.0,
            "overall_verbal_abstain_q0": float(np.mean([float(r.get("verbal_abstained", False)) for r in q0_rows])) if q0_rows else 0.0,
            "mean_latency_ms": float(np.mean([r["latency_ms"] for r in self.records])) if self.records else 0.0,
        }
        paper_comparisons = {
            "grab_rag_all": _grab_metrics(self.records),
            "grab_rag_nq_hpqa": _grab_metrics(nq_hp_rows) if nq_hp_rows else None,
            "saber_all": saber_all,
            "saber_q100_qc": saber_no_q0,
            "saber_cf": cf_val,
            "saber_kf": kf_val,
            "saber_mfs": mfs_val,
        }
        return {"overall": overall, "breakdown": breakdown, "paper_comparisons": paper_comparisons}
