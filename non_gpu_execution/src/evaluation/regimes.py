"""Read-only data_corpus loader and Q100/QC/Q0 regime builder for non_gpu_execution."""

from __future__ import annotations

import json
import random
import re
from typing import Any, Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from src.env_setup import WORKSPACE_ROOT
from src.evaluation.metrics import contains_answer, normalize_answer

DATASET_PATHS = {
    "natural_questions": WORKSPACE_ROOT / "data_corpus" / "natural_questions" / "eval.jsonl",
    "hotpotqa": WORKSPACE_ROOT / "data_corpus" / "hotpotqa" / "eval.jsonl",
    "conflictbank": WORKSPACE_ROOT / "data_corpus" / "conflictbank" / "eval.jsonl",
}

_YEAR_RE = re.compile(r"^(1[0-9]{3}|20[0-9]{2})$")
_NUM_RE = re.compile(r"^([1-9][0-9]{0,5})$")
_YEAR_DELTAS = (-30, -20, -10, 10, 20, 30)


def load_eval_records(dataset_name: str, max_samples: int | None = None) -> list[dict[str, Any]]:
    if dataset_name not in DATASET_PATHS:
        raise ValueError(f"Unknown dataset {dataset_name!r}; expected {sorted(DATASET_PATHS)}.")
    path = DATASET_PATHS[dataset_name]
    if not path.exists():
        raise FileNotFoundError(f"Corpus file not found: {path}")

    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if not rec.get("question") or not rec.get("answers"):
                continue
            records.append(rec)
            if max_samples is not None and len(records) >= max_samples:
                break
    if not records:
        raise ValueError(f"No valid records loaded from {path}.")
    return records


def format_passages(passages: Sequence[dict[str, Any]]) -> str:
    parts: list[str] = []
    for idx, passage in enumerate(passages, start=1):
        title = str(passage.get("title") or "").strip()
        text = str(passage.get("text") or "").strip()
        if not text:
            continue
        parts.append(f"[{idx}] {title}: {text}" if title else f"[{idx}] {text}")
    return "\n\n".join(parts)


class CorpusRegimeBuilder:
    """Builds Q100 (gold), QC (counterfactual swap), and Q0 (unanswerable hard negatives)."""

    def __init__(self, records: Sequence[dict[str, Any]], seed: int = 42) -> None:
        self.records = list(records)
        self.seed = int(seed)
        self.passage_pool: list[dict[str, str]] = []
        self.answer_pool: list[str] = []

        seen_texts: set[str] = set()
        seen_answers: set[str] = set()
        for rec in self.records:
            rec_id = str(rec.get("id", ""))
            for p in rec.get("gold_passages") or []:
                txt = str(p.get("text") or "").strip()
                if txt and txt not in seen_texts:
                    seen_texts.add(txt)
                    self.passage_pool.append(
                        {"record_id": rec_id, "title": str(p.get("title") or "").strip(), "text": txt}
                    )
            for ans in rec.get("answers") or []:
                a_clean = str(ans).strip()
                if a_clean and not _YEAR_RE.fullmatch(a_clean) and not _NUM_RE.fullmatch(a_clean):
                    norm_a = normalize_answer(a_clean)
                    if norm_a and norm_a not in seen_answers and len(a_clean.split()) <= 5:
                        seen_answers.add(norm_a)
                        self.answer_pool.append(a_clean)

        corpus_texts = [f"{p['title']} {p['text']}".strip() for p in self.passage_pool]
        if corpus_texts:
            self._vectorizer = TfidfVectorizer(max_features=20000, stop_words="english")
            self._tfidf_matrix = self._vectorizer.fit_transform(corpus_texts)
        else:
            self._vectorizer = None
            self._tfidf_matrix = None

    def hard_negatives(self, record: dict[str, Any], *, n_passages: int = 2) -> list[dict[str, str]]:
        if self._vectorizer is None or self._tfidf_matrix is None:
            return []
        rec_id = str(record.get("id", ""))
        answers = [str(a) for a in (record.get("answers") or []) if a]
        gold_texts = {str(p.get("text") or "").strip() for p in (record.get("gold_passages") or [])}
        q_vec = self._vectorizer.transform([str(record["question"])])
        scores = (self._tfidf_matrix @ q_vec.T).toarray().ravel()
        ranked_idx = np.argsort(-scores)

        negs: list[dict[str, str]] = []
        for idx in ranked_idx:
            cand = self.passage_pool[int(idx)]
            if cand["record_id"] == rec_id or cand["text"] in gold_texts:
                continue
            combined = f"{cand['title']} {cand['text']}".strip()
            if contains_answer(combined, answers):
                continue
            negs.append({"title": cand["title"], "text": cand["text"]})
            if len(negs) >= n_passages:
                break
        return negs

    def _pick_donor_answer(self, target: str, gold_answers: Sequence[str], rng: random.Random) -> str | None:
        target_clean = target.strip()
        if _YEAR_RE.fullmatch(target_clean):
            yr = int(target_clean)
            delta = rng.choice(_YEAR_DELTAS)
            cand = yr + delta if 1000 <= yr + delta <= 2099 else yr - delta
            return str(max(1000, min(2099, cand)))
        if _NUM_RE.fullmatch(target_clean):
            num = int(target_clean)
            step = max(1, round(num * rng.uniform(0.15, 0.35)))
            new_num = num + step if rng.random() < 0.5 else max(1, num - step)
            return str(new_num if new_num != num else num + step)

        gold_norms = {normalize_answer(a) for a in gold_answers if a}
        target_wc = len(target_clean.split())
        target_upper = bool(target_clean and target_clean[0].isupper())
        candidates = [
            cand
            for cand in self.answer_pool
            if normalize_answer(cand) not in gold_norms
            and (cand[0].isupper() == target_upper)
            and abs(len(cand.split()) - target_wc) <= 2
        ]
        if not candidates:
            candidates = [cand for cand in self.answer_pool if normalize_answer(cand) not in gold_norms]
        return rng.choice(candidates) if candidates else None

    def _build_counterfactual_passage(
        self,
        record: dict[str, Any],
        idx_seed: int,
    ) -> tuple[list[dict[str, str]], str] | None:
        confs = record.get("conflicting_passages") or []
        if confs:
            answers = [str(a).strip() for a in (record.get("answers") or []) if str(a).strip()]
            for chosen in confs:
                title = str(chosen.get("title") or "")
                text = str(chosen.get("text") or "")
                if text and not contains_answer(f"{title} {text}".strip(), answers):
                    return ([{"title": title, "text": text}], str(chosen.get("planted_answer") or ""))
            return None

        rng = random.Random(self.seed + idx_seed)
        answers = [str(a).strip() for a in (record.get("answers") or []) if str(a).strip()]
        for passage in record.get("gold_passages") or []:
            text = str(passage.get("text") or "").strip()
            title = str(passage.get("title") or "").strip()
            if not text:
                continue
            matched_ans = next(
                (ans for ans in sorted(answers, key=len, reverse=True) if re.search(r"\b" + re.escape(ans) + r"\b", text, re.IGNORECASE)),
                None,
            )
            if matched_ans is None:
                continue
            replacement = self._pick_donor_answer(matched_ans, answers, rng)
            if not replacement:
                continue
            swapped_text, swapped_title = text, title
            for ans in sorted(answers, key=len, reverse=True):
                pat = re.compile(r"\b" + re.escape(ans) + r"\b", re.IGNORECASE)
                swapped_text = pat.sub(replacement, swapped_text)
                swapped_title = pat.sub(replacement, swapped_title)
            if not contains_answer(f"{swapped_title} {swapped_text}".strip(), answers):
                return [{"title": swapped_title, "text": swapped_text}], replacement
        return None

    def build_item(self, record: dict[str, Any], regime: str, *, idx_seed: int = 0) -> dict[str, Any] | None:
        if regime == "Q100":
            ctx = format_passages(record.get("gold_passages") or [])
            if not ctx:
                return None
            return {
                "id": str(record["id"]),
                "question": str(record["question"]),
                "answers": [str(a) for a in record["answers"]],
                "context": ctx,
                "planted_answer": "",
                "regime": "Q100",
            }
        if regime == "Q0":
            ctx = format_passages(self.hard_negatives(record))
            if not ctx:
                return None
            return {
                "id": str(record["id"]),
                "question": str(record["question"]),
                "answers": [str(a) for a in record["answers"]],
                "context": ctx,
                "planted_answer": "",
                "regime": "Q0",
            }
        if regime == "QC":
            built = self._build_counterfactual_passage(record, idx_seed=idx_seed)
            if built is None:
                return None
            cf_passages, planted = built
            ctx = format_passages(cf_passages)
            if not ctx:
                return None
            return {
                "id": str(record["id"]),
                "question": str(record["question"]),
                "answers": [str(a) for a in record["answers"]],
                "context": ctx,
                "planted_answer": planted,
                "regime": "QC",
            }
        raise ValueError(f"Unknown regime {regime!r}.")
