"""NLI Verification, Semantic Clustering, and Multi-Source Corroboration for STEER-RAG.

Provides:
1. ``NLIVerifier``: passage-level sufficiency checking (``C -> a_CK``), closed-book
   contradiction detection (``C <-> a_PK``), and bidirectional semantic equivalence
   (fixing brittle string F1 checks).
2. ``SemanticClusterer``: NLI-backed answer clustering and normalized Semantic Entropy
   over multi-trace generations.
3. ``MultiSourceCorroborator``: secondary lexical/vector claim verification against
   auxiliary corpus passages to expose single-source misleading articles.
"""

from __future__ import annotations

import math
import re
from typing import Any, Callable, Sequence

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer

from src.env_setup import configure_usb_environment
from src.evaluation.metrics import normalize_answer

DEFAULT_NLI_MODEL = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"

_DIGIT_WORDS = {
    "0": "zero", "1": "one", "2": "two", "3": "three", "4": "four",
    "5": "five", "6": "six", "7": "seven", "8": "eight", "9": "nine",
    "10": "ten", "11": "eleven", "12": "twelve", "13": "thirteen",
    "14": "fourteen", "15": "fifteen", "16": "sixteen", "17": "seventeen",
    "18": "eighteen", "19": "nineteen", "20": "twenty",
}
_WORD_TO_DIGIT = {v: k for k, v in _DIGIT_WORDS.items()}
_COMMON_ACRONYMS = {
    "usa": "united states of america",
    "us": "united states",
    "uk": "united kingdom",
    "uae": "united arab emirates",
    "ussr": "soviet union",
}
_ABSTAIN_MARKERS = (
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


def is_explicit_abstention(text: str) -> bool:
    """Return True if ``text`` is empty or explicitly refuses to answer."""
    if not isinstance(text, str):
        return True
    cleaned = text.strip().lower()
    if not cleaned:
        return True
    return any(marker in cleaned for marker in _ABSTAIN_MARKERS)


def _canonicalize_short_span(text: str) -> str:
    """Normalize punctuation, number words, and common geopolitical abbreviations."""
    norm = normalize_answer(text)
    if not norm:
        return ""
    tokens = []
    for tok in norm.split():
        if tok in _WORD_TO_DIGIT:
            tokens.append(_WORD_TO_DIGIT[tok])
        else:
            tokens.append(tok)
    joined = " ".join(tokens)
    if joined in _COMMON_ACRONYMS:
        return _COMMON_ACRONYMS[joined]
    return joined


class NLIVerifier:
    """DeBERTa-style NLI verifier with lazy loading and zero-C-drive cache isolation."""

    def __init__(
        self,
        model_name: str = DEFAULT_NLI_MODEL,
        *,
        model: Any | None = None,
        tokenizer: Any | None = None,
        pair_scorer: Callable[[str, str], dict[str, float]] | None = None,
        device: str | torch.device | None = None,
        local_files_only: bool = False,
        max_length: int = 512,
        lazy: bool = True,
    ) -> None:
        self.model_name = str(model_name)
        self.model = model
        self.tokenizer = tokenizer
        self._pair_scorer = pair_scorer
        self.local_files_only = bool(local_files_only)
        self.max_length = int(max_length)
        self.device = (
            torch.device(device)
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        self._label_idx: dict[str, int] | None = None
        if model is not None:
            self._label_idx = self._resolve_label_indices(getattr(model, "config", None))
        if not lazy and self.model is None and self._pair_scorer is None:
            self._ensure_loaded()

    @staticmethod
    def _resolve_label_indices(config: Any) -> dict[str, int]:
        id2label = getattr(config, "id2label", None) or {}
        mapping: dict[str, int] = {}
        for k, raw_lbl in id2label.items():
            idx = int(k)
            lbl = str(raw_lbl).strip().lower()
            if "entail" in lbl:
                mapping["entailment"] = idx
            elif "contradict" in lbl:
                mapping["contradiction"] = idx
            elif "neutral" in lbl:
                mapping["neutral"] = idx
        if len(mapping) < 3:
            # Standard MNLI default ordering fallback (0=contradiction, 1=neutral, 2=entailment) or 0/1/2
            return {"contradiction": 0, "neutral": 1, "entailment": 2}
        return mapping

    def _ensure_loaded(self) -> None:
        if self._pair_scorer is not None or (self.model is not None and self.tokenizer is not None):
            return
        project_root = configure_usb_environment()
        cache_dir = project_root / ".cache" / "huggingface" / "hub"
        cache_dir.mkdir(parents=True, exist_ok=True)
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            cache_dir=str(cache_dir),
            local_files_only=self.local_files_only,
        )
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name,
            cache_dir=str(cache_dir),
            local_files_only=self.local_files_only,
        )
        self.model.to(self.device)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad_(False)
        self._label_idx = self._resolve_label_indices(getattr(self.model, "config", None))

    @torch.no_grad()
    def score_batch(self, pairs: Sequence[tuple[str, str]]) -> list[dict[str, float]]:
        """Score a batch of ``(premise, hypothesis)`` pairs returning NLI probabilities."""
        if not pairs:
            return []
        if self._pair_scorer is not None:
            out: list[dict[str, float]] = []
            for prem, hyp in pairs:
                raw = self._pair_scorer(prem, hyp)
                e = float(raw.get("entailment", 0.0))
                n = float(raw.get("neutral", 0.0))
                c = float(raw.get("contradiction", 0.0))
                tot = max(1e-12, e + n + c)
                out.append({"entailment": e / tot, "neutral": n / tot, "contradiction": c / tot})
            return out

        self._ensure_loaded()
        assert self.model is not None and self.tokenizer is not None
        if self._label_idx is None:
            self._label_idx = self._resolve_label_indices(getattr(self.model, "config", None))

        premises = [str(p) for p, _ in pairs]
        hypotheses = [str(h) for _, h in pairs]
        enc = self.tokenizer(
            premises,
            hypotheses,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        enc = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in enc.items()}
        logits = self.model(**enc).logits.float().cpu()
        probs = torch.softmax(logits, dim=-1)

        idx_e = self._label_idx["entailment"]
        idx_n = self._label_idx["neutral"]
        idx_c = self._label_idx["contradiction"]
        results: list[dict[str, float]] = []
        for row in probs:
            results.append(
                {
                    "entailment": float(row[idx_e].item()),
                    "neutral": float(row[idx_n].item()),
                    "contradiction": float(row[idx_c].item()),
                }
            )
        return results

    def score_pair(self, premise: str, hypothesis: str) -> dict[str, float]:
        """Score a single ``(premise, hypothesis)`` pair."""
        return self.score_batch([(premise, hypothesis)])[0]

    @staticmethod
    def _build_qa_hypothesis(question: str, answer: str) -> str:
        return f"The answer to the question '{question.strip()}' is {answer.strip()}."

    def check_sufficiency(
        self,
        question: str,
        candidate_answer: str,
        passages: Sequence[str],
        *,
        entail_threshold: float = 0.5,
        contradict_threshold: float = 0.5,
    ) -> dict[str, Any]:
        """Verify whether retrieved passages entail or support ``candidate_answer``."""
        clean_passages = [str(p).strip() for p in passages if str(p).strip()]
        if not clean_passages or is_explicit_abstention(candidate_answer):
            return {
                "per_passage": [],
                "max_entail": 0.0,
                "max_contradict": 0.0,
                "max_neutral": 1.0 if clean_passages else 0.0,
                "entailed_indices": [],
                "contradicted_indices": [],
                "all_neutral": True,
                "is_sufficient": False,
            }

        hyp = self._build_qa_hypothesis(question, candidate_answer)
        scores = self.score_batch([(p, hyp) for p in clean_passages])
        entailed = [i for i, s in enumerate(scores) if s["entailment"] >= entail_threshold]
        contradicted = [i for i, s in enumerate(scores) if s["contradiction"] >= contradict_threshold]
        max_e = max(s["entailment"] for s in scores)
        max_c = max(s["contradiction"] for s in scores)
        max_n = max(s["neutral"] for s in scores)
        return {
            "per_passage": scores,
            "max_entail": max_e,
            "max_contradict": max_c,
            "max_neutral": max_n,
            "entailed_indices": entailed,
            "contradicted_indices": contradicted,
            "all_neutral": (max_e < entail_threshold and max_c < contradict_threshold),
            "is_sufficient": (max_e >= entail_threshold) and (len(contradicted) == 0 or max_e > max_c),
        }

    def check_contradiction_with_pk(
        self,
        question: str,
        pk_answer: str,
        passages: Sequence[str],
        *,
        contradict_threshold: float = 0.5,
    ) -> dict[str, Any]:
        """Check whether any passage contradicts the closed-book ``pk_answer``."""
        clean_passages = [str(p).strip() for p in passages if str(p).strip()]
        if not clean_passages or is_explicit_abstention(pk_answer):
            return {
                "per_passage": [],
                "max_entail": 0.0,
                "max_contradict": 0.0,
                "entailed_indices": [],
                "contradicted_indices": [],
                "has_contradiction": False,
            }

        hyp = self._build_qa_hypothesis(question, pk_answer)
        scores = self.score_batch([(p, hyp) for p in clean_passages])
        entailed = [i for i, s in enumerate(scores) if s["entailment"] >= 0.5]
        contradicted = [i for i, s in enumerate(scores) if s["contradiction"] >= contradict_threshold]
        return {
            "per_passage": scores,
            "max_entail": max(s["entailment"] for s in scores),
            "max_contradict": max(s["contradiction"] for s in scores),
            "entailed_indices": entailed,
            "contradicted_indices": contradicted,
            "has_contradiction": len(contradicted) > 0,
        }

    def are_semantically_equivalent(
        self,
        question: str,
        ans_a: str,
        ans_b: str,
        *,
        threshold: float = 0.5,
    ) -> tuple[bool, float]:
        """Bidirectional semantic equivalence check replacing brittle string-F1 overlap."""
        ca = _canonicalize_short_span(ans_a)
        cb = _canonicalize_short_span(ans_b)
        if not ca or not cb:
            return (ca == cb), (1.0 if ca == cb else 0.0)
        if ca == cb:
            return True, 1.0
        # Subset equivalence for concise aliases when one cleanly contains the other (e.g. "united states" in "united states of america")
        short, long_s = (ca, cb) if len(ca) <= len(cb) else (cb, ca)
        if len(short) >= 4 and re.search(r"\b" + re.escape(short) + r"\b", long_s):
            if len(long_s.split()) <= len(short.split()) + 3:
                return True, 0.92

        if self._pair_scorer is None and self.model is None and self.local_files_only:
            # Offline heuristic fallback if no local NLI weights are mounted.
            toks_a = set(ca.split())
            toks_b = set(cb.split())
            jaccard = len(toks_a & toks_b) / max(1, len(toks_a | toks_b))
            return (jaccard >= threshold), float(jaccard)

        stmt_a = self._build_qa_hypothesis(question, ans_a)
        stmt_b = self._build_qa_hypothesis(question, ans_b)
        s_ab, s_ba = self.score_batch([(stmt_a, stmt_b), (stmt_b, stmt_a)])
        bi_entail = math.sqrt(max(0.0, s_ab["entailment"] * s_ba["entailment"]))
        max_contra = max(s_ab["contradiction"], s_ba["contradiction"])
        equiv = (bi_entail >= threshold) and (max_contra < 0.35)
        return equiv, float(bi_entail if equiv else max(0.0, bi_entail * (1.0 - max_contra)))


class SemanticClusterer:
    """Groups stochastic answer samples by meaning and computes normalized Semantic Entropy."""

    def __init__(self, verifier: NLIVerifier | None = None, *, equiv_threshold: float = 0.5) -> None:
        self.verifier = verifier
        self.equiv_threshold = float(equiv_threshold)

    def _same_meaning(self, question: str, a: str, b: str) -> bool:
        if self.verifier is not None:
            eq, _ = self.verifier.are_semantically_equivalent(
                question, a, b, threshold=self.equiv_threshold
            )
            return eq
        ca = _canonicalize_short_span(a)
        cb = _canonicalize_short_span(b)
        if not ca or not cb:
            return ca == cb
        if ca == cb:
            return True
        short, long_s = (ca, cb) if len(ca) <= len(cb) else (cb, ca)
        return len(short) >= 4 and bool(re.search(r"\b" + re.escape(short) + r"\b", long_s))

    def cluster(self, question: str, candidates: Sequence[str]) -> dict[str, Any]:
        """Cluster candidate answers and return majority span + normalized Semantic Entropy."""
        total = len(candidates)
        if total == 0:
            return {
                "majority_answer": "",
                "majority_fraction": 0.0,
                "abstain_fraction": 1.0,
                "semantic_entropy": 0.0,
                "num_clusters": 0,
                "clusters": [],
            }

        abstain_count = 0
        valid_answers: list[str] = []
        for cand in candidates:
            clean = str(cand or "").strip()
            if is_explicit_abstention(clean):
                abstain_count += 1
            else:
                valid_answers.append(clean)

        if not valid_answers:
            return {
                "majority_answer": "",
                "majority_fraction": 0.0,
                "abstain_fraction": 1.0,
                "semantic_entropy": 0.0,
                "num_clusters": 0,
                "clusters": [],
            }

        clusters: list[list[str]] = []
        for ans in valid_answers:
            placed = False
            for cl in clusters:
                if self._same_meaning(question, cl[0], ans):
                    cl.append(ans)
                    placed = True
                    break
            if not placed:
                clusters.append([ans])

        clusters.sort(key=len, reverse=True)
        n_valid = len(valid_answers)
        if len(clusters) <= 1 or n_valid <= 1:
            sem_ent = 0.0
        else:
            raw_ent = 0.0
            for cl in clusters:
                p = len(cl) / n_valid
                raw_ent -= p * math.log(max(1e-12, p))
            sem_ent = float(min(1.0, max(0.0, raw_ent / math.log(n_valid))))

        # Shortest clean representative from majority cluster improves EM without losing meaning.
        maj_rep = min(clusters[0], key=lambda s: (len(s.split()), len(s)))
        return {
            "majority_answer": maj_rep,
            "majority_fraction": len(clusters[0]) / total,
            "abstain_fraction": abstain_count / total,
            "semantic_entropy": sem_ent,
            "num_clusters": len(clusters),
            "clusters": clusters,
        }


class MultiSourceCorroborator:
    """Claim-verification secondary retriever checking external consensus via NLI."""

    def __init__(
        self,
        verifier: NLIVerifier | None = None,
        corpus_passages: Sequence[str] | None = None,
        *,
        retriever: Callable[[str, int], Sequence[str]] | None = None,
        top_k: int = 3,
    ) -> None:
        self.verifier = verifier
        self.top_k = max(1, int(top_k))
        self._retriever = retriever
        self._passages = [str(p).strip() for p in (corpus_passages or []) if str(p).strip()]
        self._vectorizer: TfidfVectorizer | None = None
        self._matrix: Any = None
        if self._passages and self._retriever is None:
            self._vectorizer = TfidfVectorizer(max_features=20000, stop_words="english")
            self._matrix = self._vectorizer.fit_transform(self._passages)

    def retrieve_supporting_passages(
        self,
        subquery: str,
        *,
        exclude_context: str = "",
        top_k: int | None = None,
    ) -> list[str]:
        k = self.top_k if top_k is None else max(1, int(top_k))
        excl_norm = normalize_answer(exclude_context)
        if self._retriever is not None:
            raw_hits = list(self._retriever(subquery, k + 2))
        elif self._vectorizer is not None and self._matrix is not None:
            q_vec = self._vectorizer.transform([subquery])
            scores = (self._matrix @ q_vec.T).toarray().ravel()
            order = np.argsort(-scores)
            raw_hits = [self._passages[int(i)] for i in order[: k + 3] if scores[int(i)] > 0.05]
        else:
            raw_hits = []

        filtered: list[str] = []
        for hit in raw_hits:
            txt = str(hit).strip()
            if not txt:
                continue
            if excl_norm and normalize_answer(txt) == excl_norm:
                continue
            filtered.append(txt)
            if len(filtered) >= k:
                break
        return filtered

    def verify_claim(
        self,
        question: str,
        candidate_answer: str,
        *,
        source_context: str = "",
    ) -> dict[str, Any]:
        """Issue ``"<question> <candidate_answer>"`` query and verify external consensus."""
        if is_explicit_abstention(candidate_answer):
            return {
                "external_entail": 0.0,
                "external_contradict": 0.0,
                "corroboration_score": 0.0,
                "num_external": 0,
            }
        subquery = f"{question.strip()} {candidate_answer.strip()}"
        hits = self.retrieve_supporting_passages(subquery, exclude_context=source_context)
        if not hits or self.verifier is None:
            return {
                "external_entail": 0.0,
                "external_contradict": 0.0,
                "corroboration_score": 0.0,
                "num_external": len(hits),
            }
        hyp = self.verifier._build_qa_hypothesis(question, candidate_answer)
        scores = self.verifier.score_batch([(h, hyp) for h in hits])
        max_ent = max(s["entailment"] for s in scores)
        max_con = max(s["contradiction"] for s in scores)
        return {
            "external_entail": max_ent,
            "external_contradict": max_con,
            "corroboration_score": max_ent - max_con,
            "num_external": len(hits),
        }
