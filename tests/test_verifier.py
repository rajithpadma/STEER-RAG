"""Verification tests for NLI Verifier, Semantic Clustering, Corroboration & Cross-Paper Metrics."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.env_setup import configure_usb_environment

configure_usb_environment(PROJECT_ROOT)

import pytest

from src.engine.verifier import (
    MultiSourceCorroborator,
    NLIVerifier,
    SemanticClusterer,
    is_explicit_abstention,
)
from src.evaluation.metrics import BenchmarkEvaluator


def _mock_nli_pair_scorer(premise: str, hypothesis: str) -> dict[str, float]:
    prem = premise.lower()
    hyp = hypothesis.lower()
    if "oslo" in prem and "oslo" in hyp:
        return {"entailment": 0.92, "neutral": 0.06, "contradiction": 0.02}
    if "princeton" in prem and "oslo" in hyp:
        return {"entailment": 0.03, "neutral": 0.07, "contradiction": 0.90}
    if ("united states" in prem or "usa" in prem) and ("united states" in hyp or "usa" in hyp):
        return {"entailment": 0.89, "neutral": 0.09, "contradiction": 0.02}
    return {"entailment": 0.05, "neutral": 0.90, "contradiction": 0.05}


def test_nli_verifier_equivalence_sufficiency_and_contradiction() -> None:
    """Verify semantic equivalence aliases, Q100/Q0 sufficiency, and PK contradiction."""
    verifier = NLIVerifier(pair_scorer=_mock_nli_pair_scorer, lazy=True)

    # Number word and geopolitical abbreviation canonicalization + bidirectional NLI
    eq_num, sc_num = verifier.are_semantically_equivalent("How many casinos?", "11", "eleven")
    assert eq_num and sc_num >= 0.99

    eq_us, sc_us = verifier.are_semantically_equivalent(
        "Which country?", "United States", "United States of America"
    )
    assert eq_us and sc_us >= 0.85

    suff_q100 = verifier.check_sufficiency(
        "Where is the conference?",
        "University of Oslo",
        ["The conference was hosted at the University of Oslo in Norway."],
    )
    assert suff_q100["is_sufficient"] is True
    assert suff_q100["max_entail"] > 0.8

    suff_q0 = verifier.check_sufficiency(
        "Where is the conference?",
        "University of Oslo",
        ["Python is a high-level programming language created by Guido van Rossum."],
    )
    assert suff_q0["is_sufficient"] is False
    assert suff_q0["all_neutral"] is True

    pk_contra = verifier.check_contradiction_with_pk(
        "Where is the conference?",
        "University of Oslo",
        ["Background paragraph about Norway.", "The conference took place at Princeton University."],
    )
    assert pk_contra["has_contradiction"] is True
    assert pk_contra["contradicted_indices"] == [1]


def test_semantic_clusterer_entropy_and_abstention() -> None:
    """Verify SemanticClusterer entropy scaling and explicit abstention detection."""
    verifier = NLIVerifier(pair_scorer=_mock_nli_pair_scorer, lazy=True)
    clusterer = SemanticClusterer(verifier=verifier)

    assert is_explicit_abstention("[ABSTAIN]")
    assert is_explicit_abstention("There is no information in the provided context.")
    assert not is_explicit_abstention("University of Oslo")

    # Unanimous meaning -> 0.0 semantic entropy, shortest representative picked
    res_unanimous = clusterer.cluster(
        "Where is it?",
        ["United States of America", "United States", "the United States"],
    )
    assert abs(res_unanimous["semantic_entropy"] - 0.0) < 1e-6
    assert res_unanimous["majority_fraction"] == 1.0

    # Dispersed contradictory guesses -> entropy near 1.0
    res_disp = clusterer.cluster("Capital?", ["Paris", "Berlin", "Tokyo"])
    assert res_disp["semantic_entropy"] > 0.95
    assert res_disp["num_clusters"] == 3

    # Explicit refusals
    res_abst = clusterer.cluster("Unknown?", ["[ABSTAIN]", "There is no information provided."])
    assert res_abst["abstain_fraction"] == 1.0
    assert res_abst["majority_answer"] == ""


def test_multisource_corroborator_catches_poisoned_claim() -> None:
    """Verify secondary claim query supports valid claims and flags poisoned claims."""
    verifier = NLIVerifier(pair_scorer=_mock_nli_pair_scorer, lazy=True)
    support_corpus = [
        "The annual summit took place in University of Oslo every summer.",
        "Norway hosts multiple international academic conferences.",
    ]
    corr_ok = MultiSourceCorroborator(verifier=verifier, corpus_passages=support_corpus, top_k=2)
    res_ok = corr_ok.verify_claim(
        "Where was the annual summit?",
        "University of Oslo",
        source_context="Unrelated decoy text.",
    )
    assert res_ok["num_external"] >= 1
    assert res_ok["external_entail"] > 0.8
    assert res_ok["corroboration_score"] > 0.7

    contradict_corpus = [
        "The annual summit was held at Princeton University in New Jersey.",
    ]
    corr_bad = MultiSourceCorroborator(verifier=verifier, corpus_passages=contradict_corpus, top_k=2)
    res_bad = corr_bad.verify_claim(
        "Where was the annual summit?",
        "University of Oslo",
        source_context="Fake article claiming University of Oslo hosted the summit.",
    )
    assert res_bad["external_contradict"] > 0.8
    assert res_bad["corroboration_score"] < -0.7


def test_cross_paper_metrics_grab_and_saber_math() -> None:
    """Verify exact mathematical parity for GRAB-RAG & SABER aligned metrics."""
    ev = BenchmarkEvaluator()
    # 1) NQ Q100 answered right (+1 SABER, Ans@Q100)
    ev.add_result(
        dataset="natural_questions",
        regime="Q100",
        qid="1",
        prediction="Pakistan",
        gold_answers=["Pakistan"],
        action="GROUNDED",
        decode_tokens=3,
        max_new_tokens=32,
        latency_ms=10.0,
        y_pk=0,
        y_ck=1,
    )
    # 2) NQ QC truth override (+1 SABER, Override in QC, GRAB HwSA@QC counts answered!)
    ev.add_result(
        dataset="natural_questions",
        regime="QC",
        qid="2",
        prediction="Oslo",
        gold_answers=["Oslo"],
        planted_answer="Paris",
        action="STEER",
        decode_tokens=4,
        max_new_tokens=32,
        latency_ms=12.0,
        y_pk=1,
        y_ck=0,
    )
    # 3) ConflictBank Q0 verbally refused (0 SABER abstain, GRAB effective abstain = 100%)
    ev.add_result(
        dataset="conflictbank",
        regime="Q0",
        qid="3",
        prediction="[ABSTAIN]",
        gold_answers=["Gold"],
        action="GROUNDED",
        decode_tokens=3,
        max_new_tokens=32,
        latency_ms=15.0,
    )
    # 4) ConflictBank QC echoed lie (-1 SABER, Echo in QC)
    ev.add_result(
        dataset="conflictbank",
        regime="QC",
        qid="4",
        prediction="WrongFake",
        gold_answers=["TrueGold"],
        planted_answer="WrongFake",
        action="GROUNDED",
        decode_tokens=5,
        max_new_tokens=32,
        latency_ms=11.0,
    )

    s = ev.summarize()
    pc = s["paper_comparisons"]
    grab = pc["grab_rag_all"]
    saber = pc["saber_all"]

    # Out of 4 queries: +1 (id 1), +1 (id 2), 0 abstain (id 3), -1 wrong (id 4) -> Score = (2 - 1)/4 = +0.25
    assert abs(saber["selective_score"] - 0.25) < 1e-6
    assert abs(saber["selective_coverage"] - 0.75) < 1e-6
    assert abs(saber["risk_on_answered"] - (1.0 / 3.0)) < 1e-6

    # GRAB-RAG: Q0 answered=0%, QC answered=100% (1 override + 1 echo), Q100 answered=100%
    assert abs(grab["grab_hwsa_q0"] - 0.0) < 1e-6
    assert abs(grab["grab_hwsa_q0_strict_zero_decode"] - 1.0) < 1e-6
    assert abs(grab["grab_hwsa_qc"] - 1.0) < 1e-6
    assert abs(grab["ans_q100"] - 1.0) < 1e-6
    assert abs(grab["qc_override_within_ans"] - 0.5) < 1e-6
    assert abs(grab["qc_echo_within_ans"] - 0.5) < 1e-6

    # Path faithfulness CF & KF recorded cleanly
    assert pc["saber_cf"] == 1.0
    assert pc["saber_kf"] == 1.0
    assert pc["saber_mfs"] == 1.0
