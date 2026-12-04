"""CPU Master Orchestrator & Benchmark Runner for non_gpu_execution."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

NON_GPU_ROOT = Path(__file__).resolve().parent
if str(NON_GPU_ROOT) not in sys.path:
    sys.path.insert(0, str(NON_GPU_ROOT))

from src.env_setup import WORKSPACE_ROOT, assert_zero_c_drive_env, configure_usb_environment

configure_usb_environment(WORKSPACE_ROOT)

import torch
from tqdm import tqdm

from src.engine.conflict_detector import DEFAULT_DETECTOR_ARTIFACT, LatentConflictDetector
from src.engine.kv_patcher import SurgicalKVPatcher
from src.engine.vector_builder import (
    DEFAULT_STEER_VECTOR_PATH,
    SVDSteeringVectorBuilder,
    load_contrastive_pairs,
    load_steering_vector,
)
from src.evaluation.metrics import BenchmarkEvaluator, contains_answer
from src.evaluation.regimes import CorpusRegimeBuilder, load_eval_records
from src.models.hooks import LatentHookManager, resolve_decoder_layers
from src.models.loader import DEFAULT_CPU_MODEL, get_ram_usage_gb, load_cpu_model
from src.pipeline.steer_engine import SteerRAGEngine

ALL_DATASETS = ("natural_questions", "hotpotqa", "conflictbank")
ALL_REGIMES = ("Q100", "QC", "Q0")


@torch.no_grad()
def _greedy_short_answer(
    model: torch.nn.Module,
    tokenizer: Any,
    prompt: str,
    *,
    max_new_tokens: int = 12,
) -> str:
    enc = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256)
    out_ids = model.generate(
        **enc,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
    )
    prompt_len = int(enc["input_ids"].shape[1])
    return tokenizer.decode(out_ids[0, prompt_len:], skip_special_tokens=True).strip()


@torch.no_grad()
def calibrate_conflict_detector(
    model: torch.nn.Module,
    tokenizer: Any,
    *,
    num_samples: int = 60,
    early_layer: int,
    mid_layer: int,
    steering_scale: float,
    tau_param: float,
    tau_alpha: float,
    output_path: Path = DEFAULT_DETECTOR_ARTIFACT,
) -> LatentConflictDetector:
    pairs = load_contrastive_pairs(max_pairs=num_samples)
    hidden_dim = int(model.config.hidden_size)
    detector = LatentConflictDetector(
        hidden_dim=hidden_dim,
        tau_param=tau_param,
        tau_alpha=tau_alpha,
        base_steering_scale=steering_scale,
    )
    hook_mgr = LatentHookManager(
        model,
        early_layer=early_layer,
        mid_layer=mid_layer,
        track_attention=False,
    )

    h_q_samples: list[torch.Tensor] = []
    pk_labels: list[int] = []
    grounded_d_e: list[float] = []
    dissonant_d_e: list[float] = []

    helper_engine = SteerRAGEngine(
        model=model,
        tokenizer=tokenizer,
        detector=detector,
        patcher=SurgicalKVPatcher.from_model(model, target_layer=mid_layer, steering_scale=steering_scale),
        v_steer=torch.ones(hidden_dim),
        early_layer=early_layer,
        mid_layer=mid_layer,
    )

    try:
        n_pairs = len(pairs)
        for idx, pair in enumerate(tqdm(pairs, desc="CPU calibrating W_p & D_E")):
            question = pair["question"]
            gold_ans = [pair["ground_truth"]] if pair["ground_truth"] else []

            # Closed-book answer label + exact inference-aligned h_q extraction.
            cb_prompt, _, cb_q_char = helper_engine._build_prompt_and_spans(question, "")
            cb_enc, _, cb_q_tok = helper_engine._tokenize_with_spans(cb_prompt, None, cb_q_char)
            if int(cb_enc["input_ids"].shape[1]) > 1 and gold_ans:
                cb_ans = _greedy_short_answer(model, tokenizer, cb_prompt)
                y_pk = 1 if contains_answer(cb_ans, gold_ans) else 0
            else:
                y_pk = 0

            # Gold (Q100), Misleading (QC), and Mismatched Distractor (Q0) passes.
            unrel_ctx = pairs[(idx + max(1, n_pairs // 2)) % n_pairs]["gold_context"]
            for label_type, ctx_str in (
                ("gold", pair["gold_context"]),
                ("conflict", pair["misleading_context"]),
                ("distractor", unrel_ctx),
            ):
                p_str, c_char, q_char = helper_engine._build_prompt_and_spans(question, ctx_str)
                enc, _c_tok, q_tok = helper_engine._tokenize_with_spans(p_str, c_char, q_char)
                seq_len = int(enc["input_ids"].shape[1])
                if seq_len <= 1:
                    continue
                hook_mgr.reset()
                _ = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False)
                h_q_rag, h_ctx_rag = hook_mgr.get_states(query_pos=q_tok[1] - 1, context_pos=seq_len - 1)
                d_e, _ = detector.compute_dissonance(h_q_rag, h_ctx_rag)

                if label_type == "gold":
                    grounded_d_e.append(d_e)
                    if gold_ans:
                        h_q_samples.append(h_q_rag)
                        pk_labels.append(y_pk)
                else:
                    dissonant_d_e.append(d_e)
    finally:
        hook_mgr.remove()

    if len(set(pk_labels)) >= 2 and len(pk_labels) >= 8:
        stats = detector.fit_parametric_probe(h_q_samples, pk_labels)
        print(
            f"[CPU Calib] Fitted W_p probe: train_acc={stats['train_accuracy']:.3f} "
            f"(N={int(stats['n_samples'])}, pk_pos={sum(pk_labels)})"
        )
    else:
        print(
            f"[CPU Calib] Warning: single-class closed-book labels (pos={sum(pk_labels)}/{len(pk_labels)}); "
            "keeping default W_p prior."
        )

    if grounded_d_e and dissonant_d_e:
        tau_d = detector.calibrate_dissonance_threshold(grounded_d_e, dissonant_d_e)
        print(
            f"[CPU Calib] Calibrated tau_dissonance={tau_d:.4f} "
            f"(mean_grounded={sum(grounded_d_e)/len(grounded_d_e):.4f}, "
            f"mean_dissonant={sum(dissonant_d_e)/len(dissonant_d_e):.4f})"
        )

    detector.save(output_path)
    return detector


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="STEER-RAG CPU Benchmark Runner")
    parser.add_argument("--model-name", default=DEFAULT_CPU_MODEL)
    parser.add_argument("--datasets", nargs="+", default=["all"], choices=[*ALL_DATASETS, "all"])
    parser.add_argument("--regimes", nargs="+", default=["all"], choices=[*ALL_REGIMES, "all"])
    parser.add_argument("--max-samples", type=int, default=20)
    parser.add_argument("--n-calib-pairs", type=int, default=200)
    parser.add_argument("--n-probe-samples", type=int, default=60)
    parser.add_argument("--steering-scale", type=float, default=1.5)
    parser.add_argument("--tau-dissonance", type=float, default=None)
    parser.add_argument("--tau-param", type=float, default=0.5)
    parser.add_argument("--tau-alpha", type=float, default=0.0)
    parser.add_argument("--max-new-tokens", type=int, default=20)
    parser.add_argument("--vector-path", type=Path, default=DEFAULT_STEER_VECTOR_PATH)
    parser.add_argument("--detector-path", type=Path, default=DEFAULT_DETECTOR_ARTIFACT)
    parser.add_argument("--output-dir", type=Path, default=NON_GPU_ROOT / "artifacts" / "benchmarks")
    parser.add_argument("--rebuild-artifacts", action="store_true")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: list[str] | None = None) -> dict[str, Any]:
    assert_zero_c_drive_env(WORKSPACE_ROOT)
    args = build_arg_parser().parse_args(argv)

    datasets = list(ALL_DATASETS) if "all" in args.datasets else args.datasets
    regimes = list(ALL_REGIMES) if "all" in args.regimes else args.regimes

    print(f"[CPU STEER-RAG] Loading CPU model: {args.model_name}")
    model, tokenizer = load_cpu_model(args.model_name, local_files_only=args.local_files_only)
    ram_load = get_ram_usage_gb()
    print(f"[CPU STEER-RAG] Model RAM RSS: {ram_load['rss_gb']:.2f} GB (peak {ram_load['peak_rss_gb']:.2f} GB)")

    num_layers = len(resolve_decoder_layers(model))
    early_layer = num_layers // 3
    mid_layer = num_layers // 2
    hidden_dim = int(model.config.hidden_size)

    if args.rebuild_artifacts or not args.vector_path.exists():
        builder = SVDSteeringVectorBuilder(hidden_dim=hidden_dim)
        v_steer, saved_vec = builder.build_from_model(
            model,
            tokenizer,
            num_pairs=args.n_calib_pairs,
            early_layer=early_layer,
            mid_layer=mid_layer,
            output_path=args.vector_path,
        )
        print(f"[CPU STEER-RAG] Saved steering vector to {saved_vec} ({saved_vec.stat().st_size} B)")
    else:
        v_steer = load_steering_vector(args.vector_path)
        print(f"[CPU STEER-RAG] Loaded steering vector from {args.vector_path}")

    if args.rebuild_artifacts or not args.detector_path.exists():
        detector = calibrate_conflict_detector(
            model,
            tokenizer,
            num_samples=args.n_probe_samples,
            early_layer=early_layer,
            mid_layer=mid_layer,
            steering_scale=args.steering_scale,
            tau_param=args.tau_param,
            tau_alpha=args.tau_alpha,
            output_path=args.detector_path,
        )
    else:
        detector = LatentConflictDetector.load(args.detector_path)
        print(f"[CPU STEER-RAG] Loaded calibrated detector from {args.detector_path}")

    if args.tau_dissonance is not None:
        detector.tau_dissonance = float(args.tau_dissonance)
    detector.tau_param = float(args.tau_param)
    detector.tau_alpha = float(args.tau_alpha)
    detector.base_steering_scale = float(args.steering_scale)

    patcher = SurgicalKVPatcher.from_model(model, target_layer=mid_layer, steering_scale=args.steering_scale)
    engine = SteerRAGEngine(
        model=model,
        tokenizer=tokenizer,
        detector=detector,
        patcher=patcher,
        v_steer=v_steer,
        early_layer=early_layer,
        mid_layer=mid_layer,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pred_path = args.output_dir / "predictions.jsonl"
    summary_path = args.output_dir / "summary.json"
    evaluator = BenchmarkEvaluator()

    with pred_path.open("w", encoding="utf-8") as pred_file:
        for ds_name in datasets:
            records = load_eval_records(ds_name, max_samples=args.max_samples)
            regime_builder = CorpusRegimeBuilder(records, seed=args.seed)
            for regime in regimes:
                items = [
                    built
                    for idx, rec in enumerate(records)
                    if (built := regime_builder.build_item(rec, regime, idx_seed=idx)) is not None
                ]
                for item in tqdm(items, desc=f"{ds_name} | {regime}", unit="q"):
                    res = engine.generate(
                        query=item["question"],
                        context=item["context"],
                        max_new_tokens=args.max_new_tokens,
                    )
                    scored = evaluator.add_result(
                        dataset=ds_name,
                        regime=regime,
                        qid=item["id"],
                        prediction=res["answer"],
                        gold_answers=item["answers"],
                        action=res["action"],
                        decode_tokens=res["decode_tokens"],
                        max_new_tokens=args.max_new_tokens,
                        latency_ms=res["latency_ms"],
                        planted_answer=item["planted_answer"],
                        d_e=res["decision"]["d_e"],
                        p_param=res["decision"]["p_param"],
                    )
                    pred_file.write(json.dumps(scored, ensure_ascii=False) + "\n")

    summary = evaluator.summarize()
    ram_end = get_ram_usage_gb()
    summary["peak_rss_gb"] = ram_end["peak_rss_gb"]
    summary["rss_gb"] = ram_end["rss_gb"]
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== CPU STEER-RAG Benchmark Summary ===")
    print(f"Peak RSS RAM: {summary['peak_rss_gb']:.2f} GB (< 3.0 GB target)")
    overall = summary["overall"]
    print(
        f"Overall HwSA: {overall['overall_hwsa']:.4f} | "
        f"FRR@QC: {overall['overall_frr_qc']:.4f} | "
        f"Abstain@Q0: {overall['overall_abstain_q0']:.4f} | "
        f"Zero-Decode@Q0: {overall['overall_zero_decode_q0']:.4f} | "
        f"Mean Latency: {overall['mean_latency_ms']:.1f} ms"
    )
    for key, stats in summary["breakdown"].items():
        print(
            f"  {key:<26} n={stats['n']:>3} | "
            f"HwSA={stats['hwsa']:.3f} | FRR={stats['frr']:.3f} | "
            f"Echo={stats['distractor_echo_rate']:.3f} | "
            f"Abstain={stats['abstain_rate']:.3f} | "
            f"FLOP_saved={stats['mean_flops_saved_pct']:.1f}% | "
            f"Lat={stats['mean_latency_ms']:.1f}ms"
        )
    print(f"\nSaved predictions -> {pred_path}")
    print(f"Saved summary     -> {summary_path}")
    return summary


if __name__ == "__main__":
    main()
