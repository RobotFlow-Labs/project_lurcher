"""Benchmark runner for LURCHER.

Computes Precision / Success / FPS consistent with the LGTrack paper
(§4.2, Tables 1–2). The runner is backend-agnostic and supports a
synthetic smoke mode so it executes on CPU without real datasets.

Precision = fraction of frames whose predicted box center is within
`precision_threshold` pixels of the ground-truth box center (default 20
pixels, matching UAV tracking convention).

Success = area under the IoU-threshold curve in [0, 1], which is the
standard OPE success AUC used by LGTrack.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from .data.uav_eval import (
    BBox,
    Sequence as DataSequence,
    SUPPORTED_DATASETS,
    UAVEvalDataset,
    dataset_from_any_source,
    iter_synthetic_sequences,
)
from .reproducibility import DEFAULT_SEED, set_global_seed


PAPER_METRICS: Dict[str, Dict[str, float]] = {
    "DTB70": {"precision": 84.0, "success": 64.8},
    "UAVDT": {"precision": 82.8, "success": 60.4},
    "UAV123": {"precision": 84.3, "success": 66.2},
}

PAPER_THROUGHPUT_FPS = 258.7


Tracker = Callable[[DataSequence], List[BBox]]


@dataclass(frozen=True)
class SequenceResult:
    name: str
    dataset: str
    precision: float
    success: float
    num_frames: int
    runtime_ms: float

    @property
    def fps(self) -> float:
        if self.runtime_ms <= 0.0:
            return 0.0
        return 1000.0 * self.num_frames / self.runtime_ms


@dataclass(frozen=True)
class DatasetResult:
    name: str
    precision: float
    success: float
    num_sequences: int
    num_frames: int
    fps: float
    sequences: Tuple[SequenceResult, ...] = field(default_factory=tuple)

    def to_dict(self) -> Dict[str, object]:
        return {
            "dataset": self.name,
            "precision": round(self.precision, 3),
            "success": round(self.success, 3),
            "num_sequences": self.num_sequences,
            "num_frames": self.num_frames,
            "fps": round(self.fps, 2),
        }


def precision_at_pixel(
    pred: Sequence[BBox],
    gt: Sequence[BBox],
    threshold_px: float = 20.0,
) -> float:
    """Fraction of frames with center-distance <= threshold_px."""
    if not pred or not gt:
        return 0.0
    n = min(len(pred), len(gt))
    if n == 0:
        return 0.0
    hit = 0
    for i in range(n):
        if pred[i].center_distance(gt[i]) <= threshold_px:
            hit += 1
    return 100.0 * hit / n


def success_auc(
    pred: Sequence[BBox],
    gt: Sequence[BBox],
    num_thresholds: int = 21,
) -> float:
    """Success AUC (0..100) using IoU thresholds in [0, 1]."""
    if not pred or not gt:
        return 0.0
    n = min(len(pred), len(gt))
    if n == 0:
        return 0.0
    ious: List[float] = []
    for i in range(n):
        ious.append(pred[i].iou(gt[i]))
    step = 1.0 / (num_thresholds - 1)
    acc = 0.0
    for k in range(num_thresholds):
        threshold = k * step
        ok = sum(1 for v in ious if v >= threshold)
        acc += ok / n
    return 100.0 * acc / num_thresholds


def identity_tracker(sequence: DataSequence) -> List[BBox]:
    """Return the GT box for every frame. Used as an upper-bound sanity check."""
    return [frame.gt_box for frame in sequence.frames]


def first_frame_tracker(sequence: DataSequence) -> List[BBox]:
    """Return the initial GT box for every frame. Weak baseline for smoke tests."""
    if not sequence.frames:
        return []
    initial = sequence.frames[0].gt_box
    return [initial for _ in sequence.frames]


def evaluate_sequence(
    sequence: DataSequence,
    tracker: Tracker,
    precision_threshold: float = 20.0,
) -> SequenceResult:
    gt = [frame.gt_box for frame in sequence.frames]
    t0 = time.perf_counter()
    pred = tracker(sequence)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return SequenceResult(
        name=sequence.name,
        dataset=sequence.dataset,
        precision=precision_at_pixel(pred, gt, precision_threshold),
        success=success_auc(pred, gt),
        num_frames=len(gt),
        runtime_ms=elapsed_ms,
    )


def evaluate_dataset(
    dataset: UAVEvalDataset,
    tracker: Tracker,
    precision_threshold: float = 20.0,
) -> DatasetResult:
    seq_results: List[SequenceResult] = []
    total_frames = 0
    total_ms = 0.0
    p_sum = 0.0
    s_sum = 0.0
    for sequence in dataset:
        if not sequence.frames:
            continue
        res = evaluate_sequence(sequence, tracker, precision_threshold)
        seq_results.append(res)
        total_frames += res.num_frames
        total_ms += res.runtime_ms
        p_sum += res.precision
        s_sum += res.success

    if not seq_results:
        return DatasetResult(
            name=dataset.name,
            precision=0.0,
            success=0.0,
            num_sequences=0,
            num_frames=0,
            fps=0.0,
        )

    precision = p_sum / len(seq_results)
    success = s_sum / len(seq_results)
    fps = 1000.0 * total_frames / total_ms if total_ms > 0.0 else 0.0
    return DatasetResult(
        name=dataset.name,
        precision=precision,
        success=success,
        num_sequences=len(seq_results),
        num_frames=total_frames,
        fps=fps,
        sequences=tuple(seq_results),
    )


def compare_to_paper(result: DatasetResult) -> Dict[str, float]:
    paper = PAPER_METRICS.get(result.name)
    if paper is None:
        return {}
    return {
        "paper_precision": paper["precision"],
        "paper_success": paper["success"],
        "delta_precision": round(result.precision - paper["precision"], 3),
        "delta_success": round(result.success - paper["success"], 3),
    }


def write_report(results: Iterable[DatasetResult], output_path: Path) -> Path:
    lines: List[str] = []
    lines.append("# LGTrack Reproduction Report (LURCHER)")
    lines.append("")
    lines.append("> Paper: Layer-Guided UAV Tracking (arXiv:2602.13636)")
    lines.append("> Source: `src/anima_lurcher/eval.py`")
    lines.append("")
    lines.append("| Dataset | Local Prec | Paper Prec | ΔPrec | Local Succ | Paper Succ | ΔSucc | Seq | Frames | FPS |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in results:
        paper = PAPER_METRICS.get(r.name, {"precision": float("nan"), "success": float("nan")})
        dp = r.precision - paper["precision"] if paper["precision"] == paper["precision"] else float("nan")
        ds = r.success - paper["success"] if paper["success"] == paper["success"] else float("nan")
        lines.append(
            "| {name} | {lp:.2f} | {pp:.2f} | {dp:+.2f} | {ls:.2f} | {ps:.2f} | {ds:+.2f} | {ns} | {nf} | {fps:.1f} |".format(
                name=r.name,
                lp=r.precision,
                pp=paper["precision"],
                dp=dp,
                ls=r.success,
                ps=paper["success"],
                ds=ds,
                ns=r.num_sequences,
                nf=r.num_frames,
                fps=r.fps,
            )
        )
    lines.append("")
    lines.append("Generated by `python -m anima_lurcher.eval --report-path reports/repro-2602.13636.md`.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_path


TRACKER_REGISTRY: Dict[str, Tracker] = {
    "identity": identity_tracker,
    "first_frame": first_frame_tracker,
}


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run LURCHER benchmark evaluation.")
    parser.add_argument(
        "--dataset",
        choices=list(SUPPORTED_DATASETS) + ["ALL"],
        default="ALL",
        help="Which benchmark to evaluate. 'ALL' runs every supported dataset.",
    )
    parser.add_argument(
        "--subset",
        choices=["smoke", "full"],
        default="smoke",
        help="smoke = synthetic sequences (no disk requirement), full = load from shared volume.",
    )
    parser.add_argument(
        "--tracker",
        choices=sorted(TRACKER_REGISTRY.keys()),
        default="identity",
        help="Stand-in tracker for the benchmark runner.",
    )
    parser.add_argument(
        "--limit-sequences",
        type=int,
        default=2,
        help="Maximum sequences per dataset (caps long runs).",
    )
    parser.add_argument(
        "--precision-threshold",
        type=float,
        default=20.0,
        help="Center-distance threshold in pixels for the precision metric.",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="Shared datasets root. Ignored in --subset smoke.",
    )
    parser.add_argument(
        "--report-path",
        type=Path,
        default=Path("reports/repro-2602.13636.md"),
        help="Where to write the Markdown report.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Also print JSON results to stdout.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Global seed applied to python/numpy/torch before evaluation.",
    )
    return parser.parse_args(argv)


def _load_dataset_for_run(name: str, args: argparse.Namespace) -> UAVEvalDataset:
    if args.subset == "smoke":
        return iter_synthetic_sequences(dataset=name, num_sequences=args.limit_sequences)
    return dataset_from_any_source(name, base=args.data_root, limit=args.limit_sequences)


def run_cli(argv: Optional[Sequence[str]] = None) -> List[DatasetResult]:
    args = parse_args(argv)
    set_global_seed(args.seed)
    tracker = TRACKER_REGISTRY[args.tracker]
    datasets = list(SUPPORTED_DATASETS) if args.dataset == "ALL" else [args.dataset]

    results: List[DatasetResult] = []
    for name in datasets:
        dataset = _load_dataset_for_run(name, args)
        result = evaluate_dataset(dataset, tracker, precision_threshold=args.precision_threshold)
        results.append(result)

    write_report(results, args.report_path)

    if args.json:
        payload = [
            {**r.to_dict(), **compare_to_paper(r)}
            for r in results
        ]
        print(json.dumps(payload, indent=2))
    else:
        for r in results:
            compare = compare_to_paper(r)
            print(
                f"[{r.name}] prec={r.precision:.2f} succ={r.success:.2f} "
                f"seq={r.num_sequences} frames={r.num_frames} fps={r.fps:.1f} "
                f"Δprec={compare.get('delta_precision', float('nan')):+.2f} "
                f"Δsucc={compare.get('delta_success', float('nan')):+.2f}"
            )

    return results


def main() -> None:
    run_cli()


if __name__ == "__main__":
    main()
