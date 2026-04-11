"""UAV evaluation dataset adapters (DTB70 / UAVDT / UAV123).

Paper references: §4 (datasets), Table 1/2 (benchmarks).

The adapters are deliberately thin. They only care about sequence metadata
(frame paths + ground-truth boxes) so the benchmark runner stays backend-
agnostic. A synthetic iterator is provided for CPU smoke tests when the
real datasets are not yet mounted from the shared volume.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator, List, Optional, Sequence as SeqType, Tuple


SUPPORTED_DATASETS = ("DTB70", "UAVDT", "UAV123")


@dataclass(frozen=True)
class BBox:
    """Axis-aligned box in (x, y, w, h) pixel coordinates."""

    x: float
    y: float
    w: float
    h: float

    def as_tuple(self) -> Tuple[float, float, float, float]:
        return (self.x, self.y, self.w, self.h)

    def iou(self, other: "BBox") -> float:
        ax1, ay1 = self.x, self.y
        ax2, ay2 = self.x + self.w, self.y + self.h
        bx1, by1 = other.x, other.y
        bx2, by2 = other.x + other.w, other.y + other.h

        inter_x1 = max(ax1, bx1)
        inter_y1 = max(ay1, by1)
        inter_x2 = min(ax2, bx2)
        inter_y2 = min(ay2, by2)
        iw = max(0.0, inter_x2 - inter_x1)
        ih = max(0.0, inter_y2 - inter_y1)
        inter = iw * ih

        area_a = max(0.0, self.w) * max(0.0, self.h)
        area_b = max(0.0, other.w) * max(0.0, other.h)
        union = area_a + area_b - inter
        if union <= 0.0:
            return 0.0
        return inter / union

    def center_distance(self, other: "BBox") -> float:
        acx = self.x + self.w / 2.0
        acy = self.y + self.h / 2.0
        bcx = other.x + other.w / 2.0
        bcy = other.y + other.h / 2.0
        dx = acx - bcx
        dy = acy - bcy
        return (dx * dx + dy * dy) ** 0.5


@dataclass(frozen=True)
class SequenceFrame:
    index: int
    image_path: Optional[Path]
    gt_box: BBox


@dataclass(frozen=True)
class Sequence:
    name: str
    dataset: str
    frames: Tuple[SequenceFrame, ...]


@dataclass(frozen=True)
class UAVEvalDataset:
    name: str
    root: Optional[Path]
    sequences: Tuple[Sequence, ...] = field(default_factory=tuple)

    def __len__(self) -> int:
        return len(self.sequences)

    def __iter__(self) -> Iterator[Sequence]:
        return iter(self.sequences)


def _read_gt_file(path: Path) -> List[BBox]:
    boxes: List[BBox] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = [p for p in line.replace("\t", ",").replace(" ", ",").split(",") if p]
        if len(parts) < 4:
            continue
        try:
            x, y, w, h = (float(parts[0]), float(parts[1]), float(parts[2]), float(parts[3]))
        except ValueError:
            continue
        boxes.append(BBox(x=x, y=y, w=w, h=h))
    return boxes


def _dataset_layout(name: str) -> Tuple[str, str]:
    """Return (sequence glob, ground-truth filename) for each dataset layout."""
    if name == "DTB70":
        return ("*", "groundtruth_rect.txt")
    if name == "UAVDT":
        return ("*", "groundtruth.txt")
    if name == "UAV123":
        return ("*", "groundtruth_rect.txt")
    raise ValueError(f"Unsupported dataset '{name}'. Expected one of {SUPPORTED_DATASETS}.")


def load_sequences(name: str, root: Path, limit: Optional[int] = None) -> UAVEvalDataset:
    """Materialize sequences for a dataset mounted under `root`.

    The loader is permissive: it skips sequences missing the ground-truth
    file so a partial mount still produces something usable for the smoke
    benchmark path. `limit` caps the number of sequences returned.
    """
    if name not in SUPPORTED_DATASETS:
        raise ValueError(f"Unsupported dataset '{name}'. Expected one of {SUPPORTED_DATASETS}.")

    root = Path(root)
    if not root.exists():
        return UAVEvalDataset(name=name, root=root, sequences=())

    seq_glob, gt_name = _dataset_layout(name)
    sequences: List[Sequence] = []
    for seq_dir in sorted(p for p in root.glob(seq_glob) if p.is_dir()):
        gt_path = seq_dir / gt_name
        if not gt_path.exists():
            continue
        boxes = _read_gt_file(gt_path)
        if not boxes:
            continue
        frames: List[SequenceFrame] = []
        for i, box in enumerate(boxes):
            frames.append(SequenceFrame(index=i, image_path=None, gt_box=box))
        sequences.append(Sequence(name=seq_dir.name, dataset=name, frames=tuple(frames)))
        if limit is not None and len(sequences) >= limit:
            break

    return UAVEvalDataset(name=name, root=root, sequences=tuple(sequences))


def iter_synthetic_sequences(
    dataset: str = "UAVDT",
    num_sequences: int = 2,
    frames_per_sequence: int = 16,
    width: int = 1024,
    height: int = 540,
) -> UAVEvalDataset:
    """Deterministic synthetic dataset used for CPU smoke tests.

    A target drifts diagonally across the frame. Box size stays constant.
    This avoids depending on ~80k real frames while still exercising the
    evaluation metric math end-to-end.
    """
    if dataset not in SUPPORTED_DATASETS:
        raise ValueError(f"Unsupported dataset '{dataset}'. Expected one of {SUPPORTED_DATASETS}.")

    sequences: List[Sequence] = []
    box_w, box_h = 32.0, 32.0
    for seq_idx in range(num_sequences):
        frames: List[SequenceFrame] = []
        start_x = 10.0 + seq_idx * 5.0
        start_y = 10.0 + seq_idx * 5.0
        step_x = (width - box_w - 20.0) / max(1, frames_per_sequence - 1)
        step_y = (height - box_h - 20.0) / max(1, frames_per_sequence - 1)
        for f in range(frames_per_sequence):
            box = BBox(x=start_x + step_x * f, y=start_y + step_y * f, w=box_w, h=box_h)
            frames.append(SequenceFrame(index=f, image_path=None, gt_box=box))
        sequences.append(
            Sequence(name=f"synthetic_{dataset.lower()}_{seq_idx:03d}", dataset=dataset, frames=tuple(frames))
        )

    return UAVEvalDataset(name=dataset, root=None, sequences=tuple(sequences))


def resolve_dataset_root(name: str, base: Optional[Path] = None) -> Optional[Path]:
    """Best-effort root resolution for a given dataset."""
    env_key = f"LURCHER_{name}_ROOT"
    env_value = os.environ.get(env_key)
    if env_value:
        return Path(env_value)
    if base is not None:
        candidate = Path(base) / name.lower()
        if candidate.exists():
            return candidate
    return None


def dataset_from_any_source(name: str, base: Optional[Path] = None, limit: Optional[int] = None) -> UAVEvalDataset:
    """Load a dataset from disk if present, otherwise fall back to synthetic."""
    root = resolve_dataset_root(name, base)
    if root is not None and root.exists():
        ds = load_sequences(name, root, limit=limit)
        if len(ds) > 0:
            return ds
    return iter_synthetic_sequences(dataset=name, num_sequences=limit or 2)


def aggregate_bbox_stats(sequences: Iterable[Sequence]) -> dict:
    """Return basic sanity statistics for a set of sequences."""
    n_seq = 0
    n_frames = 0
    for seq in sequences:
        n_seq += 1
        n_frames += len(seq.frames)
    return {"num_sequences": n_seq, "num_frames": n_frames}


def flatten_boxes(sequences: SeqType[Sequence]) -> List[BBox]:
    out: List[BBox] = []
    for seq in sequences:
        for frame in seq.frames:
            out.append(frame.gt_box)
    return out
