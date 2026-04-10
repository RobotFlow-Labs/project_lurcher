"""Configuration schema and loader for LURCHER."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List

try:
    import tomllib
except Exception:  # pragma: no cover
    import tomli as tomllib


@dataclass(frozen=True)
class PaperConfig:
    title: str
    arxiv_id: str
    github: str


@dataclass(frozen=True)
class YOLO26Config:
    base_model: str
    finetuned_model: str
    imgsz: int
    conf_threshold: float
    iou_threshold: float


@dataclass(frozen=True)
class SGLAConfig:
    start_layer: int
    enabled_layers: int
    selector_hidden_dim: int


@dataclass(frozen=True)
class GGCAConfig:
    groups: int
    reduction: int


@dataclass(frozen=True)
class ORRConfig:
    mask_ratio: float
    block_size: int
    gaussian_sigma_scale: float


@dataclass(frozen=True)
class TrainConfig:
    epochs: int
    optimizer: str
    lr_backbone: float
    lr_head: float
    lr_drop_epoch: int
    batch_size_cuda: int
    batch_size_mlx: int
    train_datasets: List[str]
    eval_datasets: List[str]


@dataclass(frozen=True)
class LurcherConfig:
    codename: str
    wave: int
    paper: PaperConfig
    yolo26: YOLO26Config
    sgla: SGLAConfig
    ggca: GGCAConfig
    orr: ORRConfig
    training: TrainConfig



def load_config(path: str | Path = "configs/default.toml") -> LurcherConfig:
    data = tomllib.loads(Path(path).read_text(encoding="utf-8"))

    paper = data["paper"]
    yolo = data["yolo26"]
    sgla = data["sgla"]
    ggca = data["ggca"]
    orr = data["orr"]
    train = data["training"]
    project = data["project"]

    return LurcherConfig(
        codename=project["codename"],
        wave=int(project["wave"]),
        paper=PaperConfig(
            title=paper["title"],
            arxiv_id=paper["arxiv_id"],
            github=paper["github"],
        ),
        yolo26=YOLO26Config(
            base_model=yolo["base_model"],
            finetuned_model=yolo["finetuned_model"],
            imgsz=int(yolo["imgsz"]),
            conf_threshold=float(yolo["conf_threshold"]),
            iou_threshold=float(yolo["iou_threshold"]),
        ),
        sgla=SGLAConfig(
            start_layer=int(sgla["start_layer"]),
            enabled_layers=int(sgla["enabled_layers"]),
            selector_hidden_dim=int(sgla["selector_hidden_dim"]),
        ),
        ggca=GGCAConfig(
            groups=int(ggca["groups"]),
            reduction=int(ggca["reduction"]),
        ),
        orr=ORRConfig(
            mask_ratio=float(orr["mask_ratio"]),
            block_size=int(orr["block_size"]),
            gaussian_sigma_scale=float(orr["gaussian_sigma_scale"]),
        ),
        training=TrainConfig(
            epochs=int(train["epochs"]),
            optimizer=train["optimizer"],
            lr_backbone=float(train["lr_backbone"]),
            lr_head=float(train["lr_head"]),
            lr_drop_epoch=int(train["lr_drop_epoch"]),
            batch_size_cuda=int(train["batch_size_cuda"]),
            batch_size_mlx=int(train["batch_size_mlx"]),
            train_datasets=[str(x) for x in train["train_datasets"]],
            eval_datasets=[str(x) for x in train["eval_datasets"]],
        ),
    )
