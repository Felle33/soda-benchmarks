"""Helpers the catalog requires of a suite (benches/catalog.py), for the CNNs.

--dataset selects the input size. The torchvision networks take a 3-channel
square image; `residual` is the small network of the reusable-mode RTL tests.
"""

from __future__ import annotations

from benches.PolyBenchPyTorch.linear_algebra.utils import generate_mlir, resolve_dtype

__all__ = ["generate_mlir", "get_dataset_dimensions", "resolve_dtype"]

_IMAGE = {"TEST": 32, "MINI": 64, "SMALL": 112, "MEDIUM": 160, "LARGE": 224}
_DATASETS: dict[str, dict[str, dict[str, int]]] = {
    **{
        name: {d: {"batch": 1, "height": s, "width": s} for d, s in _IMAGE.items()}
        for name in ("resnet18", "resnet34", "squeezenet1_1")
    },
    "residual": {
        "TEST": {"batch": 1, "height": 5, "width": 7},
        "MINI": {"batch": 1, "height": 5, "width": 7},
        "SMALL": {"batch": 1, "height": 16, "width": 16},
    },
}


def get_dataset_dimensions(kernel: str, dataset: str) -> dict[str, int]:
    """Return the input dimensions of `kernel` for `dataset`.

    Raises:
        ValueError: If the kernel or the dataset is unknown.
    """
    if kernel not in _DATASETS:
        raise ValueError(f"Unknown kernel: '{kernel}'. Known kernels: {sorted(_DATASETS)}")
    sizes = _DATASETS[kernel]
    if dataset.upper() not in sizes:
        raise ValueError(f"Unknown dataset for {kernel}: '{dataset}'. Choose from {list(sizes)}")
    return dict(sizes[dataset.upper()])
