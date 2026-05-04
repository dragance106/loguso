"""Public package interface for LOGUSO."""

from .benchmarks import (
    BenchmarkSpec,
    build_benchmark_suite,
    build_coco_categorical_suite,
    make_coco_categorical_benchmark,
    parse_function_indices,
    parse_total_dimensions,
)
from .coco_categorical import (
    VALID_CATEGORIES,
    VALID_FUNCTION_INDICES,
    VALID_TOTAL_DIMENSIONS,
    CocoCategoricalSuite,
    categorical_to_instance,
    coco_categorical,
)
from .mipt import inter_dist, mipt, proj_dist
from .optimizer import LocalSearchConfig, loguso
from .uncertainty import APosterioriUncertainty, MIPTUncertainty, VoronoiUncertainty

__all__ = [
    "APosterioriUncertainty",
    "BenchmarkSpec",
    "CocoCategoricalSuite",
    "LocalSearchConfig",
    "MIPTUncertainty",
    "VALID_CATEGORIES",
    "VALID_FUNCTION_INDICES",
    "VALID_TOTAL_DIMENSIONS",
    "VoronoiUncertainty",
    "build_benchmark_suite",
    "build_coco_categorical_suite",
    "categorical_to_instance",
    "coco_categorical",
    "inter_dist",
    "loguso",
    "make_coco_categorical_benchmark",
    "mipt",
    "parse_function_indices",
    "parse_total_dimensions",
    "proj_dist",
]

__version__ = "1.0.0"
