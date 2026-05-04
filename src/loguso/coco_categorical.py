"""
Categorical extension of COCO BBOB mixed-integer benchmarks.

Categorical variables are mapped to COCO instance numbers via a stable hash.
The native COCO mixed-integer search vector still contains only integer and
real coordinates.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

try:
    import cocoex
except Exception:  # pragma: no cover - optional dependency
    cocoex = None


VALID_TOTAL_DIMENSIONS = (6, 12, 24, 48, 96, 192)
VALID_FUNCTION_INDICES = tuple(range(1, 25))
VALID_CATEGORIES = ("A", "B", "C", "D", "E")
_FNV_64_OFFSET = 14695981039346656037
_FNV_64_PRIME = 1099511628211


def validate_total_dimension(total_dimension: int) -> int:
    """Validate the public expanded dimension and return it as an int."""
    try:
        total_dimension = int(total_dimension)
    except (TypeError, ValueError) as exc:
        raise ValueError("total_dimension must be an integer.") from exc

    if total_dimension not in VALID_TOTAL_DIMENSIONS:
        raise ValueError(
            "Unsupported total_dimension. Expected one of "
            f"{VALID_TOTAL_DIMENSIONS}, got {total_dimension}."
        )
    return total_dimension


def total_to_base_dimension(total_dimension: int) -> int:
    """Map the expanded public dimension to the native COCO dimension."""
    total_dimension = validate_total_dimension(total_dimension)
    return (5 * total_dimension) // 6


def block_size_for_total_dimension(total_dimension: int) -> int:
    """Return the per-block size for grouped int/real/categorical arguments."""
    total_dimension = validate_total_dimension(total_dimension)
    return total_dimension // 6


def fnv1a_64(data: bytes) -> int:
    """Compute the 64-bit FNV-1a hash."""
    value = _FNV_64_OFFSET
    for byte in data:
        value ^= byte
        value = (value * _FNV_64_PRIME) & 0xFFFFFFFFFFFFFFFF
    return value


def categorical_to_instance(cat_args: Sequence[str], instances: int) -> int:
    """Map the categorical block to a COCO instance number in 1..instances."""
    if instances < 1:
        raise ValueError(f"instances must be >= 1, got {instances}.")

    normalized = []
    for value in cat_args:
        if value not in VALID_CATEGORIES:
            raise ValueError(
                f"Invalid categorical value {value!r}. "
                f"Expected one of {VALID_CATEGORIES}."
            )
        normalized.append(value)

    payload = "|".join(normalized).encode("utf-8")
    return (fnv1a_64(payload) % instances) + 1


def validate_function_index(f_index: int) -> int:
    """Validate the COCO function index."""
    try:
        f_index = int(f_index)
    except (TypeError, ValueError) as exc:
        raise ValueError("f_index must be an integer.") from exc

    if f_index not in VALID_FUNCTION_INDICES:
        raise ValueError(
            f"Unsupported f_index {f_index}. Expected an integer in 1..24."
        )
    return f_index


def _coerce_numeric_block(
    values: Iterable[object],
    name: str,
    expected_len: int,
    allowed_values: set[int] | None = None,
) -> list[float] | list[int]:
    seq = list(values)
    if len(seq) != expected_len:
        raise ValueError(
            f"{name} must contain exactly {expected_len} values, got {len(seq)}."
        )

    if allowed_values is None:
        coerced: list[float] = []
        for value in seq:
            try:
                coerced.append(float(value))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{name} must contain numeric values.") from exc
        return coerced

    coerced_ints: list[int] = []
    for value in seq:
        try:
            integer = int(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must contain integer values.") from exc
        if integer != value and not isinstance(value, int):
            if float(integer) != float(value):
                raise ValueError(f"{name} must contain only integer values.")
        if integer not in allowed_values:
            raise ValueError(
                f"{name} contains invalid value {value!r}. "
                f"Allowed values are {sorted(allowed_values)}."
            )
        coerced_ints.append(integer)
    return coerced_ints


def _coerce_categorical_block(
    values: Iterable[object],
    expected_len: int,
) -> list[str]:
    seq = list(values)
    if len(seq) != expected_len:
        raise ValueError(
            f"cat_args must contain exactly {expected_len} values, got {len(seq)}."
        )
    normalized: list[str] = []
    for value in seq:
        if not isinstance(value, str):
            raise ValueError(
                f"cat_args must contain strings from {VALID_CATEGORIES}, got {value!r}."
            )
        if value not in VALID_CATEGORIES:
            raise ValueError(
                f"Invalid categorical value {value!r}. "
                f"Expected one of {VALID_CATEGORIES}."
            )
        normalized.append(value)
    return normalized


@dataclass
class CocoCategoricalSuite:
    """Wrapper around a COCO bbob-mixint suite with categorical instance routing."""

    total_dimension: int
    instances: int = 100

    def __post_init__(self) -> None:
        self.total_dimension = validate_total_dimension(self.total_dimension)
        self.block_size = block_size_for_total_dimension(self.total_dimension)
        self.base_dimension = total_to_base_dimension(self.total_dimension)

        try:
            self.instances = int(self.instances)
        except (TypeError, ValueError) as exc:
            raise ValueError("instances must be an integer.") from exc
        if self.instances < 1:
            raise ValueError(f"instances must be >= 1, got {self.instances}.")

        if cocoex is None:
            raise ImportError(
                "cocoex is not installed. Install COCO's Python bindings to use "
                "CocoCategoricalSuite."
            )

        self.suite = cocoex.Suite(
            "bbob-mixint",
            f"instances: 1-{self.instances}",
            f"dimensions: {self.base_dimension}",
        )

    def __call__(
        self,
        f_index: int,
        int_args2: Sequence[object],
        int_args4: Sequence[object],
        int_args8: Sequence[object],
        int_args16: Sequence[object],
        real_args: Sequence[object],
        cat_args: Sequence[object],
    ) -> float:
        f_index = validate_function_index(f_index)
        int_args2_valid = _coerce_numeric_block(
            int_args2, "int_args2", self.block_size, allowed_values={0, 1}
        )
        int_args4_valid = _coerce_numeric_block(
            int_args4, "int_args4", self.block_size, allowed_values={0, 1, 2, 3}
        )
        int_args8_valid = _coerce_numeric_block(
            int_args8, "int_args8", self.block_size, allowed_values=set(range(8))
        )
        int_args16_valid = _coerce_numeric_block(
            int_args16, "int_args16", self.block_size, allowed_values=set(range(16))
        )
        real_args_valid = _coerce_numeric_block(
            real_args, "real_args", self.block_size, allowed_values=None
        )
        cat_args_valid = _coerce_categorical_block(cat_args, self.block_size)

        instance = categorical_to_instance(cat_args_valid, self.instances)
        vector = (
            int_args2_valid
            + int_args4_valid
            + int_args8_valid
            + int_args16_valid
            + real_args_valid
        )

        problem = self.suite.get_problem_by_function_dimension_instance(
            f_index, self.base_dimension, instance
        )
        try:
            return float(problem(vector))
        finally:
            problem.free()


def coco_categorical(
    total_dimension: int,
    f_index: int,
    int_args2: Sequence[object],
    int_args4: Sequence[object],
    int_args8: Sequence[object],
    int_args16: Sequence[object],
    real_args: Sequence[object],
    cat_args: Sequence[object],
    instances: int = 100,
) -> float:
    """Convenience entrypoint for one-off evaluation."""
    suite = CocoCategoricalSuite(total_dimension=total_dimension, instances=instances)
    return suite(
        f_index=f_index,
        int_args2=int_args2,
        int_args4=int_args4,
        int_args8=int_args8,
        int_args16=int_args16,
        real_args=real_args,
        cat_args=cat_args,
    )
