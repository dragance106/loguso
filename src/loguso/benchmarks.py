from __future__ import annotations

"""
benchmarks.py

COCO categorical benchmark builders for loguso and benchmark runner experiments.
"""

from dataclasses import dataclass, field
import os
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

from .coco_categorical import (
    VALID_CATEGORIES,
    VALID_FUNCTION_INDICES,
    VALID_TOTAL_DIMENSIONS,
    CocoCategoricalSuite,
    block_size_for_total_dimension,
    validate_function_index,
    validate_total_dimension,
)


@dataclass
class BenchmarkSpec:
    name: str
    exp_func: Callable[..., float]
    arg_dict: Dict[str, Any]
    opt: str = "min"
    metadata: Dict[str, Any] = field(default_factory=dict)



@dataclass
class CocoCategoricalObjective:
    function_index: int
    total_dimension: int
    instances: int = 100
    _suite: Optional[CocoCategoricalSuite] = field(default=None, init=False, repr=False, compare=False)

    def __call__(self, **kwargs: Any) -> float:
        if self._suite is None:
            self._suite = CocoCategoricalSuite(total_dimension=self.total_dimension, instances=self.instances)
        return self._suite(
            f_index=self.function_index,
            int_args2=kwargs.get("int_args2", []),
            int_args4=kwargs.get("int_args4", []),
            int_args8=kwargs.get("int_args8", []),
            int_args16=kwargs.get("int_args16", []),
            real_args=kwargs.get("real_args", []),
            cat_args=kwargs.get("cat_args", []),
        )

    def __getstate__(self) -> Dict[str, Any]:
        state = dict(self.__dict__)
        state["_suite"] = None
        return state

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._suite = None


def _parse_selection(
    text: Optional[str],
    allowed: Sequence[int],
    label: str,
) -> List[int]:
    if text is None:
        return list(allowed)

    allowed_set = set(int(v) for v in allowed)
    values: List[int] = []
    for raw_part in str(text).split(','):
        part = raw_part.strip()
        if not part:
            continue
        if '-' in part:
            left, right = part.split('-', 1)
            start = int(left.strip())
            end = int(right.strip())
            step = 1 if start <= end else -1
            values.extend(range(start, end + step, step))
        else:
            values.append(int(part))

    deduped: List[int] = []
    seen = set()
    invalid: List[int] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        if value not in allowed_set:
            invalid.append(value)
        else:
            deduped.append(value)
    if invalid:
        raise ValueError(f"Unsupported {label}: {invalid}. Allowed values are {list(allowed)}.")
    if not deduped:
        raise ValueError(f"No valid {label} were selected.")
    return deduped


def parse_function_indices(text: Optional[str]) -> List[int]:
    return _parse_selection(text, VALID_FUNCTION_INDICES, 'function indices')


def parse_total_dimensions(text: Optional[str]) -> List[int]:
    return _parse_selection(text, VALID_TOTAL_DIMENSIONS, 'total dimensions')



def make_coco_categorical_benchmark(
    function_index: int,
    total_dimension: int,
    instances: int = 100,
    real_levels: int = 101,
) -> BenchmarkSpec:
    """Create one COCO categorical benchmark specification."""
    function_index = validate_function_index(function_index)
    total_dimension = validate_total_dimension(total_dimension)
    block_size = block_size_for_total_dimension(total_dimension)
    objective = CocoCategoricalObjective(
        function_index=function_index,
        total_dimension=total_dimension,
        instances=int(instances),
    )

    return BenchmarkSpec(
        name=f"COCO-MixInt-Categorical-f{function_index:02d}-d{total_dimension:03d}-i1to{int(instances)}",
        exp_func=objective,
        arg_dict={
            'int_args2': (block_size, np.arange(0, 2, dtype=int)),
            'int_args4': (block_size, np.arange(0, 4, dtype=int)),
            'int_args8': (block_size, np.arange(0, 8, dtype=int)),
            'int_args16': (block_size, np.arange(0, 16, dtype=int)),
            'real_args': (block_size, np.linspace(-5.0, 5.0, int(real_levels))),
            'cat_args': (block_size, list(VALID_CATEGORIES), 'c'),
        },
        opt='min',
        metadata={
            'family': 'coco_mixint_categorical',
            'function_index': function_index,
            'total_dimension': total_dimension,
            'instances': int(instances),
            'base_dimension': (5 * total_dimension) // 6,
            'categorical_block_size': block_size,
        },
    )

def build_coco_categorical_suite(
    function_indices: Optional[Sequence[int]] = None,
    total_dimensions: Optional[Sequence[int]] = None,
    instances: int = 100,
    real_levels: int = 101,
) -> Dict[str, BenchmarkSpec]:
    if function_indices is None:
        function_indices = list(VALID_FUNCTION_INDICES)
    if total_dimensions is None:
        total_dimensions = list(VALID_TOTAL_DIMENSIONS)

    validated_functions = [validate_function_index(v) for v in function_indices]
    validated_dimensions = [validate_total_dimension(v) for v in total_dimensions]

    suite: Dict[str, BenchmarkSpec] = {}
    for function_index in validated_functions:
        for total_dimension in validated_dimensions:
            spec = make_coco_categorical_benchmark(
                function_index=function_index,
                total_dimension=total_dimension,
                instances=instances,
                real_levels=real_levels,
            )
            suite[spec.name] = spec
    return suite


def _spec_to_runner_task(spec: BenchmarkSpec) -> Dict[str, Any]:
    return {
        'name': spec.name,
        'arg_dict': spec.arg_dict,
        'objective': spec.exp_func,
        'minimize': spec.opt == 'min',
        'metadata': dict(spec.metadata),
    }


def build_benchmark_suite(
    function_indices: Optional[Sequence[int]] = None,
    total_dimensions: Optional[Sequence[int]] = None,
    instances: int = 100,
    real_levels: int = 101,
    seed: int = 0,
) -> List[Dict[str, Any]]:
    del seed
    if function_indices is None:
        env_functions = os.environ.get('COCO_FUNCTIONS')
        function_indices = parse_function_indices(env_functions)
    if total_dimensions is None:
        env_dimensions = os.environ.get('COCO_DIMENSIONS')
        total_dimensions = parse_total_dimensions(env_dimensions)
    instances = int(os.environ.get('COCO_INSTANCES', instances))
    real_levels = int(os.environ.get('COCO_REAL_LEVELS', real_levels))

    suite = build_coco_categorical_suite(
        function_indices=function_indices,
        total_dimensions=total_dimensions,
        instances=instances,
        real_levels=real_levels,
    )
    return [_spec_to_runner_task(spec) for spec in suite.values()]


if __name__ == '__main__':
    import argparse

    def _first_point_from_arg_dict(arg_dict: Dict[str, Any]) -> Dict[str, Any]:
        kwargs: Dict[str, Any] = {}
        for key, value in arg_dict.items():
            if isinstance(value, tuple):
                if isinstance(value[0], int):
                    count = value[0]
                    domain = value[1]
                    kwargs[key] = [domain[0] for _ in range(count)]
                else:
                    kwargs[key] = value[0][0]
            else:
                kwargs[key] = value[0]
        return kwargs

    parser = argparse.ArgumentParser(description='Smoke test COCO categorical benchmark construction and evaluation.')
    parser.add_argument('--coco-functions', type=str, default=None, help='Comma-separated COCO functions or ranges, e.g. 1,3,5-8.')
    parser.add_argument('--coco-dimensions', type=str, default=None, help='Comma-separated total dimensions from 6,12,24,48,96,192.')
    parser.add_argument('--coco-instances', type=int, default=100, help='Number of COCO instances per function.')
    parser.add_argument('--real-levels', type=int, default=51, help='Number of discretization levels for real variables.')
    args = parser.parse_args()

    suite = build_coco_categorical_suite(
        function_indices=parse_function_indices(args.coco_functions),
        total_dimensions=parse_total_dimensions(args.coco_dimensions),
        instances=args.coco_instances,
        real_levels=args.real_levels,
    )
    for spec in suite.values():
        kwargs = _first_point_from_arg_dict(spec.arg_dict)
        _ = spec.exp_func(**kwargs)
    print(f'COCO categorical suite OK ({len(suite)} tasks)')
