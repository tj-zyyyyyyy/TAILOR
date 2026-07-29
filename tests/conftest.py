"""OpenMP must be pinned to one thread for the whole test session.

The assignment is unconditional rather than `setdefault` on purpose: an inherited
`OMP_NUM_THREADS` (SLURM and many dev shells export one) must not win.
"""

import os

os.environ['OMP_NUM_THREADS'] = '1'


def upper_smooths(mapping: dict) -> dict:
    """{feat: SmoothSpec} -> {(feat, 'upper'): SmoothSpec}, for upper-only test priors."""
    return {(feat, 'upper'): spec for feat, spec in mapping.items()}
