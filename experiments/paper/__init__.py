"""Paper-deliverables pipeline.

Independent, additive layer that generates the paper's tables and figures into
results/paper/ (never touching results/benchmark_all/). Group A rows are
copied from the stored canonical tables; Group B correctors are re-run
unclipped; TAILOR ablations are gam-only splices into per-variant copies.
"""
