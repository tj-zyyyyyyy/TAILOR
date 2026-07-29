"""Paper pipeline: the benchmark runs and the deliverables built from them.

Everything lives under results/paper/. ``runs`` orchestrates the benchmark runs
into runs/<name>/, the canonical k=1 table among them; ``groupb`` re-runs the
OOD-replacement correctors unclipped; ``rules_variants`` writes the prior
controls; ``analysis`` and ``figures`` read those and write the tables and
figures beside them. Group A rows and the TAILOR row are read from the k-matched
run table, and the TAILOR ablations are gam-only splices into per-variant copies
of the canonical one.
"""
