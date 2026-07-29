"""Prior-JSON rewrites for the ablation table (no benchmark code involved).

Each writer copies the 50 canonical rules JSONs into a variant directory under
results/paper/, edited per variant; ``run_benchmark --gam-only <dir>`` then
consumes them. Validation is delegated to ``gam_rules.from_dict`` (every file
is round-tripped through it before writing).

Variants:
- random:   direction ~ U{-1,+1}, regime ~ U{4 regimes}, confidence := 1.0,
            elicited target support KEPT (bounded classes need real bounds).
- identity: target.support := 'real' (bounds nulled); rules untouched.

Usage: python -m experiments.paper.rules_variants [--variants random,identity]
"""

import argparse
import copy
import hashlib
import json

import numpy as np

from experiments.paper.config import PAPER_OUT
from experiments.paper.runlog import task
from experiments.method.config import RULES_DIRS
from experiments.method.gam_rules import REGIMES, from_dict, iter_rule_dicts, iter_rule_docs

MASTER_SEED = 42


def _seed(*parts):
    """Per-(dataset, feature[, side]) seed that is stable across processes.

    A digest rather than ``hash``, whose string salt changes every interpreter run.
    """
    key = '\x1f'.join(str(p) for p in parts).encode()
    return int.from_bytes(hashlib.blake2b(key, digest_size=4).digest(), 'big')


def _rule_seed(dataset_key, feat, side):
    """The draw for one (dataset, feature, side); the UPPER side omits ``side`` from the digest.

    The label must enter on the lower side, or both sides of a feature would share one draw.
    Omitting it on the upper side is the only reason the committed ``results/paper/rules_random/``
    JSONs regenerate byte-for-byte from this code.
    """
    parts = (MASTER_SEED, dataset_key, feat) if side == 'upper' else (MASTER_SEED, dataset_key, feat,
                                                                     side)
    return _seed(*parts)


def _iter_canonical():
    for suite in ('uci', 'kaggle'):
        yield from iter_rule_docs(RULES_DIRS[suite])


def _write(variant_dir, doc):
    from_dict(doc)  # validation: raises on any schema violation
    variant_dir.mkdir(parents=True, exist_ok=True)
    (variant_dir / f'{doc["dataset_key"]}.json').write_text(json.dumps(doc, indent=2, sort_keys=True))


def write_random():
    out = PAPER_OUT / 'rules_random'
    for doc in _iter_canonical():
        doc = copy.deepcopy(doc)
        # iter_rule_dicts hands back the document's own rule object, so the edits below land in
        # `doc` itself under either schema version.
        for feat, side, rule in iter_rule_dicts(doc):
            rng = np.random.default_rng(_rule_seed(doc['dataset_key'], feat, side))
            rule['direction'] = int(rng.choice([-1, 1]))
            rule['regime'] = str(rng.choice(REGIMES))
            rule['confidence'] = 1.0
            rule['rationale'] = 'random control'
        _write(out, doc)
    return out


def write_identity():
    out = PAPER_OUT / 'rules_identity'
    for doc in _iter_canonical():
        doc = copy.deepcopy(doc)
        doc['target'] = {'support': 'real', 'lower': None, 'upper': None,
                         'rationale': 'identity-transform ablation'}
        _write(out, doc)
    return out


WRITERS = {'random': write_random, 'identity': write_identity}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variants', default='random,identity')
    args = ap.parse_args()
    for name in args.variants.split(','):
        with task('rules_variant', variant=name):
            WRITERS[name]()


if __name__ == '__main__':
    main()
