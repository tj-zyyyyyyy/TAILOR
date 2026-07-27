"""Prior-JSON rewrites for the ablation table (no benchmark code involved).

Each writer copies the 51 canonical rules JSONs into a variant directory under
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
from experiments.method.gam_rules import from_dict

REGIMES = ('steady', 'decelerating', 'accelerating', 'turning')
MASTER_SEED = 42


def _seed(*parts):
    """Per-(dataset, feature) seed that is stable across processes.

    Python's ``hash`` of a str is salted per interpreter run, so seeding from it would draw a
    different random control on every invocation and the released JSONs could not be regenerated
    from the code. A digest of the same parts fixes the stream.
    """
    key = '\x1f'.join(str(p) for p in parts).encode()
    return int.from_bytes(hashlib.blake2b(key, digest_size=4).digest(), 'big')


def _iter_canonical():
    for suite in ('uci', 'kaggle'):
        for path in sorted(RULES_DIRS[suite].glob('*.json')):
            yield json.loads(path.read_text())


def _write(variant_dir, doc):
    from_dict(doc)  # validation: raises on any schema violation
    variant_dir.mkdir(parents=True, exist_ok=True)
    (variant_dir / f'{doc["dataset_key"]}.json').write_text(json.dumps(doc, indent=2, sort_keys=True))


def write_random():
    out = PAPER_OUT / 'rules_random'
    for doc in _iter_canonical():
        doc = copy.deepcopy(doc)
        for feat, rule in doc['feature_rules'].items():
            rng = np.random.default_rng(_seed(MASTER_SEED, doc['dataset_key'], feat))
            rule['direction'] = int(rng.choice([-1, 1]))
            rule['regime'] = str(rng.choice(REGIMES))
            rule['confidence'] = 1.0
            rule['rationale'] = 'random control'
        doc['meta'] = {**doc.get('meta', {}), 'variant': 'random', 'seed': MASTER_SEED}
        _write(out, doc)
    return out


def write_identity():
    out = PAPER_OUT / 'rules_identity'
    for doc in _iter_canonical():
        doc = copy.deepcopy(doc)
        doc['target'] = {'support': 'real', 'lower': None, 'upper': None,
                         'rationale': 'identity-transform ablation'}
        doc['meta'] = {**doc.get('meta', {}), 'variant': 'identity'}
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
