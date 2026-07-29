"""UCI catalog backend: dataset catalog, loader, and elicitation-card metadata.

Backend convention (mirrored by ``kaggle.py``): a ``DATASETS`` catalog dict, ``load(key)``, and
``card_meta(key)`` for the offline GAM-prior elicitation. The continuous-only column schema comes
from the provider metadata ``variables[type]``.
"""

import pandas as pd
from ucimlrepo import fetch_ucirepo

from experiments.lib.data.common import finalize

# UCI regression datasets.
DATASETS = {'airfoil': {'label': 'Airfoil Self-Noise',
             'uci_id': 291,
             'feature_names': ['frequency',
                               'attack-angle',
                               'chord-length',
                               'free-stream-velocity',
                               'suction-side-displacement-thickness'],
             'target_name': 'scaled-sound-pressure'},
 'ccpp': {'label': 'Combined Cycle Power Plant',
          'uci_id': 294,
          'feature_names': ['AT', 'V', 'AP', 'RH'],
          'target_name': 'PE'},
 'energy_efficiency': {'label': 'Energy Efficiency',
                       'uci_id': 242,
                       'feature_names': ['X1_relative_compactness',
                                         'X2_surface_area',
                                         'X3_wall_area',
                                         'X4_roof_area',
                                         'X5_overall_height',
                                         'X6_orientation',
                                         'X7_glazing_area',
                                         'X8_glazing_area_distribution'],
                       'target_name': 'Y1'},
 'concrete': {'label': 'Concrete Compressive Strength',
              'uci_id': 165,
              'feature_names': ['Cement',
                                'Blast Furnace Slag',
                                'Fly Ash',
                                'Water',
                                'Superplasticizer',
                                'Coarse Aggregate',
                                'Fine Aggregate',
                                'Age'],
              'target_name': 'Concrete compressive strength'},
 'real_estate': {'label': 'Real Estate Valuation',
                 'uci_id': 477,
                 'feature_names': ['transaction_date',
                                   'house_age',
                                   'distance_to_mrt',
                                   'convenience_stores',
                                   'latitude',
                                   'longitude'],
                 'target_name': 'Y house price of unit area'},
 'bike_sharing': {'label': 'Bike Sharing',
                  'uci_id': 275,
                  'feature_names': ['dteday',
                                    'season',
                                    'yr',
                                    'mnth',
                                    'hr',
                                    'holiday',
                                    'weekday',
                                    'workingday',
                                    'weathersit',
                                    'temp',
                                    'atemp',
                                    'hum',
                                    'windspeed'],
                  'target_name': 'cnt',
                  'drop_columns': ['casual', 'registered']},  # leakage: casual + registered = cnt
 'seoul_bike_sharing': {'label': 'Seoul Bike Sharing Demand',
                        'uci_id': 560,
                        'target_name': 'Rented Bike Count',
                        'target_aliases': ['Rented Bike count', 'Rented_Bike_Count', 'Rented Bike Count ']},
 'auto_mpg': {'label': 'Auto MPG', 'uci_id': 9, 'target_name': 'mpg'},
 'superconductivity': {'label': 'Superconductivity Data',
                       'uci_id': 464,
                       'target_name': 'critical_temp',
                       'target_aliases': ['critical temperature',
                                          'critical_temp',
                                          'critical temperature of superconductor']},
 'wine_quality': {'label': 'Wine Quality',
                  'uci_id': 186,
                  'feature_names': ['fixed_acidity',
                                    'volatile_acidity',
                                    'citric_acid',
                                    'residual_sugar',
                                    'chlorides',
                                    'free_sulfur_dioxide',
                                    'total_sulfur_dioxide',
                                    'density',
                                    'pH',
                                    'sulphates',
                                    'alcohol'],
                  'target_name': 'quality',
                  'target_aliases': ['Quality', 'wine_quality']},
 'abalone': {'label': 'Abalone',
             'uci_id': 1,
             'target_name': 'Rings',
             'target_aliases': ['rings']},
 'forest_fires': {'label': 'Forest Fires',
                  'uci_id': 162,
                  'target_name': 'area',
                  'target_aliases': ['Area', 'burned_area']},
 'appliances_energy': {'label': 'Appliances Energy Prediction',
                       'uci_id': 374,
                       'target_name': 'Appliances',
                       'target_aliases': ['appliances'],
                       'drop_columns': ['rv1', 'rv2']},  # documented random-noise columns
 'parkinsons_telemonitoring': {'label': 'Parkinsons Telemonitoring',
                               'uci_id': 189,
                               'target_name': 'total_UPDRS',
                               'target_aliases': ['total_UPDRS', 'total UPDRS'],
                               'drop_columns': ['motor_UPDRS']},  # leakage: alternate UPDRS target
 'yacht_hydrodynamics': {'label': 'Yacht Hydrodynamics',
                         'uci_id': 243,
                         'feature_names': ['longitudinal_position_center_buoyancy',
                                           'prismatic_coefficient',
                                           'length_displacement_ratio',
                                           'beam_draught_ratio',
                                           'length_beam_ratio',
                                           'froude_number'],
                         'target_name': 'residuary_resistance',
                         'target_aliases': ['residuary resistance', 'Residuary resistance']},
 'automobile_price': {'label': 'Automobile Price',
                      'uci_id': 10,
                      'target_name': 'price',
                      'target_aliases': ['Price']},
 'communities_crime': {'label': 'Communities and Crime',
                       'uci_id': 183,
                       'target_name': 'ViolentCrimesPerPop',
                       'target_aliases': ['violent_crimes_per_pop', 'ViolentCrimesPerPop'],
                       'drop_columns': ['fold']},  # the provider's own CV assignment
 'electrical_grid_stability': {'label': 'Electrical Grid Stability',
                               'uci_id': 471,
                               # the provider also ships 'stabf', a categorical variant of 'stab'
                               'target_name': 'stab',
                               'target_aliases': ['stability', 'stab']},
 'gas_turbine_emissions': {'label': 'Gas Turbine Emissions',
                           'uci_id': 551,
                           'target_name': 'CO',
                           'target_aliases': ['CO', 'NOX']},
 'bias_correction_tmax': {'label': 'Bias Correction Tmax',
                          'uci_id': 514,
                          'target_name': 'Next_Tmax',
                          'target_aliases': ['Next_Tmax', 'Next Tmax'],
                          'drop_columns': ['Date']}}


def _rename_features_if_possible(X, ds):
    """Apply stable catalog-level feature names when UCI returns unnamed or inconsistent columns."""
    feature_names = ds.get('feature_names')
    if feature_names is not None and X.shape[1] == len(feature_names):
        X = X.copy()
        X.columns = feature_names
    return X


def _drop_configured_columns(X, ds):
    drop_cols = [c for c in ds.get('drop_columns', []) if c in X.columns]
    if drop_cols:
        X = X.drop(columns=drop_cols)
    return X


def _continuous_feature_names(raw):
    """Original-name set of role=Feature columns whose UCI metadata ``type`` is Continuous.

    Only Continuous columns are routable axes; Categorical / Binary / Integer columns (ordinals,
    counts, codes, IDs) are excluded because "beyond-range" is ill-defined for them.
    """
    v = raw.variables
    feats = v[v['role'] == 'Feature']
    return set(feats[feats['type'] == 'Continuous']['name'])


def _fetch_ucirepo_cached(uci_id):
    """``fetch_ucirepo`` with an opt-in on-disk download cache keyed by ``uci_id``.

    Enabled by the env var ``UCI_CACHE_DIR``; unset means no cache and a direct fetch.
    """
    import os
    cache_dir = os.environ.get('UCI_CACHE_DIR')
    if not cache_dir:
        return fetch_ucirepo(id=uci_id)
    import pickle
    from pathlib import Path
    p = Path(cache_dir) / f'{uci_id}.pkl'
    if p.exists():
        with open(p, 'rb') as fh:
            return pickle.load(fh)
    raw = fetch_ucirepo(id=uci_id)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, 'wb') as fh:
        pickle.dump(raw, fh)
    return raw


def load_uci_dataset(ds, raw=None):
    """Load a UCI catalog entry and return numeric X/y with stable column names.

    ``raw`` reuses an already-fetched ucimlrepo object instead of downloading again; None fetches
    it. Provider variation is handled here: targets exposed as features, renamed targets, and
    date / ID / leakage columns.
    """
    if raw is None:
        raw = _fetch_ucirepo_cached(ds['uci_id'])
    X = raw.data.features.copy()
    y = raw.data.targets.copy() if raw.data.targets is not None else None

    X = _rename_features_if_possible(X, ds)
    # Map the UCI Continuous decision (original column names) onto the possibly renamed columns.
    # The zip is POSITIONAL, not name-aligned: renaming preserves order and count, and some
    # catalog names differ from variables.name, so matching by final name alone would miss them.
    _orig_cols = list(raw.data.features.columns)
    _cont_orig = _continuous_feature_names(raw)
    types = {fin: 'Continuous' for orig, fin in zip(_orig_cols, X.columns) if orig in _cont_orig}

    target_candidates = [ds['target_name']] + ds.get('target_aliases', [])

    # Some UCI imports expose the response column inside X rather than raw.data.targets; extract
    # it before dropping or encoding feature columns.
    extracted_from_X = False
    for target_col in target_candidates:
        if target_col in X.columns:
            y = X[target_col].copy()
            X = X.drop(columns=[target_col])
            extracted_from_X = True
            break

    if not extracted_from_X:
        if isinstance(y, pd.DataFrame) and y.shape[1] > 0:
            match = next((c for c in target_candidates if c in y.columns), None)
            if match is None:
                raise ValueError(
                    f"Target {target_candidates} not found in raw.data.targets columns "
                    f"{list(y.columns)} for dataset {ds.get('label', ds['uci_id'])} — a provider "
                    "rename must not silently swap the regression target; add a target_alias.")
            y = y[match].copy()
        elif y is None or (hasattr(y, '__len__') and len(y) == 0):
            raise ValueError(
                f"Could not locate target {target_candidates} for dataset {ds.get('label', ds['uci_id'])}. "
                "Check UCI variable roles or add a target_alias."
            )
        else:
            y = pd.Series(y, name=ds['target_name'])

    X = _drop_configured_columns(X, ds)   # leakage / documented-noise columns only
    # Continuous-typed features form the extrapolation lane; everything else (including engineered
    # datetime columns, which are absent from variables) is aux.
    return finalize(X, y, ds['target_name'], types,
                    empty_error=f"No continuous feature columns for {ds.get('label', ds['uci_id'])}.")


def load(key):
    """(X, y, continuous) for one UCI catalog key — the key-based twin of ``kaggle.load``."""
    return load_uci_dataset(DATASETS[key])


# --------------------------------------------------------------------------------------------------
# Elicitation-card metadata (schema + prose only; never data values)
# --------------------------------------------------------------------------------------------------

def _clean(v):
    """NaN/empty -> None, else stripped str (UCI variable descriptions are often NaN)."""
    if v is None:
        return None
    try:
        if isinstance(v, float) and v != v:          # NaN
            return None
    except TypeError:
        pass
    s = str(v).strip()
    return s or None


def _md_get(obj, *keys):
    """Defensive nested access for the ucimlrepo metadata (dict- or attribute-style)."""
    for k in keys:
        if obj is None:
            return None
        obj = obj.get(k) if isinstance(obj, dict) else getattr(obj, k, None)
    return obj


def card_meta(key: str) -> dict:
    """Dataset card for the GAM-prior elicitation: column names, descriptions, units, abstract.

    Metadata only, never data values (no rows, no y, no summary statistics): the prior is reused on
    every fold, so any whole-dataset statistic would carry held-out information into it.
    """
    ds = DATASETS[key]
    raw = _fetch_ucirepo_cached(ds['uci_id'])
    md = raw.metadata
    abstract = _md_get(md, 'additional_info', 'summary') or _md_get(md, 'abstract') or ''

    raw_desc, raw_units = {}, {}
    variables = getattr(raw, 'variables', None)
    if variables is not None:
        for _, row in variables.iterrows():
            name = row.get('name')
            if name is not None:
                raw_desc[name] = _clean(row.get('description'))
                raw_units[name] = _clean(row.get('units'))

    # Continuous lane only: aux columns are never routed on, so the card is exactly the schema the
    # prior is elicited over.
    _, _, continuous = load_uci_dataset(ds, raw=raw)
    features = [{'name': c, 'raw_description': raw_desc.get(c), 'units': raw_units.get(c)}
                for c in continuous]

    tname = ds['target_name']
    return {
        'dataset_key': key, 'label': ds['label'],
        'target': {'name': tname, 'description': raw_desc.get(tname), 'units': raw_units.get(tname)},
        'features': features, 'abstract': abstract, 'source': 'uci_metadata',
    }
