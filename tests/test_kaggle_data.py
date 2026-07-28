"""Kaggle catalog + loader contract (local CSVs only, no network)."""

import numpy as np
import pandas as pd
import pytest

import json

from experiments.lib.data import (
    DATASETS,
    KAGGLE_DATASETS,
    feature_roles,
    geometry_columns,
    load_col_types,
    load_kaggle_dataset,
    load_raw_numeric,
    lookup_dataset,
    sanitize_columns,
    source_path,
)
from experiments.lib.data.kaggle import (
    _LGBM_FORBIDDEN,
    _area,
    _boolean,
    _extract_number,
    _indian_house_price,
)

_HAVE_DATA = all(source_path(s).exists() for s in KAGGLE_DATASETS.values())
needs_data = pytest.mark.skipif(not _HAVE_DATA, reason='local Kaggle CSVs not present')


# ---------- catalog sanity (no data needed) ----------

def test_catalog_has_34_disjoint_keys():
    assert len(KAGGLE_DATASETS) == 34
    assert not set(KAGGLE_DATASETS) & set(DATASETS)
    assert 'insurance_demo' not in KAGGLE_DATASETS
    # dropped 2026-07-27: the log-link continuation at the deepest depth multiplier
    # produced synthetic labels far above the observed range on this target
    assert 'aqi_global' not in KAGGLE_DATASETS
    # exact UCI mirrors excluded to avoid double-counting in the combined pool (power_gen retained)
    for mirror in ('ccpp_kaggle', 'ccpp_power', 'concrete_kaggle', 'seoul_bike_kaggle',
                   'bike_hourly', 'bike_dc'):
        assert mirror not in KAGGLE_DATASETS


def test_catalog_spec_shape():
    for key, spec in KAGGLE_DATASETS.items():
        assert spec['label'] and spec['target_name'], key
        assert spec['target_name'] not in spec['exclude_columns'], key
        for conv in spec['conversions'].values():
            assert conv in {'number', 'leading_number', 'indian_house_price', 'area'}, key


def test_lookup_dataset_covers_both_catalogs():
    assert lookup_dataset('concrete')['label'] == 'Concrete Compressive Strength'   # UCI catalog
    assert lookup_dataset('kc_house')['label'] == 'King County House Sales'          # Kaggle catalog


@needs_data
def test_catalog_files_exist_with_target_column():
    for key, spec in KAGGLE_DATASETS.items():
        path = source_path(spec)
        assert path.exists(), key
        header = pd.read_csv(path, sep=spec['sep'], encoding=spec['encoding'], nrows=0)
        assert spec['target_name'] in header.columns, key


# ---------- shared model features versus Continuous geometry ----------

def _write_schema(monkeypatch, tmp_path, key, types):
    monkeypatch.setattr('experiments.lib.data.kaggle.COL_TYPES_DIR', tmp_path)
    (tmp_path / f'{key}.json').write_text(json.dumps({'dataset_key': key, 'types': types}))


@needs_data
def test_type_schema_keeps_model_features_but_marks_only_continuous_geometry(
    monkeypatch, tmp_path
):
    full, _ = load_kaggle_dataset('kc_house', apply_type_filter=False)
    assert 'bedrooms' in full.columns and 'sqft_living' in full.columns
    types = {column: 'Continuous' for column in full.columns}
    types.update({'bedrooms': 'Integer', 'waterfront': 'Binary', 'view': 'Categorical'})
    _write_schema(monkeypatch, tmp_path, 'kc_house', types)
    assert load_col_types('kc_house') is not None
    X, _ = load_kaggle_dataset('kc_house')
    assert list(X.columns) == list(full.columns)
    roles = feature_roles(X)
    assert roles['bedrooms'] == 'numeric'
    assert roles['waterfront'] == roles['view'] == 'categorical'
    assert {'bedrooms', 'waterfront', 'view'}.isdisjoint(geometry_columns(X))
    assert {'sqft_living', 'sqft_lot'} <= set(geometry_columns(X))


@needs_data
def test_eda_categorical_roles_override_saved_numeric_schema(monkeypatch, tmp_path):
    full, _ = load_kaggle_dataset('life_exp_wb', apply_type_filter=False)
    roles = feature_roles(full)
    categorical = {
        column for column, role in roles.items() if role == 'categorical'
    }
    assert {'Region', 'IncomeGroup'} <= categorical
    types = {
        column: 'Continuous'
        for column, role in roles.items()
        if role != 'categorical'
    }
    # These stale labels must be ignored because EDA owns explicit categories.
    types.update({column: 'Continuous' for column in categorical})
    _write_schema(monkeypatch, tmp_path, 'life_exp_wb', types)
    X, _ = load_kaggle_dataset('life_exp_wb')
    loaded_roles = feature_roles(X)
    assert all(loaded_roles[column] == 'categorical' for column in categorical)
    assert categorical.isdisjoint(geometry_columns(X))


@needs_data
def test_type_schema_is_required(monkeypatch, tmp_path):
    monkeypatch.setattr('experiments.lib.data.kaggle.COL_TYPES_DIR', tmp_path)  # empty dir
    with pytest.raises(ValueError, match='missing required feature-role schema'):
        load_kaggle_dataset('kc_house')


def test_invalid_type_schema_fails_closed(monkeypatch, tmp_path):
    _write_schema(monkeypatch, tmp_path, 'kc_house', {'sqft_living': 'Continous'})
    with pytest.raises(ValueError, match='invalid feature-role schema'):
        load_col_types('kc_house')


@needs_data
def test_incomplete_type_schema_fails_closed(monkeypatch, tmp_path):
    _write_schema(monkeypatch, tmp_path, 'kc_house', {'bedrooms': 'Integer', 'view': 'Categorical'})
    with pytest.raises(ValueError, match='schema omits numeric field'):
        load_kaggle_dataset('kc_house')


@needs_data
def test_type_calibration_card_and_prompt():
    from experiments.lib.col_types import build_type_prompt, fetch_type_card
    card = fetch_type_card('kc_house')                            # numeric columns + describe-stats
    assert card['features'] and all('stats' in f for f in card['features'])
    categorical = {
        column
        for column, role in feature_roles(
            load_kaggle_dataset('kc_house', apply_type_filter=False)[0]
        ).items()
        if role == 'categorical'
    }
    assert categorical.isdisjoint(
        {feature['name'] for feature in card['features']}
    )
    _, user = build_type_prompt(card)
    assert 'Continuous|Integer|Categorical|Binary' in user
    assert 'bedrooms' in user and 'obs range' in user            # names + stats reach the prompt
    with pytest.raises(ValueError, match='Kaggle-only'):
        fetch_type_card('concrete')                              # UCI keys use provider metadata


def test_type_calibration_requires_exact_card_coverage(monkeypatch):
    import experiments.lib.col_types as col_types
    card = {
        'dataset_key': 'demo',
        'label': 'Demo',
        'target': {'name': 'y'},
        'features': [
            {'name': 'x0', 'stats': {}},
            {'name': 'x1', 'stats': {}},
        ],
    }
    monkeypatch.setattr(col_types, 'load_dotenv', lambda: None)
    monkeypatch.setattr(
        col_types,
        'bedrock_chat',
        lambda *args, **kwargs: ('test-model', '{"types":{"x0":"Continuous"}}'),
    )
    with pytest.raises(ValueError, match='exactly the requested numeric columns'):
        col_types.calibrate_types(card)


# ---------- string-to-numeric converters ----------

def test_extract_number():
    assert _extract_number('$1,234.5 total') == 1234.5
    assert _extract_number('4 BHK') == 4.0
    assert np.isnan(_extract_number('n/a'))
    assert np.isnan(_extract_number(None))


def test_indian_house_price():
    assert _indian_house_price('2.5 Crore') == 25_000_000.0
    assert _indian_house_price('75 Lakh') == 7_500_000.0
    assert _indian_house_price('90 lac') == 9_000_000.0
    assert _indian_house_price('1234567') == 1234567.0


def test_area():
    assert _area('1200') == 1200.0
    assert _area('1000 - 1200') == 1100.0
    assert _area('100 sq. meter') == pytest.approx(1076.39104167)
    assert np.isnan(_area('unknown'))


def test_boolean():
    assert _boolean('yes') == 1.0
    assert _boolean('F') == 0.0
    assert _boolean(True) == 1.0
    assert np.isnan(_boolean('maybe'))


def test_sanitize_columns_removes_forbidden_and_dedupes():
    out = sanitize_columns(['a:b', 'a_b', 'PM2.5', 'x[0]', 'x_0_'])
    assert out[0] == 'a_b' and out[1] == 'a_b_2'          # collision deduped
    assert out[2] == 'PM2.5'                              # dot is fine
    for name in out:
        assert not _LGBM_FORBIDDEN.search(name)


# ---------- loader contract on representative datasets ----------

@needs_data
@pytest.mark.parametrize('key', ['insurance_usa', 'bengaluru_house', 'air_quality_it'])
def test_loader_contract(key):
    X, y = load_kaggle_dataset(key)
    spec = KAGGLE_DATASETS[key]
    assert isinstance(X, pd.DataFrame) and isinstance(y, pd.Series)
    assert len(X) == len(y) > 100
    assert list(X.index) == list(range(len(X)))           # clean RangeIndex
    assert y.notna().all() and np.isfinite(y).all()       # NaN-target rows dropped
    assert y.name == spec['target_name']
    roles = feature_roles(X)
    assert set(roles) == set(X.columns)
    assert geometry_columns(X)
    for column, role in roles.items():
        if role != 'categorical':
            assert X[column].dtype == float
    for col in X.columns:
        assert not _LGBM_FORBIDDEN.search(col), col
    for banned in spec['exclude_columns']:
        assert banned not in X.columns


@needs_data
def test_insurance_semantics():
    # Raw select/convert layer retains useful numeric and categorical fields; free text stays out.
    X, y = load_kaggle_dataset('insurance_usa', apply_type_filter=False)
    assert {'age', 'bmi'} <= set(X.columns)
    # All three exclusions are algebraic/binning functions of the response.
    assert not {
        'monthly_premium_est',
        'charges_per_child',
        'insurance_tier',
    } & set(X.columns)
    assert y.min() > 0


@needs_data
def test_tehran_target_conversion_is_excluded():
    X, _ = load_kaggle_dataset('tehran_house')
    assert 'Price(USD)' not in X.columns


@needs_data
def test_bengaluru_conversions_applied():
    X, _ = load_kaggle_dataset('bengaluru_house', apply_type_filter=False)  # converter layer, pre type-filter
    assert {'total_sqft', 'size'} <= set(X.columns)       # string columns rescued by converters
    assert X['total_sqft'].max() > 100                    # areas parsed to numbers
    assert X['total_sqft'].dtype == X['size'].dtype == float
    assert feature_roles(X)['size'] == 'continuous'


@needs_data
def test_converter_field_rejects_categorical_saved_role(monkeypatch, tmp_path):
    types = dict(load_col_types('bengaluru_house'))
    types['size'] = 'Categorical'
    _write_schema(monkeypatch, tmp_path, 'bengaluru_house', types)
    with pytest.raises(ValueError, match='converted numeric field'):
        load_kaggle_dataset('bengaluru_house')


@needs_data
def test_listing_converters_override_raw_eda_categorical_label():
    X, _ = load_kaggle_dataset('house_jenil', apply_type_filter=False)
    converted = {'bedRoom', 'bathroom', 'noOfFloor'}
    assert converted <= set(X.columns)
    assert all(X[column].dtype == float for column in converted)
    assert all(feature_roles(X)[column] == 'continuous' for column in converted)


@needs_data
def test_air_quality_sentinel_removed():
    X, y = load_kaggle_dataset('air_quality_it')
    assert (y > -200).all()                               # -200 target rows dropped
    assert not (X == -200).any().any()                    # feature sentinels -> NaN (fold-imputed)
    assert y.max() > 1                                    # decimal=',' parsed correctly


@needs_data
def test_load_raw_numeric_dispatch():
    X, y = load_raw_numeric('insurance_usa')
    assert isinstance(X, pd.DataFrame) and len(X) == len(y)
    assert y.dtype == float


@needs_data
@pytest.mark.parametrize(
    ('key', 'categorical_columns'),
    [
        ('life_exp_wb', {'Region', 'IncomeGroup'}),
        ('rice_yield', {'State Name'}),
        ('bd_house', {'Floor_no', 'Occupancy_status', 'City'}),
        ('life_exp', {'Year', 'Status'}),
    ],
)
def test_quartet_categorical_features_survive_for_model_fitting(
    key, categorical_columns
):
    X, _ = load_kaggle_dataset(key)
    roles = feature_roles(X)
    assert categorical_columns <= set(X.columns)
    assert all(roles[column] == 'categorical' for column in categorical_columns)
    assert categorical_columns.isdisjoint(geometry_columns(X))
