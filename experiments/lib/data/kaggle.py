"""Kaggle catalog backend: the 36-dataset local-CSV suite, loader, and elicitation-card metadata.

The per-dataset curation specifies the target column, leakage-column exclusions, CSV dialect,
and string->number converters, plus the EDA-driven schema selection. Only the *types* row of each ``EDA_descriptive_statistics.csv`` is
read (column_name -> inferred_type) — never the data-derived statistics.

Backend convention (mirrored by ``uci.py``): ``KAGGLE_DATASETS`` catalog dict, ``load(key) ->
(X, y)`` (finalized via ``common.finalize``), and ``card_meta(key)``. Keys are disjoint from the
UCI ``DATASETS`` keys — ``load_raw_numeric`` dispatches on membership. The continuous-only column
schema is the LLM-elicited ``col_types`` JSON (``lib.col_types`` CLI), the Kaggle analogue of
UCI's provider ``variables[type]``; absent -> no filtering.

Column names are sanitized at load (LightGBM rejects names containing JSON special characters);
the elicitation card reads columns through the same loader, so prior feature names always match
the fold columns.
"""

import json
import math
import re
from csv import reader as csv_reader
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype

from experiments.lib.data.common import finalize

KAGGLE_ROOT = Path(__file__).resolve().parents[3] / 'datasets' / 'kaggle'
# LLM-elicited per-column type schemas (the Kaggle analogue of UCI's provider `variables[type]`).
# Written by `python -m experiments.lib.col_types`; consumed by load_kaggle_dataset to keep ONLY
# 'Continuous' columns, matching UCI's continuous-only feature filter. Absent -> no filtering.
COL_TYPES_DIR = Path(__file__).resolve().parents[3] / 'results' / 'kaggle_col_types'

# Identifier / free-text columns dropped for every dataset.
COMMON_IDS = frozenset({
    '', 'id', 'ID', 'Id', 'No', 'RowNumber', 'number', 'instant', 'brokered_by', 'street',
    'geonameid', 'city_id_openweather', 'greenhouse_id', 'OrderNumber', '_SalesTeamID',
    '_CustomerID', '_StoreID', '_ProductID', 'addref', 'car_name',
})

TRUE_VALUES = {'true', 't', 'yes', 'y', '1'}
FALSE_VALUES = {'false', 'f', 'no', 'n', '0'}
NUMBER_RE = re.compile(r'[-+]?\d[\d,]*(?:\.\d+)?')
_LGBM_FORBIDDEN = re.compile(r'[",:\[\]{}\\]')       # JSON special chars LightGBM rejects


def _is_missing(value):
    return value is None or (isinstance(value, float) and math.isnan(value))


def _extract_number(value):
    if _is_missing(value):
        return np.nan
    match = NUMBER_RE.search(str(value).strip())
    if not match:
        return np.nan
    try:
        return float(match.group(0).replace(',', ''))
    except ValueError:
        return np.nan


def _indian_house_price(value):
    number = _extract_number(value)
    if not np.isfinite(number):
        return np.nan
    text = str(value).lower()
    if 'crore' in text or re.search(r'\bcr\b', text):
        return number * 10_000_000
    if 'lakh' in text or 'lac' in text:
        return number * 100_000
    return number


def _area(value):
    if _is_missing(value):
        return np.nan
    text = str(value).lower().replace(',', '')
    numbers = [float(m) for m in re.findall(r'\d+(?:\.\d+)?', text)]
    if not numbers:
        return np.nan
    result = float(np.mean(numbers[:2])) if '-' in text and len(numbers) >= 2 else numbers[0]
    if 'sq. meter' in text or 'sq meter' in text or 'sqm' in text:
        result *= 10.7639104167
    return result


def _boolean(value):
    if _is_missing(value):
        return np.nan
    if isinstance(value, (bool, np.bool_)):
        return float(value)
    text = str(value).strip().lower()
    if text in TRUE_VALUES:
        return 1.0
    if text in FALSE_VALUES:
        return 0.0
    return np.nan


CONVERTERS = {
    'number': _extract_number,
    'leading_number': _extract_number,
    'indian_house_price': _indian_house_price,
    'area': _area,
}


def _spec(label, folder, source_file, target_name, *, encoding='utf-8', sep=',', decimal='.',
          conversions=None, exclude=frozenset(), na_sentinels=(), caps=None):
    return {
        'label': label,
        'folder': folder,
        'source_file': source_file,
        'target_name': target_name,
        'encoding': encoding,
        'sep': sep,
        'decimal': decimal,
        'conversions': dict(conversions or {}),
        'exclude_columns': frozenset(exclude) | COMMON_IDS,
        'na_sentinels': tuple(na_sentinels),
        # {column: (lo, hi)} physically-impossible-range guard: values strictly outside
        # [lo, hi] are masked to NaN (the fold imputer then neutralizes them), the range
        # analogue of na_sentinels. Use lo/hi = None for a one-sided bound. Only for a few
        # data-entry errors (e.g. a 16-billion-m^2 house Area); genuine heavy tails are left
        # intact so real feature-range extrapolation is still measured.
        'caps': dict(caps or {}),
    }


# 36 Kaggle regression datasets (< 50k rows), keys disjoint from the UCI DATASETS keys.
KAGGLE_DATASETS = {
    'kc_house': _spec('King County House Sales', 'harlfoxem__housesalesprediction',
                      'kc_house_data.csv', 'price'),
    'ames_house': _spec('Ames House Prices', 'bjaton__housepricesadvancedregressiontechniquestrain',
                        'train.csv', 'SalePrice'),
    'ca_housing': _spec('California Housing Prices', 'shibumohapatra__house-price',
                        '1553768847-housing.csv', 'median_house_value'),
    'bengaluru_house': _spec('Bengaluru House Prices', 'sumanbera19__bengaluru-house-price-dataset',
                             'bengaluru_house_prices.csv', 'price',
                             conversions={'total_sqft': 'area', 'size': 'leading_number'}),
    # SQUARE_FT has data-entry errors up to 2.5e8 sq ft (>1e6 = 23 acres is impossible for a
    # dwelling); LATITUDE/LONGITUDE carry miscoded points beyond the physical +-90/+-180 range.
    'india_house': _spec('India House Price Prediction Challenge',
                         'anmolkumar__house-price-prediction-challenge',
                         'train.csv', 'TARGET(PRICE_IN_LACS)',
                         caps={'SQUARE_FT': (None, 1e6), 'LATITUDE': (-90, 90),
                               'LONGITUDE': (-180, 180)}),
    'paris_house': _spec('Paris Housing Prices', 'mssmartypants__paris-housing-price-prediction',
                         'ParisHousing.csv', 'price'),
    'house_jenil': _spec('Indian House Prices (Listings)', 'jenilhareshbhaighori__house-price-prediction',
                         'houses.csv', 'price',
                         conversions={'price': 'indian_house_price', 'bedRoom': 'leading_number',
                                      'bathroom': 'leading_number', 'noOfFloor': 'leading_number'},
                         exclude={'rate'}),
    # Area has 4 data-entry errors of 2.55e9-1.6e10 m^2 (legit max ~3600); >1e5 m^2 is impossible.
    'tehran_house': _spec('Tehran House Prices', 'valakhorasani__tehran-house-prices-dataset',
                          'TehranHouse.csv', 'Price', exclude={'Price(USD)'},
                          caps={'Area': (None, 1e5)}),
    'mumbai_rent': _spec('Mumbai Rental House Prices', 'bhavyadhingra00020__india-rental-house-price',
                         'Indian_housing_Mumbai_data.csv', 'price'),
    # Floor_area has 5 errors of 1.08e5-1.96e5 sq ft (legit max ~27k); >5e4 sq ft is impossible.
    'bd_house': _spec('Bangladesh House Prices', 'durjoychandrapaul__house-price-bangladesh',
                      'house_price_bd.csv', 'Price_in_taka',
                      conversions={'Price_in_taka': 'number'},
                      caps={'Floor_area': (None, 5e4)}),
    'insurance_usa': _spec('Medical Insurance Cost USA', 'ibrahimshahrukh__medical-insurance-cost-dataset-usa',
                           'medical_insurance_2026_kaggle.csv', 'charges',
                           exclude={'monthly_premium_est', 'charges_per_child'}),
    'family_income': _spec('Family Income and Expenditure', 'grosvenpaul__family-income-and-expenditure',
                           'Family Income and Expenditure.csv', 'Total Household Income'),
    'life_exp': _spec('Countries Life Expectancy', 'amirhosseinmirzaie__countries-life-expectancy',
                      'life_expectancy.csv', 'Life expectancy'),
    'life_exp_wb': _spec('Life Expectancy and Socio-Economic (World Bank)',
                         'mjshri23__life-expectancy-and-socio-economic-world-bank',
                         'life expectancy.csv', 'Life Expectancy World Bank'),
    'life_exp_who': _spec('Life Expectancy (WHO, Updated)', 'lashagoch__life-expectancy-who-updated',
                          'Life-Expectancy-Data-Updated.csv', 'Life_expectancy'),
    # Exact UCI mirrors (ccpp, concrete, seoul_bike_sharing, bike_sharing) are excluded to avoid
    # double-counting in the combined UCI+Kaggle pool; power_gen is a distinct dataset
    # (GENERATOR MW target) and is kept.
    'power_gen': _spec('Power Plant Generator Output', 'deepakburi062__power-plant-optimization-problem',
                       'Data.csv', 'GENERATOR MW'),
    'walmart': _spec('Walmart Weekly Sales', 'yasserh__walmart-dataset',
                     'Walmart.csv', 'Weekly_Sales'),
    'big_mart': _spec('Big Mart Sales', 'shivan118__big-mart-sales-prediction-datasets',
                      'train.csv', 'Item_Outlet_Sales'),
    'us_sales': _spec('US Regional Sales', 'talhabu__us-regional-sales-data',
                      'US_Regional_Sales_Data.csv', 'Unit Price'),
    'retail_sim': _spec('Retail Store Product Sales (Simulated)',
                        'mabubakrsiddiq__retail-store-product-sales-simulation-dataset',
                        'RetailStoreProductSalesDataset.csv', 'return_rate'),
    'used_cars': _spec('Used Car Prices', 'taeefnajib__used-car-price-prediction-dataset',
                       'used_cars.csv', 'price',
                       conversions={'price': 'number', 'milage': 'number'}),
    # CC has one 16000 cc row (engine displacement typo for 1600; legit max 2000).
    'toyota_corolla': _spec('Used Toyota Corolla Prices', 'vishakhdapat__price-of-used-toyota-corolla-cars',
                            'ToyotaCorolla.csv', 'Price', caps={'CC': (None, 3000)}),
    'uae_cars': _spec('UAE Used Car Prices', 'alikalwar__uae-used-car-prices-and-features-10k-listings',
                      'uae_used_cars_10k.csv', 'Price'),
    'cars_vrajesh': _spec('Used Car Sale Prices (India)', 'vrajesh0sharma7__used-car-price-prediction',
                          'Used_Car_Price_Prediction.csv', 'sale_price',
                          exclude={'broker_quote', 'original_price', 'emi_starts_from',
                                   'booking_down_pymnt'}),
    'cars_rohith': _spec('Used Car Prices (USD)', 'therohithanand__used-car-price-prediction',
                         'used_car_price_dataset_extended.csv', 'price_usd'),
    # -1 is the missing-value code for miles_per_gallon (masked, not a real 0-mpg car).
    'cars_msrp': _spec('Used Car MSRP (Extended)',
                       'anthonytherrien__extended-dataset-for-used-car-prices-regression',
                       'extended_data.csv', 'msrp', na_sentinels=(-1.0,)),
    'cars_scraped': _spec('Used Car Prices (Web-Scraped)', 'ayaz11__used-car-price-prediction',
                          'car_web_scraped_dataset.csv', 'price',
                          conversions={'price': 'number', 'miles': 'number'}),
    # Fertilizer/Pesticide each carry one out-of-scale error (4.8e9 / 1.6e7) far above the
    # otherwise-consistent per-district magnitudes; masked as impossible.
    'crop_yield_india': _spec('Crop Yield in Indian States', 'akshatgupta7__crop-yield-in-indian-states-dataset',
                              'crop_yield.csv', 'Yield', exclude={'Area', 'Production'},
                              caps={'Fertilizer': (None, 2e9), 'Pesticide': (None, 5e6)}),
    # -1 is ICRISAT's missing-value code (impossible for physical yield/production/area values;
    # 22 target rows + thousands of feature cells) — masked like air_quality_it's -200 sentinel.
    'rice_yield': _spec('Indian District Rice Yield (ICRISAT)', 'vineetkukreti__indian-agriculture-dataset',
                        'ICRISAT-District Level Data.csv', 'RICE YIELD (Kg per ha)',
                        exclude={'Dist Code', 'State Code', 'RICE AREA (1000 ha)',
                                 'RICE PRODUCTION (1000 tons)'},
                        na_sentinels=(-1.0,)),
    'crop_farm': _spec('Farm Crop Yield', 'govindaramsriram__crop-yield-of-a-farm',
                       'crop_yield_data.csv', 'crop_yield'),
    'greenhouse_yield': _spec('Greenhouse Crop Yields', 'moezalikhan__greenhouse-crop-yields-dataset',
                              'greenhouse_crop_yields.csv', 'yield_kg_per_m2'),
    # -200 is the well-known missing-value sentinel of the UCI Air Quality source (incl. the
    # CO(GT) target); left unmasked it would poison RMSE.
    'air_quality_it': _spec('Air Quality (Italian City)', 'fedesoriano__air-quality-data-set',
                            'AirQuality.csv', 'CO(GT)', sep=';', decimal=',',
                            na_sentinels=(-200.0,)),
    'pm25_india': _spec('Air Quality India (PM2.5)', 'fedesoriano__air-quality-data-in-india',
                        'air-quality-india.csv', 'PM2.5'),
    'pm25_beijing': _spec('Beijing Multi-Site Air Quality (Wanshouxigong PM2.5)',
                          'victorbonilla__beijing-multisite-airquality-data-data-set',
                          'PRSA_Data_20130301-20170228/PRSA_Data_Wanshouxigong_20130301-20170228.csv',
                          'PM2.5', exclude={'No'}),
}


def source_path(spec):
    return KAGGLE_ROOT / spec['folder'] / spec['source_file']


def _eda_types(spec):
    """column_name -> inferred_type from the folder's EDA_descriptive_statistics.csv file(s).

    Only the type column is read — the data-derived statistics never leave this parser. Sections
    are matched to the source file's stem (multiple CSVs can share one EDA file).
    """
    sections = []
    for path in sorted((source_path(spec).parent).rglob('EDA_descriptive_statistics.csv')):
        lines = path.read_text(encoding='utf-8-sig', errors='replace').splitlines()
        i = 0
        while i < len(lines):
            if not lines[i].startswith('dataset_name,'):
                i += 1
                continue
            name = next(csv_reader([lines[i]]))[1]
            i += 3                                       # skip shape + header rows
            types = {}
            while i < len(lines) and lines[i].strip():
                row = next(csv_reader([lines[i]]))
                if len(row) >= 2:
                    types[row[0]] = row[1]
                i += 1
            sections.append((name, types))
    stem = Path(spec['source_file']).stem.lower()
    for name, types in sections:
        if name.lower() == stem:
            return types
    for name, types in sections:
        if name.lower() in stem or stem in name.lower():
            return types
    if len(sections) == 1:
        return sections[0][1]
    return {}


def _convert_series(series, conversion, eda_type):
    if conversion:
        return series.map(CONVERTERS[conversion]).astype(float)
    if eda_type == 'boolean' or is_bool_dtype(series.dtype):
        return series.map(_boolean).astype(float)
    numeric = pd.to_numeric(series, errors='coerce').astype(float)
    missing = numeric.isna() & series.notna()
    if missing.any():
        numeric.loc[missing] = series.loc[missing].map(_extract_number)
    return numeric


def _select_features(spec, frame, eda):
    """Numeric input columns: EDA numeric/boolean (or pandas-numeric fallback), minus target /
    excluded / empty / Unnamed."""
    if spec['target_name'] not in frame.columns:
        raise KeyError(f"Target {spec['target_name']!r} is not present in {source_path(spec)}")
    features = []
    for column in frame.columns:
        if column == spec['target_name']:
            continue
        if column in spec['exclude_columns'] or not str(column).strip() \
                or str(column).startswith('Unnamed:'):
            continue
        if column in spec['conversions']:
            features.append(column)
        elif eda.get(column, '') in {'numeric', 'boolean'}:
            features.append(column)
        elif is_numeric_dtype(frame[column].dtype) or is_bool_dtype(frame[column].dtype):
            features.append(column)
    if not features:
        raise ValueError(f"No numeric input features selected for {spec['folder']}")
    return features


def sanitize_columns(names):
    """Replace LightGBM-forbidden JSON special characters; dedupe deterministically."""
    out, seen = [], set()
    for name in names:
        clean = _LGBM_FORBIDDEN.sub('_', str(name)).strip() or 'col'
        candidate, suffix = clean, 2
        while candidate in seen:
            candidate = f'{clean}_{suffix}'
            suffix += 1
        seen.add(candidate)
        out.append(candidate)
    return out


def load_col_types(key):
    """LLM-elicited {sanitized_column: type} for one Kaggle key, or None if not yet calibrated.

    Keyed by sanitized column name (the same names load_kaggle_dataset returns and the elicitation
    card presents), so filtering composes directly with the returned X.columns.
    """
    path = COL_TYPES_DIR / f'{key}.json'
    if not path.exists():
        return None
    return json.loads(path.read_text()).get('types', {})


def load_kaggle_dataset(key, apply_type_filter=True):
    """(X: numeric DataFrame with NaN cells preserved, y: float Series) for one catalog key.

    ``apply_type_filter`` keeps only Continuous columns when an LLM type schema exists (default,
    used by every model via load_raw_numeric); the type-calibration step passes False to see the
    full raw column set it must classify. No schema -> X unchanged (non-breaking); schema present
    but 0 columns survive -> raise, so the run loop drops the dataset exactly as UCI's numeric-only
    invariant drops all-categorical ones.
    """
    spec = KAGGLE_DATASETS[key]
    path = source_path(spec)
    if not path.exists():
        raise FileNotFoundError(path)
    frame = pd.read_csv(path, sep=spec['sep'], decimal=spec['decimal'],
                        encoding=spec['encoding'], low_memory=False)
    eda = _eda_types(spec)
    features = _select_features(spec, frame, eda)

    converted = pd.DataFrame(
        {column: _convert_series(frame[column], spec['conversions'].get(column),
                                 eda.get(column, ''))
         for column in [spec['target_name']] + features},
        index=frame.index)
    converted = converted.replace([np.inf, -np.inf], np.nan)
    if spec['na_sentinels']:
        converted = converted.mask(converted.isin(spec['na_sentinels']))
    for column, (lo, hi) in spec['caps'].items():
        if column in converted.columns:
            out = pd.Series(False, index=converted.index)
            if lo is not None:
                out |= converted[column] < lo
            if hi is not None:
                out |= converted[column] > hi
            converted.loc[out, column] = np.nan

    y = converted[spec['target_name']]
    X = converted[features]
    X.columns = sanitize_columns(X.columns)
    types = load_col_types(key) if apply_type_filter else None
    return finalize(
        X, y, spec['target_name'], types,
        empty_error=f'{key}: no Continuous features survive the LLM type filter (dataset dropped)',
        empty_rows_error=f'No rows with a finite target remain for {key}')


def load(key):
    """(X, y) for one Kaggle catalog key — the key-based twin of ``uci.load``."""
    return load_kaggle_dataset(key)


def card_meta(key: str) -> dict:
    """Dataset card for the GAM-prior elicitation: column names + target + title, names-only (no
    descriptions, no abstract). METADATA ONLY, no data values of any kind: no raw rows, no y values,
    no per-feature summary statistics, no split, no importance. Summary statistics would be computed
    over the whole dataset, so they would carry held-out covariate information into a prior that is
    reused on every fold.

    Smooth rules must be elicited on continuous features ONLY, exactly like UCI (which is
    continuous-only by provider metadata), so the LLM type schema is required — refuse to elicit
    smooth rules on the unfiltered columns."""
    ds = KAGGLE_DATASETS[key]
    if load_col_types(key) is None:
        raise ValueError(
            f'{key}: no col_types schema — run `python -m experiments.lib.col_types` '
            'first (the smooth calibration must see continuous features only)')
    X, _ = load(key)                        # continuous-only (col_types filter active); names only
    return {
        'dataset_key': key, 'label': ds['label'],
        'target': {'name': ds['target_name'], 'description': None, 'units': None},
        'features': [{'name': c, 'gloss': None, 'raw_description': None, 'units': None}
                     for c in X.columns],
        'abstract': '', 'source': 'kaggle_column_names',
    }
