"""Shared, serializable input contract and model-specific preprocessing."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted


def feature_columns(config: dict) -> list[str]:
    """Full feature list (base + derived) consumed by the ColumnTransformer."""
    f = config['features']
    return (f['time_hhmm'] + f['temporal'] + f['categorical'] + f['numeric']
            + f.get('derived_binary', []) + f.get('target_rate', []) + f.get('traffic', []))


def base_feature_columns(config: dict) -> list[str]:
    """Raw features expected in the input frame, before FeatureEngineer runs."""
    f = config['features']
    return f['time_hhmm'] + f['temporal'] + f['categorical'] + f['numeric']


def _numeric_feature_columns(config: dict) -> list[str]:
    """Return every feature expected to hold a number, AIRLINE_ID included."""
    f = config['features']
    return (f['time_hhmm'] + f['temporal'] + f['numeric'] + ['AIRLINE_ID']
            + f.get('derived_binary', []) + f.get('target_rate', []) + f.get('traffic', []))


def _is_whole_number(values: pd.Series) -> pd.Series:
    """Return a boolean mask that is True where a value has no fractional part."""
    return values % 1 == 0


class FlightInputAdapter(BaseEstimator, TransformerMixin):
    """Accept BTS or EDA column names and validate required features.

    Maps BTS column names to their EDA equivalents, derives YEAR, MONTH
    and DAY_OF_WEEK from FL_DATE when present, validates value
    ranges, and normalises categorical strings. Extra columns are
    dropped and row order is preserved. YEAR is kept as a transient
    column when available so that FeatureEngineer can build a cross-year
    temporal index; it never reaches the ColumnTransformer.
    """

    def __init__(self, config: dict) -> None:
        self.config = config

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> 'FlightInputAdapter':
        """Validate the training input. The adapter learns no state."""
        self.transform(X)
        self.fitted_ = True
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Return a validated DataFrame with EDA column names and clean types.

        Each line below is one step of the contract, in order. The step
        names say what happens; the detail lives in the helper methods.

        Raises:
            ValueError: If the input is malformed, has missing features or
                contains out-of-range values.
        """
        data = self._copy_valid_frame(X)
        data = self._rename_bts_to_eda(data)
        data = self._add_calendar_features(data)
        data = self._keep_required_features(data)
        data = self._coerce_numeric_columns(data)
        self._check_value_ranges(data)
        data = self._clean_categorical_text(data)
        return data

    def _copy_valid_frame(self, X: pd.DataFrame) -> pd.DataFrame:
        """Check the input is a DataFrame with unique columns, then return a copy."""
        if not isinstance(X, pd.DataFrame):
            raise ValueError('Expected a pandas DataFrame of flight records')
        if X.columns.duplicated().any():
            raise ValueError('Duplicate column names are not allowed')
        return X.copy()

    def _rename_bts_to_eda(self, data: pd.DataFrame) -> pd.DataFrame:
        """Rename BTS column names to their EDA equivalents."""
        for bts_name, eda_name in self.config['features']['bts_to_eda_mapping'].items():
            if bts_name == eda_name or bts_name not in data:
                continue
            if eda_name in data:
                raise ValueError(f'Provide only one of {bts_name} and {eda_name}')
            data = data.rename(columns={bts_name: eda_name})
        return data

    def _add_calendar_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """Derive YEAR, MONTH and DAY_OF_WEEK from FL_DATE when they are not supplied."""
        calendar_missing = any(col not in data for col in ['YEAR', 'MONTH', 'DAY_OF_WEEK'])
        if 'FL_DATE' not in data or not calendar_missing:
            return data

        try:
            dates = pd.to_datetime(data['FL_DATE'], format='%Y-%m-%d', errors='raise')
        except (ValueError, TypeError) as exc:
            raise ValueError('FL_DATE must use YYYY-MM-DD') from exc

        if dates.isna().any():
            raise ValueError('FL_DATE cannot be missing when deriving calendar features')
        if 'YEAR' not in data:
            data['YEAR'] = dates.dt.year
        if 'MONTH' not in data:
            data['MONTH'] = dates.dt.month
        if 'DAY_OF_WEEK' not in data:
            # pandas counts weekdays from 0 (Monday); BTS counts from 1 (Monday).
            data['DAY_OF_WEEK'] = dates.dt.day_of_week + 1
        return data

    def _keep_required_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """Keep the raw input features and YEAR (transient) when available.

        YEAR is preserved so that FeatureEngineer can build a cross-year
        temporal index for anti-leakage computations. It is dropped by the
        feature filter at the end of FeatureEngineer.fit_transform/transform,
        so it never reaches the ColumnTransformer or the model.
        """
        required = base_feature_columns(self.config)
        missing = sorted(set(required) - set(data.columns))
        if missing:
            raise ValueError(f'Missing required features: {missing}')
        columns = list(required)
        if 'YEAR' in data.columns:
            columns.append('YEAR')
        return data[columns].copy()

    def _coerce_numeric_columns(self, data: pd.DataFrame) -> pd.DataFrame:
        """Convert every numeric column to finite float64, failing otherwise."""
        base_numeric = (self.config['features']['time_hhmm']
                        + self.config['features']['temporal']
                        + self.config['features']['numeric']
                        + ['AIRLINE_ID'])
        if 'YEAR' in data.columns:
            base_numeric = base_numeric + ['YEAR']
        for col in base_numeric:
            try:
                data[col] = pd.to_numeric(data[col], errors='raise').astype('float64')
            except (ValueError, TypeError) as exc:
                raise ValueError(f'{col} must be numeric') from exc
            if not np.isfinite(data[col].to_numpy()).all():
                raise ValueError(f'{col} must contain finite, non-missing numbers')
        return data

    def _check_value_ranges(self, data: pd.DataFrame) -> None:
        """Check HHMM times, calendar fields, airline id and distance are in range."""
        for col in self.config['features']['time_hhmm']:
            hhmm = data[col]
            within_clock = (hhmm >= 0) & (hhmm <= 2359) & (hhmm % 100 < 60)  # minutes 00-59
            valid = _is_whole_number(hhmm) & (within_clock | (hhmm == 2400))
            if not valid.all():
                raise ValueError(f'{col} must be valid HHMM (0000-2359 or 2400)')

        for col, upper in [('MONTH', 12), ('DAY_OF_WEEK', 7)]:
            in_range = _is_whole_number(data[col]) & data[col].between(1, upper)
            if not in_range.all():
                raise ValueError(f'{col} must be an integer from 1 to {upper}')

        airline = data['AIRLINE_ID']
        if not (_is_whole_number(airline) & (airline > 0)).all():
            raise ValueError('AIRLINE_ID must be a positive integer identifier')
        if not (data['DISTANCE'] > 0).all():
            raise ValueError('DISTANCE must be positive')

    def _clean_categorical_text(self, data: pd.DataFrame) -> pd.DataFrame:
        """Normalise categorical columns to clean strings (AIRLINE_ID as a label)."""
        for col in self.config['features']['categorical']:
            if data[col].isna().any():
                raise ValueError(f'{col} cannot be missing')
            if col == 'AIRLINE_ID':
                # Treat the airline id as a label, not a magnitude.
                data[col] = data[col].astype('int64').astype(str)
                continue
            is_non_empty_string = data[col].map(lambda value: isinstance(value, str) and value.strip() != '')
            if not is_non_empty_string.all():
                raise ValueError(f'{col} must contain non-empty strings')
            data[col] = data[col].str.strip().str.upper()
        return data

    def get_feature_names_out(self, input_features: list[str] | None = None) -> np.ndarray:
        """Return the output feature names (EDA names, base only)."""
        return np.asarray(base_feature_columns(self.config), dtype=object)


class HourExtractor(BaseEstimator, TransformerMixin):
    """Extract the scheduled local hour (0-23) from HHMM values; 2400 maps to 0."""

    def fit(self, X: pd.DataFrame | np.ndarray, y: pd.Series | None = None) -> 'HourExtractor':
        """Record the number of input columns."""
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Convert each HHMM value to its hour of day (2400 wraps to 0)."""
        check_is_fitted(self)
        hhmm = np.asarray(X, dtype=float)
        hour = hhmm // 100   # 1345 -> 13
        return hour % 24     # 2400 -> 0

    def get_feature_names_out(self, input_features: list[str] | None = None) -> np.ndarray:
        """Return names in the form '<column>_hour'."""
        if input_features is None:
            input_features = [f'time_{i}' for i in range(self.n_features_in_)]
        return np.asarray([f'{name}_hour' for name in input_features], dtype=object)


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Add derived features: IS_WEEKEND, target-rate encodings and traffic counts.

    Training and inference see DIFFERENT target rates on purpose (no leakage):

    - ``fit_transform`` (training): per-period expanding mean. A row in
      period P only sees training rows from periods < P. When YEAR is
      available, the period is YEAR*100+MONTH so January 2023 (202301)
      is strictly after December 2022 (202212) and never contributes to
      earlier months. When YEAR is not available (legacy single-year
      training), the period falls back to MONTH alone.
    - ``transform`` (validation, test, live inference): the frozen
      full-train rate per key, learned once at fit time. So the
      classifier never sees its own period during training, and
      inference is a cheap lookup.

    The fallback for rows with no prior history uses a CAUSAL monthly
    prior: for each period, the average rate over strictly earlier
    periods. For the very first period, a uniform 1/3 prior is used,
    because no past exists yet. This replaces the earlier global prior,
    which included future periods and was therefore leaky.

    Traffic counts have no target, so one table is learned at fit and reused.
    All stored state is primitive and cloudpickle-safe.
    """

    def __init__(self, config: dict) -> None:
        self.config = config

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> 'FeatureEngineer':
        """Learn the lookups; discard the training-view frame."""
        self.fit_transform(X, y)
        return self

    def fit_transform(self, X: pd.DataFrame, y: pd.Series | None = None, **fit_params) -> pd.DataFrame:
        """Fit the lookups and return the training frame with anti-leakage rates.

        Two things happen here that ``transform`` alone cannot do:
        1. Compute per-row target rates using only earlier periods (expanding mean).
        2. Save the full-train rates aside for later inference use.
        """
        if y is None:
            raise ValueError('FeatureEngineer requires y during fit')

        # String target so equality checks are trivial.
        y_str = pd.Series(np.asarray(y), index=X.index).astype(str)

        # Global prior over the whole training set. Used ONLY at inference, as
        # fallback for keys the model never saw. Not used in the training-time
        # expanding mean, which uses the causal monthly prior below (no leakage).
        self.prior_ = (
            float((y_str == 'severe_delay').mean()),
            float((y_str == 'moderate_delay').mean()),
        )

        data = X.copy()

        # Build the temporal index. YEAR*100+MONTH gives a chronological order
        # across years (202212 < 202301 < 202302), so the expanding mean never
        # pulls a future month into a past one. Without YEAR (legacy single-year
        # case), we fall back to MONTH alone.
        if 'YEAR' in data.columns:
            temporal_index = (data['YEAR'].astype(int) * 100 + data['MONTH'].astype(int))
        else:
            temporal_index = data['MONTH'].astype(int)

        # Causal monthly prior: for each period, the (severe, moderate) rate of
        # strictly earlier periods only. Used as a per-period fallback when a
        # (key, period) pair has no prior history. Strictly backward-looking.
        self._causal_prior_ = self._causal_monthly_prior(temporal_index, y_str)

        # One pass per grouping key (ORIGIN, DEST, CARRIER, ROUTE):
        # - training rows get an expanding-mean rate (prior periods only)
        # - the frozen full-train rate is stored for inference
        self._frozen_rates_: dict[str, dict] = {}
        for name, keys in self._rate_keys(data).items():
            severe, moderate = self._expanding_rates(keys, temporal_index, y_str)
            data[f'{name}_SEVERE_RATE'] = severe
            data[f'{name}_MODERATE_RATE'] = moderate
            self._frozen_rates_[name] = self._frozen_rate(keys, y_str)

        # Traffic: no target involved, so one table works for train and inference.
        self._fit_traffic(data)
        data['SCHEDULED_FLIGHTS_IN_HOUR'] = self._traffic(data)
        data['IS_WEEKEND'] = self._is_weekend(data)

        self.fitted_ = True
        # feature_columns does not include YEAR, so the transient column is
        # dropped here before the ColumnTransformer ever sees it.
        return data[feature_columns(self.config)]

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply the frozen lookups: for validation, test and live inference."""
        check_is_fitted(self)
        data = X.copy()

        # Frozen rate per key; unknown key falls back to the global prior.
        for name, keys in self._rate_keys(data).items():
            severe, moderate = self._lookup_rates(self._frozen_rates_[name], keys)
            data[f'{name}_SEVERE_RATE'] = severe
            data[f'{name}_MODERATE_RATE'] = moderate

        data['SCHEDULED_FLIGHTS_IN_HOUR'] = self._traffic(data)
        data['IS_WEEKEND'] = self._is_weekend(data)
        # YEAR (if present) is filtered out here, same as in fit_transform.
        return data[feature_columns(self.config)]

    # ------------------------------------------------------------------ keys
    # Shared helpers used by BOTH fit_transform and transform.

    @staticmethod
    def _rate_keys(data: pd.DataFrame) -> dict[str, pd.Series]:
        """The four grouping keys we track rates for (strings for safe dict lookup)."""
        origin = data['ORIGIN_AIRPORT'].astype(str)
        dest = data['DEST_AIRPORT'].astype(str)
        return {
            'ORIGIN':  origin,
            'DEST':    dest,
            'CARRIER': data['AIRLINE_ID'].astype(str),
            'ROUTE':   origin + '_' + dest,
        }

    @staticmethod
    def _is_weekend(data: pd.DataFrame) -> pd.Series:
        """Saturday (6) or Sunday (7) in BTS encoding, as a 0.0/1.0 float column."""
        return (data['DAY_OF_WEEK'] >= 6).astype('float64')

    @staticmethod
    def _dep_hour(data: pd.DataFrame) -> pd.Series:
        """Scheduled hour of departure, 0-23."""
        return (data['DEPARTURE_TIME'].astype(float) // 100 % 24).astype(int)

    # ---------------------------------------------------------- target rates

    def _causal_monthly_prior(self, periods: pd.Series,
                               y_str: pd.Series) -> tuple[dict, dict]:
        """Per-period causal prior: average rate over strictly earlier periods.

        For each period P, returns P(severe) and P(moderate) computed over all
        training rows whose period is strictly less than P. The very first
        period (no past) falls back to the uniform 1/3 prior.

        Returns:
            Two dicts, each mapping period (int) -> rate (float).
        """
        monthly = (
            pd.DataFrame({
                'period':   periods.astype(int).to_numpy(),
                'severe':   (y_str == 'severe_delay').to_numpy().astype('int64'),
                'moderate': (y_str == 'moderate_delay').to_numpy().astype('int64'),
            })
            .groupby('period')
            .agg(severe=('severe', 'sum'),
                 moderate=('moderate', 'sum'),
                 n=('severe', 'size'))
            .sort_index()
        )

        # Strictly backward-looking cumulative sums.
        cum_severe   = monthly['severe'].cumsum()   - monthly['severe']
        cum_moderate = monthly['moderate'].cumsum() - monthly['moderate']
        cum_n        = monthly['n'].cumsum()        - monthly['n']

        safe_n = cum_n.where(cum_n > 0)
        severe_prior   = (cum_severe   / safe_n).fillna(1.0 / 3.0)
        moderate_prior = (cum_moderate / safe_n).fillna(1.0 / 3.0)

        return (
            {int(p): float(v) for p, v in severe_prior.items()},
            {int(p): float(v) for p, v in moderate_prior.items()},
        )

    def _expanding_rates(self, keys: pd.Series, periods: pd.Series,
                          y_str: pd.Series) -> tuple[np.ndarray, np.ndarray]:
        """Per-row (severe_rate, moderate_rate) using only prior periods for each key.

        Steps:
          1. Group by (key, period): how many severe/moderate labels and total rows.
          2. Cumulative sum per key, sorted by period.
          3. Subtract the current period's own contribution -> strictly prior totals.
          4. Divide to get the rate; no prior data -> fall back to the causal
             monthly prior of this period (strictly backward), or 1/3 for the
             very first period.
          5. Join the per-(key, period) rate back to each row in original order.
        """
        # 1. Per (key, period) counts.
        monthly = (
            pd.DataFrame({
                'key':      keys.astype(str).to_numpy(),
                'period':   periods.astype(int).to_numpy(),
                'severe':   (y_str == 'severe_delay').to_numpy().astype('int64'),
                'moderate': (y_str == 'moderate_delay').to_numpy().astype('int64'),
            })
            .groupby(['key', 'period'])
            .agg(severe=('severe', 'sum'),
                 moderate=('moderate', 'sum'),
                 n=('severe', 'size'))
            .reset_index()
            .sort_values(['key', 'period'])
        )

        # 2 + 3. Running total per key, minus this period -> strictly prior view.
        for col in ['severe', 'moderate', 'n']:
            monthly[f'cum_{col}'] = monthly.groupby('key')[col].cumsum() - monthly[col]

        # 4. Rate = prior positives / prior rows; empty prior -> causal monthly
        #    prior of this period (strictly backward-looking). Never a global
        #    prevalence that would include future periods.
        safe_n = monthly['cum_n'].where(monthly['cum_n'] > 0)
        severe_fallback   = monthly['period'].map(self._causal_prior_[0])
        moderate_fallback = monthly['period'].map(self._causal_prior_[1])
        monthly['severe_rate']   = (monthly['cum_severe']   / safe_n).fillna(severe_fallback)
        monthly['moderate_rate'] = (monthly['cum_moderate'] / safe_n).fillna(moderate_fallback)

        # 5. Map (key, period) -> (severe_rate, moderate_rate), then look up per row.
        lookup = {(row.key, row.period): (float(row.severe_rate), float(row.moderate_rate))
                  for row in monthly.itertuples()}
        pairs = np.array([lookup[(k, p)]
                          for k, p in zip(keys.astype(str), periods.astype(int))])
        return pairs[:, 0], pairs[:, 1]

    @staticmethod
    def _frozen_rate(keys: pd.Series, y_str: pd.Series) -> dict[str, tuple[float, float]]:
        """Full-train P(severe|key) and P(moderate|key), used at inference time.

        One boolean mask per class, grouped by key, averaged: the mean of a
        True/False series is the fraction of True rows.
        """
        key_str = keys.astype(str)
        severe_by_key   = (y_str == 'severe_delay').groupby(key_str).mean()
        moderate_by_key = (y_str == 'moderate_delay').groupby(key_str).mean()
        return {key: (float(severe_by_key[key]), float(moderate_by_key[key]))
                for key in severe_by_key.index}

    def _lookup_rates(self, table: dict, keys: pd.Series) -> tuple[np.ndarray, np.ndarray]:
        """Look up (severe, moderate) rate per key; unknown key -> global prior."""
        pairs = np.array([table.get(k, self.prior_) for k in keys], dtype='float64')
        return pairs[:, 0], pairs[:, 1]


    def _fit_traffic(self, data: pd.DataFrame) -> None:
        """Count scheduled flights per (origin, hour) across the whole train fold.

        Stored as a plain dict so inference is a fast O(1) lookup per row.
        An unseen (origin, hour) at inference time falls back to the median count.
        """
        dep_hour = self._dep_hour(data)
        counts = data.assign(_hour=dep_hour).groupby(['ORIGIN_AIRPORT', '_hour']).size()
        self.traffic_ = {(str(origin), int(hour)): int(count)
                         for (origin, hour), count in counts.items()}
        self.traffic_prior_ = (float(np.median(list(self.traffic_.values())))
                               if self.traffic_ else 0.0)

    def _traffic(self, data: pd.DataFrame) -> np.ndarray:
        """Look up traffic for each row; unknown (origin, hour) -> median count."""
        origins = data['ORIGIN_AIRPORT'].astype(str)
        hours = self._dep_hour(data)
        return np.array([self.traffic_.get((o, int(h)), self.traffic_prior_)
                         for o, h in zip(origins, hours)], dtype='float64')

    def get_feature_names_out(self, input_features: list[str] | None = None) -> np.ndarray:
        """Return the output feature names (base + derived)."""
        return np.asarray(feature_columns(self.config), dtype=object)


def build_preprocessor(config: dict, linear: bool = False) -> ColumnTransformer:
    """Build the column transformer for one model family.

    Two strategies, chosen by ``linear``:

    - Linear models (LogisticRegression) assume each input contributes in
      proportion to its value, so categories must NOT look ordered and the
      numbers must share a scale. We one-hot every category (the hour
      included) and standard-scale the numeric columns.
    - Tree models (RandomForest) split on thresholds and ignore scale, so a
      compact ordinal code plus the raw numbers is enough, and cheaper.

    Unknown categories seen only at inference never raise: one-hot ignores
    them, the ordinal encoder maps them to -1.
    """
    f = config['features']

    # Scheduled hour. Trees can split the raw 0-23 integer; linear models get
    # it one-hot, so that hour 23 is not treated as "more" than hour 1.
    hour_steps = [('extract_hour', HourExtractor())]
    if linear:
        hour_steps.append(('encode', OneHotEncoder(handle_unknown='ignore')))

    # Airports, airlines and states: one-hot for linear, ordinal for trees.
    if linear:
        categorical_encoder = OneHotEncoder(handle_unknown='ignore')
    else:
        categorical_encoder = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)

    # Numeric blocks: standard-scaled for linear, passed through untouched for trees.
    numeric_encoder = StandardScaler() if linear else 'passthrough'
    rate_encoder = StandardScaler() if linear else 'passthrough'
    traffic_encoder = StandardScaler() if linear else 'passthrough'

    return ColumnTransformer([
        ('time_hhmm', Pipeline(hour_steps), f['time_hhmm']),
        ('temporal', OneHotEncoder(handle_unknown='ignore'), f['temporal']),
        ('categorical', categorical_encoder, f['categorical']),
        ('numeric', numeric_encoder, f['numeric']),
        ('derived_binary', 'passthrough', f.get('derived_binary', [])),
        ('target_rate', rate_encoder, f.get('target_rate', [])),
        ('traffic', traffic_encoder, f.get('traffic', [])),
    ], remainder='drop',
       # Linear: keep the one-hot output sparse (memory). Trees: force it dense.
       sparse_threshold=1.0 if linear else 0.0)


def build_pipeline(config: dict, model: BaseEstimator) -> Pipeline:
    """Assemble the full pipeline: input adapter -> feature engineer -> preprocessor -> classifier."""
    return Pipeline([
        ('input', FlightInputAdapter(config)),
        ('features', FeatureEngineer(config)),
        ('preprocessor', build_preprocessor(config, linear=isinstance(model, LogisticRegression))),
        ('classifier', model),
    ])


def to_bts_frame(frame: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Rename EDA columns back to their original BTS names.

    The config stores the mapping as BTS -> EDA, so we invert it to
    EDA -> BTS and rename the columns back. Used to build the MLflow model
    signature and the example request, which both use raw BTS names. Only
    the base (raw) columns are returned; derived features are produced
    inside the pipeline and must not appear in the request example.
    """
    bts_to_eda = config['features']['bts_to_eda_mapping']
    eda_to_bts = {eda_name: bts_name for bts_name, eda_name in bts_to_eda.items()}

    # Columns arrive with EDA names; rename the ones that have a BTS original.
    result = frame[base_feature_columns(config)].rename(columns=eda_to_bts).copy()

    # Re-assert float64 on the numeric base columns, under whatever name they now carry.
    base_numeric = (config['features']['time_hhmm']
                    + config['features']['temporal']
                    + config['features']['numeric']
                    + ['AIRLINE_ID'])
    for eda_name in base_numeric:
        column_name = eda_to_bts.get(eda_name, eda_name)
        result[column_name] = result[column_name].astype('float64')
    return result