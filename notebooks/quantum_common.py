from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "weatherAUS.csv"
TIME_CHECK_START = pd.Timestamp("2016-01-01")

# Saat 09.00'dan sonra ölçülür, hedefin kapsadığı 24 saatin içinde kalır.
POST_9AM_COLUMNS = [
    "MaxTemp", "Sunshine", "WindGustSpeed", "WindGustDir", "WindSpeed3pm",
    "Humidity3pm", "Pressure3pm", "Cloud3pm", "Temp3pm", "WindDir3pm",
]


def load_data(path=DATA_PATH):
    """Ham veriyi okur, istasyon ve tarihe göre sıralar."""
    raw = pd.read_csv(path, parse_dates=["Date"])
    return raw.sort_values(["Location", "Date"]).reset_index(drop=True)


def build_features(raw, same_day=False):
    """X, y ve tarihleri döndürür. 09.00 sonrası sütunlar bir önceki günden alınır.

    same_day=True aynı günün değerlerini bırakır, yalnızca sızıntıyı ölçmek içindir.
    """
    by_station = raw.groupby("Location", sort=False)
    follows_previous_day = by_station["Date"].diff().eq(pd.Timedelta(days=1))
    X = raw.drop(columns=["Date", "RainToday", "RainTomorrow"])
    if not same_day:
        for column in POST_9AM_COLUMNS:
            X[f"{column}_lag1"] = by_station[column].shift(1).where(follows_previous_day)
        X = X.drop(columns=POST_9AM_COLUMNS)
    X["Month"] = raw["Date"].dt.month.astype(str)

    known = raw["RainTomorrow"].notna()
    y = raw.loc[known, "RainTomorrow"].eq("Yes").astype(int)
    return X[known], y, raw.loc[known, "Date"]


def split_data(X, y):
    """Ekibin ortak, katmanlı %80/%20 bölmesi."""
    return train_test_split(X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE)


def make_folds(X, y):
    """Ekibin ortak 5 katmanlı katı, satır konumları olarak."""
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    return list(folds.split(X, y))


def make_preprocessor():
    """Eksik değer doldurma, ölçekleme ve kodlama adımları."""
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer(
        [
            ("numeric", numeric, make_column_selector(dtype_include=np.number)),
            ("categorical", categorical, make_column_selector(dtype_exclude=np.number)),
        ],
        sparse_threshold=0,
    )


class MutualInfoSelector(TransformerMixin, BaseEstimator):
    """Hedefle karşılıklı bilgisi en yüksek k sütunu seçer. Puanlar örneklemle hesaplanır."""

    def __init__(self, k=10, sample_size=20_000, random_state=RANDOM_STATE):
        self.k = k
        self.sample_size = sample_size
        self.random_state = random_state

    def fit(self, X, y):
        sample = X
        if len(X) > self.sample_size:
            sample = X.sample(self.sample_size, random_state=self.random_state)
        target = y.loc[sample.index]
        is_categorical = np.array(
            [not pd.api.types.is_numeric_dtype(dtype) for dtype in sample.dtypes]
        )
        encoded = pd.DataFrame({
            column: pd.factorize(sample[column])[0]
            if categorical
            else sample[column].fillna(sample[column].median())
            for column, categorical in zip(sample.columns, is_categorical)
        })
        scores = mutual_info_classif(
            encoded, target, discrete_features=is_categorical,
            random_state=self.random_state,
        )
        self.scores_ = pd.Series(scores, index=X.columns).sort_values(ascending=False)
        self.selected_ = self.scores_.index[: self.k].tolist()
        return self

    def transform(self, X):
        return X[self.selected_]


def choose_threshold(y_true, scores, min_precision):
    """min_precision değerini sağlayan en düşük eşik. Yoksa sonsuz döner."""
    precision, _, thresholds = precision_recall_curve(y_true, scores)
    allowed = thresholds[precision[:-1] >= min_precision]
    return float(allowed.min()) if len(allowed) else np.inf


def score_predictions(y_true, scores, threshold):
    predicted = (scores >= threshold).astype(int)
    return {
        "PR-AUC": average_precision_score(y_true, scores),
        "F1 (makro)": f1_score(y_true, predicted, average="macro"),
        "Duyarlılık": recall_score(y_true, predicted),
        "Kesinlik": precision_score(y_true, predicted, zero_division=0),
        "ROC-AUC": roc_auc_score(y_true, scores),
    }


def evaluate_cv(model, X, y, folds, min_precision, n_jobs=1):
    """Çapraz doğrulama yapar. Her katın eşiği diğer dört kattan seçilir."""
    result = cross_validate(
        model, X, y, cv=folds, scoring="average_precision", n_jobs=n_jobs,
        return_train_score=True, return_estimator=True, error_score="raise",
    )
    oof = np.empty(len(y))
    for estimator, (_, valid) in zip(result["estimator"], folds):
        oof[valid] = estimator.predict_proba(X.iloc[valid])[:, 1]

    target = y.to_numpy()
    rows = []
    for _, valid in folds:
        others = np.ones(len(y), dtype=bool)
        others[valid] = False
        threshold = choose_threshold(target[others], oof[others], min_precision)
        rows.append(score_predictions(target[valid], oof[valid], threshold))
    return {
        "folds": pd.DataFrame(rows),
        "oof": oof,
        "threshold": choose_threshold(target, oof, min_precision),
        "train_pr_auc": result["train_score"].mean(),
        "fit_time": result["fit_time"],
    }


def time_check(model, X_train, y_train, dates, min_precision, n_jobs=1):
    """2016 öncesiyle eğitir, 2016-2017 ile ölçer. Yalnızca eğitim satırları kullanılır."""
    late = dates.loc[X_train.index] >= TIME_CHECK_START
    X_early, y_early = X_train[~late], y_train[~late]
    oof = cross_val_predict(
        model, X_early, y_early, cv=make_folds(X_early, y_early),
        method="predict_proba", n_jobs=n_jobs,
    )[:, 1]
    fitted = clone(model).fit(X_early, y_early)
    scores = fitted.predict_proba(X_train[late])[:, 1]
    return score_predictions(y_train[late], scores, choose_threshold(y_early, oof, min_precision))
