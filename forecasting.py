"""Модели прогнозирования и проверка на нескольких датах отсечения."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.tsa.holtwinters import ExponentialSmoothing


@dataclass(frozen=True)
class SeriesSpec:
    freq: str
    horizons: tuple[int, ...]
    test_size: int
    season: int
    lags: tuple[int, ...]
    window: int
    min_leaf: int


SPECS = {
    "daily": SeriesSpec("D", (1, 7, 31, 61), 91, 7, (1, 2, 7, 14, 28), 7, 5),
    "weekly": SeriesSpec("W-MON", (1, 4, 8), 16, 1, (1, 2, 4, 8), 4, 3),
    "monthly": SeriesSpec("MS", (1, 2), 5, 1, (1, 2), 2, 2),
}
MODEL_NAMES = ("naive", "smoothing", "ar1", "boosting")


def load_sales(directory: Path, frequency: str) -> pd.Series:
    """Прочитать ряд из ДЗ 1 и проверить даты, порядок и частоту."""
    spec = SPECS[frequency]
    time_column = "date" if frequency == "daily" else "period_start"
    frame = pd.read_csv(directory / f"{frequency}.csv", parse_dates=[time_column])
    if frequency != "daily":
        frame = frame.loc[frame["complete_period"].eq(True)]

    dates = pd.DatetimeIndex(frame[time_column])
    if dates.empty or dates.hasnans:
        raise ValueError(f"В ряду {frequency} нет дат или встречаются пустые даты.")
    regular = pd.date_range(dates[0], dates[-1], freq=spec.freq, name="period_start")
    if not dates.equals(regular):
        raise ValueError(f"В ряду {frequency} нарушена последовательность календарных периодов.")

    units = frame["units"].to_numpy(dtype=float)
    if np.isinf(units).any() or (units < 0).any():
        raise ValueError(f"Объём продаж в ряду {frequency} должен быть конечным и неотрицательным.")
    return pd.Series(units, index=regular, name="units")


def prepare_history(train: pd.Series, frequency: str) -> tuple[pd.Series, tuple[int, ...]]:
    """Заполнить пропуски на обучении только значениями из доступной истории."""
    filled = train.ffill()
    closed_days = ()
    if frequency == "daily":
        weekdays = train.index.dayofweek
        coverage = train.groupby(weekdays).agg(["size", "count"])
        # Регулярный выходной ищем только по датам до очередного прогноза.
        closed_days = tuple(coverage.index[(coverage["size"] >= 4) & coverage["count"].eq(0)])
        filled = train.groupby(weekdays).ffill().fillna(filled)
        filled = filled.mask(weekdays.isin(closed_days), 0.0)

    return filled.dropna().asfreq(SPECS[frequency].freq), closed_days


def naive_forecast(history: pd.Series, steps: int, season: int) -> np.ndarray:
    """Повторить последний сезон или последнее значение при периоде 1."""
    return np.resize(history.iloc[-season:].to_numpy(), steps)


def smoothing_forecast(history: pd.Series, steps: int, season: int) -> np.ndarray:
    """Сгладить уровень ряда, добавив недельную сезонность для дневных данных."""
    seasonal_options = {"seasonal": "add", "seasonal_periods": season} if season > 1 else {}
    fit = ExponentialSmoothing(
        history, initialization_method="estimated", **seasonal_options
    ).fit()
    return fit.forecast(steps).to_numpy()


def autoregression_forecast(history: pd.Series, steps: int) -> np.ndarray:
    """Оценить AR(1) с константой и построить прогноз."""
    fit = AutoReg(history, lags=1, trend="c").fit()
    return fit.forecast(steps).to_numpy()


def lag_features(
    past: list[float], date: pd.Timestamp, spec: SeriesSpec
) -> list[float]:
    features = [past[-lag] for lag in spec.lags]
    features.append(float(np.mean(past[-spec.window:])))
    if spec.season == 7:
        angle = 2 * np.pi * date.dayofweek / 7
        features.extend((float(np.sin(angle)), float(np.cos(angle))))
    return features


def boosting_forecast(
    history: pd.Series,
    dates: pd.DatetimeIndex,
    spec: SeriesSpec,
    closed_days: tuple[int, ...],
) -> np.ndarray:
    """Обучить бустинг на лагах и подавать прогнозы обратно на следующих шагах."""
    past = history.to_list()
    first = max(max(spec.lags), spec.window)
    features = [lag_features(past[:i], history.index[i], spec) for i in range(first, len(past))]
    model = GradientBoostingRegressor(
        n_estimators=80,
        learning_rate=0.05,
        max_depth=2,
        min_samples_leaf=spec.min_leaf,
        random_state=42,
    )
    model.fit(features, past[first:])

    predicted = []
    for date in dates:
        if date.dayofweek in closed_days:
            value = 0.0
        else:
            value = max(0.0, float(model.predict([lag_features(past, date, spec)])[0]))
        predicted.append(value)
        past.append(value)
    return np.asarray(predicted)


def period_end(start: pd.Timestamp, frequency: str) -> pd.Timestamp:
    """Вернуть последний день периода, обозначенного датой его начала."""
    if frequency == "weekly":
        return start + pd.Timedelta(days=6)
    if frequency == "monthly":
        return start + pd.offsets.MonthEnd(0)
    return start


def run_backtest(series: pd.Series, frequency: str) -> pd.DataFrame:
    """Повторно обучать модели при сдвиге даты отсечения внутри теста."""
    spec = SPECS[frequency]
    first_split = len(series) - spec.test_size
    max_step = max(spec.horizons)
    if first_split <= max(spec.lags) + 2 or spec.test_size < max_step:
        raise ValueError(f"Для ряда {frequency} недостаточно истории или тестовых наблюдений.")

    frames = []
    for split in range(first_split, len(series) - max_step + 1):
        train = series.iloc[:split]
        test = series.iloc[split:split + max_step]
        history, closed_days = prepare_history(train, frequency)
        dates = test.index
        closed = dates.dayofweek.isin(closed_days)
        forecasts = {
            "naive": naive_forecast(history, max_step, spec.season),
            "smoothing": smoothing_forecast(history, max_step, spec.season),
            "ar1": autoregression_forecast(history, max_step),
            "boosting": boosting_forecast(history, dates, spec, closed_days),
        }
        for model, values in forecasts.items():
            if len(values) != max_step or not np.isfinite(values).all():
                raise ValueError(f"{model} вернул некорректный прогноз для {frequency}.")
            prediction = np.where(closed, 0.0, np.maximum(values, 0.0))
            frames.append(pd.DataFrame({
                "frequency": frequency,
                "model": model,
                "origin": period_end(train.index[-1], frequency),
                "target": dates,
                "step": np.arange(1, max_step + 1),
                "actual": test.to_numpy(),
                "prediction": prediction,
            }))
    return pd.concat(frames, ignore_index=True)


def score_forecasts(predictions: pd.DataFrame) -> pd.DataFrame:
    """Оценить точный шаг и все шаги до горизонта по известным фактам."""
    scores = []
    for (frequency, model), group in predictions.groupby(["frequency", "model"], sort=False):
        actuals = group.dropna(subset=["actual"])
        for horizon in SPECS[frequency].horizons:
            for evaluation, mask in (
                ("step", actuals["step"].eq(horizon)),
                ("path", actuals["step"].le(horizon)),
            ):
                rows = actuals.loc[mask]
                if rows.empty:
                    raise ValueError(f"Нет фактов для {frequency}, горизонт {horizon}.")
                errors = rows["prediction"] - rows["actual"]
                volume = rows["actual"].abs().sum()
                scores.append({
                    "frequency": frequency,
                    "model": model,
                    "horizon": horizon,
                    "evaluation": evaluation,
                    "n": len(rows),
                    "mae": errors.abs().mean(),
                    "rmse": np.sqrt(errors.pow(2).mean()),
                    "wape_pct": 100 * errors.abs().sum() / volume if volume else np.nan,
                })
    return pd.DataFrame(scores)
