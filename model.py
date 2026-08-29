import os
import numpy as np
import pandas as pd

from catboost import CatBoostRegressor
from sklearn.metrics import (mean_absolute_error,mean_absolute_percentage_error,mean_squared_error)

def generate_demo_data():
    rng = np.random.default_rng(42)
    dates = pd.date_range(
        "2021-01-01",
        "2024-12-31",
        freq="D"
    )

    n = len(dates)
    trend = np.linspace(100, 300, n)
    season = (40 * np.sin(2 * np.pi * dates.dayofyear / 365.25))
    weekend = np.where(dates.weekday >= 5,30,0)

    noise = rng.normal(0, 15, n)
    sales = trend + season + weekend + noise
    sales = np.clip(sales, 0, None)

    df = pd.DataFrame({"date": dates, "sales": sales})

    return df

def prepare_data(df):
    df = df.copy()
    df = df.sort_values("date").reset_index(drop=True)
    df["dayofweek"] = df["date"].dt.dayofweek

    df["is_weekend"] = (
        df["dayofweek"] >= 5
    ).astype(int)

    df["lag_7"] = df["sales"].shift(7)
    df["lag_30"] = df["sales"].shift(30)
    df["rolling_mean_7"] = (
        df["sales"]
        .shift(1)
        .rolling(7)
        .mean()
    )

    df = df.dropna().reset_index(drop=True)
    return df

def train_model(df):
    df = prepare_data(df)
    split = int(0.8 * len(df))

    train = df.iloc[:split]
    test = df.iloc[split:]

    features = [
        "dayofweek",
        "is_weekend",
        "lag_7",
        "lag_30",
        "rolling_mean_7"
    ]

    target = "sales"

    model = CatBoostRegressor(
        iterations=200,
        learning_rate=0.05,
        depth=5,
        loss_function="RMSE",
        verbose=False,
        random_seed=42
    )

    model.fit(
        train[features],
        train[target]
    )

    y_true = test[target].values

    y_pred = model.predict(
        test[features]
    )
    metrics = calculate_metrics(
        y_true,
        y_pred
    )

    return (model, train,test,y_true,y_pred,metrics)


def calculate_metrics(y_true, y_pred):
    mae = mean_absolute_error(
        y_true,
        y_pred
    )

    mape = (
        mean_absolute_percentage_error(
            y_true,
            y_pred
        ) * 100
    )

    rmse = np.sqrt(mean_squared_error(y_true,y_pred))

    return {
        "MAE": mae,
        "MAPE": mape,
        "RMSE": rmse
    }



def save_model(model, filepath="models/catboost_model.cbm"):
    folder = os.path.dirname(filepath)

    if folder:
        os.makedirs(
            folder,
            exist_ok=True
        )

    model.save_model(filepath)

    print(
        f"Модель сохранена: {filepath}"
    )

def save_predictions(
    test,
    y_true,
    y_pred,
    filepath="data/predictions.csv"
):

    folder = os.path.dirname(filepath)

    if folder:
        os.makedirs(
            folder,
            exist_ok=True
        )

    result = pd.DataFrame({
        "date": test["date"].values,
        "actual": y_true,
        "predicted": y_pred
    })

    result.to_csv(
        filepath,
        index=False
    )

    print(
        f"Прогноз сохранён: {filepath}"
    )

    return result


def run_forecast(df):

    print("Начинаем обучение модели...")

    (
        model,
        train,
        test,
        y_true,
        y_pred,
        metrics
    ) = train_model(df)

    print("\nРезультаты:")
    print(
        f"MAE: {metrics['MAE']:.3f}"
    )
    print(
        f"MAPE: {metrics['MAPE']:.3f}%"
    )
    print(
        f"RMSE: {metrics['RMSE']:.3f}"
    )

    # Сохраняем модель
    save_model(model)

    # Сохраняем прогноз
    predictions = save_predictions(
        test,
        y_true,
        y_pred
    )

    return {
        "model": model,
        "train": train,
        "test": test,
        "y_true": y_true,
        "y_pred": y_pred,
        "metrics": metrics,
        "predictions": predictions
    }