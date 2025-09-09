import os
from dataclasses import dataclass
from typing import List, Optional, Dict, Tuple
import numpy as np
import pandas as pd
import mlflow
from mlflow.tracking import MlflowClient
import warnings
import plotly.graph_objects as go


try:
    import pmdarima as pm
    _PMDARIMA_AVAILABLE = True
except ImportError:
    _PMDARIMA_AVAILABLE = False
    pm = None

try:
    from prophet import Prophet
    import mlflow.prophet
    _PROPHET_AVAILABLE = True
except ImportError:
    _PROPHET_AVAILABLE = False

warnings.filterwarnings("ignore")



DATASETS = [
    {
        "name": "X",
        "csv_path": "datos/X_procesado.csv",
        "date_col": "Date",
        "y_col": "Price",
        "exog_cols": [],
    },
    {
        "name": "Y",
        "csv_path": "datos/Y_procesado.csv",
        "date_col": "Date",
        "y_col": "Price",
        "exog_cols": [],
    },
    {
        "name": "Z",
        "csv_path": "datos/Z_procesado.csv",
        "date_col": "Date",
        "y_col": "Price",
        "exog_cols": [],
    },
]

FORECAST_END_DATE: Optional[str] = "2027-04-04"
DEFAULT_MONTHS = 36
EXPERIMENT_BASE = "Pronostico_Precios_Prueba"



def to_month_end(dt_series: pd.Series) -> pd.Series:
    """Convierte fechas a fin de mes."""
    return pd.to_datetime(dt_series, errors="coerce").dt.to_period("M").dt.to_timestamp("M")

def months_diff(d1: pd.Timestamp, d2: pd.Timestamp) -> int:
    """Número de meses entre dos fechas."""
    p1, p2 = pd.Period(d1, freq="M"), pd.Period(d2, freq="M")
    return max(0, (p2.year - p1.year) * 12 + (p2.month - p1.month))

def future_month_ends(last_date: pd.Timestamp, periods: int) -> pd.DatetimeIndex:
    """Genera índices de fin de mes futuros."""
    if periods <= 0:
        return pd.DatetimeIndex([], name="Date")
    start = (pd.Period(last_date, freq="M") + 1).to_timestamp("M")
    return pd.date_range(start=start, periods=periods, freq="M", name="Date")



@dataclass
class TSData:
    name: str
    df: pd.DataFrame
    date_col: str
    y_col: str
    exog_cols: List[str]
    last_date: pd.Timestamp

def load_dataset(spec: Dict) -> TSData:
    df = pd.read_csv(spec["csv_path"])
    date_col, y_col, exog_cols = spec["date_col"], spec["y_col"], spec.get("exog_cols", [])
    df[date_col] = to_month_end(df[date_col])
    df = df.sort_values(date_col).groupby(date_col, as_index=False).last()
    df[y_col] = pd.to_numeric(df[y_col], errors="coerce")
    for c in exog_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return TSData(
        name=spec["name"],
        df=df,
        date_col=date_col,
        y_col=y_col,
        exog_cols=exog_cols,
        last_date=df[date_col].max()
    )

def compute_global_end(datasets: List[TSData]) -> pd.Timestamp:
    return max(ts.last_date for ts in datasets)

def compute_forecast_end(global_max: pd.Timestamp) -> pd.Timestamp:
    if FORECAST_END_DATE:
        return to_month_end(pd.Series([FORECAST_END_DATE]))[0]
    return (pd.Period(global_max, freq="M") + DEFAULT_MONTHS).to_timestamp("M")


def build_future_exog(ts: TSData, future_index: pd.DatetimeIndex) -> Optional[pd.DataFrame]:
    if not ts.exog_cols:
        return None
    last_row = ts.df.iloc[-1]
    data = {ts.date_col: future_index}
    for c in ts.exog_cols:
        data[c] = [last_row[c]] * len(future_index)
    return pd.DataFrame(data).set_index(ts.date_col)[ts.exog_cols]

def split_xy(ts: TSData) -> Tuple[pd.Series, Optional[pd.DataFrame]]:
    y = ts.df.set_index(ts.date_col)[ts.y_col]
    X = ts.df.set_index(ts.date_col)[ts.exog_cols] if ts.exog_cols else None
    return y, X


def rmse(y_true, y_pred):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

def mape(y_true, y_pred):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    mask = y_true != 0
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])))

def smape(y_true, y_pred):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    mask = denom != 0
    return float(np.mean(np.abs(y_true[mask] - y_pred[mask]) / denom[mask]))


def save_forecast_plot_html(ts: TSData, y: pd.Series, fc_df: pd.DataFrame, out_path: str):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=y.index, y=y.values, mode="lines", name="Real"))
    fig.add_trace(go.Scatter(x=fc_df["Date"], y=fc_df["yhat"], mode="lines", name="Pronóstico"))
    if {"yhat_lower", "yhat_upper"}.issubset(fc_df.columns):
        fig.add_trace(go.Scatter(
            x=pd.concat([fc_df["Date"], fc_df["Date"][::-1]]),
            y=pd.concat([fc_df["yhat_upper"], fc_df["yhat_lower"][::-1]]),
            fill='toself', name="Intervalo", opacity=0.2, line=dict(width=0)
        ))
    fig.update_layout(
        title=f"{ts.name} - Real vs. Pronóstico",
        xaxis_title="Fecha",
        yaxis_title=ts.y_col,
        template="plotly_white"
    )
    fig.write_html(out_path)

def train_autoarima(ts: TSData, horizon: int, fut_exog: Optional[pd.DataFrame]):
    if not _PMDARIMA_AVAILABLE:
        raise ImportError("pmdarima not available. Install with 'pip install numpy==1.26.4 pmdarima==2.0.4'.")
    y, X = split_xy(ts)
    model = pm.auto_arima(
        y,
        X=X,
        seasonal=True, m=12,
        stepwise=True, suppress_warnings=True,
        error_action="ignore", trace=False
    )
    yhat, conf_int = model.predict(n_periods=horizon, X=fut_exog if fut_exog is not None else None, return_conf_int=True)
    return model, pd.DataFrame({
        "Date": future_month_ends(ts.last_date, horizon),
        "yhat": yhat,
        "yhat_lower": conf_int[:, 0],
        "yhat_upper": conf_int[:, 1]
    })

def train_prophet(ts: TSData, horizon: int, fut_exog: Optional[pd.DataFrame]):
    if not _PROPHET_AVAILABLE:
        raise ImportError("Prophet not available. Install with 'pip install prophet'.")
    df = ts.df[[ts.date_col, ts.y_col] + ts.exog_cols].rename(columns={ts.date_col: "ds", ts.y_col: "y"})
    m = Prophet(seasonality_mode="additive", yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False)
    for c in ts.exog_cols:
        m.add_regressor(c)
    m.fit(df)
    future = pd.DataFrame({"ds": future_month_ends(ts.last_date, horizon)})
    if fut_exog is not None:
        fut_exog_reset = fut_exog.reset_index().rename(columns={ts.date_col: "ds"})
        future = future.merge(fut_exog_reset, on="ds", how="left")
    fc = m.predict(future)
    return m, pd.DataFrame({
        "Date": fc["ds"],
        "yhat": fc["yhat"],
        "yhat_lower": fc["yhat_lower"],
        "yhat_upper": fc["yhat_upper"]
    })


def ensure_experiment(exp_name: str) -> str:
    mlflow.set_experiment(exp_name)
    return mlflow.get_experiment_by_name(exp_name).experiment_id



def run_for_dataset(ts: TSData, forecast_end: pd.Timestamp, experiment_base: str):
    exp_name = f"{experiment_base}/{ts.name}"
    exp_id = ensure_experiment(exp_name)
    horizon = months_diff(ts.last_date, forecast_end)
    fut_index = future_month_ends(ts.last_date, horizon)
    fut_exog = build_future_exog(ts, fut_index)
    y, X = split_xy(ts)

    if _PMDARIMA_AVAILABLE:
        with mlflow.start_run(run_name="AutoARIMA", experiment_id=exp_id):
            mlflow.set_tags({
                "model": "AutoARIMA",
                "horizon_m": horizon,
                "freq": "M",
                "with_exog": bool(ts.exog_cols),
                "dataset": ts.name
            })
            model, fc = train_autoarima(ts, horizon, fut_exog)

            if len(y) >= 24:
                k = min(12, len(y)//5)
                y_train, y_test = y.iloc[:-k], y.iloc[-k:]
                X_train = X.iloc[:-k] if X is not None else None
                X_test = X.iloc[-k:] if X is not None else None
                m_bt = pm.auto_arima(y_train, X=X_train, seasonal=True, m=12,
                                     stepwise=True, suppress_warnings=True, error_action="ignore")
                pred_bt, _ = m_bt.predict(n_periods=k, X=X_test, return_conf_int=True)
                mlflow.log_metric("rmse_holdout", rmse(y_test, pred_bt))
                mlflow.log_metric("mape_holdout", mape(y_test, pred_bt))
                mlflow.log_metric("smape_holdout", smape(y_test, pred_bt))

            out_dir = f"artifacts/{ts.name}/AutoARIMA"
            os.makedirs(out_dir, exist_ok=True)
            csv_path = os.path.join(out_dir, f"forecast_{ts.name}.csv")
            fc.to_csv(csv_path, index=False)
            plot_path = os.path.join(out_dir, "plot_forecast.html")
            save_forecast_plot_html(ts, y, fc, plot_path)
            mlflow.log_artifact(csv_path)
            mlflow.log_artifact(plot_path)

            input_example_cols = ts.exog_cols.copy() if ts.exog_cols else []
            input_example = pd.DataFrame(columns=input_example_cols)
            if input_example_cols:
                input_example.loc[0] = [0.0] * len(input_example_cols)
            mlflow.sklearn.log_model(
                sk_model=model,
                artifact_path="AutoARIMA",
                registered_model_name=f"{ts.name}_AutoARIMA",
                input_example=input_example
            )

    if _PROPHET_AVAILABLE:
        with mlflow.start_run(run_name="Prophet", experiment_id=exp_id):
            mlflow.set_tags({
                "model": "Prophet",
                "horizon_m": horizon,
                "freq": "M",
                "with_exog": bool(ts.exog_cols),
                "dataset": ts.name
            })
            m, fc = train_prophet(ts, horizon, fut_exog)

            if len(ts.df) >= 24:
                k = min(12, len(ts.df)//5)
                dfp = ts.df.rename(columns={ts.date_col: "ds", ts.y_col: "y"})
                train_p, test_p = dfp.iloc[:-k], dfp.iloc[-k:]
                m_bt = Prophet(seasonality_mode="additive", yearly_seasonality=True,
                               weekly_seasonality=False, daily_seasonality=False)
                for c in ts.exog_cols:
                    m_bt.add_regressor(c)
                m_bt.fit(train_p)
                future_bt = test_p[["ds"] + ts.exog_cols] if ts.exog_cols else test_p[["ds"]]
                pred_bt = m_bt.predict(future_bt)["yhat"]
                mlflow.log_metric("rmse_holdout", rmse(test_p["y"], pred_bt))
                mlflow.log_metric("mape_holdout", mape(test_p["y"], pred_bt))
                mlflow.log_metric("smape_holdout", smape(test_p["y"], pred_bt))

            out_dir = f"artifacts/{ts.name}/Prophet"
            os.makedirs(out_dir, exist_ok=True)
            csv_path = os.path.join(out_dir, f"forecast_{ts.name}.csv")
            fc.to_csv(csv_path, index=False)
            plot_path = os.path.join(out_dir, "plot_forecast.html")
            y_series = ts.df.set_index(ts.date_col)[ts.y_col]
            save_forecast_plot_html(ts, y_series, fc, plot_path)
            mlflow.log_artifact(csv_path)
            mlflow.log_artifact(plot_path)

            input_example = pd.DataFrame({"ds": pd.date_range(start="2030-01-31", periods=3, freq="M")})
            for c in ts.exog_cols:
                input_example[c] = [0.0] * 3
            mlflow.prophet.log_model(
                pr_model=m,
                artifact_path="Prophet",
                registered_model_name=f"{ts.name}_Prophet",
                input_example=input_example
            )


def main():
    series: List[TSData] = [load_dataset(spec) for spec in DATASETS]
    global_max = compute_global_end(series)
    forecast_end = compute_forecast_end(global_max)
    print(f"Fecha máxima global: {global_max.date()}")
    print(f"Fecha final de pronóstico: {forecast_end.date()}")
    for ts in series:
        print(f"\n==> Ejecutando {ts.name}")
        run_for_dataset(ts, forecast_end, EXPERIMENT_BASE)
    print("\nRuns registrados. Revisa tu UI de MLflow para comparar métricas y artefactos.")

if __name__ == "__main__":
    main()
