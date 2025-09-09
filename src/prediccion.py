import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import streamlit as st
import numpy as np
import mlflow
from mlflow.tracking import MlflowClient
import pmdarima as pm
from prophet import Prophet
import plotly.graph_objects as go
import warnings
warnings.filterwarnings('ignore')


def to_month_end(dt_series: pd.Series) -> pd.Series:
    """Convierte fechas a fin de mes."""
    return pd.to_datetime(dt_series, errors="coerce").dt.to_period("M").dt.to_timestamp("M")

def future_month_ends(last_date: pd.Timestamp, periods: int) -> pd.DatetimeIndex:
    """Genera índices de fin de mes futuros."""
    if periods <= 0:
        return pd.DatetimeIndex([], name="Date")
    start = (pd.Period(last_date, freq="M") + 1).to_timestamp("M")
    return pd.date_range(start=start, periods=periods, freq="M", name="Date")


def plot_forecast_streamlit(ts_name: str, historical_y: pd.Series, fitted_yhat: pd.Series, forecast_df: pd.DataFrame, model_name: str):
    fig = go.Figure()
    

    fig.add_trace(go.Scatter(x=historical_y.index, y=historical_y.values, mode="lines", name="Real (Ground Truth)", line=dict(color='blue')))
    fig.add_trace(go.Scatter(x=historical_y.index, y=fitted_yhat, mode="lines", name="Fitted (Sobre el conjunto real)", line=dict(color='green', dash='dash')))
    fig.add_trace(go.Scatter(x=forecast_df["Date"], y=forecast_df["yhat"], mode="lines", name="Pronóstico a futuro", line=dict(color='red')))
    

    if {"yhat_lower", "yhat_upper"}.issubset(forecast_df.columns):
        fig.add_trace(go.Scatter(
            x=pd.concat([forecast_df["Date"], forecast_df["Date"][::-1]]),
            y=pd.concat([forecast_df["yhat_upper"], forecast_df["yhat_lower"][::-1]]),
            fill='toself', name="Intervalo de pronóstico", opacity=0.2, line=dict(width=0), fillcolor='rgba(255, 0, 0, 0.2)'
        ))
    
    fig.update_layout(
        title=f"{ts_name} - {model_name}: Real, Pronóstico sobre el conjunto de datos, Pronóstico a futuro",
        xaxis_title="Date",
        yaxis_title="Price",
        template="plotly_white",
        height=500
    )
    return fig

def plot_product_forecast(product_name: str, forecast_df: pd.DataFrame, model_name: str):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=forecast_df["Date"], y=forecast_df["yhat"], mode="lines", name=f"Pronóstico de {product_name}", line=dict(color='red')))
    if {"yhat_lower", "yhat_upper"}.issubset(forecast_df.columns):
        fig.add_trace(go.Scatter(
            x=pd.concat([forecast_df["Date"], forecast_df["Date"][::-1]]),
            y=pd.concat([forecast_df["yhat_upper"], forecast_df["yhat_lower"][::-1]]),
            fill='toself', name="Intervalo de pronóstico", opacity=0.2, line=dict(width=0), fillcolor='rgba(255, 0, 0, 0.2)'
        ))
    fig.update_layout(
        title=f"{product_name} - {model_name}: Precio Pronosticado",
        xaxis_title="Date",
        yaxis_title="Price",
        template="plotly_white",
        height=500
    )
    return fig

st.set_page_config(page_title="Caso 1", layout="centered")
st.title("Caso 1")

tab1, tab2, tab3, tab4 = st.tabs(["Exploración de datos", "Entrenamiento modelos", "Precio futuro de los equipos", "Futuros Ajustes/Mejoras"])

with tab1:
    st.markdown("En este caso es necesario realizar pronóstico del precio de las materias primas para los próximos 36 meses." \
    "Para ellos se debe consumir de forma adecuada los datos de cada dataset y preparar los datos para realizar dicho pronóstico.")

    CSV_PATH_X = "C:\\Users\\jrive\\OneDrive\\Documents\\PruebaTecnica\\prueba_tecnica\\datos\\X.csv"  
    CSV_PATH_Y = "C:\\Users\\jrive\\OneDrive\\Documents\\PruebaTecnica\\prueba_tecnica\\datos\\Y.csv"  
    CSV_PATH_Z = "C:\\Users\\jrive\\OneDrive\\Documents\\PruebaTecnica\\prueba_tecnica\\datos\\Z.csv" 

    df_X = pd.read_csv(CSV_PATH_X)
    df_Y = pd.read_csv(CSV_PATH_Y)
    df_Z = pd.read_csv(CSV_PATH_Z)

    st.subheader("Exploración inicial de los datos")
    st.header("X.csv")
    st.dataframe(df_X.head(), use_container_width=True)
    st.header("Y.csv")
    st.dataframe(df_Y.head(), use_container_width=True)
    st.header("Z.csv")
    st.dataframe(df_Z.head(), use_container_width=True)

    st.markdown("Se observa que el archivo Y.csv no está delimitado por comas, sino por punto y coma, por lo que se debe agregar el campo de separador como argumento en la función read_csv. " \
    "También se observa que el formato de la fecha es distinto al de los archivos X.csv y Y.csv, por lo que se debe ajustar. Adicionalmente, el separador de decimales son comas en vez de puntos, por lo que se deben reemplazar." \
    "Finalmente, se observa que además de que en el archivo Z.csv las columnas de Price y Date están en un orden diferente.")

    df_X = pd.read_csv(CSV_PATH_X)
    df_X["Date"] = pd.to_datetime(df_X["Date"], format="%Y-%m-%d", errors="raise")
    df_X["Price"] = df_X["Price"].astype(float)

    df_Y = pd.read_csv(CSV_PATH_Y, sep = ";")
    df_Y["Date"] = pd.to_datetime(df_Y["Date"].str.strip(), format="%d/%m/%Y", errors="raise")
    df_Y["Price"] = df_Y["Price"].astype(str).str.replace(",", ".", regex=False).astype(float)


    df_Z = pd.read_csv(CSV_PATH_Z)
    df_Z["Date"] = pd.to_datetime(df_Z["Date"], format="%Y-%m-%d", errors="raise")
    df_Z["Price"] = df_Z["Price"].astype(float)
    df_Z = df_Z[['Date', 'Price']]

    st.markdown("Se realizaron los ajustes necesarios, también se convirtió a float todos los campos de precio y a datetime todas las fechas.")

    st.subheader("Datos transformados")
    st.header("X.csv")
    st.dataframe(df_X.head(), use_container_width=True)
    st.header("Y.csv")
    st.dataframe(df_Y.head(), use_container_width=True)
    st.header("Z.csv")
    st.dataframe(df_Z.head(), use_container_width=True)

    st.markdown("___")

    st.markdown("Se grafica cada uno de los conjuntos de datos.")

    st.header("X")
    fig = px.line(df_X, x='Date', y='Price', title='Precio en el tiempo')
    fig.update_traces(line=dict(color='magenta'))
    st.plotly_chart(fig)

    st.subheader("Cantidad de filas con precio nulo: " + str( df_X["Price"].isna().sum())) 
    st.subheader("Máxima fecha: " + str( df_X["Date"].max())) 

    st.markdown("___")

    st.header("Y")
    fig = px.line(df_Y, x='Date', y='Price', title='Precio en el tiempo')
    fig.update_traces(line=dict(color='honeydew'))
    st.plotly_chart(fig)

    st.subheader("Cantidad de filas con precio nulo: " + str( df_Y["Price"].isna().sum())) 
    st.subheader("Máxima fecha: " + str( df_Y["Date"].max())) 

    st.markdown("___")

    st.header("Z")
    fig = px.line(df_Z, x='Date', y='Price', title='Precio en el tiempo')
    fig.update_traces(line=dict(color='mediumorchid'))
    st.plotly_chart(fig)

    st.subheader("Cantidad de filas con precio nulo: " + str( df_Z["Price"].isna().sum())) 
    st.subheader("Máxima fecha: " + str( df_Z["Date"].max())) 

    st.markdown("___")
    st.markdown("Se evidencia que la fecha máxima en cada conjunto de datos es diferente, se tomará como fecha inicial para contar los 36 meses " \
    "la fecha final en el conjunto de datos de la materia prima X, para las demás materias primas se extenderá el periodo pronosticado." \
    "Para la materia prima Y se deben pronósticar 1301 días, y para la materia prima Z 1313 días.")


    st.markdown("---")
    st.subheader("Guardar datasets procesados")
    
    if st.button("Guardar datasets como CSV"):

        df_X.to_csv("datos/X_procesado.csv", index=False)
        df_Y.to_csv("datos/Y_procesado.csv", index=False)
        df_Z.to_csv("datos/Z_procesado.csv", index=False)
        
        st.success("¡Datasets guardados exitosamente!")

with tab2:
    st.markdown("Se realizará pronóstico de forma separada para cada materia prima, para finalmente aplicar las combinaciones definidas para los precios de los equipos.")

    st.header("Modelos a utilizar")
    st.subheader("Prophet - Meta")
    st.markdown("Es un modelo de regresión modular con parámetros interpretables desarrollado por Meta para tareas de pronóstico. En esencia" \
    " funciona como una combinación lineal de tres componentes que modelan diferentes aspectos del conjunto de datos:")
    st.latex("""y \\left( t \\right) = g\\left( t \\right) + s\\left( t \\right) + h\\left( t \\right)+ \\epsilon_{t}""")
    st.markdown("Donde g(t) modela cambios no periódicos, s(t) representa los cambios periódicos y h(t) modela los efectos relacionados " \
    "con fechas especiales. Epsilon es un parámetros que representa el error en la estimación que no puede ser explicado por los cambios " \
    "anteriormente mencionados.")
    st.link_button("https://facebook.github.io/prophet/", "https://facebook.github.io/prophet/")

    st.markdown("___")
    st.subheader("ARIMA")
    st.markdown("Es un modelo que integra dos aproximaciones diferentes para realizar pronóstico. Por un lado modelado autoregresivo, y por el otro" \
    " promedios móviles.")
    st.link_button("https://www.ibm.com/think/topics/arima-model", "https://www.ibm.com/think/topics/arima-model")

    st.header("Entrenamiento")
    st.markdown("Se muestran los resultados del entrenamiento de AutoARIMA y Prophet para cada conjunto de datos (X, Y, Z). " \
    "Se muestran predicciones sobre el conjunto de datos original y también sobre las fechas desde la última disponible " \
    "en cada conjunto de datos hasta 2027-04-30.")

    st.markdown("Para el entrenamiento de estos modelos se realizó el seguimiento o tracking de los experimentos mediante MlFlow. " \
    "Esta herramienta permite seguir el entrenamiento de grandes cantidades de modelos y experimentos de forma fácil y sistematizada.")

    st.image("src\\img\\mlflow1.png")
    st.image("src\\img\\mlflow2.png")

    st.markdown("El código con el que se entrenaron los modelos fue:  \n")

    st.code("""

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
    return pd.to_datetime(dt_series, errors="coerce").dt.to_period("M").dt.to_timestamp("M")

def months_diff(d1: pd.Timestamp, d2: pd.Timestamp) -> int:
    p1, p2 = pd.Period(d1, freq="M"), pd.Period(d2, freq="M")
    return max(0, (p2.year - p1.year) * 12 + (p2.month - p1.month))

def future_month_ends(last_date: pd.Timestamp, periods: int) -> pd.DatetimeIndex:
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

            
            """)


    DATASETS = [
        {"name": "X", "csv_path": "datos/X_procesado.csv"},
        {"name": "Y", "csv_path": "datos/Y_procesado.csv"},
        {"name": "Z", "csv_path": "datos/Z_procesado.csv"}
    ]
    FORECAST_END_DATE = "2027-04-30"
    



    client = MlflowClient()

    for dataset in DATASETS:
        ts_name = dataset["name"]
        csv_path = dataset["csv_path"]
        st.subheader(f"Dataset {ts_name}")

        try:
            df = pd.read_csv(csv_path)
            df["Date"] = to_month_end(pd.to_datetime(df["Date"]))
            df = df.sort_values("Date").groupby("Date", as_index=False).last()
            historical_y = df.set_index("Date")["Price"]
            last_date = historical_y.index.max()
        except Exception as e:
            st.error(f"Error loading dataset {ts_name}: {e}")
            continue


        horizon = (pd.to_datetime(FORECAST_END_DATE).to_period("M") - pd.Period(last_date, freq="M")).n
        future_dates = future_month_ends(last_date, horizon)

        st.write("**AutoARIMA**")
        try:

            latest_versions = client.get_latest_versions(f"{ts_name}_AutoARIMA")
            version = latest_versions[0].version
            run_id = latest_versions[0].run_id
            model_uri = f"models:/{ts_name}_AutoARIMA/{version}"
            model = mlflow.sklearn.load_model(model_uri)


            run = client.get_run(run_id)
            metrics = run.data.metrics
            metric_df = pd.DataFrame({
                "Metric": ["RMSE", "MAPE", "SMAPE"],
                "Value": [
                    metrics.get("rmse_holdout", "N/A"),
                    metrics.get("mape_holdout", "N/A"),
                    metrics.get("smape_holdout", "N/A")
                ]
            })


            fitted_yhat = pd.Series(model.predict_in_sample(), index=historical_y.index)


            yhat_future, conf_int = model.predict(n_periods=horizon, return_conf_int=True)
            forecast_df = pd.DataFrame({
                "Date": future_dates,
                "yhat": yhat_future,
                "yhat_lower": conf_int[:, 0],
                "yhat_upper": conf_int[:, 1]
            })


            fig = plot_forecast_streamlit(ts_name, historical_y, fitted_yhat, forecast_df, "AutoARIMA")
            st.plotly_chart(fig, use_container_width=True)


            st.write("**Métricas AutoARIMA (Holdout Set)**")
            st.table(metric_df)
        except Exception as e:
            st.warning(f"Could not load or process AutoARIMA for {ts_name}: {e}")


        st.write("**Prophet**")
        try:

            latest_versions = client.get_latest_versions(f"{ts_name}_Prophet")
            version = latest_versions[0].version
            run_id = latest_versions[0].run_id
            model_uri = f"models:/{ts_name}_Prophet/{version}"
            model = mlflow.prophet.load_model(model_uri)


            run = client.get_run(run_id)
            metrics = run.data.metrics
            metric_df = pd.DataFrame({
                "Metric": ["RMSE", "MAPE", "SMAPE"],
                "Value": [
                    metrics.get("rmse_holdout", "N/A"),
                    metrics.get("mape_holdout", "N/A"),
                    metrics.get("smape_holdout", "N/A")
                ]
            })


            historical_df = df.rename(columns={"Date": "ds", "Price": "y"})[["ds", "y"]]
            fitted_df = model.predict(historical_df[["ds"]])
            fitted_yhat = fitted_df.set_index("ds")["yhat"]


            future_df = pd.DataFrame({"ds": future_dates})
            forecast_df = model.predict(future_df)
            forecast_df = forecast_df.rename(columns={"ds": "Date"})[["Date", "yhat", "yhat_lower", "yhat_upper"]]



            fig = plot_forecast_streamlit(ts_name, historical_y, fitted_yhat, forecast_df, "Prophet")
            st.plotly_chart(fig, use_container_width=True)


            st.write("**Métricas Prophet (Holdout Set)**")
            st.table(metric_df)
        except Exception as e:
            st.warning(f"Could not load or process Prophet for {ts_name}: {e}")

    st.markdown("Se puede evidenciar que con el modelo de AutoARIMA se está incurriendo en overfitting o sobrerepresentación " \
    "del conjunto de datos original, dado que las métricas de error son sumamente bajas pero copian a la perfección el conjunto de " \
    "datos. Por otro lado, aunque las métricas de error resultan mayores en Prophet, las predicciones sobre el conjunto de datos original no " \
    "copia exactamente el comportamiento, sino más bien, las tendencias. Es probable que con más experimentos de variación de parámetros se " \
    "puedan solventar los problemas encontrados en ambos casos.")



with tab3:
    st.markdown("En esta pestaña se calculan los precios pronosticados para Equipo 1 y Equipo 2 usando los pronósticos de las materias primas X, Y y Z de los dos modelos evaluados.")

    DATASETS = [
        {"name": "X", "csv_path": "datos/X_procesado.csv"},
        {"name": "Y", "csv_path": "datos/Y_procesado.csv"},
        {"name": "Z", "csv_path": "datos/Z_procesado.csv"}
    ]
    FORECAST_END_DATE = "2027-04-30"
    client = MlflowClient()

    for model in ["AutoARIMA", "Prophet"]:
        st.subheader(f"Precio basado en los pronósticos de {model}")
        forecast_dict = {}
        last_dates = {}

        for dataset in DATASETS:
            ts_name = dataset["name"]
            csv_path = dataset["csv_path"]
            try:
                df = pd.read_csv(csv_path)
                df["Date"] = to_month_end(pd.to_datetime(df["Date"]))
                df = df.sort_values("Date").groupby("Date", as_index=False).last()
                historical_y = df.set_index("Date")["Price"]
                last_date = historical_y.index.max()
                last_dates[ts_name] = last_date
            except Exception as e:
                st.error(f"{e}")
                continue

            horizon = (pd.to_datetime(FORECAST_END_DATE).to_period("M") - pd.Period(last_date, freq="M")).n
            future_dates = future_month_ends(last_date, horizon)

            try:
                latest_versions = client.get_latest_versions(f"{ts_name}_{model}")
                version = latest_versions[0].version
                model_uri = f"models:/{ts_name}_{model}/{version}"

                if model == "AutoARIMA":
                    model_obj = mlflow.sklearn.load_model(model_uri)
                    yhat_future, conf_int = model_obj.predict(n_periods=horizon, return_conf_int=True)
                    forecast_df = pd.DataFrame({
                        "Date": future_dates,
                        "yhat": yhat_future,
                        "yhat_lower": conf_int[:, 0],
                        "yhat_upper": conf_int[:, 1]
                    })
                elif model == "Prophet":
                    model_obj = mlflow.prophet.load_model(model_uri)
                    future_df = pd.DataFrame({"ds": future_dates})
                    forecast = model_obj.predict(future_df)
                    forecast_df = forecast.rename(columns={"ds": "Date"})[["Date", "yhat", "yhat_lower", "yhat_upper"]]

                forecast_dict[ts_name] = forecast_df
            except Exception as e:
                st.warning(f"{e}")
                continue

        if len(forecast_dict) == 3:
            future_dates_common = future_month_ends(last_dates["X"], (pd.to_datetime(FORECAST_END_DATE).to_period("M") - pd.Period(last_dates["X"], freq="M")).n)

            combined_df = pd.DataFrame({"Date": future_dates_common})

            for ts in ["X", "Y", "Z"]:
                ts_df = forecast_dict[ts][["Date", "yhat", "yhat_lower", "yhat_upper"]].rename(columns={
                    "yhat": f"{ts}_yhat",
                    "yhat_lower": f"{ts}_yhat_lower",
                    "yhat_upper": f"{ts}_yhat_upper"
                })

                ts_df = ts_df[ts_df["Date"] >= future_dates_common[0]]
                combined_df = combined_df.merge(ts_df, on="Date", how="left")


            combined_df["Equipo1_yhat"] = 0.2 * combined_df["X_yhat"] + 0.8 * combined_df["Y_yhat"]
            combined_df["Equipo1_yhat_lower"] = 0.2 * combined_df["X_yhat_lower"] + 0.8 * combined_df["Y_yhat_lower"]
            combined_df["Equipo1_yhat_upper"] = 0.2 * combined_df["X_yhat_upper"] + 0.8 * combined_df["Y_yhat_upper"]


            combined_df["Equipo2_yhat"] = (combined_df["X_yhat"] + combined_df["Y_yhat"] + combined_df["Z_yhat"]) / 3
            combined_df["Equipo2_yhat_lower"] = (combined_df["X_yhat_lower"] + combined_df["Y_yhat_lower"] + combined_df["Z_yhat_lower"]) / 3
            combined_df["Equipo2_yhat_upper"] = (combined_df["X_yhat_upper"] + combined_df["Y_yhat_upper"] + combined_df["Z_yhat_upper"]) / 3


            equipo1_df = combined_df[["Date", "Equipo1_yhat", "Equipo1_yhat_lower", "Equipo1_yhat_upper"]].rename(columns={
                "Equipo1_yhat": "yhat",
                "Equipo1_yhat_lower": "yhat_lower",
                "Equipo1_yhat_upper": "yhat_upper"
            })
            fig1 = plot_product_forecast("Equipo 1", equipo1_df, model)
            st.plotly_chart(fig1, use_container_width=True)


            equipo2_df = combined_df[["Date", "Equipo2_yhat", "Equipo2_yhat_lower", "Equipo2_yhat_upper"]].rename(columns={
                "Equipo2_yhat": "yhat",
                "Equipo2_yhat_lower": "yhat_lower",
                "Equipo2_yhat_upper": "yhat_upper"
            })
            fig2 = plot_product_forecast("Equipo 2", equipo2_df, model)
            st.plotly_chart(fig2, use_container_width=True)
        else:
            st.warning(f"No se pudieron cargar todos los pronósticos para {model}.")

with tab4:
    st.markdown("""
        \n
        Las posibles mejoras que se podrían aplicar a esta solución sería: \n
        - Preparación de la solución para su despliegue utilizando Azure Web App Services \n
        - Utilizar Azure AI Machine Learning Studio para realizar el entrenamiento de los modelos utilizando recursos cloud \n
        - Aumentar la cantidad de modelos de pronóstico e incluir variación de parámetros para encontrar puntos más óptimos. \n
    """)