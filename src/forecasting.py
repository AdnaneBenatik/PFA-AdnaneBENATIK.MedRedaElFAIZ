
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import Holt
from statsmodels.tsa.statespace.sarimax import SARIMAX


# --------------------------------------------------
# 1. CHEMINS ET PARAMETRES
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_FILE = ROOT_DIR / "data" / "processed" / "A35SNO_clean.csv"
OUTPUT_DIR = ROOT_DIR / "data" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

HORIZON = 12

# Configuration du modèle retenu après comparaison
SARIMA_ORDER = (1, 1, 1)
SARIMA_SEASONAL_ORDER = (1, 0, 1, 12)


# --------------------------------------------------
# 2. CHARGEMENT ET PREPARATION DES DONNEES
# --------------------------------------------------

def load_data():

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Fichier introuvable : {DATA_FILE}\n"
            "Exécute d'abord le nettoyage des données."
        )

    df = pd.read_csv(DATA_FILE)

    df.columns = [
        column.strip().lower()
        for column in df.columns
    ]

    if "date" not in df.columns:
        raise ValueError(
            "La colonne 'date' est absente du fichier."
        )

    # Identifier la colonne contenant les valeurs
    value_columns = [
        column for column in df.columns
        if column != "date"
        and pd.to_numeric(
            df[column],
            errors="coerce"
        ).notna().any()
    ]

    if len(value_columns) != 1:
        raise ValueError(
            "Impossible d'identifier automatiquement "
            "une seule colonne de valeurs."
        )

    value_column = value_columns[0]

    df = df[["date", value_column]].copy()

    df = df.rename(
        columns={value_column: "value"}
    )

    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce"
    )

    df["value"] = pd.to_numeric(
        df["value"],
        errors="coerce"
    )

    df = df.dropna(
        subset=["date", "value"]
    )

    # Les observations sont mensuelles.
    # On normalise les dates au premier jour du mois.
    df["date"] = (
        df["date"]
        .dt.to_period("M")
        .dt.to_timestamp()
    )

    df = df.sort_values("date").reset_index(drop=True)

    # Vérifier les doublons
    if df["date"].duplicated().any():
        raise ValueError(
            "Des dates mensuelles sont présentes plusieurs fois."
        )

    # Vérifier la continuité mensuelle
    expected_dates = pd.date_range(
        start=df["date"].min(),
        end=df["date"].max(),
        freq="MS"
    )

    if not df["date"].equals(
        pd.Series(expected_dates, name="date")
    ):
        raise ValueError(
            "La série contient des mois manquants "
            "ou des dates mensuelles incorrectes."
        )

    if len(df) <= HORIZON:
        raise ValueError(
            "Il faut plus de 12 observations "
            "pour entraîner les modèles."
        )

    # Utiliser un index mensuel explicite
    df = df.set_index("date")

    df.index.freq = "MS"

    return df


# --------------------------------------------------
# 3. SAUVEGARDE DES PREVISIONS DES MODELES
# --------------------------------------------------

def save_forecast(
    filename,
    dates,
    actual_values,
    predictions
):

    results = pd.DataFrame({
        "date": pd.to_datetime(dates).to_numpy(),
        "actual": list(actual_values),
        "prediction": list(predictions)
    })

    output_path = OUTPUT_DIR / filename

    results.to_csv(
        output_path,
        index=False
    )

    print(
        f"Fichier enregistré : {output_path.name}"
    )


# --------------------------------------------------
# 4. GRAPHIQUE DES PREVISIONS FINALES
# --------------------------------------------------

def plot_final_forecast(
    historical_values,
    forecast_results
):

    plt.figure(figsize=(14, 7))

    # Historique
    plt.plot(
        historical_values.index,
        historical_values.values,
        label="Nouvelles commandes historiques",
        linewidth=1.8
    )

    # Prévisions
    plt.plot(
        forecast_results.index,
        forecast_results["prediction"],
        label="Prévisions SARIMA",
        linewidth=2,
        linestyle="--"
    )

    # Intervalle de confiance à 95 %
    plt.fill_between(
        forecast_results.index,
        forecast_results["lower_95"],
        forecast_results["upper_95"],
        alpha=0.2,
        label="Intervalle de prévision à 95 %"
    )

    # Séparation entre historique et prévisions
    plt.axvline(
        historical_values.index[-1],
        linestyle=":",
        linewidth=1.5,
        label="Début de la période prévisionnelle"
    )

    plt.title(
        "Prévision des nouvelles commandes "
        "du secteur des équipements électriques"
    )

    plt.xlabel("Date")

    plt.ylabel(
        "Nouvelles commandes (millions de dollars)"
    )

    plt.legend()

    plt.grid(
        True,
        alpha=0.3
    )

    plt.tight_layout()

    output_path = (
        OUTPUT_DIR / "sarima_final_forecast.png"
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(
        f"Graphique enregistré : {output_path.name}"
    )


# --------------------------------------------------
# 5. VALIDATION HISTORIQUE DES CINQ PREMIERS MODELES
# --------------------------------------------------

def run_previous_models(df):

    values = df["value"]

    # Séparation chronologique
    train = values.iloc[:-HORIZON]
    test = values.iloc[-HORIZON:]

    test_dates = test.index

    print("\n========== DONNEES ==========")

    print(
        f"Nombre total d'observations : {len(df)}"
    )

    print(
        f"Données d'entraînement : {len(train)}"
    )

    print(
        f"Données de test : {len(test)}"
    )

    print(
        f"Dernière valeur d'entraînement : {train.iloc[-1]}"
    )

    # --------------------------------------------------
    # MODELE 1 : NAIF
    # --------------------------------------------------

    naive_predictions = [
        train.iloc[-1]
    ] * len(test)

    save_forecast(
        "naive_forecast.csv",
        test_dates,
        test,
        naive_predictions
    )

    # --------------------------------------------------
    # MODELE 2 : ARIMA(1,1,1)
    # --------------------------------------------------

    arima_model = ARIMA(
        train,
        order=(1, 1, 1)
    )

    arima_fitted = arima_model.fit()

    arima_predictions = arima_fitted.forecast(
        steps=len(test)
    )

    save_forecast(
        "arima_forecast.csv",
        test_dates,
        test,
        arima_predictions
    )

    # --------------------------------------------------
    # MODELE 3 : ARIMA AVEC DERIVE
    # --------------------------------------------------

    arima_drift_model = ARIMA(
        train,
        order=(1, 1, 1),
        trend="t"
    )

    arima_drift_fitted = arima_drift_model.fit()

    arima_drift_predictions = (
        arima_drift_fitted.forecast(
            steps=len(test)
        )
    )

    save_forecast(
        "arima_drift_forecast.csv",
        test_dates,
        test,
        arima_drift_predictions
    )

    # --------------------------------------------------
    # MODELE 4 : HOLT CLASSIQUE
    # --------------------------------------------------

    holt_model = Holt(
        train,
        damped_trend=False,
        initialization_method="estimated"
    )

    holt_fitted = holt_model.fit(
        optimized=True
    )

    holt_predictions = holt_fitted.forecast(
        steps=len(test)
    )

    save_forecast(
        "holt_forecast.csv",
        test_dates,
        test,
        holt_predictions
    )

    # --------------------------------------------------
    # MODELE 5 : HOLT AMORTI
    # --------------------------------------------------

    holt_damped_model = Holt(
        train,
        damped_trend=True,
        initialization_method="estimated"
    )

    holt_damped_fitted = holt_damped_model.fit(
        optimized=True
    )

    holt_damped_predictions = (
        holt_damped_fitted.forecast(
            steps=len(test)
        )
    )

    save_forecast(
        "holt_damped_forecast.csv",
        test_dates,
        test,
        holt_damped_predictions
    )

    # Affichage des prévisions Holt classique
    print("\n========== PREVISIONS HOLT CLASSIQUE ==========")

    holt_results = pd.DataFrame({
        "Date": test_dates.strftime("%Y-%m"),
        "Valeur réelle": test.values,
        "Prévision Holt": holt_predictions.values
    })

    print(
        holt_results.to_string(index=False)
    )

    # Affichage des prévisions Holt amorti
    print("\n========== PREVISIONS HOLT AMORTI ==========")

    holt_damped_results = pd.DataFrame({
        "Date": test_dates.strftime("%Y-%m"),
        "Valeur réelle": test.values,
        "Prévision Holt amorti": holt_damped_predictions.values
    })

    print(
        holt_damped_results.to_string(index=False)
    )


# --------------------------------------------------
# 6. MODELE FINAL : SARIMA SAISONNIER
# --------------------------------------------------

def run_final_sarima(df):

    print("\n========== MODELE FINAL SARIMA ==========")

    values = df["value"].astype(float)

    print(
        f"Observations utilisées : {len(values)}"
    )

    print(
        f"Première date : {values.index.min():%Y-%m}"
    )

    print(
        f"Dernière date : {values.index.max():%Y-%m}"
    )

    print(
        f"Ordre ARIMA : {SARIMA_ORDER}"
    )

    print(
        f"Ordre saisonnier : {SARIMA_SEASONAL_ORDER}"
    )

    # Ajustement sur toutes les observations
    model = SARIMAX(
        values,
        order=SARIMA_ORDER,
        seasonal_order=SARIMA_SEASONAL_ORDER,
        trend="t",
        enforce_stationarity=False,
        enforce_invertibility=False
    )

    fitted_model = model.fit(
        disp=False
    )

    print("\n========== RESULTATS DE L'AJUSTEMENT ==========")

    print(
        f"AIC : {fitted_model.aic:.4f}"
    )

    print(
        f"BIC : {fitted_model.bic:.4f}"
    )

    # Prévision des 12 prochains mois
    forecast_object = fitted_model.get_forecast(
        steps=HORIZON
    )

    # Résumé avec intervalle de prévision à 95 %
    forecast_summary = (
        forecast_object.summary_frame(alpha=0.05)
    )

    # Construire les dates futures
    future_dates = pd.date_range(
        start=values.index[-1] + pd.offsets.MonthBegin(1),
        periods=HORIZON,
        freq="MS"
    )

    forecast_results = pd.DataFrame(
        {
            "prediction": forecast_summary["mean"].to_numpy(),
            "lower_95": forecast_summary["mean_ci_lower"].to_numpy(),
            "upper_95": forecast_summary["mean_ci_upper"].to_numpy()
        },
        index=future_dates
    )

    forecast_results.index.name = "date"

    # --------------------------------------------------
    # AFFICHAGE DES PREVISIONS
    # --------------------------------------------------

    print("\n========== PREVISIONS FINALES SARIMA ==========")

    display_results = forecast_results.copy()

    display_results.index = (
        display_results.index.strftime("%Y-%m")
    )

    display_results = display_results.rename(
        columns={
            "prediction": "Prévision",
            "lower_95": "Borne inférieure 95 %",
            "upper_95": "Borne supérieure 95 %"
        }
    )

    print(
        display_results.round(2).to_string()
    )

    # --------------------------------------------------
    # SAUVEGARDE CSV
    # --------------------------------------------------

    output_path = (
        OUTPUT_DIR / "sarima_final_forecast.csv"
    )

    forecast_results.to_csv(
        output_path,
        index_label="date"
    )

    print(
        f"\nPrévisions enregistrées : {output_path.name}"
    )

    # --------------------------------------------------
    # SAUVEGARDE DU GRAPHIQUE
    # --------------------------------------------------

    plot_final_forecast(
        historical_values=values,
        forecast_results=forecast_results
    )

    return fitted_model, forecast_results


# --------------------------------------------------
# 7. PROGRAMME PRINCIPAL
# --------------------------------------------------

def main():

    print("\n========== CHARGEMENT DES DONNEES ==========")

    df = load_data()

    print(
        f"Observations : {len(df)}"
    )

    print(
        f"Première date : {df.index.min():%Y-%m-%d}"
    )

    print(
        f"Dernière date : {df.index.max():%Y-%m-%d}"
    )

    # Conserver les prévisions historiques des cinq modèles
    print(
        "\n========== COMPARAISON HISTORIQUE =========="
    )

    run_previous_models(df)

    # Prévisions finales SARIMA sur toutes les données
    fitted_model, forecast_results = run_final_sarima(df)

    print("\n========== TERMINÉ ==========")

    print(
        "Les prévisions finales sont disponibles dans :"
    )

    print(
        OUTPUT_DIR / "sarima_final_forecast.csv"
    )

    print(
        OUTPUT_DIR / "sarima_final_forecast.png"
    )


if __name__ == "__main__":
    main()
    