
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.forecasting.theta import ThetaModel
from statsmodels.tsa.statespace.sarimax import SARIMAX


# ==================================================
# 1. CHEMINS ET PARAMETRES
# ==================================================

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data" / "processed"

INPUT_FILE = DATA_DIR / "A35SNO_clean.csv"

SUMMARY_FILE = DATA_DIR / "walk_forward_comparison.csv"
DETAIL_FILE = DATA_DIR / "walk_forward_details.csv"
FOLD_FILE = DATA_DIR / "walk_forward_fold_metrics.csv"
SEASONAL_COMPARISON_FILE = (
    DATA_DIR / "seasonal_model_comparison.csv"
)

HORIZON = 12
MIN_TRAIN_SIZE = 300
STEP_SIZE = 12
SEASONAL_PERIOD = 12

# Configuration ARIMA commune aux deux modèles SARIMA
ARIMA_ORDER = (1, 1, 1)
MODEL_TREND = "t"

# Configuration du SARIMA saisonnier
SARIMA_SEASONAL_ORDER = (1, 0, 1, SEASONAL_PERIOD)

# Configuration sans composantes saisonnières
NO_SEASONAL_ORDER = (0, 0, 0, SEASONAL_PERIOD)


# ==================================================
# 2. CALCUL DES METRIQUES
# ==================================================

def calculate_metrics(actual, predicted):

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    if len(actual) != len(predicted):
        raise ValueError(
            "Les valeurs réelles et prédites "
            "n'ont pas la même longueur."
        )

    if len(actual) == 0:
        raise ValueError(
            "Impossible de calculer les métriques "
            "sur un tableau vide."
        )

    if not np.isfinite(actual).all():
        raise ValueError(
            "Les valeurs réelles contiennent des valeurs invalides."
        )

    if not np.isfinite(predicted).all():
        raise ValueError(
            "Les prévisions contiennent des valeurs invalides."
        )

    errors = actual - predicted

    # MAE : erreur absolue moyenne
    mae = np.mean(np.abs(errors))

    # RMSE : racine de l'erreur quadratique moyenne
    rmse = np.sqrt(np.mean(errors ** 2))

    # sMAPE : erreur absolue moyenne en pourcentage symétrique
    denominator = np.abs(actual) + np.abs(predicted)

    valid = denominator != 0

    if np.any(valid):
        smape = np.mean(
            200 * np.abs(errors[valid]) / denominator[valid]
        )
    else:
        smape = 0.0

    return {
        "MAE": float(mae),
        "RMSE": float(rmse),
        "sMAPE (%)": float(smape)
    }


# ==================================================
# 3. CHARGEMENT ET VERIFICATION DES DONNEES
# ==================================================

def load_data():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Fichier introuvable : {INPUT_FILE}\n"
            "Exécute d'abord src/preprocessing.py."
        )

    df = pd.read_csv(INPUT_FILE)

    required_columns = {"date", "new_orders"}

    if not required_columns.issubset(df.columns):
        raise ValueError(
            "Le fichier doit contenir les colonnes "
            "'date' et 'new_orders'. "
            f"Colonnes trouvées : {df.columns.tolist()}"
        )

    df = df[["date", "new_orders"]].copy()

    df = df.rename(
        columns={"new_orders": "value"}
    )

    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce"
    )

    df["value"] = pd.to_numeric(
        df["value"],
        errors="coerce"
    )

    df = (
        df.dropna(subset=["date", "value"])
        .sort_values("date")
        .reset_index(drop=True)
    )

    if df.empty:
        raise ValueError(
            "Aucune donnée valide dans le fichier."
        )

    if df["date"].duplicated().any():
        raise ValueError(
            "Des dates en double ont été détectées."
        )

    if not np.isfinite(
        df["value"].to_numpy(dtype=float)
    ).all():
        raise ValueError(
            "Les valeurs contiennent des nombres non finis."
        )

    # Vérification de la continuité mensuelle
    expected_dates = pd.date_range(
        start=df["date"].iloc[0],
        periods=len(df),
        freq="MS"
    )

    actual_dates = pd.DatetimeIndex(df["date"])

    if not actual_dates.equals(expected_dates):
        raise ValueError(
            "Les dates ne constituent pas une série "
            "mensuelle continue."
        )

    if len(df) < MIN_TRAIN_SIZE + HORIZON:
        raise ValueError(
            "Le nombre d'observations est insuffisant "
            "pour effectuer la validation Walk-Forward."
        )

    return df


# ==================================================
# 4. CONSTRUCTION DES FENETRES WALK-FORWARD
# ==================================================

def create_windows(number_of_observations):

    # Dernière origine possible pour disposer
    # de 12 mois complets de test.
    last_origin = number_of_observations - HORIZON

    # Origines espacées de 12 mois.
    # Aucune fenêtre décalée n'est ajoutée.
    origins = list(
        range(
            MIN_TRAIN_SIZE,
            last_origin + 1,
            STEP_SIZE
        )
    )

    if not origins:
        raise ValueError(
            "Impossible de construire les fenêtres "
            "Walk-Forward avec les paramètres actuels."
        )

    return origins


# ==================================================
# 5. ENTRAINEMENT ET PREVISION DES MODELES
# ==================================================

def forecast_model(model_name, train_values):

    train_values = np.asarray(
        train_values,
        dtype=float
    )

    # --------------------------------------------------
    # MODELE 1 : NAIF
    # --------------------------------------------------

    if model_name == "Modèle naïf":

        return np.repeat(
            train_values[-1],
            HORIZON
        )

    # --------------------------------------------------
    # MODELE 2 : SEASONAL NAIVE
    # --------------------------------------------------

    if model_name == "Seasonal Naïve":

        last_season = train_values[-SEASONAL_PERIOD:]

        return np.tile(
            last_season,
            int(np.ceil(HORIZON / SEASONAL_PERIOD))
        )[:HORIZON]

    # --------------------------------------------------
    # MODELE 3 : ARIMA(1,1,1)
    # --------------------------------------------------

    if model_name == "ARIMA(1,1,1)":

        model = ARIMA(
            train_values,
            order=ARIMA_ORDER
        )

        fitted_model = model.fit()

        return np.asarray(
            fitted_model.forecast(steps=HORIZON),
            dtype=float
        )

    # --------------------------------------------------
    # MODELE 4 : ARIMA AVEC DERIVE
    # --------------------------------------------------

    if model_name == "ARIMA avec dérive":

        model = ARIMA(
            train_values,
            order=ARIMA_ORDER,
            trend=MODEL_TREND
        )

        fitted_model = model.fit()

        return np.asarray(
            fitted_model.forecast(steps=HORIZON),
            dtype=float
        )

    # --------------------------------------------------
    # MODELE 5 : HOLT CLASSIQUE
    # --------------------------------------------------

    if model_name == "Holt classique":

        model = ExponentialSmoothing(
            train_values,
            trend="add",
            damped_trend=False,
            seasonal=None,
            initialization_method="estimated"
        )

        fitted_model = model.fit(
            optimized=True
        )

        return np.asarray(
            fitted_model.forecast(HORIZON),
            dtype=float
        )

    # --------------------------------------------------
    # MODELE 6 : HOLT AMORTI
    # --------------------------------------------------

    if model_name == "Holt amorti":

        model = ExponentialSmoothing(
            train_values,
            trend="add",
            damped_trend=True,
            seasonal=None,
            initialization_method="estimated"
        )

        fitted_model = model.fit(
            optimized=True
        )

        return np.asarray(
            fitted_model.forecast(HORIZON),
            dtype=float
        )

    # --------------------------------------------------
    # MODELE 7 : THETA
    # --------------------------------------------------

    if model_name == "Theta":

        series = pd.Series(
            train_values,
            dtype=float
        )

        model = ThetaModel(
            series,
            period=SEASONAL_PERIOD,
            deseasonalize=False
        )

        fitted_model = model.fit()

        return np.asarray(
            fitted_model.forecast(HORIZON),
            dtype=float
        )

    # --------------------------------------------------
    # MODELE 8 : SARIMA AVEC SAISONNALITE
    # --------------------------------------------------

    if model_name == "SARIMA":

        model = SARIMAX(
            train_values,
            order=ARIMA_ORDER,
            seasonal_order=SARIMA_SEASONAL_ORDER,
            trend=MODEL_TREND,
            enforce_stationarity=False,
            enforce_invertibility=False
        )

        fitted_model = model.fit(
            disp=False,
            maxiter=200
        )

        return np.asarray(
            fitted_model.forecast(steps=HORIZON),
            dtype=float
        )

    # --------------------------------------------------
    # MODELE 9 : SARIMA SANS TERMES SAISONNIERS
    # --------------------------------------------------

    if model_name == "SARIMA sans saisonnalité":

        model = SARIMAX(
            train_values,
            order=ARIMA_ORDER,
            seasonal_order=NO_SEASONAL_ORDER,
            trend=MODEL_TREND,
            enforce_stationarity=False,
            enforce_invertibility=False
        )

        fitted_model = model.fit(
            disp=False,
            maxiter=200
        )

        return np.asarray(
            fitted_model.forecast(steps=HORIZON),
            dtype=float
        )

    raise ValueError(
        f"Modèle inconnu : {model_name}"
    )


# ==================================================
# 6. VALIDATION WALK-FORWARD
# ==================================================

def run_walk_forward(df):

    model_names = [
        "Modèle naïf",
        "Seasonal Naïve",
        "ARIMA(1,1,1)",
        "ARIMA avec dérive",
        "Holt classique",
        "Holt amorti",
        "Theta",
        "SARIMA",
        "SARIMA sans saisonnalité"
    ]

    origins = create_windows(len(df))

    detailed_results = []

    print("\n========== VALIDATION WALK-FORWARD ==========")

    print(f"Nombre total d'observations : {len(df)}")
    print(f"Nombre de fenêtres : {len(origins)}")
    print(f"Horizon de prévision : {HORIZON} mois")
    print(f"Taille minimale d'entraînement : {MIN_TRAIN_SIZE}")

    for fold_number, origin in enumerate(origins, start=1):

        train = df.iloc[:origin].copy()

        test = df.iloc[
            origin:origin + HORIZON
        ].copy()

        train_values = train["value"].to_numpy(dtype=float)
        actual_values = test["value"].to_numpy(dtype=float)

        if len(test) != HORIZON:
            raise ValueError(
                f"La fenêtre {fold_number} ne contient pas "
                f"{HORIZON} observations de test."
            )

        print(
            f"\nFenêtre {fold_number}/{len(origins)} "
            f"| Entraînement : {len(train)} observations "
            f"| Test : {test['date'].iloc[0].date()} "
            f"à {test['date'].iloc[-1].date()}"
        )

        for model_name in model_names:

            print(f"  Entraînement : {model_name}")

            try:

                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")

                    predictions = forecast_model(
                        model_name,
                        train_values
                    )

                predictions = np.asarray(
                    predictions,
                    dtype=float
                )

                if len(predictions) != HORIZON:
                    raise ValueError(
                        "Nombre de prévisions incorrect."
                    )

                if not np.isfinite(predictions).all():
                    raise ValueError(
                        "Le modèle a produit des valeurs non finies."
                    )

            except Exception as error:

                raise RuntimeError(
                    f"Echec du modèle '{model_name}' "
                    f"à la fenêtre {fold_number} : {error}"
                ) from error

            for i in range(HORIZON):

                detailed_results.append({
                    "Fenêtre": fold_number,
                    "Modèle": model_name,
                    "Date": test["date"].iloc[i],
                    "Actual": actual_values[i],
                    "Prediction": predictions[i]
                })

    details = pd.DataFrame(detailed_results)

    return details


# ==================================================
# 7. COMPARAISON DES MODELES
# ==================================================

def create_comparison(details):

    results = []
    fold_results = []

    for model_name, group in details.groupby("Modèle"):

        # Métriques sur toutes les observations évaluées.
        pooled_metrics = calculate_metrics(
            group["Actual"],
            group["Prediction"]
        )

        # Métriques calculées séparément pour chaque fenêtre.
        model_fold_metrics = []

        for fold_number, fold in group.groupby("Fenêtre"):

            metrics = calculate_metrics(
                fold["Actual"],
                fold["Prediction"]
            )

            model_fold_metrics.append(metrics)

            fold_results.append({
                "Modèle": model_name,
                "Fenêtre": fold_number,
                **metrics
            })

        fold_metrics_df = pd.DataFrame(
            model_fold_metrics
        )

        results.append({
            "Modèle": model_name,
            **pooled_metrics,
            "MAE moyen par fenêtre": fold_metrics_df["MAE"].mean(),
            "Ecart-type MAE entre fenêtres": (
                fold_metrics_df["MAE"].std(ddof=0)
            ),
            "RMSE moyen par fenêtre": fold_metrics_df["RMSE"].mean(),
            "Nombre de fenêtres": len(fold_metrics_df)
        })

    comparison = pd.DataFrame(results)

    # Classements : plus la métrique est faible,
    # meilleur est le résultat.

    comparison["Rang MAE"] = (
        comparison["MAE"]
        .rank(method="min")
        .astype(int)
    )

    comparison["Rang RMSE"] = (
        comparison["RMSE"]
        .rank(method="min")
        .astype(int)
    )

    comparison["Rang sMAPE"] = (
        comparison["sMAPE (%)"]
        .rank(method="min")
        .astype(int)
    )

    comparison["Classement global"] = (
        comparison["Rang MAE"]
        + comparison["Rang RMSE"]
        + comparison["Rang sMAPE"]
    )

    comparison = comparison.sort_values(
        [
            "Classement global",
            "RMSE",
            "MAE"
        ]
    ).reset_index(drop=True)

    fold_comparison = pd.DataFrame(fold_results)

    return comparison, fold_comparison


# ==================================================
# 8. COMPARAISON SPECIFIQUE DES MODELES SAISONNIERS
# ==================================================

def compare_seasonal_models(details):

    print(
        "\n========== COMPARAISON SAISONNIERE CONTROLEE =========="
    )

    seasonal_name = "SARIMA"
    nonseasonal_name = "SARIMA sans saisonnalité"

    seasonal_data = details[
        details["Modèle"] == seasonal_name
    ].copy()

    nonseasonal_data = details[
        details["Modèle"] == nonseasonal_name
    ].copy()

    if seasonal_data.empty or nonseasonal_data.empty:
        raise ValueError(
            "Les résultats des deux modèles SARIMA "
            "sont nécessaires pour la comparaison."
        )

    # Vérifier que les deux modèles ont exactement
    # les mêmes fenêtres et les mêmes dates de test.

    seasonal_data = seasonal_data.sort_values(
        ["Fenêtre", "Date"]
    ).reset_index(drop=True)

    nonseasonal_data = nonseasonal_data.sort_values(
        ["Fenêtre", "Date"]
    ).reset_index(drop=True)

    if not seasonal_data["Date"].equals(
        nonseasonal_data["Date"]
    ):
        raise ValueError(
            "Les périodes de test des deux modèles "
            "ne sont pas identiques."
        )

    if not seasonal_data["Actual"].equals(
        nonseasonal_data["Actual"]
    ):
        raise ValueError(
            "Les valeurs réelles ne sont pas identiques."
        )

    seasonal_metrics = calculate_metrics(
        seasonal_data["Actual"],
        seasonal_data["Prediction"]
    )

    nonseasonal_metrics = calculate_metrics(
        nonseasonal_data["Actual"],
        nonseasonal_data["Prediction"]
    )

    rows = []

    for model_name, metrics in [
        (seasonal_name, seasonal_metrics),
        (nonseasonal_name, nonseasonal_metrics)
    ]:

        rows.append({
            "Modèle": model_name,
            **metrics
        })

    comparison = pd.DataFrame(rows)

    # Calcul de l'amélioration du SARIMA saisonnier
    # par rapport au modèle sans saisonnalité.
    # Une valeur positive signifie une erreur plus faible.

    seasonal_gain = {}

    for metric in ["MAE", "RMSE", "sMAPE (%)"]:

        reference = nonseasonal_metrics[metric]
        seasonal = seasonal_metrics[metric]

        if reference != 0:
            gain = (
                (reference - seasonal)
                / reference
            ) * 100
        else:
            gain = np.nan

        seasonal_gain[metric] = gain

    print(
        comparison.round(2).to_string(index=False)
    )

    print(
        "\nAmélioration du SARIMA saisonnier "
        "par rapport au modèle sans saisonnalité :"
    )

    for metric, gain in seasonal_gain.items():

        if pd.notna(gain):
            print(f"{metric} : {gain:.2f} %")
        else:
            print(f"{metric} : non calculable")

    output = comparison.copy()

    output["Amélioration SARIMA saisonnier (%)"] = np.nan

    for metric, gain in seasonal_gain.items():

        output.loc[
            output["Modèle"] == seasonal_name,
            f"Gain {metric} (%)"
        ] = gain

    output.to_csv(
        SEASONAL_COMPARISON_FILE,
        index=False
    )

    print(
        f"\nComparaison enregistrée : "
        f"{SEASONAL_COMPARISON_FILE.name}"
    )

    return comparison


# ==================================================
# 9. PROGRAMME PRINCIPAL
# ==================================================

def main():

    print("\n========== CHARGEMENT DES DONNEES ==========")

    df = load_data()

    print(f"Observations : {len(df)}")
    print(f"Première date : {df['date'].iloc[0].date()}")
    print(f"Dernière date : {df['date'].iloc[-1].date()}")

    # Validation Walk-Forward
    details = run_walk_forward(df)

    # Comparaison générale
    comparison, fold_comparison = create_comparison(
        details
    )

    # Comparaison spécifique SARIMA saisonnier
    # contre SARIMA sans termes saisonniers.
    seasonal_comparison = compare_seasonal_models(
        details
    )

    # --------------------------------------------------
    # SAUVEGARDE DES RESULTATS
    # --------------------------------------------------

    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    details.to_csv(
        DETAIL_FILE,
        index=False
    )

    comparison.to_csv(
        SUMMARY_FILE,
        index=False
    )

    fold_comparison.to_csv(
        FOLD_FILE,
        index=False
    )

    # --------------------------------------------------
    # AFFICHAGE DES RESULTATS GENERAUX
    # --------------------------------------------------

    print(
        "\n========== COMPARAISON DES 9 MODELES =========="
    )

    print(
        comparison[
            [
                "Modèle",
                "MAE",
                "RMSE",
                "sMAPE (%)",
                "MAE moyen par fenêtre",
                "Ecart-type MAE entre fenêtres"
            ]
        ].round(2).to_string(index=False)
    )

    print("\n========== CLASSEMENT GLOBAL ==========")

    print(
        comparison[
            [
                "Modèle",
                "Rang MAE",
                "Rang RMSE",
                "Rang sMAPE",
                "Classement global"
            ]
        ].to_string(index=False)
    )

    # --------------------------------------------------
    # MEILLEUR MODELE
    # --------------------------------------------------

    best_model = comparison.iloc[0]

    print("\n========== MEILLEUR MODELE ==========")

    print(f"Modèle : {best_model['Modèle']}")
    print(f"MAE : {best_model['MAE']:.2f}")
    print(f"RMSE : {best_model['RMSE']:.2f}")
    print(f"sMAPE : {best_model['sMAPE (%)']:.2f} %")

    # --------------------------------------------------
    # FICHIERS GENERES
    # --------------------------------------------------

    print("\n========== FICHIERS ENREGISTRES ==========")

    print(f"Classement : {SUMMARY_FILE.name}")
    print(f"Prévisions détaillées : {DETAIL_FILE.name}")
    print(f"Métriques par fenêtre : {FOLD_FILE.name}")
    print(
        f"Comparaison saisonnière : "
        f"{SEASONAL_COMPARISON_FILE.name}"
    )

    print("\nValidation Walk-Forward terminée.")


if __name__ == "__main__":
    main()
