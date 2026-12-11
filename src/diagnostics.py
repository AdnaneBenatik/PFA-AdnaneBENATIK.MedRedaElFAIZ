
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.stats.stattools import jarque_bera
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.graphics.gofplots import qqplot


# ============================================================
# CONFIGURATION
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_FILE = ROOT_DIR / "data" / "processed" / "A35SNO_clean.csv"
OUTPUT_DIR = ROOT_DIR / "data" / "processed"

BURN_IN = 12
LJUNG_BOX_LAGS = [12, 24]
ARCH_LAGS = 12

MODEL_CONFIGS = {
    "SARIMA saisonnier": {
        "order": (1, 1, 1),
        "seasonal_order": (1, 0, 1, 12),
        "model_df": 4,
        "suffix": "sarima_saisonnier",
    },
    "SARIMA sans saisonnalité": {
        "order": (1, 1, 1),
        "seasonal_order": (0, 0, 0, 12),
        "model_df": 2,
        "suffix": "sarima_sans_saisonnalite",
    },
}


# ============================================================
# CHARGEMENT DES DONNEES
# ============================================================

def load_data():
    """Charge et vérifie la série mensuelle nettoyée."""

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Fichier introuvable : {DATA_FILE}"
        )

    df = pd.read_csv(DATA_FILE)

    required_columns = {"date", "new_orders"}

    if not required_columns.issubset(df.columns):
        raise ValueError(
            "Le fichier doit contenir les colonnes "
            "'date' et 'new_orders'."
        )

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["new_orders"] = pd.to_numeric(
        df["new_orders"], errors="coerce"
    )

    df = df.dropna(subset=["date", "new_orders"])
    df = df.sort_values("date").reset_index(drop=True)

    if df["date"].duplicated().any():
        raise ValueError("Des dates dupliquées ont été détectées.")

    if not np.isfinite(df["new_orders"]).all():
        raise ValueError("La série contient des valeurs non finies.")

    expected_dates = pd.date_range(
        start=df["date"].min(),
        end=df["date"].max(),
        freq="MS",
    )

    if not df["date"].reset_index(drop=True).equals(
        pd.Series(expected_dates)
    ):
        raise ValueError(
            "La série ne présente pas une continuité mensuelle."
        )

    series = pd.Series(
        df["new_orders"].to_numpy(dtype=float),
        index=pd.DatetimeIndex(df["date"]),
        name="new_orders",
    )

    print("\n========== CHARGEMENT DES DONNEES ==========")
    print(f"Observations : {len(series)}")
    print(f"Première date : {series.index.min().date()}")
    print(f"Dernière date : {series.index.max().date()}")

    return series


# ============================================================
# AJUSTEMENT DES MODELES
# ============================================================

def fit_model(series, config):
    """Ajuste un modèle SARIMAX."""

    model = SARIMAX(
        series,
        order=config["order"],
        seasonal_order=config["seasonal_order"],
        trend="t",
        enforce_stationarity=False,
        enforce_invertibility=False,
    )

    return model.fit(disp=False)


# ============================================================
# CALCUL DES DIAGNOSTICS
# ============================================================

def calculate_diagnostics(residuals, model_df):
    """Calcule les tests statistiques sur les résidus."""

    residuals = pd.Series(residuals).dropna()

    # Test de Ljung-Box
    ljung_box = acorr_ljungbox(
        residuals,
        lags=LJUNG_BOX_LAGS,
        model_df=model_df,
        return_df=True,
    )

    # Test de Jarque-Bera
    jb_stat, jb_pvalue, skewness, kurtosis = jarque_bera(
        residuals
    )

    # Test ARCH
    arch_stat, arch_pvalue, arch_f_stat, arch_f_pvalue = (
        het_arch(residuals, nlags=ARCH_LAGS)
    )

    results = {
        "Nombre de résidus": len(residuals),
        "Moyenne des résidus": residuals.mean(),
        "Écart-type des résidus": residuals.std(),
        "Jarque-Bera statistique": jb_stat,
        "Jarque-Bera p-value": jb_pvalue,
        "Asymétrie": skewness,
        "Kurtosis": kurtosis,
        "ARCH statistique": arch_stat,
        "ARCH p-value": arch_pvalue,
    }

    for lag in LJUNG_BOX_LAGS:
        results[f"Ljung-Box statistique lag {lag}"] = (
            ljung_box.loc[lag, "lb_stat"]
        )
        results[f"Ljung-Box p-value lag {lag}"] = (
            ljung_box.loc[lag, "lb_pvalue"]
        )

    return results, ljung_box


# ============================================================
# INTERPRETATION DES TESTS
# ============================================================

def interpret_results(results, model_name):
    """Affiche une interprétation simple des tests."""

    print(f"\n---------- {model_name} ----------")

    print(
        f"Moyenne des résidus : "
        f"{results['Moyenne des résidus']:.4f}"
    )
    print(
        f"Écart-type des résidus : "
        f"{results['Écart-type des résidus']:.4f}"
    )

    for lag in LJUNG_BOX_LAGS:
        p_value = results[f"Ljung-Box p-value lag {lag}"]

        if p_value < 0.05:
            conclusion = "Autocorrélation détectée"
        else:
            conclusion = "Pas d'autocorrélation significative détectée"

        print(
            f"Ljung-Box lag {lag} : "
            f"p-value = {p_value:.6f} -> {conclusion}"
        )

    jb_pvalue = results["Jarque-Bera p-value"]

    if jb_pvalue < 0.05:
        jb_conclusion = "Normalité rejetée"
    else:
        jb_conclusion = "Normalité non rejetée"

    print(
        f"Jarque-Bera : p-value = {jb_pvalue:.6f} "
        f"-> {jb_conclusion}"
    )

    arch_pvalue = results["ARCH p-value"]

    if arch_pvalue < 0.05:
        arch_conclusion = "Effets ARCH détectés"
    else:
        arch_conclusion = "Pas d'effets ARCH significatifs détectés"

    print(
        f"ARCH : p-value = {arch_pvalue:.6f} "
        f"-> {arch_conclusion}"
    )


# ============================================================
# GRAPHIQUES DES RESIDUS
# ============================================================

def save_diagnostic_plots(residuals, model_name, suffix):
    """Enregistre quatre graphiques de diagnostic."""

    # 1. Résidus dans le temps
    plt.figure(figsize=(12, 5))
    plt.plot(residuals.index, residuals.values)
    plt.axhline(0, linestyle="--")
    plt.title(f"Résidus - {model_name}")
    plt.xlabel("Date")
    plt.ylabel("Résidu")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / f"residus_temps_{suffix}.png",
        dpi=300,
    )
    plt.close()

    # 2. Histogramme
    plt.figure(figsize=(8, 5))
    plt.hist(
        residuals.values,
        bins=25,
        edgecolor="black",
    )
    plt.title(f"Histogramme des résidus - {model_name}")
    plt.xlabel("Résidu")
    plt.ylabel("Fréquence")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / f"histogramme_residus_{suffix}.png",
        dpi=300,
    )
    plt.close()

    # 3. Fonction d'autocorrélation
    fig, ax = plt.subplots(figsize=(10, 5))
    plot_acf(
        residuals,
        lags=36,
        zero=False,
        ax=ax,
    )
    ax.set_title(f"ACF des résidus - {model_name}")
    ax.set_xlabel("Retard")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(
        OUTPUT_DIR / f"acf_residus_{suffix}.png",
        dpi=300,
    )
    plt.close(fig)

    # 4. QQ-Plot
    fig, ax = plt.subplots(figsize=(7, 7))
    qqplot(
        residuals,
        line="s",
        ax=ax,
    )
    ax.set_title(f"QQ-Plot des résidus - {model_name}")
    fig.tight_layout()
    fig.savefig(
        OUTPUT_DIR / f"qqplot_residus_{suffix}.png",
        dpi=300,
    )
    plt.close(fig)


# ============================================================
# ANALYSE D'UN MODELE
# ============================================================

def analyze_model(series, model_name, config):
    """Ajuste un modèle et analyse ses résidus."""

    print(f"\n========== AJUSTEMENT : {model_name} ==========")

    fitted_model = fit_model(series, config)

    print(f"AIC : {fitted_model.aic:.4f}")
    print(f"BIC : {fitted_model.bic:.4f}")

    # Récupération des résidus
    residuals = pd.Series(
        np.asarray(fitted_model.resid),
        index=series.index,
    )

    # Suppression des premiers résidus pour limiter
    # l'influence de l'initialisation du modèle.
    residuals = residuals.iloc[BURN_IN:]

    residuals.name = "residual"

    # Calcul des tests
    results, ljung_box = calculate_diagnostics(
        residuals,
        config["model_df"],
    )

    results["Modèle"] = model_name
    results["AIC"] = fitted_model.aic
    results["BIC"] = fitted_model.bic

    # Affichage des tests
    interpret_results(results, model_name)

    print("\nDétail du test de Ljung-Box :")
    print(ljung_box.to_string())

    # Enregistrement des résidus
    residuals_df = pd.DataFrame({
        "date": residuals.index,
        "residual": residuals.values,
    })

    residuals_df.to_csv(
        OUTPUT_DIR / f"residus_{config['suffix']}.csv",
        index=False,
    )

    # Enregistrement des graphiques
    save_diagnostic_plots(
        residuals,
        model_name,
        config["suffix"],
    )

    return results


# ============================================================
# PROGRAMME PRINCIPAL
# ============================================================

def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    series = load_data()

    all_results = []

    for model_name, config in MODEL_CONFIGS.items():

        results = analyze_model(
            series,
            model_name,
            config,
        )

        all_results.append(results)

    # Tableau comparatif
    comparison = pd.DataFrame(all_results)

    columns_order = [
        "Modèle",
        "AIC",
        "BIC",
        "Nombre de résidus",
        "Moyenne des résidus",
        "Écart-type des résidus",
        "Ljung-Box statistique lag 12",
        "Ljung-Box p-value lag 12",
        "Ljung-Box statistique lag 24",
        "Ljung-Box p-value lag 24",
        "Jarque-Bera statistique",
        "Jarque-Bera p-value",
        "Asymétrie",
        "Kurtosis",
        "ARCH statistique",
        "ARCH p-value",
    ]

    comparison = comparison[columns_order]

    comparison.to_csv(
        OUTPUT_DIR / "sarima_diagnostics_comparison.csv",
        index=False,
    )

    print("\n========== COMPARAISON DES DIAGNOSTICS ==========")
    print(comparison.to_string(index=False))

    print("\n========== FICHIERS ENREGISTRES ==========")
    print("Comparaison : sarima_diagnostics_comparison.csv")
    print("Résidus : deux fichiers CSV")
    print("Graphiques : huit fichiers PNG")

    print("\nAnalyse des diagnostics terminée.")


if __name__ == "__main__":
    main()
