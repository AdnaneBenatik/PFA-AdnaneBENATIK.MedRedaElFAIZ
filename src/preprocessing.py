
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = BASE_DIR / "data" / "processed" / "A35SNO_monthly.csv"
OUTPUT_PATH = BASE_DIR / "data" / "processed" / "A35SNO_clean.csv"


def preprocess_data():
    """Vérifie et prépare la série mensuelle A35SNO."""

    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Fichier introuvable : {INPUT_PATH}")

    df = pd.read_csv(INPUT_PATH, parse_dates=["date"])

    # Trier les données chronologiquement
    df = df.sort_values("date").reset_index(drop=True)

    # Vérifier les colonnes nécessaires
    required_columns = ["date", "new_orders"]

    if not all(col in df.columns for col in required_columns):
        raise ValueError("Colonnes nécessaires manquantes.")

    # Vérifier les doublons
    duplicates = df["date"].duplicated().sum()

    # Vérifier les valeurs manquantes
    missing_values = df[required_columns].isnull().sum()

    # Vérifier les valeurs numériques
    df["new_orders"] = pd.to_numeric(
        df["new_orders"], errors="coerce"
    )

    # Vérifier les dates mensuelles
    expected_dates = pd.date_range(
        start=df["date"].min(),
        end=df["date"].max(),
        freq="MS"
    )

    missing_dates = expected_dates.difference(df["date"])

    print("========== PRÉTRAITEMENT ==========")
    print("\nNombre de lignes :", len(df))
    print("Dates en double :", duplicates)
    print("\nValeurs manquantes :")
    print(missing_values)
    print("\nMois absents :", len(missing_dates))

    # Contrôle des valeurs négatives
    negative_values = (df["new_orders"] < 0).sum()
    print("\nValeurs négatives :", negative_values)

    # Ne pas remplacer ni supprimer automatiquement les valeurs
    if duplicates > 0:
        raise ValueError("Des dates en double ont été détectées.")

    if df["new_orders"].isnull().any():
        raise ValueError("Des valeurs manquantes ou non numériques existent.")

    if len(missing_dates) > 0:
        raise ValueError("Des mois manquent dans la série.")

    # Sauvegarder les données préparées
    df.to_csv(OUTPUT_PATH, index=False)

    print("\nPrétraitement terminé avec succès.")
    print("Fichier sauvegardé :", OUTPUT_PATH)

    return df


if __name__ == "__main__":
    preprocess_data()
