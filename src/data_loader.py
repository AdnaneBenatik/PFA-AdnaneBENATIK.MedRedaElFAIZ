
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "raw" / "naicsnop.xlsx"


def load_data():
    """Charge le fichier Excel."""

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Fichier introuvable : {DATA_PATH}")

    df = pd.read_excel(DATA_PATH, sheet_name=0, header=None)

    print("Fichier chargé :", df.shape)

    return df


def extract_35s(df):
    """Extrait la série A35SNO."""

    series = df[df.iloc[:, 0].astype(str).str.strip() == "A35SNO"].copy()

    if series.empty:
        raise ValueError("La série A35SNO est introuvable.")

    # Renommer les colonnes
    series.columns = [
        "code", "year",
        "month_1", "month_2", "month_3", "month_4",
        "month_5", "month_6", "month_7", "month_8",
        "month_9", "month_10", "month_11", "month_12"
    ]

    # Transformer les colonnes mensuelles en lignes
    monthly = series.melt(
        id_vars=["code", "year"],
        var_name="month",
        value_name="new_orders"
    )

    # Convertir les numéros de mois
    monthly["month"] = monthly["month"].str.extract(r"(\d+)").astype(int)

    monthly["year"] = pd.to_numeric(monthly["year"], errors="coerce")
    monthly["new_orders"] = pd.to_numeric(
        monthly["new_orders"], errors="coerce"
    )

    # Créer une date mensuelle
    monthly["date"] = pd.to_datetime(
        dict(
            year=monthly["year"],
            month=monthly["month"],
            day=1
        ),
        errors="coerce"
    )

    monthly = monthly.sort_values("date")
    monthly = monthly.dropna(subset=["date", "new_orders"])

    monthly = monthly[["date", "new_orders"]].reset_index(drop=True)

    print("\nSérie A35SNO extraite avec succès !")
    print("\nPremières observations :")
    print(monthly.head(10))

    print("\nDernières observations :")
    print(monthly.tail(10))

    print("\nNombre d'observations :", len(monthly))

    return monthly


if __name__ == "__main__":
    df = load_data()
    monthly_data = extract_35s(df)

    output_path = BASE_DIR / "data" / "processed" / "A35SNO_monthly.csv"
    monthly_data.to_csv(output_path, index=False)

    print("\nFichier sauvegardé :", output_path)
