
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from statsmodels.tsa.stattools import adfuller

# ==========================================
# 1. CHEMINS DES FICHIERS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "processed" / "A35SNO_clean.csv"
OUTPUT_DIR = BASE_DIR / "data" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("Chargement des donnees...")

# ==========================================
# 2. CHARGEMENT DES DONNEES
# ==========================================

monthly_data = pd.read_csv(DATA_PATH)

monthly_data["date"] = pd.to_datetime(monthly_data["date"])
monthly_data = monthly_data.sort_values("date").reset_index(drop=True)

print("\n========== ANALYSE DES DONNEES ==========")

print("Nombre d'observations :", len(monthly_data))
print("Premiere date :", monthly_data["date"].min())
print("Derniere date :", monthly_data["date"].max())

# ==========================================
# 3. STATISTIQUES DESCRIPTIVES
# ==========================================

print("\n========== STATISTIQUES DESCRIPTIVES ==========")

print(monthly_data["new_orders"].describe())

print("\nMoyenne :", monthly_data["new_orders"].mean())
print("Minimum :", monthly_data["new_orders"].min())
print("Maximum :", monthly_data["new_orders"].max())

# Ajouter année et mois
monthly_data["year"] = monthly_data["date"].dt.year
monthly_data["month"] = monthly_data["date"].dt.month

# ==========================================
# 4. EVOLUTION MENSUELLE
# ==========================================

plt.figure(figsize=(14, 6))

plt.plot(
    monthly_data["date"],
    monthly_data["new_orders"],
    linewidth=1
)

plt.title("Evolution mensuelle des nouvelles commandes - Secteur 35S")
plt.xlabel("Date")
plt.ylabel("Valeur des nouvelles commandes")
plt.grid(True)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "01_evolution_mensuelle.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nGraphique 1 enregistre.")

# ==========================================
# 5. MOYENNE ANNUELLE
# ==========================================

annual_data = monthly_data.groupby("year")["new_orders"].mean()

print("\n========== MOYENNE ANNUELLE ==========")
print(annual_data)

plt.figure(figsize=(14, 6))

plt.plot(
    annual_data.index,
    annual_data.values,
    marker="o"
)

plt.title("Moyenne annuelle des nouvelles commandes - Secteur 35S")
plt.xlabel("Annee")
plt.ylabel("Moyenne des nouvelles commandes")
plt.grid(True)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "02_moyenne_annuelle.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Graphique 2 enregistre.")

# ==========================================
# 6. SAISONNALITE MENSUELLE
# ==========================================

monthly_seasonality = monthly_data.groupby("month")["new_orders"].mean()

print("\n========== SAISONNALITE MENSUELLE ==========")
print(monthly_seasonality)

plt.figure(figsize=(12, 6))

plt.bar(
    monthly_seasonality.index,
    monthly_seasonality.values
)

plt.title("Saisonnalite mensuelle des nouvelles commandes - Secteur 35S")
plt.xlabel("Mois")
plt.ylabel("Moyenne des nouvelles commandes")
plt.xticks(range(1, 13))
plt.grid(axis="y")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "03_saisonnalite_mensuelle.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Graphique 3 enregistre.")

# ==========================================
# 7. TEST ADF - SERIE ORIGINALE
# ==========================================

print("\n========== TEST ADF : SERIE ORIGINALE ==========")

result = adfuller(monthly_data["new_orders"])

print("Statistique ADF :", result[0])
print("P-value :", result[1])
print("Valeurs critiques :", result[4])

if result[1] < 0.05:
    print("Conclusion : la serie originale est stationnaire.")
else:
    print("Conclusion : la serie originale n'est pas stationnaire.")

# ==========================================
# 8. PREMIERE DIFFERENCIATION
# ==========================================

monthly_data["new_orders_diff"] = monthly_data["new_orders"].diff()

diff_data = monthly_data.dropna(subset=["new_orders_diff"]).copy()

# ==========================================
# 9. TEST ADF - SERIE DIFFERENCIEE
# ==========================================

print("\n========== TEST ADF : APRES DIFFERENCIATION ==========")

result_diff = adfuller(diff_data["new_orders_diff"])

print("Statistique ADF :", result_diff[0])
print("P-value :", result_diff[1])
print("Valeurs critiques :", result_diff[4])

if result_diff[1] < 0.05:
    print("Conclusion : la serie differenciee est stationnaire.")
else:
    print("Conclusion : la serie differenciee reste non stationnaire.")

# ==========================================
# 10. GRAPHIQUE DE LA SERIE DIFFERENCIEE
# ==========================================

plt.figure(figsize=(14, 6))

plt.plot(
    diff_data["date"],
    diff_data["new_orders_diff"],
    linewidth=1
)

plt.axhline(y=0, linestyle="--")

plt.title("Serie differenciee des nouvelles commandes - Secteur 35S")
plt.xlabel("Date")
plt.ylabel("Variation mensuelle")
plt.grid(True)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "04_serie_differenciee.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Graphique 4 enregistre.")

# ==========================================
# 11. FIN
# ==========================================

print("\n========== ANALYSE TERMINEE ==========")
print("Tous les graphiques sont enregistres dans :")
print(OUTPUT_DIR)

print("\nFichiers graphiques crees :")

for file in OUTPUT_DIR.glob("*.png"):
    print("-", file.name)
