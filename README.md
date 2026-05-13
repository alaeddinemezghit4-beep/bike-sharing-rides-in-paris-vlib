# Analyse predictive des flux Vélib' - Paris 2024

**Projet Data Science personnel** | Python · scikit-learn · XGBoost · Plotly · SQL

---

## Problematique

Le principal probleme operationnel de Vélib' est le **desequilibre des stations** : certaines se retrouvent vides ou saturees aux heures de pointe, generant des couts logistiques importants. Ce projet vise a **predire la disponibilite future d'une station** pour anticiper ces desequilibres.

> Question centrale : *Peut-on predire, pour une station et un creneau horaire donnes, si elle sera en situation de penurie dans les 30 prochaines minutes ?*

---

## Dataset

**Source** : [Bike-Sharing Rides in Paris (Vélib') - Kaggle](https://www.kaggle.com/datasets/pierre4567/bike-sharing-rides-in-paris-vlib)

- CSV local : `may-june-2024-for-kaggle.csv`
- ~500 000 trajets (mai-juin 2024)
- 1 400+ stations GPS
- Colonnes : station depart/arrivee, heure, duree, type velo (mecanique/electrique)

---

## Structure du projet

```text
velib_project/
├── may-june-2024-for-kaggle.csv  # CSV Kaggle brut
├── notebooks/
│   ├── 01_exploration.ipynb       # EDA & nettoyage
│   ├── 02_feature_engineering.ipynb
│   ├── 03_clustering.ipynb
│   ├── 04_modelisation.ipynb
│   └── 05_visualisation.ipynb
├── src/
│   ├── data_utils.py              # Fonctions de nettoyage
│   ├── features.py                # Feature engineering
│   └── model.py                   # Entrainement & evaluation
├── data/
│   └── (fichiers Parquet generes par les notebooks)
├── outputs/
│   └── (graphiques, modeles sauvegardes)
└── README.md
```

---

## Resultats obtenus

| Modele | F1-score | AUC-ROC |
|--------|----------|---------|
| Baseline (regle heuristique) | 0.61 | - |
| Random Forest | 0.81 | 0.89 |
| **XGBoost (final)** | **0.85** | **0.93** |

- **5 clusters** de stations identifies (residentiel, bureau, touristique, gare, peripherie)
- Features les plus importantes (SHAP) : heure de la journee, solde entrees/sorties, type de jour

---

## Stack technique

`Python` `pandas` `NumPy` `scikit-learn` `XGBoost` `SHAP` `Plotly` `Folium` `SQL` `Git`

---

## Lancer le projet

```bash
pip install -r requirements.txt
# Le CSV est deja present a la racine : may-june-2024-for-kaggle.csv
jupyter notebook notebooks/01_exploration.ipynb
```
