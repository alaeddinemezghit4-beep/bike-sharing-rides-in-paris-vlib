"""
features.py
Feature engineering pour la prédiction de pénurie des stations Vélib'
"""

import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


PENURY_THRESHOLD = -5   # Seuil de solde net pour déclarer une pénurie


def build_target(balance: pd.DataFrame, threshold: int = PENURY_THRESHOLD) -> pd.DataFrame:
    """
    Construit la variable cible :
    target_penury = 1 si le flux net du prochain créneau <= threshold
    """
    balance = balance.sort_values(['station_id', 'slot_30min']).copy()
    balance['next_flow'] = balance.groupby('station_id')['net_flow'].shift(-1)
    balance['target_penury'] = (balance['next_flow'] <= threshold).astype(int)
    balance = balance.dropna(subset=['next_flow'])
    print(f"Taux de pénurie : {balance['target_penury'].mean()*100:.1f}%")
    return balance


def add_spatial_features(stations: pd.DataFrame,
                          center_lat: float = 48.8530,
                          center_lon: float = 2.3499,
                          radius_km: float = 0.5) -> pd.DataFrame:
    """
    Ajoute :
    - dist_centre_km : distance à Notre-Dame de Paris
    - neighbors_500m : nombre de stations voisines dans un rayon donné
    """
    stations = stations.copy()

    # Distance au centre
    def haversine(lat1, lon1, lat2, lon2):
        R = 6371
        dlat = np.radians(lat2 - lat1)
        dlon = np.radians(lon2 - lon1)
        a = np.sin(dlat/2)**2 + np.cos(np.radians(lat1))*np.cos(np.radians(lat2))*np.sin(dlon/2)**2
        return R * 2 * np.arcsin(np.sqrt(a))

    stations['dist_centre_km'] = haversine(
        stations['lat'], stations['lon'], center_lat, center_lon
    )

    # Densité de voisinage
    def count_neighbors(row):
        dists = haversine(row['lat'], row['lon'], stations['lat'], stations['lon'])
        return (dists < radius_km).sum() - 1

    stations['neighbors_500m'] = stations.apply(count_neighbors, axis=1)
    return stations


def build_hourly_profiles(balance: pd.DataFrame) -> pd.DataFrame:
    """
    Construit la matrice de profil horaire pour le clustering :
    Chaque station = vecteur de 24 dimensions (taux de départ normalisé par heure)
    """
    profile = (
        balance.groupby(['station_id', 'hour'])['departures']
        .mean()
        .unstack(fill_value=0)
    )
    # Normalisation par ligne
    row_sums = profile.sum(axis=1).replace(0, 1)
    return profile.div(row_sums, axis=0)


def cluster_stations(profile: pd.DataFrame, k: int = 5, random_state: int = 42):
    """
    K-Means sur les profils horaires.
    Retourne le DataFrame avec la colonne 'cluster'.
    """
    scaler = StandardScaler()
    X = scaler.fit_transform(profile)
    km = KMeans(n_clusters=k, random_state=random_state, n_init=10)
    labels = km.fit_predict(X)
    profile = profile.copy()
    profile['cluster'] = labels
    print("Taille des clusters :")
    print(pd.Series(labels).value_counts().sort_index().to_string())
    return profile, km, scaler


def merge_all_features(balance: pd.DataFrame, stations: pd.DataFrame) -> pd.DataFrame:
    """
    Fusionne le solde avec les features spatiales des stations.
    Ajoute aussi les features temporelles.
    """
    df = balance.merge(
        stations[['station_id', 'lat', 'lon', 'dist_centre_km', 'neighbors_500m']],
        on='station_id', how='left'
    )

    df['hour']        = df['slot_30min'].dt.hour
    df['day_of_week'] = df['slot_30min'].dt.dayofweek
    df['is_weekend']  = df['day_of_week'].isin([5, 6]).astype(int)
    df['hour_sin']    = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos']    = np.cos(2 * np.pi * df['hour'] / 24)
    df['dow_sin']     = np.sin(2 * np.pi * df['day_of_week'] / 7)
    df['dow_cos']     = np.cos(2 * np.pi * df['day_of_week'] / 7)

    return df
