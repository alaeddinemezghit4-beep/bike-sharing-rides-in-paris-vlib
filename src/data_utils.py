"""
data_utils.py
Fonctions utilitaires pour le chargement et nettoyage des données Vélib'
"""

import pandas as pd
import numpy as np


RAW_COLUMN_MAP = {
    'Departure_Station': 'start_station_id',
    'Departure_Station_Name': 'start_station_name',
    'Departure_Time': 'start_time',
    'Departure_Latitude': 'start_lat',
    'Departure_Longitude': 'start_lon',
    'Arrival_Station': 'end_station_id',
    'Arrival_Station_Name': 'end_station_name',
    'Arrival_Time': 'end_time',
    'Arrival_Latitude': 'end_lat',
    'Arrival_Longitude': 'end_lon',
}


def normalize_raw_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Renomme les colonnes du CSV Kaggle vers le format utilise par le projet."""
    df = df.rename(columns={k: v for k, v in RAW_COLUMN_MAP.items() if k in df.columns})

    if 'Electric' in df.columns and 'bike_type' not in df.columns:
        df['bike_type'] = np.where(df['Electric'], 'EBIKE', 'MECHANICAL')

    return df


def load_raw(path: str) -> pd.DataFrame:
    """Charge le CSV brut Kaggle et parse les dates."""
    df = normalize_raw_columns(pd.read_csv(path))
    for col in ['start_time', 'end_time']:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col])
    print(f"Chargé : {len(df):,} lignes | {df.shape[1]} colonnes")
    return df


def clean(df: pd.DataFrame,
          min_duration_min: float = 1.0,
          max_duration_min: float = 180.0) -> pd.DataFrame:
    """
    Nettoyage complet :
    - Supprime les durées aberrantes
    - Supprime les lignes sans station
    - Supprime les trajets en boucle
    """
    n_init = len(df)

    # Durée en minutes
    if 'duration_min' not in df.columns:
        df['duration_min'] = (
            (df['end_time'] - df['start_time']).dt.total_seconds() / 60
        )

    df = df[df['duration_min'].between(min_duration_min, max_duration_min)]

    # Colonnes stations
    station_cols = [c for c in df.columns if 'station' in c.lower()]
    df = df.dropna(subset=station_cols)

    # Suppression des boucles
    if 'start_station_id' in df.columns and 'end_station_id' in df.columns:
        df = df[df['start_station_id'] != df['end_station_id']]

    df = df.reset_index(drop=True)
    print(f"Après nettoyage : {len(df):,} lignes (supprimé {n_init - len(df):,})")
    return df


def add_time_features(df: pd.DataFrame, time_col: str = 'start_time') -> pd.DataFrame:
    """Ajoute toutes les features temporelles."""
    df = df.copy()
    t = df[time_col]

    df['hour']        = t.dt.hour
    df['day_of_week'] = t.dt.dayofweek
    df['is_weekend']  = df['day_of_week'].isin([5, 6]).astype(int)
    df['date']        = t.dt.date

    # Encodage cyclique
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
    df['dow_sin']  = np.sin(2 * np.pi * df['day_of_week'] / 7)
    df['dow_cos']  = np.cos(2 * np.pi * df['day_of_week'] / 7)

    # Créneau 30 min
    df['slot_30min'] = t.dt.floor('30min')

    return df


def haversine_km(lat1, lon1, lat2, lon2):
    """Distance en km entre deux points GPS (vectorisé NumPy)."""
    R = 6371
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = (np.sin(dlat / 2) ** 2
         + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon / 2) ** 2)
    return R * 2 * np.arcsin(np.sqrt(a))


def compute_station_balance(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calcule le solde entrées/sorties pour chaque station et créneau 30 min.
    Retourne un DataFrame avec : station_id, slot_30min, departures, arrivals, net_flow
    """
    departures = (
        df.groupby(['start_station_id', 'slot_30min'])
        .size()
        .reset_index(name='departures')
        .rename(columns={'start_station_id': 'station_id'})
    )

    arrivals = (
        df.assign(slot_30min=df['end_time'].dt.floor('30min'))
        .groupby(['end_station_id', 'slot_30min'])
        .size()
        .reset_index(name='arrivals')
        .rename(columns={'end_station_id': 'station_id'})
    )

    balance = pd.merge(departures, arrivals, on=['station_id', 'slot_30min'], how='outer').fillna(0)
    balance['net_flow'] = balance['arrivals'] - balance['departures']

    # Solde cumulé sur 2h (fenêtre glissante 4 créneaux)
    balance = balance.sort_values(['station_id', 'slot_30min'])
    balance['cumulative_flow_2h'] = (
        balance.groupby('station_id')['net_flow']
        .transform(lambda x: x.rolling(4, min_periods=1).sum())
    )

    return balance.reset_index(drop=True)
