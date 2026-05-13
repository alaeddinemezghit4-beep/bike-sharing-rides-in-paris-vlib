from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"

FEATURES = [
    "departures",
    "arrivals",
    "net_flow",
    "cumulative_flow_2h",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "is_weekend",
    "hour",
    "day_of_week",
    "dist_centre_km",
    "neighbors_500m",
]

DAY_LABELS = {
    0: "Lundi",
    1: "Mardi",
    2: "Mercredi",
    3: "Jeudi",
    4: "Vendredi",
    5: "Samedi",
    6: "Dimanche",
}


st.set_page_config(
    page_title="Velib Paris | Prediction de penurie",
    layout="wide",
    initial_sidebar_state="expanded",
)


st.markdown(
    """
    <style>
    .main .block-container { padding-top: 1.4rem; max-width: 1280px; }
    h1, h2, h3 { letter-spacing: 0; }
    .project-note {
        border-left: 4px solid #1D9E75;
        padding: 0.8rem 1rem;
        background: #f7fbf9;
        color: #1f2933;
        margin-bottom: 1rem;
    }
    .small-muted { color: #667085; font-size: 0.92rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner="Chargement des donnees Velib...")
def load_data():
    df = pd.read_parquet(DATA_DIR / "velib_features.parquet")
    stations = pd.read_parquet(DATA_DIR / "stations.parquet")
    df["slot_30min"] = pd.to_datetime(df["slot_30min"])
    return df, stations


@st.cache_resource(show_spinner="Chargement du modele XGBoost...")
def load_model():
    model_path = OUTPUT_DIR / "xgboost_velib.pkl"
    if not model_path.exists():
        return None
    return joblib.load(model_path)


@st.cache_data(show_spinner=False)
def daily_hourly_profile(df):
    profile = (
        df.groupby(["day_of_week", "hour"], observed=True)
        .agg(
            departures=("departures", "sum"),
            arrivals=("arrivals", "sum"),
            net_flow=("net_flow", "sum"),
            penury_rate=("target_penury", "mean"),
        )
        .reset_index()
    )
    profile["jour"] = profile["day_of_week"].map(DAY_LABELS)
    return profile


@st.cache_data(show_spinner=False)
def station_summary(df, stations):
    summary = (
        df.groupby("station_id", observed=True)
        .agg(
            departures=("departures", "sum"),
            arrivals=("arrivals", "sum"),
            net_flow=("net_flow", "sum"),
            penury_rate=("target_penury", "mean"),
        )
        .reset_index()
    )
    return summary.merge(stations, on="station_id", how="left")


@st.cache_data(show_spinner=False)
def compute_risk_table(df, stations, hour, day_of_week, threshold, model_available):
    slot = df[(df["hour"] == hour) & (df["day_of_week"] == day_of_week)].copy()
    if slot.empty:
        return pd.DataFrame()

    available_features = [feature for feature in FEATURES if feature in slot.columns]

    if model_available:
        model = load_model()
        X_slot = slot[available_features].fillna(0).astype("float32")
        slot["risk_score"] = model.predict_proba(X_slot)[:, 1]
    else:
        slot["risk_score"] = (slot["net_flow"] <= -3).astype(float)

    risk = (
        slot.groupby("station_id", observed=True)
        .agg(
            risk_score=("risk_score", "mean"),
            max_risk=("risk_score", "max"),
            net_flow=("net_flow", "mean"),
            departures=("departures", "mean"),
            arrivals=("arrivals", "mean"),
            observations=("risk_score", "size"),
        )
        .reset_index()
    )
    risk = risk.merge(stations, on="station_id", how="left").dropna(subset=["lat", "lon"])
    risk["risk_label"] = np.where(risk["risk_score"] >= threshold, "Haut risque", "Risque modere")
    return risk.sort_values("risk_score", ascending=False)


def make_station_scatter(data, color, size=None, title=None, color_scale=None):
    hover_data = {"lat": False, "lon": False}
    if "cluster_name" in data.columns:
        hover_data["cluster_name"] = True
    if "risk_score" in data.columns:
        hover_data["risk_score"] = ":.2f"
    if "net_flow" in data.columns:
        hover_data["net_flow"] = ":.1f"
    if "dist_centre_km" in data.columns:
        hover_data["dist_centre_km"] = ":.1f"
    if "neighbors_500m" in data.columns:
        hover_data["neighbors_500m"] = True

    fig = px.scatter(
        data,
        x="lon",
        y="lat",
        color=color,
        size=size,
        hover_name="station_name",
        hover_data=hover_data,
        color_continuous_scale=color_scale,
        color_discrete_sequence=["#1D9E75", "#534AB7", "#D85A30", "#BA7517", "#667085"],
        title=title,
    )
    fig.update_traces(marker=dict(opacity=0.78, line=dict(width=0)))
    fig.update_layout(
        height=560,
        xaxis_title="Longitude",
        yaxis_title="Latitude",
        plot_bgcolor="#f8fafc",
        paper_bgcolor="#ffffff",
        margin=dict(l=10, r=10, t=55, b=10),
    )
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    return fig


def format_pct(value):
    return f"{value * 100:.1f}%"


def render_kpi_row(df, stations):
    total_trips_balance = int(df["departures"].sum())
    penury_rate = df["target_penury"].mean()
    stations_count = stations["station_id"].nunique()
    period_start = df["slot_30min"].min().strftime("%d/%m/%Y")
    period_end = df["slot_30min"].max().strftime("%d/%m/%Y")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Stations", f"{stations_count:,}".replace(",", " "))
    c2.metric("Creneaux station", f"{len(df):,}".replace(",", " "))
    c3.metric("Taux de penurie", format_pct(penury_rate))
    c4.metric("Periode", f"{period_start} - {period_end}")
    st.caption(f"Volume agrege de departs observe : {total_trips_balance:,}".replace(",", " "))


def render_header():
    st.title("Prediction des penuries Velib a Paris")
    st.markdown(
        """
        <div class="project-note">
        Tableau de bord interactif pour explorer les flux Velib, identifier les stations sous tension
        et simuler un risque de penurie par heure et jour de la semaine.
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_overview(df, stations):
    render_kpi_row(df, stations)
    st.divider()

    profile = daily_hourly_profile(df)
    station_stats = station_summary(df, stations)

    heat = profile.pivot(index="jour", columns="hour", values="penury_rate")
    ordered_days = [DAY_LABELS[i] for i in range(7)]
    heat = heat.reindex(ordered_days)
    fig = px.imshow(
        heat,
        labels=dict(x="Heure", y="Jour", color="Taux penurie"),
        color_continuous_scale=["#E9F7EF", "#F2C94C", "#D64545"],
        aspect="auto",
        title="Risque moyen de penurie par jour et heure",
    )
    fig.update_layout(height=430, margin=dict(l=10, r=10, t=55, b=10))
    st.plotly_chart(fig, width="stretch")

    top = station_stats.nlargest(12, "penury_rate").sort_values("penury_rate")
    fig = px.bar(
        top,
        x="penury_rate",
        y="station_name",
        orientation="h",
        color="penury_rate",
        color_continuous_scale=["#F2C94C", "#D64545"],
        labels={"penury_rate": "Taux penurie", "station_name": "Station"},
        title="Stations les plus exposees",
    )
    fig.update_layout(height=430, showlegend=False, margin=dict(l=10, r=10, t=55, b=10))
    st.plotly_chart(fig, width="stretch")


def render_flow_tab(df):
    profile = daily_hourly_profile(df)
    selected_day = st.selectbox("Jour", list(DAY_LABELS.values()), index=0)
    selected_day_id = {v: k for k, v in DAY_LABELS.items()}[selected_day]
    day_profile = profile[profile["day_of_week"] == selected_day_id]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=day_profile["hour"],
            y=day_profile["departures"],
            mode="lines+markers",
            name="Departs",
            line=dict(color="#534AB7", width=3),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=day_profile["hour"],
            y=day_profile["arrivals"],
            mode="lines+markers",
            name="Arrivees",
            line=dict(color="#1D9E75", width=3),
        )
    )
    fig.update_layout(
        title=f"Flux horaires agreges - {selected_day}",
        xaxis_title="Heure",
        yaxis_title="Volume",
        height=460,
        margin=dict(l=10, r=10, t=55, b=10),
    )
    st.plotly_chart(fig, width="stretch")

    fig_net = px.bar(
        day_profile,
        x="hour",
        y="net_flow",
        color="net_flow",
        color_continuous_scale=["#D64545", "#F7F7F7", "#1D9E75"],
        title="Solde net arrivees - departs",
        labels={"hour": "Heure", "net_flow": "Flux net"},
    )
    fig_net.update_layout(height=360, margin=dict(l=10, r=10, t=55, b=10))
    st.plotly_chart(fig_net, width="stretch")


def render_risk_tab(df, stations, model):
    st.subheader("Simulation du risque de penurie")
    with st.container(border=True):
        col1, col2, col3 = st.columns([1, 1, 1])
        hour = col1.slider("Heure", min_value=0, max_value=23, value=8)
        day_name = col2.selectbox("Jour de la semaine", list(DAY_LABELS.values()), index=0)
        threshold = col3.slider("Seuil haut risque", min_value=0.1, max_value=0.95, value=0.70, step=0.05)
    day_id = {v: k for k, v in DAY_LABELS.items()}[day_name]

    risk = compute_risk_table(df, stations, hour, day_id, threshold, model is not None)
    if risk.empty:
        st.warning("Aucune donnee disponible pour ce creneau.")
        return

    high_risk = int((risk["risk_score"] >= threshold).sum())
    c1, c2, c3 = st.columns(3)
    c1.metric("Stations analysees", f"{len(risk):,}".replace(",", " "))
    c2.metric("Stations haut risque", f"{high_risk:,}".replace(",", " "))
    c3.metric("Risque moyen", format_pct(risk["risk_score"].mean()))
    st.divider()

    fig_map = make_station_scatter(
        risk,
        color="risk_score",
        size="risk_score",
        title=f"Risque de penurie - {day_name} {hour}h",
        color_scale=["#1D9E75", "#F2C94C", "#D64545"],
    )
    fig_map.update_layout(coloraxis=dict(cmin=0, cmax=1))
    st.plotly_chart(fig_map, width="stretch")

    top = risk.head(20).copy()
    top["risk_pct"] = top["risk_score"] * 100
    fig_top = px.bar(
        top.sort_values("risk_score"),
        x="risk_pct",
        y="station_name",
        orientation="h",
        color="risk_pct",
        color_continuous_scale=["#F2C94C", "#D64545"],
        labels={"risk_pct": "Risque (%)", "station_name": "Station"},
        title="Top 20 des stations a surveiller",
    )
    fig_top.update_layout(height=560, margin=dict(l=10, r=10, t=55, b=10), showlegend=False)
    st.plotly_chart(fig_top, width="stretch")

    st.dataframe(
        risk[
            [
                "station_name",
                "cluster_name",
                "risk_score",
                "max_risk",
                "net_flow",
                "departures",
                "arrivals",
                "observations",
            ]
        ].head(100),
        width="stretch",
        hide_index=True,
    )


def render_clusters_tab(stations, df):
    station_stats = station_summary(df, stations)
    cluster_stats = (
        station_stats.groupby("cluster_name", observed=True)
        .agg(
            stations=("station_id", "nunique"),
            penury_rate=("penury_rate", "mean"),
            net_flow=("net_flow", "mean"),
            dist_centre_km=("dist_centre_km", "mean"),
            neighbors_500m=("neighbors_500m", "mean"),
        )
        .reset_index()
        .sort_values("penury_rate", ascending=False)
    )

    fig = make_station_scatter(
        stations.dropna(subset=["lat", "lon"]),
        color="cluster_name",
        title="Typologie des stations",
    )
    st.plotly_chart(fig, width="stretch")

    st.dataframe(cluster_stats, width="stretch", hide_index=True)


def render_model_tab(model):
    st.subheader("Modele et interpretabilite")
    c1, c2, c3 = st.columns(3)
    c1.metric("Baseline AUC", "0.566")
    c2.metric("Random Forest AUC", "0.818")
    c3.metric("XGBoost AUC", "0.824")

    if model is None:
        st.warning("Le fichier outputs/xgboost_velib.pkl est introuvable.")
    else:
        st.success("Modele XGBoost charge depuis outputs/xgboost_velib.pkl")

    img1 = OUTPUT_DIR / "04_shap_importance.png"
    img2 = OUTPUT_DIR / "04_comparaison_modeles.png"
    images = [
        (img1, "Importance des variables"),
        (img2, "Comparaison des modeles"),
    ]
    existing_images = [(path, caption) for path, caption in images if path.exists()]
    if existing_images:
        cols = st.columns(len(existing_images))
        for col, (path, caption) in zip(cols, existing_images):
            col.image(str(path), caption=caption)
    else:
        st.info("Les images d'interpretabilite ne sont pas encore generees.")


def main():
    render_header()
    df, stations = load_data()
    model = load_model()

    with st.sidebar:
        st.header("Projet Velib")
        st.markdown("Prediction des stations en risque de penurie a partir des flux historiques.")
        st.divider()
        st.markdown("**Donnees**")
        st.write(f"Creneaux station : {len(df):,}".replace(",", " "))
        st.write(f"Stations : {stations['station_id'].nunique():,}".replace(",", " "))
        st.write(f"Modele : {'XGBoost charge' if model is not None else 'indisponible'}")
        st.divider()
        st.caption("Astuce : commence par l'onglet Simulation pour voir les stations a risque selon un creneau.")

    tabs = st.tabs(["Vue d'ensemble", "Flux temporels", "Simulation risque", "Clusters", "Modele"])
    with tabs[0]:
        render_overview(df, stations)
    with tabs[1]:
        render_flow_tab(df)
    with tabs[2]:
        render_risk_tab(df, stations, model)
    with tabs[3]:
        render_clusters_tab(stations, df)
    with tabs[4]:
        render_model_tab(model)


if __name__ == "__main__":
    main()
