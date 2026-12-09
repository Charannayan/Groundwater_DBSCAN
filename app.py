import streamlit as st
import pandas as pd
import numpy as np
import folium
import plotly.express as px

from streamlit_folium import st_folium
from sklearn.cluster import DBSCAN
from sklearn.linear_model import LinearRegression

# ---------------- CONFIGURATION ----------------

st.set_page_config(
    page_title="Groundwater Analysis",
    layout="wide"
)

st.title("Groundwater Recharge and Depletion Zone Analysis")
st.caption("DWLR Data Analysis using Spatial DBSCAN")

# ---------------- SIDEBAR ----------------

st.sidebar.header("DBSCAN Settings")

eps_km = st.sidebar.slider(
    "Neighbourhood Radius (km)",
    0.1, 20.0, 2.0, 0.1
)

min_samples = st.sidebar.slider(
    "Minimum Samples",
    2, 20, 3
)

threshold = st.sidebar.slider(
    "Trend Threshold (m/year)",
    0.0, 10.0, 0.5, 0.1
)

convention = st.sidebar.selectbox(
    "Water Level Measurement",
    [
        "Depth below ground level (mbgl)",
        "Water-level elevation"
    ]
)

# ---------------- UPLOAD DATA ----------------

uploaded_file = st.file_uploader(
    "Upload DWLR Dataset",
    type=["csv"]
)

st.write(
    "Required columns: station_id, latitude, longitude, "
    "date, water_level"
)

# ---------------- FUNCTIONS ----------------

def calculate_trend(group):

    group = group.sort_values("date").copy()

    group["days"] = (
        group["date"] - group["date"].min()
    ).dt.days

    if len(group) < 2 or group["days"].nunique() < 2:

        return pd.Series({
            "trend_m_per_year": np.nan,
            "mean_level": group["water_level"].mean(),
            "records": len(group)
        })

    model = LinearRegression()

    model.fit(
        group[["days"]],
        group["water_level"]
    )

    trend = model.coef_[0] * 365.25

    return pd.Series({
        "trend_m_per_year": trend,
        "mean_level": group["water_level"].mean(),
        "records": len(group)
    })


def classify_zone(trend):

    if pd.isna(trend):
        return "Insufficient Data"

    if convention == "Depth below ground level (mbgl)":

        if trend < -threshold:
            return "Potential Recharge"

        elif trend > threshold:
            return "Potential Depletion"

        else:
            return "Stable"

    else:

        if trend > threshold:
            return "Potential Recharge"

        elif trend < -threshold:
            return "Potential Depletion"

        else:
            return "Stable"


# ---------------- MAIN PROCESS ----------------

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    required_columns = {
        "station_id",
        "latitude",
        "longitude",
        "date",
        "water_level"
    }

    missing_columns = required_columns - set(df.columns)

    if missing_columns:

        st.error(
            "Missing columns: "
            + ", ".join(missing_columns)
        )

        st.stop()

    # DATA CLEANING

    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce"
    )

    for column in [
        "latitude",
        "longitude",
        "water_level"
    ]:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    df = df.dropna(
        subset=[
            "station_id",
            "latitude",
            "longitude",
            "date",
            "water_level"
        ]
    )

    df = df[
        df["latitude"].between(-90, 90)
        & df["longitude"].between(-180, 180)
    ]

    if df.empty:

        st.error("No valid data available.")

        st.stop()

    df = df.sort_values(
        ["station_id", "date"]
    )

    # STATION METADATA

    station_meta = (
        df.groupby("station_id")
        .agg(
            latitude=("latitude", "median"),
            longitude=("longitude", "median")
        )
        .reset_index()
    )

    # GEOLOGY

    if "geology" in df.columns:

        geology_data = (
            df.groupby("station_id")["geology"]
            .first()
            .reset_index()
        )

    else:

        geology_data = pd.DataFrame({
            "station_id": station_meta["station_id"],
            "geology": "Unknown"
        })

    # TREND ANALYSIS

    trend_data = (
        df.groupby("station_id")
        .apply(
            calculate_trend,
            include_groups=False
        )
        .reset_index()
    )

    stations = station_meta.merge(
        trend_data,
        on="station_id"
    )

    stations = stations.merge(
        geology_data,
        on="station_id",
        how="left"
    )

    # CLASSIFICATION

    stations["zone_type"] = (
        stations["trend_m_per_year"]
        .apply(classify_zone)
    )

    # SPATIAL DBSCAN

    coordinates = np.radians(
        stations[
            ["latitude", "longitude"]
        ].values
    )

    dbscan = DBSCAN(
        eps=eps_km / 6371.0088,
        min_samples=min_samples,
        metric="haversine"
    )

    stations["cluster"] = (
        dbscan.fit_predict(coordinates)
    )

    # ---------------- METRICS ----------------

    st.subheader("Analysis Summary")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Monitoring Stations",
        len(stations)
    )

    col2.metric(
        "Clusters",
        stations[
            stations["cluster"] != -1
        ]["cluster"].nunique()
    )

    col3.metric(
        "Recharge Stations",
        (stations["zone_type"] == "Potential Recharge").sum()
    )

    col4.metric(
        "Depletion Stations",
        (stations["zone_type"] == "Potential Depletion").sum()
    )

    # ---------------- DATA TABLE ----------------

    st.subheader("Station Analysis")

    st.dataframe(
        stations,
        use_container_width=True
    )

    # ---------------- MAP ----------------

    st.subheader("Groundwater Zone Map")

    center = [
        stations["latitude"].mean(),
        stations["longitude"].mean()
    ]

    groundwater_map = folium.Map(
        location=center,
        zoom_start=10
    )

    colors = {
        "Potential Recharge": "green",
        "Potential Depletion": "red",
        "Stable": "blue",
        "Insufficient Data": "gray"
    }

    for _, row in stations.iterrows():

        color = colors.get(
            row["zone_type"],
            "gray"
        )

        popup_text = (
            f"Station: {row['station_id']}<br>"
            f"Cluster: {row['cluster']}<br>"
            f"Trend: {row['trend_m_per_year']:.3f} m/year<br>"
            f"Zone: {row['zone_type']}<br>"
            f"Geology: {row['geology']}"
        )

        folium.CircleMarker(
            location=[
                row["latitude"],
                row["longitude"]
            ],
            radius=8,
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.8,
            popup=popup_text
        ).add_to(groundwater_map)

    st_folium(
        groundwater_map,
        width=None,
        height=600
    )

    # ---------------- TREND CHART ----------------

    st.subheader("Groundwater Trend Analysis")

    chart_data = stations.dropna(
        subset=["trend_m_per_year"]
    )

    if not chart_data.empty:

        fig = px.bar(
            chart_data,
            x="station_id",
            y="trend_m_per_year",
            color="zone_type",
            title="Groundwater Trend per Station",
            labels={
                "trend_m_per_year": "Trend (m/year)",
                "station_id": "Station"
            }
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    # ---------------- CLUSTER SUMMARY ----------------

    st.subheader("Cluster Summary")

    cluster_summary = (
        stations[stations["cluster"] != -1]
        .groupby("cluster")
        .agg(
            station_count=("station_id", "count"),
            mean_trend=("trend_m_per_year", "mean"),
            mean_water_level=("mean_level", "mean")
        )
        .reset_index()
    )

    st.dataframe(
        cluster_summary,
        use_container_width=True
    )

    # ---------------- EXPORT ----------------

    st.subheader("Download Results")

    st.download_button(
        "Download Station Results",
        stations.to_csv(index=False).encode("utf-8"),
        file_name="groundwater_results.csv",
        mime="text/csv"
    )

    st.download_button(
        "Download Cluster Summary",
        cluster_summary.to_csv(index=False).encode("utf-8"),
        file_name="cluster_summary.csv",
        mime="text/csv"
    )

else:

    st.info(
        "Upload your DWLR CSV file to begin analysis."
    )