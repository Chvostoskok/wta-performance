import streamlit as st
import pandas as pd
import numpy as np

st.set_page_config(
    page_title="WTA Performance Analyzer",
    page_icon="🎾",
    layout="wide"
)

@st.cache_data
def load_data():
    frames = []

    for year in range(2021, 2027):
        df = pd.read_csv(
            f"valuebetennis-matchs-{year}.csv",
            sep=";",
            encoding="utf-8-sig",
            low_memory=False
        )

        df["year"] = year
        frames.append(df)

    data = pd.concat(frames, ignore_index=True)

    data = data[data["genre"] == "wta"].copy()
    data["date"] = pd.to_datetime(
        data["date"], errors="coerce"
    )

    data = data.dropna(subset=["date"])
    data = data.drop_duplicates(subset=["match_id"])

    data["day"] = data["date"].dt.day

    data["week"] = np.select(
        [
            data["day"] <= 7,
            data["day"] <= 14,
            data["day"] <= 21
        ],
        [
            "1. tyden",
            "2. tyden",
            "3. tyden"
        ],
        default="4. tyden"
    )

    return data


st.title("🎾 WTA Performance Analyzer 1.0")
st.caption("Statisticka analyza zenskeho tenisu")

try:
    with st.spinner("Nacitam historicka data..."):
        data = load_data()

    train = data[data["year"] < 2026]
    test = data[data["year"] == 2026]

    players = pd.concat([
        data["joueur1_id"],
        data["joueur2_id"]
    ]).nunique()

    c1, c2, c3 = st.columns(3)

    c1.metric("Zapasy 2021-2025", len(train))
    c2.metric("Zapasy 2026", len(test))
    c3.metric("Pocet hracek", players)

    st.subheader("Zapasy podle roku")
    st.bar_chart(data.groupby("year").size())

    st.subheader("Kategorie turnaju")
    st.dataframe(
        data["categorie"].value_counts()
    )

    st.subheader("Zapasy podle tydne v mesici")

    weeks = [
        "1. tyden",
        "2. tyden",
        "3. tyden",
        "4. tyden"
    ]

    st.bar_chart(
        train.groupby("week").size().reindex(weeks)
    )

    st.subheader("Ukazka historickych dat")
    st.dataframe(train.head(100))

    st.caption("Zdroj dat: Valuebetennis.com")

    st.success("Databaze byla uspesne nactena.")

except Exception as e:
    st.error(str(e))
    st.exception(e)
