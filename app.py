import streamlit as st
import pandas as pd
import numpy as np

from data_loader import load_database

from performance_model import (
    PerformanceModel,
    prepare_matches,
    weekly_summary,
    WEEKS
)

st.set_page_config(
    page_title="WTA Performance Analyzer 1.4",
    page_icon="🎾",
    layout="wide"
)


@st.cache_data
def load_matches():

    raw = load_database(2021, 2025)

    matches, rejected = prepare_matches(raw)

    return len(raw), matches, rejected


st.title("🎾 WTA Performance Analyzer 1.4")

st.caption(
    "Analyza sportovni vykonnosti "
    "a kalendarnich obdobi"
)

try:

    with st.spinner("Nacitam a zpracovavam data..."):

        raw_count, matches, rejected = load_matches()

except Exception as e:

    st.error(f"Chyba databaze: {e}")
    st.stop()


if matches.empty:

    st.error("Zadne platne zapasy.")
    st.stop()


c1, c2, c3, c4 = st.columns(4)

c1.metric("Vsechny zapasy", raw_count)

c2.metric("Platne zapasy", len(matches))

c3.metric("Vyrazene zapasy", sum(rejected.values()))

c4.metric(
    "Pokryti databaze",
    f"{len(matches) / raw_count * 100:.2f} %"
)


with st.expander("Duvody vyrazeni zapasu"):

    rejected_table = pd.DataFrame(
        list(rejected.items()),
        columns=["Duvod", "Zapasy"]
    )

    st.dataframe(
        rejected_table,
        hide_index=True
    )


st.subheader("Dostupnost historickych kurzu")

st.dataframe(
    matches["odds_source"]
    .value_counts()
    .rename("Zapasy")
)


st.sidebar.header("Nastaveni analyzy")

categories = sorted(
    matches["category"].unique()
)

surfaces = sorted(
    matches["surface"].unique()
)

selected_categories = st.sidebar.multiselect(
    "Kategorie turnaju",
    categories,
    default=categories
)

selected_surfaces = st.sidebar.multiselect(
    "Povrchy",
    surfaces,
    default=surfaces
)

selected_sources = st.sidebar.multiselect(
    "Typ kurzu",
    ["opening", "closing"],
    default=["opening", "closing"]
)


filtered = matches[
    matches["category"].isin(selected_categories)
    & matches["surface"].isin(selected_surfaces)
    & matches["odds_source"].isin(selected_sources)
].copy()


train = filtered[
    filtered["year"] <= 2023
].copy()

test = filtered[
    filtered["year"] >= 2024
].copy()


if train.empty or test.empty:

    st.warning("Nedostatek dat.")
    st.stop()


with st.spinner("Vytvarim vykonnostni model..."):

    model = PerformanceModel()

    model.fit(train)

    results = model.predict(test)

    results = results.dropna(
        subset=["expected_share"]
    )


if results.empty:

    st.warning("Nedostatek platnych predikci.")
    st.stop()


st.subheader("Presnost vykonnostniho modelu")

c1, c2, c3 = st.columns(3)

c1.metric(
    "Trenovaci zapasy",
    len(train)
)

c2.metric(
    "Overovaci zapasy",
    len(results)
)

c3.metric(
    "Prumerna absolutni chyba",
    f"{results['performance'].abs().mean():.2f} p. b."
)


st.subheader("Vykonnost podle casti mesice")

summary = weekly_summary(results)

st.dataframe(summary.round(2))

st.bar_chart(
    summary["Odchylka"]
)


st.subheader("Porovnani jednotlivych let")

yearly = results.pivot_table(
    index="year",
    columns="week",
    values="favorite_performance",
    aggfunc="mean"
).reindex(columns=WEEKS)

st.dataframe(yearly.round(2))


st.subheader("Vykonnost podle povrchu")

surface_table = results.pivot_table(
    index="surface",
    columns="week",
    values="favorite_performance",
    aggfunc="mean"
).reindex(columns=WEEKS)

st.dataframe(surface_table.round(2))


st.subheader("Vykonnost podle kategorie turnaje")

category_table = results.pivot_table(
    index="category",
    columns="week",
    values="favorite_performance",
    aggfunc="mean"
).reindex(columns=WEEKS)

st.dataframe(category_table.round(2))


st.subheader("Porovnani typu kurzu")

odds_table = results.groupby(
    "odds_source"
).agg(
    Zapasy=("performance", "count"),
    Absolutni_chyba=(
        "performance",
        lambda x: x.abs().mean()
    ),
    Odchylka_favoritu=(
        "favorite_performance",
        "mean"
    )
)

st.dataframe(odds_table.round(2))


st.download_button(
    "Stahnout statisticke vysledky",
    results.to_csv(index=False).encode("utf-8"),
    "wta_performance_results.csv",
    "text/csv"
)

st.caption("Zdroj dat: Valuebetennis.com")

st.info(
    "Rok 2026 zustava mimo vyvoj modelu. "
    "Vysledky zatim nejsou statisticky potvrzene."
)
