import streamlit as st
import pandas as pd
import numpy as np
import re
from sklearn.isotonic import IsotonicRegression

st.set_page_config(
    page_title="WTA Performance Analyzer 1.2",
    page_icon="🎾",
    layout="wide"
)

WEEKS = ["1.–7.", "8.–14.", "15.–21.", "22.–31."]

@st.cache_data
def load_data():
    frames = []

    for year in range(2021, 2026):
        df = pd.read_csv(
            f"valuebetennis-matchs-{year}.csv",
            sep=";",
            encoding="utf-8-sig",
            low_memory=False
        )
        frames.append(df)

    data = pd.concat(frames, ignore_index=True)
    data = data[data["genre"] == "wta"].copy()
    data = data.drop_duplicates("match_id")

    data["date"] = pd.to_datetime(
        data["date"], errors="coerce"
    )

    return data


def parse_score(score):
    score = str(score).strip()

    if not re.fullmatch(
        r"\d+-\d+(?:\(\d+\))?"
        r"(?:\s+\d+-\d+(?:\(\d+\))?){1,2}",
        score
    ):
        return None

    sets = re.findall(r"(\d+)-(\d+)", score)

    ga = gb = sa = sb = 0

    for i, (a, b) in enumerate(sets):
        a, b = int(a), int(b)

        valid = (
            (max(a, b) == 6 and min(a, b) <= 4)
            or
            (max(a, b) == 7 and min(a, b) in [5, 6])
        )

        if not valid:
            return None

        ga += a
        gb += b
        sa += int(a > b)
        sb += int(b > a)

        if max(sa, sb) == 2 and i != len(sets) - 1:
            return None

    if max(sa, sb) != 2:
        return None

    return ga, gb, sa, sb


@st.cache_data
def prepare_matches(data):
    records = []
    rejected = {}

    def reject(reason):
        rejected[reason] = rejected.get(reason, 0) + 1

    for row in data.itertuples(index=False):

        if pd.isna(row.date):
            reject("Chybi datum")
            continue

        result = parse_score(row.score)

        if result is None:
            reject("Nestandardni nebo neuplne skore")
            continue

        ga, gb, sa, sb = result

        winner = (
            row.joueur1_id if sa > sb
            else row.joueur2_id
        )

        if pd.isna(winner) or winner != row.vainqueur_id:
            reject("Nesouhlasi vitez")
            continue

        try:
            oa = float(row.cote1_ouverture)
            ob = float(row.cote2_ouverture)
        except (ValueError, TypeError):
            reject("Chybi kurzy")
            continue

        if not np.isfinite([oa, ob]).all():
            reject("Chybi kurzy")
            continue

        if oa <= 1 or ob <= 1:
            reject("Neplatne kurzy")
            continue

        p = (1 / oa) / (1 / oa + 1 / ob)

        share = ga / (ga + gb)

        # Orientace podle trzniho favorita
        if p < 0.5:
            p = 1 - p
            share = 1 - share

        if p == 0.5:
            reject("Bez jednoznacneho favorita")
            continue

        records.append({
            "date": row.date,
            "year": row.date.year,
            "category": str(row.categorie),
            "surface": str(row.surface),
            "probability": p,
            "game_share": share
        })

    return pd.DataFrame(records), rejected


def fit_model(frame):
    model = IsotonicRegression(
        y_min=0,
        y_max=1,
        out_of_bounds="clip"
    )

    p = frame["probability"].to_numpy()
    g = frame["game_share"].to_numpy()

    model.fit(
        np.concatenate([p, 1-p]),
        np.concatenate([g, 1-g])
    )

    return model


def predict(model, p):
    return (
        model.predict(p)
        + 1 - model.predict(1-p)
    ) / 2


st.title("🎾 WTA Performance Analyzer 1.2")
st.caption("Sportovni vykonnost a presnost trhu")

with st.spinner("Zpracovavam data..."):
    raw = load_data()
    matches, rejected = prepare_matches(raw)

if matches.empty:
    st.error("Zadne platne zapasy.")
    st.stop()

c1, c2, c3 = st.columns(3)

c1.metric("Vsechny zapasy WTA", len(raw))
c2.metric("Platne zapasy", len(matches))
c3.metric("Vyrazene zapasy", sum(rejected.values()))

with st.expander("Duvody vyrazeni zapasu"):
    st.dataframe(
        pd.DataFrame(
            list(rejected.items()),
            columns=["Duvod", "Zapasy"]
        )
    )

categories = sorted(matches["category"].unique())
surfaces = sorted(matches["surface"].unique())

selected_categories = st.multiselect(
    "Kategorie turnaju",
    categories,
    default=categories
)

selected_surfaces = st.multiselect(
    "Povrchy",
    surfaces,
    default=surfaces
)

matches = matches[
    matches["category"].isin(selected_categories)
    & matches["surface"].isin(selected_surfaces)
].copy()

train = matches[matches["year"] <= 2023].copy()
test = matches[matches["year"] >= 2024].copy()

if train.empty or test.empty:
    st.warning("Nedostatek dat.")
    st.stop()

global_model = fit_model(train)

test["expected"] = predict(
    global_model,
    test["probability"].to_numpy()
)

# Samostatne modely povrchu a kategorii
for key, group in train.groupby(["surface", "category"]):

    if len(group) < 500:
        continue

    model = fit_model(group)

    mask = (
        (test["surface"] == key[0])
        & (test["category"] == key[1])
    )

    if mask.any():
        test.loc[mask, "expected"] = predict(
            model,
            test.loc[mask, "probability"].to_numpy()
        )

test["error"] = (
    test["game_share"] - test["expected"]
) * 100

test["week"] = np.select(
    [
        test["date"].dt.day <= 7,
        test["date"].dt.day <= 14,
        test["date"].dt.day <= 21
    ],
    WEEKS[:3],
    default=WEEKS[3]
)

st.subheader("Presnost modelu")

st.metric(
    "Prumerna absolutni chyba",
    f"{test['error'].abs().mean():.2f} p. b."
)

st.subheader("Vykonnost favoritu podle casti mesice")

summary = test.groupby("week").agg(
    Zapasy=("error", "size"),
    Skutecne_gemy=("game_share", "mean"),
    Ocekavane_gemy=("expected", "mean"),
    Odchylka=("error", "mean"),
    Absolutni_chyba=("error", lambda x: x.abs().mean())
).reindex(WEEKS)

summary["Skutecne_gemy"] *= 100
summary["Ocekavane_gemy"] *= 100

st.dataframe(summary.round(2))

st.bar_chart(summary["Odchylka"])

st.subheader("Porovnani jednotlivych let")

yearly = test.pivot_table(
    index="year",
    columns="week",
    values="error",
    aggfunc="mean"
).reindex(columns=WEEKS)

st.dataframe(yearly.round(2))
st.bar_chart(yearly.T)

st.subheader("Vykonnost podle povrchu")

surface_table = test.pivot_table(
    index="surface",
    columns="week",
    values="error",
    aggfunc="mean"
).reindex(columns=WEEKS)

st.dataframe(surface_table.round(2))

st.caption("Zdroj dat: Valuebetennis.com")

st.info(
    "Rok 2026 zustava mimo vyvoj. "
    "Vysledky jsou pruzkumne, nikoliv dukaz "
    "predvidatelne vyhody nad trhem."
)
