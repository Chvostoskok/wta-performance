import streamlit as st
import pandas as pd
import numpy as np
import re
from sklearn.isotonic import IsotonicRegression

st.set_page_config(
    page_title="WTA Performance Analyzer 1.1",
    page_icon="🎾",
    layout="wide"
)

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

    data = data.dropna(subset=[
        "date", "score", "joueur1_id",
        "joueur2_id", "vainqueur_id"
    ])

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

    games_a = 0
    games_b = 0
    sets_a = 0
    sets_b = 0

    for a, b in sets:
        a, b = int(a), int(b)

        valid = (
            (max(a, b) == 6 and min(a, b) <= 4)
            or (max(a, b) == 7 and min(a, b) in [5, 6])
        )

        if not valid:
            return None

        games_a += a
        games_b += b

        sets_a += int(a > b)
        sets_b += int(b > a)

        if max(sets_a, sets_b) == 2:
            if sets_a + sets_b != len(sets):
                return None

    if max(sets_a, sets_b) != 2:
        return None

    return games_a, games_b, sets_a, sets_b


@st.cache_data
def prepare_matches(data):
    records = []

    for row in data.itertuples(index=False):
        result = parse_score(row.score)

        if result is None:
            continue

        ga, gb, sa, sb = result

        winner = (
            row.joueur1_id if sa > sb
            else row.joueur2_id
        )

        if winner != row.vainqueur_id:
            continue

        try:
            oa = float(row.cote1_ouverture)
            ob = float(row.cote2_ouverture)
        except (ValueError, TypeError):
            continue

        if not np.isfinite([oa, ob]).all():
            continue

        if oa <= 1 or ob <= 1:
            continue

        p = (1 / oa) / (1 / oa + 1 / ob)

        records.append({
            "date": row.date,
            "year": row.date.year,
            "category": row.categorie,
            "surface": row.surface,
            "probability": p,
            "game_share": ga / (ga + gb)
        })

    return pd.DataFrame(records)


st.title("🎾 WTA Performance Analyzer 1.1")
st.caption("Statisticka analyza kvality vykonu")

with st.spinner("Zpracovavam historicka data..."):
    raw = load_data()
    matches = prepare_matches(raw)

if matches.empty:
    st.error("Zadne platne zapasy.")
    st.stop()

categories = sorted(
    matches["category"].dropna().unique()
)

selected = st.multiselect(
    "Kategorie turnaju",
    categories,
    default=categories
)

matches = matches[
    matches["category"].isin(selected)
].copy()

train = matches[matches["year"] <= 2023].copy()
test = matches[matches["year"] >= 2024].copy()

if train.empty or test.empty:
    st.warning("Nedostatek dat.")
    st.stop()

x = np.concatenate([
    train["probability"],
    1 - train["probability"]
])

y = np.concatenate([
    train["game_share"],
    1 - train["game_share"]
])

model = IsotonicRegression(
    y_min=0,
    y_max=1,
    out_of_bounds="clip"
)

model.fit(x, y)

p = test["probability"].to_numpy()

test["expected"] = (
    model.predict(p)
    + 1 - model.predict(1 - p)
) / 2

test["error"] = (
    test["game_share"] - test["expected"]
)

c1, c2, c3 = st.columns(3)

c1.metric("Platne zapasy", len(matches))
c2.metric("Trenovaci zapasy", len(train))
c3.metric("Overovaci zapasy", len(test))

st.subheader("Vztah kurzu a vyhranych gemu")

grid = np.linspace(0.01, 0.99, 99)

curve = pd.DataFrame({
    "Pravdepodobnost vyhry (%)": grid * 100,
    "Ocekavany podil gemu (%)": (
        model.predict(grid)
        + 1 - model.predict(1 - grid)
    ) / 2 * 100
})

st.line_chart(
    curve.set_index("Pravdepodobnost vyhry (%)")
)

st.subheader("Presnost odhadu")

mae = test["error"].abs().mean() * 100

st.metric(
    "Prumerna absolutni chyba",
    f"{mae:.2f} procentnich bodu"
)

test["week"] = np.select(
    [
        test["date"].dt.day <= 7,
        test["date"].dt.day <= 14,
        test["date"].dt.day <= 21
    ],
    ["1. tyden", "2. tyden", "3. tyden"],
    default="4. tyden"
)

summary = test.groupby("week").agg(
    Zapasy=("game_share", "size"),
    Prumerna_absolutni_chyba=(
        "error", lambda x: x.abs().mean() * 100
    )
)

st.subheader("Souhrn podle casti mesice")
st.dataframe(summary.round(2))

st.caption("Zdroj dat: Valuebetennis.com")
st.info("Rok 2026 zustava mimo vyvoj modelu.")
