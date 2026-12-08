import pandas as pd
import numpy as np
import re

from sklearn.isotonic import IsotonicRegression


WEEKS = [
    "1.–7.",
    "8.–14.",
    "15.–21.",
    "22.–31."
]


def parse_score(score):

    if pd.isna(score):
        return None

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


def get_odds(row, source):

    try:
        a = float(getattr(row, f"cote1_{source}"))
        b = float(getattr(row, f"cote2_{source}"))

        if not np.isfinite([a, b]).all():
            return None

        if a <= 1 or b <= 1:
            return None

        return a, b

    except (ValueError, TypeError, AttributeError):
        return None


def prepare_matches(data):

    records = []
    rejected = {}

    def reject(reason):
        rejected[reason] = rejected.get(reason, 0) + 1

    for row in data.itertuples(index=False):

        if pd.isna(row.date):
            reject("Chybi datum")
            continue

        if pd.isna(row.score):
            reject("Chybi skore")
            continue

        result = parse_score(row.score)

        if result is None:
            reject("Neuplne nebo nestandardni skore")
            continue

        ga, gb, sa, sb = result

        winner = (
            row.joueur1_id if sa > sb
            else row.joueur2_id
        )

        if pd.isna(winner) or winner != row.vainqueur_id:
            reject("Nesouhlasi vitez")
            continue

        odds = get_odds(row, "ouverture")
        source = "opening"

        if odds is None:
            odds = get_odds(row, "cloture")
            source = "closing"

        if odds is None:
            reject("Chybi platne kurzy")
            continue

        oa, ob = odds

        probability = (
            (1 / oa) / (1 / oa + 1 / ob)
        )

        share = ga / (ga + gb)

        favorite_probability = max(
            probability, 1 - probability
        )

        if probability < 0.5:
            favorite_share = 1 - share
        else:
            favorite_share = share

        if probability == 0.5:
            favorite_share = np.nan

        day = row.date.day

        week = WEEKS[min((day - 1) // 7, 3)]

        records.append({
            "match_id": row.match_id,
            "date": row.date,
            "year": row.date.year,
            "week": week,
            "surface": str(row.surface),
            "category": str(row.categorie),
            "odds_source": source,
            "probability": probability,
            "game_share": share,
            "favorite_probability": favorite_probability,
            "favorite_share": favorite_share,
            "total_games": ga + gb,
            "total_sets": sa + sb
        })

    return pd.DataFrame(records), rejected


class PerformanceModel:

    def __init__(self):
        self.global_models = {}
        self.group_models = {}

    def fit_single(self, data):

        p = data["probability"].to_numpy()
        g = data["game_share"].to_numpy()

        model = IsotonicRegression(
            y_min=0,
            y_max=1,
            out_of_bounds="clip"
        )

        model.fit(
            np.concatenate([p, 1 - p]),
            np.concatenate([g, 1 - g])
        )

        return model

    def fit(self, data):

        self.global_models = {}
        self.group_models = {}

        for source, group in data.groupby("odds_source"):

            if len(group) < 500:
                continue

            self.global_models[source] = (
                self.fit_single(group)
            )

        for key, group in data.groupby([
            "odds_source",
            "surface",
            "category"
        ]):

            if len(group) < 500:
                continue

            self.group_models[key] = (
                self.fit_single(group)
            )

        return self

    def symmetric_predict(self, model, p):

        return (
            model.predict(p)
            + 1
            - model.predict(1 - p)
        ) / 2

    def predict(self, data):

        result = data.copy()
        result["expected_share"] = np.nan

        for source, model in self.global_models.items():

            mask = result["odds_source"] == source

            if mask.any():

                p = result.loc[
                    mask, "probability"
                ].to_numpy()

                result.loc[
                    mask, "expected_share"
                ] = self.symmetric_predict(model, p)

        for key, model in self.group_models.items():

            mask = (
                (result["odds_source"] == key[0])
                & (result["surface"] == key[1])
                & (result["category"] == key[2])
            )

            if mask.any():

                p = result.loc[
                    mask, "probability"
                ].to_numpy()

                result.loc[
                    mask, "expected_share"
                ] = self.symmetric_predict(model, p)

        result["performance"] = (
            result["game_share"]
            - result["expected_share"]
        ) * 100

        result["favorite_expected"] = np.where(
            result["probability"] >= 0.5,
            result["expected_share"],
            1 - result["expected_share"]
        )

        result["favorite_performance"] = (
            result["favorite_share"]
            - result["favorite_expected"]
        ) * 100

        return result


def weekly_summary(data):

    summary = data.groupby("week").agg(
        Zapasy=("favorite_performance", "count"),
        Odchylka=("favorite_performance", "mean"),
        Absolutni_chyba=(
            "performance",
            lambda x: x.abs().mean()
        ),
        Prumerny_pocet_gemu=("total_games", "mean"),
        Prumerny_pocet_setu=("total_sets", "mean")
    )

    return summary.reindex(WEEKS)
