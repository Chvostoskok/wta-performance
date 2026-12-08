import pandas as pd
import time
from pathlib import Path
from io import BytesIO
from urllib.request import urlopen


BASE_URL = (
    "https://raw.githubusercontent.com/"
    "Chvostoskok/wta-performance/main/"
)


def load_year(year):
    filename = f"valuebetennis-matchs-{year}.csv"
    path = Path(__file__).parent / filename

    required = {
        "match_id", "date", "genre",
        "score", "joueur1_id", "joueur2_id",
        "vainqueur_id", "cote1_ouverture",
        "cote2_ouverture"
    }

    def validate(df):
        if df.empty:
            raise ValueError("Prazdny soubor")

        if not required.issubset(df.columns):
            raise ValueError("Chybi povinne sloupce")

        return df

    for attempt in range(3):
        try:
            if path.exists() and path.stat().st_size > 0:
                return validate(pd.read_csv(
                    path,
                    sep=";",
                    encoding="utf-8-sig",
                    low_memory=False
                ))
        except Exception:
            pass

        time.sleep(2)

    try:
        with urlopen(
            BASE_URL + filename,
            timeout=60
        ) as response:
            content = response.read()

        return validate(pd.read_csv(
            BytesIO(content),
            sep=";",
            encoding="utf-8-sig",
            low_memory=False
        ))

    except Exception as e:
        raise RuntimeError(
            f"Nelze nacist rok {year}: {e}"
        ) from e


def load_database(start=2021, end=2025):
    frames = []

    for year in range(start, end + 1):
        df = load_year(year)
        frames.append(df)

    data = pd.concat(frames, ignore_index=True)

    data = data[
        data["genre"] == "wta"
    ].copy()

    data = data.drop_duplicates("match_id")

    data["date"] = pd.to_datetime(
        data["date"],
        errors="coerce",
        utc=True
    )

    return data
