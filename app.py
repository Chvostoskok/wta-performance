import streamlit as st
import pandas as pd
import os

st.set_page_config(
    page_title="WTA Performance Analyzer",
    page_icon="🎾",
    layout="wide"
)

st.title("🎾 WTA Performance Analyzer")
st.subheader("Diagnostika databaze")

for year in range(2021, 2027):
    filename = f"valuebetennis-matchs-{year}.csv"

    st.write(f"### Rok {year}")

    if not os.path.exists(filename):
        st.error(f"Soubor neexistuje: {filename}")
        continue

    size = os.path.getsize(filename)

    st.write(f"Velikost: {size / 1024 / 1024:.2f} MB")

    try:
        df = pd.read_csv(
            filename,
            sep=";",
            encoding="utf-8-sig",
            low_memory=False
        )

        st.success(f"OK - {len(df)} zapasu")
        st.write("Pocet sloupcu:", len(df.columns))

    except Exception as e:
        st.error(f"Chyba: {e}")
