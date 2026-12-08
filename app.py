import streamlit as st
import pandas as pd
from data_loader import load_year

st.set_page_config(
    page_title="WTA Performance Analyzer 1.3",
    page_icon="🎾",
    layout="wide"
)

st.title("🎾 WTA Performance Analyzer 1.3")
st.subheader("Kontrola noveho nacitani databaze")

results = []

for year in range(2021, 2027):
    try:
        with st.spinner(f"Nacitam rok {year}..."):
            df = load_year(year)

        wta = df[df["genre"] == "wta"]

        results.append({
            "Rok": year,
            "Vsechny zapasy": len(df),
            "Zenske zapasy": len(wta),
            "Chybejici skore": wta["score"].isna().sum(),
            "Stav": "OK"
        })

        st.success(f"Rok {year}: {len(df)} zapasu")

    except Exception as e:
        st.error(f"Rok {year}: {e}")

st.subheader("Souhrn databaze")

if results:
    table = pd.DataFrame(results)
    st.dataframe(table, hide_index=True)

    c1, c2 = st.columns(2)

    c1.metric(
        "Vsechny zapasy",
        int(table["Vsechny zapasy"].sum())
    )

    c2.metric(
        "Zenske zapasy",
        int(table["Zenske zapasy"].sum())
    )

if len(results) == 6:
    st.success("Vsech sest rocniku funguje.")
else:
    st.error("Nektere rocniky se nepodarilo nacist.")

st.caption("Zdroj dat: Valuebetennis.com")
