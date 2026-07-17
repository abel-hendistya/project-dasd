import streamlit as st

st.set_page_config(
    page_title="Home",
    page_icon="🏠",
    layout="wide"
)

st.title(
    "Sistem Prediksi Supply Chain Risk & Logistic Global"
)

st.markdown("""
Selamat datang di **Supply Chain Disruption Prediction System**.

Aplikasi ini dikembangkan untuk membantu perusahaan
dalam memprediksi kemungkinan terjadinya gangguan
pengiriman berdasarkan berbagai faktor logistik
dan risiko rantai pasok.
""")

st.info("""
Gunakan menu **Prediction** pada sidebar
untuk melakukan prediksi gangguan pengiriman.
""")