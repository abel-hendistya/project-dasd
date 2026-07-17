import streamlit as st

st.set_page_config(
    page_title="Home",
    page_icon="🏠",
    layout="wide"
)

st.title(
    "🚢 Supply Chain Disruption Prediction System"
)

st.markdown("""
Selamat datang di **Supply Chain Disruption Prediction System**.

Aplikasi ini dikembangkan untuk membantu perusahaan
dalam memprediksi kemungkinan terjadinya gangguan
pengiriman berdasarkan berbagai faktor logistik
dan risiko rantai pasok.
""")

st.divider()

col1, col2 = st.columns(2)

with col1:

    st.subheader("🎯 Tujuan Sistem")

    st.markdown("""
- Memprediksi kemungkinan gangguan pengiriman.
- Memberikan probabilitas terjadinya disruption.
- Menampilkan faktor-faktor yang memengaruhi prediksi.
- Membantu pengambilan keputusan pada rantai pasok.
""")

with col2:

    st.subheader("🧠 Teknologi yang Digunakan")

    st.markdown("""
- Python
- Streamlit
- CatBoost Classifier
- Pandas
- Scikit-Learn
- SHAP Explainable AI
""")

st.divider()

st.subheader("📊 Input yang Digunakan")

st.markdown("""
Model menggunakan beberapa parameter, yaitu:

- Origin Port
- Destination Port
- Product Category
- Transport Mode
- Weight (MT)
- Fuel Price Index
- Weather Condition
- Carrier Reliability Score
- Distance (km)
- Lead Time (Days)
- Geopolitical Risk Score
""")

st.divider()

st.info("""
Gunakan menu **Prediction** pada sidebar
untuk melakukan prediksi gangguan pengiriman.
""")