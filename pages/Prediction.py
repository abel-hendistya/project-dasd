import streamlit as st
import pandas as pd
import joblib
import plotly.graph_objects as go
import shap
import matplotlib.pyplot as plt

# ==========================================
# PAGE CONFIG
# ==========================================

st.set_page_config(
    page_title="Prediction",
    page_icon="🤖",
    layout="wide"
)

st.markdown("""
<div style="
padding:25px;
border-radius:20px;
background:linear-gradient(90deg,#0f172a,#1e3a8a);
text-align:center;
color:white;
margin-bottom:20px;
">
<h1> Supply Chain Disruption Prediction</h1>
<p>
Predict shipment disruptions using Machine Learning and Explainable AI
</p>
</div>
""", unsafe_allow_html=True)


# ==========================================
# LOAD DATA & MODEL
# ==========================================

df = pd.read_csv(
    "data/global_supply_chain_risk_2026.csv"
)

model = joblib.load(
    "model/catboost_model.pkl"
)

explainer = shap.TreeExplainer(model)

# ==========================================
# ROUTE TABLE
# ==========================================

route_df = (
    df.groupby(
        ["Origin_Port", "Destination_Port"]
    )
    .agg({
        "Distance_km": "mean",
        "Lead_Time_Days": "mean",
        "Geopolitical_Risk_Score": "mean"
    })
    .reset_index()
)

# ==========================================
# INPUT SECTION
# ==========================================

with st.container(border=True):

    st.subheader(
        "Shipment Configuration"
    )

    col1, col2 = st.columns(2)

with col1:

    st.subheader("Shipment Information")

    origin = st.text_input(
        "Origin Port",
        placeholder="Contoh: Shanghai"
    )

    product = st.selectbox(
        "Product Category",
        sorted(df["Product_Category"].unique())
    )

    transport = st.selectbox(
        "Transport Mode",
        sorted(df["Transport_Mode"].unique())
    )

    fuel = st.number_input(
        "Fuel Price Index",
        min_value=0.0,
        value=float(
            df["Fuel_Price_Index"].mean()
        )
    )

    carrier = st.slider(
        "Carrier Reliability Score",
        min_value=0.0,
        max_value=1.0,
        value=float(
            round(
                df["Carrier_Reliability_Score"].mean(),
                2
            )
        ),
        step=0.01
    )

with col2:

    st.subheader("Shipping Information")

    destination = st.text_input(
        "Destination Port",
        placeholder="Contoh: Rotterdam"
    )

    weight = st.number_input(
        "Weight (MT)",
        min_value=0.0,
        value=10.0
    )

    weather = st.selectbox(
        "Weather Condition",
        sorted(
            df["Weather_Condition"].unique()
        )
    )

# ==========================================
# NORMALIZE INPUT
# ==========================================

origin_search = origin.strip().title()
destination_search = destination.strip().title()

# ==========================================
# ROUTE ESTIMATION
# ==========================================

route = df[
    (
        df["Origin_Port"].str.title()
        == origin_search
    )
    &
    (
        df["Destination_Port"].str.title()
        == destination_search
    )
    &
    (
        df["Transport_Mode"]
        == transport
    )
    &
    (
        df["Product_Category"]
        == product
    )
]

# Jika kombinasi lengkap tidak ditemukan
if route.empty:

    route = df[
        (
            df["Origin_Port"].str.title()
            == origin_search
        )
        &
        (
            df["Destination_Port"].str.title()
            == destination_search
        )
        &
        (
            df["Transport_Mode"]
            == transport
        )
    ]

# Jika masih tidak ditemukan
if route.empty:

    route = df[
        (
            df["Origin_Port"].str.title()
            == origin_search
        )
        &
        (
            df["Destination_Port"].str.title()
            == destination_search
        )
    ]

# Ambil estimasi
if not route.empty:

    distance = float(
        route["Distance_km"].mean()
    )

    lead_time = float(
        route["Lead_Time_Days"].mean()
    )

    geo = float(
        route[
            "Geopolitical_Risk_Score"
        ].mean()
    )

else:

    distance = float(
        df["Distance_km"].mean()
    )

    lead_time = float(
        df["Lead_Time_Days"].mean()
    )

    geo = float(
        df[
            "Geopolitical_Risk_Score"
        ].mean()
    )


# ==========================================
# PREDICTION
# ==========================================

if st.button(
    "Predict",
    use_container_width=True
):

    if origin.strip() == "":
        st.warning(
            "Masukkan Origin Port."
        )
        st.stop()

    if destination.strip() == "":
        st.warning(
            "Masukkan Destination Port."
        )
        st.stop()

    input_df = pd.DataFrame({
        "Origin_Port": [origin_search],
        "Destination_Port": [destination_search],
        "Transport_Mode": [transport],
        "Product_Category": [product],
        "Distance_km": [distance],
        "Weight_MT": [weight],
        "Fuel_Price_Index": [fuel],
        "Geopolitical_Risk_Score": [geo],
        "Weather_Condition": [weather],
        "Carrier_Reliability_Score": [carrier],
        "Lead_Time_Days": [lead_time]
    })

    prediction = model.predict(
        input_df
    )[0]

    probability = (
        model
        .predict_proba(input_df)[0][1]
    )

    # ==========================================
    # SHOW ROUTE ESTIMATION
    # ==========================================

    st.divider()

    st.subheader("Estimated Route Information")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Estimated Distance",
        f"{distance:,.2f} km"
    )

    c2.metric(
        "Estimated Lead Time",
        f"{lead_time:.1f} Days"
    )

    c3.metric(
        "Estimated Geo Risk",
        f"{geo:.2f}"
    )

    # ==========================================
    # SHAP EXPLANATION
    # ==========================================

    shap_values = explainer.shap_values(
        input_df
    )

    # untuk CatBoost classifier terkadang return list
    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    shap_df = pd.DataFrame({
        "Feature": input_df.columns,
        "SHAP_Value": shap_values[0]
    })

    shap_df["ABS"] = (
        shap_df["SHAP_Value"].abs()
    )

    shap_df = shap_df.sort_values(
        "ABS",
        ascending=False
    )

    st.divider()

    st.subheader(
        "📈 Prediction Result"
    )

    col3, col4 = st.columns(2)

    with col3:

        st.write(
            "Prediction Raw :",
            prediction
        )

        st.write(
            "Probability :",
            f"{probability:.2%}"
        )

        if prediction == 1:

            st.error(
                f"""
⚠️ Disruption Expected

Probability:
{probability:.2%}
"""
            )

        else:

            st.success(
                f"""
✅ No Disruption

Probability:
{probability:.2%}
"""
            )

    with col4:

        fig = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=probability * 100,
                title={
                    "text":
                    "Disruption Probability (%)"
                },
                gauge={
                    "axis": {
                        "range": [0, 100]
                    },
                    "bar": {
                        "color": "darkred"
                    },
                    "steps": [
                        {
                            "range": [0, 30],
                            "color": "#d4edda"
                        },
                        {
                            "range": [30, 70],
                            "color": "#fff3cd"
                        },
                        {
                            "range": [70, 100],
                            "color": "#f8d7da"
                        }
                    ]
                }
            )
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    # ==========================================
    # RECOMMENDATION
    # ==========================================

    st.divider()

    col_rec, col_exp = st.columns(2)

    # ==================================================
    # RECOMMENDATION CARD
    # ==================================================

    with col_rec:

        st.markdown("""
        <div style="
            background-color:#1f2937;
            padding:18px 20px;
            border-radius:15px;
            border:1px solid #374151;
            margin-bottom:20px;
        ">
            <h3 style="
                margin:0;
                padding:0;
                color:white;
            ">
                💡 Recommendation
            </h3>
        </div>
        """, unsafe_allow_html=True)

        if prediction == 1:

            st.error("""
    🚨 High risk of disruption detected.
            """)

            st.info("""
    ✅ Increase safety stock.
            """)

            st.info("""
    ✅ Choose an alternative carrier.
            """)

            st.info("""
    ✅ Monitor weather continuously.
            """)

            st.info("""
    ✅ Review shipping schedule.
            """)

            st.info("""
    ✅ Prepare contingency planning.
            """)

        else:

            st.success("""
    ✅ Shipment can proceed as planned.
            """)

            st.info("""
    ✅ Continue monitoring logistics status.
            """)

            st.info("""
    ✅ Maintain current transportation strategy.
            """)


    # ==================================================
    # PREDICTION EXPLANATION CARD
    # ==================================================
    top_factors = shap_df.head(5)
    with col_exp:

        st.markdown("""
        <div style="
            background-color:#1f2937;
            padding:18px 20px;
            border-radius:15px;
            border:1px solid #374151;
            margin-bottom:20px;
        ">
            <h3 style="
                margin:0;
                padding:0;
                color:white;
            ">
                🧠 Prediction Explanation
            </h3>
        </div>
        """, unsafe_allow_html=True)

        if prediction == 1:

            dominant = (
                top_factors.iloc[0]["Feature"]
            )

            st.error(
                f"""
    The model predicts that shipment disruption is likely to occur.

    Most influential factor:

    🔴 **{dominant}**
    """
            )

        else:

            st.success(
                """
    The model predicts that the shipment can proceed normally.

    No dominant risk factor was detected.
    """
            )

    # ==================================================
    # WHY THIS PREDICTION
    # ==================================================

    st.divider()

    top_factors = shap_df.head(5)

    st.subheader("🔍 Why This Prediction?")

    for _, row in top_factors.iterrows():

        feature = row["Feature"]
        value = row["SHAP_Value"]

        if value > 0:

            st.warning(
                f"🔺 {feature} increases disruption risk "
                f"({value:.3f})"
            )

        else:

            st.success(
                f"🔻 {feature} decreases disruption risk "
                f"({abs(value):.3f})"
            )

    # ==================================================
    # SHAP VISUALIZATION
    # ==================================================

    st.divider()

    st.subheader(
        "📊 SHAP Feature Contribution"
    )

    top_plot = shap_df.head(8)

    fig, ax = plt.subplots(
        figsize=(9,5)
    )

    colors = []

    for x in top_plot["SHAP_Value"]:

        if x > 0:
            colors.append("#ef4444")
        else:
            colors.append("#22c55e")

    ax.barh(
        top_plot["Feature"],
        top_plot["SHAP_Value"],
        color=colors
    )

    ax.axvline(
        x=0,
        color="black",
        linewidth=1
    )

    ax.set_xlabel(
        "Impact on Prediction"
    )

    ax.set_ylabel(
        ""
    )

    ax.set_title(
        "Feature Contribution"
    )

    plt.tight_layout()

    st.pyplot(fig)

    # ==================================================
    # TOP FACTOR CARD
    # ==================================================

    st.subheader("🏆 Most Influential Factors")

    top3 = shap_df.head(3)

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "1️⃣ Top Factor",
            top3.iloc[0]["Feature"],
            f'{top3.iloc[0]["SHAP_Value"]:.3f}'
        )

    with col2:

        st.metric(
            "2️⃣ Second Factor",
            top3.iloc[1]["Feature"],
            f'{top3.iloc[1]["SHAP_Value"]:.3f}'
        )

    with col3:

        st.metric(
            "3️⃣ Third Factor",
            top3.iloc[2]["Feature"],
            f'{top3.iloc[2]["SHAP_Value"]:.3f}'
        )

        # ==========================================
        # SUMMARY
        # ==========================================

        st.divider()

    st.subheader("📋 Shipment Summary")

    summary = pd.DataFrame({
        "Parameter": [
            "Origin Port",
            "Destination Port",
            "Transport Mode",
            "Product Category",
            "Distance (km)",
            "Weight (MT)",
            "Lead Time (Days)",
            "Fuel Price Index",
            "Geo Risk Score",
            "Weather",
            "Carrier Reliability"
        ],
        "Value": [
            origin_search,
            destination_search,
            transport,
            product,
            f"{distance:,.2f}",
            weight,
            f"{lead_time:.1f}",
            fuel,
            f"{geo:.2f}",
            weather,
            carrier
        ]
    })

    st.dataframe(
        summary,
        use_container_width=True,
        hide_index=True
    )