import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

st.title("📈 Risk Visualization")

df = pd.read_csv(
    "data/global_supply_chain_risk_2026.csv"
)

st.markdown("""
Visualisasi faktor-faktor yang berpengaruh terhadap
gangguan pengiriman (Supply Chain Disruption).
""")

# ==================================================
# KPI
# ==================================================

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total Shipment",
    len(df)
)

col2.metric(
    "Total Disruption",
    int(df["Disruption_Occurred"].sum())
)

col3.metric(
    "Disruption Rate",
    f"{df['Disruption_Occurred'].mean()*100:.2f}%"
)

col4.metric(
    "Average Lead Time",
    f"{df['Lead_Time_Days'].mean():.1f} Days"
)

st.divider()

# ==================================================
# WEATHER VS DISRUPTION
# ==================================================

st.subheader("🌦️ Weather Condition vs Disruption")

weather_df = (
    df.groupby("Weather_Condition")
    ["Disruption_Occurred"]
    .mean()
    .reset_index()
)

fig_weather = px.bar(
    weather_df,
    x="Weather_Condition",
    y="Disruption_Occurred",
    color="Weather_Condition",
    text_auto=".2%"
)

fig_weather.update_layout(
    yaxis_title="Disruption Rate"
)

st.plotly_chart(
    fig_weather,
    use_container_width=True
)

# ==================================================
# TRANSPORT MODE
# ==================================================

st.subheader("🚚 Transport Mode Risk")

transport_df = (
    df.groupby("Transport_Mode")
    ["Disruption_Occurred"]
    .mean()
    .reset_index()
)

fig_transport = px.bar(
    transport_df,
    x="Transport_Mode",
    y="Disruption_Occurred",
    color="Transport_Mode",
    text_auto=".2%"
)

fig_transport.update_layout(
    yaxis_title="Disruption Rate"
)

st.plotly_chart(
    fig_transport,
    use_container_width=True
)

# ==================================================
# PRODUCT CATEGORY
# ==================================================

st.subheader("📦 Product Category Risk")

product_df = (
    df.groupby("Product_Category")
    ["Disruption_Occurred"]
    .mean()
    .reset_index()
)

fig_product = px.bar(
    product_df,
    x="Product_Category",
    y="Disruption_Occurred",
    color="Product_Category",
    text_auto=".2%"
)

st.plotly_chart(
    fig_product,
    use_container_width=True
)

# ==================================================
# GEOPOLITICAL RISK
# ==================================================

st.subheader("🌍 Geopolitical Risk Score")

fig_geo = px.histogram(
    df,
    x="Geopolitical_Risk_Score",
    color="Disruption_Occurred",
    nbins=20
)

st.plotly_chart(
    fig_geo,
    use_container_width=True
)

# ==================================================
# FUEL PRICE
# ==================================================

st.subheader("⛽ Fuel Price Index Distribution")

fig_fuel = px.histogram(
    df,
    x="Fuel_Price_Index",
    color="Disruption_Occurred",
    nbins=25
)

st.plotly_chart(
    fig_fuel,
    use_container_width=True
)

# ==================================================
# LEAD TIME
# ==================================================

st.subheader("📅 Lead Time Distribution")

fig_lead = px.box(
    df,
    x="Disruption_Occurred",
    y="Lead_Time_Days",
    color="Disruption_Occurred"
)

st.plotly_chart(
    fig_lead,
    use_container_width=True
)

# ==================================================
# CARRIER RELIABILITY
# ==================================================

st.subheader("🚢 Carrier Reliability")

fig_carrier = px.box(
    df,
    x="Disruption_Occurred",
    y="Carrier_Reliability_Score",
    color="Disruption_Occurred"
)

st.plotly_chart(
    fig_carrier,
    use_container_width=True
)

# ==================================================
# TOP RISK ROUTE
# ==================================================

st.subheader("⚠️ Top Risk Routes")

route_df = (
    df.groupby(
        ["Origin_Port", "Destination_Port"]
    )["Disruption_Occurred"]
    .mean()
    .reset_index()
)

route_df["Route"] = (
    route_df["Origin_Port"]
    + " ➜ "
    + route_df["Destination_Port"]
)

top_route = (
    route_df
    .sort_values(
        "Disruption_Occurred",
        ascending=False
    )
    .head(10)
)

fig_route = px.bar(
    top_route,
    x="Disruption_Occurred",
    y="Route",
    orientation="h",
    text_auto=".2%"
)

st.plotly_chart(
    fig_route,
    use_container_width=True
)

# ==================================================
# INSIGHT
# ==================================================

st.subheader("💡 Business Insights")

st.info(
"""
1. Bad weather tends to increase the risk of shipping disruptions.

2. Certain modes of transportation have higher rates of disruption than others.

3. A high Geopolitical Risk score correlates with an increase in shipping disruptions.

4. Excessively long lead times can increase the potential for delays and disruptions.

5. Carriers with low reliability are more likely to experience disruptions.
"""
)