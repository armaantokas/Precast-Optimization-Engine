import streamlit as st
import pickle
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from utils.simulation import run_simulation
from utils.optimization import optimize
from utils.formwork import *
from utils.strength_model import predict_curing_time, load_model

st.set_page_config(page_title="Precast Intelligence Platform", layout="wide")

st.title("AI-Powered Precast Intelligence Platform")

# Load model
model = load_model()

tab1, tab2, tab3, tab4 = st.tabs(["Strength AI", "Simulation", "Optimization", "Formwork"])

with tab1:
    st.header("Material & Mix Intelligence")

    cement_grade = st.selectbox("Cement Grade", ["OPC 43", "OPC 53", "PPC"])
    cement_content = st.slider("Cement Content (kg/m³)", 300, 500, 400, key="Cement")
    w_c_ratio = st.slider("Water-Cement Ratio", 0.30, 0.60, 0.45, key="ratio")
    water_content = w_c_ratio*cement_content
    admixture = st.slider("Admixture Content (%)", 0.0, 10.0, 3.0, key='admixture')
    batch_variability = st.slider("Batch Plant Variability Index", 0.0, 1.0, 0.2, key='batch')

    st.header("Environmental Monitoring")

    temp = st.slider("Ambient Temperature (°C)", 20, 45, 30, key='temp')
    humidity = st.slider("Humidity Index (%)", 40, 90, 70, key='humid')
    curing = st.selectbox("Curing Method", ["Normal", "Accelerated"])
    seasonal_factor = st.slider("Seasonal Adjustment Factor", 0.8, 1.2, 1.0, key='seasonal')

    st.header("Production & Design Data")

    thickness = st.slider("Section Thickness (mm)", 100, 600, 250,key='thickness')
    surface_area = st.slider("Surface Area (m²)", 1.0, 20.0, 5.0,key='surface')
    mould_type = st.selectbox("Mould Type", ["Steel", "Aluminium", "Timber"])
    boq_qty = st.slider("BoQ Quantity", 10, 200, 50,key='boq')
    daily_target = st.slider("Daily Production Target", 5, 50, 20,key='target')

    target_strength = st.slider("Target Demould Strength (MPa)", 15, 40, 25,key='strength_target')

    from utils.ml_pipeline import feature_engineering

    ages = list(range(10, 120, 5))
    strengths = []

    from utils.ml_pipeline import feature_engineering
    import pandas as pd

    ages = list(range(8, 120, 4))
    strengths = []

    for age in ages:
        features = feature_engineering(
            cement_grade,
            cement_content,
            w_c_ratio,
            admixture,
            batch_variability,
            temp,
            humidity,
            curing,
            seasonal_factor,
            thickness,
            surface_area,
            mould_type,
            age
        )

        predicted_strength = model.predict([features])[0]
        strengths.append(predicted_strength)

    df_curve = pd.DataFrame({
        "Age (hrs)": ages,
        "Predicted Strength (MPa)": strengths
    }).set_index("Age (hrs)")

    st.subheader("AI Predicted Strength Gain Curve")
    st.line_chart(df_curve)

    demould_time = None

    for age, strength in zip(ages, strengths):
        if strength >= target_strength:
            demould_time = age
            break

    if demould_time:
        st.success(f"Optimal Demould Time: {demould_time} hours")
    else:
        st.warning("Target strength not achieved within simulation window.")

with tab2:
    st.header("Cycle Time Simulation")

    elements = st.slider("Elements to Produce", 10, 100, 50,key='number')
    moulds = st.slider("Number of Moulds", 2, 20, 10,key='moulds')
    beds = st.slider("Curing Beds", 1, 10, 5,key='beds')
    target_strength = st.slider("Target Demould Strength (MPa)", 15, 40, 25,)

    curing_time = demould_time if demould_time else 48
    result = run_simulation(boq_qty, moulds, beds, curing_time)

    st.write(f"AI Predicted Curing Time: {curing_time} hrs")

    if beds < moulds:
        st.warning("⚠ Curing Capacity is Bottleneck")
    elif moulds < beds:
        st.warning("⚠ Mould Availability is Bottleneck")
    else:
        st.success("Balanced Production Flow")
    
    result = run_simulation(boq_qty, moulds, beds, curing_time)

    if st.button("Run Scenario Comparison"):

        scenario_A = run_simulation(boq_qty, moulds, beds, curing_time)
        scenario_B = run_simulation(boq_qty, moulds+2, beds+1, curing_time)

        st.write("Scenario A Time:", scenario_A["total_time"])
        st.write("Scenario B Time:", scenario_B["total_time"])

    from utils.forecast import throughput_forecast

    forecast = throughput_forecast(result["total_time"], boq_qty)
    st.metric("Forecast Throughput (elements/day)", round(forecast,2))

    mould_busy_time = elements * 2
    utilization = mould_busy_time / (moulds * result["total_time"])
    st.metric("Mould Utilization %", round(utilization*100,2))

    col1, col2 = st.columns(2)
    col1.metric("Total Time (hrs)", round(result["total_time"], 1))
    col2.metric("Avg Cycle (hrs)", round(result["avg_cycle"], 1))

    # VISUAL 1: Completion over time
    completion_times = [t[2] for t in result["timeline"]]
    st.subheader("Element Completion Timeline")
    st.line_chart(completion_times)

    # VISUAL 2: Simple Gantt-style plot
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4))

    for element_id, start, end in result["timeline"]:
        ax.barh(element_id, end - start, left=start)

    ax.set_xlabel("Time (hrs)")
    ax.set_ylabel("Element ID")
    st.pyplot(fig)

with tab3:
    st.header("Cost vs Time Optimization")
    pop = optimize(boq_qty, curing_time)
    times = [i.fitness.values[0] for i in pop]
    costs = [i.fitness.values[1] for i in pop]

    fig, ax = plt.subplots()
    ax.scatter(costs, times)
    ax.set_xlabel("Cost")
    ax.set_ylabel("Time")
    st.pyplot(fig)

with tab4:
    st.header("Formwork Intelligence Engine")

    df = load_boq()

    col1, col2 = st.columns(2)

    col1.metric("Reuse Efficiency Score", reuse_efficiency(df))
    col2.metric("Setup Reduction %", setup_reduction(df))

    st.metric("Inventory Reduction Estimate %", inventory_reduction(df))

    st.subheader("Mould Usage Heatmap")

    usage = mould_usage_matrix(df)

    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    ax.barh(usage["mould_id"], usage["quantity"])
    ax.set_xlabel("Total Quantity")
    ax.set_ylabel("Mould ID")
    st.pyplot(fig)

    st.subheader("Optimized Kitting Plan")

    kitting = generate_kitting(df)
    st.dataframe(kitting)   