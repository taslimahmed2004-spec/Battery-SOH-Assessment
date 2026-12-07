
from pathlib import Path
import pandas as pd
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

st.set_page_config(
    page_title="Battery Health Analyzer",
    page_icon="🔋",
    layout="wide"
)

ROOT = Path(__file__).resolve().parent

FEATURES = ["cycles", "voltage_drop", "temperature"]
TARGETS = ["soh", "rul"]

@st.cache_resource
def load_models():
    df = pd.read_csv(ROOT / "data.csv")

    X = df[FEATURES]
    y = df[TARGETS]

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.25,
        random_state=42
    )

    train, test = next(
        splitter.split(X, y, df["battery_id"])
    )

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=150,
            max_depth=8,
            min_samples_leaf=4,
            random_state=42
        )
    }

    results = []

    for name, model in models.items():
        model.fit(X.iloc[train], y.iloc[train])
        predictions = model.predict(X.iloc[test])

        for j, target in enumerate(TARGETS):
            actual = y.iloc[test, j]
            predicted = predictions[:, j]

            results.append([
                name,
                target.upper(),
                mean_absolute_error(actual, predicted),
                mean_squared_error(actual, predicted)**0.5,
                r2_score(actual, predicted)
            ])

    metrics = pd.DataFrame(
        results,
        columns=["Model", "Target", "MAE", "RMSE", "R²"]
    )

    return df, models, metrics, train, test

df, models, metrics, train, test = load_models()

st.title("🔋 Battery State-of-Health Analyzer")

st.markdown(
    "### Battery Health and Remaining Useful Life Prediction"
)

st.caption("AI Methods | Semester Project - Topic 4")

st.info(
    "Educational prototype based on simulated "
    "lithium-ion battery data."
)

c1, c2, c3, c4 = st.columns(4)

c1.metric("Total Records", len(df))
c2.metric("Simulated Batteries", df.battery_id.nunique())
c3.metric("Training Batteries",
          df.iloc[train].battery_id.nunique())
c4.metric("Testing Batteries",
          df.iloc[test].battery_id.nunique())

st.divider()

st.sidebar.header("Battery Input Parameters")

cycles = st.sidebar.slider(
    "Charge Cycles",
    int(df.cycles.min()),
    int(df.cycles.max()),
    300
)

voltage = st.sidebar.slider(
    "Voltage Drop (V)",
    float(df.voltage_drop.min()),
    float(df.voltage_drop.max()),
    0.18,
    step=0.001
)

temperature = st.sidebar.slider(
    "Temperature (°C)",
    float(df.temperature.min()),
    float(df.temperature.max()),
    25.0,
    step=0.5
)

model_name = st.sidebar.selectbox(
    "Select AI Model",
    list(models.keys())
)

tab1, tab2, tab3, tab4 = st.tabs([
    "Battery Prediction",
    "Model Comparison",
    "Data Visualization",
    "About Project"
])

with tab1:

    st.header("Battery Health Prediction")

    if st.button("Analyze Battery", type="primary"):

        inputs = pd.DataFrame(
            [[cycles, voltage, temperature]],
            columns=FEATURES
        )

        prediction = models[model_name].predict(inputs)[0]

        soh = prediction[0]
        rul = prediction[1]

        a, b = st.columns(2)

        a.metric("Predicted SOH", f"{soh:.2f}%")
        b.metric("Remaining Useful Life", f"{rul:.0f} cycles")

        st.progress(float(max(0, min(1, soh / 100))))

        st.write("Selected model:", model_name)

        if soh > 100 or soh < 80 or rul < 0:
            st.warning(
                "Prediction outside the simulated target range."
            )

        training_data = df.iloc[train]

        if any(
            inputs.iloc[0][f] < training_data[f].min()
            or inputs.iloc[0][f] > training_data[f].max()
            for f in FEATURES
        ):
            st.warning("Input outside the training range.")

        st.caption(
            "Remaining life is estimated until the "
            "simulated 80% capacity threshold."
        )

    else:
        st.write(
            "Enter the battery parameters in the sidebar "
            "and click Analyze Battery."
        )

with tab2:

    st.header("Machine Learning Model Comparison")

    st.dataframe(
        metrics.round(3),
        use_container_width=True
    )

    a, b = st.columns(2)

    with a:
        st.subheader("SOH RMSE")
        st.bar_chart(
            metrics[metrics.Target == "SOH"]
            .set_index("Model")["RMSE"]
        )

    with b:
        st.subheader("RUL RMSE")
        st.bar_chart(
            metrics[metrics.Target == "RUL"]
            .set_index("Model")["RMSE"]
        )

    st.write(
        "Linear Regression achieved lower RMSE "
        "for both targets in the semester experiment."
    )

    st.image(
        str(ROOT / "soh.png"),
        caption="Reference vs Predicted SOH"
    )

    st.image(
        str(ROOT / "rul.png"),
        caption="Reference vs Predicted Remaining Life"
    )

with tab3:

    st.header("Dataset and Visualization")

    st.dataframe(df, use_container_width=True)

    battery = st.selectbox(
        "Select Battery ID",
        sorted(df.battery_id.unique())
    )

    selected = df[df.battery_id == battery]

    st.subheader("Battery Degradation")

    st.line_chart(
        selected.set_index("cycles")["soh"]
    )

    a, b = st.columns(2)

    a.image(
        str(ROOT / "distribution.png"),
        caption="SOH Distribution"
    )

    b.image(
        str(ROOT / "correlation.png"),
        caption="Correlation Matrix"
    )

    a.image(
        str(ROOT / "importance.png"),
        caption="Feature Importance"
    )

    b.image(
        str(ROOT / "learning.png"),
        caption="Model Learning Curve"
    )

    st.download_button(
        "Download Dataset",
        df.to_csv(index=False),
        "battery_data.csv",
        "text/csv"
    )

with tab4:

    st.header("About the Project")

    st.write(
        "This project estimates battery State-of-Health "
        "and Remaining Useful Life using charge cycles, "
        "voltage drop and temperature."
    )

    st.subheader("Machine Learning Models")

    st.write("1. Linear Regression")
    st.write("2. Random Forest Regression")

    st.subheader("Group Members")

    st.write("Taslim Ahmed")
    st.write("Md Ridwan Ashraf")
    st.write("Md Rubel Mia")
    st.write("Md Shohel Rana")
    st.write("Md Ajadur Rahman")

    st.subheader("Limitations")

    st.warning(
        "This project uses synthetic battery data. "
        "It has not been validated on real vehicles "
        "and must not be used for safety-critical decisions."
    )

    st.markdown(
        "[GitHub Repository]"
        "(https://github.com/taslimahmed2004-spec/"
        "Battery-SOH-Assessment)"
    )

st.divider()

st.caption(
    "AI Methods | Semester Project 4 | "
    "Battery State-of-Health Assessment"
)
