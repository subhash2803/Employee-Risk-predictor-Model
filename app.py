import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import pickle
import numpy as np
import os
from sklearn.ensemble import RandomForestClassifier
from fpdf import FPDF
from io import BytesIO

# --- Page Config ---
st.set_page_config(page_title="Employee Risk Predictor", layout="wide")

# --- Sidebar Navigation ---
st.sidebar.title("Reso InfoTech")
page = st.sidebar.radio("Go to:", ["🏠 Overview", "👨‍💼 Employee Analysis", "📊 Risk Summary"])

st.title("🏢 Reso Employee's Performance and Risk Prediction")

# --- Load or Create ML Model ---
@st.cache_data
def load_model():
    model_path = "employee_model.pkl"
    if os.path.exists(model_path):
        with open(model_path, "rb") as f:
            return pickle.load(f)
    else:
        st.warning("⚠️ Model not found! Creating a new model...")
        dummy_data = pd.DataFrame({
            "Task_Completion": np.random.randint(50, 100, 50),
            "Attendance": np.random.randint(50, 100, 50),
            "Punctuality": np.random.randint(50, 100, 50),
            "Teamwork": np.random.randint(1, 10, 50),
            "Previous_Rating": np.random.randint(1, 10, 50),
            "Skill_Upgrade": np.random.randint(40, 100, 50),
            "Risk_Label": np.random.randint(0, 3, 50)
        })
        features = ["Task_Completion", "Attendance", "Punctuality", "Teamwork", "Previous_Rating", "Skill_Upgrade"]
        X = dummy_data[features]
        y = dummy_data["Risk_Label"]
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X, y)
        with open(model_path, "wb") as f:
            pickle.dump(model, f)
        st.success("✅ Model created and saved as employee_model.pkl")
        return model

trained_model = load_model()

# --- File Upload ---
uploaded_file = st.sidebar.file_uploader("📂 Upload Employee Data", type=["csv", "xlsx"])

if uploaded_file:
    # Load data
    if uploaded_file.name.endswith('.csv'):
        df = pd.read_csv(uploaded_file)
    else:
        df = pd.read_excel(uploaded_file)
    df.columns = df.columns.str.strip()

    # Add Department if not present
    if "Department" not in df.columns:
        df["Department"] = "General"

    # --- Rule-based Risk Logic ---
    def label_risk(row):
        risk = sum([
            row["Attendance"] < 70,
            row["Task_Completion"] < 65,
            row["Previous_Rating"] < 6,
            row["Teamwork"] < 5,
            row["Skill_Upgrade"] < 50,
            row["Punctuality"] < 70
        ])
        if risk >= 3:
            risk_level = "High"
        elif risk == 2:
            risk_level = "Medium"
        else:
            risk_level = "Low"
        if row["Previous_Rating"] >= 8 and risk_level == "High":
            return "Medium"
        return risk_level

    df["Prediction_Label"] = df.apply(label_risk, axis=1)

    # --- ML Model Predictions ---
    features = ["Task_Completion", "Attendance", "Punctuality", "Teamwork", "Previous_Rating", "Skill_Upgrade"]
    X = df[features]
    y_pred = trained_model.predict(X)
    df["Model_Prediction"] = pd.Series(y_pred).map({0: "Low", 1: "Medium", 2: "High"})

    # --- CSV Download ---
    st.sidebar.download_button(
        "📥 Download Full Risk Report CSV",
        data=df.to_csv(index=False),
        file_name="employee_risk_report.csv",
        mime="text/csv"
    )

    # --- PDF Export Function ---
    def generate_pdf_bytes(employee):
        pdf = FPDF()
        pdf.add_page()
        pdf.set_font("Arial", "B", 16)
        pdf.cell(0, 10, f"Employee Risk Report - {employee['Name']}", ln=True)
        pdf.set_font("Arial", "", 12)
        pdf.ln(5)

        for col in ["Employee_ID", "Department", "Task_Completion", "Attendance",
                    "Punctuality", "Teamwork", "Previous_Rating", "Skill_Upgrade",
                    "Prediction_Label", "Model_Prediction"]:
            pdf.cell(0, 8, f"{col}: {employee[col]}", ln=True)
        pdf.ln(5)

        # --- Bar Chart ---
        emp_scores = pd.DataFrame({
            "Metric": features,
            "Score": [employee[c] for c in features]
        })
        fig_bar = px.bar(
            emp_scores,
            x="Metric",
            y="Score",
            color="Score",
            color_continuous_scale=px.colors.sequential.Teal,
            range_y=[0, 100],
            text="Score"
        )
        bar_bytes = pio.to_image(fig_bar, format='png', width=600, height=400, scale=2)
        pdf.image(name=BytesIO(bar_bytes), x=15, w=180, type='PNG')
        pdf.ln(5)

        # --- Radar Chart ---
        fig_radar = go.Figure(data=go.Scatterpolar(
            r=[employee[c] for c in features],
            theta=features,
            fill='toself',
            marker=dict(color="#1d3557")
        ))
        fig_radar.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
            showlegend=False
        )
        radar_bytes = pio.to_image(fig_radar, format='png', width=600, height=400, scale=2)
        pdf.image(name=BytesIO(radar_bytes), x=15, w=180, type='PNG')
        pdf.ln(5)

        # --- Return as BytesIO ---
        pdf_bytes = pdf.output(dest='S')  # already bytes
        return BytesIO(pdf_bytes)

    # --- Overview Page ---
    if page == "🏠 Overview":
        st.subheader("📊 Overall Risk Distribution")
        col1, col2, col3 = st.columns(3)
        col1.metric("✅ Low Risk", (df["Model_Prediction"] == "Low").sum())
        col2.metric("⚠️ Medium Risk", (df["Model_Prediction"] == "Medium").sum())
        col3.metric("❗ High Risk", (df["Model_Prediction"] == "High").sum())

        risk_counts = df["Model_Prediction"].value_counts().reset_index()
        risk_counts.columns = ["Risk", "Count"]
        fig_pie = px.pie(
            risk_counts,
            names="Risk",
            values="Count",
            color="Risk",
            color_discrete_map={"High": "#e63946", "Medium": "#ffb703", "Low": "#2a9d8f"},
            hole=0.3,
            title="Employee Risk Levels (Model Prediction)"
        )
        st.plotly_chart(fig_pie, use_container_width=True)

        st.subheader("📋 Employee Data with Predictions")
        st.dataframe(df[["Employee_ID", "Name", "Department", "Task_Completion", "Attendance",
                         "Punctuality", "Teamwork", "Previous_Rating", "Skill_Upgrade",
                         "Prediction_Label", "Model_Prediction"]], use_container_width=True)

    # --- Employee Analysis Page ---
    elif page == "👨‍💼 Employee Analysis":
        st.subheader("🔎 Individual Employee Report")
        selected_id = st.selectbox("Select Employee ID", df["Employee_ID"].tolist())
        employee = df[df["Employee_ID"] == selected_id].iloc[0]

        col1, col2 = st.columns(2)
        with col1:
            st.markdown(f"### 👨‍💼 {employee['Name']} (ID: {employee['Employee_ID']})")
            st.markdown(f"**Department:** {employee['Department']}")
            st.markdown(f"**Rule-based Risk:** {employee['Prediction_Label']}")
            st.markdown(f"**🧠 Model Prediction:** {employee['Model_Prediction']}")
            st.markdown("#### 💡 Suggestions:")
            if employee["Attendance"] < 80: st.markdown("- Improve attendance above 80%")
            if employee["Task_Completion"] < 70: st.markdown("- Increase task completion rate")
            if employee["Teamwork"] < 6: st.markdown("- Work on teamwork & collaboration")
            if employee["Skill_Upgrade"] < 60: st.markdown("- Take more training / certifications")

            # PDF Download button
            pdf_bytes = generate_pdf_bytes(employee)
            st.download_button(
                label="📄 Download PDF Report",
                data=pdf_bytes,
                file_name=f"{employee['Employee_ID']}_Risk_Report.pdf",
                mime="application/pdf"
            )

            # --- Individual Bar Chart ---
            emp_scores = pd.DataFrame({
                "Metric": features,
                "Score": [employee[c] for c in features]
            })
            fig_emp_bar = px.bar(
                emp_scores,
                x="Metric",
                y="Score",
                color="Score",
                color_continuous_scale=px.colors.sequential.Teal,
                range_y=[0, 100],
                text="Score",
                title=f"{employee['Name']}'s Performance Metrics"
            )
            st.plotly_chart(fig_emp_bar, use_container_width=True)

        with col2:
            categories = features
            values = [employee[c] for c in categories]
            fig_radar = go.Figure(data=go.Scatterpolar(
                r=values,
                theta=categories,
                fill='toself',
                marker=dict(color="#1d3557")
            ))
            fig_radar.update_layout(
                polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
                showlegend=False,
                title="Performance Radar Chart"
            )
            st.plotly_chart(fig_radar, use_container_width=True)

    # --- Risk Summary Page ---
    elif page == "📊 Risk Summary":
        st.subheader("📊 Comparative Analysis")
        fig_bar = px.histogram(
            df, x="Model_Prediction", color="Model_Prediction",
            color_discrete_map={"High": "#e63946", "Medium": "#ffb703", "Low": "#2a9d8f"},
            text_auto=True
        )
        fig_bar.update_layout(title="Employee Count by Risk Level (Model Prediction)")
        st.plotly_chart(fig_bar, use_container_width=True)

        st.subheader("📈 Average Scores by Risk Level")
        avg_metrics = df.groupby("Model_Prediction")[features].mean().reset_index()
        fig_avg = px.bar(
            avg_metrics,
            x="Model_Prediction",
            y=features,
            barmode="group",
            color_discrete_sequence=px.colors.sequential.Blues
        )
        st.plotly_chart(fig_avg, use_container_width=True)
