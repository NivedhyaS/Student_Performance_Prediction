import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# Load dataset
df = pd.read_csv("StudentPerformanceFactors.csv")

# Page Configuration
st.set_page_config(page_title="EduAnalytics", page_icon="📚", layout="wide")

# Sidebar
st.sidebar.title("EduAnalytics")
page = st.sidebar.selectbox(
    "Navigate", 
    ["Home", "Dataset Insights", "EDA", "Models", "Predict"]
)

# ------------------------------ HOME -------------------------------
if page == "Home":
    st.title("📚 EduAnalytics - Student Performance Prediction")
    st.write("Explore dataset, view EDA, compare models, and predict exam scores.")

# -------------------------- DATASET INSIGHTS ------------------------
elif page == "Dataset Insights":
    st.title("Dataset Insights")
    
    st.subheader("First 20 Records")
    st.dataframe(df.head(20))

    st.subheader("Summary Statistics")
    st.write(df.describe())

# ---------------------- EXPLORATORY DATA ANALYSIS -------------------
elif page == "EDA":
    st.title("Exploratory Data Analysis")
    
    # Regression Plot
    st.subheader("Hours Studied vs Exam Score")
    fig, ax = plt.subplots()
    sns.regplot(x="Hours_Studied", y="Exam_Score", data=df, ax=ax)
    st.pyplot(fig)

    # Histogram
    st.subheader("Histogram: Hours Studied")
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(df["Hours_Studied"], kde=True, ax=ax)
    st.pyplot(fig)


    # Boxplot
    st.subheader("Boxplot: Exam Score")
    fig, ax = plt.subplots()
    sns.boxplot(x=df["Exam_Score"], ax=ax)
    st.pyplot(fig)

    # Pie Chart
    st.subheader("Motivation Level Distribution")
    fig, ax = plt.subplots()
    df["Motivation_Level"].value_counts().plot.pie(autopct="%1.1f%%", ax=ax)
    ax.set_ylabel("")
    st.pyplot(fig)


    

# --------------------------- MODEL COMPARISON -----------------------
elif page == "Models":
    st.title("Model Comparison")

    X = df[["Hours_Studied"]]
    y = df["Exam_Score"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42)
    }

    results = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        rmse = np.sqrt(mean_squared_error(y_test, pred))
        r2 = r2_score(y_test, pred)
        results.append([name, rmse, r2])

    results_df = pd.DataFrame(results, columns=["Model", "RMSE", "R² Score"])
    st.dataframe(results_df)

    # Bar graph for R²
    fig, ax = plt.subplots()
    sns.barplot(x="Model", y="R² Score", data=results_df, palette="viridis")
    ax.set_title("Model Comparison (R² Score)")
    st.pyplot(fig)

# --------------------------- PREDICTION PAGE ------------------------
elif page == "Predict":
    st.title("Predict Exam Score")

    hrs = st.number_input("Hours Studied", 0, 12, 5)

    model = LinearRegression()
    model.fit(df[["Hours_Studied"]], df["Exam_Score"])

    if st.button("Predict"):
        score = model.predict([[hrs]])[0]
        st.success(f"Predicted Exam Score: {score:.2f}")
