import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

# -------------------------------------------------
# PAGE CONFIG
# -------------------------------------------------
st.set_page_config(page_title="Customer Churn Analytics", layout="wide")

# -------------------------------------------------
# LIGHT SKY BLUE BACKGROUND
# -------------------------------------------------
st.markdown("""
    <style>
    .stApp {
        background-color: #e6f2ff;
    }
    h1, h2, h3 {
        color: #003366;
    }
    .stButton>button {
        background-color: #007acc;
        color: white;
        font-size: 16px;
        border-radius: 8px;
        padding: 6px 16px;
    }
    </style>
""", unsafe_allow_html=True)

# -------------------------------------------------
# SIDEBAR MENU
# -------------------------------------------------
st.sidebar.title("📌 Navigation Menu")

menu = st.sidebar.radio(
    "Go to Section:",
    [
        "🏠 Dataset Overview",
        "🧹 Data Preprocessing",
        "📊 Data Visualization",
        "🤖 Model Training",
        "🔮 Live Prediction"
    ]
)

# -------------------------------------------------
# LOAD DATA
# -------------------------------------------------
@st.cache_data
def load_data():
    return pd.read_csv("Telco-Customer-Churn.csv")

df = load_data()

# -------------------------------------------------
# DATASET OVERVIEW
# -------------------------------------------------
if menu == "🏠 Dataset Overview":

    st.title("📊 Telco Customer Churn Analysis & Prediction")
    st.subheader("Dataset Overview")

    st.write(df.head())
    st.write("Shape:", df.shape)

# -------------------------------------------------
# DATA PREPROCESSING
# -------------------------------------------------
elif menu == "🧹 Data Preprocessing":

    st.title("🧹 Data Cleaning & Encoding")

    df_clean = df.copy()
    df_clean.drop("customerID", axis=1, inplace=True)
    df_clean["TotalCharges"] = pd.to_numeric(df_clean["TotalCharges"], errors="coerce")
    df_clean.dropna(inplace=True)

    le = LabelEncoder()
    df_clean["Churn"] = le.fit_transform(df_clean["Churn"])

    df_encoded = pd.get_dummies(df_clean, drop_first=True)

    st.success("Data cleaned and encoded successfully ✅")
    st.write(df_encoded.head())

# -------------------------------------------------
# DATA VISUALIZATION
# -------------------------------------------------
elif menu == "📊 Data Visualization":

    st.title("📊 Exploratory Data Analysis")

    df_vis = df.copy()
    df_vis.drop("customerID", axis=1, inplace=True)
    df_vis["TotalCharges"] = pd.to_numeric(df_vis["TotalCharges"], errors="coerce")
    df_vis.dropna(inplace=True)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Churn Distribution")
        fig1, ax1 = plt.subplots()
        sns.countplot(x="Churn", data=df_vis)
        st.pyplot(fig1)

    with col2:
        st.subheader("Monthly Charges Distribution")
        fig2, ax2 = plt.subplots()
        sns.histplot(df_vis["MonthlyCharges"], bins=30, kde=True)
        st.pyplot(fig2)

    # Correlation Heatmap
    st.subheader("Correlation Heatmap")
    df_temp = df_vis.copy()
    le = LabelEncoder()
    df_temp["Churn"] = le.fit_transform(df_temp["Churn"])
    df_encoded = pd.get_dummies(df_temp, drop_first=True)

    fig3, ax3 = plt.subplots(figsize=(10,6))
    sns.heatmap(df_encoded.corr(), cmap="coolwarm")
    st.pyplot(fig3)

# -------------------------------------------------
# MODEL TRAINING
# -------------------------------------------------
elif menu == "🤖 Model Training":

    st.title("🤖 Model Training & Evaluation")

    df_model = df.copy()
    df_model.drop("customerID", axis=1, inplace=True)
    df_model["TotalCharges"] = pd.to_numeric(df_model["TotalCharges"], errors="coerce")
    df_model.dropna(inplace=True)

    le = LabelEncoder()
    df_model["Churn"] = le.fit_transform(df_model["Churn"])
    df_encoded = pd.get_dummies(df_model, drop_first=True)

    X = df_encoded.drop("Churn", axis=1)
    y = df_encoded["Churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model_option = st.selectbox("Choose Model", ["Logistic Regression", "Random Forest"])

    if model_option == "Logistic Regression":
        model = LogisticRegression(max_iter=1000)
    else:
        model = RandomForestClassifier()

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    st.success(f"Model Accuracy: {accuracy:.2f}")

    st.subheader("Confusion Matrix")
    fig4, ax4 = plt.subplots()
    sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt="d", cmap="Blues")
    st.pyplot(fig4)

    # Feature Importance
    if model_option == "Random Forest":
        st.subheader("Feature Importance")

        importances = model.feature_importances_
        feature_df = pd.DataFrame({
            "Feature": X.columns,
            "Importance": importances
        }).sort_values(by="Importance", ascending=False).head(10)

        fig5, ax5 = plt.subplots()
        sns.barplot(x="Importance", y="Feature", data=feature_df)
        st.pyplot(fig5)

# -------------------------------------------------
# LIVE PREDICTION
# -------------------------------------------------
elif menu == "🔮 Live Prediction":

    st.title("🔮 Live Customer Churn Prediction")

    df_pred = df.copy()
    df_pred.drop("customerID", axis=1, inplace=True)
    df_pred["TotalCharges"] = pd.to_numeric(df_pred["TotalCharges"], errors="coerce")
    df_pred.dropna(inplace=True)

    le = LabelEncoder()
    df_pred["Churn"] = le.fit_transform(df_pred["Churn"])
    df_encoded = pd.get_dummies(df_pred, drop_first=True)

    X = df_encoded.drop("Churn", axis=1)
    y = df_encoded["Churn"]

    model = RandomForestClassifier()
    model.fit(X, y)

    tenure = st.slider("Tenure", 0, 72, 12)
    monthly = st.number_input("Monthly Charges", 0.0, 200.0, 70.0)
    total = st.number_input("Total Charges", 0.0, 10000.0, 1000.0)

    if st.button("Predict"):

        input_data = pd.DataFrame(columns=X.columns)
        input_data.loc[0] = 0

        input_data["tenure"] = tenure
        input_data["MonthlyCharges"] = monthly
        input_data["TotalCharges"] = total

        prediction = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0][1]

        if prediction == 1:
            st.error("⚠️ Customer Likely to Churn")
        else:
            st.success("✅ Customer Likely to Stay")

        st.write(f"Churn Probability: {probability:.2f}")
        st.progress(int(probability * 100))