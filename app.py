import streamlit as st 
import pandas as pd 
import numpy as np 
import matplotlib.pyplot as plt 
import seaborn as sns

from sklearn.model_selection import train_test_split 
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC 
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, roc_curve, auc


# -------------------------------
# Load and Preprocess Dataset
# -------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("Autism Screening.csv")
    df.replace("?", np.nan, inplace=True)
    df.dropna(inplace=True)

    # Features
    features = [
        "A1_Score", "A2_Score", "A3_Score", "A4_Score", "A5_Score",
        "A6_Score", "A7_Score", "A8_Score", "A9_Score", "A10_Score"
    ]

    # Encode Class/ASD
    le = LabelEncoder()
    df["Class/ASD"] = le.fit_transform(df["Class/ASD"])

    # Add calculated Result column (rule-based)
    df["Result"] = df[features].sum(axis=1).apply(lambda x: 1 if x >= 7 else 0)

    return df, features

df, features = load_data()


# -------------------------------
# Split Data and Train Model
# -------------------------------
X = df[features]
y = df["Class/ASD"]   # still using the dataset’s ASD label

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

model = SVC(probability=True, kernel="rbf", random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]


# -------------------------------
# Streamlit Dashboard Layout
# -------------------------------
st.set_page_config(page_title="ASD Prediction Dashboard", layout="wide")
st.title("🧠 Autism Spectrum Disorder (ASD) Prediction Dashboard")

menu = st.sidebar.radio(
    "Navigation", ["📊 Overview", "📈 Visualizations", "🤖 Model Evaluation", "🧾 Predict ASD"]
)


# -------------------------------
# Overview
# -------------------------------
if menu == "📊 Overview":
    st.subheader("Dataset Overview ")
    st.dataframe(df.head(609))  

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Records", df.shape[0])
    with col2:
        st.metric("Total Features", df.shape[1])
    with col3:
        st.metric("ASD Cases (Calculated Result)", df["Result"].sum())


# -------------------------------
# Visualizations
# -------------------------------
elif menu == "📈 Visualizations":
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("ASD Class Distribution ")
        fig, ax = plt.subplots(figsize=(5, 5))
        sns.countplot(x="Class/ASD", data=df, ax=ax, palette="viridis")
        st.pyplot(fig)

    with col2:
        st.subheader("Result Distribution")
        fig, ax = plt.subplots(figsize=(5, 5))
        sns.countplot(x="Result", data=df, ax=ax, palette="coolwarm", legend=False)
        st.pyplot(fig)

    st.subheader("Correlation Heatmap (Numeric Features Only)")
    numeric_df = df.select_dtypes(include=["number"])  
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm", cbar=True, ax=ax)
    st.pyplot(fig)


# -------------------------------
# Model Evaluation
# -------------------------------
elif menu == "🤖 Model Evaluation":
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Accuracy")
        st.metric("Accuracy Score", f"{accuracy_score(y_test, y_pred)*100:.2f}%")

        st.subheader("Confusion Matrix")
        cm = confusion_matrix(y_test, y_pred)
        fig, ax = plt.subplots(figsize=(4, 3))
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["No ASD", "ASD"],
            yticklabels=["No ASD", "ASD"], ax=ax
        )
        st.pyplot(fig)

    with col2:
        
        st.subheader("ROC Curve")
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        roc_auc = auc(fpr, tpr)
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.plot(fpr, tpr, color="darkorange", lw=2, label="AUC = %0.2f" % roc_auc)
        ax.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title("Receiver Operating Characteristic")
        ax.legend(loc="lower right")
        st.pyplot(fig)

    st.subheader("Classification Report")
    st.text(classification_report(y_test, y_pred))


# -------------------------------
# Predict ASD (User Input)
# -------------------------------
elif menu == "🧾 Predict ASD":
    st.subheader("ASD Prediction Form")
    st.write("Select values for A1 to A10 (0 = No, 1 = Yes).")

    user_data = {}
    for i in range(1, 11):
        user_data[f"A{i}_Score"] = st.selectbox(f"A{i}", [0, 1])

    if st.button("Predict"):
        input_df = pd.DataFrame([user_data])
        input_scaled = scaler.transform(input_df)

        prediction = model.predict(input_scaled)[0]
        prediction_proba = model.predict_proba(input_scaled)[0][1]

        # Rule-based result
        total_score = sum(user_data.values())
        result_calc = 1 if total_score >= 7 else 0

        st.write("### Prediction Result:")
        if prediction == 1:
            st.error(f"Model Prediction: High likelihood of ASD (Prob: {prediction_proba:.2f})")
        else:
            st.success(f"Model Prediction: Low likelihood of ASD (Prob: {prediction_proba:.2f})")

        st.info(f"Rule-based Result (by score): {'ASD' if result_calc==1 else 'No ASD'} "
                f"(Total Score = {total_score})")
