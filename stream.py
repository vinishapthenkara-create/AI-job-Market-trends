import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="Job Market Trends Prediction", layout="wide")

st.title("📊 Job Market Trends Prediction")
st.write("Memory-optimized ML model training")

# ---------------------------
# Upload dataset
# ---------------------------
uploaded_file = st.file_uploader("Upload CSV dataset", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.subheader("Dataset Preview")
    st.dataframe(df.head())

    # ---------------------------
    # Select target
    # ---------------------------
    target_col = st.selectbox("Select target column", df.columns)

    if target_col:
        X = df.drop(columns=[target_col])
        y = df[target_col]

        # ---------------------------
        # Train-test split
        # ---------------------------
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        # ---------------------------
        # Scaling + memory optimization
        # ---------------------------
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train).astype("float32")
        X_test = scaler.transform(X_test).astype("float32")

        st.write("### Training Configuration")
        n_estimators = st.slider("Number of Trees", 10, 100, 50)
        max_depth = st.slider("Max Depth", 5, 20, 10)

        if st.button("Train Model"):
            with st.spinner("Training model..."):

                # ---------------------------
                # MEMORY SAFE MODEL
                # ---------------------------
                model = RandomForestClassifier(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    min_samples_split=10,
                    min_samples_leaf=5,
                    n_jobs=1,              # 🚨 CRITICAL FIX
                    random_state=42
                )

                model.fit(X_train, y_train)

                y_pred = model.predict(X_test)
                acc = accuracy_score(y_test, y_pred)

            st.success("Model trained successfully!")
            st.metric("Accuracy", f"{acc:.2f}")

            # ---------------------------
            # Memory info
            # ---------------------------
            st.write("### Memory Usage")
            st.write(f"X_train size: {X_train.nbytes / 1024**2:.2f} MB")
            st.write(f"X_test size: {X_test.nbytes / 1024**2:.2f} MB")
