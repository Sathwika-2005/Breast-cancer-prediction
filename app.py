import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
from sklearn.decomposition import PCA

from utils import load_data, load_model
import train_model

MODEL_PATH = "model.pkl"

st.set_page_config(page_title="Breast Cancer Predictor", layout="wide")

# Simple CSS for a more modern look
st.markdown(
    """
    <style>
    .reportview-container .main .block-container{padding-top:1rem}
    .stButton>button{background-color:#4CAF50;color:white}
    .metric{font-weight:600}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def get_data():
    X, y, raw = load_data()
    return X, y, raw


@st.cache_data
def get_or_train_model():
    payload = load_model()
    if payload is None:
        train_model.train_and_save()
        payload = load_model()
    return payload


X, y, raw = get_data()
payload = get_or_train_model()
model = payload["model"]
feature_names = payload["feature_names"]
target_names = payload["target_names"]

# Layout
st.title("Breast Cancer Prediction")
st.write("Predict whether a tumor is benign or malignant using the Wisconsin Breast Cancer dataset.")

with st.sidebar:
    st.header("Patient Input")
    example_idx = st.selectbox("Load example from dataset", options=["None"] + list(range(len(X))), index=0)

    inputs = {}
    if example_idx != "None":
        row = X.iloc[int(example_idx)]
        for feat in feature_names:
            inputs[feat] = st.number_input(feat, value=float(row[feat]))
    else:
        for feat in feature_names:
            col = X[feat]
            inputs[feat] = st.number_input(feat, value=float(col.mean()))

    submit = st.button("Predict")

# Prediction
if submit:
    input_df = pd.DataFrame([list(inputs.values())], columns=feature_names)
    proba = model.predict_proba(input_df)[0]
    pred = model.predict(input_df)[0]

    # Map prediction label
    label = target_names[pred]

    col1, col2 = st.columns([1, 2])
    with col1:
        st.metric("Prediction", label)
        st.write(f"Confidence (Malignant): {proba[0]*100:.2f}%")
        st.write(f"Confidence (Benign): {proba[1]*100:.2f}%")

    with col2:
        # PCA visualization
        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(X.values)
        df_pca = pd.DataFrame(X_pca, columns=["PC1", "PC2"])
        df_pca["target"] = y.values
        fig = px.scatter(df_pca, x="PC1", y="PC2", color=df_pca["target"].map({0: "malignant", 1: "benign"}),
                         title="Dataset PCA (2D)")
        # add input point
        input_pca = pca.transform(input_df.values)
        fig.add_scatter(x=[input_pca[0, 0]], y=[input_pca[0, 1]], mode='markers', marker=dict(size=12, color='black'), name='Input')
        st.plotly_chart(fig, use_container_width=True)

    # Feature importance
    try:
        importances = model.named_steps['clf'].feature_importances_
        fi = pd.DataFrame({"feature": feature_names, "importance": importances}).sort_values("importance", ascending=False).head(15)
        fig2 = px.bar(fi, x="importance", y="feature", orientation='h', title="Top 15 Feature Importances")
        st.plotly_chart(fig2, use_container_width=True)
    except Exception:
        pass

# Show dataset overview and visualizations
st.sidebar.markdown("---")
if st.sidebar.checkbox("Show dataset summary"):
    st.write("### Dataset sample")
    st.dataframe(X.sample(5))
    st.write("### Target distribution")
    fig = px.histogram(y.map({0: 'malignant', 1: 'benign'}), x=y.map({0: 'malignant', 1: 'benign'}), title='Target Distribution')
    st.plotly_chart(fig)

st.write("---")
st.write("### Feature correlations (heatmap)")
corr = X.corr()
fig3 = px.imshow(corr, title='Feature Correlation Heatmap')
st.plotly_chart(fig3, use_container_width=True)

st.write("---")
st.write("### How it works")
st.write(
    "The model is a `RandomForestClassifier` trained on the sklearn Wisconsin Breast Cancer dataset. You can modify `train_model.py` to change model type or hyperparameters. Run `python train_model.py` to retrain and update the saved model file `model.pkl`."
)
