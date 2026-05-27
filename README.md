# Breast Cancer Prediction (Streamlit + scikit-learn)

This project provides a Streamlit web application that predicts whether a breast tumor is benign or malignant using the Wisconsin Breast Cancer Dataset and a Random Forest classifier.

## Files

- `app.py` - The Streamlit application.
- `train_model.py` - Script to train the model and save `model.pkl`.
- `utils.py` - Helper functions to load data and model.
- `requirements.txt` - Python dependencies.

## Setup

1. Create and activate a virtual environment (recommended):

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Train the model (optional: the app will train on first run if `model.pkl` is missing):

```bash
python train_model.py
```

4. Run the Streamlit app:

```bash
streamlit run app.py
```

## Features

- Patient input form for all dataset features
- Predicts `benign` or `malignant` with probability percentages
- PCA visualization with the input point highlighted
- Feature importance chart
- Correlation heatmap and dataset summary

## Notes

- Modify `train_model.py` to change the model or hyperparameters.
- The saved model (`model.pkl`) contains a pipeline with a scaler and trained classifier.
