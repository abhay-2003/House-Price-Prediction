<div align="center">

# 🏡 California House Price Prediction

### End-to-End Machine Learning Project

[![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python&logoColor=white)](https://python.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4-orange?logo=scikitlearn&logoColor=white)](https://scikit-learn.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35-red?logo=streamlit&logoColor=white)](https://streamlit.io)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0-green)](https://xgboost.readthedocs.io)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**[🚀 Live Demo](#)** &nbsp;|&nbsp; **[📓 Notebook](notebooks/01_EDA.ipynb)**

</div>

---

## 📌 Overview

A **professional end-to-end machine learning project** that predicts California median house prices using the 1990 US Census data. The project covers every stage of the ML workflow — from raw data exploration to a deployed interactive web application.

**Key highlights:**
- 🔬 Full **Exploratory Data Analysis** (EDA) in a Jupyter Notebook
- ⚙️ **Modular Python codebase** following engineering best practices
- 🤖 **6 ML models** trained and compared — best one auto-selected
- 🌐 **Interactive Streamlit web app** with predictions, charts, and a California map
- 🚀 **Deployed** on Streamlit Community Cloud (free, GitHub-integrated)

---

## 📊 Dataset

| Property     | Value                                          |
|-------------|------------------------------------------------|
| Source       | `sklearn.datasets.fetch_california_housing`   |
| Records      | 20,640 California districts                   |
| Features     | 8 numerical (income, age, rooms, location…)  |
| Target       | Median House Value (in $100,000s)             |
| Year         | 1990 US Census                                |

**Features:**

| Feature     | Description                        |
|------------|-------------------------------------|
| MedInc     | Median income in block group        |
| HouseAge   | Median house age                    |
| AveRooms   | Average rooms per household         |
| AveBedrms  | Average bedrooms per household      |
| Population | Block group population              |
| AveOccup   | Average household members           |
| Latitude   | Geographic latitude                 |
| Longitude  | Geographic longitude                |

---

## 🗂️ Project Structure

```
house price prediction/
│
├── .streamlit/
│   └── config.toml          # Dark theme config
│
├── artifacts/
│   └── model_metrics.json   # Saved evaluation results
│
├── models/
│   └── best_model.pkl       # Trained model pipeline
│
├── notebooks/
│   └── 01_EDA.ipynb         # Exploratory Data Analysis
│
├── src/
│   ├── data/
│   │   └── data_loader.py   # Load & split dataset
│   ├── features/
│   │   └── feature_engineering.py  # Preprocessing pipeline
│   ├── models/
│   │   ├── train_model.py   # Train all models
│   │   ├── evaluate_model.py  # Compute metrics
│   │   └── predict_model.py   # Inference function
│   └── utils/
│       ├── config.py        # Paths & constants
│       └── logger.py        # Logging setup
│
├── app.py                   # Streamlit web application
├── train.py                 # CLI training script
├── requirements.txt
├── runtime.txt
├── .gitignore
├── LICENSE
└── README.md
```

---

## ⚙️ Local Setup

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/california-house-price-prediction.git
cd california-house-price-prediction
```

### 2. Create virtual environment
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Train the model
```bash
python train.py
```

### 5. Run the web app
```bash
streamlit run app.py
```

Open **http://localhost:8501** in your browser.

---

## 🤖 Models Compared

| Model               | RMSE   | MAE    | R²     |
|--------------------|--------|--------|--------|
| Linear Regression  | ~0.745 | ~0.534 | ~0.576 |
| Ridge Regression   | ~0.745 | ~0.534 | ~0.576 |
| Decision Tree      | ~0.726 | ~0.466 | ~0.587 |
| Random Forest      | ~0.506 | ~0.327 | ~0.805 |
| Gradient Boosting  | ~0.454 | ~0.312 | ~0.842 |
| **XGBoost** ⭐     | **~0.449** | **~0.308** | **~0.846** |

> ⭐ Best model is automatically selected and saved during training.

---

## 🚀 Deployment

This app is deployed on **Streamlit Community Cloud** — free, no credit card required.

1. Push your project to a **public GitHub repository**
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Click **New App** → connect your GitHub repo
4. Set **Main file path:** `app.py`
5. Click **Deploy** — live URL ready in ~2 minutes ✅

> Every `git push` auto-redeploys the app.

---

## 🛠️ Tech Stack

| Category        | Tools                                  |
|----------------|----------------------------------------|
| Language        | Python 3.11                           |
| ML Framework    | scikit-learn, XGBoost                 |
| Data            | Pandas, NumPy                         |
| Visualization   | Plotly, Seaborn, Matplotlib           |
| Web App         | Streamlit                             |
| Model Saving    | Joblib                                |
| Deployment      | Streamlit Community Cloud             |
| Version Control | Git, GitHub                           |

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).

---

<div align="center">
Made with ❤️ for portfolio & learning purposes
</div>
