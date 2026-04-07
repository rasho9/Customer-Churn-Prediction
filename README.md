# 📊 Customer Churn Prediction System

An end-to-end Machine Learning solution designed to identify customers at risk of churning. This project includes a complete data pipeline, a trained Random Forest model, and an interactive web dashboard.

## 🚀 Live Demo
> 

## 📝 Project Overview
Customer churn is a major challenge for subscription-based businesses. This project provides a predictive tool to help businesses take proactive retention measures by identifying high-risk segments before they leave.

## 🛠️ Tech Stack
- **Language:** Python 3.10+
- **Machine Learning:** Scikit-Learn (Random Forest, GridSearchCV)
- **Data Analysis:** Pandas, NumPy
- **Web Framework:** Streamlit
- **Serialization:** Pickle

## 📁 Project Structure
- `data/`: Contains the raw `churn_data.csv`.
- `model/`: Stores serialized `model.pkl`, `scaler.pkl`, and `features.pkl`.
- `train.py`: The script for data cleaning, feature engineering, and model training.
- `app.py`: The Streamlit code for the web interface.
- `requirements.txt`: List of dependencies for easy installation.

## 📈 Model Performance
- **Algorithm:** Random Forest Classifier
- **Optimization:** Hyperparameter tuning via GridSearchCV (3-fold CV)
- **Accuracy:** [81%] 

## ⚙️ How to Run Locally
1. Clone the repo: `git clone https://github.com/your-username/Customer-Churn-Prediction.git`
2. Install dependencies: `pip install -r requirements.txt`
3. Launch the app: `streamlit run app.py`
