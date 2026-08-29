# EduPredict AI

**AI-Powered Student Performance Predictor & Personalized Recommendation System**

---

## Project Overview

EduPredict AI is a full-stack Python web application that predicts a student's expected final academic score based on behavioral and academic inputs. The system also classifies performance levels, assesses academic risk, identifies negative performance factors, and delivers personalized recommendations through an interactive Streamlit dashboard.

This project is designed as an MVP/portfolio application demonstrating end-to-end machine learning workflow: data generation, model training, evaluation, deployment, and user-facing inference.

---

## Problem Statement

Educational institutions and students often lack early insight into how current academic habits and performance indicators may influence final outcomes. Manual assessment is time-consuming and may miss patterns across multiple behavioral and academic factors.

EduPredict AI addresses this by providing a data-driven estimate of expected final performance along with actionable, personalized recommendations.

---

## Objectives

1. Predict a student's expected final score using machine learning.
2. Classify performance into meaningful academic categories.
3. Assess academic risk levels based on predicted performance.
4. Identify factors that may negatively affect outcomes.
5. Provide personalized, rule-based academic recommendations.
6. Present results through a clean, beginner-friendly web dashboard.

---

## Features

- **Score Prediction** – ML-based final score estimation (0–100 scale)
- **Performance Classification** – Excellent, Good, Average, Below Average, Poor
- **Risk Assessment** – Low, Moderate, High, Very High academic risk levels
- **Risk Factor Identification** – Highlights weak academic/behavioral indicators
- **Personalized Recommendations** – Context-aware study and behavior suggestions
- **Interactive Dashboard** – Streamlit UI with metrics, charts, and expanders
- **Dataset Explorer** – Optional section to explore training data statistics
- **Model Transparency** – Expandable section showing model type and evaluation metrics

---

## Technology Stack

| Component | Technology |
|-----------|------------|
| Language | Python 3 |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Model Persistence | Joblib |
| Visualization | Plotly |
| Web Interface | Streamlit |

---

## Machine Learning Approach

1. **Dataset** – 1,200 synthetic student records with realistic feature–target relationships and noise.
2. **Preprocessing** – Feature validation, categorical encoding, and StandardScaler normalization.
3. **Models Trained** – Linear Regression and Random Forest Regressor.
4. **Evaluation Metrics** – MAE, RMSE, and R² on a held-out test set (20%).
5. **Model Selection** – Best model chosen by lowest RMSE (tie-breaker: highest R²).
6. **Inference** – Saved model and scaler applied consistently at prediction time.

Classification and recommendation logic are kept separate from the regression model for clarity and maintainability.

---

## Dataset Description

**File:** `data/student_data.csv`

| Feature | Description |
|---------|-------------|
| attendance_percentage | Class attendance (0–100%) |
| study_hours_per_day | Daily study hours |
| previous_score | Score from previous term/exam |
| assignment_score | Average assignment score |
| midterm_score | Midterm examination score |
| sleep_hours | Average nightly sleep |
| class_participation | Participation level (1–10) |
| extracurricular_hours | Weekly extracurricular hours |
| internet_access | Yes/No |
| assignment_completion_rate | Assignment completion (0–100%) |

**Target:** `final_score` (0–100)

Features are synthetically generated with realistic correlations (e.g., higher attendance and study hours generally improve final score; very low sleep has a negative effect).

---

## Project Architecture

```text
EduPredict-AI/
│
├── app.py                  # Streamlit web application
├── train_model.py          # Model training and evaluation
├── generate_dataset.py     # Synthetic dataset generation
├── requirements.txt
├── README.md
│
├── data/
│   └── student_data.csv
│
├── models/
│   ├── student_performance_model.pkl
│   ├── scaler.pkl
│   └── model_metadata.pkl
│
├── src/
│   ├── preprocessing.py    # Shared data preprocessing
│   ├── predictor.py        # Prediction and classification
│   └── recommender.py      # Recommendation engine
│
└── assets/
```

---

## Installation

### Prerequisites

- Python 3.9 or higher
- pip

### Steps

```bash
# Clone or download the project, then navigate to it
cd EduPredict-AI

# Create a virtual environment (recommended)
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

---

## How to Train the Model

```bash
# Step 1: Generate the synthetic dataset
python generate_dataset.py

# Step 2: Train and evaluate models
python train_model.py
```

Training will:
- Load and validate the dataset
- Split data into train/test sets (80/20)
- Train Linear Regression and Random Forest Regressor
- Compare models using MAE, RMSE, and R²
- Save the best model, scaler, and metadata to `models/`

---

## How to Run the Streamlit Application

```bash
streamlit run app.py
```

Open the URL shown in the terminal (typically `http://localhost:8501`).

---

## Example Workflow

1. Run `python generate_dataset.py` to create training data.
2. Run `python train_model.py` to train and save the best model.
3. Run `streamlit run app.py` to launch the web app.
4. Enter student details in the sidebar (attendance, study hours, scores, etc.).
5. Click **🔮 Predict Performance**.
6. Review predicted score, performance level, risk level, charts, and recommendations.

---

## Screenshots

> _Add screenshots of the dashboard, prediction results, and dataset explorer here._

---

## Future Enhancements

- Integrate real institutional datasets (with privacy compliance)
- Add SHAP or feature importance explanations
- Support batch prediction via CSV upload
- User authentication and student history tracking
- Export prediction reports as PDF
- Hyperparameter tuning with cross-validation
- Multi-class risk prediction model

---

## Limitations

- Uses **synthetic data** – results may not reflect real-world student populations.
- Predictions are **estimates**, not guarantees of academic outcomes.
- Recommendation engine uses **rule-based logic**, not ML-generated text.
- Model performance depends on the quality and representativeness of training data.
- Does not account for external factors (health, family, socioeconomic context).

---

## Disclaimer

EduPredict AI provides an **AI-assisted academic performance estimate** based on user-supplied data. It is intended for educational and portfolio demonstration purposes only. Predictions should **not** be treated as definitive assessments of a student's abilities or future academic success. Always consult qualified educators and advisors for important academic decisions.

---

## License

This project is open source and available for educational use.
