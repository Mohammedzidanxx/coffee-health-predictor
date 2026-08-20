# ☕ Coffee & Health Predictor

A machine learning project that explores the relationship between coffee consumption habits and health/lifestyle indicators (sleep quality, stress level), with a **Streamlit** web app for interactive predictions.

## 📌 Overview

This project uses a synthetic dataset of 10,000 individuals with features such as age, coffee intake, caffeine consumption, sleep patterns, stress levels, and physical activity to train classification models that predict lifestyle/health outcomes. Two models — **Decision Tree** and **Random Forest** — were trained and are served through an interactive Streamlit app where users can input their own data and get a real-time prediction.

## 🗂️ Project Structure

```
coffee-health-predictor/
├── app.py                                  # Streamlit web application
├── requirements.txt                        # Python dependencies
├── models/
│   ├── dt_model.pkl                        # Trained Decision Tree model
│   └── rf_model.pkl                        # Trained Random Forest model
├── data/
│   └── synthetic_coffee_health_10000.csv   # Dataset used for training
├── notebooks/
│   └── Final_Project_Coffee.ipynb          # Full EDA + model training notebook
└── README.md
```

## 📊 Dataset

The dataset (`synthetic_coffee_health_10000.csv`) contains 10,000 synthetic records with the following fields:

| Column | Description |
|---|---|
| Age | Age of the individual |
| Gender | Male / Female |
| Country | Country of residence |
| Coffee_Intake | Cups of coffee consumed per day |
| Caffeine_mg | Total caffeine intake in mg |
| Sleep_Hours | Average hours of sleep |
| Sleep_Quality | Sleep quality rating |
| BMI | Body Mass Index |
| Heart_Rate | Resting heart rate |
| Stress_Level | Reported stress level |
| Physical_Activity_Hours | Weekly physical activity in hours |
| Health_Issues | Reported health issues |
| Occupation | Occupation category |
| Smoking | Smoking status (0/1) |
| Alcohol_Consumption | Alcohol consumption status (0/1) |

## 🧠 Modeling

The notebook (`notebooks/Final_Project_Coffee.ipynb`) walks through:

1. **Exploratory Data Analysis (EDA)** — distributions, correlations, and visual exploration of coffee/health features.
2. **Preprocessing** — dropping non-informative columns, encoding categorical variables.
3. **Model training** — a `MultiOutputClassifier` wrapping both a `DecisionTreeClassifier` and a `RandomForestClassifier` to predict sleep quality and stress level.
4. **Evaluation** — classification reports comparing training and test performance for both models.

## 🚀 Running the App Locally

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/coffee-health-predictor.git
cd coffee-health-predictor

# 2. (Optional) create a virtual environment
python -m venv venv
source venv/bin/activate      # On Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the Streamlit app
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`.

## 🛠️ Tech Stack

- **Python**
- **Pandas / NumPy** — data manipulation
- **Scikit-learn** — model training (Decision Tree, Random Forest)
- **Matplotlib** — visualization
- **Streamlit** — interactive web app
- **Joblib** — model serialization

## 📈 Future Improvements

- Deploy the app on Streamlit Community Cloud for a live demo link.
- Add model performance metrics directly in the app UI.
- Expand input validation and add more descriptive feature explanations for end users.

## 📄 License

This project is open source and available for learning/portfolio purposes.
