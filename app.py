import streamlit as st
import joblib
import pandas as pd
import matplotlib.pyplot as plt

# -------------------------------
# 🎨 Coffee Theme + Modern Colors
# -------------------------------
st.markdown("""
    <style>
    .stApp {
        background: linear-gradient(135deg, #F5F5DC, #E6D3B3);
        color: #2C1810;
    }
    h1 {
        color: #4B2E2E;
        text-align: center;
        font-size: 38px;
        font-weight: bold;
    }
    h2, h3 {
        color: #4B2E2E;
        text-align: center;
    }
    .stButton button {
        background-color: #8B5E3C;
        color: white;
        border-radius: 12px;
        padding: 0.6em 1.2em;
        border: none;
        transition: 0.3s;
        font-weight: bold;
    }
    .stButton button:hover {
        background-color: #5C4033;
        transform: scale(1.05);
    }
    .stTextInput input, .stNumberInput input, .stSelectbox select {
        background-color: #FFF8F0;
        color: #4B2E2E;
        border-radius: 8px;
        padding: 0.5em;
        border: 1px solid #8B5E3C;
    }
    .prediction-card {
        background: linear-gradient(135deg, #EADBC8, #D2B48C);
        color: #2C1810;
        border-radius: 15px;
        padding: 25px;
        margin-top: 20px;
        text-align: center;
        font-size: 24px;
        font-weight: bold;
        box-shadow: 2px 2px 12px rgba(0,0,0,0.3);
    }
    </style>
""", unsafe_allow_html=True)

st.title("☕ AI Coffee Vibes Prediction App")

# -------------------------------
# 🔍 اختيار الموديل
# -------------------------------
model_choice = st.selectbox(
    "اختر الموديل للتوقع:",
    ["Decision Tree", "Random Forest"]
)

if model_choice == "Decision Tree":
    model = joblib.load("models/dt_model.pkl")
else:
    model = joblib.load("models/rf_model.pkl")

# -------------------------------
# 📝 User Inputs
# -------------------------------
feature1 = st.number_input("العمر", 0, 100, 25)
feature2 = st.selectbox("النوع", ["ذكر", "أنثى"])
feature3 = st.number_input("عدد الساعات نوم", 0, 24, 7)
feature4 = st.selectbox("جودة النوم", ["منخفض", "متوسط", "عالي"])
feature5 = st.number_input("مستوى التوتر", 0, 10, 5)
feature6 = st.number_input("النشاط البدني", 0, 10, 3)
feature7 = st.number_input("مؤشر كتلة الجسم", 0.0, 50.0, 22.0)

# -------------------------------
# 🔄 تجهيز البيانات
# -------------------------------
new_df = pd.DataFrame([{
    "Age": feature1,
    "Gender": feature2,
    "Sleep_Hours": feature3,
    "Sleep_Quality": feature4,
    "Stress_Level": feature5,
    "Physical_Activity": feature6,
    "BMI": feature7
}])

expected_cols = model.feature_names_in_
new_df = pd.get_dummies(new_df)

for col in expected_cols:
    if col not in new_df.columns:
        new_df[col] = 0

new_df = new_df[expected_cols]

# -------------------------------
# 🏷️ Mapping Classes
# -------------------------------
class_mapping = {
    0: "Low",
    1: "Medium",
    2: "High"
}

# -------------------------------
# 🔮 Prediction
# -------------------------------
if st.button("توقع"):
    prediction = model.predict(new_df)[0]
    prediction_label = class_mapping[prediction]

    st.markdown(f"""
        <div class="prediction-card">
            🔮 النتيجة ({model_choice}): {prediction_label}
        </div>
    """, unsafe_allow_html=True)

    # -------------------------------
    # 📊 Pie Chart
    # -------------------------------
    proba = model.predict_proba(new_df)[0]
    labels = [class_mapping[i] for i in range(len(proba))]

    fig, ax = plt.subplots()
    wedges, texts, autotexts = ax.pie(
        proba,
        labels=labels,
        autopct='%1.1f%%',
        colors=["#8B5E3C", "#D2B48C", "#C19A6B"],
        startangle=90,
        wedgeprops={"edgecolor": "white", "linewidth": 2},
        textprops={'fontsize': 12, 'color': "black"}
    )
    ax.set_title("📊 توزيع التوقع", fontsize=16, color="#4B2E2E")
    st.pyplot(fig)
