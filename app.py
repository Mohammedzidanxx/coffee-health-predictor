"""Coffee & Health Predictor: a bilingual (English / Arabic) Streamlit app.

The app loads one artifact, models/coffee_health_pipeline.joblib, which takes
exactly the seven inputs collected below and returns two labels:

    Sleep_Quality : Poor / Fair / Good / Excellent
    Stress_Level  : Low / Medium / High

The Insights tab reads models/insights.json (precomputed aggregates), so the
750 KB CSV is never opened at runtime.

Run locally:

    streamlit run app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "coffee_health_pipeline.joblib"
METRICS_PATH = ROOT / "models" / "metrics.json"
INSIGHTS_PATH = ROOT / "models" / "insights.json"

QUALITY_CLASSES = ["Poor", "Fair", "Good", "Excellent"]
STRESS_CLASSES = ["Low", "Medium", "High"]
GENDERS = ["Female", "Male", "Other"]

DARK = "#2C1810"
COFFEE = "#6F4E37"
LATTE = "#C89F7B"
CREAM = "#F7F1E7"

QUALITY_COLORS = {
    "Poor": "#C1553B",
    "Fair": "#D9A441",
    "Good": "#8FAE6B",
    "Excellent": "#4E7C4A",
}
STRESS_COLORS = {"Low": "#4E7C4A", "Medium": "#D9A441", "High": "#C1553B"}

TEXT = {
    "en": {
        "lang": "English",
        "title": "Coffee & Health Predictor",
        "subtitle": "Sleep quality and stress level from coffee intake and lifestyle inputs, "
        "predicted by one scikit-learn pipeline.",
        "tab_predict": "Predict",
        "tab_insights": "Insights",
        "tab_model": "Model",
        "form_header": "Your inputs",
        "form_hint": "Defaults are the dataset averages. Change what you like, then press Predict.",
        "predict": "Predict",
        "results": "Prediction",
        "sleep_quality": "Sleep quality",
        "stress_level": "Stress level",
        "probabilities": "Class probabilities",
        "empty_result": "Set your inputs and press Predict.",
        "input_summary": "What the model received",
        "both_note": "In this dataset sleep quality and stress level move together, "
        "so the two predictions are not independent.",
        "f_age": "Age",
        "f_gender": "Gender",
        "f_coffee": "Coffee intake (cups a day)",
        "f_sleep": "Sleep hours (a night)",
        "f_bmi": "BMI",
        "f_hr": "Resting heart rate (bpm)",
        "f_activity": "Physical activity (hours a week)",
        "h_age": "Years.",
        "h_gender": "As recorded in the dataset.",
        "h_coffee": "Cups of coffee per day, 0 to 8.",
        "h_sleep": "Average hours of sleep a night, 3 to 10.",
        "h_bmi": "Body mass index, 15 to 40.",
        "h_hr": "Beats per minute at rest, 50 to 110.",
        "h_activity": "Hours of physical activity a week, 0 to 15.",
        "insights_intro": "Everything on this tab comes from the 10,000-row synthetic dataset "
        "the model was trained on. Each chart carries what it actually shows.",
        "c_sleep_title": "Sleep hours decide the label",
        "c_quality_title": "How the labels are distributed",
        "c_stress_title": "Stress level distribution",
        "c_coffee_title": "Coffee intake by sleep quality",
        "c_corr_title": "Correlation between the numeric inputs",
        "c_gender_title": "Sleep quality mix by gender",
        "c_coupling_title": "Sleep quality against stress level",
        "c_importance_title": "What the model leans on",
        "c_dist_title": "The other inputs",
        "chart_x_hours": "Sleep hours",
        "chart_x_rows": "Rows",
        "chart_x_cups": "Cups a day",
        "chart_x_share": "Share of rows (%)",
        "chart_x_importance": "Share of decision weight",
        "chart_y_class": "Sleep quality",
        "chart_quality": "Sleep quality",
        "chart_stress": "Stress level",
        "m_metrics_title": "Held-out scores",
        "m_metrics_note": "20% of the rows, held out before training. Baseline is the score "
        "from always predicting the most common class.",
        "m_col_model": "Model",
        "m_col_target": "Target",
        "m_col_acc": "Accuracy",
        "m_col_f1": "Macro F1",
        "m_col_base": "Baseline",
        "col_field": "field",
        "col_value": "value",
        "m_shipped": "Random forest (shipped)",
        "m_tree": "Decision tree",
        "m_confusion_title": "Confusion matrix, shipped model",
        "m_importance_title": "Feature importance, shipped model",
        "m_method_title": "What the model is",
        "m_method": [
            "One scikit-learn pipeline: a ColumnTransformer that passes the six numeric "
            "inputs through and one-hot encodes gender, then a random forest with two outputs.",
            "Trained on 8,000 rows, scored on 2,000 rows the model never saw.",
            "Inputs: age, gender, coffee intake, sleep hours, BMI, resting heart rate, "
            "physical activity. Nothing else.",
        ],
        "m_dropped_title": "What was left out, and why",
        "m_dropped": [
            "Sleep_Quality and Stress_Level were inputs in the old app. They are the two "
            "targets, so feeding them back was the bug that made the old app crash.",
            "Caffeine_mg is Coffee_Intake multiplied by 95 mg, correlated 0.9998, so it added "
            "nothing the forest could use twice.",
            "Country, Occupation, Smoking and Alcohol_Consumption were dropped in the notebook "
            "and stay dropped here.",
            "Health_Issues is an outcome, not an input, and was dropped for the same reason.",
        ],
        "m_limit_title": "What to keep in mind",
        "m_limit": [
            "The data is synthetic. Sleep quality is generated from sleep hours by a threshold "
            "rule, so the model mostly learns that rule: sleep hours carry about 94% of its "
            "decision weight.",
            "The other six inputs move the prediction only at the margins, which is why coffee "
            "intake shifts the answer by a few percent rather than flipping it.",
            "The scores are high because the rule is easy, not because lifestyle data predicts "
            "sleep. That is a property of this dataset, not a claim about people.",
        ],
        "footer": "Dataset: synthetic_coffee_health_10000.csv (10,000 rows, 16 columns). "
        "Built with scikit-learn and Streamlit.",
    },
    "ar": {
        "lang": "العربية",
        "title": "توقع القهوة والصحة",
        "subtitle": "جودة النوم ومستوى التوتر من كمية القهوة وعوامل نمط الحياة، "
        "بخط معالجة واحد من scikit-learn.",
        "tab_predict": "التوقع",
        "tab_insights": "التحليل",
        "tab_model": "الموديل",
        "form_header": "بياناتك",
        "form_hint": "القيم الافتراضية هي متوسطات البيانات. غيّر اللي تحبه واضغط توقع.",
        "predict": "توقع",
        "results": "النتيجة",
        "sleep_quality": "جودة النوم",
        "stress_level": "مستوى التوتر",
        "probabilities": "احتمالات كل فئة",
        "empty_result": "اضبط بياناتك واضغط توقع.",
        "input_summary": "اللي وصّلناه للموديل",
        "both_note": "في البيانات دي جودة النوم ومستوى التوتر بيتحركوا مع بعض، "
        "فالتوقعين مش مستقلين.",
        "f_age": "العمر",
        "f_gender": "النوع",
        "f_coffee": "فناجين القهوة في اليوم",
        "f_sleep": "ساعات النوم في الليلة",
        "f_bmi": "مؤشر كتلة الجسم",
        "f_hr": "نبض القلب وقت الراحة",
        "f_activity": "النشاط البدني في الأسبوع (ساعة)",
        "h_age": "بالسنين.",
        "h_gender": "زي ما هو مسجل في البيانات.",
        "h_coffee": "فنجان قهوة في اليوم، من 0 لـ 8.",
        "h_sleep": "متوسط ساعات النوم في الليلة، من 3 لـ 10.",
        "h_bmi": "مؤشر كتلة الجسم، من 15 لـ 40.",
        "h_hr": "نبضة في الدقيقة وقت الراحة، من 50 لـ 110.",
        "h_activity": "ساعات النشاط البدني في الأسبوع، من 0 لـ 15.",
        "insights_intro": "كل حاجة في التاب دي جاية من البيانات الصناعية (10,000 سطر) اللي الموديل اتدرب عليها. "
        "وكل رسمة جنبها اللي بتقوله فعلاً.",
        "c_sleep_title": "ساعات النوم هي اللي بتحدد الفئة",
        "c_quality_title": "توزيع فئات جودة النوم",
        "c_stress_title": "توزيع مستويات التوتر",
        "c_coffee_title": "القهوة حسب جودة النوم",
        "c_corr_title": "الارتباط بين المدخلات الرقمية",
        "c_gender_title": "خليط جودة النوم حسب النوع",
        "c_coupling_title": "جودة النوم مقابل التوتر",
        "c_importance_title": "الموديل بيعتمد على إيه",
        "c_dist_title": "باقي المدخلات",
        "chart_x_hours": "ساعات النوم",
        "chart_x_rows": "عدد السطور",
        "chart_x_cups": "فنجان في اليوم",
        "chart_x_share": "نسبة السطور (%)",
        "chart_x_importance": "نسبة وزن القرار",
        "chart_y_class": "جودة النوم",
        "chart_quality": "جودة النوم",
        "chart_stress": "مستوى التوتر",
        "m_metrics_title": "نتائج على بيانات ما شفهاش",
        "m_metrics_note": "20% من السطور محجوزة قبل التدريب. الأساس هو نتيجة إنك تجاوب بالفئة الأكثر دايمًا.",
        "m_col_model": "الموديل",
        "m_col_target": "الهدف",
        "m_col_acc": "الدقة",
        "m_col_f1": "Macro F1",
        "m_col_base": "الأساس",
        "col_field": "الحقل",
        "col_value": "القيمة",
        "m_shipped": "Random Forest (اللي شغال)",
        "m_tree": "Decision Tree",
        "m_confusion_title": "مصفوفة الالتباس للموديل الشغال",
        "m_importance_title": "أهمية الفيتشرز في الموديل الشغال",
        "m_method_title": "الموديل عبارة عن إيه",
        "m_method": [
            "خط معالجة واحد: ColumnTransformer بيمرر الستة مدخلات الرقمية زي ما هي ويعمل one-hot للنوع، "
            "وبعده Random Forest بمخرجين.",
            "اتدرّب على 8,000 سطر، واتقيّم على 2,000 سطر الموديل ما شفهاش.",
            "المدخلات: العمر، النوع، كمية القهوة، ساعات النوم، مؤشر كتلة الجسم، نبض الراحة، النشاط البدني. مفيش غيرهم.",
        ],
        "m_dropped_title": "إيه اللي اتشال وليه",
        "m_dropped": [
            "Sleep_Quality و Stress_Level كانوا مدخلات في التطبيق القديم، وهما الهدفين نفسهما، "
            "فإرجاعهم للموديل كان السبب اللي كان بيوقّع التطبيق.",
            "Caffeine_mg هو Coffee_Intake × 95 مجم، بارتباط 0.9998، فمكانش بيضيف أي معلومة.",
            "Country و Occupation و Smoking و Alcohol_Consumption اتشالوا في النوتبوك وفاضلين مشالين هنا.",
            "Health_Issues نتيجة مش مدخل، واتشال لنفس السبب.",
        ],
        "m_limit_title": "خلي في دماغك",
        "m_limit": [
            "البيانات صناعية. جودة النوم بتتولد من ساعات النوم بقاعدة حدود، فالموديل بيتعلم القاعدة دي: "
            "ساعات النوم لوحدها حوالي 94% من وزن القرار.",
            "باقي الستة مدخلات بتأثر على الأطراف بس، وعشان كده القهوة بتغيّر النتيجة بنسبة صغيرة مش بتقلبها.",
            "الأرقام عالية لأن القاعدة سهلة، مش لأن بيانات نمط الحياة بتتوقع النوم. دي خاصية في البيانات دي، مش كلام عن الناس.",
        ],
        "footer": "البيانات: synthetic_coffee_health_10000.csv (10,000 سطر، 16 عمود). "
        "اتبنى بـ scikit-learn و Streamlit.",
    },
}

LABELS = {
    "en": {
        "Quality": {"Poor": "Poor", "Fair": "Fair", "Good": "Good", "Excellent": "Excellent"},
        "Stress": {"Low": "Low", "Medium": "Medium", "High": "High"},
        "Gender": {"Female": "Female", "Male": "Male", "Other": "Other"},
    },
    "ar": {
        "Quality": {"Poor": "ضعيف", "Fair": "مقبول", "Good": "جيد", "Excellent": "ممتاز"},
        "Stress": {"Low": "منخفض", "Medium": "متوسط", "High": "مرتفع"},
        "Gender": {"Female": "أنثى", "Male": "ذكر", "Other": "آخر"},
    },
}


def lab(group: str, value: str, lang: str) -> str:
    return LABELS[lang][group].get(value, value)


# Short axis labels, so the correlation matrix and the importance bars stay readable.
SHORT = {
    "en": {
        "Age": "Age",
        "Coffee_Intake": "Coffee",
        "Sleep_Hours": "Sleep",
        "BMI": "BMI",
        "Heart_Rate": "Heart",
        "Physical_Activity_Hours": "Active",
    },
    "ar": {
        "Age": "العمر",
        "Coffee_Intake": "القهوة",
        "Sleep_Hours": "النوم",
        "BMI": "BMI",
        "Heart_Rate": "النبض",
        "Physical_Activity_Hours": "النشاط",
    },
}


def short(name: str, lang: str) -> str:
    return SHORT[lang].get(name, name.replace("_", " "))


# --------------------------------------------------------------------------
# Page setup and styling
# --------------------------------------------------------------------------

st.set_page_config(page_title="Coffee & Health Predictor", page_icon="☕", layout="wide")

if "lang" not in st.session_state:
    st.session_state.lang = "en"

lang = st.session_state.lang
L = TEXT[lang]


def t(key: str):
    return TEXT[lang][key]


st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(135deg, #F9F4EA, #EADBC8);
    }
    .block-container { padding-top: 2.2rem; max-width: 1180px; }
    h1, h2, h3, h4 { color: #4B2E2E; }
    .hero-title {
        color: #4B2E2E; font-size: 2.3rem; font-weight: 800; line-height: 1.15;
        margin-bottom: .35rem;
    }
    .hero-sub { color: #5C4033; font-size: 1.02rem; margin-bottom: 1.1rem; opacity: .92; }
    .result-card {
        border-radius: 16px; padding: 18px 22px; color: #FFF8F0;
        box-shadow: 0 6px 18px rgba(76, 46, 46, .18); height: 100%;
    }
    .result-card .label { font-size: .85rem; text-transform: uppercase; letter-spacing: .08em; opacity: .85; }
    .result-card .value { font-size: 2rem; font-weight: 800; line-height: 1.2; margin-top: .2rem; }
    .result-card .meta { font-size: .85rem; opacity: .9; margin-top: .35rem; }
    .note {
        background: #FFF8F0; border: 1px solid #E3D2BC; border-left: 5px solid #8B5E3C;
        border-radius: 10px; padding: 12px 16px; color: #4B2E2E; font-size: .93rem;
    }
    .takeaway { color: #4B2E2E; font-size: .92rem; line-height: 1.55; }
    .takeaway li { margin-bottom: .35rem; }
    .chart-title { color: #4B2E2E; font-weight: 700; font-size: 1.05rem; margin: .1rem 0 .4rem; }
    .stButton > button {
        background-color: #8B5E3C; color: #FFF8F0; border: none; border-radius: 10px;
        padding: .55rem 1.6rem; font-weight: 700;
    }
    .stButton > button:hover { background-color: #5C4033; color: #FFF8F0; }
    div[data-baseweb="select"] > div { background-color: #FFF8F0; }
    </style>
    """,
    unsafe_allow_html=True,
)

if lang == "ar":
    st.markdown(
        """
        <style>
        .stApp, [data-testid="stAppViewContainer"] { direction: rtl; }
        [data-testid="stMarkdownContainer"], .takeaway, .hero-title, .hero-sub,
        [data-testid="stWidgetLabel"], [data-testid="stForm"] label { text-align: right; }
        .note { border-left: 1px solid #E3D2BC; border-right: 5px solid #8B5E3C; }
        .stTabs [data-baseweb="tab-list"] { direction: rtl; }
        </style>
        """,
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------------------
# Loaded artifacts
# --------------------------------------------------------------------------


@st.cache_resource(show_spinner=False)
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data(show_spinner=False)
def load_json(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


missing = [p.name for p in (MODEL_PATH, METRICS_PATH, INSIGHTS_PATH) if not p.exists()]
if missing:
    st.error(
        "Missing model files: "
        + ", ".join(missing)
        + ". Run `python train_model.py` and `python build_insights.py` first."
    )
    st.stop()

model = load_model()
metrics = load_json(str(METRICS_PATH))
insights = load_json(str(INSIGHTS_PATH))


# --------------------------------------------------------------------------
# Chart helpers
# --------------------------------------------------------------------------


def style(fig: go.Figure, height: int = 330, showlegend: bool = False) -> go.Figure:
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Segoe UI, Tahoma, DejaVu Sans, sans-serif", color=DARK, size=12),
        margin=dict(l=8, r=8, t=10, b=8),
        height=height,
        showlegend=showlegend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        hoverlabel=dict(bgcolor="#FFF8F0", font_color=DARK),
    )
    fig.update_xaxes(gridcolor="rgba(111,78,55,.12)", zeroline=False)
    fig.update_yaxes(gridcolor="rgba(111,78,55,.12)", zeroline=False)
    return fig


def takeaways(key: str) -> None:
    items = insights["takeaways"][lang][key]
    body = "".join(f"<li>{i}</li>" for i in items)
    st.markdown(f'<ul class="takeaway">{body}</ul>', unsafe_allow_html=True)


def card(title: str, fig: go.Figure, key: str) -> None:
    st.markdown(f'<div class="chart-title">{title}</div>', unsafe_allow_html=True)
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    takeaways(key)


# --------------------------------------------------------------------------
# Header
# --------------------------------------------------------------------------

head_left, head_right = st.columns([3, 1])
with head_left:
    st.markdown(f'<div class="hero-title">☕ {t("title")}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="hero-sub">{t("subtitle")}</div>', unsafe_allow_html=True)
with head_right:
    choice = st.radio(
        "Language",
        options=["English", "العربية"],
        index=0 if lang == "en" else 1,
        horizontal=True,
        label_visibility="collapsed",
    )
    new_lang = "en" if choice == "English" else "ar"
    if new_lang != lang:
        st.session_state.lang = new_lang
        st.rerun()

tab_predict, tab_insights, tab_model = st.tabs([t("tab_predict"), t("tab_insights"), t("tab_model")])


# --------------------------------------------------------------------------
# Predict tab
# --------------------------------------------------------------------------

with tab_predict:
    st.markdown(f"#### {t('form_header')}")
    st.caption(t("form_hint"))

    with st.form("predict_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            age = st.slider(t("f_age"), 18, 80, 35, help=t("h_age"))
            gender_label = st.selectbox(
                t("f_gender"),
                options=[lab("Gender", g, lang) for g in GENDERS],
                index=0,
                help=t("h_gender"),
            )
            coffee = st.slider(t("f_coffee"), 0.0, 8.0, 2.5, 0.1, help=t("h_coffee"))
        with c2:
            sleep_hours = st.slider(t("f_sleep"), 3.0, 10.0, 6.6, 0.1, help=t("h_sleep"))
            bmi = st.slider(t("f_bmi"), 15.0, 40.0, 24.0, 0.1, help=t("h_bmi"))
        with c3:
            heart_rate = st.slider(t("f_hr"), 50, 110, 70, 1, help=t("h_hr"))
            activity = st.slider(t("f_activity"), 0.0, 15.0, 7.5, 0.1, help=t("h_activity"))

        submitted = st.form_submit_button(t("predict"), type="primary")

    gender = GENDERS[[lab("Gender", g, lang) for g in GENDERS].index(gender_label)]

    if submitted:
        row = pd.DataFrame(
            [
                {
                    "Age": age,
                    "Gender": gender,
                    "Coffee_Intake": coffee,
                    "Sleep_Hours": sleep_hours,
                    "BMI": bmi,
                    "Heart_Rate": heart_rate,
                    "Physical_Activity_Hours": activity,
                }
            ]
        )
        st.session_state.prediction = {
            "row": row,
            "labels": model.predict(row)[0].tolist(),
            "proba": [p[0].tolist() for p in model.predict_proba(row)],
            "classes": [list(c) for c in model.named_steps["model"].classes_],
        }

    st.markdown(f"#### {t('results')}")
    pred = st.session_state.get("prediction")

    if not pred:
        st.info(t("empty_result"))
    else:
        quality, stress = pred["labels"]
        quality_p = dict(zip(pred["classes"][0], pred["proba"][0]))
        stress_p = dict(zip(pred["classes"][1], pred["proba"][1]))

        r1, r2 = st.columns(2)
        with r1:
            st.markdown(
                f"""<div class="result-card" style="background:linear-gradient(135deg,{QUALITY_COLORS[quality]},#6F4E37)">
                    <div class="label">{t('sleep_quality')}</div>
                    <div class="value">{lab('Quality', quality, lang)}</div>
                    <div class="meta">{quality_p[quality] * 100:.1f}%</div>
                </div>""",
                unsafe_allow_html=True,
            )
        with r2:
            st.markdown(
                f"""<div class="result-card" style="background:linear-gradient(135deg,{STRESS_COLORS[stress]},#6F4E37)">
                    <div class="label">{t('stress_level')}</div>
                    <div class="value">{lab('Stress', stress, lang)}</div>
                    <div class="meta">{stress_p[stress] * 100:.1f}%</div>
                </div>""",
                unsafe_allow_html=True,
            )

        st.write("")
        p1, p2 = st.columns(2)
        for col, classes, proba, colors, group in (
            (p1, pred["classes"][0], pred["proba"][0], QUALITY_COLORS, "Quality"),
            (p2, pred["classes"][1], pred["proba"][1], STRESS_COLORS, "Stress"),
        ):
            with col:
                heading = t("probabilities") + " · " + (t("sleep_quality") if group == "Quality" else t("stress_level"))
                st.markdown(f'<div class="chart-title">{heading}</div>', unsafe_allow_html=True)
                names = [lab(group, c, lang) for c in classes]
                fig = go.Figure(
                    go.Bar(
                        x=[p * 100 for p in proba],
                        y=names,
                        orientation="h",
                        marker_color=[colors[c] for c in classes],
                        text=[f"{p * 100:.1f}%" for p in proba],
                        textposition="outside",
                        cliponaxis=False,
                    )
                )
                fig.update_layout(xaxis=dict(range=[0, 118], title=None, ticksuffix="%"))
                fig.update_yaxes(autorange="reversed")
                st.plotly_chart(style(fig, height=240), width="stretch", config={"displayModeBar": False})

        with st.expander(t("input_summary")):
            values = pred["row"].iloc[0].to_dict()
            values["Gender"] = lab("Gender", values["Gender"], lang)
            summary = pd.DataFrame(
                {
                    t("col_field"): [k.replace("_", " ") for k in values],
                    t("col_value"): [f"{v}" for v in values.values()],                }
            )
            st.dataframe(summary, hide_index=True, width="stretch")

        st.markdown(f'<div class="note">{t("both_note")}</div>', unsafe_allow_html=True)


# --------------------------------------------------------------------------
# Insights tab
# --------------------------------------------------------------------------

with tab_insights:
    st.caption(t("insights_intro"))

    left, right = st.columns(2)

    with left:
        # 1. Sleep hours by quality
        edges = insights["sleep_hours"]["bin_edges"]
        centers = [(edges[i] + edges[i + 1]) / 2 for i in range(len(edges) - 1)]
        fig = go.Figure()
        for cls in QUALITY_CLASSES:
            fig.add_trace(
                go.Bar(
                    x=centers,
                    y=insights["sleep_hours"]["counts"][cls]["counts"],
                    name=lab("Quality", cls, lang),
                    marker_color=QUALITY_COLORS[cls],
                    opacity=0.88,
                    hovertemplate="%{x:.2f}h: %{y} rows<extra></extra>",
                )
            )
        fig.update_layout(barmode="overlay", bargap=0.05)
        fig.update_xaxes(title=t("chart_x_hours"))
        fig.update_yaxes(title=t("chart_x_rows"))
        card(t("c_sleep_title"), style(fig, height=340, showlegend=True), "sleep_hours")

        # 2. Coffee by quality
        fig = go.Figure(
            go.Box(
                q1=[insights["coffee"]["box"][c][1] for c in QUALITY_CLASSES],
                median=[insights["coffee"]["box"][c][2] for c in QUALITY_CLASSES],
                q3=[insights["coffee"]["box"][c][3] for c in QUALITY_CLASSES],
                lowerfence=[insights["coffee"]["box"][c][0] for c in QUALITY_CLASSES],
                upperfence=[insights["coffee"]["box"][c][4] for c in QUALITY_CLASSES],
                x=[lab("Quality", c, lang) for c in QUALITY_CLASSES],
                marker_color=COFFEE,
                line_color=COFFEE,
                fillcolor="rgba(111,78,55,.35)",
                boxmean=True,
                hovertemplate="%{x}<extra></extra>",
            )
        )
        fig.update_yaxes(title=t("chart_x_cups"))
        card(t("c_coffee_title"), style(fig, height=340), "coffee")

        # 3. Correlation heatmap
        labels = [short(c, lang) for c in insights["corr"]["labels"]]
        fig = go.Figure(
            go.Heatmap(
                z=insights["corr"]["z"],
                x=labels,
                y=labels,
                zmin=-1,
                zmax=1,
                colorscale=[[0, "#C1553B"], [0.5, "#F7F1E7"], [1, "#4E7C4A"]],
                text=[[f"{v:.2f}" for v in row] for row in insights["corr"]["z"]],
                texttemplate="%{text}",
                hovertemplate="%{x} / %{y}: %{z:.3f}<extra></extra>",
            )
        )
        fig.update_xaxes(tickangle=-45, tickfont=dict(size=9), automargin=True)
        fig.update_yaxes(tickfont=dict(size=9), automargin=True)
        card(t("c_corr_title"), style(fig, height=380), "corr")

        # 4. Gender mix by quality (100% stacked)
        fig = go.Figure()
        for cls in QUALITY_CLASSES:
            fig.add_trace(
                go.Bar(
                    x=[lab("Gender", g, lang) for g in GENDERS],
                    y=[insights["gender_quality_pct"][g][cls] for g in GENDERS],
                    name=lab("Quality", cls, lang),
                    marker_color=QUALITY_COLORS[cls],
                    hovertemplate="%{x}: %{y:.1f}%<extra></extra>",
                )
            )
        fig.update_layout(barmode="stack")
        fig.update_yaxes(title=t("chart_x_share"), range=[0, 100])
        card(t("c_gender_title"), style(fig, height=340, showlegend=True), "gender")

    with right:
        # 5. Quality counts
        fig = go.Figure(
            go.Bar(
                x=[lab("Quality", c, lang) for c in QUALITY_CLASSES],
                y=[insights["quality_counts"][c] for c in QUALITY_CLASSES],
                marker_color=[QUALITY_COLORS[c] for c in QUALITY_CLASSES],
                text=[f"{insights['quality_counts'][c]:,}" for c in QUALITY_CLASSES],
                textposition="outside",
                cliponaxis=False,
            )
        )
        fig.update_yaxes(title=t("chart_x_rows"), range=[0, max(insights["quality_counts"].values()) * 1.18])
        card(t("c_quality_title"), style(fig, height=340), "quality_counts")

        # 6. Stress donut
        fig = go.Figure(
            go.Pie(
                labels=[lab("Stress", c, lang) for c in STRESS_CLASSES],
                values=[insights["stress_counts"][c] for c in STRESS_CLASSES],
                hole=0.55,
                marker_colors=[STRESS_COLORS[c] for c in STRESS_CLASSES],
                textinfo="label+percent",
                textposition="outside",
                hovertemplate="%{label}: %{value:,}<extra></extra>",
            )
        )
        card(t("c_stress_title"), style(fig, height=340), "stress_counts")

        # 7. Quality x stress heatmap
        fig = go.Figure(
            go.Heatmap(
                z=[[insights["quality_stress"][q][s] for s in STRESS_CLASSES] for q in QUALITY_CLASSES],
                x=[lab("Stress", s, lang) for s in STRESS_CLASSES],
                y=[lab("Quality", q, lang) for q in QUALITY_CLASSES],
                colorscale=[[0, "#F7F1E7"], [1, COFFEE]],
                text=[
                    [f"{insights['quality_stress'][q][s]:,}" for s in STRESS_CLASSES]
                    for q in QUALITY_CLASSES
                ],
                texttemplate="%{text}",
                hovertemplate="%{y} / %{x}: %{z:,}<extra></extra>",
                showscale=False,
            )
        )
        card(t("c_coupling_title"), style(fig, height=340), "quality_stress")

        # 8. Feature importance
        fi = metrics["feature_importance"][:8][::-1]
        fig = go.Figure(
            go.Bar(
                x=[f["importance"] * 100 for f in fi],
                y=[short(f["feature"], lang) for f in fi],
                orientation="h",
                marker_color=[COFFEE if f["feature"] == "Sleep_Hours" else LATTE for f in fi],
                text=[f"{f['importance'] * 100:.1f}%" for f in fi],
                textposition="outside",
                cliponaxis=False,
            )
        )
        fig.update_xaxes(title=t("chart_x_importance"), range=[0, 118])
        card(t("c_importance_title"), style(fig, height=340), "importance")

    # 9. Other distributions
    st.markdown(f'<div class="chart-title">{t("c_dist_title")}</div>', unsafe_allow_html=True)
    fig = make_subplots(rows=2, cols=2, subplot_titles=list(insights["distributions"].keys()))
    for i, name in enumerate(insights["distributions"]):
        d = insights["distributions"][name]
        centers = [(d["bin_edges"][j] + d["bin_edges"][j + 1]) / 2 for j in range(len(d["bin_edges"]) - 1)]
        fig.add_trace(
            go.Bar(x=centers, y=d["counts"], marker_color=COFFEE, opacity=0.85, name=name),
            row=1 + i // 2,
            col=1 + i % 2,
        )
    fig.update_layout(height=460, bargap=0.05)
    fig.update_annotations(font_size=12, font_color=DARK)
    st.plotly_chart(style(fig, height=460), width="stretch", config={"displayModeBar": False})
    takeaways("distributions")


# --------------------------------------------------------------------------
# Model tab
# --------------------------------------------------------------------------

with tab_model:
    st.markdown(f"#### {t('m_metrics_title')}")
    st.caption(t("m_metrics_note"))

    rows = []
    for key, name in (("shipped", t("m_shipped")), ("decision_tree", t("m_tree"))):
        for target in ("Sleep_Quality", "Stress_Level"):
            s = metrics[key]["targets"][target]
            rows.append(
                {
                    t("m_col_model"): name,
                    t("m_col_target"): t("sleep_quality") if target == "Sleep_Quality" else t("stress_level"),
                    t("m_col_acc"): f"{s['accuracy'] * 100:.2f}%",
                    t("m_col_f1"): f"{s['macro_f1']:.4f}",
                    t("m_col_base"): f"{s['baseline_accuracy'] * 100:.2f}%",
                }
            )
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    m1, m2 = st.columns(2)

    with m1:
        st.markdown(f'<div class="chart-title">{t("m_confusion_title")}</div>', unsafe_allow_html=True)
        which = st.radio(
            "target",
            options=[t("sleep_quality"), t("stress_level")],
            horizontal=True,
            label_visibility="collapsed",
        )
        target = "Sleep_Quality" if which == t("sleep_quality") else "Stress_Level"
        group = "Quality" if target == "Sleep_Quality" else "Stress"
        s = metrics["shipped"]["targets"][target]
        fig = go.Figure(
            go.Heatmap(
                z=s["confusion_matrix"],
                x=[lab(group, c, lang) for c in s["labels"]],
                y=[lab(group, c, lang) for c in s["labels"]],
                colorscale=[[0, "#F7F1E7"], [1, COFFEE]],
                text=[[f"{v:,}" for v in row] for row in s["confusion_matrix"]],
                texttemplate="%{text}",
                hovertemplate="true %{y} / predicted %{x}: %{z:,}<extra></extra>",
                showscale=False,
            )
        )
        fig.update_xaxes(title="predicted")
        fig.update_yaxes(title="true", autorange="reversed")
        st.plotly_chart(style(fig, height=360), width="stretch", config={"displayModeBar": False})

    with m2:
        st.markdown(f'<div class="chart-title">{t("m_importance_title")}</div>', unsafe_allow_html=True)
        fi = metrics["feature_importance"][:8][::-1]
        fig = go.Figure(
            go.Bar(
                x=[f["importance"] * 100 for f in fi],
                y=[short(f["feature"], lang) for f in fi],
                orientation="h",
                marker_color=[COFFEE if f["feature"] == "Sleep_Hours" else LATTE for f in fi],
                text=[f"{f['importance'] * 100:.1f}%" for f in fi],
                textposition="outside",
                cliponaxis=False,
            )
        )
        fig.update_xaxes(range=[0, 118], title=t("chart_x_importance"))
        st.plotly_chart(style(fig, height=360), width="stretch", config={"displayModeBar": False})

    st.markdown(f"#### {t('m_method_title')}")
    st.markdown("".join(f"- {i}\n" for i in t("m_method")))

    st.markdown(f"#### {t('m_dropped_title')}")
    st.markdown("".join(f"- {i}\n" for i in t("m_dropped")))

    st.markdown(f"#### {t('m_limit_title')}")
    for item in t("m_limit"):
        st.markdown(f"- {item}")

    st.caption(t("footer"))
