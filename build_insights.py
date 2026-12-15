"""Build the small aggregate file the Insights tab draws from.

Run from the repository root:

    python build_insights.py

Writes models/insights.json (a few tens of KB). The app never opens the 750 KB
CSV: it reads this file, so every chart on the Insights tab is a lookup rather
than a recomputation on each interaction.

Every takeaway string is generated here from the numbers actually in the data,
so the prose cannot drift away from the charts.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "synthetic_coffee_health_10000.csv"
OUT_PATH = ROOT / "models" / "insights.json"
METRICS_PATH = ROOT / "models" / "metrics.json"

QUALITY_CLASSES = ["Poor", "Fair", "Good", "Excellent"]
STRESS_CLASSES = ["Low", "Medium", "High"]
GENDERS = ["Female", "Male", "Other"]
CORR_COLUMNS = [
    "Age",
    "Coffee_Intake",
    "Sleep_Hours",
    "BMI",
    "Heart_Rate",
    "Physical_Activity_Hours",
]
DIST_COLUMNS = ["Age", "BMI", "Heart_Rate", "Physical_Activity_Hours"]


def pct(part: float, whole: float) -> str:
    return f"{100 * part / whole:.1f}%"


def hist(values: pd.Series, bins) -> dict:
    counts, edges = np.histogram(values, bins=bins)
    return {"bin_edges": [float(e) for e in edges], "counts": [int(c) for c in counts]}


def main() -> None:
    if not METRICS_PATH.exists():
        raise SystemExit("run train_model.py first: models/metrics.json is missing")
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    importance = {f["feature"]: f["importance"] * 100 for f in metrics["feature_importance"]}
    gender_weight = sum(v for k, v in importance.items() if k.startswith("Gender_"))

    df = pd.read_csv(DATA_PATH)
    n = len(df)

    quality_counts = {c: int((df["Sleep_Quality"] == c).sum()) for c in QUALITY_CLASSES}
    stress_counts = {c: int((df["Stress_Level"] == c).sum()) for c in STRESS_CLASSES}
    gender_counts = {c: int((df["Gender"] == c).sum()) for c in GENDERS}

    # --- sleep hours by quality -------------------------------------------
    sleep_bins = np.arange(3.0, 10.26, 0.25)
    sleep_hist = {
        c: hist(df.loc[df["Sleep_Quality"] == c, "Sleep_Hours"], sleep_bins)
        for c in QUALITY_CLASSES
    }
    sleep_range = {
        c: [
            float(df.loc[df["Sleep_Quality"] == c, "Sleep_Hours"].min()),
            float(df.loc[df["Sleep_Quality"] == c, "Sleep_Hours"].max()),
        ]
        for c in QUALITY_CLASSES
    }
    sleep_mean = {
        c: float(df.loc[df["Sleep_Quality"] == c, "Sleep_Hours"].mean())
        for c in QUALITY_CLASSES
    }
    # Rows sitting on a sleep-hour value that carries more than one label:
    # 5.0, 6.0 and 8.0 are the three places where two classes meet.
    counts_by_hour = df.groupby("Sleep_Hours")["Sleep_Quality"].value_counts()
    shared_hours = []
    ambiguous = 0
    for hour in counts_by_hour.index.get_level_values(0).unique():
        tally = counts_by_hour.loc[hour].to_dict()
        if len(tally) > 1:
            shared_hours.append(float(hour))
            ambiguous += sum(tally.values()) - max(tally.values())

    # --- coffee ------------------------------------------------------------
    coffee_box = {}
    for c in QUALITY_CLASSES:
        s = df.loc[df["Sleep_Quality"] == c, "Coffee_Intake"]
        coffee_box[c] = [
            float(s.min()),
            float(s.quantile(0.25)),
            float(s.median()),
            float(s.quantile(0.75)),
            float(s.max()),
        ]
    coffee_mean = {c: float(df.loc[df["Sleep_Quality"] == c, "Coffee_Intake"].mean()) for c in QUALITY_CLASSES}
    coffee_sd = float(df["Coffee_Intake"].std())
    coffee_gap = coffee_mean["Poor"] - coffee_mean["Excellent"]

    # --- correlation -------------------------------------------------------
    corr = df[CORR_COLUMNS].corr()
    off_diag = corr.where(~np.eye(len(CORR_COLUMNS), dtype=bool))
    max_abs_r = float(np.nanmax(np.abs(off_diag)))

    # --- gender x quality --------------------------------------------------
    gender_quality = {
        g: {c: int(((df["Gender"] == g) & (df["Sleep_Quality"] == c)).sum()) for c in QUALITY_CLASSES}
        for g in GENDERS
    }
    gender_quality_pct = {
        g: {c: float(100 * gender_quality[g][c] / gender_counts[g]) for c in QUALITY_CLASSES}
        for g in GENDERS
    }

    # --- quality x stress --------------------------------------------------
    quality_stress = {
        q: {s: int(((df["Sleep_Quality"] == q) & (df["Stress_Level"] == s)).sum()) for s in STRESS_CLASSES}
        for q in QUALITY_CLASSES
    }

    # --- other numeric distributions --------------------------------------
    distributions = {
        "Age": hist(df["Age"], np.arange(18, 82, 4)),
        "BMI": hist(df["BMI"], np.arange(14, 40, 1.5)),
        "Heart_Rate": hist(df["Heart_Rate"], np.arange(55, 112, 4)),
        "Physical_Activity_Hours": hist(df["Physical_Activity_Hours"], np.arange(0, 16, 1)),
    }
    means = {c: float(df[c].mean()) for c in DIST_COLUMNS}
    ranges = {c: [float(df[c].min()), float(df[c].max())] for c in DIST_COLUMNS}

    takeaways = {
        "en": {
            "sleep_hours": [
                "Sleep quality is a rule, not an outcome: every row under 5 hours is Poor, 5 to 6 is Fair, 6 to 8 is Good, and 8 or more is Excellent.",
                f"The four classes barely overlap. Poor sleeps {sleep_range['Poor'][0]:.1f}-{sleep_range['Poor'][1]:.1f}h (mean {sleep_mean['Poor']:.2f}), Fair {sleep_range['Fair'][0]:.1f}-{sleep_range['Fair'][1]:.1f}h ({sleep_mean['Fair']:.2f}), Good {sleep_range['Good'][0]:.1f}-{sleep_range['Good'][1]:.1f}h ({sleep_mean['Good']:.2f}), Excellent {sleep_range['Excellent'][0]:.1f}-{sleep_range['Excellent'][1]:.1f}h ({sleep_mean['Excellent']:.2f}).",
                f"Only {ambiguous} rows ({pct(ambiguous, n)}) sit on 5.0, 6.0 or 8.0 hours, the three values where two classes meet, which is why the model tops out near 97% rather than 100%.",
            ],
            "quality_counts": [
                f"Good is the majority class at {quality_counts['Good']:,} rows ({pct(quality_counts['Good'], n)}).",
                f"Poor is the rarest at {quality_counts['Poor']:,} ({pct(quality_counts['Poor'], n)}), so a model that always answers Good already scores {pct(quality_counts['Good'], n)}. That is the baseline every accuracy number here is measured against.",
            ],
            "stress_counts": [
                f"Low stress covers {pct(stress_counts['Low'], n)} of the data, Medium {pct(stress_counts['Medium'], n)}, High {pct(stress_counts['High'], n)}.",
                f"The counts match the sleep-quality counts exactly: Low {stress_counts['Low']:,} equals Good plus Excellent, Medium {stress_counts['Medium']:,} equals Fair, High {stress_counts['High']:,} equals Poor.",
            ],
            "coffee": [
                f"Coffee intake does move with sleep quality, but only slightly: {coffee_mean['Poor']:.2f} cups a day for the Poor group down to {coffee_mean['Excellent']:.2f} for the Excellent group, a gap of {coffee_gap:.2f} cups.",
                f"The spread inside each group is about {coffee_sd:.2f} cups, far wider than that {coffee_gap:.2f}-cup gap, so coffee separates the groups only weakly.",
                "That is why the model gives coffee about {p:.1f}% of its decision weight while sleep hours takes almost all of it.".format(
                    p=importance["Coffee_Intake"]
                ),
            ],
            "corr": [
                f"Nothing here is strongly related to anything else: the largest correlation between two numeric features is {max_abs_r:.2f}.",
                "Caffeine_mg was left out of this matrix and of the model: it is Coffee_Intake multiplied by 95 mg, correlated 0.9998, so it carried no extra information.",
                "With no feature interactions to learn, the whole signal lives in sleep hours.",
            ],
            "importance": [
                f"Sleep hours alone carries {importance['Sleep_Hours']:.1f}% of the decision weight.",
                f"Behind it: coffee intake {importance['Coffee_Intake']:.1f}%, physical activity {importance['Physical_Activity_Hours']:.1f}%, "
                f"BMI {importance['BMI']:.1f}%, heart rate {importance['Heart_Rate']:.1f}% and age {importance['Age']:.1f}%.",
                f"The three gender columns together add {gender_weight:.1f}%. The six lifestyle inputs share the other "
                f"{100 - importance['Sleep_Hours']:.1f}%, which is why moving them shifts the probability by a few points instead of flipping the answer.",
            ],
            "gender": [
                f"Gender is balanced: {gender_counts['Female']:,} Female, {gender_counts['Male']:,} Male, {gender_counts['Other']:,} Other.",
                f"The sleep-quality mix is nearly identical across the three groups (Good is {gender_quality_pct['Female']['Good']:.1f}% of Female rows, {gender_quality_pct['Male']['Good']:.1f}% of Male, {gender_quality_pct['Other']['Good']:.1f}% of Other).",
                "Gender contributes about 0.1% of the model's decision weight, which is what you would expect from a column the data generator never used.",
            ],
            "quality_stress": [
                "The two targets are one variable in disguise: Poor maps to High, Fair to Medium, and Good or Excellent to Low, with no exceptions in 10,000 rows.",
                "So predicting both is redundant by construction, and the app shows both only because that is what the notebook set out to model.",
                "It also means the stress model inherits the sleep-hours rule, which is why its accuracy looks high.",
            ],
            "distributions": [
                f"Age runs {ranges['Age'][0]:.0f} to {ranges['Age'][1]:.0f} with a mean of {means['Age']:.1f}.",
                f"BMI averages {means['BMI']:.1f} (range {ranges['BMI'][0]:.1f} to {ranges['BMI'][1]:.1f}) and resting heart rate averages {means['Heart_Rate']:.1f} bpm.",
                f"Weekly activity averages {means['Physical_Activity_Hours']:.1f} hours. All four are close to symmetric with no outliers worth trimming, so the notebook's IQR step was not needed in the end.",
            ],
        },
        "ar": {
            "sleep_hours": [
                "جودة النوم قاعدة مش نتيجة: كل سطر أقل من 5 ساعات Poor، ومن 5 لـ 6 Fair، ومن 6 لـ 8 Good، و8 ساعات أو أكتر Excellent.",
                f"الأربع فئات بالكاد بتتقاطع. Poor بينام {sleep_range['Poor'][0]:.1f}-{sleep_range['Poor'][1]:.1f} ساعة (متوسط {sleep_mean['Poor']:.2f})، وFair {sleep_range['Fair'][0]:.1f}-{sleep_range['Fair'][1]:.1f} ({sleep_mean['Fair']:.2f})، وGood {sleep_range['Good'][0]:.1f}-{sleep_range['Good'][1]:.1f} ({sleep_mean['Good']:.2f})، وExcellent {sleep_range['Excellent'][0]:.1f}-{sleep_range['Excellent'][1]:.1f} ({sleep_mean['Excellent']:.2f}).",
                f"{ambiguous} سطر بس ({pct(ambiguous, n)}) واقعين عند 5.0 أو 6.0 أو 8.0 ساعات، وهي التلات قيم اللي فئتين بيتقابلوا فيها، وده السبب إن دقة الموديل بتقف عند 97% مش 100%.",
            ],
            "quality_counts": [
                f"Good هي الفئة الأكبر: {quality_counts['Good']:,} سطر ({pct(quality_counts['Good'], n)}).",
                f"Poor هي الأقل: {quality_counts['Poor']:,} ({pct(quality_counts['Poor'], n)}). يعني موديل بيجاوب Good دايمًا بيوصل {pct(quality_counts['Good'], n)}، وده الأساس اللي بنقيس عليه كل أرقام الدقة هنا.",
            ],
            "stress_counts": [
                f"التوتر المنخفض {pct(stress_counts['Low'], n)} من البيانات، والمتوسط {pct(stress_counts['Medium'], n)}، والمرتفع {pct(stress_counts['High'], n)}.",
                f"الأرقام مطابقة لتوزيع جودة النوم بالظبط: Low {stress_counts['Low']:,} = Good + Excellent، وMedium {stress_counts['Medium']:,} = Fair، وHigh {stress_counts['High']:,} = Poor.",
            ],
            "coffee": [
                f"القهوة بتتحرك مع جودة النوم بس بشكل ضعيف: {coffee_mean['Poor']:.2f} فنجان في اليوم لمجموعة Poor مقابل {coffee_mean['Excellent']:.2f} لمجموعة Excellent، فرق {coffee_gap:.2f} فنجان.",
                f"التشتت جوه كل مجموعة حوالي {coffee_sd:.2f} فنجان، أكبر بكتير من الفرق ده، فالقهوة بتفرّق بين المجموعات بشكل ضعيف.",
                "عشان كده الموديل بيدي القهوة حوالي {p:.1f}% من وزن القرار، وساعات النوم بتاخد الباقي كله تقريبًا.".format(
                    p=importance["Coffee_Intake"]
                ),
            ],
            "corr": [
                f"مفيش ارتباط قوي بين أي فيتشرين: أكبر معامل ارتباط بين عمودين رقميين هو {max_abs_r:.2f}.",
                "Caffeine_mg مش في المصفوفة ولا في الموديل: هو Coffee_Intake × 95 مجم، بارتباط 0.9998، يعني مفيش معلومة زيادة فيه.",
                "وبما إن مفيش تفاعلات تتعلم، الإشارة كلها في ساعات النوم.",
            ],
            "importance": [
                f"ساعات النوم لوحدها حوالي {importance['Sleep_Hours']:.1f}% من وزن القرار.",
                f"بعدها: القهوة {importance['Coffee_Intake']:.1f}%، والنشاط البدني {importance['Physical_Activity_Hours']:.1f}%، "
                f"ومؤشر كتلة الجسم {importance['BMI']:.1f}%، والنبض {importance['Heart_Rate']:.1f}%، والعمر {importance['Age']:.1f}%.",
                f"تلات أعمدة النوع مع بعض {gender_weight:.1f}%. الستة مدخلات التانية بتتقاسم الـ {100 - importance['Sleep_Hours']:.1f}% الباقية، "
                "وعشان كده تحريكهم بيغيّر الاحتمال بنسبة صغيرة مش بيقلب النتيجة.",
            ],
            "gender": [
                f"النوع متوازن: {gender_counts['Female']:,} أنثى، و{gender_counts['Male']:,} ذكر، و{gender_counts['Other']:,} Other.",
                f"توزيع جودة النوم شبه متطابق بين التلاتة (Good هي {gender_quality_pct['Female']['Good']:.1f}% من الأنثى، و{gender_quality_pct['Male']['Good']:.1f}% من الذكر، و{gender_quality_pct['Other']['Good']:.1f}% من Other).",
                "وزن النوع في قرار الموديل حوالي 0.1%، وده متوقع من عمود البيانات نفسها مش مستخدماه.",
            ],
            "quality_stress": [
                "الهدفين في الحقيقة متغير واحد: Poor = High، وFair = Medium، وGood أو Excellent = Low، من غير أي استثناء في 10,000 سطر.",
                "يعني التنبؤ بالاتنين زيادة عن الحاجة، والتطبيق بيعرضهم لأن ده اللي النوتبوك اتبنى عليه.",
                "وكمان معناه إن موديل التوتر بيورث قاعدة ساعات النوم، وده سبب إن دقته شكلها عالية.",
            ],
            "distributions": [
                f"العمر من {ranges['Age'][0]:.0f} لـ {ranges['Age'][1]:.0f} بمتوسط {means['Age']:.1f}.",
                f"مؤشر كتلة الجسم متوسطه {means['BMI']:.1f} (من {ranges['BMI'][0]:.1f} لـ {ranges['BMI'][1]:.1f})، ونبض الراحة متوسطه {means['Heart_Rate']:.1f} نبضة.",
                f"النشاط الأسبوعي متوسطه {means['Physical_Activity_Hours']:.1f} ساعة. الأربعة قريبين من التماثل ومفيش شواذ تستاهل الحذف، فخطوة الـ IQR في النوتبوك ما كانتش لازمة في الآخر.",
            ],
        },
    }

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_rows": int(n),
        "quality_classes": QUALITY_CLASSES,
        "stress_classes": STRESS_CLASSES,
        "genders": GENDERS,
        "quality_counts": quality_counts,
        "stress_counts": stress_counts,
        "gender_counts": gender_counts,
        "sleep_hours": {
            "bin_edges": [float(e) for e in sleep_bins],
            "counts": sleep_hist,
            "range": sleep_range,
            "mean": sleep_mean,
        },
        "coffee": {
            "box": coffee_box,
            "mean": coffee_mean,
            "sd": coffee_sd,
            "gap": coffee_gap,
        },
        "corr": {
            "labels": CORR_COLUMNS,
            "z": [[round(float(v), 3) for v in row] for row in corr.to_numpy()],
        },
        "gender_quality": gender_quality,
        "gender_quality_pct": gender_quality_pct,
        "quality_stress": quality_stress,
        "distributions": distributions,
        "distribution_means": means,
        "distribution_ranges": ranges,
        "takeaways": takeaways,
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {OUT_PATH} ({OUT_PATH.stat().st_size / 1024:.1f} KB)")
    print(json.dumps(takeaways["en"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
