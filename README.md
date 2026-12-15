# ☕ Coffee & Health Predictor

Sleep quality and stress level predicted from coffee intake and lifestyle inputs, through one
scikit-learn pipeline, in a bilingual English / Arabic Streamlit app.

## What the app does

Two tabs, both in English and Arabic (with right-to-left layout):

- **Predict** — seven inputs (age, gender, coffee intake, sleep hours, BMI, resting heart rate,
  weekly physical activity), one press, two predictions: sleep quality (Poor / Fair / Good /
  Excellent) and stress level (Low / Medium / High), each with the full class probabilities.
- **Insights** — nine charts from the dataset's exploratory analysis, each with the numbers it
  actually shows: how sleep hours map onto the label, how the classes are distributed, coffee
  intake by sleep quality, the correlation matrix, the gender mix, the sleep-quality × stress-level
  crosstab, what the model leans on, and the distributions of the other inputs.
- **Model** — held-out scores against the majority-class baseline, the confusion matrix, feature
  importance, and what was left out of the model and why.

The app never reads the 750 KB CSV at runtime. It loads `models/coffee_health_pipeline.joblib`
(the trained pipeline) and `models/insights.json` (precomputed aggregates), so every interaction
is a lookup.

## Dataset

`data/synthetic_coffee_health_10000.csv` — 10,000 synthetic rows, 16 columns, no missing values
and no duplicate rows.

| Column | Used? | Why |
|---|---|---|
| Age, Coffee_Intake, Sleep_Hours, BMI, Heart_Rate, Physical_Activity_Hours | yes | the six numeric inputs |
| Gender | yes | one-hot encoded inside the pipeline |
| Sleep_Quality, Stress_Level | targets | predicted, never fed in as inputs |
| Caffeine_mg | no | equals Coffee_Intake × 95 mg (correlation 0.9998), so it adds nothing |
| Country, Occupation, Smoking, Alcohol_Consumption | no | dropped in the original notebook |
| Health_Issues | no | an outcome, not an input |
| ID | no | row identifier |

## Model

One artifact: a `Pipeline` holding a `ColumnTransformer` (numeric passthrough + one-hot gender)
and a `MultiOutputClassifier(RandomForestClassifier)` with two outputs.

Trained on 8,000 rows, scored on the 2,000 held out before training:

| Model | Target | Accuracy | Macro F1 | Majority-class baseline |
|---|---|---|---|---|
| Random forest (shipped) | Sleep quality | 97.00% | 0.9626 | 58.10% |
| Random forest (shipped) | Stress level | 97.95% | 0.9666 | 71.75% |
| Decision tree (comparison) | Sleep quality | 96.80% | 0.9611 | 58.10% |
| Decision tree (comparison) | Stress level | 97.80% | 0.9637 | 71.75% |

### Read those numbers with this in mind

The dataset is synthetic, and sleep quality in it is generated from sleep hours by a threshold
rule: under 5 hours is Poor, 5 to 6 Fair, 6 to 8 Good, 8 or more Excellent. Sleep hours therefore
carry 94.8% of the model's decision weight, and the high scores reflect how easy that rule is, not
that lifestyle data predicts sleep. The other six inputs move the probability by a few points.

Stress level is a function of sleep quality in this data (Poor → High, Fair → Medium,
Good or Excellent → Low), so the two predictions always move together. Both are modelled because
that is what the original project set out to predict.

## Project structure

```
coffee-health-predictor/
├── app.py                                  # the Streamlit app (English / Arabic)
├── train_model.py                          # trains the pipeline, writes models/metrics.json
├── build_insights.py                       # writes models/insights.json
├── requirements.txt                        # pinned
├── .streamlit/config.toml                  # coffee theme
├── models/
│   ├── coffee_health_pipeline.joblib       # the shipped pipeline
│   ├── metrics.json                        # held-out scores, confusion matrices, importances
│   └── insights.json                       # aggregates for the Insights tab
├── data/
│   └── synthetic_coffee_health_10000.csv
├── notebooks/
│   └── Final_Project_Coffee.ipynb          # the original exploration, kept as history
└── README.md
```

## Run it locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Retrain or rebuild the artifacts at any time:

```bash
python train_model.py     # models/coffee_health_pipeline.joblib + models/metrics.json
python build_insights.py  # models/insights.json
```

## Deploy on Streamlit Community Cloud

1. New app → repository `Mohammedzidanxx/coffee-health-predictor`, branch `main`, main file
   `app.py`.
2. Under advanced settings pick Python 3.12 (3.13 works too; every pinned package ships wheels
   for both).
3. Deploy, then put the live URL under the title of this README.

## History: the first version, replaced on 15 December 2026

This section is a record of what the project used to be, not a description of the current code.
The first version had three defects, all fixed in the rewrite this repository now holds:

- The app asked the user for `Sleep_Quality` and `Stress_Level` as inputs, which are the two
  targets, so the form collected the answers instead of predicting them.
- Its feature names did not match the trained model: `Physical_Activity` instead of
  `Physical_Activity_Hours`, Arabic gender values that never matched the `Gender_Male` /
  `Gender_Other` columns, and `Coffee_Intake`, `Caffeine_mg` and `Heart_Rate` filled with zeros.
- The model predicts two labels, but the app treated one prediction as a single class, so the
  prediction and the probability chart both raised errors on every press.

The two model files were also trained under a different scikit-learn version and the requirements
were unpinned. None of that is in the current code.

## License

Open source, for learning and portfolio use.
