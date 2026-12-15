# ChurnLab — Telecom Customer Churn Predictor

[**Open the live app**](https://churnlab-ml.streamlit.app/) · Project 28 · Binary classification · Streamlit

Will a telecom customer stay or leave? ChurnLab uses nine months of activity to predict the customer's churn label at the end of month 12. The two possible outcomes are **Stayed (0)** and **Churned (1)**.

Choose **Example 1 — Low-risk customer** or **Example 2 — High-risk customer**, then select **Predict**. The examples fill in the 12 fields. The saved model makes the decision. Change any field to clear the result, or select **Reset** to restore the starting values.

| Example | Calls | Complains | Status | Mean call length | Verified result |
| --- | ---: | --- | --- | ---: | --- |
| 1 | 54 | No | Active | 55 s | Likely to stay |
| 2 | 11 | Yes | Non-active | 53 s | Likely to churn |

The [three-minute demo guide](docs/DEMO_GUIDE.md) includes the full inputs, speaking parts, a checklist and short answers to common questions.

## Run locally

Use Python **3.12**. The repository includes the fitted pipeline, artwork and styles. The app runs without an account, API keys, a CSV file or a training step.

```sh
git clone https://github.com/bdaniyar/churnlab-ml-app.git
cd churnlab-ml-app
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

Open [localhost:8501](http://localhost:8501) or the local address printed by Streamlit. For the offline Mac backup, complete installation while online. On exam day, run these commands from the project folder and leave Terminal open.

```sh
source .venv/bin/activate
streamlit run app.py
```

## Data and inputs

The [UCI Iranian Churn Dataset](https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset) contains 3,150 records from an Iranian telecom company. We removed 300 exact duplicate rows, including the target in the comparison. The remaining 2,850 records include 446 churn cases (15.65%). No values were missing.

The form accepts the ranges observed in the original CSV. Use whole numbers for counts and months. Customer Value accepts a decimal point or comma and up to three decimal places. Enter values without thousands separators.

| Input | Meaning and accepted values |
| --- | --- |
| Age Group | 1 (youngest) to 5 (oldest) |
| Customer Value | Calculated score from 0 to 2165.280. UCI gives no currency unit. |
| Subscription Length | 3–47 months |
| Charge Amount | Level 0–10. Seven CSV rows use 10 even though the UCI description ends at 9. |
| Tariff Plan | Pay as you go or Contractual |
| Status | Active or Non-active |
| Call Failure | 0–36 failed calls |
| Seconds of Use | 0–17,090 seconds in total |
| Frequency of use | 0–255 calls |
| Frequency of SMS | 0–522 messages |
| Distinct Called Numbers | 0–97 different numbers |
| Complains | No (0) or Yes (1) |

### From inputs to a prediction

1. `features.py` normalizes the category codes and creates **Avg Seconds per Call** from total seconds divided by call count. Zero calls gives zero. The display rounds to two places. The model receives the full value. Age duplicates information in Age Group, so we leave it out.
2. The original split used stratification by Churn, an 80/20 ratio and seed 42. We fitted the model on 2,280 rows and kept 570 for testing.
3. A `ColumnTransformer` standardizes ten numeric and ordinal features, passes Complains through unchanged and applies `OneHotEncoder(drop="if_binary", handle_unknown="ignore")` to Tariff Plan and Status. Each validation fold fits its own preprocessing on its training portion.
4. `app.py` caches the full `Pipeline` loaded from `model.joblib`. It calls `predict` with one row of 13 named features. The majority of the five nearest training records decides the class. The displayed count comes from `predict_proba` and represents neighbor votes. It does not estimate a calibrated chance of churn.

## Evaluation and model selection

We used F1 for churn because a model that always predicts stay already gets 84.39% test accuracy. Cross-validation used five stratified folds on the training set with shuffling and seed 42.

| Week 4 model | Test accuracy | Precision | Recall | Test F1 | Mean CV F1 | CV F1 std. dev. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.9035 | 0.8269 | 0.4831 | 0.6099 | 0.5858 | 0.0281 |
| **KNN, k = 5** | **0.9421** | **0.8043** | **0.8315** | **0.8177** | **0.8260** | **0.0411** |
| Decision Tree | 0.9474 | 0.8172 | 0.8539 | 0.8352 | 0.7967 | 0.0539 |

The Decision Tree had the best test F1 on this split. We selected KNN for its higher mean validation F1 and smaller variation across folds. The tree's training F1 of 0.9858 also suggested overfitting. We kept the original five neighbors.

KNN correctly classified 537 of 570 test records. It detected 74 of 89 churn cases, missed 15 and incorrectly flagged 18 customers who stayed. Precision, recall and F1 refer to the churn class. These results describe the dataset as a whole.

### Reproduce and test

```sh
python -m unittest discover -s tests -v
```

The suite checks the fitted pipeline, field bounds, invalid edits, zero calls, both presets, manual input, reset and repeated predictions. Streamlit tests block calls to fit. Tests requiring the original CSV skip automatically on a public checkout.

To rebuild the artifact, download the [UCI archive](https://archive.ics.uci.edu/static/public/563/iranian+churn+dataset.zip) and place the unmodified `Customer Churn.csv` inside the ignored `local/` directory. Preserve its row order. Then run

```sh
python -m scripts.export_model
python -m unittest discover -s tests -v
```

The export script prints metrics and checks the 570 test labels against a SHA-256 digest from the original Week 4 notebook. It checks the serialized copy against the fitted pipeline before replacing the file. The tests also check the original neighbor vote counts. The notebook used Python 3.14.6. Export on Python 3.12.13 with the pinned NumPy, pandas, scikit-learn, SciPy and joblib versions reproduced all test labels, vote counts and reported KNN metrics. Only load trusted joblib files.

## Streamlit Community Cloud

The [public deployment](https://churnlab-ml.streamlit.app/) follows the `main` branch. To create a fresh deployment, follow these steps.

1. Sign in at [share.streamlit.io](https://share.streamlit.io/) with GitHub and choose **Create app** and **Deploy from repo**.
2. Select **Paste GitHub URL** and enter `https://github.com/bdaniyar/churnlab-ml-app/blob/main/app.py`. This points to the main branch and the app entrypoint.
3. In **Advanced settings**, select **Python 3.12**, save and choose **Deploy**. No secrets are needed.
4. Confirm the app is public. Open the generated link in a signed-out browser and on a phone. Run both examples before submitting the link. Open the app 15–30 minutes before the live demo in case it needs to wake up.

See the [official Streamlit deployment instructions](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy).

## Limitations

This educational prototype is unsuitable for automated business decisions. Fourteen repeated feature rows remained after cleaning. Three test records exactly matched training inputs. Without unique customer IDs we cannot verify customer-level independence. Before practical use, check that Status is available by the prediction date to avoid using future information. The results come from one dataset and need independent validation.

## Data attribution

[Iranian Churn](https://doi.org/10.24432/C5JW3Z) [Dataset]. (2020). UCI Machine Learning Repository. Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The two examples come from the public dataset. The fitted KNN in `model.joblib` retains 2,280 transformed training observations and their labels. Changes include duplicate removal, dropping Age, deriving mean call length, encoding categories and scaling numerical and ordinal values. The underlying data remain under CC BY 4.0. The raw CSV and course files stay outside Git.
