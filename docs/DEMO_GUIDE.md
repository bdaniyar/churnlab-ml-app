# ChurnLab · Three-minute live demo

Show the app in a live browser. Everyone speaks. Read the quoted lines and use the other text as cues. Leave up to three more minutes for questions.

## 0:00–0:30 · Speaker 1 · Problem and dataset

Open [ChurnLab](https://churnlab-ml.streamlit.app/) and point to the title.

> What if a telecom company could spot customers who might leave? It could offer support early. We call leaving “churn.” Our app predicts whether a customer will stay or leave. We used the Iranian Churn Dataset from UCI. After removing 300 exact duplicates, we had 2,850 records.

## 0:30–1:00 · Speaker 2 · Model

Open **About the Model** and show the test results. Return to the form.

> We used K-Nearest Neighbors, or KNN. It finds the five most similar records in our training set. Each one gets a vote. If at least three of those customers left, the model predicts churn. On 570 test records, its accuracy was 94.21%. Its F1 score for churn was about 0.82.

## 1:00–2:00 · Speaker 2 · Live predictions

**1:00–1:30** Select **Example 1 — Low-risk customer**. Show the inputs, then click **Predict** and point to the result.

> This customer is active, made 54 calls and reported no complaints. The example fills in the form. When I click Predict, the app runs our saved model. The result says “Customer is likely to stay.” All five nearest neighbors stayed.

**1:30–2:00** Select **Example 2 — High-risk customer**. Show the changed inputs and click **Predict** again.

> This customer made only 11 calls, reported a complaint and has a non-active account. The result says “Customer is likely to churn.” All five neighbors left. Their votes show a pattern in the training data. We still cannot be sure what this customer will do.

## 2:00–3:00 · Speaker 3 · Strengths and limitations

Open **About the Model** again.

> How many customers who left did we find? KNN found 74 out of 89 in the test set. That is a strength. But it missed 15, and it also flagged 18 customers who stayed. Low activity alone can be misleading.
>
> Three test records had the same input values as training records. Without unique customer IDs, we cannot check if they were the same people. We also need to check when the company knows the account status. If it learns that too late, the model could be using future information. We would check both points before any business use.

## If the examiner chooses the values

Click **Reset**. Enter the requested values, check the units and click **Predict**. If a value is outside the allowed range, explain the range and ask for a valid value. Read the new result and explain the majority vote. A small change can leave the majority unchanged.

### Backup inputs

Use these values if you need to type both examples by hand.

| Input | Example 1 | Example 2 |
| --- | --- | --- |
| Age Group | 2 | 4 |
| Customer Value | 964.08 | 57.35 |
| Subscription Length (months) | 36 | 40 |
| Charge Amount (level) | 0 | 0 |
| Tariff Plan | Pay as you go | Pay as you go |
| Status | Active | Non-active |
| Call Failure | 8 | 0 |
| Seconds of Use | 2970 | 583 |
| Frequency of use (calls) | 54 | 11 |
| Frequency of SMS | 184 | 17 |
| Distinct Called Numbers | 26 | 8 |
| Complains | No | Yes |

The app calculates 55 seconds per call for Example 1 and 53 for Example 2.

## Quick answers

**What is the target?** `Churn` is a binary label. Zero means the customer stayed. One means the customer left.

**Why five neighbors?** We kept the original project setting. Five gives an odd number of votes, so the two classes cannot tie. We did not search for the best value of k.

**Why choose KNN over the Decision Tree?** The tree had a higher test F1 score (0.8352). KNN had a higher mean F1 across five validation folds (0.8260 versus 0.7967) and less variation. We chose it for those more consistent results.

**How did you test it?** We kept similar churn rates in both sets, with 2,280 training records and 570 test records. We split the training set into five parts and took turns using one for validation. We kept the test records separate.

**Why use F1?** Only about 16% of records show churn. Predicting “stay” every time would still give about 84% accuracy. F1 balances precision and recall.

**What do precision and recall mean?** Of 92 customers flagged for churn, 74 left (80.43% precision). Of 89 who left, we found 74 (83.15% recall).

**Why 12 inputs and 13 features?** The app divides total call seconds by the number of calls. It uses zero if there were no calls. We dropped Age because Age Group carries the same information here.

**Why scale the inputs?** KNN measures distance. Without scaling, a large number like total seconds could dominate a small one like age group. `StandardScaler` puts ten numerical and ordered features on similar scales.

**How do you handle categories?** `OneHotEncoder` turns Tariff Plan and Status into binary indicators. Complains is already a zero or one.

**What is a pipeline?** A `ColumnTransformer` applies the right steps to each column. A `Pipeline` connects it to KNN. Each validation round learns the transformations only from its training rows.

**What is serialization?** We saved the fitted pipeline in `model.joblib`. It includes the transformed training records and their labels. The app loads it with `joblib.load` and calls `predict` on one row. It never trains during a prediction.

**Do four votes for churn mean an 80% chance of leaving?** Four of five neighbors left. We have no evidence that exactly 80% of future customers with that vote will leave.

**How does deployment work?** Streamlit Community Cloud reads the public GitHub repository, installs the versions in `requirements.txt` and runs `app.py` with Python 3.12. The saved pipeline needs the same scikit-learn version used for export.

## Before the exam

- [ ] Open the public link on a phone without signing in. Run both examples and check the results.
- [ ] Submit the public app link in the teacher's assignment.
- [ ] Rehearse with all three speakers and a timer. Finish within three minutes and practice one custom input.
- [ ] Open the cloud app 15–30 minutes early to wake it up.
- [ ] Start the local backup in a second tab. If the internet fails, switch to that tab and continue live. Screenshots do not count.

From the project folder on the Mac, after the [one-time setup](../README.md), run

```sh
source .venv/bin/activate
streamlit run app.py
```

Open the local URL printed in Terminal and leave the process running throughout the demo.
