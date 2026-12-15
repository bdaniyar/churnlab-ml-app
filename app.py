"""ChurnLab Streamlit interface. All fitting lives in the offline export script."""

from base64 import b64encode
from pathlib import Path
import re

import joblib
import streamlit as st

from features import (
    AVERAGE,
    BOUNDS,
    DEFAULTS,
    HIGH_RISK,
    LOW_RISK,
    STATUSES,
    TARIFFS,
    customer_row,
)

ROOT = Path(__file__).resolve().parent
TITLE = "ChurnLab — Telecom Customer Churn Predictor"
st.set_page_config(page_title=TITLE, page_icon=ROOT / "assets" / "brand.svg", layout="wide")
st.html(ROOT / "assets" / "style.css")


@st.cache_resource
def load_model():
    model = joblib.load(ROOT / "model.joblib")
    if list(model.feature_names_in_) != [*BOUNDS, AVERAGE] or list(model.classes_) != [0, 1]:
        raise ValueError("Unexpected pipeline schema")
    return model


def image_uri(name, color=""):
    svg = (ROOT / "assets" / name).read_text().replace("currentColor", color)
    return "data:image/svg+xml;base64," + b64encode(svg.encode()).decode()


OPTIONS = {
    "Age Group": {n: f"Group {n}" for n in range(1, 6)},
    "Complains": {0: "No", 1: "Yes"},
    "Charge Amount": {n: f"Level {n}" for n in range(11)},
    "Tariff Plan": TARIFFS,
    "Status": STATUSES,
}


def fill(values):
    for field, value in values.items():
        st.session_state[field] = value if field in OPTIONS else str(value)


def number(name, label, *, help=None):
    low, high = BOUNDS[name]
    st.text_input(
        label,
        key=name,
        autocomplete="off",
        placeholder=f"{low}–{high}",
        help=help or f"Enter a whole number from {low:,} to {high:,}.",
    )


def choice(name, help=None):
    options = OPTIONS[name]
    st.selectbox(name, list(options), format_func=options.get, key=name, help=help)


def read_inputs():
    # Parse the visible text so a bad edit can never fall back to a previous numeric value.
    values = {name: st.session_state[name] for name in BOUNDS}
    for name, text in values.items():
        if name in OPTIONS:
            continue
        text = text.strip().replace(",", ".")
        if name == "Customer Value":
            if not re.fullmatch(r"-?[0-9]+(?:[.][0-9]{1,3})?", text):
                raise ValueError("Enter Customer Value as a number with up to three decimal places.")
            values[name] = float(text)
        else:
            if not re.fullmatch(r"-?[0-9]{1,10}", text):
                raise ValueError(f"Enter a whole number for {name}.")
            values[name] = int(text)
    return customer_row(values)


def inputs():
    with st.container(key="presets", horizontal=True, vertical_alignment="center", gap="small"):
        st.button(
            "Example 1 — Low-risk customer",
            icon=":material/trending_down:",
            on_click=fill,
            args=(LOW_RISK,),
        )
        st.button(
            "Example 2 — High-risk customer",
            icon=":material/trending_up:",
            on_click=fill,
            args=(HIGH_RISK,),
        )
        st.button(
            "Reset", icon=":material/restart_alt:", type="tertiary", on_click=fill, args=(DEFAULTS,)
        )

    with st.container(key="profile"):
        customer, feedback = st.columns([2, 1])
        with customer:
            st.markdown("#### :material/person: Customer information")
            group, value = st.columns(2)
            with group:
                choice("Age Group", help="Group 1 is the youngest and group 5 is the oldest.")
            with value:
                number(
                    "Customer Value",
                    "Customer Value",
                    help="Calculated score from 0 to 2,165.280. No currency unit is given.",
                )
        with feedback:
            st.markdown("#### :material/chat_bubble: Customer feedback")
            choice("Complains", help="Has the customer made a complaint?")

    with st.container(key="subscription"):
        st.markdown("#### :material/sim_card: Subscription information")
        length, charge, tariff, status = st.columns(4)
        with length:
            number(
                "Subscription Length",
                "Length (months)",
                help="Subscription length in months, from 3 to 47.",
            )
        with charge:
            choice("Charge Amount", help="Charge level from 0 (lowest) to 10 (highest in the CSV).")
        with tariff:
            choice("Tariff Plan")
        with status:
            choice("Status")

    with st.container(key="activity"):
        st.markdown("#### :material/phone_in_talk: Calling activity")
        calls, seconds, sms = st.columns(3)
        with calls:
            number("Frequency of use", "Frequency of use (calls)")
        with seconds:
            number("Seconds of Use", "Seconds of Use")
        with sms:
            number("Frequency of SMS", "Frequency of SMS", help="Total text messages, from 0 to 522.")
        failures, distinct, average = st.columns(3)
        with failures:
            number("Call Failure", "Call Failure", help="Total failed calls, from 0 to 36.")
        with distinct:
            number("Distinct Called Numbers", "Distinct Called Numbers")
        row = read_inputs()
        with average:
            st.html(
                f'<div class="average">Avg Seconds per Call'
                f"<div>{row.at[0, AVERAGE]:.2f} s <span>Auto</span></div></div>"
            )
    return row


def prediction(model, row):
    with st.container(key="prediction"):
        panel = st.container()
        run = st.button(
            "Predict",
            type="primary",
            width="stretch",
            disabled=row is None,
            icon=":material/arrow_forward:",
            icon_position="right",
        )
        if run and row is not None:
            churn = int(model.predict(row)[0])
            votes = round(float(model.predict_proba(row)[0, churn]) * 5)
            state = "churn" if churn else "stay"
            title = f"Customer is likely to {state}."
            action = "left" if churn else "stayed"
            detail = f"{votes} of 5 nearest neighbors {action}.<br>Each neighbor has one vote."
        elif row is None:
            state = "invalid"
            title = "Check your inputs"
            detail = "Correct the highlighted error to run a prediction."
        else:
            state = "ready"
            title = "Ready to predict"
            detail = "Enter the customer’s details or try an example, then select Predict."
        with panel:
            color = "#ffb581" if state == "churn" else "#62e5cd"
            graphic = image_uri("neighbors.svg", color)
            st.html(f"""
                <div class="outcome {state}" role="status" aria-live="polite">
                  <div class="eyebrow">Prediction</div>
                  <img class="neighbors" src="{graphic}" alt="">
                  <div class="verdict">{title}</div>
                  <div class="detail">{detail}</div>
                </div>
            """)


def about():
    with st.container(key="model_info", border=True):
        st.markdown("#### :material/analytics: Model performance")
        st.html("""
            <div class="scores">
              <div>Test accuracy<b>94.21%</b></div>
              <div>Test F1<b>0.8177</b></div>
              <div>Mean CV F1<b>0.8260</b></div>
            </div>
        """)
        with st.expander("About the Model"):
            st.markdown("""
**Binary classification** · K-Nearest Neighbors (k = 5).
The majority of the five closest training records determines the prediction. The vote share is not a calibrated probability.

**Iranian Churn Dataset** · 3,150 records, 2,850 after removing exact duplicates.
We trained on 2,280 records and tested on 570. For churn, test precision was **0.8043**
and recall was **0.8315**. KNN found 74 of the 89 customers who left.

**Why KNN?** The Decision Tree had a higher test F1 (0.8352). KNN had a higher
mean F1 across five training folds (0.8260 vs. 0.7967) and less variation
(standard deviation 0.0411 vs. 0.0539).

**Limits** · Three test rows matched training inputs. Without unique customer IDs,
we cannot verify independence. We also need to check that Status is known at prediction time.

[UCI Iranian Churn (2020)](https://doi.org/10.24432/C5JW3Z) ·
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The saved KNN includes transformed training records and labels.
            """)


try:
    pipeline = load_model()
except (OSError, ValueError, ImportError, EOFError):
    st.error("Unable to load the saved pipeline. Restore model.joblib and the pinned dependencies.")
    st.stop()

if "Age Group" not in st.session_state:
    fill(DEFAULTS)

st.html(f"""
    <div class="brandbar">
        <div class="wordmark">
          <img width="36" height="36" src="{image_uri("brand.svg")}" alt="">
          ChurnLab
        </div>
        <div class="model-state"><i></i> Model ready <span>KNN · k = 5</span></div>
    </div>
""")
st.title("Telecom Customer Churn Predictor", anchor=False)
st.markdown(
    "Use nine months of activity to predict whether a telecom customer will stay or leave by month 12."
)

with st.container(key="workspace"):
    form, results = st.columns([2.12, 1], gap="medium")
    with form, st.container(border=True, key="details"):
        try:
            customer = inputs()
        except ValueError as error:
            customer = None
            st.error(str(error))
    with results:
        prediction(pipeline, customer)
        about()

st.caption(
    "ChurnLab · Project 28     /     Educational prototype only. Do not use for business decisions."
)
