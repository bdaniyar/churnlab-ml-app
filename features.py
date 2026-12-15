"""Raw CSV codes, observed bounds and Week 4 input preparation."""

from math import isfinite
from numbers import Real

import numpy as np
import pandas as pd

BOUNDS = {
    "Call Failure": (0, 36),
    "Complains": (0, 1),
    "Subscription Length": (3, 47),
    "Charge Amount": (0, 10),
    "Seconds of Use": (0, 17090),
    "Frequency of use": (0, 255),
    "Frequency of SMS": (0, 522),
    "Distinct Called Numbers": (0, 97),
    "Age Group": (1, 5),
    "Tariff Plan": (1, 2),
    "Status": (1, 2),
    "Customer Value": (0.0, 2165.28),
}
TARIFFS = {1: "Pay as you go", 2: "Contractual"}
STATUSES = {1: "Active", 2: "Non-active"}
AVERAGE = "Avg Seconds per Call"

# Rounded medians for the initial form. Examples are held-out UCI rows 687 and 1331.
DEFAULTS = dict(zip(BOUNDS, [6, 0, 35, 0, 3041, 55, 22, 21, 3, 1, 1, 232.52], strict=True))
LOW_RISK = dict(zip(BOUNDS, [8, 0, 36, 0, 2970, 54, 184, 26, 2, 1, 1, 964.08], strict=True))
HIGH_RISK = dict(zip(BOUNDS, [0, 1, 40, 0, 583, 11, 17, 8, 4, 1, 2, 57.35], strict=True))


def prepare_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Use the same column names, order, types and category labels at export and inference."""
    frame = raw[list(BOUNDS)].copy()
    calls = frame["Frequency of use"].replace(0, np.nan)
    frame[AVERAGE] = (frame["Seconds of Use"] / calls).fillna(0)
    frame["Tariff Plan"] = frame["Tariff Plan"].map(TARIFFS)
    frame["Status"] = frame["Status"].map(STATUSES)
    frame["Customer Value"] = frame["Customer Value"].astype(float)
    return frame


def customer_row(values: dict) -> pd.DataFrame:
    """Validate one complete customer before encoding or passing it to the pipeline."""
    if values.keys() != BOUNDS.keys():
        raise ValueError("Enter exactly the 12 customer inputs.")
    for name, (low, high) in BOUNDS.items():
        value = values[name]
        if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
            raise ValueError(f"Enter a number for {name}.")
        if not low <= value <= high:
            raise ValueError(f"{name} must be between {low} and {high}.")
        if name != "Customer Value" and not float(value).is_integer():
            raise ValueError(f"Enter a whole number for {name}.")
    return prepare_features(pd.DataFrame([values]))
