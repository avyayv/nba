"""Predict first same-team appearance in the next 20 team games after an injury DNP.

Each game has a conditional return probability (hazard). A regularized additive
logistic model pools rare injuries rather than estimating independent curves.
Only the first observed report supplies features. No effect on box AvPM.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder

HORIZON = 20


def features(rows, kind):
    x = pd.DataFrame({"time": pd.cut(rows.game, [0, 1, 2, 3, 5, 10, 20], labels=False).astype(str)})
    if kind == "legacy":
        x["family"] = rows.family
    elif kind == "medical":
        for col in ["pathology", "region", "subtype", "procedure"]:
            x[col] = rows[col].astype(str)
    elif kind != "pooled":
        raise ValueError(kind)
    return x


class ReturnCurve:
    def __init__(self, kind):
        self.kind = kind
        self.encoder = OneHotEncoder(handle_unknown="ignore")
        self.model = LogisticRegression(C=1, max_iter=500, tol=1e-7)

    def fit(self, spells):
        spells = spells.reset_index(drop=True)
        risk = spells.loc[spells.index.repeat(spells.followup)].copy()
        risk["game"] = risk.groupby(level=0).cumcount() + 1
        observed = risk.game == risk.event
        self.model.fit(self.encoder.fit_transform(features(risk, self.kind)), observed)
        return self

    def predict(self, spells):
        spells = spells.reset_index(drop=True)
        rows = spells.loc[spells.index.repeat(HORIZON)].copy()
        rows["game"] = np.tile(np.arange(1, HORIZON + 1), len(spells))
        hazard = self.model.predict_proba(self.encoder.transform(features(rows, self.kind)))[:, 1]
        return 1 - np.cumprod(1 - hazard.reshape(-1, HORIZON), axis=1)
