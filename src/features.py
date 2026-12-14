"""Input preparation for the models (step 4), decided 2026-12-12.

Every rule is learned in fit() from the rows passed to it (a fold's training years) and only applied
in transform(), so later years never shape the inputs. Two modes:

  linear  logistic regression: log budget, month as categories, values capped at the fit rows'
          1st / 99th percentiles, then continuous columns standardized (0/1 columns stay 0/1); reference levels dropped (English, January,
          first season).
  tree    Random Forest and LightGBM: raw scale, month as a number, no capping or scaling.

Both modes: countries with at least `min_count` fit films get a yes/no column, the rest count as
"other"; languages the same; missing values filled with the fit median plus a missing marker;
constant columns, the raw studio count (its log stays) and missing markers that repeat an earlier
marker exactly (e.g. cast and actor1 are missing for the same films) dropped.
The franchise flag is not an input (decided 2026-12-12; paper 3.4 "where reliably available").
"""
import re

import numpy as np
import pandas as pd

TEXT = ("production_countries", "original_language", "release_season")
DROP = ("studio_max_prior", "sequel_title_rule")
MONEY = "budget_2022usd"


def _slug(s):
    return re.sub(r"[^a-z0-9]+", "_", str(s).lower()).strip("_")


def _countries(col):
    return col.fillna("").map(lambda s: [c.strip() for c in s.split(",") if c.strip()])


class Prep:
    def __init__(self, kind="tree", min_count=30, cap_q=0.99):
        assert kind in ("linear", "tree")
        self.kind, self.min_count, self.cap_q = kind, min_count, cap_q

    # ---------- learned from the fit rows ----------
    def fit(self, df):
        lists = _countries(df.production_countries)
        counts = lists.explode().value_counts()
        self.countries_ = sorted(c for c, k in counts.items() if k >= self.min_count
                                 and c != "United States of America")        # country_us already exists
        lang = df.original_language.value_counts()
        self.languages_ = sorted(l for l, k in lang.items() if k >= self.min_count)
        self.seasons_ = sorted(df.release_season.dropna().unique()) if "release_season" in df.columns else []

        X = self._expand(df)
        self.fill_ = {c: float(X[c].median()) for c in X.columns if X[c].isna().any()}
        X = self._impute(X)
        keep = ("country_other", "lang_other")                 # later years can bring unseen values
        const = [c for c in X.columns if X[c].nunique() < 2 and c not in keep]
        X = X.drop(columns=const)
        marks = [c for c in X.columns if c.endswith("_missing") and c != "genres_missing"]
        self.dropped_ = list(const) + [c for c, dup in zip(marks, X[marks].T.duplicated()) if dup]
        X = X.drop(columns=[c for c in self.dropped_ if c in X.columns])

        self.clip_, self.center_, self.scale_ = {}, {}, {}
        if self.kind == "linear":
            cont = [c for c in X.columns if X[c].nunique() > 2]
            for c in cont:
                lo, hi = X[c].quantile([1 - self.cap_q, self.cap_q])
                self.clip_[c] = (float(lo), float(hi))
                X[c] = X[c].clip(lo, hi)
            self.center_ = X[cont].mean().to_dict()                      # 0/1 columns stay 0/1
            self.scale_ = X[cont].std(ddof=0).replace(0, 1).to_dict()
        self.columns_ = list(X.columns)
        return self

    # ---------- applied to any rows ----------
    def transform(self, df):
        X = self._impute(self._expand(df))
        X = X.reindex(columns=self.columns_, fill_value=0)
        if self.kind == "linear":
            for c, (lo, hi) in self.clip_.items():
                X[c] = X[c].clip(lo, hi)
            for c in self.center_:
                X[c] = (X[c] - self.center_[c]) / self.scale_[c]
        return X[self.columns_].astype(float)

    def fit_transform(self, df):
        return self.fit(df).transform(df)

    # ---------- helpers ----------
    def _expand(self, df):
        X = df.drop(columns=[c for c in (*TEXT, *DROP) if c in df.columns]).copy()
        lists = _countries(df.production_countries)
        for c in self.countries_:
            X[f"country_{_slug(c)}"] = lists.map(lambda l, c=c: int(c in l))
        known = set(self.countries_) | {"United States of America"}
        X["country_other"] = lists.map(lambda l: int(any(c not in known for c in l)))
        lang = df.original_language.where(df.original_language.isin(self.languages_), "other")
        langs = [l for l in self.languages_ if not (self.kind == "linear" and l == "en")] + ["other"]
        for l in langs:
            X[f"lang_{_slug(l)}"] = (lang == l).astype(int)
        seasons = self.seasons_[1:] if self.kind == "linear" else self.seasons_
        for s in seasons:
            X[f"season_{_slug(s)}"] = (df.release_season == s).astype(int)
        if self.kind == "linear":                     # month, season or budget may be absent (ablation)
            if "release_month" in df.columns:
                for mth in range(2, 13):
                    X[f"month_{mth}"] = (df.release_month == mth).astype(int)
                X = X.drop(columns="release_month")
            if MONEY in X.columns:
                X[MONEY] = np.log(X[MONEY])
        return X

    def _impute(self, X):
        X = X.copy()
        for c, v in self.fill_.items():
            X[f"{c}_missing"] = X[c].isna().astype(int)
            X[c] = X[c].fillna(v)
        return X
