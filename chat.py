"""Dataset-grounded conversational query engine.

This is a deterministic intent parser, NOT a large language model. It answers
strictly from the uploaded DataFrame, which guarantees it "never uses outside
knowledge" and runs with zero API keys or network access. It recognises intents
such as summarise, highest/lowest, average, compare, correlate and chart.
"""
from __future__ import annotations

import re
from difflib import get_close_matches
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.express as px

from .analytics import PALETTE


def _match_column(token: str, columns: List[str]) -> Optional[str]:
    token = token.strip().lower()
    lower_map = {c.lower(): c for c in columns}
    if token in lower_map:
        return lower_map[token]
    # substring containment
    for c in columns:
        if token and (token in c.lower() or c.lower() in token):
            return c
    hit = get_close_matches(token, list(lower_map.keys()), n=1, cutoff=0.7)
    return lower_map[hit[0]] if hit else None


def _find_columns(text: str, columns: List[str]) -> List[str]:
    found = []

    def norm(s: str) -> str:
        return re.sub(r"[\s_\-]+", " ", s.lower()).strip()

    low = norm(text)
    for c in sorted(columns, key=len, reverse=True):
        if norm(c) in low and c not in found:
            found.append(c)
    return found


def answer_question(df: pd.DataFrame, question: str) -> Dict:
    """Return {'text': str, 'table': DataFrame|None, 'figure': fig|None}."""
    q = question.lower().strip()
    cols = list(df.columns)
    num_cols = df.select_dtypes(include=np.number).columns.tolist()
    cat_cols = [c for c in cols if c not in num_cols]
    mentioned = _find_columns(question, cols)

    def out(text, table=None, figure=None):
        return {"text": text, "table": table, "figure": figure}

    # --- summarise / describe ---
    if any(k in q for k in ["summar", "overview", "describe the data", "tell me about"]):
        txt = (
            f"The dataset has {len(df):,} rows and {len(cols)} columns "
            f"({len(num_cols)} numeric, {len(cat_cols)} categorical). "
            f"Missing values: {int(df.isna().sum().sum()):,}. "
            f"Numeric columns: {', '.join(num_cols[:8])}"
            + ("…" if len(num_cols) > 8 else "") + "."
        )
        return out(txt, table=df.describe(include="all").T.reset_index())

    # --- correlation ---
    if "correlat" in q:
        if len(mentioned) >= 2 and all(c in num_cols for c in mentioned[:2]):
            a, b = mentioned[0], mentioned[1]
            r = df[[a, b]].corr().iloc[0, 1]
            strength = (
                "strong" if abs(r) > 0.6 else "moderate" if abs(r) > 0.3 else "weak"
            )
            direction = "positive" if r >= 0 else "negative"
            return out(
                f"The correlation between '{a}' and '{b}' is {r:.2f}, "
                f"a {strength} {direction} relationship."
            )
        if len(num_cols) >= 2:
            corr = df[num_cols].corr()
            fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r",
                            zmin=-1, zmax=1, title="Correlation matrix")
            return out("Here is the correlation matrix for all numeric columns.", figure=fig)
        return out("I need at least two numeric columns to compute a correlation.")

    # --- highest / lowest / top ---
    if any(k in q for k in ["highest", "largest", "top", "maximum", "most", "best"]):
        return _ranking(df, question, cols, num_cols, cat_cols, ascending=False, out=out)
    if any(k in q for k in ["lowest", "smallest", "bottom", "minimum", "least", "worst"]):
        return _ranking(df, question, cols, num_cols, cat_cols, ascending=True, out=out)

    # --- average / mean ---
    if any(k in q for k in ["average", "mean", "median"]):
        target = next((c for c in mentioned if c in num_cols), None)
        agg = "median" if "median" in q else "mean"
        if target is None:
            return out(
                "Tell me which numeric column to average. Available: "
                + ", ".join(num_cols[:10]) + "."
            )
        group = next((c for c in mentioned if c in cat_cols), None)
        if group:
            tbl = df.groupby(group)[target].agg(agg).round(3).sort_values(
                ascending=False).reset_index()
            return out(f"The {agg} of '{target}' by '{group}':", table=tbl)
        val = getattr(df[target], agg)()
        return out(f"The {agg} of '{target}' is {val:.3f}.")

    # --- compare ---
    if "compare" in q or " vs " in q or "versus" in q:
        group = next((c for c in mentioned if c in cat_cols), None)
        metric = next((c for c in mentioned if c in num_cols), None)
        if group and metric:
            tbl = df.groupby(group)[metric].agg(["mean", "count"]).round(3).reset_index()
            fig = px.bar(tbl, x=group, y="mean", color=group,
                         color_discrete_sequence=PALETTE,
                         title=f"Mean {metric} by {group}")
            return out(f"Comparison of '{metric}' across '{group}':", table=tbl, figure=fig)
        if group:
            tbl = df[group].value_counts().reset_index()
            tbl.columns = [group, "count"]
            return out(f"Counts by '{group}':", table=tbl)
        return out("To compare, name a category column and (optionally) a numeric metric.")

    # --- chart generation ---
    if any(k in q for k in ["chart", "plot", "graph", "visuali", "histogram", "bar "]):
        return _chart(df, question, cols, num_cols, cat_cols, out)

    # --- count / how many ---
    if any(k in q for k in ["how many", "count", "number of"]):
        if mentioned and mentioned[0] in cat_cols:
            tbl = df[mentioned[0]].value_counts().reset_index()
            tbl.columns = [mentioned[0], "count"]
            return out(f"Counts for '{mentioned[0]}':", table=tbl)
        return out(f"The dataset contains {len(df):,} rows.")

    # --- fallback ---
    return out(
        "I can only answer from the uploaded dataset. Try asking things like: "
        "'summarise the data', 'which group has the highest <column>', "
        "'average <column> by <category>', 'compare <metric> across <category>', "
        "'correlation between <a> and <b>', or 'bar chart of <column>'."
    )


def _ranking(df, question, cols, num_cols, cat_cols, ascending, out):
    mentioned = _find_columns(question, cols)
    metric = next((c for c in mentioned if c in num_cols), None)
    group = next((c for c in mentioned if c in cat_cols), None)
    if metric and group:
        g = df.groupby(group)[metric].mean().sort_values(ascending=ascending)
        who, val = g.index[0], g.iloc[0]
        word = "lowest" if ascending else "highest"
        tbl = g.reset_index().rename(columns={metric: f"mean_{metric}"}).round(3)
        return out(
            f"'{who}' has the {word} average '{metric}' ({val:.3f}).",
            table=tbl.head(10),
        )
    if metric:
        idx = df[metric].idxmin() if ascending else df[metric].idxmax()
        word = "minimum" if ascending else "maximum"
        return out(
            f"The {word} '{metric}' is {df[metric].loc[idx]:.3f} (row index {idx})."
        )
    if group:
        vc = df[group].value_counts(ascending=ascending)
        word = "least" if ascending else "most"
        return out(f"'{vc.index[0]}' is the {word} common '{group}' ({vc.iloc[0]} rows).")
    return out("Name a numeric column (and optionally a category) to rank by.")


def _chart(df, question, cols, num_cols, cat_cols, out):
    mentioned = _find_columns(question, cols)
    if not mentioned:
        return out("Which column should I chart? Mention a column name.")
    col = mentioned[0]
    if col in num_cols:
        second = next((c for c in mentioned[1:] if c in cat_cols), None)
        if second:
            tbl = df.groupby(second)[col].mean().reset_index()
            fig = px.bar(tbl, x=second, y=col, color=second,
                         color_discrete_sequence=PALETTE,
                         title=f"Mean {col} by {second}")
        else:
            fig = px.histogram(df, x=col, nbins=30,
                               color_discrete_sequence=[PALETTE[0]],
                               title=f"Distribution of {col}")
    else:
        vc = df[col].value_counts().head(20)
        fig = px.bar(x=vc.index, y=vc.values,
                     color=vc.values, color_continuous_scale="Viridis",
                     labels={"x": col, "y": "count"}, title=f"Counts of {col}")
        fig.update_layout(coloraxis_showscale=False)
    return out(f"Here is a chart for '{col}'.", figure=fig)
