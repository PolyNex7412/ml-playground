import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ─── Shared dark layout defaults ──────────────────────────────────────────────
_BG       = "#0d1117"
_CARD_BG  = "#161b22"
_BORDER   = "#30363d"
_TEXT     = "#e6edf3"
_SUB_TEXT = "#8b949e"

_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor=_CARD_BG,
    plot_bgcolor=_CARD_BG,
    font=dict(color=_TEXT, family="sans-serif"),
    title_font=dict(size=14, color=_TEXT),
    margin=dict(l=16, r=16, t=44, b=16),
    hoverlabel=dict(bgcolor="#1c2333", font_color=_TEXT, bordercolor=_BORDER),
)

_PALETTE = ["#58a6ff", "#3fb950", "#f0883e", "#a371f7", "#f85149", "#79c0ff", "#56d364"]


def _apply(fig, height=None):
    fig.update_layout(**_LAYOUT)
    if height:
        fig.update_layout(height=height)
    fig.update_xaxes(gridcolor=_BORDER, zerolinecolor=_BORDER)
    fig.update_yaxes(gridcolor=_BORDER, zerolinecolor=_BORDER)
    return fig


# ─── Charts ───────────────────────────────────────────────────────────────────
def plot_target_distribution(y, task, class_names=None):
    if task == "classification":
        counts = y.value_counts().sort_index()
        labels = class_names if class_names else [str(i) for i in counts.index]
        fig = px.bar(x=labels, y=counts.values,
                     labels={"x": "クラス", "y": "サンプル数"},
                     color=labels, color_discrete_sequence=_PALETTE)
        fig.update_layout(showlegend=False)
    else:
        fig = px.histogram(y, nbins=30, color_discrete_sequence=["#58a6ff"])
        fig.update_traces(marker_line_color=_BORDER, marker_line_width=0.5)
    fig.update_layout(title="目的変数の分布")
    return _apply(fig, 340)


def plot_distribution(df, col):
    fig = px.histogram(df, x=col, marginal="box",
                       color_discrete_sequence=["#58a6ff"])
    fig.update_traces(marker_line_color=_BORDER, marker_line_width=0.5)
    fig.update_layout(title=f"{col} の分布")
    return _apply(fig, 400)


def plot_correlation(df):
    corr = df.corr()
    fig = px.imshow(corr, text_auto=".2f", aspect="auto",
                    color_continuous_scale="RdBu_r", zmin=-1, zmax=1)
    fig.update_layout(title="相関行列")
    return _apply(fig, 500)


def plot_metrics_comparison(results, task):
    rows = []
    for model_name, res in results.items():
        for metric, value in res["metrics"].items():
            rows.append({"モデル": model_name, "指標": metric, "値": value})
    df = pd.DataFrame(rows)

    fig = px.bar(df, x="指標", y="値", color="モデル", barmode="group",
                 text_auto=".3f", color_discrete_sequence=_PALETTE)
    fig.update_traces(textposition="outside", textfont_size=11)
    fig.update_layout(
        title="モデル比較（評価指標）",
        yaxis_range=[0, 1.1] if task == "classification" else None,
        legend=dict(bgcolor="#161b22", bordercolor=_BORDER, borderwidth=1),
    )
    return _apply(fig, 460)


def plot_confusion_matrix(cm, model_name, class_names=None):
    labels = class_names if class_names else [str(i) for i in range(len(cm))]
    fig = px.imshow(cm, text_auto=True, aspect="auto",
                    x=labels, y=labels,
                    labels={"x": "予測", "y": "実際"},
                    color_continuous_scale=[[0, "#0d1117"], [0.5, "#1f6feb"], [1, "#58a6ff"]])
    fig.update_layout(title=f"混同行列 — {model_name}", coloraxis_showscale=False)
    return _apply(fig, 360)


def plot_roc_curves(results):
    fig = go.Figure()
    fig.add_shape(type="line", x0=0, y0=0, x1=1, y1=1,
                  line=dict(dash="dash", color=_SUB_TEXT, width=1))
    for i, (name, res) in enumerate(results.items()):
        if "roc" in res:
            roc = res["roc"]
            fig.add_trace(go.Scatter(
                x=roc["fpr"], y=roc["tpr"],
                name=f"{name}  AUC={roc['auc']:.3f}",
                mode="lines",
                line=dict(color=_PALETTE[i % len(_PALETTE)], width=2),
            ))
    fig.update_layout(
        title="ROC 曲線",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        legend=dict(bgcolor="#161b22", bordercolor=_BORDER, borderwidth=1),
    )
    return _apply(fig, 460)


def plot_feature_importance(result, model_name, feature_names):
    importance = result.get("feature_importance")
    if importance is None:
        return None
    df = pd.DataFrame({"特徴量": feature_names, "重要度": importance})
    df = df.sort_values("重要度", ascending=True)
    fig = px.bar(df, x="重要度", y="特徴量", orientation="h",
                 color="重要度",
                 color_continuous_scale=[[0, "#1c2333"], [0.5, "#1f6feb"], [1, "#58a6ff"]])
    fig.update_layout(title=f"特徴量重要度 — {model_name}", coloraxis_showscale=False)
    return _apply(fig, max(340, len(feature_names) * 28))


def plot_residuals(result, model_name):
    y_test = result["y_test"]
    y_pred = result["y_pred"]
    residuals = y_test.values - y_pred

    fig = make_subplots(rows=1, cols=2,
                        subplot_titles=("予測値 vs 実測値", "残差プロット"))

    fig.add_trace(go.Scatter(
        x=y_test, y=y_pred, mode="markers",
        marker=dict(color="#58a6ff", opacity=0.55, size=6),
        name="データ点",
    ), row=1, col=1)
    lo = min(float(y_test.min()), float(y_pred.min()))
    hi = max(float(y_test.max()), float(y_pred.max()))
    fig.add_trace(go.Scatter(
        x=[lo, hi], y=[lo, hi], mode="lines",
        line=dict(dash="dash", color="#f85149", width=1.5),
        name="理想線",
    ), row=1, col=1)

    fig.add_trace(go.Scatter(
        x=y_pred, y=residuals, mode="markers",
        marker=dict(color="#3fb950", opacity=0.55, size=6),
        name="残差",
    ), row=1, col=2)
    fig.add_hline(y=0, line_dash="dash", line_color="#f85149", line_width=1.5, row=1, col=2)

    fig.update_xaxes(title_text="実測値", gridcolor=_BORDER, zerolinecolor=_BORDER, row=1, col=1)
    fig.update_yaxes(title_text="予測値", gridcolor=_BORDER, zerolinecolor=_BORDER, row=1, col=1)
    fig.update_xaxes(title_text="予測値", gridcolor=_BORDER, zerolinecolor=_BORDER, row=1, col=2)
    fig.update_yaxes(title_text="残差",   gridcolor=_BORDER, zerolinecolor=_BORDER, row=1, col=2)

    fig.update_layout(
        title=f"残差分析 — {model_name}",
        showlegend=False,
        **_LAYOUT,
        height=460,
    )
    return fig
