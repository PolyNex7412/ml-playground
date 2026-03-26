import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def plot_target_distribution(y, task, class_names=None):
    if task == "classification":
        counts = y.value_counts().sort_index()
        labels = class_names if class_names else [str(i) for i in counts.index]
        fig = px.bar(x=labels, y=counts.values, title="クラス分布",
                     labels={"x": "クラス", "y": "サンプル数"},
                     color=labels, color_discrete_sequence=px.colors.qualitative.Set2)
    else:
        fig = px.histogram(y, title="目的変数の分布", nbins=30,
                           color_discrete_sequence=["#636EFA"])
    fig.update_layout(height=350, showlegend=False)
    return fig


def plot_distribution(df, col):
    fig = px.histogram(df, x=col, marginal="box", title=f"{col} の分布",
                       color_discrete_sequence=["#636EFA"])
    fig.update_layout(height=400)
    return fig


def plot_correlation(df):
    corr = df.corr()
    fig = px.imshow(corr, text_auto=".2f", aspect="auto",
                    title="相関行列", color_continuous_scale="RdBu_r",
                    zmin=-1, zmax=1)
    fig.update_layout(height=500)
    return fig


def plot_metrics_comparison(results, task):
    rows = []
    for model_name, res in results.items():
        for metric, value in res["metrics"].items():
            rows.append({"モデル": model_name, "指標": metric, "値": value})
    df = pd.DataFrame(rows)

    fig = px.bar(df, x="指標", y="値", color="モデル", barmode="group",
                 title="モデル比較（評価指標）", text_auto=".3f",
                 color_discrete_sequence=px.colors.qualitative.Set1)
    fig.update_layout(height=450,
                      yaxis_range=[0, 1.05] if task == "classification" else None)
    fig.update_traces(textposition="outside")
    return fig


def plot_confusion_matrix(cm, model_name, class_names=None):
    labels = class_names if class_names else [str(i) for i in range(len(cm))]
    fig = px.imshow(cm, text_auto=True, aspect="auto",
                    x=labels, y=labels,
                    labels={"x": "予測", "y": "実際"},
                    title=f"混同行列 — {model_name}",
                    color_continuous_scale="Blues")
    fig.update_layout(height=380)
    return fig


def plot_roc_curves(results):
    fig = go.Figure()
    fig.add_shape(type="line", x0=0, y0=0, x1=1, y1=1,
                  line=dict(dash="dash", color="gray"))
    for name, res in results.items():
        if "roc" in res:
            roc = res["roc"]
            fig.add_trace(go.Scatter(
                x=roc["fpr"], y=roc["tpr"],
                name=f"{name} (AUC={roc['auc']:.3f})",
                mode="lines",
            ))
    fig.update_layout(
        title="ROC 曲線",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        height=450,
    )
    return fig


def plot_feature_importance(result, model_name, feature_names):
    importance = result.get("feature_importance")
    if importance is None:
        return None
    df = pd.DataFrame({"特徴量": feature_names, "重要度": importance})
    df = df.sort_values("重要度", ascending=True)
    fig = px.bar(df, x="重要度", y="特徴量", orientation="h",
                 title=f"特徴量重要度 — {model_name}",
                 color="重要度", color_continuous_scale="Blues")
    fig.update_layout(height=max(350, len(feature_names) * 28), coloraxis_showscale=False)
    return fig


def plot_residuals(result, model_name):
    y_test = result["y_test"]
    y_pred = result["y_pred"]
    residuals = y_test.values - y_pred

    fig = make_subplots(rows=1, cols=2,
                        subplot_titles=("予測値 vs 実測値", "残差プロット"))
    fig.add_trace(go.Scatter(x=y_test, y=y_pred, mode="markers",
                             marker=dict(opacity=0.5, color="#636EFA"),
                             name="データ点"), row=1, col=1)
    lo = min(float(y_test.min()), float(y_pred.min()))
    hi = max(float(y_test.max()), float(y_pred.max()))
    fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines",
                             line=dict(dash="dash", color="red"),
                             name="理想線"), row=1, col=1)

    fig.add_trace(go.Scatter(x=y_pred, y=residuals, mode="markers",
                             marker=dict(opacity=0.5, color="#EF553B"),
                             name="残差"), row=1, col=2)
    fig.add_hline(y=0, line_dash="dash", line_color="red", row=1, col=2)

    fig.update_xaxes(title_text="実測値", row=1, col=1)
    fig.update_yaxes(title_text="予測値", row=1, col=1)
    fig.update_xaxes(title_text="予測値", row=1, col=2)
    fig.update_yaxes(title_text="残差", row=1, col=2)
    fig.update_layout(title=f"残差分析 — {model_name}", height=450, showlegend=False)
    return fig
