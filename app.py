import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import streamlit as st
import pandas as pd
import numpy as np

from utils.data_loader import SAMPLE_DATASETS, load_sample, load_csv
from utils.model_trainer import CLASSIFICATION_MODELS, REGRESSION_MODELS, train_models
from utils.visualizations import (
    plot_distribution, plot_correlation, plot_metrics_comparison,
    plot_confusion_matrix, plot_roc_curves, plot_feature_importance,
    plot_residuals, plot_target_distribution,
)

# ─── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(page_title="ML Model Playground", page_icon="🤖", layout="wide")

st.title("🤖 ML Model Playground")
st.caption("複数の機械学習モデルを比較・評価するインタラクティブツール")

# ─── Sidebar: data loading ────────────────────────────────────────────────────
with st.sidebar:
    st.header("📂 データ読み込み")
    data_source = st.radio("データソース", ["サンプルデータ", "CSV アップロード"])

    if data_source == "サンプルデータ":
        dataset_label = st.selectbox("データセット", list(SAMPLE_DATASETS.keys()))
        if st.button("読み込む", type="primary", use_container_width=True):
            key = SAMPLE_DATASETS[dataset_label]
            X, y, task_type, target_names = load_sample(key)
            st.session_state.update(
                X=X, y=y, task_type=task_type,
                target_names=target_names,
                feature_names=list(X.columns),
                results=None,
            )
            st.success(f"完了！ タスク: {'分類' if task_type == 'classification' else '回帰'}")
    else:
        uploaded = st.file_uploader("CSV ファイル", type=["csv"])
        if uploaded:
            df, cols = load_csv(uploaded)
            target_col = st.selectbox("目的変数の列", cols)
            task_override = st.radio("タスク種別", ["classification", "regression"],
                                     format_func=lambda x: "分類" if x == "classification" else "回帰")
            if st.button("確定", type="primary", use_container_width=True):
                X = df.drop(columns=[target_col]).select_dtypes(include=[np.number])
                y = df[target_col]
                st.session_state.update(
                    X=X, y=y, task_type=task_override,
                    target_names=None,
                    feature_names=list(X.columns),
                    results=None,
                )
                st.success("完了！")

    # Show current state
    if "X" in st.session_state:
        st.divider()
        st.caption(f"📋 {st.session_state['X'].shape[0]} 行 × {st.session_state['X'].shape[1]} 列")
        task = st.session_state["task_type"]
        st.caption(f"🎯 タスク: {'分類' if task == 'classification' else '回帰'}")
        if st.session_state.get("results"):
            st.caption(f"✅ 学習済み: {len(st.session_state['results'])} モデル")

# ─── Main tabs ────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs(["📊 データ", "⚙️ 前処理・モデル設定", "🚀 学習", "📈 結果"])

# ── Tab 1: Data ────────────────────────────────────────────────────────────────
with tab1:
    if "X" not in st.session_state:
        st.info("👈 サイドバーからデータを読み込んでください")
        st.stop()

    X = st.session_state["X"]
    y = st.session_state["y"]
    task = st.session_state["task_type"]
    target_names = st.session_state.get("target_names")

    c1, c2, c3 = st.columns(3)
    c1.metric("サンプル数", X.shape[0])
    c2.metric("特徴量数", X.shape[1])
    c3.metric("タスク", "分類" if task == "classification" else "回帰")

    st.subheader("データプレビュー")
    st.dataframe(pd.concat([X, y], axis=1).head(10), use_container_width=True)

    cl, cr = st.columns(2)
    with cl:
        st.subheader("基本統計量")
        st.dataframe(X.describe(), use_container_width=True)
    with cr:
        st.subheader("目的変数の分布")
        st.plotly_chart(plot_target_distribution(y, task, target_names), use_container_width=True)

    st.subheader("特徴量の分布")
    feat = st.selectbox("特徴量を選択", X.columns.tolist())
    st.plotly_chart(plot_distribution(X, feat), use_container_width=True)

    st.subheader("相関行列")
    st.plotly_chart(plot_correlation(X), use_container_width=True)

# ── Tab 2: Preprocessing & Model Config ───────────────────────────────────────
with tab2:
    if "X" not in st.session_state:
        st.info("👈 先にデータを読み込んでください")
        st.stop()

    X = st.session_state["X"]
    task = st.session_state["task_type"]
    model_dict = CLASSIFICATION_MODELS if task == "classification" else REGRESSION_MODELS

    col_l, col_r = st.columns(2)

    with col_l:
        st.subheader("⚙️ 前処理")

        selected_features = st.multiselect(
            "使用する特徴量",
            options=list(X.columns),
            default=list(X.columns),
        )
        st.session_state["selected_features"] = selected_features

        scaler_name = st.selectbox("スケーリング手法", ["なし", "StandardScaler", "MinMaxScaler"])
        st.session_state["scaler_name"] = scaler_name

        test_size = st.slider("テストデータ割合", 0.1, 0.5, 0.2, 0.05,
                              format="%.0f%%",
                              help="学習・テストの分割比率")
        st.session_state["test_size"] = test_size

    with col_r:
        st.subheader("🤖 モデル選択")

        selected_models = st.multiselect(
            "学習するモデル",
            options=list(model_dict.keys()),
            default=list(model_dict.keys())[:3],
        )
        st.session_state["selected_models"] = selected_models

        st.subheader("🔧 ハイパーパラメータ")
        model_params = {}

        for mn in selected_models:
            with st.expander(mn, expanded=False):
                p = {}
                if mn == "Logistic Regression":
                    p["C"] = st.slider("C（正則化の逆数）", 0.01, 10.0, 1.0, key=f"lr_c")
                    p["max_iter"] = 1000
                elif mn == "Ridge":
                    p["alpha"] = st.slider("alpha（正則化強度）", 0.01, 10.0, 1.0, key=f"ridge_a")
                elif mn == "Lasso":
                    p["alpha"] = st.slider("alpha（正則化強度）", 0.001, 5.0, 0.1, key=f"lasso_a")
                elif mn == "Decision Tree":
                    p["max_depth"] = st.slider("max_depth", 1, 20, 5, key=f"dt_d")
                    p["min_samples_split"] = st.slider("min_samples_split", 2, 20, 2, key=f"dt_ms")
                elif mn == "Random Forest":
                    p["n_estimators"] = st.slider("n_estimators", 10, 300, 100, step=10, key=f"rf_n")
                    p["max_depth"] = st.slider("max_depth", 1, 20, 5, key=f"rf_d")
                elif mn in ("SVM", "SVR"):
                    p["C"] = st.slider("C", 0.01, 10.0, 1.0, key=f"svm_c_{mn}")
                    p["kernel"] = st.selectbox("kernel", ["rbf", "linear", "poly"], key=f"svm_k_{mn}")
                elif mn == "kNN":
                    p["n_neighbors"] = st.slider("k（近傍数）", 1, 30, 5, key=f"knn_k")
                    p["weights"] = st.selectbox("weights", ["uniform", "distance"], key=f"knn_w")
                # Linear Regression / others: no params
                model_params[mn] = p

        st.session_state["model_params"] = model_params

# ── Tab 3: Training ────────────────────────────────────────────────────────────
with tab3:
    if "X" not in st.session_state:
        st.info("👈 先にデータを読み込んでください")
        st.stop()

    selected_models = st.session_state.get("selected_models", [])
    selected_features = st.session_state.get("selected_features", [])

    if not selected_models:
        st.warning("⚙️ 前処理・モデル設定タブでモデルを1つ以上選択してください")
        st.stop()

    st.subheader("🚀 学習設定サマリー")
    c1, c2, c3, c4 = st.columns(4)
    c1.info(f"**モデル数** {len(selected_models)}")
    c2.info(f"**特徴量数** {len(selected_features)}")
    scaler = st.session_state.get("scaler_name", "なし")
    c3.info(f"**スケーリング** {scaler}")
    ts = st.session_state.get("test_size", 0.2)
    c4.info(f"**テスト割合** {ts:.0%}")

    st.write("**選択モデル:**", ", ".join(selected_models))

    if st.button("▶️ 学習開始", type="primary", use_container_width=True):
        if not selected_features:
            st.error("特徴量を1つ以上選択してください")
        else:
            X = st.session_state["X"]
            y = st.session_state["y"]
            task = st.session_state["task_type"]

            with st.spinner("学習中..."):
                results = train_models(
                    X=X[selected_features],
                    y=y,
                    task=task,
                    selected_models=selected_models,
                    model_params=st.session_state.get("model_params", {}),
                    scaler_name=scaler,
                    test_size=ts,
                )
            st.session_state["results"] = results
            st.session_state["trained_features"] = selected_features
            st.success(f"✅ {len(results)} モデルの学習完了！")

    if st.session_state.get("results"):
        results = st.session_state["results"]
        task = st.session_state["task_type"]

        st.subheader("メトリクスサマリー")
        rows = [{"モデル": n, **res["metrics"]} for n, res in results.items()]
        df_m = pd.DataFrame(rows).set_index("モデル")

        # Highlight best (max for accuracy/R², min for MAE/RMSE)
        if task == "classification":
            styled = df_m.style.highlight_max(axis=0, color="#d4edda").format("{:.4f}")
        else:
            # R² higher=better, MAE/RMSE lower=better
            styled = (df_m.style
                      .highlight_max(subset=["R²"], axis=0, color="#d4edda")
                      .highlight_min(subset=["MAE", "RMSE"], axis=0, color="#d4edda")
                      .format("{:.4f}"))
        st.dataframe(styled, use_container_width=True)

# ── Tab 4: Results ─────────────────────────────────────────────────────────────
with tab4:
    if not st.session_state.get("results"):
        st.info("🚀 学習タブでモデルを学習させてください")
        st.stop()

    results = st.session_state["results"]
    task = st.session_state["task_type"]
    feature_names = st.session_state.get("trained_features", [])
    target_names = st.session_state.get("target_names")

    # ── Metrics bar chart
    st.subheader("📊 モデル比較")
    st.plotly_chart(plot_metrics_comparison(results, task), use_container_width=True)

    if task == "classification":
        # ── Confusion matrices
        st.subheader("🔢 混同行列")
        n = len(results)
        cols = st.columns(min(n, 3))
        for i, (name, res) in enumerate(results.items()):
            with cols[i % 3]:
                st.plotly_chart(
                    plot_confusion_matrix(res["confusion_matrix"], name, target_names),
                    use_container_width=True,
                )

        # ── ROC (binary only)
        has_roc = any("roc" in res for res in results.values())
        if has_roc:
            st.subheader("📉 ROC 曲線 (2クラス分類)")
            st.plotly_chart(plot_roc_curves(results), use_container_width=True)
        else:
            st.info("ROC曲線は2クラス分類のみ表示されます")

    else:
        # ── Residual plots
        st.subheader("📉 残差分析")
        model_sel = st.selectbox("表示するモデル", list(results.keys()), key="resid_sel")
        st.plotly_chart(plot_residuals(results[model_sel], model_sel), use_container_width=True)

    # ── Feature importance
    st.subheader("🔍 特徴量重要度")
    fi_models = [n for n, r in results.items() if "feature_importance" in r]
    if fi_models:
        fi_sel = st.selectbox("表示するモデル", fi_models, key="fi_sel")
        fig = plot_feature_importance(results[fi_sel], fi_sel, feature_names)
        if fig:
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("選択したモデルには特徴量重要度がありません（SVM rbf / kNN など）")
