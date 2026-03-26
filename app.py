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
st.set_page_config(page_title="ML Playground", page_icon="🤖", layout="wide",
                   initial_sidebar_state="expanded")

# ─── CSS ──────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* === BASE === */
#MainMenu, footer {visibility: hidden;}

/* === HERO === */
.hero {
    background: linear-gradient(135deg, #161b22 0%, #1c2333 60%, #161b22 100%);
    border: 1px solid #30363d;
    border-radius: 16px;
    padding: 28px 36px;
    margin-bottom: 20px;
    position: relative;
    overflow: hidden;
}
.hero::before {
    content: '';
    position: absolute; top:0; left:0; right:0; bottom:0;
    background: radial-gradient(ellipse at 15% 50%, rgba(88,166,255,.1) 0%, transparent 55%),
                radial-gradient(ellipse at 85% 50%, rgba(163,113,247,.1) 0%, transparent 55%);
    pointer-events: none;
}
.hero-title {
    font-size: 2.2rem; font-weight: 800; margin: 0 0 6px 0;
    background: linear-gradient(135deg, #58a6ff 0%, #a371f7 55%, #3fb950 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    background-clip: text;
}
.hero-sub { color: #8b949e; font-size: .95rem; }

/* === WORKFLOW === */
.wf { display:flex; border:1px solid #30363d; border-radius:10px;
      overflow:hidden; margin:12px 0 20px 0; background:#161b22; }
.wf-step { flex:1; padding:10px 6px; text-align:center; font-size:.78rem;
           color:#8b949e; border-right:1px solid #30363d; }
.wf-step:last-child { border-right:none; }
.wf-step .num { display:block; font-size:.62rem; opacity:.65; margin-bottom:2px; }
.wf-step.done { background:rgba(63,185,80,.1); color:#3fb950; }
.wf-step.active { background:rgba(31,111,235,.15); color:#58a6ff; font-weight:700; }

/* === METRIC CARDS === */
.mg { display:grid; grid-template-columns:repeat(auto-fit,minmax(140px,1fr));
      gap:14px; margin:12px 0 20px 0; }
.mc { background:#161b22; border:1px solid #30363d; border-radius:12px;
      padding:18px 16px; text-align:center; transition:border-color .2s; }
.mc:hover { border-color:#58a6ff; }
.mc .lbl { font-size:.68rem; color:#8b949e; text-transform:uppercase;
           letter-spacing:1.5px; margin-bottom:8px; }
.mc .val { font-size:1.75rem; font-weight:700; line-height:1; color:#58a6ff; }
.mc .val.g { color:#3fb950; }
.mc .val.p { color:#a371f7; }
.mc .val.o { color:#f0883e; }

/* === SECTION HEADER === */
.sh { display:flex; align-items:center; gap:8px; margin:22px 0 10px 0; }
.sh .ic { font-size:1.1rem; }
.sh .tx { font-size:1rem; font-weight:600; color:#e6edf3; }
.sh::after { content:''; flex:1; height:1px; background:#30363d; }

/* === INFO BOX === */
.ib { background:rgba(31,111,235,.1); border:1px solid rgba(31,111,235,.3);
      border-radius:10px; padding:14px 18px; color:#79c0ff; font-size:.9rem; }

/* === MODEL BADGE === */
.mb { display:inline-block; padding:3px 10px; border-radius:20px;
      font-size:.74rem; font-weight:600; margin:3px;
      background:rgba(88,166,255,.13); color:#58a6ff;
      border:1px solid rgba(88,166,255,.3); }

/* === SIDEBAR === */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #161b22 0%, #0d1117 100%);
    border-right: 1px solid #30363d;
}
.sidebar-info { background:#0d1117; border:1px solid #30363d; border-radius:10px;
                padding:12px 14px; font-size:.84rem; margin-top:4px; }
.sidebar-info .row { color:#e6edf3; margin-bottom:4px; }
.sidebar-info .row:last-child { margin-bottom:0; }
.sidebar-info b.b { color:#58a6ff; }
.sidebar-info b.g { color:#3fb950; }
.sidebar-info b.p { color:#a371f7; }

/* === TABS === */
.stTabs [data-baseweb="tab-list"] {
    background:#161b22; border:1px solid #30363d;
    border-radius:10px; padding:4px; gap:2px;
}
.stTabs [data-baseweb="tab"] {
    border-radius:8px !important; color:#8b949e !important;
    font-weight:500; padding:8px 18px !important;
    background:transparent !important; border:none !important;
}
.stTabs [aria-selected="true"] {
    background:#1f6feb !important; color:#fff !important;
}
.stTabs [data-baseweb="tab-highlight"],
.stTabs [data-baseweb="tab-border"] { display:none; }

/* === BUTTONS === */
.stButton > button {
    background: linear-gradient(135deg,#1f6feb,#388bfd) !important;
    color:#fff !important; border:none !important;
    border-radius:8px !important; font-weight:600 !important;
    transition:all .2s !important;
}
.stButton > button:hover {
    background: linear-gradient(135deg,#388bfd,#58a6ff) !important;
    transform:translateY(-1px);
    box-shadow:0 4px 16px rgba(31,111,235,.4) !important;
}
[data-testid="stSidebar"] .stButton > button {
    background: linear-gradient(135deg,#238636,#2ea043) !important;
}

/* === EXPANDER === */
details summary { border-radius:8px !important; }
details[open] summary { border-radius:8px 8px 0 0 !important; }
</style>
""", unsafe_allow_html=True)


# ─── Helpers ──────────────────────────────────────────────────────────────────
def mc(label, value, cls=""):
    return f'<div class="mc"><div class="lbl">{label}</div><div class="val {cls}">{value}</div></div>'

def sh(icon, title):
    return f'<div class="sh"><span class="ic">{icon}</span><span class="tx">{title}</span></div>'

def workflow(step):
    labels = ["① データ読込", "② 前処理・設定", "③ 学習実行", "④ 結果確認"]
    html = '<div class="wf">'
    for i, l in enumerate(labels):
        cls = "done" if i < step else ("active" if i == step else "")
        num = "✓" if i < step else f"STEP {i+1}"
        html += f'<div class="wf-step {cls}"><span class="num">{num}</span>{l}</div>'
    html += '</div>'
    return html


# ─── Hero ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <div class="hero-title">🤖 ML Model Playground</div>
  <div class="hero-sub">複数の機械学習モデルを比較・評価するインタラクティブツール</div>
</div>
""", unsafe_allow_html=True)

# Workflow indicator
_step = 0
if "X" in st.session_state: _step = 1
if st.session_state.get("selected_models"): _step = 2
if st.session_state.get("results"): _step = 3
st.markdown(workflow(_step), unsafe_allow_html=True)


# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 📂 データ読み込み")
    src = st.radio("ソース", ["サンプルデータ", "CSV アップロード"], label_visibility="collapsed")

    if src == "サンプルデータ":
        ds_label = st.selectbox("データセット", list(SAMPLE_DATASETS.keys()))
        if st.button("▶ 読み込む", type="primary", use_container_width=True):
            X, y, task_type, target_names = load_sample(SAMPLE_DATASETS[ds_label])
            st.session_state.update(X=X, y=y, task_type=task_type,
                                    target_names=target_names,
                                    feature_names=list(X.columns), results=None)
            st.success("✅ 読み込み完了")
    else:
        up = st.file_uploader("CSV", type=["csv"])
        if up:
            df, cols = load_csv(up)
            tcol = st.selectbox("目的変数", cols)
            ttype = st.radio("タスク種別", ["classification", "regression"],
                             format_func=lambda x: "分類" if x == "classification" else "回帰")
            if st.button("▶ 確定", type="primary", use_container_width=True):
                X = df.drop(columns=[tcol]).select_dtypes(include=[np.number])
                y = df[tcol]
                st.session_state.update(X=X, y=y, task_type=ttype,
                                        target_names=None,
                                        feature_names=list(X.columns), results=None)
                st.success("✅ 読み込み完了")

    if "X" in st.session_state:
        st.divider()
        _X = st.session_state["X"]
        _t = st.session_state["task_type"]
        _r = st.session_state.get("results")
        st.markdown(f"""
        <div class="sidebar-info">
          <div class="row">サンプル数: <b class="b">{_X.shape[0]}</b></div>
          <div class="row">特徴量数: <b class="g">{_X.shape[1]}</b></div>
          <div class="row">タスク: <b class="p">{"分類" if _t=="classification" else "回帰"}</b></div>
          {"<div class='row'>学習済み: <b class='b'>" + str(len(_r)) + " モデル</b></div>" if _r else ""}
        </div>
        """, unsafe_allow_html=True)


# ─── Tabs ─────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs(["📊 データ", "⚙️ 前処理・モデル設定", "🚀 学習", "📈 結果"])


# ── Tab 1: Data ────────────────────────────────────────────────────────────────
with tab1:
    if "X" not in st.session_state:
        st.markdown('<div class="ib">👈 サイドバーからデータを読み込んでください</div>', unsafe_allow_html=True)
        st.stop()

    X = st.session_state["X"]
    y = st.session_state["y"]
    task = st.session_state["task_type"]
    target_names = st.session_state.get("target_names")

    n_cls = len(y.unique()) if task == "classification" else "—"
    y_range = f"{y.min():.2f} 〜 {y.max():.2f}" if task == "regression" else str(n_cls)
    st.markdown(f"""
    <div class="mg">
      {mc("サンプル数", X.shape[0])}
      {mc("特徴量数", X.shape[1], "g")}
      {mc("タスク", "分類" if task=="classification" else "回帰", "p")}
      {mc("クラス数" if task=="classification" else "目的変数範囲", y_range, "o")}
    </div>
    """, unsafe_allow_html=True)

    st.markdown(sh("🗂️", "データプレビュー"), unsafe_allow_html=True)
    st.dataframe(pd.concat([X, y], axis=1).head(10), use_container_width=True, height=260)

    cl, cr = st.columns(2)
    with cl:
        st.markdown(sh("📐", "基本統計量"), unsafe_allow_html=True)
        st.dataframe(X.describe().round(3), use_container_width=True, height=260)
    with cr:
        st.markdown(sh("🎯", "目的変数の分布"), unsafe_allow_html=True)
        st.plotly_chart(plot_target_distribution(y, task, target_names), use_container_width=True)

    st.markdown(sh("📈", "特徴量の分布"), unsafe_allow_html=True)
    feat = st.selectbox("特徴量を選択", X.columns.tolist())
    st.plotly_chart(plot_distribution(X, feat), use_container_width=True)

    st.markdown(sh("🔗", "相関行列"), unsafe_allow_html=True)
    st.plotly_chart(plot_correlation(X), use_container_width=True)


# ── Tab 2: Preprocessing & Model Config ───────────────────────────────────────
with tab2:
    if "X" not in st.session_state:
        st.markdown('<div class="ib">👈 先にデータを読み込んでください</div>', unsafe_allow_html=True)
        st.stop()

    X = st.session_state["X"]
    task = st.session_state["task_type"]
    model_dict = CLASSIFICATION_MODELS if task == "classification" else REGRESSION_MODELS

    col_l, col_r = st.columns(2)

    with col_l:
        st.markdown(sh("⚙️", "前処理設定"), unsafe_allow_html=True)
        sel_feat = st.multiselect("使用する特徴量", list(X.columns), default=list(X.columns))
        st.session_state["selected_features"] = sel_feat

        scaler_name = st.selectbox("スケーリング手法", ["なし", "StandardScaler", "MinMaxScaler"])
        st.session_state["scaler_name"] = scaler_name

        test_size = st.slider("テストデータ割合", 0.1, 0.5, 0.2, 0.05, format="%.0f%%")
        st.session_state["test_size"] = test_size

    with col_r:
        st.markdown(sh("🤖", "モデル選択"), unsafe_allow_html=True)
        sel_models = st.multiselect("学習するモデル", list(model_dict.keys()),
                                    default=list(model_dict.keys())[:3])
        st.session_state["selected_models"] = sel_models

        st.markdown(sh("🔧", "ハイパーパラメータ"), unsafe_allow_html=True)
        model_params = {}
        for mn in sel_models:
            with st.expander(f"⚡ {mn}"):
                p = {}
                if mn == "Logistic Regression":
                    p["C"] = st.slider("C（正則化の逆数）", 0.01, 10.0, 1.0, key=f"lr_c")
                    p["max_iter"] = 1000
                elif mn == "Ridge":
                    p["alpha"] = st.slider("alpha", 0.01, 10.0, 1.0, key=f"ridge_a")
                elif mn == "Lasso":
                    p["alpha"] = st.slider("alpha", 0.001, 5.0, 0.1, key=f"lasso_a")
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
                model_params[mn] = p
        st.session_state["model_params"] = model_params


# ── Tab 3: Training ────────────────────────────────────────────────────────────
with tab3:
    if "X" not in st.session_state:
        st.markdown('<div class="ib">👈 先にデータを読み込んでください</div>', unsafe_allow_html=True)
        st.stop()

    sel_models = st.session_state.get("selected_models", [])
    sel_feat   = st.session_state.get("selected_features", [])
    scaler     = st.session_state.get("scaler_name", "なし")
    ts         = st.session_state.get("test_size", 0.2)

    if not sel_models:
        st.warning("⚙️ 前処理・モデル設定タブでモデルを1つ以上選択してください")
        st.stop()

    st.markdown(sh("🚀", "学習設定サマリー"), unsafe_allow_html=True)
    badges = "".join(f'<span class="mb">{m}</span>' for m in sel_models)
    st.markdown(f"""
    <div class="mg">
      {mc("選択モデル数", len(sel_models))}
      {mc("特徴量数", len(sel_feat), "g")}
      {mc("スケーリング", scaler, "p")}
      {mc("テスト割合", f"{ts:.0%}", "o")}
    </div>
    <div style="margin-bottom:20px">{badges}</div>
    """, unsafe_allow_html=True)

    if st.button("▶ 学習開始", type="primary", use_container_width=True):
        if not sel_feat:
            st.error("特徴量を1つ以上選択してください")
        else:
            X = st.session_state["X"]
            y = st.session_state["y"]
            task = st.session_state["task_type"]
            with st.spinner("学習中..."):
                results = train_models(
                    X=X[sel_feat], y=y, task=task,
                    selected_models=sel_models,
                    model_params=st.session_state.get("model_params", {}),
                    scaler_name=scaler, test_size=ts,
                )
            st.session_state["results"] = results
            st.session_state["trained_features"] = sel_feat
            st.success(f"✅ {len(results)} モデルの学習完了！結果タブを確認してください。")

    if st.session_state.get("results"):
        results = st.session_state["results"]
        task    = st.session_state["task_type"]
        st.markdown(sh("📋", "メトリクスサマリー"), unsafe_allow_html=True)
        rows = [{"モデル": n, **res["metrics"]} for n, res in results.items()]
        df_m = pd.DataFrame(rows).set_index("モデル")
        if task == "classification":
            styled = df_m.style.highlight_max(axis=0, color="#1c4a2e").format("{:.4f}")
        else:
            styled = (df_m.style
                      .highlight_max(subset=["R²"], axis=0, color="#1c4a2e")
                      .highlight_min(subset=["MAE", "RMSE"], axis=0, color="#1c4a2e")
                      .format("{:.4f}"))
        st.dataframe(styled, use_container_width=True)


# ── Tab 4: Results ─────────────────────────────────────────────────────────────
with tab4:
    if not st.session_state.get("results"):
        st.markdown('<div class="ib">🚀 学習タブでモデルを学習させてください</div>', unsafe_allow_html=True)
        st.stop()

    results      = st.session_state["results"]
    task         = st.session_state["task_type"]
    feature_names = st.session_state.get("trained_features", [])
    target_names  = st.session_state.get("target_names")

    st.markdown(sh("📊", "モデル比較"), unsafe_allow_html=True)
    st.plotly_chart(plot_metrics_comparison(results, task), use_container_width=True)

    if task == "classification":
        st.markdown(sh("🔢", "混同行列"), unsafe_allow_html=True)
        cols = st.columns(min(len(results), 3))
        for i, (name, res) in enumerate(results.items()):
            with cols[i % 3]:
                st.plotly_chart(
                    plot_confusion_matrix(res["confusion_matrix"], name, target_names),
                    use_container_width=True)

        has_roc = any("roc" in res for res in results.values())
        if has_roc:
            st.markdown(sh("📉", "ROC曲線（2クラス分類）"), unsafe_allow_html=True)
            st.plotly_chart(plot_roc_curves(results), use_container_width=True)
        else:
            st.markdown('<div class="ib">ROC曲線は2クラス分類のみ表示されます</div>', unsafe_allow_html=True)
    else:
        st.markdown(sh("📉", "残差分析"), unsafe_allow_html=True)
        model_sel = st.selectbox("表示するモデル", list(results.keys()), key="resid_sel")
        st.plotly_chart(plot_residuals(results[model_sel], model_sel), use_container_width=True)

    st.markdown(sh("🔍", "特徴量重要度"), unsafe_allow_html=True)
    fi_models = [n for n, r in results.items() if "feature_importance" in r]
    if fi_models:
        fi_sel = st.selectbox("表示するモデル", fi_models, key="fi_sel")
        fig = plot_feature_importance(results[fi_sel], fi_sel, feature_names)
        if fig:
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.markdown('<div class="ib">選択したモデルには特徴量重要度がありません（SVM rbf / kNN など）</div>',
                    unsafe_allow_html=True)
