import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import shap
from sklearn.metrics import r2_score

# 加载模型
xgb = joblib.load("xgb_model.pkl")
meta = joblib.load("meta_model.pkl")
full_features = ['longitude', 'latitude', 'deta', 'HourAngle', 'Ne', 'AOD', 'O3', 'P', 'RH', 'Th', 'y1']

st.title("☀️ 垂直面逐时总辐射预测系统")
st.write("自动选择输入特征组合，自动评估并切换最佳模型进行预测")

uploaded_file = st.file_uploader("📂 上传 CSV 文件（包含必要输入特征）", type=["csv"])

def analyze_feature_importance(xgb_model, df, features, top_k=6):
    booster = xgb_model.get_booster()
    gain_dict = booster.get_score(importance_type='gain')
    gain_df = pd.DataFrame.from_dict(gain_dict, orient='index', columns=['Gain']).sort_values(by='Gain', ascending=False)
    gain_df.index.name = 'Feature'
    gain_df.reset_index(inplace=True)

    st.subheader("🔍 特征 Gain 值排名")
    st.dataframe(gain_df)

    top_features = gain_df['Feature'].head(top_k).tolist()

    fig_gain, ax_gain = plt.subplots()
    ax_gain.barh(gain_df['Feature'].head(top_k)[::-1], gain_df['Gain'].head(top_k)[::-1])
    ax_gain.set_title("Top Gain 特征")
    st.pyplot(fig_gain)

    st.subheader("🧠 SHAP 特征贡献图（Top-K）")
    explainer = shap.TreeExplainer(xgb_model)
    shap_values = explainer.shap_values(df[top_features])
    shap.summary_plot(shap_values, df[top_features], plot_type='bar', show=False)
    st.pyplot(bbox_inches='tight')

    return top_features

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.success(f"✅ 成功读取 {df.shape[0]} 行数据")

    with st.expander("📊 原始数据预览"):
        st.dataframe(df.head())

    top_k = st.slider("📌 选择前K个重要特征用于预测", 4, len(full_features), 6)
    selected_features = analyze_feature_importance(xgb, df, full_features, top_k=top_k)

    use_topk = st.radio("🎯 是否使用Top-K特征组合？", ['是', '否']) == '是'
    used_features = selected_features if use_topk else full_features

    try:
        X = df[used_features].values
        xgb_pred = xgb.predict(X)
        use_meta = False

        if 'W' in df.columns:
            r2 = r2_score(df['W'], xgb_pred)
            st.write(f"📉 XGB预测 R² = {r2:.4f}")
            if r2 < 0.90:
                st.warning("⚠️ R² < 0.90，切换到 META 模型")
                stacked = np.vstack([xgb_pred, xgb_pred]).T  # 示例结构
                df['Predicted'] = meta.predict(stacked)
                use_meta = True
            else:
                df['Predicted'] = xgb_pred
                st.info("✅ 使用 XGB 模型")
        else:
            df['Predicted'] = xgb_pred
            st.warning("⚠️ 无实测W值，默认使用 XGB 模型")

        st.subheader("📈 预测结果图表")
        fig, ax = plt.subplots()
        if 'W' in df.columns:
            ax.scatter(df['W'], df['Predicted'], alpha=0.6, color='blue')
            ax.plot([df['W'].min(), df['W'].max()], [df['W'].min(), df['W'].max()], 'r--')
            ax.set_xlabel("实测 W")
        else:
            ax.plot(df['Predicted'], color='blue', linestyle='-')
            ax.set_xlabel("样本编号")
        ax.set_ylabel("预测 W")
        ax.set_title(f"{'META' if use_meta else 'XGB'} 预测结果")
        ax.grid(True)
        st.pyplot(fig)

        st.download_button("📁 下载预测结果 CSV", df.to_csv(index=False).encode('utf-8-sig'), file_name="预测结果.csv")

    except Exception as e:
        st.error(f"❌ 出错：{e}")