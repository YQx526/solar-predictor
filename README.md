# ☀️ 垂直面逐时总辐射预测系统（智能模型切换版）

该应用支持上传 CSV 文件后，基于训练好的 `XGBoost` 与 `Meta` 融合模型进行太阳辐射预测，并自动选择输入变量与预测模型。

## ✅ 功能
- 📂 上传 CSV 文件（含指定特征）
- 🔍 Gain + SHAP 分析输入重要性
- 🤖 自动切换模型（XGB / Meta）
- 📈 可视化预测结果
- 📁 下载带预测值的 CSV 文件

## 📌 所需列（至少包含）
- longitude, latitude, deta, HourAngle, Ne, AOD, O3, P, RH, Th, y1
- （可选）实测值列：`W`

## 🚀 快速开始
1. 点击 Hugging Face Spaces → New Space → Streamlit
2. 上传以下文件：
   - app.py
   - requirements.txt
   - 你的模型文件：xgb_model.pkl 和 meta_model.pkl
3. 等待部署完成，即可在线使用！