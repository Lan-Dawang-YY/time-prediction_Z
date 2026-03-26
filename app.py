import streamlit as st
import pandas as pd
import numpy as np
import joblib

# 设置页面配置
st.set_page_config(page_title="住院天数 (LOS) 预测系统", layout="centered")

# 加载模型和特征列表
@st.cache_resource
def load_assets():
    model = joblib.load('lgbm_model.pkl')
    features = joblib.load('top_20_features.pkl')
    return model, features

model, features = load_assets()

# 界面标题
st.title("🏥 住院天数 (LOS) 预测系统")
st.markdown("""
本系统基于 **LightGBM** 模型，通过输入的 20 个临床指标预测患者是否为 **长住院**。
- **短住院**: 住院天数 < 14 天
- **长住院**: 住院天数 ≥ 14 天
""")

st.sidebar.header("输入患者指标")

# 定义特征的中位数/默认值和范围（基于统计结果）
# features: ISS, GCS, 年龄, 收缩压, 脉搏, BMI, 创伤机制, 体温, 氧气补充, 呼吸频率, 
# EMS转运时间, 四肢创伤, EMS现场时间, 血氧饱和度, EMS响应时间, 创伤意图, 腹部创伤, 性别, 医院级别, 头颈部创伤

feature_info = {
    'ISS': {'label': 'ISS (损伤严重程度评分)', 'min': 16, 'max': 75, 'default': 20},
    'GCS': {'label': 'GCS (格拉斯哥昏迷评分)', 'min': 3, 'max': 15, 'default': 15},
    '年龄': {'label': '年龄', 'min': 0, 'max': 120, 'default': 49},
    '收缩压': {'label': '收缩压 (mmHg)', 'min': 30, 'max': 250, 'default': 134},
    '脉搏': {'label': '脉搏 (次/分)', 'min': 30, 'max': 250, 'default': 89},
    'BMI': {'label': 'BMI (体重指数)', 'min': 10.0, 'max': 60.0, 'default': 26.5},
    '创伤机制': {'label': '创伤机制 (1-6)', 'min': 1, 'max': 6, 'default': 4},
    '体温': {'label': '体温 (°C)', 'min': 20.0, 'max': 45.0, 'default': 36.6},
    '氧气补充': {'label': '氧气补充 (0:无, 1:有)', 'min': 0, 'max': 1, 'default': 0},
    '呼吸频率': {'label': '呼吸频率 (次/分)', 'min': 5, 'max': 80, 'default': 18},
    'EMS转运时间': {'label': 'EMS转运时间 (分)', 'min': 0, 'max': 1500, 'default': 46},
    '四肢创伤': {'label': '四肢创伤 (0:无, 1:有)', 'min': 0, 'max': 1, 'default': 1},
    'EMS现场时间': {'label': 'EMS现场时间 (分)', 'min': 0, 'max': 800, 'default': 14},
    '血氧饱和度': {'label': '血氧饱和度 (%)', 'min': 40, 'max': 100, 'default': 98},
    'EMS响应时间': {'label': 'EMS响应时间 (分)', 'min': 0, 'max': 1500, 'default': 11},
    '创伤意图': {'label': '创伤意图 (1-4)', 'min': 1, 'max': 4, 'default': 1},
    '腹部创伤': {'label': '腹部创伤 (0:无, 1:有)', 'min': 0, 'max': 1, 'default': 0},
    '性别': {'label': '性别 (0:女, 1:男)', 'min': 0, 'max': 1, 'default': 1},
    '医院级别': {'label': '医院级别 (1-3)', 'min': 1, 'max': 3, 'default': 1},
    '头颈部创伤': {'label': '头颈部创伤 (0:无, 1:有)', 'min': 0, 'max': 1, 'default': 1},
}

input_data = {}

# 在侧边栏创建输入框
st.header("📋 请填写患者临床指标")
cols = st.columns(2)
input_data = {}

for i, feat in enumerate(features):
    info = feature_info.get(feat, {'label': feat, 'min': 0, 'max': 1000, 'default': 0})
    # 使用列布局来展示输入框
    with cols[i % 2]:
        if isinstance(info['default'], int):
            val = st.number_input(info['label'], min_value=int(info['min']), max_value=int(info['max']), value=int(info['default']), key=feat)
        else:
            val = st.number_input(info['label'], min_value=float(info['min']), max_value=float(info['max']), value=float(info['default']), format="%.1f", key=feat)
        input_data[feat] = val

# 居中显示预测按钮
st.markdown("<br>", unsafe_allow_html=True)
if st.button("🚀 开始预测", use_container_width=True, type="primary"):
    # 转换为 DataFrame
    input_df = pd.DataFrame([input_data])[features]
    
    # 获取概率和分类
    prob = model.predict_proba(input_df)[0][1]
    prediction = "长住院 (Long Stay)" if prob >= 0.5 else "短住院 (Short Stay)"
    
    # 显示结果
    st.divider()
    st.subheader("预测结果")
    
    if prob >= 0.5:
        st.error(f"该患者预测结果为: **{prediction}**")
    else:
        st.success(f"该患者预测结果为: **{prediction}**")
        
    st.write(f"长住院的预测概率为: **{prob:.2%}**")
    
    # 简单的进度条展示概率
    st.progress(float(prob))

st.divider()
st.info("注：本系统仅供学术研究参考，不作为临床诊断的唯一依据。")
