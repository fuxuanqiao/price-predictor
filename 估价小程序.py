# -*- coding: utf-8 -*-
import os
import joblib
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BUNDLE = joblib.load(os.path.join(BASE_DIR, "model.pkl"))
model = BUNDLE["model"]
feature_cols = BUNDLE["feature_cols"]
resid_std = BUNDLE["resid_std"]

st.set_page_config(page_title="校园二手物品估价助手", layout="wide")

st.title("📦 校园二手物品估价助手")
st.write("填写物品信息，得到三档建议成交价")

with st.form("估价表单"):
    col1, col2 = st.columns(2)
    with col1:
        yuanjia = st.number_input("物品原价（元）", min_value=0.0, value=100.0, step=10.0)
        guapai = st.number_input("挂牌价（元）", min_value=0.0, value=80.0, step=10.0)
    chengse = st.slider("成色评分 (0.5-1.0)", min_value=0.5, max_value=1.0, value=0.85, step=0.05)
    with col2:
        jiyu = st.selectbox("卖家是否急于出手", ["否", "是"])
        jiaocai = st.selectbox("是否课程指定教材", ["否", "是"])
        yijia = st.selectbox("是否议价", ["是", "否"])

    ok = st.form_submit_button("开始估价")


def build_row(yuanjia, guapai, chengse, jiyu, jiaocai, yijia):
    return pd.DataFrame([{
        "物品原价(元)": yuanjia,
        "成色评分": chengse,
        "挂牌价(元)": guapai,
        "卖家是否急于出手": 1 if jiyu == "是" else 0,
        "是否课程指定教材": 1 if jiaocai == "是" else 0,
        "是否议价": 1 if yijia == "是" else 0,
    }])[feature_cols]


if ok:
    row = build_row(yuanjia, guapai, chengse, jiyu, jiaocai, yijia)

    pred = float(model.predict(row)[0])
    pred = max(pred, 0.0)

    low = max(pred - resid_std, 0.0)
    high = pred + resid_std

    st.subheader("估价结果")
    c1, c2, c3 = st.columns(3)
    c1.metric("保守价（好出手）", f"{low:.2f} 元")
    c2.metric("建议价（最可能）", f"{pred:.2f} 元")
    c3.metric("理想价（可等等）", f"{high:.2f} 元")

    st.caption(f"价格波动参考：±{resid_std:.2f} 元")

    st.divider()

    st.subheader("📊 三档价格对比")
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=["保守价", "建议价", "理想价"],
        y=[low, pred, high],
        marker_color=["#ef553b", "#0068c9", "#28a745"],
        text=[f"{low:.2f}", f"{pred:.2f}", f"{high:.2f}"],
        textposition="outside",
    ))
    fig.add_trace(go.Scatter(
        x=["保守价", "建议价", "理想价"],
        y=[guapai] * 3,
        mode="lines+markers+text",
        name="你的挂牌价",
        line=dict(color="#ff9b34", dash="dash"),
        text=[f"挂牌 {guapai:.2f}"] * 3,
        textposition="top center",
    ))
    fig.update_layout(
        height=380,
        yaxis_title="价格（元）",
        showlegend=False,
        margin=dict(l=20, r=20, t=30, b=20),
    )
    st.plotly_chart(fig, use_container_width=True)

    if guapai > high:
        st.warning(f"⚠️ 你的挂牌价 {guapai:.2f} 元高于理想价 {high:.2f} 元，可能较难卖出，建议降价。")
    elif guapai < low:
        st.info(f"💡 你的挂牌价 {guapai:.2f} 元低于保守价 {low:.2f} 元，可能卖便宜了。")
    else:
        st.success("✅ 你的挂牌价落在合理区间内。")

    st.divider()

    st.subheader("🔍 各因素影响分析")
    st.caption("在其他条件不变的情况下，单独改变某一个因素，看建议价怎么变")

    base_pred = pred
    scenarios = []

    r = build_row(yuanjia, guapai, chengse, "否", jiaocai, yijia)
    scenarios.append(("不急出手", float(model.predict(r)[0])))
    r = build_row(yuanjia, guapai, chengse, "是", jiaocai, yijia)
    scenarios.append(("急于出手", float(model.predict(r)[0])))

    r = build_row(yuanjia, guapai, chengse, jiyu, "否", yijia)
    scenarios.append(("非教材", float(model.predict(r)[0])))
    r = build_row(yuanjia, guapai, chengse, jiyu, "是", yijia)
    scenarios.append(("课程教材", float(model.predict(r)[0])))

    r = build_row(yuanjia, guapai, chengse, jiyu, jiaocai, "是")
    scenarios.append(("可议价", float(model.predict(r)[0])))
    r = build_row(yuanjia, guapai, chengse, jiyu, jiaocai, "否")
    scenarios.append(("不议价", float(model.predict(r)[0])))

    r = build_row(yuanjia, guapai, 3, jiyu, jiaocai, yijia)
    scenarios.append(("成色差(3分)", float(model.predict(r)[0])))
    r = build_row(yuanjia, guapai, 10, jiyu, jiaocai, yijia)
    scenarios.append(("成色好(10分)", float(model.predict(r)[0])))

    df_sc = pd.DataFrame(scenarios, columns=["情景", "建议价"])
    df_sc["与当前差值"] = df_sc["建议价"] - base_pred

    fig2 = go.Figure()
    fig2.add_trace(go.Bar(
        x=df_sc["情景"],
        y=df_sc["建议价"],
        marker_color=["#9aa5b1" if v < 0 else "#00c896" for v in df_sc["与当前差值"]],
        text=[f"{v:+.1f}" for v in df_sc["与当前差值"]],
        textposition="outside",
    ))
    fig2.add_hline(y=base_pred, line_dash="dash", line_color="#ff4b4b",
                   annotation_text="当前建议价")
    fig2.update_layout(
        height=400,
        yaxis_title="建议价（元）",
        margin=dict(l=20, r=20, t=30, b=20),
    )
    st.plotly_chart(fig2, use_container_width=True)

    st.caption("绿色 = 比当前定价更高，灰色 = 更低；柱上数字为相对当前建议价的变化量")