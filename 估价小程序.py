# -*- coding: utf-8 -*-
import os
import joblib
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from datetime import date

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
    chengse_raw = st.slider("成色评分（0.5–1.0）", min_value=0.5, max_value=1.0, value=0.9, step=0.05)
    chengse = 1.5 - chengse_raw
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
            # ========== 季节性建议 ==========
    st.markdown("---")
    st.markdown("### 📅 季节性价格建议")
    
    _month = date.today().month
    
    if _month in (2, 3, 9, 10):
        st.success(
            f"**当前是开学季（{_month}月）——建议现在出手**\n\n"
            "开学前后教材和日用品需求旺盛，成交价通常比平时高 10%~15%。\n\n"
            "👉 建议直接按**理想价**挂出，成交速度也会更快。"
        )
    elif _month in (5, 6, 7):
        st.warning(
            f"**当前是毕业季（{_month}月）——建议现在出手，但别等太久**\n\n"
            "毕业生离校集中抛售，市场上同类物品变多，价格会被压低。\n\n"
            "👉 建议按**建议价**挂出，挂 1 周没成交就降到保守价，别拖到暑假。"
        )
    elif _month in (8,):
        st.error(
            "**当前是暑假淡季（8月）——建议再等等**\n\n"
            "学生不在校，买家极少，这个月成交率最低，价格也被压到全年低点。\n\n"
            "👉 如果不急，**建议等到 9 月开学再出手**，价格通常能高出 15% 左右。"
        )
    elif _month in (11, 12, 1):
        st.info(
            f"**当前是期末/寒假前后（{_month}月）——可以出手，但别太急**\n\n"
            "需求平稳，教材类物品在期末复习阶段有一定需求。\n\n"
            "👉 建议按**建议价**挂出，耐心等 1~2 周。"
        )
    else:
        st.info(
            f"**当前是常规季（{_month}月）——正常出手即可**\n\n"
            "市场供需平稳，没有明显的季节性波动。\n\n"
            "👉 按**建议价**挂出，成交概率最高。"
        )
    
    st.caption("📊 季节价格差异参考：开学季 +15% | 毕业季 -5% | 暑假淡季 -15% | 期末季 持平")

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

    r = build_row(yuanjia, guapai, 0.55, jiyu, jiaocai, yijia)
    scenarios.append(("成色更好", float(model.predict(r)[0])))
    r = build_row(yuanjia, guapai, 0.95, jiyu, jiaocai, yijia)
    scenarios.append(("成色更差", float(model.predict(r)[0])))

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
