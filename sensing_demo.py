
import streamlit as st
import time
import akshare as ak
import pandas as pd
st.set_page_config(
    page_title="Stock Council",
    layout="wide"
)

# Market Data：股票行情获取模块

@st.cache_data(ttl=120)
def get_stock_data(stock_code):

    df = ak.stock_zh_a_hist_em(
        symbol=stock_code,
        period="daily",
        adjust=""
    )

    if df.empty:
        return df

    df["日期"] = pd.to_datetime(df["日期"])
    df = df.sort_values("日期")

    return df.tail(60)

st.title("Stock Council")
st.subheader("AI 投资反思智能体")

st.write("帮助投资者重新审视自己的投资行为。")

# Profile：用户画像

st.sidebar.header("Investment Profile")
st.sidebar.caption("个人投资画像")

investment_experience = st.sidebar.selectbox(
    "投资经验",
    ["不足1年", "1-3年", "3-5年", "5年以上"]
)

investment_style = st.sidebar.selectbox(
    "投资风格",
    ["短线交易", "中长期投资", "两者兼有"]
)

behavior_patterns = st.sidebar.multiselect(
    "过去容易出现的投资行为",
    [
        "追涨",
        "恐慌性卖出",
        "不愿止损",
        "受他人影响",
        "频繁交易",
        "急于回本",
        "过早止盈"
    ]
)

user_profile = {
    "experience": investment_experience,
    "style": investment_style,
    "behavior_patterns": behavior_patterns
}

stock_name = st.text_input(
    "请输入 A 股股票代码",
    placeholder="例如：600519"
)

if stock_name:
    st.write("当前关注的股票：", stock_name)


# Sensing：用户行为感知模块

if "stock_views" not in st.session_state:
    st.session_state.stock_views = {}

if stock_name.strip():

    stock = stock_name.strip().casefold()

    st.divider()
    st.subheader("股票操作模拟")
    st.caption("研究原型，不连接真实行情及交易系统")

    # 为每只股票建立查看记录
    if stock not in st.session_state.stock_views:
        st.session_state.stock_views[stock] = []

    col1, col2 = st.columns(2)

    with col1:
        view_clicked = st.button("查看股票行情")

    with col2:
        trade_clicked = st.button("准备交易")

    # 记录用户查看股票的时间
    if view_clicked:
        st.session_state.stock_views[stock].append(
            time.time()
        )

    # 统计最近60秒内的查看次数
    now = time.time()

    recent_views = [
        t for t in st.session_state.stock_views[stock]
        if now - t <= 60
    ]

    st.session_state.stock_views[stock] = recent_views

    view_count = len(recent_views)

    st.metric("最近60秒查看次数", view_count)

    # Market Data：获取并展示真实行情

    if "market_data" not in st.session_state:
        st.session_state.market_data = {}

    if view_clicked:

        if len(stock) != 6 or not stock.isascii() or not stock.isdigit():
            st.error("请输入正确的六位股票代码")

        else:
            try:
                with st.spinner("正在获取 A 股行情..."):
                    df = get_stock_data(stock)

                if df.empty:
                    st.warning("未查询到股票数据")
                else:
                    st.session_state.market_data[stock] = df

            except Exception as e:
                st.error(f"行情获取失败：{e}")

    if stock in st.session_state.market_data:

        df = st.session_state.market_data[stock]
        latest = df.iloc[-1]

        st.subheader("Market Overview · 个股行情")

        st.caption(
            f"数据来源：AKShare | "
            f"行情日期：{latest['日期'].date()} | 日线数据"
        )

        price_col, change_col, volume_col = st.columns(3)

        with price_col:
            st.metric(
                "最新日线收盘价",
                f"¥{latest['收盘']:.2f}"
            )

        with change_col:
            st.metric(
                "涨跌幅",
                f"{latest['涨跌幅']:+.2f}%"
            )

        with volume_col:
            st.metric(
                "成交量（手）",
                f"{latest['成交量']:,.0f}"
            )

        st.subheader("历史价格走势")

        st.line_chart(
            df.set_index("日期")[["收盘"]]
        )

        with st.expander("查看历史行情数据"):
            st.dataframe(df, use_container_width=True)

    # 判断是否出现潜在行为线索
    if view_count >= 3:
        st.info("感知模块：检测到短时间内反复查看同一股票")

    
    # 保存每只股票的反思交互状态
    if "reflection_status" not in st.session_state:
        st.session_state.reflection_status = {}

    status = st.session_state.reflection_status

    # 判断是否需要发出反思邀请
    if trade_clicked:
        if view_count >= 3:
            status[stock] = "invited"
        else:
            status[stock] = "normal"

    # 用户选择是否接受介入
    if status.get(stock) == "invited":

        st.warning(
            "你刚才多次查看了这只股票。"
            "是否愿意在交易前重新审视一下投资理由？"
        )

        accept_col, decline_col = st.columns(2)

        with accept_col:
            if st.button("接受反思邀请"):
                status[stock] = "accepted"
                st.rerun()

        with decline_col:
            if st.button("暂时不需要"):
                status[stock] = "declined"
                st.rerun()

    # 用户接受邀请后，收集当前投资动机
    if status.get(stock) == "accepted":

        st.subheader("Investment Reflection")
        st.write("在作出决定之前，我们先了解一下你的想法。")

        investment_intent = st.radio(
            "你目前的投资意向是什么？",
            ["买入", "卖出", "继续持有", "暂未确定"],
            key=f"intent_{stock}"
        )

        investment_reason = st.text_area(
            "是什么原因让你产生了这个想法？",
            key=f"reason_{stock}"
        )

        confidence = st.slider(
            "你对当前判断有多大信心？",
            0, 100, 50,
            key=f"confidence_{stock}"
        )

    elif status.get(stock) == "declined":
        st.write("已结束本次反思邀请，尊重你的自主决定。")

    elif status.get(stock) == "normal":
        st.success("未触发反思邀请。")
