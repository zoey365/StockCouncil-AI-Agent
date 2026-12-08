"""One decision at a time; review data lives only in the Streamlit session."""
from dataclasses import dataclass, field
from datetime import datetime
from zoneinfo import ZoneInfo


@dataclass(frozen=True)
class DecisionReview:
    stock: str
    decision_at: str
    action: str
    reason: str
    known_information: str = ""
    emotions: tuple[str, ...] = ()
    outcome: str = "暂不确定"
    later_information: str = ""
    reflection: str = ""

    trade_facts: dict = field(default_factory=dict)

    def validate(self):
        if not self.stock.strip() or not self.reason.strip():
            raise ValueError("请至少填写股票和当时的投资理由。")
        when = datetime.fromisoformat(self.decision_at)
        if when.tzinfo is None:
            when = when.replace(tzinfo=ZoneInfo("Asia/Shanghai"))
        if when > datetime.now(ZoneInfo("Asia/Shanghai")):
            raise ValueError("决策时间不能晚于现在。")
        return self

    def decision_context(self):
        return (
            "【每日复盘 · 第一阶段：只评估决策过程】\n"
            f"股票：{self.stock}\n决策时间（上海时间）：{self.decision_at}"
            + ("（具体时间未知）" if "T" not in self.decision_at else "") + "\n"
            + ("用户核对的成交必要字段：" + str(self.trade_facts) + "\n" if self.trade_facts else "") +
            f"操作：{self.action}\n当时的理由：{self.reason}\n"
            f"当时已知信息（用户自述，未核实）：{self.known_information or '未填写'}\n"
            f"当时情绪：{'、'.join(self.emotions) or '未填写'}\n"
            "事后结果尚未提供给本阶段。只依据上述当时信息评估证据与过程。"
            "不要使用当前行情倒推当时应该知道什么；不要猜测结果。"
            "历史日线不是当时盘中信息；不得引入未来数据。情绪只依用户自述，不凭行为推断心理。"
            "同日买卖不能假定同一批持仓；不提供买卖、仓位或止损指令。"
        )

    def outcome_context(self):
        return (
            "【每日复盘 · 第二阶段：事后信息，不属于决策时已知事实】\n"
            f"目前结果（用户自述）：{self.outcome}\n"
            f"后来才获知的信息：{self.later_information or '未填写'}\n"
            f"事后反思：{self.reflection or '未填写'}\n"
            "将决策质量与盈亏分开，明确哪些信息当时不可得。"
            "不得因盈利就肯定过程，也不得因亏损就否定过程。"
        )

    def full_context(self):
        return self.decision_context() + "\n\n" + self.outcome_context()


def render_daily_review():
    import streamlit as st

    st.caption("一次复盘一个决定。先讨论当时的依据，再看后来发生了什么。")
    now = datetime.now(ZoneInfo("Asia/Shanghai"))
    with st.form("daily_review_form"):
        stock = st.text_input("复盘的股票", placeholder="例如：比亚迪（002594）", max_chars=80)
        day = st.date_input("决策日期", value=now.date(), max_value=now.date())
        at = st.time_input("决策时间（上海时间）", value=now.time().replace(second=0, microsecond=0))
        action = st.selectbox("当时的操作", ["买入", "卖出", "加仓", "减仓", "继续持有", "最终没有交易"])
        reason = st.text_area("当时为什么这样决定？", max_chars=3000)
        known = st.text_area("当时已经掌握的信息", placeholder="只填写当时已知的事实；不确定的可以注明。", max_chars=3000)
        emotions = st.multiselect("当时的感受", ["平静", "兴奋", "焦虑", "害怕错过机会", "担心继续亏损", "急于回本", "犹豫不决", "受到他人影响", "其他"])
        st.divider()
        st.caption("下面是事后信息，前三位成员完成首轮过程分析后，主持人才会看到。")
        outcome = st.selectbox("目前的结果", ["暂不确定", "盈利", "亏损", "基本持平", "未进行交易"])
        later = st.text_area("后来才知道的信息", max_chars=3000)
        reflection = st.text_area("现在回顾，有什么想法？", max_chars=3000)
        st.caption("仅保留在当前会话；提交会发送给所选第三方模型。无需填写账户或资金明细。")
        submitted = st.form_submit_button("开启复盘圆桌", type="primary", width="stretch")
    if submitted:
        try:
            return DecisionReview(stock.strip(), datetime.combine(day, at).isoformat(), action,
                                  reason.strip(), known.strip(), tuple(emotions), outcome,
                                  later.strip(), reflection.strip()).validate()
        except ValueError as error:
            st.warning(str(error))
    return None


def render_review_entry(api_key="", model_name=""):
    """Preserve the original manual form as the default and rollback path."""
    import streamlit as st
    choices = ["手动填写", "上传成交截图"]
    previous = st.session_state.get("_review_entry_choice", "手动填写")
    entry = st.radio("复盘入口", choices, index=choices.index(previous), horizontal=True,key="review_entry")
    st.session_state["_review_entry_choice"] = entry
    if entry == "手动填写":
        return render_daily_review()
    from review_import import render_review_import
    return render_review_import(api_key, model_name)
