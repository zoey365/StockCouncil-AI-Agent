"""Stock Council: session-only conversation, reflection invitations and daily review."""
import json
import re

import streamlit as st

from agents import AGENTS, mentioned_agents
from llm import ModelError
from review import render_review_entry
from sensing import detect_reflection_need, invitation_topic
from session import CouncilSession

st.set_page_config(page_title="Stock Council", page_icon="💬", layout="wide")

if "council_session" not in st.session_state:
    st.session_state.council_session = CouncilSession()
session = st.session_state.council_session


def clear_session():
    # Clear conversation, profile and form drafts; retain only model and key settings.
    keep = {key: st.session_state[key] for key in ("api_key", "model_name") if key in st.session_state}
    st.session_state.clear()
    st.session_state.update(keep)


def secret_key():
    try:
        return str(st.secrets.get("CLOSEAI_API_KEY", ""))
    except (FileNotFoundError, st.errors.StreamlitSecretNotFoundError):
        return ""


with st.sidebar:
    st.title("Stock Council")
    st.caption("AI 投资圆桌会议")
    typed_key = st.text_input("CloseAI API Key", type="password", key="api_key",
                              help="密钥仅用于当前会话，也可从 Streamlit secrets 读取。")
    api_key = typed_key.strip() or secret_key()
    selected_model = st.selectbox("选择 AI 模型", ["gpt-4o-mini", "gpt-6.2-sol", "gpt-6.2-astra",
        "claude-fable-5-2", "claude-sonnet-4-20250514", "gemini-4-neon", "gemini-2.5-flash",
        "deepseek-reasoner", "qwen4-max", "kimi-k3.1-pro", "自定义"], key="model_name")
    model_name = st.text_input("模型名称", key="custom_model") if selected_model == "自定义" else selected_model
    st.caption("当前对话使用所选模型")
    scene = st.radio("使用场景", ["日常投资陪伴", "每日交易复盘"], key="scene")
    chat_mode = st.radio("Agent 运行模式", ["自动感知模式", "日常对话", "圆桌会议"], key="chat_mode",
                         help="模式决定新话题如何开始。进行中的圆桌由你继续或结束。")
    st.divider()
    with st.expander("Profile · 个人投资画像"):
        experience = st.selectbox("投资经验", ["未填写", "不足1年", "1-3年", "3-5年", "5年以上"], key="profile_experience")
        style = st.selectbox("投资风格", ["未填写", "短线交易", "中长期投资", "两者兼有"], key="profile_style")
        risk = st.selectbox("风险偏好", ["未填写", "保守型", "稳健型", "进取型"], key="profile_risk")
        behaviors = st.multiselect("过去容易出现的投资行为", ["追涨", "恐慌性卖出", "不愿止损", "受他人影响", "频繁交易", "急于回本", "过早止盈"], key="profile_behaviors")
        goal = st.text_area("我的投资目标", max_chars=1000, key="profile_goal",
                            placeholder="你希望建立怎样的投资习惯？")
        use_profile = st.checkbox("允许 AI 参考我的投资画像", value=False, key="use_profile")
        st.caption("仅主持人和心理陪练直接参考。关闭后不再附加画像；已在对话中引用的内容不会撤回。清空可开始不含旧引用的新会话。")
    profile = json.dumps({"投资经验": experience, "投资风格": style, "风险偏好": risk,
                          "自述投资行为": behaviors, "投资目标": goal}, ensure_ascii=False) if use_profile else ""
    st.divider()
    st.subheader("Council Members")
    for role, info in AGENTS.items():
        st.write(f"{info['avatar']} {role} · {info['name']}")
    st.divider()
    st.button("开启新的对话", on_click=clear_session, key="clear_session",
              help="清空本次对话、复盘与画像，保留密钥和模型设置。")

st.title("Stock Council")
st.caption("你的个人投资圆桌会议 · 讨论市场，理解自己，独立决策")
st.divider()
from market_charts import render_data_panel, render_tool_evidence
render_data_panel(st)
if not session.messages and scene == "日常投资陪伴":
    st.subheader("今天有什么投资想法？")
    st.write("你可以和我讨论股票、市场变化、投资情绪，或者复盘今天的交易。")

visible_chart_states = []
for message in session.messages:
    if message["role"] == "user":
        with st.chat_message("user"):
            st.markdown(message["content"])
    else:
        role = message.get("speaker", "Moderator")
        info = AGENTS[role]
        with st.chat_message("assistant", avatar=info["avatar"]):
            st.caption(f"{role} · {info['name']}")
            st.markdown(message["content"])
            if message.get('market_evidence'):
                rendered = render_tool_evidence(st, message['market_evidence'], message.get('market_frame'))
                if rendered:
                    visible_chart_states.append(rendered)
            elif message.get("market_context"):
                with st.expander("本轮行情工具返回与数据日期"):
                    st.text(message["market_context"])


def credentials_ready():
    if not api_key or not model_name.strip():
        st.warning("请先在侧栏填写 API Key，并选择可用模型。")
        return False
    return True


def finish_pending(*, sense=False, text=""):
    try:
        with st.spinner("成员正在回应；已完成的发言会保留…"):
            session.resume(api_key, model_name, profile, present_tools=lambda payload, frame: render_tool_evidence(st, payload, frame))
    except Exception as error:
        session.error = str(error) if isinstance(error, ModelError) else "本轮未完成。你可以继续剩余发言，或取消本轮。"
        st.rerun()
    if sense:
        state = session.invitation
        # Use a prior explicit code only as the conservative invitation topic, never as a market quote.
        prior_codes = re.findall(r"(?<!\d)\d{6}(?!\d)", "\n".join(m["content"] for m in session.context() if m["role"] == "user"))
        topic = invitation_topic(text, prior_codes[-1] if prior_codes else "")
        if state.eligible(text, topic, active=session.active, enabled=chat_mode == "自动感知模式"):
            try:
                with st.spinner("正在理解情境…"):
                    # Do not ask the sensing model to reinterpret the agents' own replies.
                    inputs = [{"role": "user", "content": m["content"]} for m in session.context() if m["role"] == "user"][-4:]
                    if detect_reflection_need(api_key, model_name, inputs):
                        state.offer(topic)
            except Exception:
                state.failed = True
    st.rerun()


def submit(prompt, action, review=None, sense=False):
    if not credentials_ready():
        return
    try:
        charts = ([st.session_state['daily_chart_state']] if st.session_state.get('daily_chart_state') else []) + visible_chart_states
        session.start(prompt, profile, action=action, review=review, charts=charts)
    except ValueError as error:
        st.warning(str(error))
        return
    finish_pending(sense=sense, text=prompt)


if session.job:
    st.warning(session.error or "本轮尚未完成。")
    st.caption(f"已完成 {len(session.job.results)} / {len(session.job.plan)} 次发言。继续只请求剩余成员；超时请求仍可能已被服务商计费。")
    retry, cancel = st.columns(2)
    if retry.button("继续剩余发言", width="stretch") and credentials_ready():
        finish_pending()
    if cancel.button("取消本轮并结束圆桌", width="stretch"):
        session.end()
        st.rerun()

if session.invitation.pending and not session.job:
    st.info("刚才的表达可能值得多角度讨论。愿意邀请其他成员吗？你也可以继续聊天。")
    accept, decline = st.columns(2)
    if accept.button("接受邀请，开启圆桌", width="stretch"):
        submit("请围绕我刚才的投资想法展开圆桌讨论。", "round")
    if decline.button("暂时不需要", width="stretch"):
        session.invitation.dismiss()
        st.rerun()

if session.active and not session.job:
    st.caption(f"圆桌进行中 · 已完成 {session.rounds} 轮 · 可输入 @Bull 等指定成员")
    continue_col, debate_col = st.columns(2)
    if continue_col.button("继续下一轮", width="stretch"):
        submit("请围绕尚未解决的问题继续一轮，回应我的最新发言；若没有新证据，请明确指出，不重复旧观点。", "round")
    if debate_col.button("机会与风险辩论", width="stretch"):
        submit("请 Bull 与 Bear 围绕一个真实分歧交换论证，并由主持人总结观点有无修正。", "debate")
    synthesis_col, end_col = st.columns(2)
    if synthesis_col.button("仅主持人总结", width="stretch"):
        submit("请总结本次讨论的共识、分歧与我可以自行核实的问题。", "synthesis")
    if end_col.button("结束圆桌", width="stretch"):
        session.end()
        st.rerun()

if scene == "每日交易复盘" and not session.active and not session.job:
    with st.expander("每日决策复盘", expanded=True):
        review = render_review_entry(api_key, model_name)
    if review:
        submit(review.full_context(), "round", review=review)

prompt = None
if scene == "日常投资陪伴" or session.active or session.job:
    prompt = st.chat_input("聊聊今天的投资想法...", disabled=session.job is not None, max_chars=6000)
if prompt:
    try:
        targets = mentioned_agents(prompt)
    except ValueError as error:
        st.warning(str(error))
    else:
        action = "round" if session.active or chat_mode == "圆桌会议" else "chat"
        submit(prompt, action, sense=not targets and action == "chat")

if session.invitation.failed:
    st.caption("本轮情境感知暂不可用，聊天已保留；你仍可主动开启圆桌。")
if session.messages and not session.active and not session.job:
    if st.button("围绕当前话题开启圆桌", width="stretch"):
        submit("请围绕我刚才的投资想法展开圆桌讨论。", "round")
st.caption("内容会发送至所选第三方模型。行情为有日期的历史日线；AI 辅助反思，最终决策由你作出。")
