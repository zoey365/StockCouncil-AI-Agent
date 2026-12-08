"""Separate opt-in experiment. Does not import or change the main app's session."""
import json
from pathlib import Path
import sys
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import streamlit as st
from agents import AGENTS
from llm import ModelError
from session import CouncilSession

st.set_page_config(page_title="Stock Council · 公开页伴侣", page_icon="🧭", layout="centered")
st.title("公开页伴侣 · 实验原型")
st.caption("Mac Chrome 公开个股页的主动记录；没有接入同花顺手机 App。与主产品的会话独立。")
if "companion_session" not in st.session_state:
    st.session_state.companion_session = CouncilSession()
    st.session_state.snapshot = {}
    st.session_state.dismissed = set()
session = st.session_state.companion_session
with st.sidebar:
    connected = st.checkbox("连接本机公开页桥接", value=False)
    token = st.text_input("本次桥接配对码", type="password")
    key = st.text_input("CloseAI API Key（仅开启圆桌时需要）", type="password")
    model = st.text_input("模型", value="gpt-4o-mini")
    st.caption("配对码与模型密钥不同，均不会写入文件。")
if not connected:
    st.session_state.snapshot = {}
else:
    if st.button("刷新主动记录的公开页事件"):
        try:
            request = Request("http://127.0.0.1:8765/events", headers={"Authorization": "Bearer " + token})
            with urlopen(request, timeout=3) as response:
                st.session_state.snapshot = json.load(response)
        except Exception:
            st.session_state.snapshot = {}
            st.warning("无法读取本机桥接，请检查是否启动及配对码是否正确。")

snapshot = st.session_state.snapshot
st.caption("桥接只在内存中保留最近10分钟最多100条事件，统计最近60秒主动记录次数。这些记录不是实际浏览频率或心理诊断。")
if snapshot.get("events"):
    st.dataframe([{k: e[k] for k in ("code", "recorded_at", "url")} for e in snapshot["events"]], hide_index=True, width="stretch")


def run_pending():
    if not key.strip() or not model.strip():
        st.warning("请先填写模型密钥和模型名称。")
        return
    try:
        with st.spinner("圆桌正在回应…"):
            session.resume(key, model)
    except Exception as error:
        session.error = str(error) if isinstance(error, ModelError) else "本轮未完成，可继续剩余发言。"
    st.rerun()


if not session.active and not session.job:
    for code, count in snapshot.get("counts_last_60s", {}).items():
        if count < 3 or code in st.session_state.dismissed:
            continue
        st.info(f"你主动记录了 {code} 的 {count} 次查看。愿意花一分钟审视当下的投资理由吗？")
        accept, decline = st.columns(2)
        if accept.button("邀请反思圆桌", key="accept_" + code):
            if key.strip() and model.strip():
                st.session_state.dismissed.add(code)
                session.start(f"我在一分钟内主动记录了{code}的{count}次公开页查看。这个记录不能证明我有偏差。请先询问我现在的投资想法和依据，帮助我反思，不作交易决定。", action="round")
                run_pending()
            else:
                st.warning("请先填写模型密钥与模型名称。")
        if decline.button("暂时不需要", key="decline_" + code):
            st.session_state.dismissed.add(code)
            st.rerun()
for message in session.messages:
    with st.chat_message(message["role"], avatar=AGENTS[message["speaker"]]["avatar"] if message.get("speaker") else None):
        if message.get("speaker"):
            st.caption(message["speaker"])
        st.markdown(message["content"])
if session.job:
    st.warning(session.error)
    if st.button("继续剩余发言"):
        run_pending()
if session.active or session.job:
    if st.button("结束本次反思"):
        session.end()
        st.rerun()
prompt = st.chat_input("参与反思，可用 @Bull 等指定成员", disabled=session.job is not None)
if prompt:
    if key.strip() and model.strip():
        try:
            session.start(prompt, action="round" if session.active else "chat")
        except ValueError as error:
            st.warning(str(error))
        else:
            run_pending()
    else:
        st.warning("请先填写模型密钥与模型名称。")
