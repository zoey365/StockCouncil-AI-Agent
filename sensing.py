
from dataclasses import dataclass, field
import hashlib
import re
import time

from llm import ask_model


# ==============================
# 01. Sensing 情境感知规则
# ==============================

SENSING_PROMPT = """
你是 Stock Council 的情境感知模块。

你的任务不是回答用户的问题，
而是判断当前是否适合邀请用户进入投资反思圆桌会议。

需要关注的潜在线索：

1. FOMO：害怕错过上涨机会。
2. Loss Aversion：因害怕亏损而影响判断。
3. Break-even：急于赚回之前的亏损。
4. Herding：盲目跟随他人投资。
5. Rationalization：为已经形成的决定寻找理由。
6. Overtrading：可能存在冲动性的频繁交易。
7. Gambling：明确表达赌一把的投资动机。

判断原则：

- 必须结合用户的具体表达和上下文。
- 出现亏损、上涨等词语不代表需要干预。
- 正常的股票分析和行情咨询不需要干预。
- 只有存在较明确的反思线索时才发出邀请。
- 不要把主动承担风险等同于非理性。
- 不要对用户进行心理诊断。
- 信息不足时，不主动邀请。

输出规则：

适合发出反思邀请，只输出 INVITE。
不需要发出反思邀请，只输出 NORMAL。

不要输出任何解释或其他内容。
"""


# ==============================
# 02. Sensing Function 感知函数
# ==============================

def detect_reflection_need(
    api_key,
    model_name,
    messages
):

    context = messages[-8:]

    result = ask_model(
        api_key,
        model_name,
        [
            {
                "role": "system",
                "content": SENSING_PROMPT
            }
        ] + context
    )

    decision = result.strip().upper()

    if decision not in ["INVITE", "NORMAL"]:
        raise ValueError("感知结果格式异常")

    return decision == "INVITE"


# Invitation lifecycle is deterministic and session-only; the model only classifies.


@dataclass
class InvitationState:
    turn: int = 0
    checked_turn: int = -1
    pending: bool = False
    pending_topic: str = ""
    quiet_until: float = 0
    quiet_through_turn: int = 0
    seen_topics: set = field(default_factory=set)
    seen_inputs: set = field(default_factory=set)
    failed: bool = False

    def user_turn(self):
        self.turn += 1
        self.failed = False

    def eligible(self, text, topic, *, active=False, enabled=True, now=None):
        now = time.monotonic() if now is None else now
        fingerprint = hashlib.sha256(re.sub(r"\s+", "", text).encode()).hexdigest()
        if (not enabled or active or self.pending or self.turn == self.checked_turn
                or self.turn <= self.quiet_through_turn or now < self.quiet_until
                or topic in self.seen_topics or fingerprint in self.seen_inputs):
            return False
        self.checked_turn = self.turn
        self.seen_inputs.add(fingerprint)
        return True

    def offer(self, topic):
        self.pending = True
        self.pending_topic = topic
        self.seen_topics.add(topic)

    def dismiss(self, *, now=None):
        self.pending = False
        self.pending_topic = ""
        self.quiet_through_turn = self.turn + 3
        self.quiet_until = (time.monotonic() if now is None else now) + 180


def invitation_topic(text, previous_code=""):
    codes = re.findall(r"(?<!\d)\d{6}(?!\d)", text)
    # A conservative per-stock/topic cap: no repeat automatic invitations this session.
    return codes[0] if len(codes) == 1 else (previous_code or "本次投资话题")
