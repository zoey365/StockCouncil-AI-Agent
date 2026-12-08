"""Session state and request orchestration, independent from the Streamlit UI."""
from dataclasses import dataclass, field

from agents import CouncilJob, advance_job, create_job
from review import DecisionReview
from sensing import InvitationState


@dataclass
class CouncilSession:
    messages: list = field(default_factory=list)
    invitation: InvitationState = field(default_factory=InvitationState)
    active: bool = False
    scope_start: int = 0
    review: DecisionReview | None = None
    job: CouncilJob | None = None
    error: str = ""
    rounds: int = 0

    def context(self):
        return self.messages[self.scope_start:]

    def start(self, prompt, profile="", *, action="chat", review=None, charts=()):
        if self.job:
            raise ValueError("请先继续或取消尚未完成的请求。")
        # Validate routing BEFORE changing session state.
        message = {"role": "user", "content": prompt}
        if review:
            scoped = [message]
        elif not self.active and action != "chat":
            scoped = self.messages[-12:] + [message]
        else:
            scoped = self.context() + [message]
        job = create_job(scoped, profile, action=action, review=review or (self.review if self.active else None),
                         initial_review=review is not None, charts=charts)
        if not self.active and action != "chat":
            self.rounds = 0
        if review:
            self.scope_start = len(self.messages)
            self.review = review
        elif not self.active and action != "chat":
            self.scope_start = max(0, len(self.messages) - 12)
            self.review = None
        self.messages.append(message)
        self.invitation.user_turn()
        if self.invitation.pending:
            self.invitation.dismiss()
        self.job = job
        self.error = ""
        if action != "chat" or review:
            self.active = True

    def resume(self, key, model, profile="", present_tools=None):
        if not self.job:
            return
        # Honor revoked profile permission on retries as well.
        self.job.personal_context = profile
        while not self.job.complete:
            result = advance_job(self.job, key, model, present_tools)
            if len(self.job.results) == 1 and self.job.market_context:
                result["market_context"] = str(self.job.market_context)
                payload = getattr(self.job.market_context, 'payload', None)
                if payload:
                    result['market_evidence'] = payload
                    result['market_frame'] = getattr(self.job.market_context, 'frame', None)
                result['charts'] = list(self.job.charts)
            self.messages.append(result)
        if self.active:
            self.rounds += 1
        self.job = None
        self.error = ""

    def end(self):
        self.job = None
        self.active = False
        self.review = None
        self.invitation.dismiss()
        self.error = ""
