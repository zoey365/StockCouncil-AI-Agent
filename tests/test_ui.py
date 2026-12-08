"""Streamlit widget flows with a fake provider; these tests never use paid APIs."""
from pathlib import Path
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app.py"


class UITests(unittest.TestCase):
    def setUp(self):
        self.mock_model = patch("agents.ask_model", return_value="模拟发言：需要核实证据。")
        self.model = self.mock_model.start()
        self.mock_market = patch("agents.get_market_context", return_value="模拟工具：本轮无真实行情。")
        self.mock_market.start()
        self.sensing = patch("sensing.ask_model", return_value="NORMAL")
        self.sensing.start()
        self.app = AppTest.from_file(str(APP), default_timeout=15).run()
        self.app.text_input(key="api_key").set_value("fake-test-key").run()

    def tearDown(self):
        self.sensing.stop()
        self.mock_market.stop()
        self.mock_model.stop()

    def click(self, label):
        next(button for button in self.app.button if button.label == label).click().run()
        self.assertEqual(len(self.app.exception), 0, [e.message for e in self.app.exception])

    def test_chat_target_round_debate_end_and_clear(self):
        self.app.chat_input[0].set_value("@Bull 我想核实投资逻辑").run()
        self.assertEqual(len(self.app.exception), 0)
        self.assertEqual(self.model.call_count, 1)
        self.click("围绕当前话题开启圆桌")
        self.assertEqual(self.model.call_count, 5)
        self.app.chat_input[0].set_value("@Bear 你的证据是什么？").run()
        self.assertEqual(self.model.call_count, 6)
        self.click("机会与风险辩论")
        self.assertEqual(self.model.call_count, 10)
        self.click("结束圆桌")
        self.assertFalse(self.app.session_state["council_session"].active)
        self.assertEqual(self.model.call_count, 10)
        self.click("开启新的对话")
        self.assertEqual(self.app.session_state["council_session"].messages, [])
        self.assertFalse(self.app.checkbox(key="use_profile").value)

    def test_daily_review_form_validation_and_submit(self):
        self.app.radio(key="scene").set_value("每日交易复盘").run()
        self.click("开启复盘圆桌")
        self.assertTrue(any("至少填写" in item.value for item in self.app.warning))
        self.assertEqual(self.model.call_count, 0)
        next(item for item in self.app.text_input if item.label == "复盘的股票").set_value("002594")
        next(item for item in self.app.text_area if item.label == "当时为什么这样决定？").set_value("朋友推荐，想核查依据")
        self.click("开启复盘圆桌")
        self.assertEqual(self.model.call_count, 4)
        session = self.app.session_state["council_session"]
        self.assertIsNotNone(session.review)
        self.assertTrue(session.active)
        self.click("结束圆桌")
        self.assertIsNone(self.app.session_state["council_session"].review)

    def test_failure_retry_keeps_completed_replies(self):
        from llm import ModelError
        self.app.radio(key="chat_mode").set_value("圆桌会议").run()
        self.model.side_effect = ["第一位成功", ModelError("模拟连接失败")]
        self.app.chat_input[0].set_value("讨论一个投资想法").run()
        self.assertEqual(len(self.app.exception), 0)
        self.assertEqual(len(self.app.session_state["council_session"].job.results), 1)
        self.model.side_effect = None
        self.click("继续剩余发言")
        self.assertEqual(self.model.call_count, 5)  # one failed + four successful, no duplicate Bull
        self.assertIsNone(self.app.session_state["council_session"].job)


class InvitationUITests(unittest.TestCase):
    @patch("sensing.ask_model", return_value="INVITE")
    @patch("agents.get_market_context", return_value="无行情")
    @patch("agents.ask_model", return_value="模拟主持人回复")
    def test_pending_invitation_does_not_block_chat_and_decline_cools_down(self, model, market, sensing):
        app = AppTest.from_file(str(APP)).run()
        app.text_input(key="api_key").set_value("fake-test-key").run()
        app.chat_input[0].set_value("我怕错过上涨机会").run()
        self.assertTrue(app.session_state["council_session"].invitation.pending)
        self.assertFalse(app.chat_input[0].disabled)
        app.chat_input[0].set_value("先不用，我想继续聊聊").run()
        self.assertFalse(app.session_state["council_session"].invitation.pending)
        self.assertEqual(sensing.call_count, 1)
        self.assertEqual(model.call_count, 2)
        self.assertEqual(len(app.exception), 0)


class CompanionUITests(unittest.TestCase):
    def test_opt_in_and_decline_no_model_calls(self):
        import io
        import json
        payload = {"events": [{"code": "002594", "recorded_at": "2026-11-29T20:00:00+08:00", "url": "https://basic.10jqka.com.cn/002594/"}], "counts_last_60s": {"002594": 3}}
        with patch("urllib.request.urlopen", side_effect=lambda *a, **k: io.BytesIO(json.dumps(payload).encode())) as bridge, patch("agents.ask_model") as model:
            app = AppTest.from_file(str(APP.parent / "companion/companion_app.py")).run()
            bridge.assert_not_called()
            next(item for item in app.checkbox if item.label == "连接本机公开页桥接").set_value(True).run()
            bridge.assert_not_called()
            next(item for item in app.text_input if item.label == "本次桥接配对码").set_value("fake-pairing-token")
            next(item for item in app.button if item.label == "刷新主动记录的公开页事件").click().run()
            self.assertTrue(any(item.label == "邀请反思圆桌" for item in app.button))
            next(item for item in app.button if item.label == "暂时不需要").click().run()
            self.assertFalse(any(item.label == "邀请反思圆桌" for item in app.button))
            model.assert_not_called()
            self.assertEqual(len(app.exception), 0)


if __name__ == "__main__":
    unittest.main()
