import unittest
import tempfile
import market_data
from unittest.mock import patch

import pandas as pd

import agents
import market
from llm import ModelError
from review import DecisionReview
from sensing import InvitationState, detect_reflection_need
from session import CouncilSession


class CoreTests(unittest.TestCase):
    def review(self):
        return DecisionReview("比亚迪002594", "2026-11-20T10:30:00", "买入", "独立理由ALPHA",
                              "当时证据BEFORE", ("兴奋",), "盈利RESULT", "事后事实AFTER", "反思LATER").validate()

    @patch("agents.get_market_context", return_value="未调用外部行情")
    def test_review_information_barrier_and_profile_roles(self, market_tool):
        calls = []
        def model(key, name, messages):
            calls.append(messages)
            return "已回应"
        with patch("agents.ask_model", side_effect=model):
            results = agents.run_council("fake", "mock", [{"role": "user", "content": self.review().full_context()}],
                                        "PROFILE_SECRET", review=self.review(), initial_review=True)
        self.assertEqual([m["speaker"] for m in results], ["Bull", "Bear", "Psychology", "Moderator"])
        for call in calls[:3]:
            body = str(call)
            for forbidden in ("RESULT", "AFTER", "LATER"):
                self.assertNotIn(forbidden, body)
            self.assertIn("BEFORE", body)
        self.assertIn("AFTER", str(calls[3]))
        self.assertNotIn("PROFILE_SECRET", str(calls[:2]))
        self.assertIn("PROFILE_SECRET", str(calls[2:]))
        market_tool.assert_not_called()

    @patch("agents.get_market_context", return_value="报价 unavailable")
    @patch("agents.ask_model", return_value="本角色回应")
    def test_target_and_debate_call_counts(self, model, tool):
        targeted = agents.run_council("fake", "mock", [{"role": "user", "content": "@Bear 请解释风险"}])
        self.assertEqual([r["speaker"] for r in targeted], ["Bear"])
        self.assertEqual(model.call_count, 1)
        model.reset_mock()
        debate = agents.run_council("fake", "mock", [{"role": "user", "content": "继续讨论这只股票"}], action="debate")
        self.assertEqual([r["speaker"] for r in debate], ["Bull", "Bear", "Bull", "Moderator"])
        self.assertIn("回应 Bear", str(model.call_args_list[2]))
        self.assertEqual(model.call_count, 4)

    def test_unknown_or_multiple_mentions_do_not_change_session(self):
        session = CouncilSession()
        for text in ("@Unknown 回答", "@Bull @Bear 回答"):
            with self.assertRaises(ValueError):
                session.start(text)
        self.assertEqual(session.messages, [])
        self.assertIsNone(session.job)

    @patch("agents.get_market_context", return_value="无数据")
    def test_partial_round_resumes_without_repeating_success(self, tool):
        session = CouncilSession()
        session.start("讨论002594", action="round")
        with patch("agents.ask_model", side_effect=["Bull已完成", ModelError("不可用")]):
            with self.assertRaises(ModelError):
                session.resume("fake", "mock")
        self.assertEqual(len(session.job.results), 1)
        self.assertEqual(len(session.messages), 2)
        with patch("agents.ask_model", return_value="继续") as model:
            session.resume("fake", "mock")
            self.assertEqual(model.call_count, 3)
        self.assertEqual([r.get("speaker") for r in session.messages[1:]], ["Bull", "Bear", "Psychology", "Moderator"])
        self.assertIsNone(session.job)
        tool.assert_called_once()
        session.end()
        self.assertFalse(session.active)
        self.assertTrue(session.context())  # ending a council retains this session conversation

    def test_invitation_cooldown_dedup_and_active_suppression(self):
        state = InvitationState()
        state.user_turn()
        self.assertTrue(state.eligible("害怕错过", "002594", now=0))
        self.assertFalse(state.eligible("害怕错过", "002594", now=0))
        state.offer("002594")
        state.dismiss(now=0)
        for _ in range(3):
            state.user_turn()
            self.assertFalse(state.eligible("新问题", "600519", now=200))
        state.user_turn()
        self.assertTrue(state.eligible("新问题", "600519", now=200))
        state.user_turn()
        self.assertFalse(state.eligible("另一种说法", "002594", now=300))
        self.assertFalse(state.eligible("更多", "000001", active=True, now=300))
        fresh = InvitationState()
        fresh.user_turn()
        self.assertFalse(fresh.eligible("问题", "x", enabled=False))

    @patch("sensing.ask_model", return_value="INVITE extra")
    def test_malformed_sensing_fails_closed(self, model):
        with self.assertRaises(ValueError):
            detect_reflection_need("fake", "mock", [])


class MarketTests(unittest.TestCase):
    def setUp(self):
        market.get_stock_history.clear()
        market.get_stock_list.clear()
        self.temp = tempfile.TemporaryDirectory()
        self.gate = patch("market_data.GATE", market_data.SourceGate(self.temp.name + "/state.json", initial_em_hold=0))
        self.gate.start()
        self.tx = patch("market_data.ak.stock_zh_a_hist_tx", side_effect=RuntimeError("offline mock backup"))
        self.tx.start()
        self.directory = patch("market.get_stock_list", return_value=pd.DataFrame({
            "code": ["002594", "600519", "000001"], "name": ["比亚迪", "贵州茅台", "平安银行"]}))
        self.directory.start()

    def tearDown(self):
        self.directory.stop()
        self.tx.stop()
        self.gate.stop()
        self.temp.cleanup()

    def test_resolution_codes_names_multiple_and_references(self):
        for text in ("002594怎么样", "SZ002594", "比亚迪", "比亚迪（002594）"):
            self.assertEqual(market.resolve_stock(text).code, "002594")
        self.assertEqual(market.resolve_stock("茅台").code, "600519")
        self.assertEqual(market.resolve_stock("茅台的走势呢").code, "600519")
        self.assertEqual(market.resolve_stock("002594 与600519").status, "ambiguous")
        self.assertEqual(market.resolve_stock("比亚迪和贵州茅台").status, "ambiguous")
        self.assertEqual(market.resolve_stock("123456").status, "invalid")
        history = [{"role": "user", "content": "看看比亚迪"}, {"role": "assistant", "content": "600519"}]
        self.assertEqual(market.resolve_reference("它的走势呢", history).code, "002594")
        self.assertIsNone(market.resolve_reference("你好", history).code)

    @patch("market.get_stock_history", side_effect=RuntimeError("sensitive provider message"))
    def test_no_fabrication_or_exception_leak(self, history):
        text = market.get_market_context("002594行情")
        self.assertIn("没有可用报价", text)
        self.assertNotIn("sensitive", text)
        self.assertIn("未请求", market.get_market_context("我很焦虑"))
        self.assertEqual(history.call_count, 1)

    @patch("market.ak.stock_zh_a_hist_em")
    def test_history_schema_cache_and_asof_filter(self, provider):
        provider.return_value = pd.DataFrame({"日期": ["2026-11-19", "2026-11-20", "2026-11-23"],
            "开盘": [10]*3, "收盘": [11]*3, "最高": [12]*3, "最低": [9]*3, "成交量": [100]*3, "涨跌幅": [1]*3})
        one = market.get_stock_history("002594", "2026-11-20")
        self.assertEqual(len(one), 2)
        one.loc[0, "收盘"] = 999
        two = market.get_stock_history("002594", "2026-11-20")
        self.assertEqual(two.iloc[0]["收盘"], 11)
        provider.assert_called_once()
        market.get_stock_history.clear()
        provider.return_value = pd.DataFrame({"changed": [1]})
        with self.assertRaises(RuntimeError):
            market.get_stock_history("002594")

    @patch("market.ak.stock_zh_a_hist_em", side_effect=RuntimeError("offline"))
    def test_provider_failure_is_briefly_cached(self, provider):
        for _ in range(2):
            with self.assertRaises(RuntimeError):
                market.get_stock_history("002594")
        self.assertEqual(provider.call_count, 1)


class CredentialTests(unittest.TestCase):
    @patch("llm.OpenAI", side_effect=RuntimeError("sk-DO-NOT-EXPOSE"))
    def test_provider_exception_never_exposes_key(self, client):
        import llm
        with self.assertRaises(llm.ModelError) as error:
            llm.ask_model("sk-DO-NOT-EXPOSE", "mock", [])
        self.assertNotIn("sk-DO-NOT-EXPOSE", str(error.exception))
        self.assertEqual(client.call_args.kwargs["max_retries"], 0)
        self.assertEqual(client.call_args.kwargs["timeout"], 45.0)

    @patch("agents.ask_model", return_value="已回应")
    def test_profile_blocked_at_single_agent_boundary(self, model):
        agents.run_agent("Bull", "fake", "mock", [{"role": "user", "content": "核查机会"}], "PRIVATE_PROFILE")
        self.assertNotIn("PRIVATE_PROFILE", str(model.call_args))
        agents.run_agent("Psychology", "fake", "mock", [{"role": "user", "content": "核查动机"}], "PRIVATE_PROFILE")
        self.assertIn("PRIVATE_PROFILE", str(model.call_args))


if __name__ == "__main__":
    unittest.main()
