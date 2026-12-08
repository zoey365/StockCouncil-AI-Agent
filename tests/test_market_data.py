"""All providers and models mocked. Never probe an externally blocked source."""
import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import agents
import market
import market_data as md
from market_charts import daily_chart_spec


def bars(n=200, source='tencent', start='2025-01-01'):
    close = np.arange(n, dtype=float) / 10 + 20
    frame = pd.DataFrame({'date': pd.bdate_range(start, periods=n), 'open': close-.2, 'close': close,
                          'high': close+1, 'low': close-1, 'volume': np.full(n, 10000.),
                          'amount': close*10000, 'turnover': np.full(n, .05)})
    if source == 'eastmoney':
        frame.columns = md.BAR_COLUMNS[:8]
        frame['成交量'] /= 100
        frame['换手率'] *= 100
    return frame


class DataTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.gate = md.SourceGate(Path(self.temp.name)/'state.json', initial_em_hold=0)
        self.patches = [patch('market_data.GATE', self.gate),
                        patch('market_data.ak.stock_zh_a_hist_em', return_value=bars(source='eastmoney')),
                        patch('market_data.ak.stock_zh_a_hist_tx', return_value=bars()),
                        patch('market_data.ak.stock_financial_report_sina'),
                        patch('market_data.ak.stock_zh_valuation_baidu')]
        self.gate_mock, self.em, self.tx, self.report, self.valuation = [p.start() for p in self.patches]
        md.get_stock_history.clear(); md._report.clear(); md._valuation.clear()

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()
        self.temp.cleanup()

    def test_symbol_prefix_suffix_and_mismatch(self):
        for value, want in [('688256','sh688256'), ('SH688256','sh688256'), ('000001.SZ','sz000001'), ('920599','bj920599'), ('430047','bj430047')]:
            self.assertEqual(md.stock_symbol(value)[1], want)
        for bad in ['sz688256', '688256.SZ', '123456', '510300', '900901', '200002', '688256;']:
            with self.assertRaises(ValueError):
                md.stock_symbol(bad)

    def test_sources_normalize_same_units_and_returns(self):
        end = md.cutoff_date('2025-11-01')
        start = md.cutoff_date('2025-01-01')
        tx = md.normalize_bars(bars(), 'tencent', '688256', start, end, 'qfq')
        em = md.normalize_bars(bars(source='eastmoney'), 'eastmoney', '688256', start, end, 'qfq')
        pd.testing.assert_frame_equal(tx, em, check_flags=False)
        self.assertEqual(tx.iloc[0]['成交量'], 10000)
        self.assertEqual(tx.iloc[0]['换手率'], 5)
        self.assertTrue(pd.isna(tx.iloc[0]['涨跌幅']))
        self.assertAlmostEqual(tx.iloc[1]['涨跌幅'], .5)

    def test_primary_cache_canonical_key_and_defensive_copy(self):
        one = md.get_stock_history('SH688256','2025-11-01')
        one.iloc[0, 2] = 999
        two = md.get_stock_history('688256.SH','2025-11-01')
        self.assertNotEqual(two.iloc[0]['收盘'], 999)
        self.assertTrue(two.attrs['cache_hit'])
        self.em.assert_called_once(); self.tx.assert_not_called()
        self.assertEqual(self.em.call_args.kwargs['adjust'], '')
        self.assertGreater(len(two), 130)

    def test_cache_expiry(self):
        with patch('market_data.time.monotonic', return_value=100):
            md.get_stock_history('688256','2025-11-01')
        with patch('market_data.time.monotonic', return_value=221):
            md.get_stock_history('688256','2025-11-01')
        self.assertEqual(self.em.call_count, 2)

    def test_concurrent_agents_single_fetch(self):
        with ThreadPoolExecutor(max_workers=5) as pool:
            result = list(pool.map(lambda _: md.get_stock_history('688256','2025-11-01'), range(5)))
        self.assertEqual(len(result), 5); self.em.assert_called_once()

    def test_rate_limit_fallback_global_across_symbols_and_instances(self):
        class Push2RateLimitError(Exception):
            pass
        self.em.side_effect = Push2RateLimitError('private provider text')
        one = md.get_stock_history('688256','2025-11-01')
        two = md.get_stock_history('000001','2025-11-01')
        self.assertEqual(one.attrs['source_id'], 'tencent')
        self.assertIn('冷却中', str(two.attrs['provider_status']))
        self.em.assert_called_once()
        shared = md.SourceGate(self.gate.path, initial_em_hold=0)
        with self.assertRaises(md.DataUnavailable):
            shared.run('eastmoney', lambda: self.fail('must not probe'))
        self.assertNotIn('private', str(two.attrs))

    def test_initial_hold_no_em_request(self):
        with patch('market_data.GATE', md.SourceGate(Path(self.temp.name)/'fresh.json')):
            result = md.get_stock_history('688256','2025-11-01')
        self.em.assert_not_called(); self.tx.assert_called_once()
        self.assertEqual(result.attrs['source_id'], 'tencent')
        self.assertEqual(self.tx.call_args.kwargs['symbol'], 'sh688256')

    def test_cooldown_does_not_extend_and_repeated_ban_backoff(self):
        clock = [100.]
        gate = md.SourceGate(Path(self.temp.name)/'clock.json', initial_em_hold=0, clock=lambda: clock[0])
        def limited():
            raise RuntimeError('429')
        with self.assertRaises(md.DataUnavailable):
            gate.run('eastmoney', limited)
        before = json.loads(gate.path.read_text())['eastmoney']['until']
        clock[0] = 101
        with self.assertRaises(md.DataUnavailable):
            gate.run('eastmoney', lambda: self.fail('unexpected request'))
        self.assertEqual(json.loads(gate.path.read_text())['eastmoney']['until'], before)
        clock[0] = before + 1
        with self.assertRaises(md.DataUnavailable):
            gate.run('eastmoney', limited)
        after = json.loads(gate.path.read_text())['eastmoney']['until']
        self.assertEqual(after - clock[0], 12000)  # seed strike=1, then 2 and 3

    def test_both_fail_negative_cache_no_exception_leak(self):
        self.em.side_effect = RuntimeError('private token')
        self.tx.side_effect = RuntimeError('private url')
        for _ in range(2):
            with self.assertRaises(md.DataUnavailable) as err:
                md.get_stock_history('688256','2025-11-01')
            self.assertIn('没有可用报价', str(err.exception))
            self.assertNotIn('private', str(err.exception))
        self.em.assert_called_once(); self.tx.assert_called_once()

    def test_empty_or_schema_changed_primary_falls_back(self):
        self.em.return_value = pd.DataFrame()
        result = md.get_stock_history('688256','2025-11-01')
        self.assertEqual(result.attrs['source_id'], 'tencent')
        md.get_stock_history.clear()
        self.tx.return_value = pd.DataFrame({'wrong': [1]})
        with self.assertRaises(md.DataUnavailable):
            md.get_stock_history('000001','2025-11-01')

    def test_normalization_missing_optional_invalid_required_and_duplicates(self):
        frame = bars(20).drop(columns=['amount','turnover'])
        start, end = md.cutoff_date('2025-01-01'), md.cutoff_date('2025-03-01')
        normalized = md.normalize_bars(frame, 'tencent', '688256', start, end, '')
        self.assertEqual(normalized.attrs['missing']['成交额'], 20)
        doubled = pd.concat([frame,frame])
        self.assertEqual(len(md.normalize_bars(doubled,'tencent','688256',start,end,'')),20)
        frame.loc[5,'close'] = np.nan
        with self.assertRaises(md.DataUnavailable):
            md.normalize_bars(frame,'tencent','688256',start,end,'')

    def test_historical_filter_before_indicators_and_disable_qfq(self):
        self.em.return_value = bars(300, source='eastmoney')
        frame = md.get_stock_history('688256','2025-06-30T10:30:00',adjust='qfq')
        self.assertLess(str(frame.iloc[-1]['日期'].date()), '2025-06-30')
        self.assertEqual(frame.attrs['adjust'], '')
        self.assertIn('强制不复权', str(frame.attrs['notes']))
        self.assertEqual(self.em.call_args.kwargs['end_date'],'20250629')
        with self.assertRaises(ValueError):
            md.get_stock_history('688256','2099-01-01')
        with self.assertRaises(ValueError):
            md.get_stock_history('688256','2099-01-01T10:30:00')

    def test_indicators_match_reference_and_prefix_invariance(self):
        frame = md.get_stock_history('688256','2025-11-01')
        result = md.calculate_indicators(frame, md.INDICATORS)
        close = frame['收盘']
        dif = close.ewm(span=12,adjust=False).mean() - close.ewm(span=26,adjust=False).mean()
        dea = dif.ewm(span=9,adjust=False).mean()
        self.assertAlmostEqual(result.iloc[-1]['DIF'], dif.iloc[-1])
        self.assertAlmostEqual(result.iloc[-1]['MACD柱'], 2*(dif.iloc[-1]-dea.iloc[-1]))
        self.assertTrue(result['DIF'].iloc[:129].isna().all())
        self.assertAlmostEqual(result.iloc[-1]['MA20'], close.tail(20).mean())
        self.assertAlmostEqual(result.iloc[-1]['BOLL上'], close.tail(20).mean()+2*close.tail(20).std(ddof=0))
        self.assertEqual(result.iloc[-1]['RSI14'],100)
        prefix = md.calculate_indicators(frame.iloc[:170],md.INDICATORS)
        pd.testing.assert_frame_equal(prefix, result.iloc[:170])
        # K/D seed is 50; first valid RSV has one smoothing step.
        rsv=(close.iloc[8]-frame['最低'].iloc[:9].min())/(frame['最高'].iloc[:9].max()-frame['最低'].iloc[:9].min())*100
        self.assertAlmostEqual(result.iloc[8]['K'], 50*2/3+rsv/3)

    def test_short_flat_series_and_no_data(self):
        frame = bars(20,source='eastmoney')
        for c in ['开盘','收盘','最高','最低']:
            frame[c]=10.
        data=md.calculate_indicators(frame, md.INDICATORS)
        self.assertEqual(data.iloc[-1]['RSI14'],50)
        self.assertEqual(data.iloc[-1]['K'],50)
        self.assertTrue(data['DIF'].isna().all())
        self.assertIn('数据不足',str(data.attrs['indicator_notes']))
        empty=md.calculate_indicators(frame.iloc[:0],md.INDICATORS)
        self.assertTrue(empty.empty)

    def test_fundamental_disclosure_and_update_asof_filter(self):
        self.report.return_value=pd.DataFrame({'报告日':['20250331','20250630','20250930'],
            '公告日期':['20250430',None,'20251030'], '更新日期':['2025-04-30','2025-07-20','2025-11-15'],
            '营业收入':[123,999,888], '币种':['CNY']*3})
        text=md.get_fundamental_context('688256','2025-11-01',('利润表',),('市盈率(TTM)',))
        self.assertIn('报告期2025-03-31',text)
        self.assertIn('123',text); self.assertNotIn('999',text); self.assertNotIn('888',text)
        self.assertIn('披露日期2025-04-30',text)
        self.valuation.assert_not_called()
        self.report.assert_called_once_with(symbol='sh688256',indicator='利润表')

    def test_fundamental_current_unknown_disclosure_and_valuation(self):
        self.report.return_value=pd.DataFrame({'报告日':['20250630'],'营业收入':[123]})
        self.valuation.return_value=pd.DataFrame({'date':['2025-10-20'],'value':[32.]})
        text=md.get_fundamental_context('688256',reports=('利润表',),valuations=('市盈率(TTM)',))
        self.assertIn('未知，无法核验披露可用性',text)
        self.assertIn('32.0倍',text)
        self.assertIn('报告期与披露日期未提供',text)
        self.assertIn('缺失/不可用',text)

    def test_fundamental_unavailable_is_explicit(self):
        self.report.side_effect=RuntimeError('private exception')
        self.valuation.side_effect=RuntimeError('private exception')
        text=md.get_fundamental_context('688256',reports=('利润表',),valuations=('市净率',))
        self.assertIn('暂不可用',text); self.assertNotIn('private',text)

    def test_routing_pure_psychology_never_calls_provider_even_in_round(self):
        for text in ['我很焦虑','@Psychology 我买了688256以后很后悔','002594亏损让我害怕']:
            context=market.get_market_context(text,force=True)
            self.assertIn('未请求',context)
        self.em.assert_not_called(); self.report.assert_not_called(); self.tx.assert_not_called()

    def test_routing_fundamental_technical_and_shared_council(self):
        self.report.return_value=pd.DataFrame()
        market.get_market_context('688256财报')
        self.em.assert_not_called(); self.report.assert_called_once()
        md._report.clear()
        with patch('agents.ask_model',return_value='mock') as model:
            job=agents.create_job([{'role':'user','content':'688256 MACD和RSI是多少'}])
            while not job.complete:
                agents.advance_job(job,'fake','mock')
        self.em.assert_called_once(); self.assertEqual(model.call_count,4)
        self.assertIn('柱=2',job.market_context)
        self.assertIn('RSI14',job.market_context)
        # Indicator-only route must not fetch the financial endpoint.
        self.assertEqual(self.report.call_count,1)

    def test_context_date_time_routing_and_exchange_validation(self):
        with patch('market.get_stock_history', return_value=md.get_stock_history('688256','2025-11-01')) as get_history:
            market.get_market_context('截至2025-06-30 10:30 688256的MACD')
            get_history.assert_called_once_with('688256','2025-06-30 10:30')
        self.assertEqual(market.resolve_stock('sz688256行情').status,'invalid')

    def test_chart_has_candles_volume_and_macd_no_nan_json(self):
        data=md.get_stock_history('688256','2025-11-01')
        spec=daily_chart_spec(data)
        self.assertEqual(len(spec['vconcat']),3)
        json.dumps(spec,allow_nan=False)
        import altair as alt
        alt.VConcatChart.from_dict(spec,validate=True)

class ChartUITests(unittest.TestCase):
    def test_chart_is_explicit_retains_on_rerun_and_removes_stale_data_on_failure(self):
        from streamlit.testing.v1 import AppTest
        app_path=Path(__file__).resolve().parents[1]/'app.py'
        raw=bars(200,source='eastmoney')
        data=md.normalize_bars(raw,'eastmoney','688256',md.cutoff_date('2025-01-01'),md.cutoff_date('2025-11-01'),'')
        with patch('streamlit.secrets',{}), patch('market_data.get_stock_history',return_value=data) as get_data, patch('agents.ask_model') as model:
            app=AppTest.from_file(str(app_path)).run()
            get_data.assert_not_called()
            next(x for x in app.text_input if x.label=='图表股票代码').set_value('688256')
            next(x for x in app.button if x.label=='查询日线图表').click().run()
            self.assertEqual(len(app.exception),0)
            self.assertIsNotNone(app.session_state['daily_chart_data'])
            app.run(); get_data.assert_called_once(); model.assert_not_called()
            get_data.side_effect=md.DataUnavailable('no bars')
            next(x for x in app.button if x.label=='查询日线图表').click().run()
            self.assertTrue(any('没有可用日线' in x.value for x in app.warning))
            self.assertNotIn('daily_chart_data',app.session_state)
            self.assertEqual(len(app.exception),0)


if __name__=='__main__':
    unittest.main()
