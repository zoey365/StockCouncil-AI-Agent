"""Verify actual outgoing messages, staged failures, partial edits and fictional OCR."""
import json
import unittest
from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
import pandas as pd
from streamlit.testing.v1 import AppTest
from pathlib import Path
import agents
from evidence import ToolContext, chart_state
import market
import market_data as md
import review_import as ri
from session import CouncilSession
from synthetic_grouped import fixture
from test_market_data import bars
import test_review_import as base
trade, png = base.trade, base.png

APP=Path(__file__).resolve().parents[1]/'app.py'

def bundle():
    return {'schema_version':1,'symbol':'688256','scope':'本轮工具实际返回','status':'已返回',
            'history':{'status':'可用','source':'腾讯财经','data_date':'2026-11-20','fields':[{'field':'收盘','value':20,'unit':'元','status':'可用'}]},
            'fundamentals':{'datasets':[{'kind':'利润表','source':'新浪财经','report_period':'2026-09-30','disclosed_at':'2026-10-30','status':'部分可用','fields':[
                {'field':'营业收入','value':1234,'unit':'元','status':'可用'},{'field':'ROE','value':None,'unit':'%','status':'缺失'}]},
                {'kind':'估值','source':'百度股市通','status':'可用','data_date':'2026-11-20','fields':[{'field':'市盈率(TTM)','value':12,'unit':'倍','status':'可用'},{'field':'市净率','value':2,'unit':'倍','status':'可用'}]}]}}

class EvidenceTests(unittest.TestCase):
    def test_all_actual_messages_followups_summary_and_target(self):
        calls=[];session=CouncilSession()
        context=ToolContext(bundle())
        with patch('agents.get_market_context',return_value=context) as tool,patch('agents.ask_model',side_effect=lambda k,m,msg:calls.append(msg) or '回复'):
            session.start('688256 MACD 基本面和估值',action='round');session.resume('fake','mock',present_tools=lambda p,f:{'symbol':'688256','status':'已提交前端渲染','panels':['K线','成交量','MACD']})
            for i in [0,1,3]:
                body=calls[i][-1]['content']
                for fact in ['腾讯财经','新浪财经','百度股市通','1234','市净率','ROE','缺失','已提交前端渲染']:
                    self.assertIn(fact,body)
            self.assertNotIn('1234',calls[2][-1]['content'])
            for prompt,action in [('继续下一轮','round'),('请总结','synthesis'),('@Moderator 哪些有数据','round'),('@Bear 证据呢','round')]:
                tool.return_value=ToolContext({'status':'未请求','symbol':None})
                session.start(prompt,action=action);session.resume('fake','mock')
                self.assertIn('1234',calls[-1][-1]['content']);self.assertIn('之前查询',calls[-1][-1]['content']);self.assertIn('已提交前端渲染', calls[-1][-1]['content'])
            # Pure psychological target still receives no stock facts.
            session.start('@Psychology 我很焦虑',action='round');session.resume('fake','mock')
            self.assertNotIn('1234',calls[-1][-1]['content'])
    def test_new_symbol_or_failed_query_does_not_reuse_old(self):
        session=CouncilSession(messages=[{'role':'assistant','speaker':'Bull','content':'旧','market_evidence':bundle()}],active=True)
        with patch('agents.get_market_context',return_value=ToolContext({'status':'未请求'})),patch('agents.ask_model',return_value='答') as model:
            session.start('我想讨论600000',action='round');session.resume('f','m')
            self.assertNotIn('1234',str(model.call_args))
        with patch('agents.get_market_context',return_value=ToolContext({'symbol':'688256','status':'不可用'})),patch('agents.ask_model',return_value='答') as model:
            session.start('688256财报',action='round');session.resume('f','m')
            self.assertNotIn('1234',str(model.call_args))
    def test_frontend_render_happens_before_model_and_failure_is_reported(self):
        from market_charts import render_chart
        frame=md.normalize_bars(bars(),'tencent','688256',md.cutoff_date('2025-01-01'),md.cutoff_date('2025-11-01'),'')
        fake=MagicMock();fake.vega_lite_chart.side_effect=RuntimeError('fake failure')
        state=render_chart(fake,frame);self.assertEqual(state['status'],'渲染失败')
        context=ToolContext(bundle(),frame)
        with patch('agents.get_market_context',return_value=context),patch('agents.ask_model',return_value='答') as model:
            job=agents.create_job([{'role':'user','content':'688256 MACD'}],charts=[chart_state(frame,'已提交前端渲染')])
            agents.advance_job(job,'f','m',lambda p,f:state)
            self.assertIn('渲染失败',model.call_args.args[-1][-1]['content'])
    def test_finance_yoy_and_explicit_roe_only(self):
        data=pd.DataFrame({'报告日':['20250930','20260930'],'公告日期':['20251030','20261030'], '更新日期':['2025-10-30','2026-10-30'],
                           '营业收入':[100,125],'归属于母公司所有者的净利润':[20,22], '净资产收益率(%)':[8,9]})
        with patch('market_data._report',return_value=data):
            result=md.get_fundamental_data('688256',reports=('利润表',))
            values={f['field']:f for f in result['datasets'][0]['fields']}
            self.assertEqual(values['营业收入同比']['value'],25)
            self.assertAlmostEqual(values['归母净利润同比']['value'],10)
            self.assertEqual(values['ROE']['value'],9)
            self.assertIn('2025-09-30',values['营业收入同比']['method'])
        with patch('market_data._report',return_value=data.tail(1).drop(columns=['净资产收益率(%)'])):
            result=md.get_fundamental_data('688256',reports=('利润表',))
            values={f['field']:f for f in result['datasets'][0]['fields']}
            self.assertIsNone(values['营业收入同比']['value']);self.assertIsNone(values['ROE']['value'])
    def test_finance_panel_shows_actual_sources_and_tables(self):
        with patch('streamlit.secrets',{}),patch('agents.get_market_context',return_value=ToolContext(bundle())),patch('agents.ask_model',return_value='模拟'):
            app=AppTest.from_file(str(APP)).run();app.text_input(key='api_key').set_value('fake').run()
            app.chat_input[0].set_value('688256基本面和估值').run()
            self.assertFalse(app.exception)
            self.assertGreaterEqual(len(app.dataframe),3)
            self.assertTrue(any('新浪财经' in str(x.value) for x in app.markdown))

class GroupTests(unittest.TestCase):
    def test_seven_grouped_records_without_codes_and_no_lot_merge(self):
        cells,expected=fixture();batch=ri.records_from_ocr(cells)
        self.assertEqual([asdict(r) for r in batch],expected);self.assertFalse(batch.issues)
        self.assertEqual(len(batch),7);self.assertTrue(all(r.code is None for r in batch))
        self.assertEqual(batch[0].record_type,'未知')
    def test_year_must_be_explicit_and_no_amount_as_price(self):
        cells,_=fixture();cells=[c for c in cells if c['text']!='2026-06']
        batch=ri.records_from_ocr(cells);self.assertIsNone(batch[0].date);self.assertTrue(any(i['column']=='日期' for i in batch.issues))
        cells,_=fixture();cells=[c for c in cells if c['text']!='价格/数量']
        batch=ri.records_from_ocr(cells);self.assertTrue(all(r.price is None for r in batch))
    def test_partial_model_and_normalization_keep_bad_row(self):
        rows=[dict(asdict(trade()),date='2026/6/18',time='9:05',side='证券买入',price='1,234.50',quantity='1,000',code=None),
              dict(asdict(trade()),date='06-19',name=None,group_name='示例甲',price='bad',side='SELL')]
        result=ri.parse_partial_records(json.dumps({'records':rows}))
        self.assertEqual(len(result),2)
        self.assertEqual((result[0].date,result[0].time,result[0].price,result[0].quantity),('2026-06-18','09:05',1234.5,1000))
        self.assertEqual(result[1].date,'2026-06-19');self.assertEqual(result[1].name,'示例甲')
        self.assertEqual(result.drafts[1]['price'],'bad');self.assertIsNone(result[1].price)
        self.assertEqual(result.issues[0]['row'],2);self.assertEqual(result.issues[0]['column'],'成交价')
    def test_bad_direction_or_quantity_preserves_card_and_price(self):
        cells,_=fixture()
        next(c for c in cells if c['text']=='买入')['text']='买人'
        next(c for c in cells if c['text']=='300')['text']='坏数量'
        batch=ri.records_from_ocr(cells)
        self.assertEqual(len(batch),7)
        self.assertIsNone(batch[1].side);self.assertEqual(batch[2].price,11.53)
        self.assertIsNone(batch[2].quantity)
        self.assertTrue(any(i['row']==2 and i['column']=='买卖' for i in batch.issues))
        self.assertTrue(any(i['row']==3 and i['column']=='数量' for i in batch.issues))
    def test_full_date_group_and_bad_thousands(self):
        cells,_=fixture()
        next(c for c in cells if c['text']=='2026-06')['text']='2026年6月18日'
        for c in cells:
            if c['text'].startswith('06-18 '): c['text']=c['text'][6:]
        batch=ri.records_from_ocr(cells)
        self.assertTrue(all(r.date=='2026-06-18' for r in batch))
        raw=dict(asdict(trade()),price='1,2,3')
        batch=ri.parse_partial_records(json.dumps({'records':[raw]}))
        self.assertIsNone(batch[0].price);self.assertEqual(batch.issues[0]['column'],'成交价')
    def test_cloud_unmarked_missing_name_stays_unknown(self):
        result=ri.parse_partial_records(json.dumps({'records':[asdict(trade()),dict(asdict(trade()),name=None,code=None)]}))
        self.assertIsNone(result[1].name)
    def test_network_and_refusal_and_schema_diagnostics(self):
        factory=MagicMock();client=factory.return_value.__enter__.return_value
        client.chat.completions.create.side_effect=TimeoutError('SECRET')
        with self.assertRaises(ri.ImportErrorSafe) as caught:ri.recognize_cloud([png()],'fake','gpt-4o-mini',consent=True,client_factory=factory)
        self.assertEqual(caught.exception.stage,'网络')
        client.chat.completions.create.side_effect=None
        client.chat.completions.create.return_value=SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(refusal='SECRET',content=None))])
        with self.assertRaises(ri.ImportErrorSafe) as caught:ri.recognize_cloud([png()],'fake','gpt-4o-mini',consent=True,client_factory=factory)
        self.assertEqual(caught.exception.stage,'模型响应');self.assertNotIn('SECRET',str(caught.exception))
        batch=ri.parse_partial_records(json.dumps({'records':[dict(asdict(trade()),account='NEVER_SURFACE'),{'name':'示例甲'}]}))
        self.assertEqual(len(batch),2);self.assertEqual(batch.diagnostics['stage'],'schema/字段校验')
        self.assertNotIn('NEVER_SURFACE',str(batch.drafts));self.assertNotIn('NEVER_SURFACE',str(batch.issues))
    def test_candidates_exact_only(self):
        result=ri.exact_name_candidates(['示例甲','示例'],pd.DataFrame({'code':['000001','600000'],'name':['示例甲','示例乙']}))
        self.assertEqual(result,{'示例甲':['000001'],'示例':[]})
    def test_cloud_staged_sanitized_failures(self):
        for status,stage in [(401,'授权'),(403,'授权'),(400,'模型能力'),(404,'模型能力'),(429,'限流'),(500,'请求异常')]:
            factory=MagicMock();err=RuntimeError('SECRET_PIXELS fake-key raw-trades');err.status_code=status
            factory.return_value.__enter__.return_value.chat.completions.create.side_effect=err
            with self.assertRaises(ri.ImportErrorSafe) as caught:ri.recognize_cloud([png()],'fake-key','gpt-4o-mini',consent=True,client_factory=factory)
            self.assertIn(stage,caught.exception.stage);self.assertNotIn('SECRET',str(caught.exception));self.assertNotIn('raw-trades',str(caught.exception))
            self.assertEqual(factory.return_value.__enter__.return_value.chat.completions.create.call_count,1)
        for response,stage in [(SimpleNamespace(choices=[]),'模型响应'),(SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='bad'))]),'JSON解析')]:
            factory=MagicMock();factory.return_value.__enter__.return_value.chat.completions.create.return_value=response
            with self.assertRaises(ri.ImportErrorSafe) as caught:ri.recognize_cloud([png()],'fake','gpt-4o-mini',consent=True,client_factory=factory)
            self.assertEqual(caught.exception.stage,stage)

class PartialUITests(unittest.TestCase):
    setUp = base.ImportUITests.setUp
    click = base.ImportUITests.click
    draft = base.ImportUITests.draft
    check = base.ImportUITests.check
    def test_bad_row_does_not_block_good_row_and_draft_survives_review(self):
        self.draft([trade(code=None),trade(code=None,name='示例乙')])
        version=self.app.session_state['_ri_version']
        self.app.session_state[f'_ri_editor_{version}']={'edited_rows':{1:{'price':'bad'}},'added_rows':[],'deleted_rows':[]}
        self.app.run();self.assertFalse(self.app.exception)
        self.assertEqual(self.app.session_state['_ri_draft'][1]['price'],'bad')
        self.check('我已核对上述全部必要字段');self.click('确认记录，选择逐笔复盘')
        selector=next(x for x in self.app.multiselect if x.label.startswith('选择一笔'))
        self.assertEqual(len(selector.options),1)
        selector.set_value([0]).run()
        next(x for x in self.app.text_area if x.label=='当时为什么这样操作？').set_value('记不清')
        next(x for x in self.app.checkbox if x.label.startswith('同意将仅这笔')).set_value(True)
        self.click('开始这笔的四角色复盘');self.click('结束圆桌')
        self.assertEqual(self.app.session_state['_ri_draft'][1]['price'],'bad')
        self.assertEqual(len(self.app.session_state['_ri_draft']),2)
    def test_hidden_upload_widget_keeps_prepared_preview_and_draft(self):
        upload=SimpleNamespace(getvalue=png)
        with patch('streamlit.file_uploader',return_value=[upload]):
            self.app.run();self.draft([trade()])
        # The real uploader is empty after being hidden; prepared pixels remain memory-only.
        self.app.radio(key='review_entry').set_value('手动填写').run()
        self.app.radio(key='review_entry').set_value('上传成交截图').run()
        self.assertEqual(len(self.app.session_state['_ri_draft']),1)
        self.assertEqual(len(self.app.session_state['_ri_saved_previews']),1)
        self.assertFalse(self.app.checkbox(key='_ri_cloud_consent').value)
        self.assertFalse(self.app.checkbox(key='_ri_preview_ok').value)
        self.cloud.assert_not_called()
        self.click('清除截图与导入草稿')
        self.assertNotIn('_ri_saved_previews',self.app.session_state)
    def test_cloud_failure_consumes_consent_retains_draft(self):
        upload=SimpleNamespace(getvalue=png)
        with patch('streamlit.file_uploader',return_value=[upload]):
            self.app.run();self.draft([trade()]);self.check('已核对以上处理后预览')
            self.app.checkbox(key='_ri_cloud_consent').set_value(True).run()
            self.cloud.side_effect=ri.ImportErrorSafe('JSON解析：模拟错误',stage='JSON解析')
            self.click('发送这批图片识别一次')
            self.assertFalse(self.app.checkbox(key='_ri_cloud_consent').value)
            self.assertEqual(len(self.app.session_state['_ri_draft']),1)
            self.assertEqual(self.app.session_state['_ri_diagnostic']['stage'],'JSON解析')
