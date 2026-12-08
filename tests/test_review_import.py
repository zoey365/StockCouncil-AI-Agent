"""Synthetic pixels and fake model only; no real keys or network."""
import io
import json
import unittest
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from PIL import Image
from streamlit.testing.v1 import AppTest
import review_import as ri
from session import CouncilSession

APP=Path(__file__).resolve().parents[1]/'app.py'
def trade(**updates):
    row=dict(date='2026-11-20',time='10:20:30',code='000001',name='示例甲',side='买入',price=12.34,quantity=None,record_type='成交')
    row.update(updates);return ri.validate_record(row)
def png():
    im=Image.new('RGB',(200,120),'white');b=io.BytesIO();im.save(b,'PNG',comment='PRIVATE');return b.getvalue()
def cells(page='已成交记录 2026-11-20'):
    out=[dict(text=page,x=.4,y=.03,height=.02)]
    for y,texts in [(.1,['时间','代码','名称','买卖','成交价','成交量']),(.2,['10:20:30','000001','示例甲','买入','12.34','100'])]:
        for i,t in enumerate(texts):out.append(dict(text=t,x=.1+i*.15,y=y,height=.02))
    return out

class ImportTests(unittest.TestCase):
    def test_strict_json_and_nulls(self):
        row=trade(time=None)
        self.assertEqual(ri.parse_model_records(json.dumps({'records':[asdict(row)]})),[row])
        for obj in [{'records':[dict(asdict(row),account='123')]},{'records':[{'code':'000001'}]},{'trades':[]}]:
            with self.assertRaises(ri.ImportErrorSafe):ri.parse_model_records(json.dumps(obj))
        for text in ['```json\n{}\n```','{"records":[],"records":[]}','{"records":[NaN]}']:
            with self.assertRaises(ri.ImportErrorSafe):ri.parse_model_records(text)
    def test_numeric_and_calendar_validation(self):
        for f,v in [('price',float('inf')),('price',True),('price',-1),('price','12.3'),('quantity',1.5),('quantity',True),('code','1'),('date','2026-02-30'),('time','25:30'),('side','持有'),('record_type','撤单')]:
            with self.subTest(field=f),self.assertRaises(ri.ImportErrorSafe):trade(**{f:v})
        self.assertIsNone(trade().quantity)
    def test_crop_mask_metadata(self):
        with Image.open(io.BytesIO(ri.prepare_image(png(),(0,0,50,100),[(0,0,20,20)]))) as im:
            self.assertEqual(im.size,(100,120));self.assertEqual(im.getpixel((1,1)),(0,0,0));self.assertEqual(im.info,{})
        for raw,crop in [(b'bad',(0,0,100,100)),(png(),(50,0,20,100)),(b'a'*(ri.MAX_BYTES+1),(0,0,100,100))]:
            with self.assertRaises(ri.ImportErrorSafe):ri.prepare_image(raw,crop)
    def test_ocr_explicit_columns_only(self):
        row=ri.records_from_ocr(cells())[0]
        self.assertEqual((row.date,row.price,row.quantity),('2026-11-20',12.34,100))
        self.assertIsNone(ri.records_from_ocr(cells('已成交记录'))[0].date)
        self.assertEqual(ri.records_from_ocr(cells('委托记录 成交价'))[0].record_type,'未知')
        self.assertEqual(ri.records_from_ocr([dict(text='账户资产',x=.5,y=.1)]),[])
        merged=cells();merged[-2]['text']='12.34 100'
        self.assertIsNone(ri.records_from_ocr(merged)[0].price)
    def test_duplicates_only_flagged(self):
        rows=[trade(),trade(),trade(time='10:21:30')]
        self.assertEqual(ri.duplicate_groups(rows),[[0,1]]);self.assertEqual(len(rows),3)
    def test_cloud_blocks_without_consent_or_vision(self):
        factory=MagicMock()
        for consent,model in [(False,'gpt-4o-mini'),(True,'deepseek-reasoner')]:
            with self.assertRaises(ri.ImportErrorSafe):ri.recognize_cloud([png()],'fake',model,consent=consent,client_factory=factory)
        factory.assert_not_called()
    def test_mock_cloud_schema_and_safe_errors(self):
        factory=MagicMock();client=factory.return_value.__enter__.return_value
        client.chat.completions.create.return_value=SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps({'records':[asdict(trade())]})))])
        self.assertEqual(ri.recognize_cloud([png()],'fake-key','gpt-4o-mini',consent=True,client_factory=factory),[trade()])
        self.assertEqual(factory.call_args.kwargs['max_retries'],0)
        self.assertTrue(client.chat.completions.create.call_args.kwargs['response_format']['json_schema']['strict'])
        client.chat.completions.create.side_effect=RuntimeError('fake-key SECRET_PIXELS')
        with self.assertRaises(ri.ImportErrorSafe) as err:ri.recognize_cloud([png()],'fake-key','gpt-4o-mini',consent=True,client_factory=factory)
        self.assertNotIn('fake-key',str(err.exception));self.assertNotIn('SECRET_PIXELS',str(err.exception))
    def test_build_review_unknown_time_no_inferred_emotion(self):
        review=ri.build_trade_review(trade(time=None),dict(reason='记不清',known='BEFORE',outcome='AFTER'))
        self.assertEqual(review.decision_at,'2026-11-20');self.assertEqual(review.emotions,())
        self.assertIn('具体时间未知',review.decision_context());self.assertNotIn('00:00',review.decision_context())
        self.assertIn('日线不是当时盘中信息',review.decision_context())
        for row in [trade(record_type='委托'),trade(record_type='未知'),trade(date=None),trade(price=None),trade(date='2099-01-01')]:
            with self.assertRaises(ValueError):ri.build_trade_review(row,dict(reason='原因'))
    @patch('agents.get_market_context',side_effect=AssertionError('no current bars'))
    def test_one_trade_barrier_and_multiturn(self,market):
        review=ri.build_trade_review(trade(),dict(reason='原因',known='BEFORE',emotion='记不清',outcome='RESULT',later='AFTER'))
        session=CouncilSession();session.messages=[dict(role='user',content='OTHER_TRADE_PRIVATE')];calls=[]
        with patch('agents.ask_model',side_effect=lambda key,model,msg:calls.append(msg) or '模拟回复'):
            session.start(review.full_context(),action='round',review=review);session.resume('fake','mock')
            self.assertEqual([m.get('speaker') for m in session.messages[-4:]],['Bull','Bear','Psychology','Moderator'])
            for body in map(str,calls[:3]):
                self.assertIn('BEFORE',body);self.assertNotIn('RESULT',body);self.assertNotIn('AFTER',body)
            self.assertIn('AFTER',str(calls[3]));self.assertNotIn('OTHER_TRADE_PRIVATE',str(calls));self.assertNotIn('image_url',str(calls))
            session.start('@Bear 补充证据',action='round');session.resume('fake','mock');self.assertEqual(len(calls),5)
        market.assert_not_called()

class ImportUITests(unittest.TestCase):
    def setUp(self):
        self.model=patch('agents.ask_model',return_value='模拟回应').start()
        self.market=patch('agents.get_market_context',return_value='无行情').start()
        self.cloud=patch('review_import.recognize_cloud',return_value=[trade()]).start()
        self.addCleanup(patch.stopall)
        self.app=AppTest.from_file(str(APP),default_timeout=20).run()
        self.app.text_input(key='api_key').set_value('fake-test-key').run()
        self.app.radio(key='scene').set_value('每日交易复盘').run()
        self.app.radio(key='review_entry').set_value('上传成交截图').run()
        self.assertEqual(len(self.app.exception),0)
    def click(self,label):
        next(b for b in self.app.button if b.label==label).click().run()
        self.assertEqual(len(self.app.exception),0,[e.message for e in self.app.exception])
    def draft(self,rows):
        self.app.session_state['_ri_draft']=[asdict(r) for r in rows];self.app.session_state['_ri_version']=100;self.app.run()
    def check(self,prefix):
        next(b for b in self.app.checkbox if b.label.startswith(prefix)).set_value(True).run()
    def test_manual_and_clear_no_model(self):
        self.model.assert_not_called();self.cloud.assert_not_called();self.draft([trade()]);self.click('清除截图与导入草稿')
        self.assertNotIn('_ri_draft',self.app.session_state)
        self.app.radio(key='review_entry').set_value('手动填写').run()
        self.assertTrue(any(x.label=='复盘的股票' for x in self.app.text_input));self.model.assert_not_called()
    def test_queue_questions_one_trade_then_next(self):
        self.draft([trade(),trade(code='600000',name='示例乙')]);self.check('我已核对上述全部必要字段');self.click('确认记录，选择逐笔复盘')
        next(x for x in self.app.multiselect if x.label.startswith('选择一笔')).set_value([0,1]).run()
        self.click('开始这笔的四角色复盘');self.model.assert_not_called()
        next(x for x in self.app.text_area if x.label=='当时为什么这样操作？').set_value('核查自己的证据')
        next(x for x in self.app.text_area if x.label=='当时已经知道什么？').set_value('BEFORE')
        next(x for x in self.app.checkbox if x.label.startswith('同意将仅这笔')).set_value(True)
        self.click('开始这笔的四角色复盘');self.assertEqual(self.model.call_count,4);self.assertNotIn('600000',str(self.model.call_args_list))
        self.click('结束圆桌');self.assertEqual(self.app.session_state['_ri_done'],[0])
        self.assertTrue(any(x.label=='当前复盘哪一笔' for x in self.app.selectbox));self.cloud.assert_not_called();self.market.assert_not_called()
    def test_duplicate_requires_confirmation(self):
        self.draft([trade(),trade()]);self.check('我已核对上述全部必要字段')
        self.assertTrue(next(x for x in self.app.button if x.label=='确认记录，选择逐笔复盘').disabled)
        self.check('我已逐组核对');self.click('确认记录，选择逐笔复盘');self.assertEqual(len(self.app.session_state['_ri_confirmed']),2)
    def test_editor_correction_requires_reconfirmation_and_preserves_unknown(self):
        self.draft([trade()]);self.check('我已核对上述全部必要字段');self.click('确认记录，选择逐笔复盘')
        # Exercise the same edit delta Streamlit receives from its grid widget.
        version=self.app.session_state['_ri_version']
        self.app.session_state[f'_ri_editor_{version}']={'edited_rows':{0:{'price':13.5,'time':''}},'added_rows':[],'deleted_rows':[]}
        self.app.run()
        self.assertFalse(any(x.label.startswith('选择一笔') for x in self.app.multiselect))
        self.check('我已核对上述全部必要字段');self.click('确认记录，选择逐笔复盘')
        row=self.app.session_state['_ri_confirmed'][0]
        self.assertEqual(row['price'],13.5);self.assertIsNone(row['time'])
        self.model.assert_not_called()

    def test_image_change_revokes_preview_and_cloud_permission(self):
        upload=SimpleNamespace(getvalue=png)
        with patch('streamlit.file_uploader',return_value=[upload]):
            self.app.run();self.check('已核对以上处理后预览')
            self.app.checkbox(key='_ri_cloud_consent').set_value(True).run()
            self.app.slider(key='_ri_x_0_0').set_value((0,80)).run()
            self.assertFalse(self.app.checkbox(key='_ri_preview_ok').value)
            self.assertFalse(self.app.checkbox(key='_ri_cloud_consent').value)
            self.cloud.assert_not_called()

    def test_upload_local_and_cloud_permission_consumed(self):
        upload=SimpleNamespace(getvalue=png)
        with patch('streamlit.file_uploader',return_value=[upload]),patch('review_import.local_ocr',return_value=cells()) as local:
            self.app.run();self.check('已核对以上处理后预览');self.click('本地识别（不发送给模型）')
            self.assertEqual(len(self.app.session_state['_ri_draft']),1);local.assert_called_once();self.cloud.assert_not_called();self.model.assert_not_called()
            self.app.checkbox(key='_ri_cloud_consent').set_value(True).run();self.click('发送这批图片识别一次')
            self.cloud.assert_called_once();self.assertFalse(self.app.checkbox(key='_ri_cloud_consent').value)
            self.assertTrue(next(x for x in self.app.button if x.label=='发送这批图片识别一次').disabled)

if __name__=='__main__':unittest.main()
