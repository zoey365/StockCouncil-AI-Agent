"""Conservative grouped-layout extraction and field normalization. No I/O or logging."""
import json
import re
import unicodedata
from datetime import date, time

FIELDS = ('date','time','code','name','side','price','quantity','record_type')
LABELS = dict(zip(FIELDS, ('日期','时间','代码','名称','买卖','成交价','数量','记录类型')))


class RecordBatch(list):
    def __init__(self, records=(), drafts=(), issues=(), diagnostics=None):
        super().__init__(records)
        self.drafts, self.issues = list(drafts), list(issues)
        self.diagnostics = diagnostics or {}


def normalize_field(key, value, year=None):
    if value is None:
        return None
    if isinstance(value, str):
        value = unicodedata.normalize('NFKC', value).strip()
        if value.lower() in {'', 'null', 'none', '不详', '--', 'nan'} or (value == '未知' and key != 'record_type'):
            return None
    if key in {'price','quantity'} and isinstance(value, str):
        clean = re.sub(r'(元/股|元|股)$', '', value).strip()
        if re.fullmatch(r'(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?', clean):
            numeric = float(clean.replace(',',''))
            return int(numeric) if key == 'quantity' and numeric.is_integer() else numeric
    if not isinstance(value, str):
        return value
    if key == 'side':
        return {'买':'买入','卖':'卖出','证券买入':'买入','证券卖出':'卖出','BUY':'买入','SELL':'卖出','B':'买入','S':'卖出'}.get(value.upper(), value)
    if key == 'time':
        value = value.replace('时', ':').replace('分', '').replace('秒', '')
        if re.fullmatch(r'\d{1,2}:\d{2}(?::\d{2})?', value):
            parts = value.split(':')
            value = ':'.join(p.zfill(2) for p in parts)
            time.fromisoformat(value)
            return value
    if key == 'date':
        value = value.replace('年','-').replace('月','-').replace('日','').replace('/','-').replace('.','-')
        if re.fullmatch(r'\d{1,2}-\d{1,2}', value) and year:
            value = f'{year}-{value}'
        if re.fullmatch(r'\d{4}-\d{1,2}-\d{1,2}', value):
            return date(*map(int, value.split('-'))).isoformat()
    if key == 'code':
        match = re.fullmatch(r'(?:(?:SH|SZ|BJ))?(\d{6})(?:\.(?:SH|SZ|BJ))?', value, re.I)
        if match: return match.group(1)
    return value


def normalize_rows(raw_rows, validate, record_class):
    records, drafts, issues = [], [], []
    year, name, group_id = None, None, None
    for index, raw in enumerate(raw_rows):
        if not isinstance(raw, dict):
            issues.append({'row': index+1, 'column':'整行', 'message':'不是记录对象；请手动填写'})
            raw = {}
        # Group context must be explicit. Do not inherit a missing trade date or direction.
        if raw.get('year') is not None:
            candidate = str(raw['year'])
            year = int(candidate) if re.fullmatch(r'20\d{2}', candidate) else None
        elif isinstance(raw.get('date'), str) and re.match(r'^20\d{2}[-/年.]', raw['date']):
            year = int(raw['date'][:4])
        current_name = raw.get('name')
        next_group = raw.get('group_id')
        if next_group != group_id:
            name, group_id = None, next_group
        explicit_group_name = raw.get('group_name')
        if isinstance(explicit_group_name, str): name = explicit_group_name.strip()
        if current_name and isinstance(current_name, str): name = current_name.strip()
        row = {f: raw.get(f) for f in FIELDS}
        # Cloud rows with no group marker must not silently borrow another stock's name.
        if not row['name'] and (explicit_group_name or group_id is not None): row['name'] = name
        normalized, draft = {}, {}
        for f in FIELDS:
            value = row[f]
            try:
                value = normalize_field(f, value, year)
                # Validate each cell separately, so one bad cell cannot discard a batch.
                probe = {k:None for k in FIELDS}; probe[f] = value
                checked = validate(probe)
                normalized[f] = getattr(checked, f)
                draft[f] = normalized[f]
            except (ValueError, TypeError, OverflowError):
                normalized[f] = None
                # Preserve editable scalars only; never surface nested/extra response fields.
                draft[f] = str(row[f])[:80] if isinstance(row[f], (str,int,float)) else None
                issues.append({'row':index+1, 'column':LABELS[f], 'message':'格式无效；请更正或清空为未知'})
        records.append(record_class(**normalized)); drafts.append(draft)
    return RecordBatch(records, drafts, issues, {'stage':'字段校验','rows':len(records),'invalid_fields':len(issues)})


def grouped_ocr_rows(cells):
    """T-operation card: direction/date stack and price/quantity stack. Ignore amount/tax columns."""
    cells = sorted(cells, key=lambda c: (c['y'], c['x']))
    def text(c): return unicodedata.normalize('NFKC', str(c.get('text',''))).strip()
    if not any(re.search(r'T\s*操作', text(c), re.I) for c in cells):
        return []
    anchors = [c for c in cells if re.fullmatch(r'买入|卖出|证券买入|证券卖出|买|卖', text(c))]
    # A clearly dated/time-stamped card can survive a misrecognized direction.
    for c in cells:
        if c['x'] >= .35 or not re.search(r'\d{1,2}[-/.]\d{1,2}',text(c)) or not re.search(r'\d{1,2}:\d{2}',text(c)): continue
        above = [a for a in cells if abs(a['x']-c['x'])<.07 and .008<c['y']-a['y']<.05]
        if above:
            a=max(above,key=lambda a:a['y'])
            if not any(abs(a['y']-old['y'])<.012 for old in anchors): anchors.append(a)
    anchors.sort(key=lambda c:c['y'])
    if not anchors: return []
    rows, year, name, record_type, group_date = [], None, None, '未知', None
    # T summaries do not establish executions; user must confirm record type.
    if any(re.search('成交明细|已成交记录', text(c)) for c in cells) and not any('委托' in text(c) for c in cells):
        record_type = '成交'
    for index, a in enumerate(anchors):
        prev_y = anchors[index-1]['y'] if index else -1
        before = [c for c in cells if prev_y < c['y'] < a['y']]
        for c in before:
            t = text(c)
            match = re.fullmatch(r'(20\d{2})\s*[-年/.]\s*\d{1,2}月?', t)
            if match:
                year, group_date = int(match.group(1)), None
            full_date = re.fullmatch(r'20\d{2}[-/.年]\d{1,2}[-/.月]\d{1,2}日?',t)
            if full_date:
                try:
                    group_date = normalize_field('date', t)
                    year = int(group_date[:4])
                except ValueError:
                    group_date = None
            # Group name is above the direction; reject navigation, summaries and field labels.
            if re.fullmatch(r'[\u4e00-\u9fffA-Za-z*]{2,15}',t) and c['x'] < .6 and not re.search(r'操作|成交|委托|金额|税费|数量|价格|盈亏|收益|汇总|合计|买|卖|明细|日期|时间|返回|股票|证券',t):
                name = t
        next_y = anchors[index+1]['y'] if index+1 < len(anchors) else 1.1
        height = a.get('height', .02)
        gap = min(.09, max(.035, height * 3.2))
        row_cells = [c for c in cells if a['y']-height*.7 <= c['y'] < min(next_y-height*.7, a['y']+gap)]
        row = {f:None for f in FIELDS}
        row.update(side=text(a), name=name, record_type=record_type, year=year)
        # Date/time belong to the direction column. Dates without an explicit year stay unresolved.
        near = [c for c in row_cells if abs(c['x']-a['x']) < .16]
        for c in near:
            t = text(c)
            m = re.search(r'(?<!\d)((?:20\d{2}[-/.])?\d{1,2}[-/.]\d{1,2})(?!\d)',t)
            if m: row['date'] = m.group(1)
            m = re.search(r'(?<!\d)(\d{1,2}[:：]\d{2}(?:[:：]\d{2})?)(?!\d)',t)
            if m: row['time'] = m.group(1).replace('：',':')
        row['date'] = row['date'] or group_date
        # Only a clearly labeled price column is evidence of price/quantity.
        headers = [c for c in cells if c['y'] < a['y'] and re.fullmatch(r'(成交)?价格[/／数量]*|成交价|价格/数量', text(c))]
        price_x = headers[-1]['x'] if headers else None
        if price_x is not None:
            stack = sorted([c for c in row_cells if abs(c['x']-price_x)<.065],key=lambda c:c['y'])
            if len(stack) == 2 and stack[1]['y'] > stack[0]['y'] + height*.5:
                row['price'], row['quantity'] = text(stack[0]), text(stack[1])
            elif len(stack) == 1 and abs(stack[0]['y']-a['y'])<height:
                row['price'] = text(stack[0])
            # Amount/tax columns, ambiguous merged cells and summaries are never used.
        rows.append(row)
    return rows


def parse_json_rows(text, error_class):
    try:
        if not isinstance(text,str) or len(text)>80_000: raise ValueError()
        def pairs(items):
            obj={}
            for k,v in items:
                if k in obj: raise ValueError()
                obj[k]=v
            return obj
        obj=json.loads(text,object_pairs_hook=pairs,parse_constant=lambda _: (_ for _ in ()).throw(ValueError()))
        if not isinstance(obj,dict) or set(obj)!={'records'} or not isinstance(obj['records'],list) or len(obj['records'])>100: raise ValueError()
        return obj['records']
    except (ValueError,TypeError):
        raise error_class('JSON解析：返回不是有效记录JSON；未自动重试。', stage='JSON解析') from None
