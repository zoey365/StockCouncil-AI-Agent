"""Shared, session-only tool evidence. Display and model consume the same facts."""
import json
import math


def number(value):
    try:
        value = float(str(value).replace(',', ''))
        return value if math.isfinite(value) else None
    except (TypeError, ValueError):
        return None


class ToolContext(str):
    def __new__(cls, payload, frame=None):
        obj = super().__new__(cls, json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(',', ':')))
        obj.payload, obj.frame = payload, frame
        return obj


def chart_state(frame=None, status='未生成', reason='本轮没有日线图表'):
    return {'status': status, 'reason': reason, 'symbol': frame.attrs.get('symbol') if frame is not None else None,
            'data_date': frame.attrs.get('last_date') if frame is not None else None,
            'source': frame.attrs.get('source') if frame is not None else None,
            'panels': ['K线/MA5/MA20', '成交量', 'MACD'] if frame is not None else []}


def model_context(context, charts=()):
    payload = getattr(context, 'payload', None)
    if payload is None:
        return str(context) + '\n【前端图表状态】' + json.dumps(list(charts), ensure_ascii=False)
    data = dict(payload)
    data['charts'] = list(charts)
    return str(ToolContext(data))
