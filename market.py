"""Read-only A-share daily bars. No prices are inferred or supplied by an LLM."""
import copy
import functools
import re
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import akshare as ak
import pandas as pd

TZ = ZoneInfo("Asia/Shanghai")
# AKShare 1.20 uses this global timeout for its HTTP requests.
ak.set_timeout((4, 8))


def ttl_cache(seconds):
    """Small bounded RAM cache, including brief negative provider results."""
    def decorate(function):
        cache, lock = {}, threading.RLock()
        @functools.wraps(function)
        def wrapped(*args):
            with lock:
                hit = cache.get(args)
                if hit and time.monotonic() < hit[0]:
                    if isinstance(hit[1], Exception):
                        raise RuntimeError("数据源暂不可用") from None
                    return copy.deepcopy(hit[1])
                try:
                    value = function(*args)
                except Exception:
                    cache[args] = (time.monotonic() + 30, RuntimeError("数据源暂不可用"))
                    raise RuntimeError("数据源暂不可用") from None
                if len(cache) >= 128:
                    cache.pop(next(iter(cache)))
                cache[args] = (time.monotonic() + seconds, value)
                return copy.deepcopy(value)
        wrapped.clear = lambda: cache.clear()
        return wrapped
    return decorate


@ttl_cache(86400)
def get_stock_list():
    from market_data import GATE
    frame = GATE.run('eastmoney', lambda: ak.stock_info_a_code_name())
    if frame.empty or not {"code", "name"}.issubset(frame.columns):
        raise ValueError("股票列表不可用")
    frame = frame[["code", "name"]].dropna().copy()
    frame["code"] = frame["code"].astype(str).str.zfill(6)
    return frame


@dataclass(frozen=True)
class StockReference:
    code: str | None = None
    name: str = ""
    status: str = "missing"
    detail: str = "请提供唯一的 A 股名称或六位代码。"


# Explicitly support SZ/SH/BJ A-share families, excluding funds and B shares.
def valid_code(code):
    return bool(re.fullmatch(r"(?:00[0-3]\d{3}|30[01]\d{3}|60\d{4}|68[89]\d{3}|(?:[48]\d{5}|92\d{4}))", code))


def resolve_stock(text, previous=None):
    text = text.strip()
    codes = list(dict.fromkeys(re.findall(r"(?<!\d)(\d{6})(?!\d)", text)))
    if len(codes) > 1:
        return StockReference(status="ambiguous", detail="本轮提到多个代码，请指定一只股票。")
    if codes:
        from market_data import stock_symbol
        explicit = re.search(r'(?:sh|sz|bj)\d{6}|\d{6}\.(?:sh|sz|bj)', text, re.I)
        if explicit:
            try:
                stock_symbol(explicit.group())
            except ValueError:
                return StockReference(status="invalid", detail="股票代码与交易所前缀不一致，请确认。")
        if not valid_code(codes[0]):
            return StockReference(status="invalid", detail="该六位代码未识别为支持的 A 股代码，请确认市场。")
        # Code lookup works even if the stock-name directory is offline.
        return StockReference(codes[0], status="resolved", detail="用户明确提供的代码；证券身份尚未由目录核验。")
    if not text:
        return StockReference()
    try:
        frame = get_stock_list()
    except Exception:
        return StockReference(status="unavailable", detail="股票名称目录暂不可用，请明确提供六位代码。")
    compact = re.sub(r"\s+", "", text).upper()
    matches = [(str(row.code), str(row.name)) for row in frame.itertuples()
               if len(str(row.name)) >= 2 and re.sub(r"\s+", "", str(row.name)).upper() in compact]
    if not matches:
        # Common shortened names are accepted only when the directory gives ONE match.
        alias_text = re.sub(r"怎么样|的走势|的行情|的股价|走势|行情|股价|价格|最近|看看|分析一下|分析|我想了解|如何|呢|吗", " ", text)
        terms = re.findall(r"[\u4e00-\u9fff]{2,}", alias_text)
        for term in terms:
            for token in re.findall(r"[\u4e00-\u9fff]{2,}", term):
                for row in frame.itertuples():
                    name = str(row.name)
                    if 2 <= len(token) <= len(name) and token in name:
                        matches.append((str(row.code), name))
    matches = list(dict.fromkeys(matches))
    if len(matches) == 1:
        return StockReference(*matches[0], status="resolved", detail="AKShare A 股名称目录匹配。")
    if len(matches) > 1:
        return StockReference(status="ambiguous", detail="名称可能对应多只股票，请提供六位代码。")
    if previous and re.search(r"它|这只|该股|刚才|继续|那只|它的", text):
        return previous
    return StockReference()


def identify_stock(text):
    return resolve_stock(text).code


def resolve_reference(text, messages=()):
    """Only explicit anaphora may fall back to the latest unambiguous USER mention."""
    current = resolve_stock(text)
    if current.status not in {"missing", "unavailable"} or not re.search(r"它|这只|该股|刚才|继续|那只", text):
        return current
    for message in reversed(list(messages)):
        if message.get("role") != "user" or message.get("content") == text:
            continue
        reference = resolve_stock(message["content"])
        if reference.status in {"ambiguous", "invalid", "unavailable"}:
            return reference
        if reference.code:
            return reference
    return current


# Daily data adapters and indicators are isolated from conversation/session state.
from market_data import (ADJUST, DataUnavailable, calculate_indicators,
                         get_fundamental_context, get_fundamental_data, get_stock_history)


def requested_tools(text):
    """Deterministic, on-demand routing; a council itself is not a quote request."""
    upper = text.upper()
    indicators = tuple(name for name in ("MACD", "MA", "KDJ", "RSI", "BOLL")
                       if re.search(r"(?<![A-Z])" + name + r"(?:\d+)?(?![A-Z])", upper))
    if re.search(r"技术指标|技术分析", text):
        indicators = ("MA", "MACD", "KDJ", "RSI", "BOLL")
    if re.search(r"均线", text) and "MA" not in indicators:
        indicators += ("MA",)
    if re.search(r"布林", text) and "BOLL" not in indicators:
        indicators += ("BOLL",)
    reports = []
    if re.search(r"基本面|财报|财务|营收|营业收入|利润|盈利能力|每股收益|同比|ROE|roe|净资产收益率", text):
        reports.append("利润表")
    if re.search(r"基本面|资产|负债|净资产", text):
        reports.append("资产负债表")
    if re.search(r"基本面|现金流", text):
        reports.append("现金流量表")
    valuations = []
    if re.search(r"估值|市盈率|(?<![A-Z])PE(?![A-Z])", upper):
        valuations.append("市盈率(TTM)")
    if re.search(r"估值|市净率|(?<![A-Z])PB(?![A-Z])", upper):
        valuations.append("市净率")
    if "市值" in text:
        valuations.append("总市值")
    history = bool(indicators or re.search(r"行情|价格|股价|收盘|开盘|成交量|走势|涨跌幅|涨幅|跌幅|日线|K线|分析.*(?:股票|\d{6})", text, re.I))
    return {"history": history, "indicators": indicators, "reports": tuple(reports), "valuations": tuple(valuations)}


def wants_market(text):
    tools = requested_tools(text)
    return bool(tools["history"] or tools["reports"] or tools["valuations"])


def history_context(frame, indicators=()):
    data = calculate_indicators(frame, indicators) if indicators else frame.copy()
    attrs = data.attrs
    view = data.tail(10).copy()
    view["日期"] = view["日期"].dt.strftime("%Y-%m-%d")
    return (
        f"数据来源：AKShare / {attrs.get('source', '未知')}\n"
        f"股票：{attrs.get('symbol', '未知')}；最新数据日期：{view.iloc[-1]['日期']}；截止：{attrs.get('cutoff', '未知')}\n"
        f"源数据获取时间：{attrs.get('source_fetched_at', '未记录')}；缓存命中：{attrs.get('cache_hit', False)}（最长120秒）\n"
        f"口径：{ADJUST.get(attrs.get('adjust'), '未知')}日线；成交量单位：股，成交额：元，换手率/涨跌幅：百分数。非实时分时；仅纳入已完成日线，最新返回日可能滞后。\n"
        f"计算历史：{len(data)}根，{attrs.get('first_date', '未知')}起；缺失字段计数：{attrs.get('missing', {})}\n"
        + "\n".join(attrs.get('provider_status', []) + attrs.get('notes', []) + attrs.get('indicator_notes', []))
        + "\n最近10根（空值=缺失或预热不足，不能当0）：\n" + view.to_csv(index=False, na_rep="不可用")
        + "\n日线不是决策时刻的信息快照。不能据走势编造涨跌原因、财报或新闻。"
    )


def get_market_context(text, messages=(), *, force=False, as_of=''):
    from evidence import ToolContext, number
    requested = requested_tools(text)
    payload = {'schema_version': 1, 'scope': '本轮工具实际返回', 'requested': requested,
               'symbol': None, 'history': None, 'fundamentals': None, 'status': '未请求'}
    if not wants_market(text):
        payload['reason'] = '本轮未请求新数据；历史工具证据须显式标注为之前查询，不能当作新查询。'
        return ToolContext(payload)
    reference = resolve_reference(text, messages)
    # @ follow-ups can use the last program-confirmed symbol, never an assistant's prose.
    if not reference.code and reference.status in {'missing', 'unavailable'} and not re.search(r'(?<!\d)\d{6}(?!\d)', text):
        prior = next((m.get('market_evidence') for m in reversed(list(messages)) if m.get('market_evidence')), None)
        if prior and prior.get('symbol') and re.search(r'[@＠]|它|这只|该股|刚才|继续', text):
            reference = StockReference(prior['symbol'], status='resolved')
    if not reference.code:
        payload.update(status='未查询', reason=reference.detail + ' 不得编造数据。')
        return ToolContext(payload)
    payload['symbol'] = reference.code
    if not as_of:
        match = re.search(r'(?:截至|截止|as_of)[：:\s]*(\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?)?)', text, re.I)
        if match:
            as_of = match.group(1)
    frame = None
    if requested['history']:
        try:
            frame = get_stock_history(reference.code, as_of)
            if frame.empty:
                raise DataUnavailable('没有日线数据')
            data = calculate_indicators(frame, requested['indicators'])
            units = {c: ('股' if c == '成交量' else '%' if c in {'换手率','涨跌幅','RSI14','K','D','J'} else '元') for c in data if c != '日期'}
            last = data.iloc[-1]
            payload['history'] = {'status': '可用', 'source': frame.attrs.get('source', '未知'),
                'data_date': str(last['日期'].date()), 'cutoff': frame.attrs.get('cutoff'),
                'source_fetched_at': frame.attrs.get('source_fetched_at'), 'adjust': ADJUST.get(frame.attrs.get('adjust'), '未知'),
                'fields': [{'field': c, 'value': number(last[c]), 'unit': units[c], 'status': '可用' if number(last[c]) is not None else '缺失/预热不足'} for c in units],
                'notes': frame.attrs.get('provider_status', []) + frame.attrs.get('notes', []) + data.attrs.get('indicator_notes', []) + ['日线不是盘中快照，不证明涨跌原因；图表由前端渲染。']}
        except Exception:
            frame = None
            payload['history'] = {'status': '不可用', 'reason': '本轮没有可用报价；数据源暂不可用或截止日期无数据，不得编造。'}
    if requested['reports'] or requested['valuations']:
        try:
            payload['fundamentals'] = get_fundamental_data(reference.code, as_of, requested['reports'], requested['valuations'])
        except Exception:
            payload['fundamentals'] = {'status': '不可用', 'reason': '基本面数据暂不可用，不得编造。', 'datasets': []}
    payload['status'] = '已返回'
    return ToolContext(payload, frame)
