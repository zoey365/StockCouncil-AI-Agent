"""Public daily data only. No model, credentials, user profiles or trading calls.

Adapters target the installed AKShare 1.20.70: EM volume is lots, TX volume
is shares (not the units of older AKShare releases). All public bars use shares.
"""
import copy
import fcntl
import functools
import json
import math
import os
import re
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import akshare as ak
import numpy as np
import pandas as pd

TZ = ZoneInfo("Asia/Shanghai")
ak.set_timeout((4, 8))
SOURCES = {"eastmoney": "东方财富 / stock_zh_a_hist_em",
           "tencent": "腾讯财经 / stock_zh_a_hist_tx"}
ADJUST = {"": "不复权", "qfq": "前复权", "hfq": "后复权"}
BAR_COLUMNS = ["日期", "开盘", "收盘", "最高", "最低", "成交量", "成交额", "换手率", "涨跌幅"]


class DataUnavailable(RuntimeError):
    """Only sanitized, user-readable errors cross the data boundary."""


class SourceGate:
    """One circuit per provider across symbols, threads and local processes.

    File contains only public provider status; a separate flock guards both the
    check and the request. Missing state starts EM with a conservative 50 min hold.
    A cooldown hit never extends its deadline and never sends a probe.
    """
    def __init__(self, path=None, initial_em_hold=3000, clock=time.time):
        self.path = Path(path or Path(__file__).parent / '.market_data/source_cooldowns.json')
        self.initial_em_hold = initial_em_hold
        self.clock = clock
        self.lock = threading.RLock()

    @contextmanager
    def state(self):
        with self.lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.with_suffix('.lock').open('a') as lockfile:
                fcntl.flock(lockfile, fcntl.LOCK_EX)
                try:
                    if self.path.exists():
                        try:
                            state = json.loads(self.path.read_text())
                            if not isinstance(state, dict):
                                raise ValueError()
                        except (ValueError, OSError):
                            # Damaged state must not accidentally probe a blocked EM source.
                            state = {"eastmoney": {"until": self.clock() + 3000,
                                                   "reason": "状态无法核验，保护性冷却", "strikes": 1}}
                    else:
                        state = {"eastmoney": {"until": self.clock() + self.initial_em_hold,
                                               "reason": "已知限流，初始保护性冷却", "strikes": 1}}
                    yield state
                    tmp = self.path.with_suffix('.tmp')
                    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2))
                    os.replace(tmp, self.path)
                finally:
                    fcntl.flock(lockfile, fcntl.LOCK_UN)

    def run(self, source, call):
        outcome, failed, message = None, False, ""
        with self.state() as state:
            entry = state.get(source, {})
            remaining = entry.get('until', 0) - self.clock()
            if remaining > 0:
                message = f"{source} 冷却中（约{math.ceil(remaining / 60)}分钟），已跳过请求"
                failed = True
            else:
                try:
                    outcome = call()
                except Exception as error:
                    # Inspect only for classification; never expose provider messages or URLs.
                    rate_limited = bool(re.search(r'ratelimit|rate.limit|429|限流',
                                                   type(error).__name__ + ' ' + str(error), re.I))
                    strikes = min(int(entry.get('strikes', 0)) + 1, 6) if rate_limited else 0
                    wait = min(3000 * 2 ** max(strikes - 1, 0), 86400) if rate_limited else 300
                    state[source] = {"until": self.clock() + wait, "strikes": strikes,
                                     "reason": "限流" if rate_limited else "网络、无数据或字段不可用"}
                    message = f"{source} {'限流' if rate_limited else '数据不可用'}，已启动全局冷却"
                    failed = True
                else:
                    # Keep prior rate-limit count so repeated bans increase the hold.
                    state[source] = {**entry, "until": 0, "reason": ""}
        if failed:
            raise DataUnavailable(message) from None
        return outcome


GATE = SourceGate()


def cached(seconds):
    """Bounded RAM cache, defensive copies and single-flight per process."""
    def decorate(fn):
        cache, lock = {}, threading.RLock()
        @functools.wraps(fn)
        def wrapped(*args):
            with lock:
                hit = cache.get(args)
                if hit and hit[0] > time.monotonic():
                    if hit[2]:
                        raise DataUnavailable(hit[1]) from None
                    value = copy.deepcopy(hit[1])
                    if isinstance(value, pd.DataFrame):
                        value.attrs['cache_hit'] = True
                    return value
                try:
                    value = fn(*args)
                except DataUnavailable as error:
                    cache[args] = (time.monotonic() + 30, str(error), True)
                    raise
                if len(cache) >= 128:
                    cache.pop(next(iter(cache)))
                cache[args] = (time.monotonic() + seconds, copy.deepcopy(value), False)
                return copy.deepcopy(value)
        def clear():
            with lock:
                cache.clear()
        wrapped.clear = clear
        return wrapped
    return decorate


def stock_symbol(value):
    match = re.fullmatch(r'(?:(sh|sz|bj))?(\d{6})(?:\.(sh|sz|bj))?', str(value).strip(), re.I)
    if not match:
        raise ValueError('请提供 A 股六位代码，可带 SH/SZ/BJ 前缀或后缀。')
    prefix, code, suffix = match.groups()
    if re.fullmatch(r'(?:00[0-3]\d{3}|30[01]\d{3})', code):
        exchange = 'sz'
    elif re.fullmatch(r'(?:60\d{4}|68[89]\d{3})', code):
        exchange = 'sh'
    elif re.fullmatch(r'(?:[48]\d{5}|92\d{4})', code):
        exchange = 'bj'
    else:
        raise ValueError('不支持的 A 股代码')
    if any(x and x.lower() != exchange for x in (prefix, suffix)):
        raise ValueError('代码与交易所前缀不一致')
    return code, exchange + code


def cutoff_date(as_of=''):
    now = datetime.now(TZ)
    if as_of:
        stamp = pd.Timestamp(as_of)
        if stamp.tzinfo:
            stamp = stamp.tz_convert(TZ)
        day = stamp.date()
        if day > now.date():
            raise ValueError('截止日期不能晚于今天')
        # Intraday snapshots cannot use that day's completed daily bar, even at 23:00.
        if 'T' in str(as_of) or ':' in str(as_of):
            day -= timedelta(days=1)
    else:
        day = now.date()
    if day > now.date():
        raise ValueError('截止日期不能晚于今天')
    if day == now.date() and now.hour < 16:
        day -= timedelta(days=1)
    return day


def normalize_bars(raw, source, code, start, end, adjust):
    """Canonical Chinese columns: prices yuan, volume shares, amount yuan, % points."""
    if raw is None or raw.empty:
        raise DataUnavailable('没有日线数据')
    if source == 'tencent':
        raw = raw.rename(columns=dict(zip(
            ['date', 'open', 'close', 'high', 'low', 'volume', 'amount', 'turnover'], BAR_COLUMNS[:8])))
    required = BAR_COLUMNS[:6]
    if not set(required).issubset(raw.columns):
        raise DataUnavailable('日线字段不完整')
    frame = raw.copy()
    frame['日期'] = pd.to_datetime(frame['日期'], errors='coerce')
    if frame['日期'].isna().any():
        raise DataUnavailable('日线日期无效')
    frame = frame[(frame['日期'].dt.date >= start) & (frame['日期'].dt.date <= end)].copy()
    if frame.empty:
        raise DataUnavailable('截止日期内没有日线数据')
    for col in BAR_COLUMNS[1:]:
        if col not in frame:
            frame[col] = np.nan
        frame[col] = pd.to_numeric(frame[col], errors='coerce').replace([np.inf, -np.inf], np.nan)
    if source == 'eastmoney':
        frame['成交量'] *= 100  # AKShare EM uses lots.
    else:
        frame['换手率'] *= 100  # AKShare TX returns a ratio; volume already shares.
    bad = (frame[required[1:]].isna().any(axis=1)
           | (frame[['开盘', '收盘', '最高', '最低']] <= 0).any(axis=1)
           | (frame['成交量'] < 0)
           | (frame['最高'] < frame[['开盘', '收盘', '最低']].max(axis=1))
           | (frame['最低'] > frame[['开盘', '收盘', '最高']].min(axis=1)))
    # Missing bars must never be bridged silently by technical indicators.
    if bad.any():
        raise DataUnavailable(f'有{int(bad.sum())}根日线缺失或无效')
    frame = frame[BAR_COLUMNS].drop_duplicates().sort_values('日期')
    if frame['日期'].duplicated().any():
        raise DataUnavailable('同日存在冲突日线')
    frame = frame.reset_index(drop=True)
    # Compute returns consistently from this provider's close, never merge providers.
    frame['涨跌幅'] = frame['收盘'].pct_change(fill_method=None) * 100
    missing = {c: int(frame[c].isna().sum()) for c in BAR_COLUMNS if frame[c].isna().any()}
    frame.attrs.update(source=SOURCES[source], source_id=source, symbol=code, adjust=adjust,
                       source_fetched_at=datetime.now(TZ).isoformat(timespec='seconds'),
                       first_date=str(frame.iloc[0]['日期'].date()), last_date=str(frame.iloc[-1]['日期'].date()),
                       cutoff=str(end), missing=missing, volume_unit='股', amount_unit='元',
                       cache_hit=False, notes=['首根涨跌幅缺少前收盘；不填补停牌、休市或源缺失日。'])
    return frame


@cached(120)
def _history(code, symbol, end_text, adjust, days):
    end = datetime.fromisoformat(end_text).date()
    start = end - timedelta(days=days)
    status = []
    for source in ('eastmoney', 'tencent'):
        def load():
            kwargs = dict(start_date=start.strftime('%Y%m%d'), end_date=end.strftime('%Y%m%d'), adjust=adjust)
            if source == 'eastmoney':
                raw = ak.stock_zh_a_hist_em(symbol=code, period='daily', **kwargs)
            else:
                raw = ak.stock_zh_a_hist_tx(symbol=symbol, **kwargs)
            return normalize_bars(raw, source, code, start, end, adjust)
        try:
            frame = GATE.run(source, load)
            frame.attrs['provider_status'] = status
            return frame
        except DataUnavailable as error:
            status.append(str(error))
    raise DataUnavailable('；'.join(status) + '；本轮没有可用报价，不得编造。')


def get_stock_history(stock_code, as_of='', adjust='qfq', days=550):
    code, symbol = stock_symbol(stock_code)
    if adjust not in ADJUST or not 30 <= int(days) <= 1500:
        raise ValueError('复权或历史长度参数无效')
    end = cutoff_date(as_of)
    # Current qfq/hfq series can embed corporate actions after a historical cutoff.
    effective = '' if as_of else adjust
    frame = _history(code, symbol, str(end), effective, int(days))
    if as_of and adjust:
        frame.attrs['notes'].append('历史截止模式强制不复权，避免后续公司行为进入复权因子。')
    frame.attrs['requested_adjust'] = adjust
    return frame


get_stock_history.clear = _history.clear


INDICATORS = {'MA', 'MACD', 'KDJ', 'RSI', 'BOLL'}


def _wilder(values, period=14):
    result = pd.Series(np.nan, index=values.index)
    if len(values) > period:
        result.iloc[period] = values.iloc[1:period + 1].mean()
        for i in range(period + 1, len(values)):
            result.iloc[i] = (result.iloc[i - 1] * (period - 1) + values.iloc[i]) / period
    return result


def calculate_indicators(frame, requested=('MA', 'MACD')):
    requested = {x.upper() for x in requested}
    if requested - INDICATORS:
        raise ValueError('未知指标')
    data = frame.copy().reset_index(drop=True)
    close = data['收盘']
    notes = []
    if 'MA' in requested:
        for n in (5, 10, 20, 60, 120):
            data[f'MA{n}'] = close.rolling(n, min_periods=n).mean()
        notes.append('MA=收盘价简单均线(5/10/20/60/120)，各需对应根数。')
    if 'MACD' in requested:
        dif = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
        dea = dif.ewm(span=9, adjust=False).mean()
        # Warmup=5*26=130 bars, reducing sensitivity to the first EMA seed.
        for name, series in [('DIF', dif), ('DEA', dea), ('MACD柱', 2 * (dif - dea))]:
            data[name] = series.where(data.index >= 129)
        notes.append('MACD(12,26,9)：DIF=EMA12−EMA26，DEA=EMA9(DIF)，柱=2×(DIF−DEA)；至少130根预热。')
    if 'KDJ' in requested:
        low = data['最低'].rolling(9).min()
        high = data['最高'].rolling(9).max()
        span = high - low
        rsv = (close - low) / span.replace(0, np.nan) * 100
        rsv = rsv.mask(span == 0, 50)
        k = rsv.ewm(alpha=1/3, adjust=False).mean()
        d = k.copy()
        kval, dval = 50., 50.
        for i, val in enumerate(rsv):
            if pd.notna(val):
                kval = 2/3 * kval + val / 3
                dval = 2/3 * dval + kval / 3
                k.iloc[i], d.iloc[i] = kval, dval
        data['K'], data['D'], data['J'] = k, d, 3*k-2*d
        notes.append('KDJ(9,3,3)，K/D初值50，平价9日RSV=50；至少9根。')
    if 'RSI' in requested:
        change = close.diff()
        up, down = _wilder(change.clip(lower=0)), _wilder(-change.clip(upper=0))
        data['RSI14'] = (100 - 100 / (1 + up / down.replace(0, np.nan))).mask((down == 0) & (up > 0), 100).mask((down == 0) & (up == 0), 50)
        notes.append('RSI14使用Wilder平滑，首14次涨跌的均值初始化；至少15根；全平=50。')
    if 'BOLL' in requested:
        mid, std = close.rolling(20).mean(), close.rolling(20).std(ddof=0)
        data['BOLL中'], data['BOLL上'], data['BOLL下'] = mid, mid + 2*std, mid - 2*std
        notes.append('BOLL(20,2)，总体标准差ddof=0；至少20根。')
    cols = [c for c in data if c not in frame.columns]
    missing = [c for c in cols if data.empty or pd.isna(data.iloc[-1][c])]
    if missing:
        notes.append('数据不足，以下指标不可用：' + '、'.join(missing))
    data.attrs.update(frame.attrs)
    data.attrs['indicator_notes'] = notes
    return data


REPORT_FIELDS = {
    '利润表': ['营业总收入', '营业收入', '营业利润', '净利润', '归属于母公司所有者的净利润', '基本每股收益'],
    '资产负债表': ['资产总计', '负债合计', '所有者权益合计', '归属于母公司股东权益合计'],
    '现金流量表': ['经营活动产生的现金流量净额', '投资活动产生的现金流量净额', '筹资活动产生的现金流量净额'],
}


def _dates(series):
    return pd.to_datetime(series.astype(str).str.replace(r'\.0$', '', regex=True), format='mixed', errors='coerce')


@cached(3600)
def _report(symbol, report):
    data = GATE.run('sina', lambda: ak.stock_financial_report_sina(symbol=symbol, indicator=report))
    data.attrs['source_fetched_at'] = datetime.now(TZ).isoformat(timespec='seconds')
    return data


@cached(3600)
def _valuation(code, indicator):
    data = GATE.run('baidu', lambda: ak.stock_zh_valuation_baidu(symbol=code, indicator=indicator, period='近一年'))
    data.attrs['source_fetched_at'] = datetime.now(TZ).isoformat(timespec='seconds')
    return data


def get_fundamental_data(code, as_of='', reports=('利润表',), valuations=()):
    from evidence import number
    code, symbol = stock_symbol(code)
    end = cutoff_date(as_of)
    result = {'symbol': code, 'cutoff': str(end), 'fetched_at': datetime.now(TZ).isoformat(timespec='seconds'),
              'datasets': [], 'notes': ['公开聚合报表可能重述，不是严格时点版本库。缺失不等于0。']}
    for report in reports:
        if report not in REPORT_FIELDS:
            raise ValueError('未知报表')
        item = {'kind': report, 'source': '新浪财经 / stock_financial_report_sina',
                'status': '不可用', 'report_period': None, 'disclosed_at': None, 'updated_at': None,
                'source_fetched_at': None, 'currency': None, 'fields': []}
        result['datasets'].append(item)
        fields = REPORT_FIELDS[report] + (['ROE', '营业收入同比', '归母净利润同比'] if report == '利润表' else [])
        try:
            raw = _report(symbol, report)
            if raw is None or raw.empty or '报告日' not in raw:
                raise DataUnavailable('报表缺失')
            item['source_fetched_at'] = raw.attrs.get('source_fetched_at')
            data = raw.copy()
            data['_period'] = _dates(data['报告日'])
            data['_disclosed'] = _dates(data.get('公告日期', pd.Series(index=data.index, dtype=str)))
            data['_updated'] = _dates(data.get('更新日期', pd.Series(index=data.index, dtype=str)))
            data = data[data['_period'] <= pd.Timestamp(end)]
            if as_of:
                data = data[(data['_disclosed'] <= pd.Timestamp(end)) & (data['_updated'] <= pd.Timestamp(end))]
            else:
                data = data[data['_disclosed'].isna() | (data['_disclosed'] <= pd.Timestamp(end))]
            if data.empty:
                item['reason'] = '截止日无可核验可用报表（缺披露/版本日期或晚于截止日）'
                raise DataUnavailable('截止无数据')
            row = data.sort_values('_period').iloc[-1]
            def stamp(value):
                return str(value.date()) if pd.notna(value) else None
            item.update(report_period=stamp(row['_period']), disclosed_at=stamp(row['_disclosed']),
                        updated_at=stamp(row['_updated']), currency=str(row.get('币种', '未知')),
                        disclosure_status='已提供' if pd.notna(row['_disclosed']) else '未知，无法核验披露可用性')
            for field in REPORT_FIELDS[report]:
                value = number(row.get(field))
                item['fields'].append({'field': field, 'value': value, 'unit': '元/股' if '每股' in field else '元（源报表）',
                                       'status': '可用' if value is not None else '缺失'})
            if report == '利润表':
                # Only explicit ROE percentage columns are accepted. Never estimate from mismatched tables.
                roe_key = next((k for k in ['净资产收益率(%)', '净资产收益率（%）', '加权平均净资产收益率(%)'] if k in row), None)
                roe = number(row.get(roe_key)) if roe_key else None
                item['fields'].append({'field': 'ROE', 'value': roe, 'unit': '%', 'status': '可用' if roe is not None else '缺失',
                                       'method': roe_key or '源表未提供可核验ROE百分比字段；未估算'})
                prior = data[data['_period'] == row['_period'] - pd.DateOffset(years=1)]
                for field, label in [('营业收入', '营业收入同比'), ('归属于母公司所有者的净利润', '归母净利润同比')]:
                    value, detail = None, '缺少同口径去年同期或基数非正，未计算'
                    if not prior.empty:
                        old = prior.sort_values('_updated', na_position='first').iloc[-1]
                        base, current = number(old.get(field)), number(row.get(field))
                        if base is not None and base > 0 and current is not None:
                            value = (current / base - 1) * 100
                            detail = f"按同源{field}计算：(本期/去年同期-1)×100；对比期{stamp(old['_period'])}；对比披露{stamp(old['_disclosed']) or '未知'}"
                    item['fields'].append({'field': label, 'value': value, 'unit': '%', 'status': '可用' if value is not None else '缺失', 'method': detail})
            item['status'] = ('不可用' if all(f['value'] is None for f in item['fields']) else '部分可用' if any(f['value'] is None for f in item['fields']) else '可用')
        except Exception:
            item['reason'] = item.get('reason', '数据暂不可用（网络、冷却或字段变化）')
            item['fields'] = [{'field': f, 'value': None, 'unit': '%' if f in {'ROE','营业收入同比','归母净利润同比'} else ('元/股' if '每股' in f else '元（源报表）'), 'status': '缺失'} for f in fields]
    for indicator in valuations:
        if indicator not in {'市盈率(TTM)', '市净率', '总市值'}:
            raise ValueError('未知估值指标')
        item = {'kind': '估值', 'source': '百度股市通 / stock_zh_valuation_baidu', 'status': '不可用',
                'report_period': None, 'disclosed_at': None, 'data_date': None,
                'note': '底层报告期与披露日期未提供，不能核验历史可用性',
                'fields': [{'field': indicator, 'value': None, 'unit': '元' if indicator == '总市值' else '倍', 'status': '缺失'}]}
        result['datasets'].append(item)
        if as_of:
            item['reason'] = '无历史版本快照，历史截止模式不请求、不使用当前估值'
            continue
        try:
            data = _valuation(code, indicator).copy()
            item['source_fetched_at'] = data.attrs.get('source_fetched_at')
            data['_date'] = _dates(data['date'])
            data['value'] = pd.to_numeric(data['value'], errors='coerce')
            data = data[(data['_date'] <= pd.Timestamp(end)) & np.isfinite(data['value'])].sort_values('_date')
            if data.empty:
                raise DataUnavailable('估值缺失')
            row = data.iloc[-1]
            item.update(status='可用', data_date=str(row['_date'].date()))
            item['fields'][0].update(value=float(row['value']), status='可用')
        except Exception:
            item['reason'] = '数据暂不可用，不从价格推算'
    return result


def get_fundamental_context(code, as_of='', reports=('利润表',), valuations=()):
    """Compatibility text API; structured consumers use get_fundamental_data."""
    result = get_fundamental_data(code, as_of, reports, valuations)
    lines = []
    for d in result['datasets']:
        lines.append(f"{d['source']}；{d['kind']}；报告期{d.get('report_period')}；披露日期{d.get('disclosed_at')}；{d.get('disclosure_status', '')}；{d.get('note', '')}；{d.get('reason', '')}")
        lines.extend(f"{f['field']}：{str(f['value'])+f['unit'] if f['value'] is not None else '缺失/不可用'}" for f in d['fields'])
    return '\n'.join(lines)
