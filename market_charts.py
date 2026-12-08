"""Vega-Lite daily chart, rendered by Streamlit without extra plotting packages."""
import json

from market_data import ADJUST, calculate_indicators


def daily_chart_spec(frame):
    data = calculate_indicators(frame, ('MA', 'MACD')).tail(100).copy()
    data['日期'] = data['日期'].dt.strftime('%Y-%m-%d')
    values = json.loads(data.to_json(orient='records', force_ascii=False))
    x = {'field': '日期', 'type': 'ordinal', 'sort': 'ascending', 'axis': {'labelAngle': -45, 'tickCount': 8}}
    color = {'condition': {'test': 'datum.收盘 >= datum.开盘', 'value': '#d9534f'}, 'value': '#279d78'}
    price = {'height': 280, 'title': 'K线与MA5/MA20（元）', 'layer': [
        {'mark': 'rule', 'encoding': {'x': x, 'y': {'field': '最低', 'type': 'quantitative', 'scale': {'zero': False}}, 'y2': {'field': '最高'}, 'color': color}},
        {'mark': {'type': 'bar', 'size': 5}, 'encoding': {'x': x, 'y': {'field': '开盘', 'type': 'quantitative', 'scale': {'zero': False}}, 'y2': {'field': '收盘'}, 'color': color,
         'tooltip': [{'field': c, 'type': 'nominal' if c == '日期' else 'quantitative'} for c in ['日期', '开盘', '最高', '最低', '收盘', '成交量']]}},
        {'transform': [{'fold': ['MA5', 'MA20'], 'as': ['均线', '价格']}], 'mark': {'type': 'line', 'strokeWidth': 1},
         'encoding': {'x': x, 'y': {'field': '价格', 'type': 'quantitative'}, 'color': {'field': '均线', 'type': 'nominal'}}}]}
    volume = {'height': 85, 'title': '成交量（股）', 'mark': 'bar',
              'encoding': {'x': x, 'y': {'field': '成交量', 'type': 'quantitative'}, 'color': color}}
    macd = {'height': 130, 'title': 'MACD(12,26,9)，柱=2×(DIF−DEA)；不足130根不显示', 'layer': [
        {'mark': 'bar', 'encoding': {'x': x, 'y': {'field': 'MACD柱', 'type': 'quantitative'},
          'color': {'condition': {'test': 'datum.MACD柱 >= 0', 'value': '#d9534f'}, 'value': '#279d78'}}},
        {'transform': [{'fold': ['DIF', 'DEA'], 'as': ['曲线', '数值']}], 'mark': {'type': 'line', 'strokeWidth': 1.5},
         'encoding': {'x': x, 'y': {'field': '数值', 'type': 'quantitative'}, 'color': {'field': '曲线', 'type': 'nominal'}}}]}
    return {'$schema': 'https://vega.github.io/schema/vega-lite/v5.json', 'data': {'values': values},
            'vconcat': [price, volume, macd], 'resolve': {'scale': {'color': 'independent'}}, 'spacing': 12}


def render_data_panel(st):
    from datetime import datetime
    from market_data import TZ, get_stock_history
    with st.expander('日线图表 · 按需查询'):
        with st.form('daily_data_query'):
            code = st.text_input('图表股票代码', placeholder='688256 / sh688256')
            historical = st.checkbox('按历史截止日期查看', value=False)
            cutoff = st.date_input('图表截止日期', value=datetime.now(TZ).date(), max_value=datetime.now(TZ).date())
            adjustment = st.selectbox('图表复权', ['qfq', '', 'hfq'], format_func=lambda v: ADJUST[v])
            query = st.form_submit_button('查询日线图表')
        st.caption('仅点击查询时请求公开数据，无需模型；历史截止模式使用不复权并排除之后的日线。')
        if query:
            try:
                st.session_state['daily_chart_data'] = get_stock_history(code, cutoff.isoformat() if historical else '', adjustment)
                st.session_state.pop('daily_chart_error', None)
            except Exception:
                st.session_state.pop('daily_chart_data', None)
                st.session_state['daily_chart_error'] = '没有可用日线，可能代码/日期无效、源冷却、网络或字段不可用；未生成图表。'
        if st.session_state.get('daily_chart_error'):
            st.warning(st.session_state['daily_chart_error'])
        frame = st.session_state.get('daily_chart_data')
        st.session_state.pop('daily_chart_state', None)
        if frame is not None and not frame.empty:
            meta = frame.attrs
            st.caption(f"{meta['symbol']} · {meta['source']} · {ADJUST[meta['adjust']]} · 数据截至 {meta['last_date']} · 获取 {meta['source_fetched_at']} · 成交量：股")
            for note in meta.get('provider_status', []) + meta.get('notes', []):
                st.caption(note)
            state = render_chart(st, frame)
            st.session_state['daily_chart_state'] = state
            indicators = calculate_indicators(frame, ('MA', 'MACD'))
            for note in indicators.attrs['indicator_notes']:
                st.caption(note)
            st.caption('最近100根；计算使用完整预热历史。休市、停牌与源缺失日不补齐；日线不能还原盘中决策时信息。')


def render_chart(st, frame):
    from evidence import chart_state
    try:
        st.vega_lite_chart(daily_chart_spec(frame), width='stretch')
        return chart_state(frame, '已提交前端渲染', '程序已输出图表；浏览器最终显示需用户确认')
    except Exception:
        st.warning('图表渲染失败；数据表仍可核对。')
        return chart_state(frame, '渲染失败', '前端图表组件输出失败')


def render_tool_evidence(st, payload, frame=None):
    """Render actual source/finance independently of model wording. No fetching."""
    import pandas as pd
    from evidence import chart_state
    state = None
    with st.expander('本轮工具数据 · 来源、财务与图表', expanded=True):
        st.caption(f"{payload.get('symbol') or '未指定股票'} · {payload.get('scope')} · {payload.get('reason', '')}")
        history = payload.get('history')
        if history:
            st.write('日线：' + history.get('status', '未知') + ' · ' + history.get('source', '未知'))
            st.caption(f"数据日 {history.get('data_date', '未知')} · 获取 {history.get('source_fetched_at', '未知')} · {history.get('adjust', '')}")
            if history.get('fields'):
                st.dataframe(pd.DataFrame(history['fields']).rename(columns={'field':'字段','value':'数值','unit':'单位','status':'状态'}), hide_index=True)
            for note in history.get('notes', []):
                st.caption(note)
            if frame is not None:
                state = render_chart(st, frame)
            else:
                st.caption(history.get('reason', '本轮未重新生成历史查询图表，可查看先前消息中的图表。'))
        for d in (payload.get('fundamentals') or {}).get('datasets', []):
            st.write(f"{d['kind']} · {d['source']} · {d['status']}")
            st.caption(f"报告期 {d.get('report_period') or '未知'} · 披露 {d.get('disclosed_at') or '未知'} · 数据日 {d.get('data_date') or '不适用'} · 源更新 {d.get('updated_at') or '未知'} · 获取 {d.get('source_fetched_at') or '未知'} · 币种 {d.get('currency') or '未提供'}")
            for k in ('reason', 'note', 'disclosure_status'):
                if d.get(k): st.caption(d[k])
            st.dataframe(pd.DataFrame(d['fields']).rename(columns={'field':'字段','value':'数值','unit':'单位','status':'状态','method':'口径/计算说明'}), hide_index=True)
    return state
