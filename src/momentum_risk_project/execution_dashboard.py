"""Read-only execution comparison inside the existing research desk."""
import pandas as pd
from .execution_study import load_execution_results
from .model_risk import MODEL_STRATEGIES,MODEL_LABELS
from .dashboard_charts import lines,COLORS


def render_execution_panel(snapshot,window,model):
    import streamlit as st
    st.subheader('Decision, execution and data availability')
    st.caption('Rebuilt WML: compare the unchanged monthly paper account with the separate next-close execution sensitivity. All figures use the selected evaluation dates.')
    try:
        frames,manifest=load_execution_results(snapshot.root)
    except (FileNotFoundError,ValueError,KeyError) as error:
        st.info('Verified execution results are not available yet. Rebuild them with python scripts/run_execution_study.py. '+str(error))
        return
    evidence=manifest['assumptions']
    if evidence.get('exit_supplement_complete'):
        st.caption(f"Exit-quote supplement verified: {evidence.get('added_exit_component_rows',0):,} distinct daily components added. Original selected stock-month observations remain frozen.")
    left,right=st.columns(2)
    cost=left.selectbox('One-way fee (bps)',snapshot.config['execution']['cost_bps'],index=1,key='execution_fee')
    close=right.checkbox(f"Liquidate at {snapshot.config['periods']['end']}",value=False,key='execution_liquidation')
    protocol='next_close_liquidate' if close else 'next_close'
    a,z=snapshot.config['windows'][window];idx=pd.period_range(a,z,freq='M')
    names=['unmanaged',MODEL_STRATEGIES[model]]
    paper=snapshot.frames['funded_monthly']
    executed=frames['monthly']
    series={}
    for name,label in zip(names,['Unmanaged',MODEL_LABELS[model]]):
        p=paper.loc[paper.strategy.eq(name)&paper.cost_bps_per_dollar.eq(cost)].set_index('month').net_return.reindex(idx)
        e=executed.loc[executed.strategy.eq(name)&executed.cost_bps.eq(cost)&executed.protocol.eq(protocol)].set_index('month').net_return.reindex(idx)
        if p.isna().any() or e.isna().any():
            st.error('The aligned execution comparison contains an unresolved month.');return
        series[label+' · paper monthly']=p
        series[label+' · next close']=e
    returns=pd.DataFrame(series,index=idx)
    wealth=(1+returns).cumprod();wealth.index=idx.to_timestamp('M')
    wealth=pd.concat([pd.DataFrame(1.,index=[idx[0].start_time],columns=wealth.columns),wealth])
    figure=lines(wealth,ytitle='Growth of $1',height=340,log=True)
    for trace in figure.data:
        label=trace.name.split(' · ')[0]
        trace.line.color=COLORS[label]
        trace.line.dash='dash' if trace.name.endswith('paper monthly') else 'solid'
    st.plotly_chart(figure,width='stretch',key='execution_wealth')
    endpoint=frames['endpoints'].loc[frames['endpoints'].strategy.eq(names[1])&frames['endpoints'].cost_bps.eq(cost)&frames['endpoints'].protocol.eq(protocol)].iloc[0]
    st.warning(f"Conditional execution sensitivity — not finalized tradable performance. At the actual endpoint, {int(endpoint.residual_positions):,} positions remain, with gross residual book value {endpoint.residual_gross_fraction:.1%} of NAV. Missing returns are zero-valued increments, not execution quotes. TR closes and effective status do not prove volume, short availability or historical publication timing.")
    metrics=frames['metrics']
    q=metrics.loc[metrics.window.eq(window)&metrics.strategy.isin(names)&metrics.cost_bps.eq(cost)&metrics.protocol.isin(['paper_monthly',protocol])]
    q=q.assign(strategy=q.strategy.map({'unmanaged':'Unmanaged',MODEL_STRATEGIES[model]:MODEL_LABELS[model]}),
        protocol=q.protocol.map({'paper_monthly':'Paper monthly','next_close':'Next close',
            'next_close_liquidate':'Next close + endpoint liquidation'}))
    q=q.set_index(['strategy','protocol']).rename_axis(['Strategy','Accounting'])[['Annualized Mean Return','Annualized Volatility','Sharpe (rf=0)','Maximum Drawdown']]
    st.dataframe(q.style.format({'Annualized Mean Return':'{:.2%}','Annualized Volatility':'{:.2%}','Sharpe (rf=0)':'{:.3f}','Maximum Drawdown':'{:.2%}'}),width='stretch')
    block=executed.loc[executed.strategy.eq(names[1])&executed.cost_bps.eq(cost)&executed.protocol.eq(protocol)].set_index('month').reindex(idx)
    blocked=block[['halted_order_days','unknown_order_days']].rename(columns={'halted_order_days':'Halted / suspended','unknown_order_days':'Unknown execution conditions'})
    blocked.index=idx.to_timestamp('M')
    blocked_chart=lines(blocked,ytitle='Unfilled stock-order days',height=230)
    blocked_chart.data[0].line.color='#d18d41'
    blocked_chart.data[1].line.color='#8293ab'
    st.plotly_chart(blocked_chart,width='stretch',key='execution_blocked')
    end=frames['endpoints'].loc[frames['endpoints'].strategy.eq(names[1])&frames['endpoints'].cost_bps.eq(cost)&frames['endpoints'].protocol.eq(protocol)].iloc[0]
    st.caption(f"Actual {snapshot.config['periods']['end']} endpoint: {int(end.residual_positions):,} residual positions; gross residual value / NAV {end.residual_gross_fraction:.2%}; terminal receivables / NAV {end.terminal_receivable_fraction:.2%}. Changing the displayed window does not trigger liquidation.")
    with st.expander('Execution and availability rules'):
        for key in ['decision','execution','availability','risk','missing_returns','halt','orders','terminal_liquidation','coverage','cash']:
            st.markdown('**'+key.replace('_',' ').capitalize()+'** — '+manifest['assumptions'][key])
    st.download_button('Download aligned execution returns',returns.to_csv().encode(),file_name=f'execution_{window}_{model}_{cost:g}bps.csv',mime='text/csv',key='execution_download')
