import numpy as np
import pandas as pd
import pytest
from momentum_risk_project.execution import simulate_execution


def inputs():
    dates=pd.to_datetime(['2000-01-31','2000-02-01','2000-02-02','2000-02-29'])
    targets=pd.DataFrame({'month':pd.PeriodIndex(['2000-01','2000-02'],freq='M'),
                          'permno':[1,1],'signed_weight':[1.,2.]})
    records=pd.DataFrame({'date':dates,'permno':1,'total_return':[0.,.1,.2,0.],
        'price_return':[0.,.1,.2,0.],'status':'active','quote_observed':True})
    return dates,targets,records


def run(d,t,r,**kw):
    return simulate_execution(t,d,[r],start=d[0],end=d[-1],**kw)


def test_old_position_earns_execution_day_return_and_target_is_frozen():
    d,t,r=inputs();a=run(d,t,r)
    assert a.daily.iloc[1].end_nav==pytest.approx(1.1)
    # New target notional 2 * decision NAV, drifted by today's price return.
    assert a.orders.query("state=='filled'").iloc[1].trade_notional==pytest.approx(1.1)
    assert a.daily.iloc[2].end_nav==pytest.approx(1.54)
    assert a.daily.iloc[1].decision_date==d[0]
    assert (a.orders.query("state=='filled'").date > a.orders.query("state=='filled'").decision_date).all()


def test_missing_return_zero_does_not_create_a_quote_or_a_fill():
    d,t,r=inputs();r.loc[1,['total_return','price_return']]=np.nan
    r.loc[1,'quote_observed']=False
    a=run(d,t,r,transaction_cost_bps=10)
    row=a.daily.iloc[1]
    assert row.unknown_orders==1 and row.halted_orders==0
    assert row.transaction_cost==0 and row.net_return==pytest.approx(0.)
    assert row.imputed_active_returns==1
    assert a.daily.iloc[2].filled_orders==1


def test_halt_distinct_from_unknown_and_resume_retries_frozen_target():
    d,t,r=inputs();r.loc[1,'status']='halted'
    a=run(d,t,r)
    assert a.daily.iloc[1].halted_orders==1 and a.daily.iloc[1].unknown_orders==0
    assert a.orders.iloc[1].state=='halted_expired'
    assert a.daily.iloc[2].filled_orders==1
    assert a.orders.query("state=='filled'").iloc[-1].decision_date==d[0]


def test_available_return_does_not_require_a_trade_and_missing_return_does_not_forbid_real_quote():
    d,t,r=inputs();r.loc[1,['total_return','price_return']]=np.nan
    a=run(d,t,r)
    assert a.daily.iloc[1].filled_orders==1 and a.daily.iloc[1].imputed_active_returns==1


def test_delayed_observation_does_not_enter_earlier_pnl_or_supply_late_execution_quote():
    d,t,r=inputs();r['available_at']=r.date;r.loc[1,'available_at']=d[2]
    r.loc[2,'quote_observed']=False
    a=run(d,t,r)
    assert a.daily.iloc[1].net_return==pytest.approx(0.)
    assert a.daily.iloc[2].filled_orders==0
    assert a.daily.iloc[2].net_return==pytest.approx(.32)


def test_terminal_payoff_is_once_and_only_when_available():
    d,t,r=inputs();r.loc[1:,'total_return']=0.;r.loc[1:,'price_return']=0.
    events=pd.DataFrame({'permno':[1],'event_date':[d[1]],'available_at':[d[3]],'payoff_return':[-.5]})
    a=run(d,t,r,events=events)
    assert a.daily.iloc[1].receivable_gross==1.
    assert a.daily.iloc[2].net_return==0.
    assert a.daily.iloc[3].end_nav==.5
    assert a.daily.iloc[3].cash==.5
    assert a.final_positions.empty
    assert a.orders.query("state=='filled'").shape[0]==1


def test_unknown_terminal_return_zero_keeps_receivable_not_cash():
    d,t,r=inputs();r.loc[1:,'total_return']=0.;r.loc[1:,'price_return']=0.
    events=pd.DataFrame({'permno':[1],'event_date':[d[1]],'available_at':[pd.NaT],'payoff_return':[np.nan]})
    a=run(d,t,r,events=events,terminal_liquidation=True)
    assert a.daily.iloc[-1].end_nav==1.
    assert a.daily.iloc[-1].cash==0.
    assert a.daily.iloc[-1].receivable_gross==1.
    assert a.final_positions.terminal_receivable.all()


def test_fees_match_actual_trades_and_cash_conserves_nav():
    d,t,r=inputs();a=run(d,t,r,transaction_cost_bps=10)
    fees=a.orders.groupby('date').fee.sum().reindex(d,fill_value=0.)
    np.testing.assert_allclose(fees,a.daily.transaction_cost)
    np.testing.assert_allclose(a.daily.end_nav,a.daily.cash+a.daily.stock_value)
    np.testing.assert_allclose(a.daily.transaction_cost,a.daily.traded_notional*.001)


def test_optional_terminal_liquidation_cost_and_unfilled_residual():
    d,t,r=inputs();a=run(d,t,r,transaction_cost_bps=10)
    b=run(d,t,r,transaction_cost_bps=10,terminal_liquidation=True)
    np.testing.assert_allclose(a.daily.end_nav.iloc[:-1],b.daily.end_nav.iloc[:-1])
    assert b.daily.iloc[-1].end_nav==pytest.approx(a.daily.iloc[-1].end_nav-abs(a.final_positions.position_value.sum())*.001)
    assert b.final_positions.empty
    r.loc[3,'status']='suspended';c=run(d,t,r,terminal_liquidation=True)
    assert c.daily.iloc[-1].halted_orders==1 and not c.final_positions.empty
    assert c.daily.iloc[-1].transaction_cost==0.


def test_future_return_cannot_change_prior_orders_or_nav():
    d,t,r=inputs();a=run(d,t,r);r.loc[2,'total_return']=.8;r.loc[2,'price_return']=.8
    b=run(d,t,r)
    pd.testing.assert_frame_equal(a.daily.iloc[:2],b.daily.iloc[:2])
    pd.testing.assert_frame_equal(a.orders.loc[a.orders.date<=d[1]],b.orders.loc[b.orders.date<=d[1]])


def test_new_month_supersedes_unfilled_targets():
    d,t,r=inputs();r['quote_observed']=False;a=run(d,t,r)
    assert 'superseded' in a.orders.state.values
    assert not a.orders.state.eq('filled').any()
    assert a.daily.end_nav.eq(1.).all()


def test_invalid_availability_and_calendar_fail_explicitly():
    d,t,r=inputs();r['available_at']=r.date-pd.Timedelta(days=1)
    with pytest.raises(ValueError,match='Availability'):run(d,t,r)
    with pytest.raises(ValueError,match='Calendar'):run(d.append(d[:1]),t,r)


def test_endpoint_branch_matches_full_replay_even_when_order_would_fill_on_last_day():
    from momentum_risk_project.execution_study import liquidate_endpoint
    d,t,r=inputs();r.loc[1:2,'quote_observed']=False
    a=run(d,t,r,transaction_cost_bps=10)
    b=run(d,t,r,transaction_cost_bps=10,terminal_liquidation=True)
    c=liquidate_endpoint(a,10)
    for column in ['cash','stock_value','end_nav','net_return','transaction_cost','turnover','filled_orders','unknown_orders','halted_orders']:
        np.testing.assert_allclose(b.daily[column],c.daily[column])
    pd.testing.assert_frame_equal(b.final_positions.reset_index(drop=True),c.final_positions.reset_index(drop=True),check_dtype=False)
    assert c.orders.groupby('date').fee.sum().loc[d[-1]]==pytest.approx(c.daily.iloc[-1].transaction_cost)


def test_earlier_cache_years_and_old_delist_events_do_not_change_new_account():
    d,t,r=inputs()
    old=r.iloc[[0]].assign(date=pd.Timestamp('1998-12-31'),total_return=5.,price_return=5.)
    events=pd.DataFrame({'permno':[1],'event_date':[pd.Timestamp('1999-01-01')],
        'available_at':[pd.Timestamp('1999-01-02')],'payoff_return':[-1.]})
    a=run(d,t,r)
    b=simulate_execution(t,d,[old,r],events,start=d[0],end=d[-1])
    pd.testing.assert_frame_equal(a.daily,b.daily)


def test_later_terminal_information_cannot_change_earlier_risk_observations():
    from momentum_risk_project.volatility import historical_volatility
    d,t,r=inputs();r.loc[1:,'total_return']=0.;r.loc[1:,'price_return']=0.
    e=pd.DataFrame({'permno':[1],'event_date':[d[1]],'available_at':[d[3]],'payoff_return':[-.5]})
    a=run(d,t,r,events=e)
    e['payoff_return']=.9;b=run(d,t,r,events=e)
    pd.testing.assert_series_equal(a.daily.net_return.iloc[:-1],b.daily.net_return.iloc[:-1])
    pd.testing.assert_series_equal(historical_volatility(a.daily.net_return,window=2).iloc[:-1],historical_volatility(b.daily.net_return,window=2).iloc[:-1])


def test_dividend_income_goes_to_cash_instead_of_creating_shares():
    d,t,r=inputs();t.signed_weight=1.;r.loc[1,['total_return','price_return']]=[.1,0.]
    a=run(d,t,r)
    assert a.daily.iloc[1].end_nav==pytest.approx(1.1)
    assert a.daily.iloc[1].stock_value==pytest.approx(1.)
    assert a.daily.iloc[1].cash==pytest.approx(.1)


def test_exit_download_requests_are_only_months_missing_from_selected_universe():
    from momentum_risk_project.execution_data import exit_requests,exit_sql
    h=pd.DataFrame({'month':pd.PeriodIndex(['2000-01','2000-02','2000-01'],freq='M'),
        'permno':[1,1,2],'momentum_decile':[1,10,10]})
    requests=exit_requests(h,'2000-03')
    assert list(zip(requests.permno,requests.month.astype(str)))==[(2,'2000-02'),(1,'2000-03')]
    sql=exit_sql(requests,'2000-03-31')
    assert "tradingstatusflg='A'" in sql and "dlyprcflg='TR'" in sql
    assert 'delistingdt' in sql and 'SELECT DISTINCT' in sql


def test_repeated_unfilled_attempts_keep_exact_daily_counts_without_duplicate_state_events():
    d,t,r=inputs();r.loc[1:,'quote_observed']=False
    a=run(d,t,r)
    assert a.daily.unknown_orders.sum()==3
    assert a.orders.state.eq('unknown_expired').sum()==1
    assert a.orders.loc[a.orders.state.eq('unknown_expired'),'date'].iloc[0]==d[1]


def test_known_halt_history_survives_an_absent_daily_return_row():
    d,t,r=inputs();r=r.loc[r.date.ne(d[1])]
    hist=pd.DataFrame({'permno':[1],'secinfostartdt':[d[1]],'secinfoenddt':[d[1]],'tradingstatusflg':['H']})
    a=run(d,t,r,status_history=hist)
    assert a.daily.iloc[1].halted_orders==1
    assert a.daily.iloc[1].unknown_orders==0
    assert a.daily.iloc[1].net_return==0.
    assert a.daily.iloc[2].filled_orders==1


def test_expired_halt_history_does_not_turn_later_missing_data_into_a_halt():
    d,t,r=inputs();r=r.loc[~r.date.isin(d[1:3])]
    hist=pd.DataFrame({'permno':[1],'secinfostartdt':[d[1]],'secinfoenddt':[d[1]],'tradingstatusflg':['S']})
    a=run(d,t,r,status_history=hist)
    assert a.daily.iloc[1].halted_orders==1
    assert a.daily.iloc[2].halted_orders==0 and a.daily.iloc[2].unknown_orders==1


def test_effective_halt_evidence_blocks_fill_even_with_a_closing_price():
    d,t,r=inputs()
    hist=pd.DataFrame({'permno':[1],'secinfostartdt':[d[1]],'secinfoenddt':[d[1]],'tradingstatusflg':['H']})
    a=run(d,t,r,status_history=hist)
    assert a.daily.iloc[1].halted_orders==1 and a.daily.iloc[1].filled_orders==0


def test_exit_query_optimization_keeps_legacy_resume_fingerprint():
    import hashlib
    from momentum_risk_project.execution_data import exit_sql
    r=pd.DataFrame({'permno':[1],'month':pd.PeriodIndex(['2000-02'],freq='M')})
    old=exit_sql(r,'2000-03-31',legacy_plan=True)
    assert hashlib.sha256(old.encode()).hexdigest()=='71b45283816edf0953b44323bc513a62d5c6e437c0184d0552271a97ff2c8733'
    current=exit_sql(r,'2000-03-31')
    assert 'bounds AS MATERIALIZED' in current
    assert current.replace('bounds AS MATERIALIZED (','bounds AS (').replace('(d.dlycaldt + 0)','d.dlycaldt')==old


def test_old_unowned_terminal_payoff_cannot_clear_a_later_listing_position():
    d,t,r=inputs();t.loc[0,'signed_weight']=0.;t.loc[1,'signed_weight']=1.
    e=pd.DataFrame({'permno':[1],'event_date':[d[0]],'available_at':[d[2]],'payoff_return':[-.5]})
    a=run(d,t,r,events=e);e['payoff_return']=.9;b=run(d,t,r,events=e)
    pd.testing.assert_frame_equal(a.daily,b.daily)
    assert a.daily.iloc[2].stock_value>0 and not a.final_positions.empty
    assert not a.final_positions.terminal_receivable.any()


def test_terminal_cash_belongs_to_the_specific_owned_event():
    d,t,r=inputs();t.loc[0,'signed_weight']=0.;t.loc[1,'signed_weight']=1.
    e=pd.DataFrame({'permno':[1,1],'event_date':[d[0],d[2]],'available_at':[d[3],d[3]],'payoff_return':[-.9,-.5]})
    a=run(d,t,r,events=e);e.loc[0,'payoff_return']=5.;b=run(d,t,r,events=e)
    pd.testing.assert_frame_equal(a.daily,b.daily)
    assert a.daily.iloc[-1].end_nav==pytest.approx(.56)
    assert a.final_positions.empty
