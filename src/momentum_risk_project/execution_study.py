"""Reproducible execution sensitivity; original paper-mode outputs stay separate."""
import argparse
import copy
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .config import load_config, configured_path, config_digest
from .paths import project_root
from .wml_pipeline import load_build, file_sha256
from .execution import simulate_execution
from .model_risk import compute_forecasts, holding_risk, MODEL_STRATEGIES
from .evaluation import describe


def _inputs(root, config):
    raw=configured_path(config,'daily_cache',root)
    base=configured_path(config,'raw_cache',root)
    sources=[raw/'membership_manifest.json',raw/'cache_manifest.json',raw/'calendar.parquet',
             raw/'security_history.parquet',base/'delists.parquet',
             configured_path(config,'build',root)/'manifest.json']
    sources+=sorted((raw/'held_daily').glob('*.parquet'))
    extra=root/'data/raw/execution_exit_quotes'
    if (extra/'cache_manifest.json').exists():
        metadata=json.loads((extra/'cache_manifest.json').read_text())
        if metadata.get('status')=='complete':
            sources+=[extra/'cache_manifest.json']+[extra/(key+'.parquet') for key in sorted(metadata['files'])]
    return {str(p.relative_to(root)):file_sha256(p) for p in sources}


def _signature(root,config):
    return {'config_digest':config_digest(config),'inputs':_inputs(root,config),
        'code':{str(p.relative_to(root)):file_sha256(p) for p in [Path(__file__),
            Path(__file__).with_name('execution.py'),Path(__file__).with_name('model_risk.py'),
            Path(__file__).with_name('volatility.py'),Path(__file__).with_name('garch.py'),
            Path(__file__).with_name('evaluation.py')]}}


def merge_daily_sources(primary,supplement,*,frozen_membership=None):
    """Add only uncovered stock-month components; never revise frozen coverage."""
    keys=['permno','dlycaldt','dlydelflg']
    parts=[]
    for frame in [primary,supplement]:
        f=frame.copy()
        for column in ['dlycaldt','dlyprevdt']:
            if column in f:f[column]=pd.to_datetime(f[column]).dt.as_unit('ns')
        parts.append(f)
    primary,supplement=parts
    if primary.duplicated(keys).any():raise ValueError('Duplicate primary daily components')
    supplement=supplement.drop_duplicates().reset_index(drop=True)
    combined=pd.concat([primary,supplement],ignore_index=True).drop_duplicates()
    if combined.duplicated(keys).any():raise ValueError('Conflicting source vintages in exit supplement')
    ignored=0
    if frozen_membership is not None and len(supplement):
        membership=frozen_membership[['permno','month']].drop_duplicates().assign(frozen=True)
        query=supplement[keys].assign(month=supplement.dlycaldt.dt.to_period('M'))
        mask=query.merge(membership,on=['permno','month'],how='left',validate='many_to_one').frozen.eq(True)
        overlap=query.merge(primary[keys].assign(existing=True),on=keys,how='left',validate='one_to_one').existing.eq(True)
        ignore=mask & ~overlap
        ignored=int(ignore.sum());effective=supplement.loc[~ignore.to_numpy()]
        combined=pd.concat([primary,effective],ignore_index=True).drop_duplicates()
    else:effective=supplement
    audit={'primary_rows':len(primary),'supplement_rows':len(supplement),
        'merged_rows':len(combined),'exact_overlap_rows':len(primary)+len(effective)-len(combined),
        'new_rows':len(combined)-len(primary),'frozen_month_new_rows_ignored':ignored}
    return combined,audit


def read_exit_year(dataset,year):
    """Predicate-filter verified Parquet fragments instead of loading all years."""
    from datetime import date
    import pyarrow.dataset as ds
    condition=(ds.field('dlycaldt')>=date(year,1,1)) & (ds.field('dlycaldt')<date(year+1,1,1))
    return dataset.to_table(filter=condition).to_pandas()


def prepare_execution_inputs(root,config,progress=print):
    """Normalize frozen selected records; verify source SHA and membership first.

    Off-universe absence is not an ordinary missing provider return: carried
    positions remain non-executable and are counted separately in the audit.
    Security history is effective-dated status evidence, not a release archive.
    TR positive close plus active status is a declared executable-close proxy.
    BA midpoint quotes, stale prices, H/S and unknown status cannot fill orders.
    """
    from .pipeline import verify_cache
    from .wml_pipeline import membership_digest
    raw=configured_path(config,'daily_cache',root)
    base=configured_path(config,'raw_cache',root)
    folder=root/'data/interim/execution_inputs';folder.mkdir(parents=True,exist_ok=True)
    signature=_signature(root,config)
    meta=folder/'manifest.json'
    if meta.exists():
        old=json.loads(meta.read_text())
        if old.get('signature')==signature and all((folder/p).is_file() and file_sha256(folder/p)==v for p,v in old['files'].items()):
            return folder,signature
    verify_cache(base);verify_cache(raw);m=verify_cache(raw,'membership_manifest.json')
    if m['cache_manifest_sha256']!=file_sha256(raw/'cache_manifest.json'):
        raise ValueError('Daily lineage changed')
    b=load_build(configured_path(config,'build',root))
    if m['membership_digest']!=membership_digest(b.holdings):
        raise ValueError('Daily membership differs from the current construction')
    hist=pd.read_parquet(raw/'security_history.parquet',columns=['permno','secinfostartdt','secinfoenddt','tradingstatusflg'])
    hist['secinfostartdt']=pd.to_datetime(hist.secinfostartdt).dt.as_unit('ns')
    hist['secinfoenddt']=pd.to_datetime(hist.secinfoenddt).dt.as_unit('ns')
    if hist.duplicated(['permno','secinfostartdt']).any():
        raise ValueError('Ambiguous security-history status')
    hist=hist.sort_values('secinfostartdt')
    extra=root/'data/raw/execution_exit_quotes';supplement=None
    if (extra/'cache_manifest.json').exists() and json.loads((extra/'cache_manifest.json').read_text()).get('status')=='complete':
        from .execution_data import exit_requests
        import hashlib
        em=verify_cache(extra)
        req=exit_requests(b.holdings,config['periods']['end'])
        expected=hashlib.sha256(pd.util.hash_pandas_object(req,index=False).values.tobytes()).hexdigest()
        if em.get('request_digest')!=expected:raise ValueError('Exit supplement universe differs')
        import pyarrow.dataset as ds
        paths=[str(extra/(key+'.parquet')) for key in sorted(em['files']) if em['files'][key]['rows']>0]
        if paths:supplement=ds.dataset(paths,format='parquet')
    yrecords=[];files={};reconciliation=[]
    for path in sorted((raw/'held_daily').glob('*.parquet')):
        d=pd.read_parquet(path)
        added=d.iloc[:0] if supplement is None else read_exit_year(supplement,int(path.stem))
        membership=b.holdings.loc[b.holdings.month.dt.year.eq(int(path.stem)) & b.holdings.momentum_decile.isin([1,10]),['permno','month']]
        d,audit=merge_daily_sources(d,added,frozen_membership=membership)
        reconciliation.append(dict(year=int(path.stem),**audit))
        d['date']=pd.to_datetime(d.dlycaldt)
        yrecords.append(d.loc[d.dlydelflg.eq('Y'),['permno','date','dlyret']])
        d=d.loc[d.dlydelflg.eq('N')].copy()
        d=pd.merge_asof(d.sort_values('date'),hist,left_on='date',right_on='secinfostartdt',by='permno',direction='backward')
        valid=d.secinfostartdt.notna() & d.date.le(d.secinfoenddt)
        status=d.tradingstatusflg.where(valid,'X').map({'A':'active','H':'halted','S':'suspended'}).fillna('unknown')
        f=pd.DataFrame({'date':d.date,'permno':d.permno,'total_return':d.dlyret,
            'price_return':d.dlyretx,'status':status,
            'quote_observed':d.dlyprc.gt(0)&d.dlyprcflg.eq('TR'),
            'return_observed':d.dlyret.notna(),'price_return_observed':d.dlyretx.notna()})
        out=folder/path.name;f.sort_values(['date','permno']).to_parquet(out,index=False)
        files[out.name]=file_sha256(out)
        if int(path.stem)%10==0:progress(f'Reconciled exit data: {path.stem}, {audit["new_rows"]} new component rows')
    events=pd.read_parquet(base/'delists.parquet')
    events=events.loc[events.permno.isin(b.holdings.loc[b.holdings.momentum_decile.isin([1,10]),'permno'])].copy()
    events['event_date']=pd.to_datetime(events.delistingdt).dt.as_unit('ns')
    # A Y component and the event-table DelRet are alternative representations,
    # never additive. Prefer the recorded event total; Y recovers missing totals.
    y=pd.concat(yrecords,ignore_index=True).dropna(subset=['dlyret'])
    y=y.loc[np.isfinite(y.dlyret)&y.dlyret.ge(-1)].sort_values('date')
    match=pd.merge_asof(y,events[['permno','event_date']].sort_values('event_date'),
        left_on='date',right_on='event_date',by='permno',direction='backward',tolerance=pd.Timedelta(days=60))
    recovery=match.dropna(subset=['event_date']).groupby(['permno','event_date']).agg(y_return=('dlyret','first'),y_date=('date','min')).reset_index()
    events=events.merge(recovery,on=['permno','event_date'],how='left',validate='one_to_one')
    events['payoff_return']=events.delret.where(np.isfinite(events.delret)&events.delret.ge(-1)).combine_first(events.y_return)
    date_fields=['event_date','delnextdt','delamtdt','deldlydt','y_date']
    event_dates=pd.concat([pd.to_datetime(events[k]).dt.as_unit('ns').rename(k) for k in date_fields],axis=1)
    # These are economic/source-date lower bounds, NOT historical release times.
    events['available_at']=event_dates.max(axis=1).where(events.payoff_return.notna())
    events=events[['permno','event_date','available_at','payoff_return']]
    events.to_parquet(folder/'events.parquet',index=False);files['events.parquet']=file_sha256(folder/'events.parquet')
    pd.DataFrame(reconciliation).to_csv(folder/'source_reconciliation.csv',index=False)
    files['source_reconciliation.csv']=file_sha256(folder/'source_reconciliation.csv')
    meta.write_text(json.dumps({'signature':signature,'files':files,
        'availability':'ordinary EOD; terminal no earlier than all recorded economic/source dates; historical release timestamps unavailable',
        'execution_proxy':'positive TR close and effective active status; no volume/queue/locate guarantees'},indent=2)+'\n')
    progress('Prepared availability and trading-state inputs from unchanged licensed caches')
    return folder,signature


def liquidate_endpoint(result,cost_bps):
    """Scheduled final-close order, with the same quote/status gate as replay.

    This cheap branch is identical to replaying with terminal_liquidation=True;
    it changes only the last session and never treats residual claims as cash.
    """
    out=copy.deepcopy(result);day=out.daily.index[-1]
    f=out.endpoint['positions'].copy()
    candidate=f.position_value.abs().gt(1e-12)&~f.dead
    executable=candidate & f.last_quote & f.last_status.eq('active')
    halted=candidate & f.last_status.isin(['halted','suspended'])
    unknown=candidate & ~executable & ~halted
    amount=f.loc[executable,'position_value']
    traded=float(amount.abs().sum());fee=traded*cost_bps/10000
    cash=out.endpoint['cash']+amount.sum()-fee
    f.loc[executable,'position_value']=0.;f['desired_value']=0.
    nav=float(cash+f.position_value.sum())
    if nav<=0:raise ValueError('Endpoint liquidation makes account insolvent')
    values={'cash':cash,'stock_value':f.position_value.sum(),'end_nav':nav,
        'net_return':nav/out.endpoint['pre_nav']-1,'traded_notional':traded,
        'transaction_cost':fee,'turnover':traded/out.endpoint['pre_nav'],
        'fee_fraction':fee/out.endpoint['pre_nav'],'gross_exposure':f.position_value.abs().sum()/nav,
        'filled_orders':int(executable.sum()),'halted_orders':int(halted.sum()),
        'unknown_orders':int(unknown.sum()),'terminal_liquidation_requested':True}
    for key,value in values.items():out.daily.loc[day,key]=value
    out.final_positions=f.loc[f.position_value.ne(0)].drop(columns='dead').copy()
    if len(out.orders):out.orders=out.orders.loc[out.orders.date.ne(day)]
    close_orders=pd.DataFrame([{'date':day,'decision_date':out.daily.index[-2],
        'permno':r.permno,'state':'filled' if executable.loc[i] else 'halted_expired' if halted.loc[i] else 'unknown_expired',
        'trade_notional':-r.position_value if executable.loc[i] else 0.,
        'fee':abs(r.position_value)*cost_bps/10000 if executable.loc[i] else 0.}
        for i,r in out.endpoint['positions'].loc[candidate].iterrows()])
    out.orders=pd.concat([out.orders,close_orders],ignore_index=True)
    return out


def _monthly(result):
    d=result.daily
    m=d.groupby('month').agg(start_nav=('pre_nav','first'),end_nav=('end_nav','last'),
        turnover=('turnover','sum'),transaction_cost=('fee_fraction','sum'),
        halted_order_days=('halted_orders','sum'),unknown_order_days=('unknown_orders','sum'),
        filled_orders=('filled_orders','sum'),off_universe_active_returns=('off_universe_active_returns','sum'),imputed_active_returns=('imputed_active_returns','sum'),
        receivable_gross=('receivable_gross','last'),gross_exposure=('gross_exposure','last'))
    m['net_return']=m.end_nav/m.start_nav-1
    return m


def run_execution_study(root=None,*,config=None,force=False,progress=print):
    root=project_root(root);config=load_config(root=root) if config is None else config
    output=root/config['execution']['results'];output.mkdir(parents=True,exist_ok=True)
    prepared,signature=prepare_execution_inputs(root,config,progress)
    pd.read_csv(prepared/'source_reconciliation.csv').to_csv(output/'source_reconciliation.csv',index=False)
    paper=configured_path(config,'study',root)/'funded_monthly.csv'
    signature['paper_sha256']=file_sha256(paper)
    manifest=output/'run.json'
    if not force and manifest.exists():
        old=json.loads(manifest.read_text())
        if old['signature']==signature and all((root/p).is_file() and file_sha256(root/p)==v for p,v in old['outputs'].items()):
            progress('Verified saved execution comparison');return output
    b=load_build(configured_path(config,'build',root))
    h=b.holdings.loc[b.holdings.momentum_decile.isin([1,10]),['month','permno','momentum_decile','leg_weight']].copy()
    h['signed_weight']=h.leg_weight*np.where(h.momentum_decile.eq(10),1.,-1.)
    cal=pd.read_parquet(configured_path(config,'daily_cache',root)/'calendar.parquet')
    calendar=pd.DatetimeIndex(pd.to_datetime(cal.loc[cal.exchangegroup.eq('CIZ')&cal.tradingflg.eq('Y'),'caldt'])).sort_values().unique()
    events=pd.read_parquet(prepared/'events.parquet')
    statuses=pd.read_parquet(configured_path(config,'daily_cache',root)/'security_history.parquet')
    normalized=json.loads((prepared/'manifest.json').read_text())
    def batches():
        for name in sorted(normalized['files']):
            if Path(name).suffix=='.parquet' and Path(name).stem.isdigit():
                yield pd.read_parquet(prepared/name)
    # Own executable unit-factor account is the causal risk reference. It has
    # zero fees, no KF inputs, and no endpoint liquidation in its history.
    warm=simulate_execution(h,calendar,batches(),events,start=pd.Period(config['periods']['build_start']).start_time,
        end=pd.Period(config['periods']['end']).end_time,capture_orders=False,status_history=statuses)
    own_daily=warm.daily.net_return
    own_daily.to_csv(output/'own_execution_daily.csv')
    forecasts=compute_forecasts(own_daily,config['risk']);forecasts.to_csv(output/'model_forecasts.csv')
    months=pd.period_range(config['periods']['study_start'],config['periods']['end'],freq='M')
    risks=holding_risk(forecasts,months,config['risk']['annual_target'])
    weights={'unmanaged':pd.Series(1.,index=months),**{MODEL_STRATEGIES[k]:v.weight for k,v in risks.items()}}
    for model,r in risks.items():r.to_csv(output/(model+'_risk_weights.csv'))
    private=root/'data/processed/execution_study';private.mkdir(parents=True,exist_ok=True)
    rows=[];stats=[];endpoints=[]
    paper_frame=pd.read_csv(paper);paper_frame['month']=pd.PeriodIndex(paper_frame.month,freq='M')
    for name,w in weights.items():
        target=h.loc[h.month.isin(months)].copy();target['signed_weight']*=target.month.map(w)
        for cost in config['execution']['cost_bps']:
            progress(f'Execution replay: {name}, {cost:g}bp')
            result=simulate_execution(target,calendar,batches(),events,start=months[0].start_time,end=months[-1].end_time,
                transaction_cost_bps=cost,financing_cost_bps=config['execution']['financing_cost_bps'],
                capture_orders=cost==config['costs']['baseline_bps'],status_history=statuses)
            if len(result.orders):result.orders.to_parquet(private/f'{name}_{cost:g}bps_orders.parquet',index=False)
            for protocol,r in [('next_close',result),('next_close_liquidate',liquidate_endpoint(result,cost))]:
                frame=_monthly(r).reset_index().assign(strategy=name,protocol=protocol,cost_bps=cost)
                rows.append(frame)
                residual=r.final_positions
                if protocol=='next_close_liquidate' and len(r.orders):
                    r.orders.loc[r.orders.date.eq(r.daily.index[-1])].to_parquet(private/f'{name}_{cost:g}bps_endpoint_orders.parquet',index=False)
                residual.to_parquet(private/f'{name}_{cost:g}bps_{protocol}_residual.parquet',index=False)
                endpoints.append({'strategy':name,'cost_bps':cost,'protocol':protocol,
                    'end_nav':r.daily.iloc[-1].end_nav,'residual_positions':int(residual.position_value.ne(0).sum()),
                    'residual_gross_fraction':float(residual.position_value.abs().sum()/r.daily.iloc[-1].end_nav),
                    'terminal_receivable_fraction':float(residual.loc[residual.terminal_receivable,'position_value'].abs().sum()/r.daily.iloc[-1].end_nav)})
            del result
    monthly=pd.concat(rows,ignore_index=True)
    for window,(a,z) in config['windows'].items():
        idx=pd.period_range(a,z,freq='M')
        for (name,cost,protocol),f in monthly.groupby(['strategy','cost_bps','protocol']):
            f=f.set_index('month').reindex(idx)
            if f.net_return.isna().any():raise ValueError('Incomplete execution comparison window')
            stats.append({'window':window,'strategy':name,'cost_bps':cost,'protocol':protocol,
                'months':len(idx),**describe(f.net_return),
                'halted_order_days':f.halted_order_days.sum(),'unknown_order_days':f.unknown_order_days.sum(),
                'imputed_active_returns':f.imputed_active_returns.sum(),
                'off_universe_active_returns':f.off_universe_active_returns.sum()})
        for (name,cost),f in paper_frame.groupby(['strategy','cost_bps_per_dollar']):
            if cost not in config['execution']['cost_bps']:continue
            r=f.set_index('month').net_return.reindex(idx)
            stats.append({'window':window,'strategy':name,'cost_bps':cost,'protocol':'paper_monthly',
                'months':len(idx),**describe(r)})
    monthly.to_csv(output/'monthly.csv',index=False)
    pd.DataFrame(stats).to_csv(output/'metrics.csv',index=False)
    pd.DataFrame(endpoints).to_csv(output/'endpoints.csv',index=False)
    notes={
        'original_paper_mode':'unchanged monthly account; monthly research-attributed delisting payoffs',
        'decision':'preceding month-end after close, fixed share-equivalent target based on then-known NAV',
        'execution':'next session close or subsequent daily resubmission; prior holdings earn execution-day return',
        'availability':'EOD ordinary observations; terminal payoff no earlier than max recorded economic/source dates and only for its event-owned receivable, never a later listing; no historical publication/vintage archive',
        'risk':'own zero-cost executable unit-WML daily account only; independent Historical/EWMA/GARCH forecasts; no KF fallback',
        'missing_returns':'zero component increments; not executable quotes or zero terminal asset value',
        'halt':'effective-dated H/S; no fills; distinct from unknown status or missing quote',
        'orders':'DAY orders expire unfilled; frozen share-equivalent target resubmitted next session; next monthly decision supersedes',
        'terminal_liquidation':'scheduled at final actual session only; executable positions charged once; untradeable claims remain residual, not cash',
        'exit_supplement_complete':bool((root/'data/raw/execution_exit_quotes/cache_manifest.json').exists() and json.loads((root/'data/raw/execution_exit_quotes/cache_manifest.json').read_text()).get('status')=='complete'),
        'coverage':'selected stock-month daily cache; off-universe retained positions have unknown execution/zero-increment valuation until observed again; results are conditional sensitivities, not a complete tradable reconstruction',
        'capacity':'positive TR close with active effective status is a fill proxy; no volume, order book, market impact or short-locate guarantee',
        'cash':'signed stock values plus cash reconcile NAV; financing on negative cash optional; no assumed short-borrow or rebate',
        'sources':['Week1/financial_foundations.pdf p.2','Week3/equity_foundations.pdf p.3',
                   'CRSP frozen flag dictionary TS and price flags; licensed raw caches unchanged']}
    reconciliation=pd.read_csv(output/'source_reconciliation.csv')
    notes['added_exit_component_rows']=int(reconciliation.new_rows.sum())
    notes['exact_overlap_component_rows']=int(reconciliation.exact_overlap_rows.sum())
    notes['frozen_month_source_rows_ignored']=int(reconciliation.frozen_month_new_rows_ignored.sum())
    if notes['exit_supplement_complete']:
        em=json.loads((root/'data/raw/execution_exit_quotes/cache_manifest.json').read_text())
        notes['exit_supplement_rows']=sum(v['rows'] for v in em['files'].values())
        notes['exit_supplement_requests']=sum(v['requests'] for v in em['files'].values())
        notes['coverage']='Exit requests are supplemented through the first active TR close or next delisting. Exact overlaps retain the frozen primary observations; conflicting component values are rejected. New rows within already attested selected stock-months are ignored, preserving frozen entry permissions and missing-return policy. Missing provider values and terminal claims remain explicit assumptions; closing observations do not prove trade capacity.'
    (output/'assumptions.json').write_text(json.dumps(notes,indent=2)+'\n')
    outputs={str(p.relative_to(root)):file_sha256(p) for p in output.iterdir() if p.name!='run.json' and p.is_file()}
    manifest.write_text(json.dumps({'signature':signature,'outputs':outputs,'assumptions':notes},indent=2)+'\n')
    return output


def load_execution_results(root=None):
    """Read-only verified UI/notebook boundary; never downloads or refits."""
    root=project_root(root);config=load_config(root=root);folder=root/config['execution']['results']
    m=json.loads((folder/'run.json').read_text())
    if m['signature']!=dict(_signature(root,config),paper_sha256=file_sha256(configured_path(config,'study',root)/'funded_monthly.csv')):
        raise ValueError('Execution results are stale; run python scripts/run_execution_study.py')
    for p,digest in m['outputs'].items():
        if file_sha256(root/p)!=digest:raise ValueError('Execution output fingerprint changed')
    frames={k:pd.read_csv(folder/(k+'.csv')) for k in ['monthly','metrics','endpoints']}
    frames['monthly']['month']=pd.PeriodIndex(frames['monthly'].month,freq='M')
    return frames,m


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root');p.add_argument('--force',action='store_true')
    a=p.parse_args(argv);run_execution_study(a.root,force=a.force)

if __name__=='__main__':main()
