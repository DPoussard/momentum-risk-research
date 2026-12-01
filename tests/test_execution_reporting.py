import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from momentum_risk_project.execution_study import load_execution_results,_monthly
from momentum_risk_project.wml_pipeline import file_sha256
from momentum_risk_project.config import load_config
from momentum_risk_project.execution import ExecutionResult


def test_monthly_execution_return_compounds_every_session_and_keeps_trade_counts():
    dates=pd.to_datetime(['2000-01-03','2000-01-04','2000-02-01'])
    d=pd.DataFrame({'month':dates.to_period('M'),'pre_nav':[1.,1.1,1.32],
        'end_nav':[1.1,1.32,1.188],'turnover':[2.,0.,.5],
        'fee_fraction':[.002,0.,.0005],'halted_orders':[1,2,0],
        'unknown_orders':[2,3,4],'filled_orders':[2,0,1],
        'imputed_active_returns':[0,1,2],'off_universe_active_returns':[0,1,1],
        'receivable_gross':[0.,.1,.1],'gross_exposure':[2.,2.,2.]},index=dates)
    m=_monthly(ExecutionResult(d,pd.DataFrame(),pd.DataFrame()))
    assert m.net_return.iloc[0]==pytest.approx(.32)
    assert m.net_return.iloc[1]==pytest.approx(-.1)
    assert m.halted_order_days.iloc[0]==3 and m.unknown_order_days.iloc[0]==5
    assert m.off_universe_active_returns.iloc[0]==1


def test_verified_execution_reader_rejects_changed_output_and_never_rebuilds(tmp_path,monkeypatch):
    import momentum_risk_project.execution_study as module
    config=load_config()
    folder=tmp_path/config['execution']['results'];folder.mkdir(parents=True)
    paper=tmp_path/config['paths']['study']/'funded_monthly.csv';paper.parent.mkdir(parents=True)
    paper.write_text('month,net_return\n2000-01,0.1\n')
    for name in ['monthly','metrics','endpoints']:
        (folder/(name+'.csv')).write_text('month,value\n2000-01,1\n')
    signature={'frozen':True}
    monkeypatch.setattr(module,'load_config',lambda **kw:config)
    monkeypatch.setattr(module,'_signature',lambda *args:signature.copy())
    manifest={'signature':dict(signature,paper_sha256=file_sha256(paper)),
        'outputs':{str(p.relative_to(tmp_path)):file_sha256(p) for p in folder.glob('*.csv')}}
    (folder/'run.json').write_text(json.dumps(manifest))
    f,_=load_execution_results(tmp_path)
    assert f['monthly'].month.iloc[0]==pd.Period('2000-01')
    old=list(tmp_path.rglob('*'))
    (folder/'monthly.csv').write_text('corrupt')
    with pytest.raises(ValueError,match='fingerprint'):load_execution_results(tmp_path)
    assert list(tmp_path.rglob('*'))==old
    (folder/'run.json').unlink()
    with pytest.raises(FileNotFoundError):load_execution_results(tmp_path)


def test_unrecognized_execution_policy_is_rejected(tmp_path):
    import yaml
    config=load_config();config['execution']['missing_return']='zero_means_fill'
    path=tmp_path/'config.yaml';path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError,match='execution protocol'):load_config(path,root=tmp_path)


def test_completed_exit_cache_verifies_without_rewriting_or_connecting(tmp_path,monkeypatch):
    import hashlib
    from types import SimpleNamespace
    import momentum_risk_project.execution_data as data
    import momentum_risk_project.wrds_stock as wrds
    h=pd.DataFrame({'permno':[1],'month':pd.PeriodIndex(['2000-01'],freq='M'),'momentum_decile':[1]})
    c={'periods':{'end':'2000-03'},'paths':{'build':'build'}}
    monkeypatch.setattr(data,'load_config',lambda **kw:c)
    monkeypatch.setattr(data,'load_build',lambda *args:SimpleNamespace(holdings=h))
    monkeypatch.setattr(wrds,'connect_readonly',lambda:pytest.fail('A frozen cache must not reconnect'))
    folder=tmp_path/'data/raw/execution_exit_quotes';folder.mkdir(parents=True)
    p=folder/'2000.parquet';p.write_bytes(b'frozen test evidence')
    req=data.exit_requests(h,'2000-03')
    signature=hashlib.sha256(pd.util.hash_pandas_object(req,index=False).values.tobytes()).hexdigest()
    m={'status':'complete','request_digest':signature,'files':{'2000':{'sha256':file_sha256(p),
        'query_sha256':hashlib.sha256(data.exit_sql(req,'2000-03-31',legacy_plan=True).encode()).hexdigest()}}}
    mp=folder/'cache_manifest.json';mp.write_text(json.dumps(m));before=mp.read_bytes()
    assert data.download_execution_exits(tmp_path,progress=lambda *a:None)==folder
    assert mp.read_bytes()==before and p.read_bytes()==b'frozen test evidence'


def test_exit_merge_preserves_primary_and_normalizes_only_date_representation():
    from momentum_risk_project.execution_study import merge_daily_sources
    from datetime import date
    primary=pd.DataFrame({'permno':[1],'dlycaldt':[date(2000,1,3)],'dlydelflg':['N'],
        'dlyret':[.01],'dlyprevdt':[date(1999,12,31)]})
    frozen=primary.copy(deep=True)
    extra=pd.concat([primary,primary.assign(permno=2)],ignore_index=True)
    extra['dlycaldt']=pd.to_datetime(extra.dlycaldt)
    extra['dlyprevdt']=pd.to_datetime(extra.dlyprevdt)
    merged,audit=merge_daily_sources(primary,extra)
    assert audit=={'primary_rows':1,'supplement_rows':2,'merged_rows':2,'exact_overlap_rows':1,'new_rows':1,'frozen_month_new_rows_ignored':0}
    assert merged.loc[merged.permno.eq(1),'dlyret'].item()==.01
    pd.testing.assert_frame_equal(primary,frozen)
    extra.loc[0,'dlyret']=.02
    with pytest.raises(ValueError,match='Conflicting source vintages'):
        merge_daily_sources(primary,extra)


def test_exit_queries_prune_only_stocks_that_could_not_have_entered():
    from momentum_risk_project.execution_data import first_possible_entries,possible_held_exits
    h=pd.DataFrame({'permno':[1,2,2],'month':pd.PeriodIndex(['2000-01','2000-01','2000-03'],freq='M'),
        'momentum_decile':[1,10,10]})
    d=pd.DataFrame({'permno':[1,2,2,3],'dlycaldt':pd.to_datetime(['2000-01-03','2000-01-03','2000-03-01','2000-01-03']),
        'dlydelflg':'N','dlyprc':[10.,10.,10.,10.],'dlyprcflg':['TR','BA','TR','TR']})
    first=first_possible_entries(h,[d])
    assert first.loc[1]==pd.Timestamp('2000-01-03') and first.loc[2]==pd.Timestamp('2000-03-01')
    assert 3 not in first.index
    req=pd.DataFrame({'permno':[1,2,2],'month':pd.PeriodIndex(['2000-02','2000-02','2000-04'],freq='M')})
    eligible=possible_held_exits(req,first)
    assert list(zip(eligible.permno,eligible.month.astype(str)))==[(1,'2000-02'),(2,'2000-04')]


def test_supplement_does_not_revise_attested_selected_month_gaps():
    from momentum_risk_project.execution_study import merge_daily_sources
    primary=pd.DataFrame({'permno':[1],'dlycaldt':pd.to_datetime(['2000-01-03']),
        'dlydelflg':['N'],'dlyret':[0.]})
    extra=pd.DataFrame({'permno':[1,1],'dlycaldt':pd.to_datetime(['2000-01-04','2000-02-01']),
        'dlydelflg':['N','N'],'dlyret':[.2,.1]})
    membership=pd.DataFrame({'permno':[1],'month':pd.PeriodIndex(['2000-01'],freq='M')})
    merged,audit=merge_daily_sources(primary,extra,frozen_membership=membership)
    assert audit['frozen_month_new_rows_ignored']==1 and audit['new_rows']==1
    assert not merged.dlycaldt.eq(pd.Timestamp('2000-01-04')).any()
    assert merged.dlycaldt.eq(pd.Timestamp('2000-02-01')).any()


def test_supplement_year_reader_filters_actual_dates_across_request_year_files(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    import pyarrow.dataset as ds
    from datetime import date
    from momentum_risk_project.execution_study import read_exit_year
    p=tmp_path/'requested_1999.parquet'
    pq.write_table(pa.table({'permno':[1,1],'dlycaldt':pa.array([date(1999,12,31),date(2000,1,3)],type=pa.date32())}),p)
    frame=read_exit_year(ds.dataset([str(p)],format='parquet'),2000)
    assert len(frame)==1 and frame.dlycaldt.iloc[0]==date(2000,1,3)
