"""Optional read-only CRSP supplement for stocks exiting selected daily caches.

Existing caches are immutable. Each exit is followed to its first active TR
close or next delisting event, whichever occurs first; all intervening source
rows are retained, including missing returns. Resume files are hash checked.
"""
import argparse
import hashlib
import json
from pathlib import Path
import pandas as pd
from .config import load_config,configured_path
from .paths import project_root
from .wml_pipeline import load_build,file_sha256


def exit_requests(holdings,end):
    h=holdings.loc[holdings.momentum_decile.isin([1,10]),['permno','month']].drop_duplicates()
    previous=h.assign(month=h.month+1)
    requests=previous.merge(h.assign(present=True),on=['permno','month'],how='left')
    return requests.loc[requests.present.isna() & requests.month.le(pd.Period(end)),['permno','month']].sort_values(['month','permno'])


def exit_sql(requests,end,*,legacy_plan=False):
    values=','.join(f"({int(r.permno)},DATE '{r.month.start_time.date()}')" for r in requests.itertuples(index=False))
    sql = f"""WITH requested(permno,start_date) AS (VALUES {values}), bounds AS (
      SELECT r.*,LEAST(
        COALESCE((SELECT min(d.dlycaldt) FROM crsp_a_stock.dsf_v2 d
          JOIN crsp_a_stock.stksecurityinfohist s ON d.permno=s.permno
            AND d.dlycaldt BETWEEN s.secinfostartdt AND s.secinfoenddt
          WHERE d.permno=r.permno AND d.dlycaldt>=r.start_date
            AND d.dlycaldt<=DATE '{end}' AND d.dlyprc>0 AND d.dlyprcflg='TR'
            AND s.tradingstatusflg='A'),DATE '{end}'),
        COALESCE((SELECT min(e.delistingdt) FROM crsp_a_stock.stkdelists e
          WHERE e.permno=r.permno AND e.delistingdt>=r.start_date),DATE '{end}')
      ) AS end_date FROM requested r)
      SELECT DISTINCT d.permno,d.dlycaldt,d.dlydelflg,d.dlyret::float8,
        d.dlyretx::float8,d.dlyprc::float8,d.dlyprcflg,d.dlyretmissflg,
        d.dlyretdurflg,d.dlyprevdt,d.dlycumfacpr::float8
      FROM bounds b JOIN crsp_a_stock.dsf_v2 d ON d.permno=b.permno
        AND d.dlycaldt BETWEEN b.start_date AND b.end_date
      ORDER BY d.dlycaldt,d.permno,d.dlydelflg"""
    if legacy_plan:
        return sql
    # Compute each cutoff once. The neutral date addition prevents a costly
    # calendar-wide bitmap scan; the stock index still retrieves the same rows.
    return sql.replace('bounds AS (','bounds AS MATERIALIZED (').replace(
        'AND d.dlycaldt BETWEEN b.start_date AND b.end_date',
        'AND (d.dlycaldt + 0) BETWEEN b.start_date AND b.end_date')


def first_possible_entries(holdings,batches):
    """Earliest positive TR observation during a selected holding month.

    This is a conservative necessary condition, not proof of a fill. An exit
    before any such observation cannot involve a position in the current model.
    Status/terminal restrictions may rule out more entries, never fewer.
    """
    members=holdings.loc[holdings.momentum_decile.isin([1,10]),['permno','month']].drop_duplicates()
    found=[]
    for frame in batches:
        d=frame.loc[frame.dlydelflg.eq('N') & frame.dlyprc.gt(0) & frame.dlyprcflg.eq('TR'),['permno','dlycaldt']].copy()
        if d.empty:continue
        d['date']=pd.to_datetime(d.dlycaldt);d['month']=d.date.dt.to_period('M')
        local=members.loc[members.month.isin(d.month.unique())]
        d=d.merge(local,on=['permno','month'],how='inner',validate='many_to_one')
        if len(d):found.append(d.groupby('permno').date.min())
    if not found:return pd.Series(dtype='datetime64[ns]',name='first_possible_entry')
    return pd.concat(found).groupby(level=0).min().rename('first_possible_entry')


def possible_held_exits(requests,first_entries):
    observed=requests.permno.map(first_entries)
    return requests.loc[observed.lt(requests.month.dt.start_time)]


def _empty_daily(path):
    fields={'permno':'int64','dlycaldt':'datetime64[ns]','dlydelflg':'object',
        'dlyret':'float64','dlyretx':'float64','dlyprc':'float64','dlyprcflg':'object',
        'dlyretmissflg':'object','dlyretdurflg':'object','dlyprevdt':'datetime64[ns]',
        'dlycumfacpr':'float64'}
    pd.DataFrame({k:pd.Series(dtype=v) for k,v in fields.items()}).to_parquet(path,index=False)


def _query(requests,end,year,*,legacy=False):
    if requests.empty:
        return f'-- No possible prior TR entry for requested exits in {year}; end={end}'
    return exit_sql(requests,end,legacy_plan=legacy)


def download_execution_exits(root=None,progress=print):
    from .wrds_stock import connect_readonly,_extract
    root=project_root(root);config=load_config(root=root)
    b=load_build(configured_path(config,'build',root))
    requests=exit_requests(b.holdings,config['periods']['end'])
    folder=root/'data/raw/execution_exit_quotes';folder.mkdir(parents=True,exist_ok=True)
    signature=hashlib.sha256(pd.util.hash_pandas_object(requests,index=False).values.tobytes()).hexdigest()
    mp=folder/'cache_manifest.json'
    m=json.loads(mp.read_text()) if mp.exists() else {'status':'incomplete','request_digest':signature,'files':{}}
    if m['request_digest']!=signature:raise ValueError('Exit universe changed; preserve the old supplement and use a fresh cache')
    end=str(pd.Period(config['periods']['end']).end_time.date())
    # Complete legacy caches can be verified without any new source scan.
    full_valid=m.get('status')=='complete'
    for year,g in requests.groupby(requests.month.dt.year):
        key=str(year);item=m['files'].get(key);path=folder/(key+'.parquet')
        if item is None:full_valid=False;continue
        if not path.is_file() or file_sha256(path)!=item['sha256']:
            raise ValueError('Frozen exit supplement changed')
        allowed={hashlib.sha256(exit_sql(g,end,legacy_plan=legacy).encode()).hexdigest() for legacy in [False,True]}
        if item['query_sha256'] not in allowed:full_valid=False
    if full_valid:
        progress('Verified frozen exit supplement; no file or timestamp changed')
        return folder
    from .pipeline import verify_cache
    from .wml_pipeline import membership_digest
    raw=configured_path(config,'daily_cache',root)
    base=verify_cache(raw);att=verify_cache(raw,'membership_manifest.json')
    if att.get('cache_manifest_sha256')!=file_sha256(raw/'cache_manifest.json') or att.get('membership_digest')!=membership_digest(b.holdings):
        raise ValueError('Entry-evidence daily universe differs')
    def entry_batches():
        for key in sorted(att['files']):
            if key.startswith('held_daily/'):
                path=raw/key
                if not path.is_file():path=raw/(key+'.parquet')
                yield pd.read_parquet(path,columns=['permno','dlycaldt','dlydelflg','dlyprc','dlyprcflg'])
    first=first_possible_entries(b.holdings,entry_batches())
    connection=None;downloaded=False
    from datetime import datetime,timezone
    m.setdefault('extraction_started_utc',datetime.now(timezone.utc).isoformat())
    try:
        for year,g in requests.groupby(requests.month.dt.year):
            key=str(year);path=folder/(key+'.parquet')
            effective=possible_held_exits(g,first);sql=_query(effective,end,year)
            query_hash=hashlib.sha256(sql.encode()).hexdigest()
            if key in m['files']:
                item=m['files'][key]
                allowed={hashlib.sha256(q.encode()).hexdigest() for q in [
                    _query(effective,end,year),_query(effective,end,year,legacy=True),
                    exit_sql(g,end),exit_sql(g,end,legacy_plan=True)]}
                if not path.is_file() or file_sha256(path)!=item['sha256'] or item['query_sha256'] not in allowed:
                    raise ValueError('Frozen exit supplement changed')
                continue
            if effective.empty:
                _empty_daily(path);count=0
            else:
                if connection is None:connection=connect_readonly()
                count=_extract(connection,sql,path,'daily_exit_'+key)
            downloaded=True
            m['files'][key]={'sha256':file_sha256(path),'rows':count,'query_sha256':query_hash,
                'requests':len(g),'queried_requests':len(effective),'unheld_requests_pruned':len(g)-len(effective)}
            mp.write_text(json.dumps(m,indent=2)+'\n')
            progress(f'Exit quote supplement: {year}, {len(effective)}/{len(g)} possible-held exits, {count} records')
        if m.get('status')=='complete' and not downloaded:
            progress('Verified frozen exit supplement; no file or timestamp changed')
            return folder
        m.update(status='complete',extraction_completed_utc=datetime.now(timezone.utc).isoformat(),
            query_plans='Legacy and materialized per-security plans have identical row selection; existing broad files preserved',
            entry_evidence_manifest_sha256=file_sha256(raw/'membership_manifest.json'),
            entry_filter='Skip only exits before any positive TR observation during selected history; such stocks cannot have been held under this execution proxy',
            source='WRDS crsp_a_stock.dsf_v2/stksecurityinfohist/stkdelists; read-only',
            scope='Possible-held exits through first active TR close or next delisting; older broad downloads retained')
        mp.write_text(json.dumps(m,indent=2)+'\n')
    finally:
        if connection is not None:connection.close()
    return folder


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root');a=p.parse_args()
    download_execution_exits(a.root)

if __name__=='__main__':main()
