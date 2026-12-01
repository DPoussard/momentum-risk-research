"""Daily close execution, distinct from the unchanged monthly paper account.

Prices and ordinary returns are assumed available after their session's close.
This is an explicit end-of-day availability model, not a historical-vintage feed.
Targets are frozen at the preceding month-end; only pre-existing holdings earn
that next session's return. Missing return increments are zero valuations, never
execution permissions. Orders expire daily and are resubmitted against the frozen
share-equivalent target until replaced at the next decision. No queue, volume,
short locate, or market impact model is inferred from CRSP closing observations.
"""
from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass
class ExecutionResult:
    daily: pd.DataFrame
    orders: pd.DataFrame
    final_positions: pd.DataFrame
    endpoint: dict | None = None


def simulate_execution(targets, calendar, batches, events=None, *, start, end,
                       transaction_cost_bps=0., financing_cost_bps=0.,
                       terminal_liquidation=False, capture_orders=True, status_history=None):
    """Replay a daily funded account from standardized, availability-gated inputs.

    targets: month/permno/signed_weight, known after preceding month's close.
    batches: iterator of frames with date, permno, total_return, price_return,
      quote_observed, status (active/halted/suspended/unknown), optionally
      available_at. Returns with later availability are booked when available;
      a late record never supplies a contemporaneous execution quote.
    events: permno/event_date/available_at/payoff_return. A delisted position
      becomes a nontradable receivable; numeric payoff is applied exactly once
      no earlier than available_at. Unknown payoff remains valued at its last
      value (zero increment), without inventing cash settlement.

    Frozen share-equivalent targets are carried using ex-distribution returns.
    This uses CRSP's split/distribution-adjusted return accounting rather than
    treating raw prices across splits as directly comparable share prices.
    Fees are deducted from cash only for executed absolute notional. Targets
    reference decision-time NAV, not the unknown next close or after-fee NAV.
    """
    for v in [transaction_cost_bps, financing_cost_bps]:
        if not np.isfinite(v) or v < 0:
            raise ValueError("Costs must be finite and nonnegative")
    dates = pd.DatetimeIndex(calendar)
    if dates.hasnans or not dates.is_unique or not dates.is_monotonic_increasing:
        raise ValueError("Calendar must contain unique sorted sessions")
    dates = dates[(dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))]
    if dates.empty:
        raise ValueError("Empty execution window")
    t = targets.copy()
    t['month'] = pd.PeriodIndex(t.month, freq='M')
    if t.duplicated(['month','permno']).any() or not np.isfinite(t.signed_weight).all():
        raise ValueError("Targets must be unique and finite")
    if not pd.PeriodIndex(sorted(t.month.unique()),freq='M').equals(pd.period_range(dates[0].to_period('M'),dates[-1].to_period('M'),freq='M')):
        raise ValueError("Targets must cover every replay month")
    e = pd.DataFrame(columns=['permno','event_date','available_at','payoff_return']) if events is None else events.copy()
    e=e.loc[pd.to_datetime(e.event_date).ge(dates[0]) & pd.to_datetime(e.event_date).le(dates[-1])]
    if e.duplicated(['permno','event_date']).any():
        raise ValueError("Duplicate terminal events")
    ids = pd.Index(sorted(set(t.permno) | set(e.permno)), name='permno')
    n = len(ids)
    position = np.zeros(n); desired = np.zeros(n)
    receivable = np.zeros(n, dtype=bool); dead = np.zeros(n,dtype=bool)
    claim_id=np.full(n,-1,dtype=int)
    claim_date=np.full(n,np.datetime64('NaT','ns'),dtype='datetime64[ns]')
    cash = 1.; nav = 1.; alive = True
    last_status = np.full(n,'unknown',dtype=object)
    last_quote = np.zeros(n,dtype=bool)
    last_attempt_state=np.zeros(n,dtype=np.int8)
    target_groups = {m:g for m,g in t.groupby('month')}
    # Event dates and availability are distinct; no future payoff enters earlier NAV.
    notices = {}; settlements = {}
    for event_id,row in enumerate(e.itertuples(index=False)):
        event = pd.Timestamp(row.event_date)
        if pd.isna(event):
            continue
        j = ids.get_loc(row.permno)
        k = dates.searchsorted(event)
        if k < len(dates): notices.setdefault(dates[k],[]).append((j,event_id,event))
        available = pd.Timestamp(row.available_at)
        payoff = row.payoff_return
        if pd.notna(available) and np.isfinite(payoff) and payoff >= -1:
            k = dates.searchsorted(max(event,available))
            if k < len(dates): settlements.setdefault(dates[k],[]).append((j,event_id,float(payoff)))
    # Trading-state evidence is independent of return-row coverage. A known
    # H/S interval remains a halt even when no daily stock row was downloaded.
    status_updates={}
    known_status=np.full(n,'unknown',dtype=object)
    halted_indices=set()
    if status_history is not None:
        sh=status_history.loc[status_history.tradingstatusflg.isin(['H','S'])].sort_values(['permno','secinfostartdt']).copy()
        for row in sh.itertuples(index=False):
            if row.permno not in ids:continue
            first=dates.searchsorted(pd.Timestamp(row.secinfostartdt))
            after=dates.searchsorted(pd.Timestamp(row.secinfoenddt),side='right')
            if first>=len(dates) or after==0:continue
            j=ids.get_loc(row.permno)
            status_updates.setdefault(dates[first],[]).append((j,'halted' if row.tradingstatusflg=='H' else 'suspended'))
            if after<len(dates):status_updates.setdefault(dates[after],[]).append((j,'unknown'))
    orders=[]; rows=[]; decision_date=pd.NaT; current_month=None; endpoint=None
    fee = transaction_cost_bps/10000
    # An input batch may be annual; never require all raw data in memory.
    iterator = iter(batches); pending = {}; exhausted = False
    def add_batch(frame):
        f=frame.copy()
        f['source_date']=pd.to_datetime(f.date)
        f['available_at']=pd.to_datetime(f.get('available_at',f.source_date))
        if f.available_at.isna().any() or (f.available_at < f.source_date).any():
            raise ValueError("Availability cannot precede the source session")
        if f.duplicated(['permno','source_date']).any():
            raise ValueError("Duplicate ordinary stock/session record")
        bound=f.source_date.max() if len(f) else pd.NaT
        f=f.loc[f.available_at.ge(dates[0]) & f.available_at.le(dates[-1])]
        for (observed,_),g in f.groupby(['available_at','source_date'],sort=True):
            k=dates.searchsorted(observed)
            if k<len(dates): pending.setdefault(dates[k],[]).append(g)
        return bound
    loaded_until=pd.NaT
    # Load one batch ahead so an annual boundary cannot hide a delayed release.
    def ensure_loaded(day):
        nonlocal loaded_until,exhausted
        while not exhausted and (pd.isna(loaded_until) or loaded_until < day):
            try:
                bound=add_batch(next(iterator))
                if pd.notna(bound): loaded_until=bound
            except StopIteration:
                exhausted=True
    for k,day in enumerate(dates):
        month=day.to_period('M')
        if month!=current_month:
            # Prior month-end NAV and stock weights determine fixed quantities.
            # Establishment uses the same preceding-month formation convention.
            decision_date = dates[k-1] if k else month.start_time-pd.Timedelta(days=1)
            old_pending=np.flatnonzero(np.abs(desired-position)>1e-12)
            if capture_orders:
                orders.extend({'date':day,'decision_date':decision_date,'permno':ids[j],
                    'state':'superseded','trade_notional':0.,'fee':0.} for j in old_pending if not receivable[j])
            desired[:]=0.
            last_attempt_state[:]=0
            group=target_groups[month]
            j=ids.get_indexer(group.permno)
            desired[j]=group.signed_weight.to_numpy()*nav
            # A later, independently formed listing may reopen after settlement.
            dead[j[~receivable[j]]]=False
            desired[dead]=0.
            membership=set(j.tolist())
            current_month=month
        ensure_loaded(day)
        for j,status in status_updates.get(day,[]):
            known_status[j]=status
            if status=='unknown':halted_indices.discard(j)
            else:halted_indices.add(j)
        pre_nav=nav; last_status[:]='unknown';last_quote[:]=False
        imputed_active=0
        active=np.flatnonzero(position!=0)
        observed_ids=set()
        for g in pending.pop(day,[]):
            g=g.loc[g.permno.isin(ids)]
            j=ids.get_indexer(g.permno)
            ordinary=~dead[j]
            total=pd.to_numeric(g.total_return).to_numpy(float)
            price=pd.to_numeric(g.price_return).to_numpy(float)
            if ((np.isfinite(total)&(total < -1)) | (np.isfinite(price)&(price < -1))).any():
                raise ValueError("Returns below -100% are invalid")
            missing=~np.isfinite(total)|~np.isfinite(price)
            imputed_active+=int(np.sum(missing & (position[j]!=0) & ordinary))
            observed_ids.update(j[ordinary].tolist())
            total=np.where(np.isfinite(total),total,0.)
            price=np.where(np.isfinite(price),price,0.)
            # Income is cash; ex-distribution return changes the stock value.
            old=position[j].copy()
            cash+=float(np.sum(old[ordinary]*(total[ordinary]-price[ordinary])))
            position[j[ordinary]]*=1+price[ordinary]
            desired[j[ordinary]]*=1+price[ordinary]
            current=g.source_date.eq(day).to_numpy()
            last_status[j[current]]=g.status.to_numpy()[current]
            last_quote[j[current]]=g.quote_observed.to_numpy(bool)[current]
        if halted_indices:
            known_halt=np.fromiter(halted_indices,dtype=int)
            last_status[known_halt]=known_status[known_halt]
        off_universe=sum(j not in observed_ids and j not in membership for j in active if not dead[j])
        imputed_active+=sum(j not in observed_ids for j in active if not dead[j])
        for j,event_id,event in notices.get(day,[]):
            if not receivable[j] and position[j]!=0:
                receivable[j]=True;claim_id[j]=event_id;claim_date[j]=event.to_datetime64()
            dead[j]=True;desired[j]=0.
        for j,event_id,payoff in settlements.get(day,[]):
            # A later listing/current position is not entitled to an old payoff.
            if not receivable[j] or claim_id[j]!=event_id:continue
            cash+=position[j]*(1+payoff)
            position[j]=0.;desired[j]=0.;receivable[j]=False;dead[j]=True
            claim_id[j]=-1;claim_date[j]=np.datetime64('NaT','ns')
        terminal = terminal_liquidation and k==len(dates)-1
        if terminal:
            desired[:]=0.
        financing=max(-cash,0)*financing_cost_bps/10000/252
        cash-=financing
        if k==len(dates)-1:
            endpoint={'positions':pd.DataFrame({'permno':ids,'position_value':position.copy(),
                'desired_value':desired.copy(),'terminal_receivable':receivable.copy(),
                'dead':dead.copy(),'last_status':last_status.copy(),'last_quote':last_quote.copy(),
                'claim_event_date':claim_date.copy()}),
                'cash':cash,'pre_nav':pre_nav}
        delta=desired-position
        candidate=(np.abs(delta)>1e-12)&~dead
        executable=candidate & last_quote & (last_status=='active')
        halted=candidate & np.isin(last_status,['halted','suspended'])
        unknown=candidate & ~executable & ~halted
        turnover=float(np.sum(np.abs(delta[executable])))
        charge=turnover*fee
        cash-=float(np.sum(delta[executable]))+charge
        position[executable]=desired[executable]
        if capture_orders:
            # Keep every actual fill and each blocked-state transition. Repeated
            # DAY expirations remain exact daily counts, avoiding millions of
            # redundant identical stock-event rows for long unquoted positions.
            attempt_state=np.where(executable,1,np.where(halted,2,np.where(unknown,3,0))).astype(np.int8)
            changed=candidate & ((attempt_state!=last_attempt_state)|executable)
            for j in np.flatnonzero(changed):
                state='filled' if executable[j] else 'halted_expired' if halted[j] else 'unknown_expired'
                orders.append({'date':day,'decision_date':decision_date,'permno':ids[j],
                    'state':state,'trade_notional':float(delta[j]) if executable[j] else 0.,
                    'fee':float(abs(delta[j])*fee) if executable[j] else 0.})
            last_attempt_state=attempt_state
        nav=float(cash+np.sum(position))
        if nav<=0 or not np.isfinite(nav):
            alive=False
        rows.append({'date':day,'month':month,'decision_date':decision_date,'pre_nav':pre_nav,
            'end_nav':nav,'cash':cash,'stock_value':float(position.sum()),
            'net_return':nav/pre_nav-1 if alive else np.nan,
            'traded_notional':turnover,'transaction_cost':charge,'financing_cost':financing,
            'turnover':turnover/pre_nav,'fee_fraction':charge/pre_nav,
            'halted_orders':int(halted.sum()),'unknown_orders':int(unknown.sum()),
            'filled_orders':int(executable.sum()),'imputed_active_returns':imputed_active,
            'off_universe_active_returns':off_universe,
            'receivable_gross':float(np.abs(position[receivable]).sum()),
            'gross_exposure':float(np.abs(position).sum()/nav) if alive else np.nan,
            'state':'ok' if alive else 'insolvent','terminal_liquidation_requested':terminal})
        if not alive:
            # Never silently restart a failed account or report shortened metrics.
            raise ValueError(f"Execution account insolvent at {day.date()}")
    residual=pd.DataFrame({'permno':ids,'position_value':position,'desired_value':desired,
        'terminal_receivable':receivable,'last_status':last_status,'last_quote':last_quote,
        'claim_event_date':claim_date})
    residual=residual.loc[(residual.position_value!=0)|(residual.desired_value!=0)]
    return ExecutionResult(pd.DataFrame(rows).set_index('date'),pd.DataFrame(orders),residual,endpoint)
