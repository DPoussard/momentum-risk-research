import numpy as np
import pandas as pd
import pytest
from types import SimpleNamespace
from momentum_risk_project import model_risk as mod


def params():
    return dict(window=126,trading_days_per_month=21,annual_target=.12,ewma_decay=.94,garch_estimation_window=100,garch_distribution="normal")


def test_holding_forecasts_lag_once_and_do_not_skip_nan_origins():
    idx=pd.period_range("2000-01",periods=3,freq="M")
    f=pd.DataFrame({k:[.04,.05,.06] for k in mod.MODEL_STRATEGIES},index=idx)
    r=mod.holding_risk(f,idx+1,.12)
    np.testing.assert_allclose(r["garch"].weight, .12/np.sqrt(12)/f.garch)
    f.loc[idx[1],"garch"]=np.nan
    with pytest.raises(ValueError,match="no fallback"):
        mod.holding_risk(f,idx+1,.12)


def test_forecasts_preserve_missing_actual_month_end(monkeypatch):
    d=pd.Series(.01,index=pd.bdate_range("2000-01-01",periods=150))
    def fake_hist(daily,**kwargs):
        v=pd.Series(.04,index=daily.index);v.loc['2000-02-29']=np.nan;return v
    monkeypatch.setattr(mod,"historical_volatility",fake_hist)
    monkeypatch.setattr(mod,"garch_monthly_volatility",lambda d,**k: pd.Series(.04,index=d.index.to_period('M').unique()))
    f=mod.compute_forecasts(d,params())
    assert pd.isna(f.loc['2000-02','historical'])


def test_model_cache_reuses_verified_inputs_and_rejects_stale_offline(monkeypatch,tmp_path):
    d=pd.Series(.01,index=pd.bdate_range("1999-01-01","2000-06-30"),name="WML")
    b=SimpleNamespace(daily_reconstructed=d.to_frame());months=pd.period_range('2000-01','2000-06',freq='M')
    calls=[]
    def fake(daily,risk):
        calls.append(1)
        return pd.DataFrame({k:.04 for k in mod.MODEL_STRATEGIES},index=daily.index.to_period('M').unique())
    monkeypatch.setattr(mod,'compute_forecasts',fake)
    mod.model_risk(b,months,params(),tmp_path)
    mod.model_risk(b,months,params(),tmp_path,allow_fit=False)
    assert len(calls)==1
    b.daily_reconstructed.iloc[-1,0]=.2
    with pytest.raises(ValueError,match='stale'):
        mod.model_risk(b,months,params(),tmp_path,allow_fit=False)
    mod.model_risk(b,months,params(),tmp_path)
    assert len(calls)==2


def test_garch_future_returns_cannot_change_earlier_origins():
    from momentum_risk_project.garch import garch_monthly_volatility
    rng=np.random.default_rng(4576)
    d=pd.Series(rng.normal(0,.01,300),index=pd.bdate_range('2000-01-03',periods=300))
    changed=d.copy();changed.loc['2000-10-01':]*=3
    a=garch_monthly_volatility(d,estimation_window=100)
    b=garch_monthly_volatility(changed,estimation_window=100)
    pd.testing.assert_series_equal(a.loc[:'2000-09'],b.loc[:'2000-09'])
    assert not np.allclose(a.loc['2000-10':],b.loc['2000-10':])


def test_nonconvergent_garch_is_missing_not_a_baseline_substitute(monkeypatch):
    from momentum_risk_project import garch
    fakefit=SimpleNamespace(convergence_flag=1)
    monkeypatch.setattr(garch,'arch_model',lambda *a,**k:SimpleNamespace(fit=lambda **kw:fakefit))
    d=pd.Series(.01,index=pd.bdate_range('2000-01-03',periods=150))
    result=garch.garch_monthly_volatility(d,estimation_window=100)
    assert result.isna().all()
