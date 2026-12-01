"""Build the evidence-backed HTML presentation and timed English script.

Numerical inputs are regenerated package results; no notebook or old outputs are
read. Paper reference values are explicitly labelled in configs/config.yaml.
"""
from pathlib import Path
import argparse, hashlib, html, json, re
import numpy as np
import pandas as pd
from .paths import project_root
from .config import load_config, configured_path
from .wml_pipeline import file_sha256, load_build
from .model_risk import model_risk, MODEL_LABELS
from .garch_evaluation import forecast_accuracy, forecast_loss_test


def build_presentation(root=None, config=None):
    root=project_root(root);c=load_config(root=root) if config is None else config
    study=configured_path(c,"study",root);out=configured_path(c,"results",root)/"extension/tables/presentation"
    out.mkdir(parents=True,exist_ok=True)
    metrics=pd.read_csv(study/"metrics.csv")
    build=load_build(configured_path(c,"build",root))
    months=pd.period_range(c["periods"]["study_start"],c["periods"]["end"],freq="M")
    risks,forecasts=model_risk(build,months,c["risk"],study,allow_fit=False)
    labels={"unmanaged":"Unmanaged","managed_own_risk":"Historical","managed_ewma":"EWMA","managed_garch":"GARCH"}
    windows={"historical":"paper_available_common","extension":"extension_disjoint"}
    blocks={}
    for label,window in windows.items():
        f=metrics.loc[metrics.window.eq(window)&metrics.method.eq("funded_account")&metrics.cost_bps_per_dollar.eq(10)].copy()
        f["model"]=f.strategy.map(labels);blocks[label]=f.set_index("model").loc[list(labels.values())]
    gross=metrics.loc[metrics.window.eq("paper_available_common")&metrics.method.eq("gross")].set_index("strategy")
    realized=build.daily_reconstructed.WML.pow(2).groupby(build.daily_reconstructed.index.to_period("M")).sum(min_count=1).pow(.5)
    accuracy={};tests={}
    for label,window in windows.items():
        idx=pd.period_range(*c["windows"][window],freq="M");pred=forecasts.copy();pred.index+=1;pred=pred.reindex(idx)
        accuracy[label]=forecast_accuracy(realized.reindex(idx),pred)
        tests[label]=forecast_loss_test(realized.reindex(idx),pred.historical,pred.garch)
        accuracy[label].to_csv(out/(label+"_forecast_accuracy.csv"));tests[label].to_csv(out/(label+"_forecast_loss_HAC.csv"))
    p=c["paper"]["table3"];evidence={"paper":p,"historical":blocks["historical"].reset_index().to_dict("records"),"extension":blocks["extension"].reset_index().to_dict("records"),"paper_source":c["paper"]["source"],"windows":c["windows"]}
    def pct(x):return f"{100*float(x):.2f}%"
    def sr(x):return f"{float(x):.3f}"
    def net_table(label):
        return {"headers":["Model","Mean / yr","Vol / yr","Sharpe","Max drawdown"],"rows":[[name,pct(row["Annualized Mean Return"]),pct(row["Annualized Volatility"]),sr(row["Sharpe (rf=0)"]),pct(row["Maximum Drawdown"])] for name,row in blocks[label].iterrows()]}
    execution_dir=configured_path(c,"results",root)/"extension/execution"
    execution=pd.read_csv(execution_dir/"metrics.csv")
    endpoints=pd.read_csv(execution_dir/"endpoints.csv")
    assumptions=json.loads((execution_dir/"assumptions.json").read_text())
    executed={}
    for label,window in windows.items():
        f=execution.loc[execution.window.eq(window)&execution.cost_bps.eq(10)&execution.protocol.eq("next_close_liquidate")].copy()
        f["model"]=f.strategy.map(labels)
        executed[label]=f.set_index("model").loc[list(labels.values())]
        assert f.months.eq(len(pd.period_range(*c["windows"][window],freq="M"))).all()
    endpoint=endpoints.loc[endpoints.cost_bps.eq(10)&endpoints.protocol.eq("next_close_liquidate")].copy()
    endpoint["model"]=endpoint.strategy.map(labels);endpoint=endpoint.set_index("model").loc[list(labels.values())]
    audit_path=root/"report/references/terminal_source_audit_20261130.json"
    terminal_audit=json.loads(audit_path.read_text())
    evidence.update(execution={k:v.reset_index().to_dict("records") for k,v in executed.items()},
        endpoints=endpoint.reset_index().to_dict("records"),execution_assumptions=assumptions,terminal_source_audit=terminal_audit)
    # Publish complete aggregate results, never licensed stock records.
    metrics.to_csv(out/"monthly_account_metrics.csv",index=False)
    execution.to_csv(out/"execution_metrics.csv",index=False)
    endpoints.to_csv(out/"execution_endpoints.csv",index=False)
    def execution_table(label):
        return {"headers":["Model","Mean / yr","Vol / yr","Sharpe","Max drawdown"],"rows":[[name,pct(row["Annualized Mean Return"]),pct(row["Annualized Volatility"]),sr(row["Sharpe (rf=0)"]),pct(row["Maximum Drawdown"])] for name,row in executed[label].iterrows()]}
    def comparison_table():
        return {"headers":["Window","Model","Monthly SR","Next-close SR"],"rows":[["1929–2011" if k=="historical" else "2012–2025",model,sr(blocks[k].loc[model,"Sharpe (rf=0)"]),sr(executed[k].loc[model,"Sharpe (rf=0)"])] for k in windows for model in ["Unmanaged","Historical"]]}
    source="results/extension/tables/presentation/evidence.json; generated by scripts/20_presentation.py"
    slides=[]
    def add(title,body,notes,seconds,**extras):
        slides.append(dict(title=title,body=body,notes=notes,seconds=seconds,source=source,**extras))
    add("Momentum risk management",["Replication of Barroso & Santa-Clara (2015)","Do EWMA and GARCH improve on simple volatility scaling?","Historical: Aug 1929–Dec 2011 · Extension: Jan 2012–Dec 2025"],
        "We ask whether more sophisticated volatility forecasts improve momentum risk management. We replicate Barroso and Santa-Clara, reconstruct winner-minus-loser portfolios from CRSP stocks, and compare Historical, EWMA and GARCH. Our main finding is risk reduction without a clear later-sample net-performance advantage from added complexity.",30,kind="cover")
    add("The paper: scale exposure when risk changes",["Buy the winner decile; short the loser decile","Estimate risk from 126 past daily squared returns","Set next-month weight to target monthly risk / forecast risk","Paper Table 3: Sharpe 0.53 → 0.97; worst month −78.96% → −28.40%"],
        "The paper studies momentum crashes. Its central method is simple: use the previous six months of daily returns to estimate momentum risk, then scale next month's position inversely with that estimate. The annual volatility target is twelve percent. Importantly, the forecast is known before the holding month. In the paper's Table Three, the Sharpe ratio rises from zero point five three to zero point nine seven, while the worst monthly loss falls sharply.",45,formula="sigma = sqrt(21 × mean(last 126 daily returns²)); weight(t) = (0.12 / sqrt(12)) / sigma(t−1)")
    repl_rows=[]
    for label,u,m in [("Paper · 1927–2011",p["unmanaged"]["sharpe"],p["managed"]["sharpe"]),("KF · aligned dates",gross.loc["KF unmanaged","Sharpe (rf=0)"],gross.loc["KF managed","Sharpe (rf=0)"]),("Rebuilt · aligned dates",gross.loc["Rebuilt unmanaged","Sharpe (rf=0)"],gross.loc["Rebuilt managed","Sharpe (rf=0)"])]:repl_rows.append([label,sr(u),sr(m)])
    add("Replication: the risk-control direction survives",["Gross Sharpe: unmanaged versus Historical risk scaling","Paper dates differ: levels are approximate replication, not an exact match","KF and rebuilt comparisons use identical Aug 1929–Dec 2011 dates"],
        "This is our headline replication check, before transaction costs. The original paper nearly doubles the Sharpe ratio. Our Kenneth French decile benchmark and our reconstructed stock portfolio reproduce the same direction on their shared calendar. We do not describe the numerical differences as a perfect replication. The paper begins in nineteen twenty-seven, while our common model comparison starts in August nineteen twenty-nine. Data vintage, formation rules and missing-price treatment also differ. Those differences remain visible rather than being calibrated away.",50,table={"headers":["Gross comparison","Unmanaged Sharpe","Historical Sharpe"],"rows":repl_rows})
    add("Price gaps, missing returns and delisting",["Formation: observed period-end TR/BA prices; reject stale LA substitutes","Holding gaps: zero return increments; never permission to trade","Delisting: count known components once; retain unresolved values","CRSP/WRDS stocks; KF benchmark; every model uses its own risk"],
        "We distinguish eligibility, valuation and execution. Formation requires genuine period-end prices; stale last-available substitutes cannot qualify a stock. During holding, missing return components are assumed zero, but this creates neither a quote nor permission to trade. Known delisting components enter once, avoiding double counting when CIZ already includes them. Unknown terminal increments are assumed zero; the remaining asset value is not written to zero. These are disclosed research conventions, not a complete official missing-data rule.",45)
    add("Extension design: change only the risk forecast",["Historical: 126-session mean squared return","EWMA: decay 0.94; initialize with 126 sessions","GARCH(1,1): normal innovations; rolling 756-session estimation","All forecast 21-session risk; 12% target; prior-month risk forecast"],
        "We compare three forecasts. Historical volatility weights the previous one hundred twenty-six squared daily returns equally. EWMA puts more weight on recent information, with decay zero point nine four. GARCH estimates persistent conditional variance using a rolling seven-hundred-fifty-six-session window. That longer training requirement determines the common historical start. Each model predicts the same twenty-one-session horizon and sets next month's exposure. We keep these baseline choices fixed instead of selecting parameters using the extension's performance.",45)
    add("Historical net results favor EWMA modestly",["Original monthly account · same stocks/dates · 10bp one-way fee","All three scaling methods improve Sharpe and reduce drawdowns"],
        "Here are the historical results after actual stock trading costs. All three risk-scaled strategies have a higher Sharpe ratio and a smaller maximum drawdown than unmanaged momentum. EWMA has the highest Sharpe ratio in this sample, followed by the historical estimator and then GARCH. The differences among managed models are much smaller than the difference between managed and unmanaged momentum. This supports volatility management, but it is not sufficient evidence that the most complex estimator is best.",50,table=net_table("historical"),chart={"title":"Net Sharpe · Aug 1929–Dec 2011","categories":list(blocks["historical"].index),"values":blocks["historical"]["Sharpe (rf=0)"].tolist()})
    add("Later-sample returns remain weak",["Original monthly account · Jan 2012–Dec 2025 · 10bp fee","EWMA and Historical have almost identical net Sharpe; GARCH is lower"],
        "The later sample is the more demanding comparison. Absolute returns are weak across all four strategies. Historical scaling and EWMA produce almost identical net Sharpe ratios, while GARCH is slightly lower. All three managed portfolios still reduce volatility and drawdowns relative to unmanaged momentum. Our conclusion is therefore narrower than universal outperformance: the risk-control benefit persists, but replacing the simple estimator does not clearly improve net performance in this sample. This is post-sample evidence, not a claim that every observation is post-publication.",55,table=net_table("extension"),chart={"title":"Net Sharpe · Jan 2012–Dec 2025","categories":list(blocks["extension"].index),"values":blocks["extension"]["Sharpe (rf=0)"].tolist()})
    acc=accuracy['extension'];test=tests['extension']
    add("Risk control survives the execution constraints",["Month-end decision; next active TR close; prior holdings earn that day's return","H/S blocks fills; missing quotes/status are separately unfilled","Own executable daily WML supplies risk; no KF fallback","10bp; final-date liquidation ON; full metrics in appendix"],
        "The separate execution account makes decisions after month-end and attempts trades at a later active closing trade. Existing holdings earn the execution-day return. Halts and missing execution evidence both block fills, but are recorded separately. Frozen targets are resubmitted daily until replaced by the next monthly decision. Risk forecasts come from our own executable daily account. Historical scaling still beats unmanaged momentum on Sharpe in both windows, although its Sharpe falls relative to the monthly convention. This comparison changes several accounting assumptions, not only trade timing.",45,table=comparison_table())
    fee=metrics.loc[metrics.window.eq('extension_disjoint')&metrics.method.eq('funded_account')&metrics.strategy.isin(labels)].copy()
    rows=[]
    for key,name in labels.items():
        q=fee.loc[fee.strategy.eq(key)].set_index('cost_bps_per_dollar')
        rows.append([name,sr(q.loc[0,'Sharpe (rf=0)']),sr(q.loc[10,'Sharpe (rf=0)']),sr(q.loc[50,'Sharpe (rf=0)'])])
    add("Residual valuations limit tradability claims",["10bp × absolute stock dollars traded; fees reduce NAV; financing zero","812 unresolved delisting-return claims plus one BA-only terminal quote","No forced cash conversion; no volume, borrow or impact guarantee"],
        "The exit-quote supplement adds about four point two million distinct daily components. After optional final-date liquidation, eight hundred thirteen positions remain. For Historical scaling their gross book value is about one percent of NAV. Eight hundred twelve lack usable delisting returns; one has only a bid-ask quote at the endpoint. Zero incremental return preserves their book values; it does not establish recoverable cash. Fees are ten basis points on actual stock dollars traded. Financing is zero; borrow, market impact and trade capacity remain unmodeled.",45,table={"headers":["2025 endpoint","Positions","Gross / NAV"],"rows":[[name,str(int(row.residual_positions)),pct(row.residual_gross_fraction)] for name,row in endpoint.iterrows()]})
    add("Conclusion and next steps",["Risk scaling lowers volatility and drawdowns in both windows","EWMA/GARCH offer no clear later-sample advantage over Historical","Absolute returns stay weak; evidence is conditional on zero-gap valuations","Next: funding, capacity, parameter stability and terminal valuations"],
        "Our central conclusion survives the stricter execution account: volatility scaling reduces momentum risk and improves risk-adjusted performance. It does not guarantee higher absolute returns. EWMA is strongest historically, but neither extension clearly improves on Historical scaling in the later sample. These are conditional research results, not a verified live trading record or a statistical superiority claim. Next steps are parameter stability, funding and borrow costs, execution capacity and unresolved terminal valuations. Every displayed figure is generated from repository evidence. Thank you.",40)
    appendix=[]
    def backup(title,body,notes,seconds=0,**extras):
        appendix.append(dict(title=title,body=body,notes=notes,seconds=seconds,source=source,speaker="Q&A only",**extras))
    backup("Formation and return construction",[
        "NYSE/AMEX/NASDAQ common stocks; formation-date classifications",
        "Rank t−12…t−2; skip t−1; NYSE decile cutoffs; t−1 market-cap weights",
        "Require t−13 and formation period-end price: TR/BA; PE or same-date NS; reject LA/stale substitutes",
        "Monthly WML = monthly P10 − P1; daily legs drift within monthly membership"],
        "Use CRSP simple total returns including distributions, not raw price ratios or log portfolio returns. Daily WML is a difference of two leg returns and must not be compounded into monthly WML. Rank endpoints and the documented intermediate missing-price allowance are implemented separately. The CIZ-to-legacy adapter and 2025 classification adapter remain explicit project approximations. A >200-session unpriced interval audit excludes from session 201; restored quote date can restore eligibility. It adds no monthly exclusions in this sample. See Notebook 03 section 1 and CIZ_FLAGS.md for the field-specific rules.")
    backup("Valuation policy and delisting reconciliation",[
        "Missing ordinary/special components: zero incremental return in the primary scenario",
        "CIZ A/P terminal components already included: never add twice",
        "G/M excluded/unavailable components: combine known return once; partial V stays unresolved in strict diagnostics",
        "Research monthly account attributes known payoffs to the event month"],
        "When applicable, combine a pre-event stock return and a known DelRet as (1+r)*(1+DelRet)-1. Missing returns, NT, and absent quotes do not establish a delisting or a total loss. Unknown incremental returns are zero assumptions, not zero recovery prices. Strict diagnostics preserve unknown or partial values rather than dropping the holding and renormalizing survivors. A numeric later quote alone is not proof of a terminal payoff. The original monthly convention is a research attribution, not evidence that cash was available then. Basis: DM data notes section 2 item 6 and CRSP DE/PC/RM/RD flags; zero imputation is a project choice.")
    backup("Availability, orders and final-date liquidation",[
        "Prior month-end NAV fixes share-equivalent targets; no same-close decision/fill",
        "Active status + positive TR close is a fill proxy; H/S, BA-only and unknown evidence block fills",
        "DAY attempts expire; resubmit frozen target; next monthly decision supersedes",
        "Payoff booking ≥ recorded economic/source dates; liquidate only at actual 2025 endpoint"],
        "Ordinary observations are assumed known at end of day; the archive does not prove historical publication timestamps. Effective-dated H/S status overrides apparent price evidence. BA is allowed as an observed formation valuation, but is not a confirmed closing trade for execution. Old holdings earn the attempted fill-day return. Fees apply only to confirmed trades; unfilled attempts pay no trading fee. Known delayed terminal proceeds attach only to the position owned for that event, never a later listing under the same identifier. Final liquidation does not look backward for the last convenient quote. Untradeable positions remain signed stock/claim values, not cash. Daily own-account returns feed each independent risk model; no KF substitution.")
    for key,title in [("historical","Next-close results: Aug 1929–Dec 2011"),("extension","Next-close results: Jan 2012–Dec 2025")]:
        backup(title,["10bp per dollar actually traded; financing 0; same dates for all models","Final-date liquidation ON at actual Dec 2025 endpoint only","Annual mean is arithmetic; Sharpe uses rf=0; drawdown from compounded NAV"],
            "These are the new execution sensitivity results with each model's own executable daily-WML risk inputs. The historical window contains 989 months and extension 168 months. Historical-window values are unchanged by a liquidation requested only at the final 2025 endpoint. Window wealth is rebased; the stock account and its costs are simulated continuously before slicing. Complete CSVs include CAGR, worst month, skewness, kurtosis, terminal wealth and order/missing-value diagnostics. Differences versus monthly accounting combine timing, risk inputs and settlement; do not identify them as the isolated cost of one-day delay.",table=execution_table(key))
    backup("Endpoint audit and source coverage",[
        f"1927–2025 exit supplement: {assumptions['added_exit_component_rows']:,} distinct components added",
        f"{assumptions['exact_overlap_component_rows']:,} exact overlaps verified; selected-month observations frozen",
        f"{terminal_audit['claims']} terminal claims rechecked at WRDS; {terminal_audit['currently_numeric_delret']} numeric DelRet values available",
        "Historical: 813 residual positions; gross book value / NAV 1.02%; includes one BA-only position"],
        "The 99 annual response files contain 15,353,342 rows including overlapping request periods; that is not a count of new observations. The 4,212,027 distinct additions are reconciled against frozen primary inputs. A separate current-provider audit on 30 November 2026 confirms no numeric DelRet for the 812 unresolved terminal keys. Some are marked valued/closed but still lack the usable return link: this does not prove every underlying recovery value is unknown. The one active endpoint position has only a BA quote, not a qualifying TR closing trade. Treat all residuals as unresolved valuation/execution exposure, not confirmed future cash receivables.")
    backup("Monthly-account transaction-cost sensitivity",[
        "Jan 2012–Dec 2025; original monthly funded account only",
        "Full absolute traded dollars include entries, exits, drift and rescaling",
        "Not identical to paper Appendix B half-turnover; not the daily execution account"],
        "The original paper Appendix B turnover convention and this account's absolute dollar turnover are not silently equated. The stock-level implementation charges each purchase and sale from NAV. The old factor-weight turnover proxy omits stock replacement and drift and cannot estimate total trading cost. Fifty-basis-point values here have only been run under original monthly accounting; the new daily execution scenarios are 0 and 10bp.",table={"headers":["Monthly net SR","0bp","10bp","50bp"],"rows":rows})
    backup("Better forecasts need not improve portfolio returns",["Subsequent monthly realized risk versus prior-month forecasts",f"GARCH vs Historical squared-loss HAC test: p = {float(test['Two-sided p-value']):.3f}","Forecast horizon is 21 sessions; realized calendar months vary in length"],
        "We also evaluate the forecasts themselves, using subsequent realized monthly volatility. The table reports forecast error in decimal monthly-volatility units. We test the difference in squared errors with three-lag HAC standard errors; the reported p-value describes forecast loss, not a test of portfolio Sharpe superiority. Even a reduction in prediction error need not improve net investment performance. Position sizing, the interaction with returns, and trading costs also matter. We therefore report forecast accuracy and economic outcomes separately.",45,table={"headers":["Forecast","MAE","RMSE"],"rows":[[MODEL_LABELS[k],f"{r.MAE:.4f}",f"{r.RMSE:.4f}"] for k,r in acc.iterrows()]})
    backup("Metrics and interpretation",[
        "Annual mean = 12 × monthly mean; vol = sqrt(12) × sample monthly SD",
        "Sharpe = annual mean / annual vol with rf=0; CAGR = compounded growth annualized",
        "Drawdown = NAV / running peak − 1, including initial NAV; negative values denote losses",
        "Complete 0/10bp execution and 0/10/50bp monthly CSVs accompany the deck"],
        "An ex-ante 12% target is not a guarantee of realized volatility. WML factor weight one is +1 winner and −1 loser, gross exposure two. Returns, fee assumptions, calendar windows and metric definitions must match before comparing models. A forecast-error test is not evidence of portfolio Sharpe superiority; no statistical superiority is claimed. Data vintage, daily formation convention, stricter endpoint-price policy and missing-return assumptions explain why rebuilt WML is not an exact KF or paper replica. Rebuild with python run_all.py; report/deck_data.json fingerprints inputs. References: Notebook 03 section 1.7, WML_PIPELINE.md, CIZ_FLAGS.md, the paper equations 5–6 and Table 3, DM data notes, and CRSP flag dictionaries.")
    for i,item in enumerate(appendix):item.update(number="A"+str(i+1),appendix=True,seconds=0)
    for i,s in enumerate(slides):s.update(number=i+1,speaker=('Yihang Guo' if i<4 else 'David Poussard' if i<7 else 'Rong Ji'))
    # Count spoken text only; sources, timings and stage cues are not spoken.
    words=sum(len(re.findall(r"[A-Za-z0-9]+",s['notes'])) for s in slides)
    timing={'spoken_words':words,'planned_seconds':sum(s['seconds'] for s in slides),'hard_limit_seconds':c['presentation']['hard_limit_seconds'],'estimated_seconds_at_110_wpm_plus_20s':round(words/110*60+20)}
    assert len(slides)==10 and timing['planned_seconds']<480 and timing['estimated_seconds_at_110_wpm_plus_20s']<480
    inputs=[study/'metrics.csv',study/'model_forecasts.csv',root/'configs/config.yaml',execution_dir/'metrics.csv',execution_dir/'endpoints.csv',execution_dir/'assumptions.json',execution_dir/'run.json',audit_path]
    payload={'title':'Momentum Risk Management','cover':{'paper_title':'Momentum Has Its Moments','paper_authors':'Pedro Barroso and Pedro Santa-Clara','paper_citation':'Journal of Financial Economics, 116(1), 111–120 (2015)','project_subtitle':'Replication and extensions in momentum risk management','institution':'Columbia University','school':'Columbia Engineering','course':'IEOR E4576 Final Project'},'design':{'columbia_blue':'#B9D9EB','primary_blue':'#1D4F91','ink':'#102E4A','title_font':'Georgia','body_font':'Arial','brand_reference':'https://visualidentity.columbia.edu/content/color'},'team':c['team'],'slides':slides,'appendix':appendix,'timing':timing,'evidence':evidence,'references':{'paper':'https://doi.org/10.1016/j.jfineco.2014.11.010','KF_monthly':'https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/det_10_port_form_pr_12_2.html','KF_daily':'https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/det_10_port_form_pr_12_2_daily.html','DM':'https://www.kentdaniel.net/data/momentum/mom_data.pdf','CRSP_DE':'https://www.crsp.org/wp-content/uploads/appendix/FlagType_DE.html','CRSP_PC':'https://www.crsp.org/wp-content/uploads/appendix/FlagType_PC.html','CRSP_RM':'https://www.crsp.org/wp-content/uploads/appendix/FlagType_RM.html'},'input_sha256':{str(p.relative_to(root)):file_sha256(p) for p in inputs},'checkpoint':c['presentation']['checkpoint_assessment_status'],'code_sha256':{str(p.relative_to(root)):file_sha256(p) for p in [Path(__file__),Path(__file__).with_name('presentation_template.html'),Path(__file__).with_name('export_presentation.mjs')]}}
    text=json.dumps(payload,indent=2,ensure_ascii=False,allow_nan=False)
    (out/'evidence.json').write_text(text+'\n')
    report=root/'report';report.mkdir(exist_ok=True)
    (report/'deck_data.json').write_text(text+'\n')
    notes=['# Presentation script — main slides only','',f"Planned: {timing['planned_seconds']//60}:{timing['planned_seconds']%60:02d}. Hard stop: 8:00. Spoken words: {words}. Conservative estimate at 110 wpm + 20 seconds: {timing['estimated_seconds_at_110_wpm_plus_20s']} seconds.",'','Suggested speaker allocation is editable. Rehearse with transitions; stop at 7:30 if ahead, never add the appendix to the main talk.','']
    cumulative=0
    for s in slides:
        end=cumulative+s['seconds'];notes += [f"## {s['number']}. {s['title']}",f"{s['speaker']} · {cumulative//60}:{cumulative%60:02d}–{end//60}:{end%60:02d}",'',s['notes'],'',f"Source: {s['source']}",''];cumulative=end
    notes += ['# Appendix — Q&A only; not in the timed talk','']
    for item in appendix:
        notes += [f"## {item['number']}. {item['title']}",'',*['- '+x for x in item['body']],'',item['notes'],'']
        if item.get('table'):
            table=item['table'];notes+=[' | '.join(table['headers']),*[' | '.join(row) for row in table['rows']],'']
        notes += [f"Source: {item['source']}",'']
    notes += ['## Official and research references','',*[f'- {name}: {url}' for name,url in payload['references'].items()],'','Zero-component imputation, next-close execution proxy and monthly late-payoff attribution are project conventions, not certified official rules.']
    (report/'speaker_notes.md').write_text('\n'.join(notes)+'\n')
    write_html(payload,report/'presentation.html')
    print('Presentation rebuilt:',timing)
    return payload


def write_html(payload,path):
    data=json.dumps(payload,ensure_ascii=False).replace('</','<'+chr(92)+'/')
    template=Path(__file__).with_name('presentation_template.html').read_text()
    path.write_text(template.replace('__DECK_DATA__',data))


def main():
    build_presentation()

if __name__=='__main__':main()
