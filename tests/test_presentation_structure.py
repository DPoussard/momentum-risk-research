"""Professor hierarchy and presentation consistency checks."""
from pathlib import Path
import ast
import importlib
import re

ROOT=Path(__file__).resolve().parents[1]


def test_research_entrypoints_are_thin_and_modules_have_no_execution_on_import():
    for path in (ROOT/"scripts").glob("*.py"):
        if path.stem[:2].isdigit() and 5<=int(path.stem[:2])<=19:
            assert len(path.read_text().splitlines())<=6
            module=importlib.import_module("momentum_risk_project.research."+path.stem[3:])
            assert callable(module.main)


def test_research_paths_no_longer_write_to_top_level_outputs():
    for p in (ROOT/"src/momentum_risk_project/research").glob("*.py"):
        tree=ast.parse(p.read_text())
        for n in ast.walk(tree):
            if isinstance(n,ast.Constant) and isinstance(n.value,str):
                assert n.value!="outputs"
                assert not n.value.startswith("outputs/")


def test_speech_is_ten_slides_and_fits_conservative_eight_minute_budget():
    path=ROOT/"src/momentum_risk_project/presentation_report.py"
    tree=ast.parse(path.read_text());notes=[];seconds=[]
    for node in ast.walk(tree):
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id=="add":
            notes.append(ast.literal_eval(node.args[2]));seconds.append(ast.literal_eval(node.args[3]))
    assert len(notes)==10
    words=sum(len(re.findall(r"[A-Za-z0-9]+",s)) for s in notes)
    assert 650<words<810
    assert sum(seconds)==450
    assert words/110*60+20<480


def test_generated_deck_execution_evidence_matches_results():
    """A stale or wrongly selected scenario must not become a presentation claim."""
    import json
    import hashlib
    import pandas as pd
    import pytest
    deck_path=ROOT/"report/deck_data.json"
    if not deck_path.exists() or not (ROOT/"results/extension/execution/metrics.csv").exists():
        pytest.skip("requires generated local aggregate results")
    deck=json.loads(deck_path.read_text())
    assert len(deck["slides"])==10 and len(deck["appendix"])==9
    assert deck["timing"]["planned_seconds"]==450
    metrics=pd.read_csv(ROOT/"results/extension/execution/metrics.csv")
    for key,window in [("historical","paper_available_common"),("extension","extension_disjoint")]:
        rows=metrics.loc[metrics.window.eq(window)&metrics.cost_bps.eq(10)&metrics.protocol.eq("next_close_liquidate")]
        for actual in deck["evidence"]["execution"][key]:
            expected=rows.loc[rows.strategy.eq(actual["strategy"])].iloc[0]
            assert actual["months"]==expected.months
            for metric in ["Annualized Mean Return","Annualized Volatility","Sharpe (rf=0)","Maximum Drawdown","CAGR","Worst month"]:
                assert actual[metric]==pytest.approx(expected[metric],abs=1e-12)
    for file,digest in deck["input_sha256"].items():
        assert hashlib.sha256((ROOT/file).read_bytes()).hexdigest()==digest
    # Displayed precision and protocol labels must agree with the selected evidence.
    for key,slide in zip(["historical","extension"],deck["appendix"][3:5]):
        assert "liquidation ON" in " ".join(slide["body"])
        for display,evidence in zip(slide["table"]["rows"],deck["evidence"]["execution"][key]):
            assert display[3]==f'{evidence["Sharpe (rf=0)"]:.3f}'
    assert deck["appendix"][2]["seconds"]==0


def test_generated_html_script_parses_when_node_is_available():
    import shutil
    import subprocess
    import pytest
    node=shutil.which("node")
    if node is None:
        pytest.skip("Node is optional for the HTML/PPT companion")
    source=(ROOT/"src/momentum_risk_project/presentation_template.html").read_text()
    script=source.split("<script>",1)[1].split("</script>",1)[0].replace("__DECK_DATA__","{}")
    subprocess.run([node,"--check"],input=script,text=True,capture_output=True,check=True)
