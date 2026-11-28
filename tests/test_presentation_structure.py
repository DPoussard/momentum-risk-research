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
