"""Central configured paths and settings for optional research modules."""
from momentum_risk_project.config import load_config, configured_path
from momentum_risk_project.paths import project_root


def load_research_settings(name):
    config = load_config()
    return config, config["research"]["modules"][name]


def research_root(root=None):
    root = project_root(root)
    return configured_path(load_config(root=root), "results", root) / "extension" / "research"
