"""Thin compatibility entrypoint; settings live in configs/config.yaml."""
from momentum_risk_project.research.generate_garch_forecasts import main

if __name__ == "__main__":
    main()
