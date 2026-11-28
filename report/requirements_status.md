# Final-project requirements audit

- Logic: core models/accounts in src; research scripts 05–19 migrated to src/momentum_risk_project/research with thin wrappers.
- Configuration: scientific periods, risk, valuation and costs in configs/config.yaml; optional research parameters live under research.modules.
- Outputs: current replication/extension under results; former outputs snapshots preserved privately in data/interim/pre_professor_guidelines_20261128/legacy_outputs.
- Team: David Poussard dp3372; Yihang Guo yg3083; Rong Ji rj2754, from Group10_Proposal.pdf.
- Presentation: 10 main slides, planned 450 seconds, 480-second hard limit; numerical source manifest required.
- Checkpoint 1: user confirmed assessment 100 for the prior submitted repository. No separate corrective items were supplied; no additional professor feedback is invented.
- Historical comparison: 1929-08–2011-12 for all model comparisons; extension 2012-01–2025-12. Paper Table 3's original 1927-03 start remains explicitly labelled, and cross-period levels are not treated as exact replication.

## Completed verification

- Full source rebuild succeeded; cached one-command rebuild measured 7.43 seconds on this machine (not a hardware-independent guarantee).
- 148 tests pass; Notebook 01–07 execute successfully.
- Six core numerical study tables unchanged to 1e-12 after the architecture move.
- All 135 frontend scenarios reconciled; 288 original raw-file fingerprints unchanged.
- Main presentation: 10 slides, 759 conservatively tokenized spoken words, 450-second planned budget; 434-second estimate at 110 words/minute plus 20 seconds. Delivery still requires rehearsal.
- HTML: all 10 pages visually reviewed and content bounds checked; notes and timer controls tested.
- PPTX: 10 slides, 10 speaker-note pages, two native editable charts and native tables. Package integrity, geometry and first-party re-import validation passed; no claim of having opened the file in Microsoft PowerPoint.
