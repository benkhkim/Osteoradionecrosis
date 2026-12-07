[README.md](https://github.com/user-attachments/files/35954334/README.md)

Radiobiologically structured time-to-event NTCP for mandibular osteoradionecrosis
Kim KH, Lee S; Radiological Physics and Technology 

## Data
Download `TTE_ORN_data_Figshare.csv` from Figshare (doi:10.6084/m9.figshare.26240435; CC BY 4.0)
and place it in this folder. No other data are required.

## Setup
    pip install -r requirements.txt

## Map to the manuscript
| Manuscript item | Script | Run |
|---|---|---|
| Core models (RS-CV, RS-gEUD), data loading, metrics | `orn_structured_models.py` | imported by all scripts |
| Main analysis: 10 repeated hold-out splits, Models A-D, Table 3, Supplementary Table S8 | `run_E7_robustness_splits.py` | `SPLIT=0 python run_E7_robustness_splits.py` ... `SPLIT=9`, then `COMBINE=1 python run_E7_robustness_splits.py` |
| Revision analyses: minimum sample size (Section 2.4, Supplementary Table S10), corrected resampled t-tests (Section 2.5, Table 3, Supplementary Table S11) | `run_R1_revision_analyses.py` | `python run_R1_revision_analyses.py` (after the main analysis) |
| Revision sensitivity analysis: non-overlapping test folds (Section 2.5, Supplementary Table S12) | `run_R1_disjoint_folds.py` | `FOLD=0 python run_R1_disjoint_folds.py` ... `FOLD=4`, then `COMBINE=1 python run_R1_disjoint_folds.py` |
| Second revision: dose perturbation of 78 random patients (Section 3.6, Supplementary Table S13) | `run_R2_dose_perturbation.py` | `SCEN=up10 REP=0 python run_R2_dose_perturbation.py` for SCEN in up10, down10, up20, down20, rand20 and REP 0-4 (after `run_R1_disjoint_folds.py`), then `COMBINE=1 python run_R2_dose_perturbation.py` |
| Second revision: random and worst-case exclusion of 78 test patients (Supplementary Table S14) | `run_R2_tipping_point.py` | `python run_R2_tipping_point.py` (after `run_R1_disjoint_folds.py`) |
| Second revision: small-sample risk and dose-metric spread (Supplementary Table S15) | `run_R2_stability_summary.py` | `python run_R2_stability_summary.py` (after the main analysis) |
| Fig. 3 | `make_fig3.py` | `python make_fig3.py` |
| Final model, Table 4, Fig. 2 | `make_dataset_figures.py` | `NBOOT=200 python make_dataset_figures.py` |
| Decision-curve analysis, post hoc (Supplementary Table S7, Fig. S4) | `run_S5_dca_repeated.py` | `python run_S5_dca_repeated.py`, then `COMBINE=1 python run_S5_dca_repeated.py` |
| Supplementary Figs. S1 and S4 (redrawn from stored results) | `make_suppfigs.py` | `python make_suppfigs.py` |
| Bootstrap of the learned critical volume v (Results 3.5: 25–35%) | `bootstrap_v_selection.py` | `python bootstrap_v_selection.py` |
| DVH consistency check and additional cohort table (Supplementary Section 6, Tables S8-S9) | `dvh_consistency_and_cohort.py` | `python dvh_consistency_and_cohort.py` |
| Study flow chart (Fig. 1) | `make_flowchart.py` | `python make_flowchart.py` |
| Exploratory analyses (Supplementary Sections 1-4) | `orn_structured_models.py --csv TTE_ORN_data_Figshare.csv`, `run_experiments.py` (prior sensitivity), `run_E4_fair_selection.py`, `run_E5_geudcox_calibration_dca.py` (structure ablation; `PEN_MODE=tuned`), `run_E6_partial_volume_dose.py`, `explore_variants.py` | see each file |
| Pipeline test without real data | `make_mock_orn_data.py` | `python make_mock_orn_data.py --out mock_orn.csv` |

Script names containing E1-E7 refer to the internal order in which analyses were run; the
exploratory analyses (E1-E6) were run before the repeated hold-out design (E7) was fixed.
Some internal labels in the exploratory scripts keep their original working names (for example
"Physics-only LKB" for the dose-only gEUD mixture-cure model); they do not affect the results.
Long runs are resumable: per-split results are written to `results/` and combined afterwards.
Figures are written to `figures/`. Random seeds are fixed in the scripts (splits: 101-110).
