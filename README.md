# MUD LIFU: figure code and de-identified data

Code and de-identified data for the study of bilateral low-intensity focused ultrasound (LIFU) of the nucleus accumbens (NAc) in 15 men with methamphetamine use disorder. The repository covers the five main figures and six supplementary figures of the current manuscript.

The earlier version of this repository (six main figures and four Extended Data figures) is in the git history, at commit `8f75276`.

## Contents

```text
.
├── build_all.py            runs every panel script whose inputs are present
├── requirements.txt
├── data/                   de-identified inputs (see below)
├── results/                group statistics behind Fig. 2d and Supplementary Fig. 3d, e (see Data)
├── helpers/fig_style.py    shared typography, colours and network names
├── scripts/                one script per figure panel or panel group, plus shared modules
└── assembly/               panel crops, figure layouts and the PDF assembly
```

Generated files go to `figs/` (panels), `maps/` (intermediate tables) and `out/` (assembled figures). These folders are not tracked.

## Environment

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python build_all.py
```

Run scripts from the repository root, for example `python scripts/fig3a_craving_vas.py`. Text is set in Arial, or in Liberation Sans (metric-compatible) where Arial is not installed. Font files are not distributed.

With the data in this repository alone, `build_all.py` runs twelve panel scripts: Fig. 2a, 2c, 2d, 3a, 3b, c, 3d and 3e and Supplementary Fig. 1, 3a to 3e and 4a to 4e. Their output matches the submitted panels. `fig3bc_in_scanner_ratings.py` and `sfig4a_block_course.py` also write earlier versions of some panels (for example `Fig3a_vas_v6` and `SFig4b_cue_category_v3`) that the figures no longer use. `fig2c_strength_centrality.py` and `sfig2_ward.py` likewise still write the panels of the earlier Supplementary Fig. 3 (`SFig4a_strength_ec_24_v6`, `SFig_ward_c`). The other scripts also need inputs that are not distributed here (see "Inputs not in this repository"). `build_all.py` lists each skipped script with the inputs it lacks.

## Figure panels

| Panel | Script (`scripts/`) | Output (`figs/`) |
|---|---|---|
| Fig. 1a | drawn by the assembly (boxes and arrows in `assembly/layout_main.json`) | |
| Fig. 1b | `fig1b_timeline.py` | `Fig1b_timeline_v7` |
| Fig. 1c | `fig1c_targets.py` (input check: `fig1c_check_inputs.py`) | `Fig1c_acpc_v3` |
| Fig. 1d | `fig1d_planning.py` | `Fig1d_planning_v1` |
| Fig. 2a | `fig2a_similarity.py`, then `postprocess_fig2_panels.py` | `Fig2a_heatmaps_v7` |
| Fig. 2b | `fig2b_nac_connections.py`, then `postprocess_fig2_panels.py` | `Fig2b_brain3d_v6c` |
| Fig. 2c | `fig2c_strength_centrality.py`, then `postprocess_fig2_panels.py` | `Fig2c_strength_ec_v8` |
| Fig. 2d | `fig2d_nac_structures.py` | `Fig2d_circos_nac_v4` |
| Fig. 2e | `maps_fig2e_fig4a_fig5a.py` | `Fig2e_mud_vs_hc_v5` |
| Fig. 3a | `fig3a_craving_vas.py` | `Fig3a_vas_v9` |
| Fig. 3b, c | `fig3bc_in_scanner_ratings.py` | `Fig3b_rating_distribution_v1`, `Fig3c_cue_rating_v5` |
| Fig. 3d | `fig3d_rating_vs_vas.py` | `Fig3d_rating_vs_vas_v9` |
| Fig. 3e | `fig3e_ham.py` | `Fig3e_ham_v4` |
| Fig. 3f | `fig3f_follow_up.py` | `Fig3f_swimmer_v3` |
| Fig. 4a | `maps_fig2e_fig4a_fig5a.py` | `Fig4a_change_maps_v3` |
| Fig. 4b, c | `fig4bc_cluster_trajectories.py` | `Fig4b_trajectories_v3`, `Fig4c_putamen_by_outcome_v2` |
| Fig. 4d | `fig4d_dmn_coupling.py` | `Fig4d_dmn_roi_v2` |
| Fig. 4e | `fig4e_dmn_change_map.py 4e` | `Fig4e_dmn_map_v2` |
| Fig. 5a | `maps_fig2e_fig4a_fig5a.py` | `Fig5a_change_maps_v14` |
| Fig. 5b, c | `fig5bc_mtg.py` | `Fig5b_mtg_trajectory_v13`, `Fig5c_mtg_by_outcome_v13` |
| Supplementary Fig. 1a, b | `sfig1_task.py` | `SFig2a_session`, `SFig2b_trial` |
| Supplementary Fig. 2a, b | `sfig2_ward.py` | `SFig_ward_a`, `SFig_ward_b` |
| Supplementary Fig. 3a-e | `sfig3_panels.py` | `SFig3a_strength_ec_24_v9`, `SFig3b_strength_networks_v9`, `SFig3c_ec_networks_v9`, `SFig3d_nac_coupling_v2`, `SFig3e_circos_q_v3` |
| Supplementary Fig. 4a | `sfig4a_block_course.py` | `SFig4a_block_course_v3` |
| Supplementary Fig. 4b | `sfig4b_cue_category.py` | `SFig4b_cue_category_v5` |
| Supplementary Fig. 4c-e | `sfig4cde_secondary_outcomes.py` | `SFig4cde_secondary_clinical_v3` |
| Supplementary Fig. 5a | `sfig5a_sfig6a_session_maps.py s4a` | `SFig4a_seed_maps_v5` |
| Supplementary Fig. 5b | `sfig5b_nac_networks.py` | `SFig7a_nac_networks` |
| Supplementary Fig. 5c, d | `sfig5cd_sfig6bc_voxel_p005.py` | `SFig_rsfc_cdt005_a_v3`, `SFig_rsfc_cdt005_b_v2` |
| Supplementary Fig. 6a | `sfig5a_sfig6a_session_maps.py s4b` | `SFig4b_cue_maps_v5` |
| Supplementary Fig. 6b, c | `sfig5cd_sfig6bc_voxel_p005.py` | `SFig_fdcr_cdt005_a_v3`, `SFig_fdcr_cdt005_b_v3` |
| Supplementary Fig. 6d | `sfig6d_roi_cue_reactivity.py` | `Fig5b_roi_heatmap` |

Output names keep the version labels under which the panels were drawn. The layout files in `assembly/` refer to them by these names.

Shared modules in `scripts/`: `roi_data.py` (connectivity tables, ROI names and networks, read from `data/` alone), `net44.py` (44-ROI connectivity matrices and the 24 merged structures), `fig2a_glass.py` (ROI coordinates from the atlas, glass-brain drawing), `map_outline.py` (cluster outlines on map panels), `rft.py`, `thresh_maps.py` and `clusters.py` (random-field cluster statistics from SPM.mat files and atlas labels), and `_paths.py` (repository root).

Several scripts also write tables to `maps/`. Examples are `maps/strength_ec_24.csv` (Fig. 2c), `maps/sfig4b_category_tests.csv` (Supplementary Fig. 4b) and `maps/suppl_cdt005_clusters_v2.csv` (clusters at voxel p < 0.005, Supplementary Table 5).

## Assembled figures

`assembly/assemble_figures.py` places each panel PDF at its print position and size from `assembly/layout_main.json` or `assembly/layout_supp.json`, and draws the panel letters and the Fig. 1a flow chart as vector text and lines. `assembly/upsample_low_ppi.py` resamples the embedded brain-map images in Fig. 4 and Supplementary Fig. 6 that fall below 300 pixels per inch at print size. `python build_all.py --assemble` runs both steps when every panel is present.

## Data

| File | Content |
|---|---|
| `data/MUD_subject_VAS_final.csv` | Craving visual analogue scale (0-10) per patient. Columns: before and after cue exposure at baseline (`baseline pre-cue`, `baseline post-cue`), day 7 (`post-7d ...`) and month 3 (`post-3M ...`); on the sonication day, before registration (`pre-registration`, Pre in Fig. 3a), after registration without ultrasound (`post-registration`, the 0th rating) and after each sonication block (`intra-op 1st shot` to `intra-op 6th shot`); month 6 (`post-6M pre-cue`). Empty cells mean that no further block was given. |
| `data/clinical_scales_deident.csv` | HAM-D and HAM-A at baseline, day 7 (`7d`), day 30 (`30d`), month 3 (`90d`) and month 6 (`180d`). |
| `data/FDCR_cue_craving_trials_long.csv` | In-scanner craving ratings of the cue-reactivity task, one row per trial, at baseline, day 7 (`7d`) and month 3 (`3m`). Each session has 80 trials in ten blocks of eight images, alternating neutral and methamphetamine blocks. `subject` is the number of the fMRI analysis ID (2 is `sub_02`); `sequence` is the image order used (one of four); `response` is the rating (1-4), empty with `missing` = 1 when no rating was given; `rt_ms` is the response time; onsets are in seconds from the start of the run; `image_category_en` is the image category (ten categories; Supplementary Fig. 4b shows eight, with pipe and tourniquet merged into syringe/paraphernalia by `sfig4b_cue_category.py`). |
| `data/self_report_scales.csv` | Self-report scales at the five visits (`baseline`, `day7`, `day30`, `month3`, `month6`; `nominal_day` 0 to 180): DAST-20, BIS-11, BDI-II, PHQ-9, BAI, STAI state and trait forms, K-AARS symptom total and the PSQI items of Supplementary Table 1a. Totals are as entered in the case report forms; a few were prorated there for missing items, so some are not whole numbers. Empty cells are questionnaires not completed. |
| `data/cognitive_tests.csv` | The 26 cognitive measures of Supplementary Table 1b at baseline and month 6: WAIS-IV index scores, AVLT memory index, Rey CFT, fingertip number writing (FENT), omissions and commissions in the Comprehensive Attention Test (CAT), Stroop and the WCST errors index. |
| `data/normal_subject_feature_matrix_clean.csv` | ROI-to-ROI resting-state connectivity (Fisher z, CONN) for the 15 healthy controls, one row per participant and one column per ROI pair. |
| `data/baseline_subject_feature_matrix_new.csv`, `data/post_7d_subject_feature_matrix_new.csv`, `data/post_3M_subject_feature_matrix_new.csv` | The same measures for the 15 patients at baseline, day 7 and month 3. |
| `results/ROI_pairs_946_patients_vs_controls.csv` | All 946 pairs of the 44 ROIs: region names and labels, network of each region, mean and SD of connectivity (Fisher z) in patients at baseline and in controls, Hedges' g (patients minus controls), Mann-Whitney U test p, Benjamini-Hochberg q across the 946 pairs, and whether the pair differed at q < 0.05 (134 pairs, drawn in Supplementary Fig. 3e). |
| `results/NAc_coupling_23_structures.csv` | NAc coupling with each of the other 23 structures, left and right ROIs merged (the values of Supplementary Table 2 and Supplementary Fig. 3d): structure, label and network, mean and SD (Fisher z) in controls and in patients at baseline, Benjamini-Hochberg q of the one-sample t-test against zero in each group, Hedges' g (patients minus controls), Mann-Whitney U test p, Benjamini-Hochberg q across the 23 structures, and whether the structure differed at q < 0.05 (ten structures, joined to the NAc in Fig. 2d). Written by `scripts/sfig3_panels.py`. |

The files cover the 15 treated patients only. Patients are identified by fMRI analysis IDs (`sub_02` to `sub_17`) and controls by CONN subject numbers. No file contains names, dates of birth or visit dates.

`MUD_subject_VAS_final.csv` replaces the earlier `subject_VAS_final.csv`. It adds the column `intra-op 6th shot`, the ratings of the two patients who received a sixth sonication block (sub_14, 2; sub_17, 1). The column had been lost when the earlier file was edited. All other values are unchanged. `scripts/prep_mud_vas.py` documents the change and rebuilds the file from the earlier one in the git history.

## Inputs not in this repository

These inputs are needed by the scripts that `build_all.py` skips. Raw imaging data from the patients are available from the corresponding author on reasonable request (see the Data availability statement of the article).

- `nas/rsFC/`: CONN outputs (individual seed maps, second-level SPM models, network masks) and `nas/FDCR/`: first-level cue-reactivity contrast maps and second-level SPM models.
- `nas/temp_new_RRC_with_caudate/cmr/ROIs/`: the ROI atlas of the connectivity analysis (CONN default atlas and CerebrA NAc masks).
- `maps/`: thresholded statistical maps and cluster means derived from the imaging outputs.
- `data/fig1c/`: measured target centres per patient and side in each patient's anterior commissure frame, with the Harvard-Oxford and CIT168 atlas volumes (Fig. 1c).
- `data/scan_intervals.csv`: days from sonication to the day-7 and month-3 scans (Fig. 3f, 4b, c).
- `assets/` (treatment-planning screen capture, brain surface meshes) and `icons_in/` (Fig. 1b icons).

`INPUT_MANIFEST.md` lists every input with the scripts that read it.
