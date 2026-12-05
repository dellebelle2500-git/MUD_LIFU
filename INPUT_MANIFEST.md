# Input manifest

Paths are relative to the repository root. Scripts run from the root (`python scripts/<name>.py`).

## In this repository

| Input | Read by |
|---|---|
| `data/MUD_subject_VAS_final.csv` | `fig3a_craving_vas.py`, `fig3bc_in_scanner_ratings.py`, `fig3d_rating_vs_vas.py` |
| `data/clinical_scales_deident.csv` | `fig3e_ham.py`, `fig3bc_in_scanner_ratings.py` |
| `data/FDCR_cue_craving_trials_long.csv` | `fig3bc_in_scanner_ratings.py`, `fig3d_rating_vs_vas.py`, `sfig4a_block_course.py`, `sfig4b_cue_category.py` |
| `data/self_report_scales.csv`, `data/cognitive_tests.csv` | `sfig4cde_secondary_outcomes.py` |
| `data/normal_subject_feature_matrix_clean.csv`, `data/baseline_subject_feature_matrix_new.csv` | `roi_data.py`, and through it `net44.py`, `fig2a_glass.py` and every network panel (`fig2a_similarity.py`, `fig2b_nac_connections.py`, `fig2c_strength_centrality.py`, `fig2d_nac_structures.py`, `fig4d_dmn_coupling.py`, `sfig2_ward.py`, `sfig3_panels.py`, `sfig5b_nac_networks.py`) |
| `data/post_7d_subject_feature_matrix_new.csv`, `data/post_3M_subject_feature_matrix_new.csv` | `fig4d_dmn_coupling.py`, `sfig5b_nac_networks.py` |
| `helpers/fig_style.py` | every panel script |
| `assembly/layout_main.json`, `assembly/layout_supp.json` | `assembly/assemble_figures.py` |

## Not in this repository

| Input | Read by |
|---|---|
| `nas/temp_new_RRC_with_caudate/cmr/ROIs/rois/atlas.nii`, `atlas.txt`, `CerebrA_mask_NAc_L.nii`, `CerebrA_mask_NAc_R.nii` (ROI atlas of the connectivity analysis) | `fig2a_glass.py` (ROI coordinates), so also `fig2b_nac_connections.py`, `sfig2_ward.py`, `sfig5b_nac_networks.py` |
| `nas/rsFC/networks.nii`, `nas/rsFC/individualrs/` (CONN network masks and individual NAc seed maps) | `fig4d_dmn_coupling.py`, `fig4e_dmn_change_map.py`, `sfig5cd_sfig6bc_voxel_p005.py` |
| `nas/rsFC/spm_2nd_level_251215/`, `nas/FDCR/fifteen_subjects/`, `nas/FDCR/contrast_maps/` (second-level SPM models and first-level cue-reactivity contrasts) | `sfig5cd_sfig6bc_voxel_p005.py` |
| `maps/rsfc_*_signed_fwe*.nii.gz`, `maps/fdcr_*_fwe.nii.gz` (thresholded group maps) | `maps_fig2e_fig4a_fig5a.py`, `fig4e_dmn_change_map.py`, `fig5bc_mtg.py`, `sfig5a_sfig6a_session_maps.py`, `sfig6d_roi_cue_reactivity.py` |
| `maps/cluster_means_long.csv`, `maps/cluster_hc15_ref.json` (NAc coupling within the Fig. 4a clusters) | `fig4bc_cluster_trajectories.py` |
| `maps/fdcr_pMTG_union_cluster_means.csv` (cue reactivity within the MTG clusters) | `fig5bc_mtg.py`, `sfig6d_roi_cue_reactivity.py` |
| `maps/fdcr_roi_stats_param.csv` (cue reactivity in the 44 ROIs) | `sfig6d_roi_cue_reactivity.py` |
| `maps/conn_subject_mapping.csv`, `maps/HC15_mean.nii.gz` | `sfig5cd_sfig6bc_voxel_p005.py` |
| `data/scan_intervals.csv` (days from sonication to the day-7 and month-3 scans) | `fig3f_follow_up.py`, `fig4bc_cluster_trajectories.py` |
| `data/fig1c/Fig1c_ACPC_inputs.xlsx`, `data/fig1c/atlas_inputs.npz` (target centres; Harvard-Oxford and CIT168 atlas volumes) | `fig1c_targets.py`, `fig1c_check_inputs.py` |
| `assets/planning_whole_user.png` (treatment-planning screen capture) | `fig1d_planning.py` |
| `assets/mni_glass_mesh.npz`, `assets/mni_infratentorial_mesh.npz` (brain surface meshes) | `fig2b_nac_connections.py` |
| `icons_in/ic_mri_realistic.png`, `icons_in/ic_lifu_head.png` | `fig1b_timeline.py` |
