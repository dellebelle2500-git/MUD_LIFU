#!/usr/bin/env python3
"""Run every figure-panel script whose inputs are present, then the Fig. 2 crops and, when every panel exists, the figure assembly.

    python build_all.py            # panels into figs/
    python build_all.py --assemble # also out/main/Fig1-5.pdf and out/supp/SuppFig1-6.pdf when all panels exist

With the files in this repository alone, the scripts marked 'public' below run. The others also need imaging data (CONN and SPM
outputs, derived maps) or other inputs that are not distributed here (see README.md)."""
from pathlib import Path
import glob, json, subprocess, sys

ROOT = Path(__file__).resolve().parent
ATLAS = ['nas/temp_new_RRC_with_caudate/cmr/ROIs/rois/atlas.nii', 'nas/temp_new_RRC_with_caudate/cmr/ROIs/rois/atlas.txt',
         'nas/temp_new_RRC_with_caudate/cmr/ROIs/CerebrA_mask_NAc_L.nii', 'nas/temp_new_RRC_with_caudate/cmr/ROIs/CerebrA_mask_NAc_R.nii']
TRIALS = ['data/FDCR_cue_craving_trials_long.csv']
# (script, arguments, required inputs relative to the repository root; glob patterns allowed)
STEPS = [
    ('fig1b_timeline', [], ['icons_in/ic_mri_realistic.png', 'icons_in/ic_lifu_head.png']),
    ('fig1c_targets', [], ['data/fig1c/Fig1c_ACPC_inputs.xlsx', 'data/fig1c/atlas_inputs.npz']),
    ('fig1d_planning', [], ['assets/planning_whole_user.png']),
    ('fig2a_similarity', [], ATLAS),
    ('fig2b_nac_connections', [], ATLAS + ['assets/mni_glass_mesh.npz', 'assets/mni_infratentorial_mesh.npz']),
    ('fig2c_strength_centrality', [], ATLAS),
    ('fig2d_nac_pairs', [], ['data/normal_subject_feature_matrix_clean.csv', 'data/baseline_subject_feature_matrix_new.csv']),  # public
    ('maps_fig2e_fig4a_fig5a', [], ['maps/rsfc_MUDvsHC_signed_fwe.nii.gz', 'maps/rsfc_*_signed_fwe_cdt001.nii.gz',
                                    'maps/fdcr_pre_vs_d7_signed_fwe.nii.gz', 'maps/fdcr_d7_vs_m3_signed_fwe.nii.gz']),
    ('fig3a_craving_vas', [], ['data/MUD_subject_VAS_final.csv']),                                         # public
    ('fig3bc_in_scanner_ratings', [], TRIALS + ['data/MUD_subject_VAS_final.csv', 'data/clinical_scales_deident.csv']),  # public
    ('fig3d_rating_vs_vas', [], TRIALS + ['data/MUD_subject_VAS_final.csv']),  # public
    ('fig3e_ham', [], ['data/clinical_scales_deident.csv']),                                               # public
    ('fig3f_follow_up', [], ['data/scan_intervals.csv']),
    ('fig4bc_cluster_trajectories', [], ['data/scan_intervals.csv', 'maps/cluster_means_long.csv', 'maps/cluster_hc15_ref.json']),
    ('fig4d_dmn_coupling', [], ATLAS + ['nas/rsFC/networks.nii', 'nas/rsFC/individualrs']),
    ('fig4e_dmn_change_map', ['4e'], ['maps/rsfc_*_signed_fwe_cdt001.nii.gz', 'nas/rsFC/networks.nii', 'nas/rsFC/individualrs']),
    ('fig5bc_mtg', [], ['maps/fdcr_pre_vs_d7_signed_fwe.nii.gz', 'maps/fdcr_d7_vs_m3_signed_fwe.nii.gz', 'maps/fdcr_pMTG_union_cluster_means.csv']),
    ('sfig1_task', [], []),                                                                                 # public
    ('sfig2_ward', [], ATLAS),
    ('sfig3bc_networks', [], ATLAS),
    ('sfig3e_roi_pairs', [], ['data/normal_subject_feature_matrix_clean.csv', 'data/baseline_subject_feature_matrix_new.csv']),  # public
    ('sfig4a_block_course', [], TRIALS),  # public
    ('sfig4b_cue_category', [], TRIALS),  # public
    ('sfig4cde_secondary_outcomes', [], ['data/self_report_scales.csv', 'data/cognitive_tests.csv']),                      # public
    ('sfig5a_sfig6a_session_maps', ['s4a', 's4b'], ['maps/rsfc_*_signed_fwe.nii.gz', 'maps/fdcr_*_methgtneu_fwe.nii.gz']),
    ('sfig5b_nac_networks', [], ATLAS),
    ('sfig5cd_sfig6bc_voxel_p005', [], ['nas/rsFC/spm_2nd_level_251215', 'nas/FDCR/fifteen_subjects', 'nas/FDCR/contrast_maps',
                                         'maps/conn_subject_mapping.csv', 'maps/HC15_mean.nii.gz']),
    ('sfig6d_roi_cue_reactivity', [], ['maps/fdcr_*_methgtneu_fwe.nii.gz', 'maps/fdcr_roi_stats_param.csv']),
]


def present(pattern):
    return bool(glob.glob(str(ROOT / pattern)))


def main():
    (ROOT / 'figs').mkdir(exist_ok=True); (ROOT / 'maps').mkdir(exist_ok=True)
    ran, skipped = [], []
    for script, args, needs in STEPS:
        missing = [p for p in needs if not present(p)]
        if missing:
            skipped.append((script, missing)); continue
        print(f'[run] scripts/{script}.py {" ".join(args)}', flush=True)
        subprocess.run([sys.executable, str(ROOT / 'scripts' / f'{script}.py'), *args], cwd=ROOT, check=True)
        ran.append(script)
    subprocess.run([sys.executable, str(ROOT / 'scripts' / 'postprocess_fig2_panels.py'), 'figs', 'figs'], cwd=ROOT, check=True)
    print(f'\nran {len(ran)} of {len(STEPS)} panel scripts')
    for script, missing in skipped:
        print(f'  skipped {script}: missing {", ".join(missing[:3])}{" ..." if len(missing) > 3 else ""}')
    if '--assemble' in sys.argv:
        names = [it['name'] for lay in ('layout_main.json', 'layout_supp.json')
                 for sl in json.load(open(ROOT / 'assembly' / lay))['slides'] for it in sl if 'png' in it]
        absent = [n for n in names if not (ROOT / 'figs' / f'{n}.pdf').exists()]
        if absent:
            print(f'\nassembly not run: {len(absent)} of {len(names)} panels missing, e.g. {", ".join(absent[:4])}')
            return
        for lay, out, stem in [('layout_main.json', 'out/main', 'Fig'), ('layout_supp.json', 'out/supp', 'SuppFig')]:
            subprocess.run([sys.executable, 'assembly/assemble_figures.py', f'assembly/{lay}', 'figs', out, stem], cwd=ROOT, check=True)
        subprocess.run([sys.executable, 'assembly/upsample_low_ppi.py', 'out/main/Fig4.pdf', 'out/supp/SuppFig6.pdf'], cwd=ROOT, check=True)


if __name__ == '__main__':
    main()
