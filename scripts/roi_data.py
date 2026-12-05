"""ROI-to-ROI connectivity of the 15 controls and of the 15 patients at baseline (Fisher z, one column per ROI pair), with the
ROI names and the network of each ROI. Reads only the CSV files in data/, so every script that needs no ROI coordinates runs
from this repository alone. Imported by net44.py and by fig2a_glass.py (which adds the coordinates from the ROI atlas).
Exports: P (data folder), dn / dp (controls / patients), common (ROI-pair columns present in both), rois, CMAP_KW, getcat."""
import pandas as pd
from _paths import ROOT
P=f'{ROOT}/data'
dn=pd.read_csv(f'{P}/normal_subject_feature_matrix_clean.csv',index_col=0); dp=pd.read_csv(f'{P}/baseline_subject_feature_matrix_new.csv',index_col=0)
for df in (dn,dp): df.columns=df.columns.str.replace('CerebrA_NAc','CerebraA_NAc',regex=False)
common=sorted(set(dn.columns)&set(dp.columns)); dn,dp=dn[common],dp[common]
rois=sorted({r for c in common for r in c.split('_vs_')})
CMAP_KW={'Reward':['NAc'],'Default':['DefaultMode'],'Relay':['Thalamus'],'Memory-Emotion':['Hippocampus','Amygdala','Brain-Stem','PaHC'],
         'Execution':['FrontoParietal'],'Automaticity':['Pallidum','Putamen'],'Compulsion':['Caudate'],'Attention':['DorsalAttention'],
         'Regulation':['FOrb','IFG'],'Salience':['Salience']}
def getcat(n):
    for c,ks in CMAP_KW.items():
        for k in ks:
            if k.lower() in n.lower(): return c
    return 'Other'
