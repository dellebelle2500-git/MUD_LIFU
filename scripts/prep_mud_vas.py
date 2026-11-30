"""Builds data/MUD_subject_VAS_final.csv (2026-11-29) from the earlier data/subject_VAS_final.csv, which is in the git history:
    git show 8f75276:data/subject_VAS_final.csv > data/subject_VAS_final.csv
    python scripts/prep_mud_vas.py [treatment-day ratings.csv]
Change: one column is added, 'intra-op 6th shot', after 'intra-op 5th shot'. Two patients received a sixth sonication block; the column had been
lost when the earlier file was edited. The ratings after the sixth block are sub_14 = 2 and sub_17 = 1. All other columns and values are copied
unchanged, in the same order and with the same headers.
Optional argument: the study's treatment-day rating sheet (not distributed). Only its ID and rating columns are read, and every treatment-day
rating of the output is checked against it."""
import sys, numpy as np, pandas as pd
import os; ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIXTH={'sub_14':2.0,'sub_17':1.0}
old=pd.read_csv(f'{ROOT}/data/subject_VAS_final.csv',encoding='utf-8-sig'); cols=list(old.columns)
assert len(old)==15 and cols[9].strip()=='intra-op 5th shot' and cols[10]=='post-7d pre-cue', cols
new=old.copy(); new.insert(10,'intra-op 6th shot',new['fMRI_subject'].map(SIXTH))
assert new['intra-op 6th shot'].notna().sum()==2 and new.drop(columns='intra-op 6th shot').equals(old)
if len(sys.argv)>1:
    want={'fMRI_subject':'fMRI_subject','pre-treatment VAS':cols[3],'0th':cols[4],'1st shot 직후 VAS':cols[5],'2nd shot 직후 VAS':cols[6],'3rd shot 직후 VAS':cols[7],'4th shot 직후 VAS':cols[8],'5th shot 직후 VAS':cols[9],'6th shot 직후 VAS':'intra-op 6th shot'}
    src=pd.read_csv(sys.argv[1],usecols=lambda c:c.strip() in want,encoding='utf-8-sig'); src.columns=[want[c.strip()] for c in src.columns]
    src=src.dropna(subset=['fMRI_subject']).set_index('fMRI_subject').astype(float); chk=new.set_index('fMRI_subject')[list(src.columns)].astype(float)
    assert sorted(src.index)==sorted(chk.index), 'IDs differ'
    a,b=src.loc[chk.index].values,chk.values; same=(a==b)|(np.isnan(a)&np.isnan(b))
    print('checked against the source file: %d patients x %d treatment-day ratings, cells that differ: %d'%(a.shape[0],a.shape[1],(~same).sum()))
    assert same.all()
out=f'{ROOT}/data/MUD_subject_VAS_final.csv'; new.to_csv(out,index=False,float_format='%g',encoding='utf-8')
r=pd.read_csv(out); sd=[c for c in r.columns if c.startswith(('pre-reg','post-reg','intra-op'))]
print('saved',out,r.shape); print('treatment day: n',r[sd].notna().sum().tolist(),'| mean',r[sd].mean().round(2).tolist())
last=r[sd[2:]].ffill(axis=1).iloc[:,-1]; print('after the final block: mean %.2f, zero in %d of %d'%(last.mean(),(last==0).sum(),len(last)),'| blocks received',r[sd[2:]].notna().sum(1).value_counts().sort_index().to_dict())
