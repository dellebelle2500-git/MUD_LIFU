"""Shared data for the 44-ROI network analysis (SL 2026-11-23): bilateral NAc ROI dropped, NAc enters as left and right like every other bilateral structure.
Exports: rois (44), cat, lab, Mn/Mp (subject x 44 x 44 Fisher z), merged 24-structure matrices Bn/Bp with keys, helpers.
Reads the connectivity tables through roi_data.py (data/ only); the ROI atlas is not needed."""
import sys, re, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from _paths import ROOT; sys.path.insert(0,ROOT)
import matplotlib; matplotlib.use('Agg')
import roi_data as G
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
from scipy.spatial.distance import squareform
rois=[r for r in G.rois if not r.endswith('NAc_both')]; idx={r:i for i,r in enumerate(rois)}; n=len(rois)
cols=[c for c in G.common if all(p in idx for p in c.split('_vs_'))]
cat={r:G.getcat(r) for r in rois}
def mats(df):
    out=[]
    for _,row in df.iterrows():
        M=np.zeros((n,n))
        for c in cols:
            a,b=c.split('_vs_'); M[idx[a],idx[b]]=M[idx[b],idx[a]]=row[c]
        out.append(M)
    return np.array(out)
Mn,Mp=mats(G.dn),mats(G.dp)
def base(r):
    if 'NAc' in r: return 'NAc'
    return re.sub(r' [lr]$','',r.replace('atlas.','').replace('networks.','').split(' (')[0].strip())
keys=[]; [keys.append(base(r)) for r in rois if base(r) not in keys]; mem={k:[i for i,r in enumerate(rois) if base(r)==k] for k in keys}; m=len(keys)
kcat={k:cat[rois[mem[k][0]]] for k in keys}
def merge(M):
    out=np.zeros((len(M),m,m))
    for a,ka in enumerate(keys):
        for b,kb in enumerate(keys):
            if a!=b: out[:,a,b]=M[:,mem[ka]][:,:,mem[kb]].mean((1,2))
    return out
Bn,Bp=merge(Mn),merge(Mp)
NICE={'FOrb':'Orbitofrontal cortex','IFG oper':'Inferior frontal gyrus, opercular','IFG tri':'Inferior frontal gyrus, triangular','Brain-Stem':'Brainstem','aPaHC':'Parahippocampal cortex, anterior','pPaHC':'Parahippocampal cortex, posterior',
      'DefaultMode.LP':'Lateral parietal cortex','DefaultMode.MPFC':'Medial prefrontal cortex','DefaultMode.PCC':'Posterior cingulate cortex','DorsalAttention.FEF':'Frontal eye field','DorsalAttention.IPS':'Intraparietal sulcus',
      'FrontoParietal.LPFC':'Lateral prefrontal cortex','FrontoParietal.PPC':'Posterior parietal cortex','Salience.ACC':'Anterior cingulate cortex','Salience.AInsula':'Anterior insula','Salience.RPFC':'Rostral prefrontal cortex','Salience.SMG':'Supramarginal gyrus','NAc':'Nucleus accumbens'}
nice=lambda k:NICE.get(k,k)
def hedges(a,b):
    na,nb=len(a),len(b); sp=np.sqrt(((na-1)*a.var(ddof=1)+(nb-1)*b.var(ddof=1))/(na+nb-2)); return (a.mean()-b.mean())/sp*(1-3/(4*(na+nb)-9))
def tree(M):
    A=M.mean(0).copy(); np.fill_diagonal(A,1.0); S=np.corrcoef(A); D=1-S; np.fill_diagonal(D,0.0); return S,linkage(squareform(D,checks=False),'ward')
