"""Random-field-theory cluster-level inference, replicating SPM12 spm_P_RF / spm_ECdensity."""
import numpy as np
from scipy import stats, special
import scipy.io as sio

def ec_density(STAT, Z, df):
    Z=np.atleast_1d(np.asarray(Z,float)); EC=np.zeros((4,Z.size))
    if STAT=='T':
        t=Z; v=df[1]; a=4*np.log(2); b=np.exp(special.gammaln((v+1)/2)-special.gammaln(v/2)); c=(1+t**2/v)**((1-v)/2)
        EC[0]=stats.t.sf(t,v); EC[1]=a**0.5/(2*np.pi)*c; EC[2]=a/(2*np.pi)**1.5*c*t/(v/2)**0.5*b; EC[3]=a**1.5/(2*np.pi)**2*c*((v-1)*t**2/v-1)
    elif STAT=='F':
        k,v=df; t=Z; a=4*np.log(2)/(2*np.pi); b=special.gammaln(v/2)+special.gammaln(k/2); x=k*t/v
        EC[0]=stats.f.sf(t,k,v)
        EC[1]=a**0.5*np.exp(special.gammaln((v+k-1)/2)-b)*2**0.5*x**(0.5*(k-1))*(1+x)**(-0.5*(v+k-2))
        EC[2]=a*np.exp(special.gammaln((v+k-2)/2)-b)*x**(0.5*(k-2))*(1+x)**(-0.5*(v+k-2))*((v-1)*x-(k-1))
        EC[3]=a**1.5*np.exp(special.gammaln((v+k-3)/2)-b)*2**-0.5*x**(0.5*(k-3))*(1+x)**(-0.5*(v+k-2))*((v-1)*(v-2)*x**2-(2*v*k-v-k-1)*x+(k-1)*(k-2))
    return EC

def p_rf(k_resels, u, df, STAT, R, c=1):
    """Corrected P of >=c clusters with >=k resels above height u. Returns (P_fwe, p_uncorr_n>=k, Em, En)."""
    R=np.asarray(R,float); D=int(np.nonzero(R)[0][-1]); R=R[:D+1]
    G=np.sqrt(np.pi)/special.gamma((np.arange(D+1)+1)/2)
    EC=np.maximum(ec_density(STAT,u,df)[:D+1,0],np.finfo(float).eps)
    P=EC*G; EM=(R/G)*P; Em=EM.sum(); EN=P[0]*R[D]; En=EN/EM[D]
    if k_resels<=0 or D==0: p=1.0
    else:
        beta=(special.gamma(D/2+1)/En)**(2/D); p=np.exp(-beta*k_resels**(2/D))
    Pfwe=1-stats.poisson.cdf(c-1,(Em+np.finfo(float).eps)*p)
    return Pfwe,p,Em,En

class SPMModel:
    def __init__(self,spm_mat):
        try:
            m=sio.loadmat(spm_mat,struct_as_record=False,squeeze_me=True); S=m['SPM']
            self.R=np.asarray(S.xVol.R,float).ravel(); self.S=float(S.xVol.S); self.FWHM=np.asarray(S.xVol.FWHM,float).ravel()
            self.erdf=float(S.xX.erdf); xc=S.xCon if isinstance(S.xCon,np.ndarray) else np.array([S.xCon])
            self.cons=[(str(c.name),str(c.STAT),float(c.eidf)) for c in xc]
            self.files=list(S.xY.P) if not isinstance(S.xY.P,str) else [S.xY.P]
        except NotImplementedError:
            import h5py
            f=h5py.File(spm_mat,'r'); S=f['SPM']
            self.R=np.array(S['xVol']['R']).ravel(); self.S=float(np.array(S['xVol']['S']).ravel()[0]); self.FWHM=np.array(S['xVol']['FWHM']).ravel()
            self.erdf=float(np.array(S['xX']['erdf']).ravel()[0])
            def hs(ref):
                d=f[ref]; return ''.join(chr(int(c)) for c in np.array(d).ravel())
            xc=S['xCon']; names=xc['name']; stats_=xc['STAT']; eidf=xc['eidf']
            self.cons=[]
            for i in range(names.shape[0]):
                nm=hs(names[i,0]) if names.dtype==h5py.ref_dtype else ''
                st=hs(stats_[i,0]) if stats_.dtype==h5py.ref_dtype else ''
                ei=float(np.array(f[eidf[i,0]]).ravel()[0]) if eidf.dtype==h5py.ref_dtype else float(np.array(eidf).ravel()[i])
                self.cons.append((nm,st,ei))
            P=S['xY']['P']; self.files=[hs(P[i,0]) for i in range(P.shape[0])] if P.dtype==h5py.ref_dtype else []
    def con(self,i=0):
        c=self.cons[i]; return c[1], c[2]
    def u_height(self,p_unc,i=0):
        STAT,eidf=self.con(i)
        return stats.t.isf(p_unc,self.erdf) if STAT=='T' else stats.f.isf(p_unc,eidf,self.erdf)
    def cluster_p(self,k_vox,p_unc=0.001,i=0):
        STAT,eidf=self.con(i); u=self.u_height(p_unc,i); df=(eidf,self.erdf)
        return p_rf(k_vox/np.prod(self.FWHM),u,df,STAT,self.R)
    def k_fwe(self,alpha=0.05,p_unc=0.001,i=0):
        k=1
        while self.cluster_p(k,p_unc,i)[0]>alpha: k+=1
        return k
    def voxel_p_fwe(self,u,i=0):
        STAT,eidf=self.con(i); return p_rf(0,u,(eidf,self.erdf),STAT,self.R)[0]
    def u_fwe(self,alpha=0.05,i=0):
        from scipy.optimize import brentq
        return brentq(lambda u:self.voxel_p_fwe(u,i)-alpha,1.5,20)
