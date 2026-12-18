from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from astropy.io import fits
import io,hashlib,zipfile,json,os
root=Path(__file__).resolve().parent
I=root/'input'
O=root/'replay'
O.mkdir(exist_ok=True)
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def integrity():
 hashes=json.loads((I/'hashes.json').read_bytes())
 assert len(hashes)>0
 for k,v in hashes.items():assert digest(I/k)==v,k
 return len(hashes)
def df(p):return pd.read_csv(p,dtype={'source_id':str,'transit_id':str})
def plain(x):
 if isinstance(x,np.generic):return x.item()
 raise TypeError(str(type(x)))
def save(name,value):
 (O/name).write_text(json.dumps(value,default=plain,allow_nan=False,indent=2,sort_keys=True,ensure_ascii=True)+'\n','ascii')
def raw_epoch(r,typ):
 p=I/f'al_{r.batch}_{typ}.zip'
 with zipfile.ZipFile(p) as z:
  key=[n for n in z.namelist() if n.endswith('_'+r.source_id+'.csv')]
  assert len(key)==1
  d=df(io.BytesIO(z.read(key[0])))
 assert set(d.source_id)=={r.source_id} and d.transit_id.is_unique
 return d
def tessdata(p,tic,sector):
 with fits.open(p,memmap=False) as ff:
  x=ff[1].data
  assert int(ff[0].header['SECTOR'])==int(sector)
  assert int(ff[0].header['TICID'])==int(tic)
  k=next(k for k in ['PDCSAP_FLUX','KSPSAP_FLUX','SAP_FLUX'] if k in x.names)
  t=x['TIME'].astype(float);f=x[k].astype(float)
  m=(x['QUALITY']==0)&np.isfinite(t)&np.isfinite(f)&(f>0)
  return t[m],f[m]/np.median(f[m])-1
def field(r,t):
 sep=3600*np.hypot((t.ra-r.ra)*np.cos(np.radians(r.dec)),t.dec-r.dec)
 u=t[(sep<=12)&(t.source_id!=r.source_id)]
 assert ((t.source_id==r.source_id)&(sep<1.)).any()
 return dict(tag=r.tag,source_id=r.source_id,neighbours=len(u),nearest_arcsec=sep[u.index].min(),delta_g_min=(u.g-r.g).min(),frac_light_catalogued=np.sum(10**(-.4*(u.g-r.g))),multi=r.mp,blended=r.blended)


ref=2451545+17.5*365.25
def params(r):
    return np.array([r.period,r.eccentricity if np.isfinite(r.eccentricity) else 0,np.deg2rad(r.arg_periastron if np.isfinite(r.arg_periastron) else 0),r.t_periastron+ref,r.semi_amplitude_primary,r.center_of_mass_velocity])
def tc(par,sign=1):
    p,e,w,t0=par[:4]
    nu=sign*np.pi/2-w
    ec=2*np.arctan2(np.sqrt(1-e)*np.sin(nu/2),np.sqrt(1+e)*np.cos(nu/2))
    return t0+p*(ec-e*np.sin(ec))/(2*np.pi)
def cycles(t,par,sign=1):
    return ((t-tc(par,sign))/par[0]+.5)%1-.5
def phase(t,par):
    p,e,w,t0=par[:4]
    m=((t-t0)/p+.5)%1*2*np.pi-np.pi
    E=m+.85*e*np.sign(np.sin(m))
    for _ in range(10):
        E-=(E-e*np.sin(E)-m)/(1-e*np.cos(E))
    nu=np.arctan2(np.sqrt(1-e**2)*np.sin(E),np.cos(E)-e)
    return nu+w,1-e*np.cos(E)
def rv(t,par):
    p,e,w,t0,k,g=par
    phi,_=phase(t,par)
    return g+k*(np.cos(phi)+e*np.cos(w))


def vector(s):
    return np.fromstring(str(s).strip('()[]').lower().replace('true','1').replace('false','0'),sep=',')
def compress(tab):
    rows=[]
    for z in tab.itertuples():
        t,s,a,e,u,cf=map(vector,[z.obs_time_tcb,z.scan_pos_angle,z.centroid_pos_al,z.centroid_pos_error_al,z.used_by_agis_al,z.colour_factor_al])
        m=(u==1)&(e>0)&np.isfinite(a+s+e+t)
        if not m.any():continue
        w=e[m]**-2
        psi=np.radians(s[m])
        AVG=lambda v:np.dot(w,v)/w.sum()
        rows.append((2455197.5+(AVG(t[m])+z.obs_time_bary_corr)/8.64e13,AVG(np.sin(psi)),AVG(np.cos(psi)),z.parallax_factor_al,AVG(a[m]),1/np.sqrt(w.sum()),m.sum(),AVG(cf[m]) if len(cf)==len(m) else 0))
    return np.array(rows).T
def linear(d,par):
    t,s,c,pf,y,se,n,cf=d
    angle,r=phase(t,par)
    X=r*np.cos(angle);Y=r*np.sin(angle)
    dt=(t-ref)/365.25
    A=np.column_stack([s,c,pf,s*dt,c*dt,s*X,c*X,s*Y,c*Y])
    return A
def start(r,d):
    p=params(r)
    t,s,c,pf,y,se,n,cf=d
    w=1/np.hypot(se,.03)
    A=linear(d,p)
    x=np.linalg.lstsq(A*w[:,None],w*y,rcond=None)[0]
    omega=np.arctan2(x[5],x[6])
    a=np.hypot(x[5],x[6])
    cosi=(x[7]*np.cos(omega)-x[8]*np.sin(omega))/a
    return np.r_[x[:5],a,cosi,omega,p[0],(tc(p)-ref+.5*p[0])%p[0]-.5*p[0],p[1]*np.cos(p[2]),p[1]*np.sin(p[2]),p[4:]]
def convert(x):
    pp,con,h,k,amp,gam=x[8:14]
    ecc=np.hypot(h,k)
    w=np.arctan2(k,h)
    t0=ref+con-tc((pp,ecc,w,0))
    return np.array([pp,ecc,w,t0,amp,gam])


def calc(x,bias):
    P,e,w,t0,K,g=convert(x)
    f=1.036149e-7*P*K**3*(1-e*e)**1.5
    i=np.degrees(np.arccos(np.clip(x[6],-1,1)))
    a1=(f*(P/365.25)**2)**(1/3)/np.sin(np.deg2rad(i))
    D=x[5]/(x[2]-bias)/a1
    return np.r_[P,e,x[9],K,g,f,x[2],x[5],i,D]


def design():
 x=df(I/'doos.csv')
 x=x[x.outer_solution_type.isin(['AstroSpectroSB1','Orbital','OrbitalAlternative'])].copy()
 x['sn']=np.maximum(x.veb_depth1_mag.fillna(0),x.tess_d1_mag.fillna(0))*x.outer_significance*np.sqrt(x.veb_dur1_phase.fillna(.1).clip(.01,.4))
 a=x[x.m2_msun>=3].nlargest(8,'sn').assign(batch='mass')
 b=x[x.m2_msun.between(2,3,inclusive='left')].nlargest(8,'sn').assign(batch='orbit')
 c=x[(x.m2_msun<2)|x.m2_msun.isna()].nlargest(8,'sn').assign(batch='light')
 d=pd.concat([a,b,c]).reset_index(drop=True)
 d['tag']=['al%02d'%j for j in d.index]

 return d


def nu(c):return 1.76-1.61/np.pi*np.arctan(.531*c)
def joint(r):
 a=raw_epoch(r,'iad')
 b=raw_epoch(r,'phot')
 tab=a.merge(b[['transit_id','g_flux','bp_mag','rp_mag','g_flux_error','g_obs_time']],on='transit_id',validate='one_to_one')
 tab=tab[np.isfinite(tab.g_flux)&(tab.g_flux>0)&(tab.g_flux>10*tab.g_flux_error)].copy()
 tab=tab[[vector(u).sum()>1 for u in tab.used_by_agis_al]].copy()
 x=compress(tab)
 assert len(tab)==len(x[0])
 assert max(abs((x[0]-2455197.5)-tab.g_obs_time.to_numpy()))<.003
 flux=tab.g_flux.to_numpy()
 h=np.quantile(flux,.80)/flux-1
 color=tab.bp_mag.to_numpy()-tab.rp_mag.to_numpy()
 delta=nu(color)-np.nanmedian(nu(color))
 chr=x[7]*np.nan_to_num(delta)
 return x,h,chr,tab
def estimate(z,y,s):
 a=z/s[:,None];u=y/s
 b=np.linalg.lstsq(a,u,rcond=1e-10)[0]
 res=(y-z@b)/s
 chi=res@res
 dof=max(len(y)-len(b),1)
 mat=np.linalg.pinv(a.T@a)
 cov=max(1.,chi/dof)*mat
 lev=(a@mat*a).sum(axis=1)
 err=np.sqrt(np.abs(np.diag(cov)))
 db=(res/np.maximum(1.-lev,1.e-6))[:,None]*(a@mat)
 jack=np.std(db,axis=0)*np.sqrt(len(y)-1)
 return b,err,jack,db,res,chi


def catalogue(d,orbit,mass,src):
 q=orbit[(orbit.solution_type=='AstroSpectroSB1')|(orbit.solution_type=='Orbital')|(orbit.solution_type=='OrbitalAlternative')].copy()
 q=q[[k for k in q if k not in ['correlations','flags','astrometric_excess_noise']]]
 m=mass[mass.combination_method.str.contains('ORBITAL|ASTROSPECTRO',na=False)].copy()
 m=m[['source_id','combination_method','m1','m2','fluxratio','flag']]
 c=d[['source_id','tag','batch','simbad_main_id','P_eb_days','outer_solution_type','m2_msun']]
 x=c.merge(q,on='source_id').merge(m,on='source_id',how='left').merge(src[['source_id','tentative_parallax_bias','mp','blended','g','c','rv_nb_transits']],on='source_id')
 x=x[x.solution_type==x.outer_solution_type].copy()
 assert len(x)==len(d) and x.source_id.nunique()==len(d)
 x['lam']=(x.m1+x.m2)/(x.m2-x.m1*x.fluxratio)
 x['set']=np.select([x.batch.eq('mass'),x.solution_type.eq('AstroSpectroSB1')&x.lam.notna(),x.lam.notna()],['initial','transfer','orbital'],default='other')
 return x.sort_values('tag')


def prepare(r,raw,mode='default'):
 x,h,col,tab=raw
 A=linear(x,params(r))
 u=x[4]
 s=np.hypot(x[5],.026)
 if mode=='median':h=(h+1)/np.median(h+1)-1
 if mode=='deep':
  keep=np.ones(len(u),bool);keep[np.argmax(h)]=False
  x,h,col,tab=x[:,keep],h[keep],col[keep],tab.iloc[np.where(keep)[0]]
  A,u,s=A[keep],u[keep],s[keep]
 C=np.c_[A,col,x[1]*h,x[2]*h]
 if mode=='basic':C=A
 if mode=='extra':
  p=(x[0]-2455197.5)*(2*np.pi/r.P_eb_days)
  C=np.column_stack([C]+[l*t for l in [x[1],x[2]] for t in (np.sin(p),np.cos(p),np.sin(2*p),np.cos(2*p))])
 if mode=='curve':
  par=params(r)
  b=np.linalg.lstsq(A/s[:,None],u/s,rcond=1e-10)[0]
  z=[]
  for j,step in [(0,.001),(1,1e-5),(3,.001)]:
   t=par.copy();t[j]+=step
   z.append(((linear(x,t)-A)@b)/step)
  C=np.column_stack([C]+z)
 # The four free orbital coefficients span both coordinate projections.
 return dict(A=A,C=C,y=u,s=s,h=h,x=x,t=tab,night=np.unique(np.floor(x[0]-.5),return_inverse=True)[1],r=r)
def observed(a,y=None):
 A,C,s,h=[a[t] for t in ('A','C','s','h')]
 if y is None:y=a['y']
 k=np.linalg.lstsq(A/s[:,None],y/s,rcond=1e-10)[0][5:]
 orb=A[:,5:]@k
 dy=h*orb
 b,e,j,d,r,chi=estimate(np.c_[C,dy],y,s)
 base=estimate(C,y,s)
 return dict(val=b[-1],se=e[-1],jack=j[-1],influence=np.max(abs(d[:,-1])),base=base[-1],chi=chi,b=b,pred=dy,orb=orb,res=y-C@base[0],coeff=k,db=d[:,-1])
def combine(v,zero=0.):
 # Measured coefficients with per-system noise no smaller than the delete-one transit estimate.
 b=v.val.to_numpy();p=v.lam.to_numpy();sig=np.maximum(v.se.to_numpy(),v.jack.to_numpy())
 w=(p/sig)**2;num=w*b/p
 k=num.sum()/w.sum()
 loo=(num.sum()-num)/(w.sum()-w)
 return dict(n=len(v),k=k,sd=w.sum()**(-.5),jack=np.std(loo)*np.sqrt(len(v)-1),low=loo.min(),high=loo.max(),positive=int(np.sum(b>0)),mean=np.mean(b/p),chi=np.sum(((b-k*p)/sig)**2),chi1=np.sum(((b-p)/sig)**2),chi0=np.sum((b/sig)**2))
def screen(d,inputs,mode):
 rows=[]
 for r in d.itertuples():
  x=inputs[r.source_id];a=prepare(r,x,mode)
  m=observed(a)
  vals={k:m[k] for k in ('val','se','jack','influence','base','chi')}
  lam=r.lam
  rows.append(dict(tag=r.tag,source_id=r.source_id,group=r.set,name=r.simbad_main_id,method=r.combination_method,n=len(a['y']),ccd=int(a['x'][6].sum()),flux_max=a['h'].max(),bright_dim=int((a['h']>.04).sum()),lam=lam,**vals))
 return pd.DataFrame(rows)


def paired(rvtab,t,y,r):
 ok=np.isfinite(rvtab.radial_velocity)&(rvtab.radial_velocity_error>0)&rvtab.rv_validity_flag
 q=rvtab[ok]
 P=r.P_eb_days
 p=params(r)
 # Independent TESS delivered-band variation at the adopted binary period and its first six harmonics.
 def harmonics(t,P,n=6):
  u=(t-t[0])*2*np.pi/P
  return np.stack([np.ones(len(t))]+[b for j in range(1,n+1) for b in (np.sin(j*u),np.cos(j*u))],axis=1)
 A=harmonics(t,P)
 sel=np.ones(len(t),bool)
 for _ in range(3):
  b=np.linalg.lstsq(A[sel],y[sel],rcond=None)[0]
  e=y-A@b
  s=1.4826*np.median(abs(e[sel]-np.median(e[sel])))
  sel=abs(e)<max(7*s,1.3*np.ptp(A@b))
 ptp=np.ptp(A@b)
 r2=1.-np.var(e[sel])/np.var(y[sel])
 even=np.hypot(*b[3:5])
 if len(q)<8: return [r.tag,r.source_id,len(t),P,1000*ptp,1000*even,r2,int(ok.sum())]+[np.nan]*8
 u=q.obs_time_rv.to_numpy()+2455197.5
 v=q.radial_velocity.to_numpy();s=q.radial_velocity_error.to_numpy()
 H=harmonics(u,P,1)
 phi,rad=phase(u,p)
 A=np.c_[H,np.cos(phi)+p[1]*np.cos(p[2])]
 b,e,j,d,rw,chi=estimate(A,v,s)
 # Outer motion conditional on the published e and orientation.
 f=1.036149e-7*p[0]*abs(b[-1])**3*(1-p[1]**2)**1.5
 return [r.tag,r.source_id,len(t),P,1000*ptp,1000*even,r2,len(u),p[4],b[-1],e[-1],j[-1],f,np.hypot(*b[1:3]),np.median(np.abs(rw)),np.sqrt(np.mean((rw*s)**2))]
cfields='tag source_id frames Pin range_ppt double_ppt r2 nrv Kcat Krv se jack fM inner_K medres rms'.split()


def orbitfit(r,raw,rvtab):
 a=prepare(r,raw)
 o=observed(a)
 d=a['x']
 q=rvtab[rvtab.rv_validity_flag&rvtab.radial_velocity.notna()&(rvtab.radial_velocity_error>0)]
 t=q.obs_time_rv.to_numpy()+2455197.5
 v=q.radial_velocity.to_numpy()
 s=q.radial_velocity_error.to_numpy()
 z0=start(r,d)
 y=np.r_[z0,o['b'][9:12],o['val']]
 y[6]=np.clip(y[6],-.99,.99)
 y[5]=max(.005,y[5])
 def resid(x):
  if np.hypot(*x[10:12])>.985:
   return np.full(len(v)+len(a['y']),1e3*(1.+np.hypot(*x[10:12])))
  c=np.cos(x[7]);sn=np.sin(x[7])
  p=convert(x)
  u=linear(d,p)
  beta=x[5]*np.array([sn,c,c*x[6],-sn*x[6]])
  model=u[:,:5]@x[:5]+(u[:,5:]@beta)*(1+x[-1]*a['h'])+a['C'][:,-3:]@x[14:17]
  return np.r_[(model-d[4])/a['s'],(rv(t,p)-v)/s]
 lo=np.full(len(y),-np.inf);hi=-lo
 lo[5]=0.;lo[6]=-.9999;hi[6]=.9999
 lo[8]=y[8]*.75;hi[8]=y[8]*1.3; lo[12]=0.
 f=least_squares(resid,y,x_scale='jac',max_nfev=250,bounds=(lo,hi))
 c=f.fun@f.fun/(len(f.fun)-len(y))
 mat=np.linalg.pinv(f.jac.T@f.jac,rcond=1e-14)*max(1.,c)
 def vals(x):
  v=calc(x,r.tentative_parallax_bias)
  return np.r_[v,x[17]]
 md=vals(f.x)
 J=[]
 for i in range(len(y)):
  q=f.x.copy();q[i]+=1.e-6
  J.append((vals(q)-md)/1.e-6)
 err=np.sqrt(np.clip(np.diag(np.array(J).T@mat@np.array(J)),0.,None))
 keys='P e conj K gamma fM plx alpha incl D beta'.split()
 return dict(tag=r.tag,source_id=r.source_id,nrv=len(t),reduced=c,success=f.success,**dict(zip(keys,md)),**dict(zip(['sig_'+k for k in keys],err)))


def phase_holdout(d,inputs,veb):
 out=[]
 for r in d[d.set=='transfer'].itertuples():
  a=prepare(r,inputs[r.source_id]);t=a['x'][0];h=a['h']
  period=1./veb[veb.source_id==r.source_id].frequency.iloc[0]
  # Six harmonics of Gaia's published period. Predict h using only other nights.
  w=(t-t[0])*2*np.pi/period
  H=np.stack([np.ones(len(h))]+[g for k in range(1,7) for g in (np.sin(k*w),np.cos(k*w))],axis=1)
  pred=np.zeros_like(h)
  for n in np.unique(a['night']):
   m=a['night']==n
   b=np.linalg.lstsq(H[~m],h[~m],rcond=1e-10)[0]
   pred[m]=H[m]@b
  # The two fixed blend directions remain tied to measured h and are augmented by period terms.
  ss,cc=a['x'][1:3]
  a['C']=np.c_[a['C'],ss*pred,cc*pred]
  a['h']=pred
  z=observed(a)
  out.append(dict(tag=r.tag,source_id=r.source_id,period=period,r=np.corrcoef(h,pred)[0,1],val=z['val'],se=z['se'],jack=z['jack'],lam=r.lam))
 return pd.DataFrame(out)


def metric(results):
 v=np.array([[z['val'],max(z['se'],z['jack']),p] for z,p in results])
 w=(v[:,2]/v[:,1])**2
 ratio=v[:,0]/v[:,2]
 return np.array([np.sum(w*ratio)/np.sum(w),np.sum(w*ratio)/np.sqrt(np.sum(w)),np.sum(v[:,0]>0)])
def empirical(d,inputs,n=999):
 rng=np.random.default_rng(28343)
 systems=[]
 for r in d[d.set=='transfer'].itertuples():
  a=prepare(r,inputs[r.source_id])
  C,y,s=a['C'],a['y'],a['s']
  z=observed(a)
  u=C@z['b'][:-1]
  # Retain empirical per-transit information and instrumental terms after removing the fitted signal.
  residual=(y-u-z['pred']*z['val'])
  h=C/s[:,None]
  nuisance_leverage=np.sum((h@np.linalg.pinv(h.T@h))*h,axis=1)
  residual/=np.sqrt(np.maximum(.1,1-nuisance_leverage))
  systems.append((r.lam,a,u,residual,z))
 actual=metric([(z,l) for l,a,u,res,z in systems])
 null=[]
 example=None
 for i in range(n):
  new=[];inj=[]
  for l,a,u,res,z in systems:
   g=a['night']
   mock=u+res*rng.choice([-1.,1.],size=g.max()+1)[g]
   new.append((observed(a,mock),l))
   if i==0:inj.append((observed(a,mock+l*z['pred']),l))
  null.append(metric(new))
  if i==0:example=metric(inj)
 nul=np.stack(null)
 counts=(nul[:,1]>=actual[1]).sum()
 return pd.DataFrame(nul,columns=['scale','score','positive']),dict(trials=n,seed=28343,night_blocks=sum(1+max(a['night']) for l,a,u,res,z in systems),measured=actual.tolist(),greater_equal=int(counts),simulation_tail=(1+counts)/(1+n),null_sigma=nul[:,0].std(),control0=nul[0].tolist(),injected=1.,recovered=example.tolist(),difference=example[0]-nul[0][0])


def rival_responses(a,fit,r):
 # Partial out the full set of common nuisance terms for a visualisation without fit leakage.
 z=a['C']/a['s'][:,None]
 wy=a['y']/a['s']
 wp=r.lam*fit['pred']/a['s']
 dem=lambda u:u-z@np.linalg.lstsq(z,u,rcond=1e-10)[0]
 y=dem(wy);p=dem(wp)
 return pd.DataFrame(dict(tag=r.tag,source_id=r.source_id,transit_id=a['t'].transit_id.to_numpy(),bjd=a['x'][0],h=a['h'],err=a['s'],orbital_mas=fit['orb'],predicted_mas=r.lam*fit['pred'],observed_mas=a['s']*y,pred_partial_mas=a['s']*p,y_w=y,p_w=p))
def render(path,actual,summary,tests,null,recovery,frames,conf):
 import matplotlib as mpl
 mpl.use('Agg')
 import matplotlib.pyplot as plt
 mpl.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':'#263958','text.color':'#122d4e','axes.edgecolor':'#8695a9','xtick.color':'#53677f','ytick.color':'#53677f','font.family':'DejaVu Sans'})
 fig=plt.figure(figsize=(11.6,6.35))
 fig.subplots_adjust(left=.116,right=.968,bottom=.18,top=.79,wspace=.32)
 ax,bx=fig.subplots(1,2,gridspec_kw={'width_ratios':[1.16,1]})
 teal='#097969'; orange='#bf500f';navy='#163557'
 fig.text(.055,.923,'The sky orbit changes as the eclipsing pair dims',fontsize=18,weight='bold')
 fig.text(.055,.859,'Seven held-out systems   |   Gaia DR4 transit astrometry and simultaneous G flux   |   80th percentile reference flux',color='#476079',fontsize=11)
 for axx in (ax,bx):axx.grid(axis='y',color='#e9eef2',lw=.8);axx.set_axisbelow(True)
 q=actual[actual.group=='transfer'].copy()
 q=q.sort_values('tag')
 err=np.maximum(q.se,q.jack)
 y=np.arange(len(q))[::-1]+1
 ax.axvline(0,color='#9aabb8',lw=1)
 ax.axvline(1,color=teal,alpha=.64,ls='--',lw=1)
 ax.errorbar(q.val/q.lam,y,xerr=err/q.lam,fmt='o',ms=6,capsize=3,color=navy)
 ax.errorbar(summary['k'],0,xerr=max(summary['sd'],summary['jack']),fmt='D',ms=7,color=teal,capsize=4)
 ax.set_yticks(np.r_[y,0],q.tag.to_list()+['Pooled'])
 ax.set_ylim(-.65,7.77);ax.set_xlim(-.35,1.58);ax.set_xticks([0.,.5,1.,1.5])
 ax.set_xlabel('Measured coefficient / predicted coefficient',labelpad=9)
 ax.set_title('A    By system',loc='left',weight='bold',pad=10)
 v=frames.copy()
 bx.scatter(v.p_w,v.y_w,s=9,color=navy,alpha=.22,edgecolors='none')
 bins=np.array_split(v.sort_values('p_w').index,14)
 bx.scatter([v.p_w.loc[k].mean() for k in bins],[v.y_w.loc[k].mean() for k in bins],s=22,color=orange,label='Equal-count bins',zorder=4)
 lim=max(abs(v.p_w.min()),abs(v.p_w.max()))*1.12
 bx.plot([-lim,lim],[-lim,lim],ls='--',color=teal,label='Unit transfer')
 bx.set_xlabel('Residual prediction / AL uncertainty',labelpad=9)
 bx.set_ylabel('Residual position / AL uncertainty')
 bx.set_title('B    Along-scan response',loc='left',weight='bold',pad=10)
 bx.legend(loc='upper left',frameon=False,fontsize=9)
 fig.text(.055,.045,'Errors use the larger of the formal and delete-one uncertainty. Both axes in B remove the sky, orbit, colour and fixed blend.',fontsize=9.6,color='#465e73')
 fig.savefig(path/'transfer.png',dpi=133,facecolor='white')
 plt.close(fig)
 fig=plt.figure(figsize=(11.55,6.48))
 fig.subplots_adjust(left=.102,right=.97,bottom=.195,top=.79,wspace=.35)
 a,b=fig.subplots(1,2,gridspec_kw={'width_ratios':[1.17,1]})
 fig.text(.055,.926,'The sign depends on which subsystem supplies the light',fontsize=17.2,weight='bold')
 fig.text(.055,.863,'All 24 systems   |   Exploratory comparison with the short-period velocity amplitude   |   Gaia DR4 and TESS',color='#476079',fontsize=11)
 for axx in [a,b]:axx.grid(axis='y',color='#e9eef2',lw=.8);axx.set_axisbelow(True)
 z=actual.merge(conf[['tag','inner_K']],on='tag')
 a.axhline(0,color=navy,lw=.85)
 for t,c,k in [('transfer',teal,'Held-out joint orbits'),('initial',navy,'Initial sample'),('orbital',orange,'Other orbits with masses'),('other','#7464a6','No prediction')]:
  u=z[(z.group==t)&(z.tag!='al00')]
  a.errorbar(u.inner_K,u.val,yerr=np.maximum(u.se,u.jack),fmt='o',ms=5.5,color=c,ecolor=c,alpha=.84,capsize=2,label=k)
 w=z[z.tag=='al00']
 a.plot(w.inner_K,w.val,marker='x',ls='none',color=navy,markersize=7)
 a.set_xscale('log');a.set_xlabel('Inner-period RV amplitude proxy (km/s)',labelpad=9)
 a.set_ylabel('Orbital response coefficient')
 a.set_ylim(-1.35,4.55)
 a.set_title('A    Spectroscopic comparison',loc='left',weight='bold',pad=10)
 a.legend(loc='upper right',frameon=False,fontsize=8.7)
 b.hist(null.scale,bins=32,color='#7994a9',edgecolor='white',linewidth=.35)
 b.axvline(recovery['measured'][0],color=teal,lw=2,label='Measured')
 b.axvline(recovery['recovered'][0],color=orange,lw=1.6,ls='--',label='Injection')
 b.legend(loc='upper center',frameon=False,fontsize=9)
 b.set_xlabel('Seven-system transfer scale',labelpad=9);b.set_ylabel('Number of trials')
 b.set_title('B    Empirical nights under the null',loc='left',weight='bold',pad=10)
 fig.text(.055,.058,'The cross marks al00, with an uncertainty of 38.1 omitted for scale. Each RV amplitude comes from a sinusoid at the adopted inner period.',fontsize=9.25,color='#465e73')
 fig.savefig(path/'checks.png',dpi=133,facecolor='white')
 plt.close(fig)


def analysis():
 nhash=integrity()
 selected=design()
 assert selected.source_id.to_list()==df(I/'al_sample.csv').source_id.to_list()
 o=df(I/'nss_two_body_orbit0.csv')
 d=catalogue(selected,o,df(I/'nss_masses0.csv'),df(I/'g0.csv'))
 assert d.set.value_counts().to_dict()=={'initial':8,'transfer':7,'orbital':5,'other':4}
 assert not o.solution_type.eq('VIMO').any()
 assert len(df(I/'nss_two_body_orbit_supp0.csv'))==0
 assert len(df(I/'nss_vim_fl0.csv'))==0
 veb=df(I/'vari_eclipsing_binary0.csv')
 d[['tag','source_id','simbad_main_id','set','combination_method','g','P_eb_days','period','period_error','solution_type','inclination','semi_amplitude_primary','m1','m2','fluxratio','flag','lam']].to_csv(O/'targets.csv',index=False)
 inputs={r.source_id:joint(r) for r in d.itertuples()}
 fields=df(I/'fields.csv')
 phot=df(I/'products.csv').set_index('source_id')
 assert len(phot)==len(d) and phot.index.is_unique
 vels=[];fitsout=[];near=[];frames=[]
 for r in d.itertuples():
  alt=phot.loc[r.source_id]
  t,y=tessdata(I/'tess'/alt['file'],alt.target_name,alt.sequence_number)
  tab=df(I/'rv'/f'{r.source_id}_rv.csv')
  assert set(tab.source_id)=={r.source_id}
  vels.append(paired(tab,t,y,r))
  near.append(field(r,fields))
  if r.solution_type=='AstroSpectroSB1':
   fitsout.append(orbitfit(r,inputs[r.source_id],tab))
  if r.set=='transfer':
   a=prepare(r,inputs[r.source_id])
   frames.append(rival_responses(a,observed(a),r))
 fr=pd.concat(frames,ignore_index=True)
 fr.to_csv(O/'conditional_positions.csv',index=False)
 conf=pd.DataFrame(vels,columns=cfields)
 conf.to_csv(O/'velocities_and_tess.csv',index=False)
 neighbours=pd.DataFrame(near);neighbours.to_csv(O/'field_checks.csv',index=False)
 free=pd.DataFrame(fitsout)
 assert free.success.all() and len(free)==14
 free.to_csv(O/'free_joint_orbits.csv',index=False)
 effects=[];tests={}
 for mode in ['default','median','deep','extra','curve','basic']:
  z=screen(d,inputs,mode)
  a=z[z.group=='transfer']
  tests[mode]=combine(a)
  z['mode']=mode
  effects.append(z)
 z=phase_holdout(d,inputs,veb)
 z.to_csv(O/'phase_predictions.csv',index=False)
 tests['phase_only']=combine(z)
 z=effects[0]
 pd.concat(effects,ignore_index=True).to_csv(O/'effects.csv',index=False)
 null,recovery=empirical(d,inputs)
 null.to_csv(O/'empirical_null.csv',index=False)
 parts=z.merge(conf,on=['source_id','tag'],suffixes=('','_rv')).merge(d[['source_id','fluxratio','solution_type']],on='source_id')
 t=parts[parts.group=='transfer']
 joint_all=parts[parts.lam.notna()&parts.solution_type.eq('AstroSpectroSB1')]
 e=np.maximum(t.se,t.jack)
 c=np.average(t.val,weights=1/e**2)
 alternatives=dict(chi_constant2=np.sum(((t.val-2.)/e)**2),chi_fit=np.sum(((t.val-c)/e)**2),fitted_constant=c,chi_reverse=np.sum(((t.val+t.lam*t.fluxratio)/e)**2))
 scope={}
 for k,u in [('all',parts),('transfer',t),('joint_predicted',joint_all)]:
  scope[k]=dict(stars=len(u),transits=u.n.sum(),ccds=u.ccd.sum(),valid_rv=u.nrv.sum(),tess_frames=u.frames.sum())
 keep=t.tag
 g=neighbours[neighbours.tag.isin(keep)]
 f=free[free.tag.isin(keep)].merge(d[['tag','period','lam']],on='tag')
 ref=combine(pd.DataFrame(dict(val=f.beta,lam=f.lam,se=f.sig_beta,jack=f.sig_beta)))
 stats=dict(inputs=nhash,scope=scope,tests=tests,all_joint_descriptive=combine(joint_all),nonlinear=ref,alternatives=alternatives,empirical=recovery,field=dict(min_sep=g.nearest_arcsec.min(),min_delta_g=g.delta_g_min.min(),max_light=g.frac_light_catalogued.max(),max_mp=g.multi.max(),max_blend=g.blended.max()))
 save('results.json',stats)
 render(O,z,tests['default'],tests,null,recovery,fr,conf)
 print('OK',nhash,'inputs',scope['all']['transits'],'visits','scale',round(tests['default']['k'],6),'null',recovery['greater_equal'],'injection',round(recovery['difference'],5))
if __name__=='__main__':analysis()
