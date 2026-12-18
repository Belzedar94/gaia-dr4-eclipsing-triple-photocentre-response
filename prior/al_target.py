from stars import *
import epoch
def design():
 x=df(C/'ak/doos.csv')
 x=x[x.outer_solution_type.isin(['AstroSpectroSB1','Orbital','OrbitalAlternative'])].copy()
 x['sn']=np.maximum(x.veb_depth1_mag.fillna(0),x.tess_d1_mag.fillna(0))*x.outer_significance*np.sqrt(x.veb_dur1_phase.fillna(.1).clip(.01,.4))
 a=x[x.m2_msun>=3].nlargest(8,'sn').assign(batch='mass')
 b=x[x.m2_msun.between(2,3,inclusive='left')].nlargest(8,'sn').assign(batch='orbit')
 c=x[(x.m2_msun<2)|x.m2_msun.isna()].nlargest(8,'sn').assign(batch='light')
 d=pd.concat([a,b,c]).reset_index(drop=True)
 d['tag']=['al%02d'%j for j in d.index]
 d.to_csv(W/'al_sample.csv',index=False)
 return d
def query(d):
 tabs=[]
 for name in ['nss_two_body_orbit','nss_two_body_orbit_supp']:
  u=byid(d,'al/'+name,name,cols='*')
  print(name,len(u),u.solution_type.value_counts().to_dict())
  tabs.append(u)
 g=byid(d,'al/g',cols=gcols+',radial_velocity,radial_velocity_error,pmra,pmdec')
 z=d.drop(columns=['ra','dec','ruwe','fluxratio','combination_method']).merge(tabs[0],on='source_id').merge(g,on='source_id')
 z=z[z.solution_type==z.outer_solution_type]
 z.to_csv(W/'al_src.csv',index=False)
 print(z.shape)
def get(q):
 d,what=q
 for name,group in d.groupby('batch',sort=False):
  epoch.multi(group.source_id.to_list(),[what],'al_'+name,1)
if __name__=='__main__':
 d=design()
 print(d[['tag','source_id','simbad_main_id','sn','m2_msun']].round(2).to_string(index=False))
 pool(lambda q:query(d) if q=='tap' else get((d,q)),['iad','phot','tap'],3)
