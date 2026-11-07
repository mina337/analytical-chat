import pandas as pd, json, h3, math, numpy as np
from shapely.geometry import shape, Point, LineString
R='/mnt/user-data/uploads/nao/area-agent/data/raw/'
d=pd.read_csv(R+'denue_06000_bbox.csv',dtype=str); d['lat']=d.latitud.astype(float); d['lon']=d.longitud.astype(float)
c=pd.read_csv(R+'censo2020_cuauhtemoc_mza.csv',dtype=str)
for k in ['POBTOT','GRAPROES','VIVPAR_HAB','VPH_INTER','VPH_AUTOM']: c[k]=pd.to_numeric(c[k],errors='coerce')
dm=d[d.cve_mun=='015'].groupby(['ageb','manzana'])[['lat','lon']].mean().reset_index()
blk=c.merge(dm,left_on=['AGEB','MZA'],right_on=['ageb','manzana'],how='inner')
print('blocks with census',len(c),'joined',len(blk),'pop joined',blk.POBTOT.sum())
osm=pd.DataFrame(json.load(open(R+'osm_06000.json'))).dropna(subset=['lat'])
tag=lambda k,v: osm.tags.apply(lambda t:t.get(k)==v)
ent=osm[osm.tags.apply(lambda t:t.get('railway')=='subway_entrance')]
tour=osm[osm.tags.apply(lambda t:t.get('tourism') in ('museum','hotel','hostel','attraction','gallery') or t.get('amenity') in ('theatre','arts_centre'))]
osm_cafe=osm[osm.tags.apply(lambda t:t.get('amenity')=='cafe')]
sbx=osm[osm.tags.apply(lambda t:'starbucks' in (t.get('brand','')+t.get('name','')).lower())]
dsbx=d[d.nom_estab.str.upper().str.contains('STARBUCKS',na=False)]
cafes=d[d.codigo_act=='722515']
print('starbucks osm',len(sbx),'denue',len(dsbx), 'tour',len(tour),'cafes denue',len(cafes),'osm',len(osm_cafe))
area=json.load(open('area.json')); poly=shape(area['boundary'])
def m(la1,lo1,la2,lo2): return 6371000*np.hypot(np.radians(la2-la1),np.radians(lo2-lo1)*math.cos(math.radians(19.43)))
cells=set()
for c9 in area['cells']: cells.update(h3.cell_to_children(c9,10))
rows=[]
for cell in cells:
    la,lo=h3.cell_to_latlng(cell)
    dd=m(la,lo,d.lat.values,d.lon.values); act=(dd<=300).sum()
    if (dd<=60).sum()<5: continue
    met=m(la,lo,ent.lat.values,ent.lon.values).min()
    bd=m(la,lo,blk.lat.values,blk.lon.values); res=blk.POBTOT.values[bd<=300].sum()
    w=(bd<=400)&blk.GRAPROES.notna().values&(blk.POBTOT.values>0); sch=np.average(blk.GRAPROES.values[w],weights=blk.POBTOT.values[w]) if w.sum() else np.nan
    tr=(m(la,lo,tour.lat.values,tour.lon.values)<=300).sum()
    comp=max((m(la,lo,cafes.lat.values,cafes.lon.values)<=300).sum(),(m(la,lo,osm_cafe.lat.values,osm_cafe.lon.values)<=300).sum())
    sb=np.concatenate([m(la,lo,sbx.lat.values,sbx.lon.values),m(la,lo,dsbx.lat.values,dsbx.lon.values)]).min() if len(sbx)+len(dsbx) else 9e9
    rows.append(dict(h=cell,lat=la,lon=lo,activity=int(act),metro=float(met),residents=float(res),schooling=float(sch),tourism=int(tr),competition=int(comp),starbucks=float(sb)))
df=pd.DataFrame(rows)
W={'activity':30,'transit':20,'tourism':15,'schooling':10,'residents':10,'low_competition':15}
def nz(s): return (s-s.min())/(s.max()-s.min())
f=pd.DataFrame({'activity':nz(df.activity),'transit':1-nz(df.metro.clip(upper=600)),'tourism':nz(df.tourism),'schooling':nz(df.schooling.fillna(df.schooling.median())),'residents':nz(df.residents),'low_competition':1-nz(df.competition)})
for k,w in W.items(): df['pts_'+k]=f[k]*w
df['score']=df[[c for c in df if c.startswith('pts_')]].sum(axis=1)
df['gate']=np.where(df.starbucks<300,'Within 300 m of an existing Starbucks','')
ok=df[df.gate==''].sort_values('score',ascending=False)
picks=[]
for _,r in ok.iterrows():
    if all(m(r.lat,r.lon,p.lat,p.lon)>=250 for p in picks): picks.append(r)
    if len(picks)==5: break
roads=json.load(open(R+'osm_streets_06000.json'))
def corner(la,lo):
    p=Point(lo,la); best={}
    for rd in roads:
        if not rd['n'] or len(rd['g'])<2: continue
        dist=LineString(rd['g']).distance(p)
        if rd['n'] not in best or dist<best[rd['n']]: best[rd['n']]=dist
    nm=sorted(best,key=best.get)[:2]; return ' & '.join(nm)
P=pd.DataFrame(picks); P['corner']=[corner(a,b) for a,b in zip(P.lat,P.lon)]
print(P[['corner','score','activity','metro','tourism','schooling','residents','competition','starbucks']].round(1).to_string())
print(df[['activity','metro','tourism','schooling','residents','competition']].describe().round(1).to_string())
print('gated',(df.gate!='').sum(),'candidates',len(df))
sbpts=[[float(a),float(b),'OSM'] for a,b in zip(sbx.lat,sbx.lon)]+[[float(a),float(b),'DENUE: '+n.title()] for a,b,n in zip(dsbx.lat,dsbx.lon,dsbx.nom_estab)]
out=dict(weights=W,cands=df.round(4).to_dict('records'),picks=P.round(4).to_dict('records'),starbucks=sbpts,
 blocks=dict(n=int(len(blk)),pop=int(np.nansum(blk.POBTOT)),inarea=int(np.nansum(blk.POBTOT.values[[poly.contains(Point(x,y)) for x,y in zip(blk.lon,blk.lat)]]))),
 n_cafes=int(len(cafes)))
json.dump(out,open('site.json','w'),default=float)
