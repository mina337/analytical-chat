import pandas as pd, json, h3, math, re, numpy as np
a=pd.read_pickle('a.pkl'); o=pd.read_pickle('o.pkl'); m=pd.read_pickle('m.pkl')
area=json.load(open('area.json'))
CH=['Tiendita (abarrotes)','Convenience chain / minisuper','Candy, snack & drink shop','Newsstand / kiosk','Quick foodservice','Restaurant / bar','Supermarket / dept store','Pharmacy','Souvenir / gifts / crafts','Other (not relevant)']
def dist(la1,lo1,la2,lo2): return 6371000*math.hypot(math.radians(la2-la1),math.radians(lo2-lo1)*math.cos(math.radians(la1)))
a['street']=(a.nom_vial.fillna('').str.upper().str.replace(r'^(CALLE|AVENIDA|EJE VIAL)\s+','',regex=True)).str.strip()
a['year']=a.fecha_alta.str[:4].astype(int)
# OSM match per DENUE relevant outlet (any OSM food/shop POI within 40m with name sim>=70)
osm_c=o[o.key.str.match(r'shop=(convenience|kiosk|supermarket|beverages|confectionery|newsagent|bakery)|amenity=(restaurant|fast_food|cafe|bar|ice_cream|pub)')]
from rapidfuzz import fuzz
def norm(s): return re.sub(r'[^A-Z0-9 ]','',str(s).upper())
osm_match={}
def compat(k,ch):
    if k.startswith('shop=convenience') or k.startswith('shop=supermarket'): return ch in ('Convenience chain / minisuper','Tiendita (abarrotes)','Supermarket / dept store')
    if k in ('shop=kiosk','shop=newsagent'): return ch=='Newsstand / kiosk'
    if k in ('shop=confectionery','shop=beverages','amenity=ice_cream'): return ch in ('Candy, snack & drink shop','Quick foodservice')
    if k=='shop=bakery': return ch in ('Quick foodservice','Candy, snack & drink shop')
    return ch in ('Quick foodservice','Restaurant / bar')
for _,r in osm_c.iterrows():
    if not r['name']: continue
    near=a[a.relevant&(abs(a.lat-r.lat)<0.0005)&(abs(a.lon-r.lon)<0.0005)]
    for i,q in near.iterrows():
        if not compat(r.key,q.channel): continue
        if dist(r.lat,r.lon,q.lat,q.lon)<=50 and fuzz.token_set_ratio(norm(r['name']),norm(q.nom_estab))>=70:
            osm_match[i]=r['name']
a['osm']=[osm_match.get(i,'') for i in a.index]
# illustrative confidence
KW={'Tiendita (abarrotes)':r'ABARROTE|MISCELANEA|TIENDA|REFRESC|DEPOSITO','Candy, snack & drink shop':r'DULCE|CANDY|BOTANA|NIEVE|HELAD|PALETER|AGUA|REFRESC','Newsstand / kiosk':r'PERIOD|REVISTA|PUESTO|VOCEADOR|TABAQ','Quick foodservice':r'TACO|TORTA|CAFE|ANTOJ|JUGO|QUESADILL|TAMAL|POLLO|PIZZA|HOT ?DOG|COMIDA','Restaurant / bar':r'RESTAUR|BAR|CANTINA|FONDA|COMIDA','Convenience chain / minisuper':r'OXXO|ELEVEN|CIRCLE|CIRCULO|EXTRA|TIENDA'}
def conf(r):
    s=0.55; ev=['DENUE activity code '+r.codigo_act]
    kw=KW.get(r.channel)
    if kw and re.search(kw,str(r.nom_estab).upper()): s+=0.1; ev.append('name keyword agrees')
    elif not kw: pass
    else: ev.append('name gives no signal')
    if r.osm: s+=0.2; ev.append('OSM POI matched ("%s")'%r.osm)
    if r.year>=2024: s+=0.1; ev.append('DENUE record updated %d'%r.year)
    elif r.year<=2010: s-=0.15; ev.append('DENUE record from %d, never refreshed'%r.year)
    return round(min(s,0.95),2), ev
cc=a.apply(conf,axis=1); a['conf']=[c[0] for c in cc]; a['ev']=[c[1] for c in cc]
ent=o[o.key=='railway=subway_entrance']
# hex res10
g=a.groupby('h3').agg(units=('id','size'),rel=('relevant','sum'),souv=('channel',lambda c:(c=='Souvenir / gifts / crafts').sum()),semi=('tipoUniEco',lambda s:(s=='Semifijo').sum()),snack=('channel',lambda c:c.isin(CH[:4]).sum()),metro=('metro_m','median'))
g['rel_per100']=(g.rel/g.units*100).round(1)
hexes=[dict(h=c,b=[[round(lo,6),round(la,6)] for la,lo in h3.cell_to_boundary(c)],**{k:(float(v) if isinstance(v,(np.floating,float)) else int(v)) for k,v in r.items()}) for c,r in g.iterrows()]
# whitespace: units>=80 and snack<=2
ws=g[(g.units>=80)].sort_values(['snack','units'],ascending=[True,False]).head(8)
# streets
st=a.groupby('street').agg(units=('id','size'),**{c:('channel',lambda s,c=c:(s==c).sum()) for c in CH})
st=st.sort_values('units',ascending=False).head(14)
# plazas
pl=a[a.nom_CenCom.notna()&(a.nom_CenCom!='SIN NOMBRE')].groupby('nom_CenCom').agg(units=('id','size'),rel=('relevant','sum'),tipo=('tipoCenCom','first'),lat=('lat','median'),lon=('lon','median'),top=('nombre_act',lambda s:s.value_counts().index[0]))
pl=pl.sort_values('units',ascending=False).head(12)
# metro catchment
rel=a[a.relevant]
within=(rel.metro_m<=150).sum()
# chains
dch=a[a.nom_estab.str.upper().str.contains(r'OXXO|7 ELEVEN|CIRCLE K|CIRCULO K',na=False)&~a.nom_estab.str.upper().str.contains('OFICINA')]
och=o[o.brand.isin(['Oxxo','7-Eleven','Circle K'])]
chains=[]
used=set()
for _,r in och.iterrows():
    key={'Oxxo':'OXXO','7-Eleven':'7 ELEVEN','Circle K':'CIRCLE K'}[r.brand]
    cand=[(dist(r.lat,r.lon,q.lat,q.lon),i,q) for i,q in dch[dch.nom_estab.str.upper().str.contains(key)].iterrows()]
    best=min(cand,key=lambda x:x[0]) if cand else None
    if best and best[0]<80: used.add(best[1]); chains.append(dict(status='both',name=best[2].nom_estab,brand=r.brand,lat=r.lat,lon=r.lon,year=int(best[2].year),d=round(best[0])))
    else: chains.append(dict(status='osm_only',name=r.brand+' (OSM)',brand=r.brand,lat=r.lat,lon=r.lon,year=None,d=None))
for i,q in dch.iterrows():
    if i not in used: chains.append(dict(status='denue_only',name=q.nom_estab,brand='',lat=q.lat,lon=q.lon,year=int(q.year),d=None))
cdf=pd.DataFrame(chains)
# duplicates at same coordinate
dup=a.groupby(['lat','lon']).size(); stack=int((dup>=10).sum())
# outlets export
short={c:i for i,c in enumerate(CH)}
pts=[[round(r.lat,6),round(r.lon,6),short[r.channel]] for r in a.itertuples()]
det=[dict(n=r.nom_estab.title()[:60],c=short[r.channel],act=r.nombre_act[:80],s=r.per_ocu,t=r.tipoUniEco,y=int(r.year),p=(r.nom_CenCom.title() if isinstance(r.nom_CenCom,str) else ''),st=r.street.title(),lat=round(r.lat,6),lon=round(r.lon,6),conf=r.conf,ev=r.ev,osm=bool(r.osm),m=int(r.metro_m)) for r in a[a.relevant|(a.channel=='Souvenir / gifts / crafts')].itertuples()]
streets=json.load(open('/mnt/user-data/uploads/nao/area-agent/data/raw/osm_streets_06000.json'))
out=dict(channels=CH,total=len(a),relevant=int(a.relevant.sum()),souv=int((a.channel=='Souvenir / gifts / crafts').sum()),
 ch_counts={c:int((a.channel==c).sum()) for c in CH},ch_semi={c:int(((a.channel==c)&(a.tipoUniEco=='Semifijo')).sum()) for c in CH},
 ch_metro={c:float(a[a.channel==c].metro_m.median()) for c in CH},
 semi_total=int((a.tipoUniEco=='Semifijo').sum()),
 staff=a.per_ocu.value_counts().to_dict(), rel_staff=rel.per_ocu.value_counts().to_dict(),
 rel_year=rel.year.value_counts().sort_index().to_dict(), all_year=a.year.value_counts().sort_index().to_dict(),
 osm_matched=int((rel.osm!='').sum()), within150=int(within), n_entrances=int(len(ent)),
 conf_hist=np.histogram(rel.conf,bins=[0,0.5,0.6,0.7,0.8,0.9,1.0])[0].tolist(),
 hexes=hexes, whitespace=[dict(h=c,**{k:(float(v) if isinstance(v,float) else int(v)) for k,v in r.items()}) for c,r in ws.iterrows()],
 streets_mix=[dict(street=s,**{k:int(v) for k,v in r.items()}) for s,r in st.iterrows()],
 plazas=[dict(name=n.title(),units=int(r.units),rel=int(r.rel),tipo=r.tipo.title(),lat=r.lat,lon=r.lon,top=r.top) for n,r in pl.iterrows()],
 chains=cdf.to_dict('records'), stacked_coords=stack,
 metro=[[round(r.lat,6),round(r.lon,6),r['name']] for _,r in ent.iterrows()],
 boundary=area['boundary'], pts=pts, det=det, roads=streets, cp06000_share=float((a.cp=='06000').mean()))
json.dump(out,open('data.json','w'),default=lambda x: None if x!=x else x, allow_nan=False) if False else None
s=json.dumps(out,default=str).replace('NaN','null'); open('data.json','w').write(s)
print(len(s))
for k in ['total','relevant','souv','semi_total','osm_matched','within150','n_entrances','stacked_coords','cp06000_share']: print(k,out[k])
print(out['ch_counts']); print(out['ch_semi']); print(out['rel_year']); print(out['conf_hist'])
print(cdf.status.value_counts().to_dict(), cdf[cdf.status=='denue_only'].year.value_counts().to_dict())
print(ws.to_string()); print(st.iloc[:,:1].T.to_string()); print(pl[['units','rel','top']].to_string())
