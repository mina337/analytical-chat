import pandas as pd, json, h3, math, re
from rapidfuzz import fuzz
from shapely.geometry import MultiPoint, Point
D='/mnt/user-data/uploads/nao/area-agent/data/raw/'
d=pd.read_csv(D+'denue_06000_bbox.csv',dtype=str)
d['lat']=d.latitud.astype(float); d['lon']=d.longitud.astype(float)
d['cp']=d.cod_postal.str.strip().str.zfill(5)
d['h9']=[h3.latlng_to_cell(la,lo,9) for la,lo in zip(d.lat,d.lon)]
dom=d.groupby('h9').cp.agg(lambda s:(s=='06000').mean()); cnt=d.groupby('h9').size()
cells=[c for c in dom.index if dom[c]>=0.5 and cnt[c]>=20]
a=d[d.h9.isin(cells)].copy()
import shapely.geometry as sg, shapely.ops as so
polys=[sg.Polygon([(lo,la) for la,lo in h3.cell_to_boundary(c)]) for c in cells]
hull=so.unary_union(polys)
json.dump({'cells':cells,'boundary':sg.mapping(hull)},open('area.json','w'))
print('cells',len(cells),'units',len(a),'share06000',(a.cp=='06000').mean())
def chan(r):
    c=r.codigo_act; n=r.nombre_act.lower(); nm=str(r.nom_estab).upper()
    if re.search(r'\bOXXO\b|7[ -]?ELEVEN|CIRCLE K|CIRCULO K|\bEXTRA\b|KIOSKO|SUPER CITY|BODEGA AURRERA EXPRESS|MI TIENDITA',nm) or c=='462112': return 'Convenience chain / minisuper'
    if c=='461110': return 'Tiendita (abarrotes)'
    if c in('461160','461213','461170','461190'): return 'Candy, snack & drink shop'
    if c in('465313','461220'): return 'Newsstand / kiosk'
    if c in('722513','722514','722515','722516','722517','722518','722519','722330'): return 'Quick foodservice'
    if c in('722511','722512','722412','722411'): return 'Restaurant / bar'
    if c.startswith('4621'): return 'Supermarket / dept store'
    if c=='464111' or c=='464112': return 'Pharmacy'
    if 'regalos' in n or 'artesan' in n or 'disfraces' in n: return 'Souvenir / gifts / crafts'
    return 'Other (not relevant)'
a['channel']=a.apply(chan,axis=1)
REL=['Tiendita (abarrotes)','Convenience chain / minisuper','Candy, snack & drink shop','Newsstand / kiosk','Quick foodservice','Restaurant / bar','Supermarket / dept store']
a['relevant']=a.channel.isin(REL)
a['h3']=[h3.latlng_to_cell(la,lo,10) for la,lo in zip(a.lat,a.lon)]
# OSM
o=pd.DataFrame(json.load(open(D+'osm_06000.json')))
o=o.dropna(subset=['lat'])
o['in']=[hull.contains(Point(x,y)) for x,y in zip(o.lon,o.lat)]
o=o[o['in']]
def okey(t):
    for k in ('shop','amenity','tourism','railway','highway','public_transport'):
        if k in t: return k+'='+t[k]
    return 'other'
o['key']=o.tags.apply(okey); o['name']=o.tags.apply(lambda t:t.get('name','')); o['brand']=o.tags.apply(lambda t:t.get('brand',''))
metro=o[o.key.isin(['railway=subway_entrance','railway=station'])]
def dist(la1,lo1,la2,lo2):
    return 6371000*math.hypot(math.radians(la2-la1),math.radians(lo2-lo1)*math.cos(math.radians(la1)))
ent=o[o.key=='railway=subway_entrance'][['lat','lon','name']].values.tolist()
a['metro_m']=[min(dist(la,lo,e[0],e[1]) for e in ent) if ent else None for la,lo in zip(a.lat,a.lon)]
# matching OSM food/shop POIs to DENUE
osm_c=o[o.key.str.match(r'shop=(convenience|kiosk|supermarket|beverages|confectionery|newsagent|bakery)|amenity=(restaurant|fast_food|cafe|bar|ice_cream|pub|marketplace)')].copy()
rel=a[a.relevant]
def norm(s): return re.sub(r'[^A-Z0-9 ]','',str(s).upper().replace('Á','A').replace('É','E').replace('Í','I').replace('Ó','O').replace('Ú','U'))
matches=[]
for _,r in osm_c.iterrows():
    best=None
    near=rel[(abs(rel.lat-r.lat)<0.0006)&(abs(rel.lon-r.lon)<0.0006)]
    for _,q in near.iterrows():
        dm=dist(r.lat,r.lon,q.lat,q.lon)
        if dm>60: continue
        sc=fuzz.token_set_ratio(norm(r['name']),norm(q.nom_estab)) if r['name'] else 0
        if best is None or sc>best[0]: best=(sc,dm,q.id,q.nom_estab,q.channel)
    matches.append(dict(osm=r['id'],osm_name=r['name'],osm_key=r.key,lat=r.lat,lon=r.lon,score=best[0] if best else None,dist=round(best[1]) if best else None,denue_id=best[2] if best else None,denue_name=best[3] if best else None,denue_channel=best[4] if best else None))
m=pd.DataFrame(matches)
m['status']=m.apply(lambda x:'matched' if x.score is not None and x.score>=70 else ('nearby, name differs' if x.score is not None else 'OSM only'),axis=1)
a.to_pickle('a.pkl'); o.to_pickle('o.pkl'); m.to_pickle('m.pkl')
print(a.channel.value_counts().to_string()); print('relevant',a.relevant.sum())
print(m.status.value_counts()); print(m.osm_key.value_counts().head(10))
print('metro entrances',len(ent), metro.name.value_counts().head(12).to_string())
print(a.groupby('channel').metro_m.median().round())
print(o.brand.value_counts().head(15))
