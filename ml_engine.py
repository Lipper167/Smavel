"""Unsupervised country benchmarking from public World Bank indicators."""
import json, math, threading, time, re, csv, logging
from pathlib import Path
import ssl
import certifi
from urllib.error import HTTPError, URLError
from datetime import datetime
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request, urlopen
from urllib.parse import urlencode
import numpy as np
from sklearn.preprocessing import QuantileTransformer
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

BASE = 'https://api.worldbank.org/v2/'
ROOT=Path(__file__).resolve().parent
CACHE=ROOT/'data'/'worldbank_cache.json'
LOG=logging.getLogger('smavel.data')
# (category, indicator, human-readable unit, higher is better)
SITES = json.loads((ROOT/'data'/'heritage.json').read_bytes())
SITE_COUNTS = Counter(code for site in SITES for code in site['iso_codes'] or [])
SNAPSHOT = ROOT/'data'/'worldbank_snapshot.json'

def recommend_sites(country, interests):
    code = country.get('iso2Code')
    sites = [site for site in SITES if code in (site['iso_codes'] or [])]
    if not sites:
        return []
    tags = {'Natural':'nature', 'Cultural':'culture', 'Mixed':'culture nature'}
    docs = [f"{site['name_en']} {site['category']} {tags[site['category']]}" for site in sites]
    vectorizer = TfidfVectorizer(strip_accents='unicode', stop_words='english')
    matrix = vectorizer.fit_transform(docs)
    similarities = cosine_similarity(vectorizer.transform([interests]), matrix)[0]
    order = sorted(range(len(sites)), key=lambda i: (-similarities[i], sites[i]['name_en']))
    return [dict(name=sites[i]['name_en'], category=sites[i]['category'],
                 about=sites[i].get('about',''),
                 url='https://whc.unesco.org/en/list/'+sites[i]['id_no']+'/',
                 similarity=round(float(similarities[i]), 4)) for i in order[:5]]

FEATURES = [
    ('Affordability', 'PPP_RATIO', 'Price level ratio (PPP / exchange rate)', False),
    ('Attractions', 'UNESCO', 'UNESCO World Heritage listings', True),
    ('Public safety', 'VC.IHR.PSRC.P5', 'Intentional homicides per 100,000 residents', False),
    ('Transport', 'LP.LPI.INFR.XQ', 'Trade and transport infrastructure index (1–5)', True),
    ('Healthcare', 'SH.MED.PHYS.ZS', 'Physicians per 1,000 people', True),
    ('Sustainability', 'EG.FEC.RNEW.ZS', 'Renewable energy consumption (%)', True),
    ('Sustainability', 'EN.ATM.PM25.MC.M3', 'Annual PM2.5 exposure (µg/m³)', False),
]
CATEGORIES = {'Attractions':10,'Public safety':10,'Conflict risk':12,'Scams':8,'Affordability':10,'Language access':6,'Transport':10,'Healthcare':10,'Climate & disasters':6,'Visa ease':4,'Accessibility':4,'Sustainability':10}
ALIASES = {'usa':'United States','us':'United States','uk':'United Kingdom','uae':'United Arab Emirates','south korea':'Korea, Rep.','north korea':'Korea, Dem. People’s Rep.','russia':'Russian Federation','egypt':'Egypt, Arab Rep.','iran':'Iran, Islamic Rep.','turkey':'Türkiye','vietnam':'Viet Nam','czech republic':'Czechia'}
class DataError(Exception): pass

PUBLIC_TLS = ssl.create_default_context(cafile=certifi.where())


def get_json(url, params, timeout=4):
    request = Request(url+'?'+urlencode(params), headers={'User-Agent':'SmavelSchoolProject/3.0','Accept':'application/json'})
    for attempt in range(2):
        try:
            with urlopen(request, timeout=timeout, context=PUBLIC_TLS) as response: return json.load(response)
        except (HTTPError,URLError,TimeoutError,OSError,ValueError) as exc:
            if attempt or (isinstance(exc,HTTPError) and exc.code not in (429,500,502,503,504)): raise
            time.sleep(0.5)

def wb_rows(path, **params):
    result = []
    page = 1
    while True:
        query = {'format':'json', **params}
        query.setdefault('per_page',400)
        if page > 1:
            query['page'] = page
        payload = get_json(BASE+path, query)
        if not isinstance(payload, list) or len(payload)!=2 or not isinstance(payload[0],dict):
            raise DataError('Unexpected World Bank response')
        if not isinstance(payload[1], list) or not payload[1]:
            raise DataError('Empty World Bank response')
        result.extend(payload[1])
        if page >= int(payload[0].get('pages',1)): return result
        page += 1
        if page > 20: raise DataError('Unexpected pagination')

def fetch_indicator(code):
    path = 'country/all/indicator/' + code
    if code == 'PPP_RATIO':
        ppp = fetch_indicator('PA.NUS.PPP')
        rates = wb_rows('country/all/indicator/PA.NUS.FCRF', mrnev=3, per_page=1000)
        return price_ratios(ppp, rates)
    try:
        rows = wb_rows(path, mrnev=1)
    except DataError:
        rows = wb_rows(path, date=f'2015:{datetime.now().year}', per_page=5000)
    return observations(rows, code)


def observations(rows, code):
    result = {}
    for row in rows:
        key, value = row.get('countryiso3code'), row.get('value')
        year = str(row.get('date',''))
        if (not key or not re.fullmatch(r'\d{4}', year) or
                row.get('indicator', {}).get('id') != code or
                type(value) not in (int, float) or not math.isfinite(value)):
            continue
        if key not in result or year > result[key]['year']:
            result[key] = {'value':float(value),'year':year}
    return result


def price_ratios(ppp, rates):
    result = {}
    for row in rates:
        key = row.get('countryiso3code')
        rate = row.get('value')
        if (key in ppp and row.get('date') == ppp[key]['year'] and
                row.get('indicator', {}).get('id') == 'PA.NUS.FCRF' and
                type(rate) in (int,float) and math.isfinite(rate) and rate > 0):
            result[key] = dict(year=row['date'], value=ppp[key]['value']/rate)
    return result


def fetch_dataset(previous=None):
    countries = dict(previous['countries']) if previous else {}
    data, failures = {}, []
    with ThreadPoolExecutor(max_workers=7) as pool:
        metadata = pool.submit(wb_rows, 'country')
        futures = {code:pool.submit(fetch_indicator,code) for _,code,_,_ in FEATURES if code != 'UNESCO'}
        try:
            countries.update({r['id']:r for r in metadata.result()
                              if r.get('region',{}).get('value')!='Aggregates'})
        except Exception:
            failures.append('country metadata')
        for code,future in futures.items():
            try:
                series = future.result()
                if len(set(series).intersection(countries)) < 5:
                    raise DataError('Insufficient observations')
                data[code] = series
            except Exception as exc:
                failures.append(code)
                LOG.warning('Indicator %s failed: %s',code,type(exc).__name__)
    if not countries or not data:
        raise DataError('World Bank unavailable')
    return build_dataset(countries,data,failures)


def build_dataset(countries, data, failures=()):
    """Fit empirical quantile transforms independently; missing stays missing."""
    data = dict(data)
    data['UNESCO'] = data.get('UNESCO') or {key:dict(value=SITE_COUNTS[c['iso2Code']],year='2026')
                      for key,c in countries.items() if SITE_COUNTS[c.get('iso2Code')]}
    ranks = {}
    for _,code,_,positive in FEATURES:
        observed = [(key,row['value']) for key,row in data.get(code,{}).items() if key in countries]
        if len(observed)<5: continue
        values = np.array([v for _,v in observed],dtype=float).reshape(-1,1)
        if np.ptp(values)==0: continue
        model = QuantileTransformer(n_quantiles=min(100,len(values)),output_distribution='uniform',random_state=42)
        transformed = model.fit_transform(values).ravel()
        ranks[code] = {key:float(v if positive else 1-v) for (key,_),v in zip(observed,transformed)}
    if not ranks: raise DataError('Not enough observations for country benchmarking.')
    return {'countries':countries,'data':data,'ranks':ranks,'failures':list(failures),'fetched_at':time.time(),'source':'World Bank API'}

_lock=threading.Lock()
_cache=None
_retry_after=0

def read_cache(path=None):
    try:
        raw=json.loads((path or CACHE).read_text(encoding='utf-8'))
        ds=build_dataset(raw['countries'],raw['data'],raw.get('failures',[]))
        ds.update(fetched_at=float(raw['fetched_at']),source='World Bank snapshot' if path else 'World Bank disk cache')
        return ds
    except (OSError,ValueError,KeyError,TypeError,AttributeError,DataError): return None

def write_cache(ds):
    try:
        CACHE.parent.mkdir(parents=True,exist_ok=True)
        tmp=CACHE.with_suffix('.tmp')
        tmp.write_text(json.dumps({k:ds[k] for k in ('countries','data','failures','fetched_at')}),encoding='utf-8')
        tmp.replace(CACHE)
    except OSError: LOG.warning('Could not persist World Bank cache')

def dataset():
    global _cache,_retry_after
    with _lock:
        if _cache is None: _cache=read_cache() or read_cache(SNAPSHOT)
        if _cache and 'snapshot' not in _cache['source'] and time.time()-_cache['fetched_at'] < (300 if _cache['failures'] else 21600): return _cache
        if time.time()<_retry_after:
            if _cache: return _cache
            raise DataError('World Bank unavailable; historical fallback will be used.')
        try:
            fresh=fetch_dataset(_cache)
            if _cache:
                # Preserve earlier real observations if a single indicator request failed.
                merged=dict(_cache['data'])
                for indicator, rows in fresh['data'].items():
                    combined = merged.get(indicator, {}).copy()
                    for key, row in rows.items():
                        if key not in combined or int(row['year']) >= int(combined[key]['year']):
                            combined[key] = row
                    merged[indicator] = combined
                fresh=build_dataset(fresh['countries'],merged,fresh['failures'])
                fresh['source']='World Bank API + cached observations'
            _cache=fresh; write_cache(fresh)
        except Exception as exc:
            LOG.warning('World Bank fetch failed: %s',type(exc).__name__)
            _retry_after=time.time()+120
            if _cache:
                _cache = dict(_cache, source=_cache['source'].split(' (refresh')[0] + ' (refresh failed)')
            if _cache is None: raise DataError('World Bank unavailable; historical fallback will be used.') from exc
            if 'snapshot' not in _cache['source']: _cache['source']='World Bank stale cache'
        return _cache

def offline_analysis(name):
    countries=json.loads((ROOT/'data'/'countries.json').read_text(encoding='utf-8'))
    with (ROOT/'data'/'gapminder_2007.csv').open(encoding='utf-8',newline='') as f: rows=list(csv.DictReader(f))
    for r in rows:
        key=r['iso_alpha']; countries.setdefault(key,{'id':key,'name':r['country']})
    # Match both the metadata and Gapminder names, as well as existing country aliases.
    raw_name=name.strip(); key=None
    for r in rows:
        if normalize(raw_name)==normalize(r['country']): key=r['iso_alpha'];break
    if key is None:
        try: key=resolve_country(raw_name,countries)
        except KeyError:
            alias=ALIASES.get(raw_name.casefold(),raw_name)
            common={'Korea, Rep.':'KOR','Russian Federation':'RUS','Türkiye':'TUR','Egypt, Arab Rep.':'EGY','Viet Nam':'VNM','Iran, Islamic Rep.':'IRN','Czechia':'CZE','United States':'USA','United Kingdom':'GBR','United Arab Emirates':'ARE','Korea, Dem. People’s Rep.':'PRK'}
            key=common.get(alias)
            if key not in countries: raise
    country=countries[key]; codes=[r['iso_alpha'] for r in rows]
    result={'country':country,'scores':{k:None for k in CATEGORIES},'score':None,'coverage':0,'features':[], 'neighbors':[], 'sample_size':0,'silhouette':None,'cluster_size':None,'cluster_count':None,'fetched_at':None,'failed_indicators':[], 'source':'Gapminder historical fallback (2007)','fallback':True}
    if key not in codes:
        result['source']='No measured data available';return result
    fields=[('lifeExp','Life expectancy (years)'),('gdpPercap','GDP per capita (Gapminder historical series)'),('pop','Population')]
    raw=np.array([[float(r[k]) for k,_ in fields] for r in rows]); idx=codes.index(key)
    X=QuantileTransformer(n_quantiles=min(100,len(rows)),output_distribution='uniform',random_state=42).fit_transform(raw)
    nn=NearestNeighbors(n_neighbors=4).fit(X); dist,ind=nn.kneighbors(X[idx:idx+1]);labels=KMeans(n_clusters=3,random_state=42,n_init=10).fit_predict(X)
    result['plot']=cluster_plot(X,labels,[r['country'] for r in rows],idx)
    result.update(features=[{'label':label,'value':float(raw[idx,i]),'year':'2007','score':None,'indicator':k} for i,(k,label) in enumerate(fields)], neighbors=[{'name':rows[int(j)]['country'],'distance':round(float(d),3)} for d,j in zip(dist[0],ind[0]) if int(j)!=idx][:3],sample_size=len(rows),silhouette=round(float(silhouette_score(X,labels)),3),cluster_size=int(np.sum(labels==labels[idx])),cluster_count=3)
    return result

def normalize(s): return re.sub(r'[^\w]+','',s.casefold())

def resolve_country(name,countries):
    original=name.strip(); name=ALIASES.get(original.casefold(),original)
    if not normalize(original): raise KeyError('Empty country')
    for code,r in countries.items():
        if {normalize(name),normalize(original)} & {normalize(code),normalize(r.get('iso2Code','')),normalize(r.get('name',''))}:
            return code
    raise KeyError('Country not found. Try its official World Bank name or ISO country code.')

def cluster_plot(X, labels, names, target):
    # Projection is for display only. K-Means uses the full feature matrix.
    model = PCA(n_components=2)
    points = model.fit_transform(X)
    return dict(variance=round(float(model.explained_variance_ratio_.sum())*100,1),
                target=target, points=[[name,round(float(x),5),round(float(y),5),int(label)]
                                      for name,(x,y),label in zip(names,points,labels)])


def analyze_country(name, ds):
    countries, ranks, raw = ds['countries'],ds['ranks'],ds['data']
    code=resolve_country(name,countries)
    country=countries[code]
    scores={k:None for k in CATEGORIES}; observed=[]; grouped={}
    for category,indicator,label,positive in FEATURES:
        if code not in ranks.get(indicator,{}): continue
        v=ranks[indicator][code]
        grouped.setdefault(category,[]).append(v)
        observed.append({'category':category,'indicator':indicator,'label':label,**raw[indicator][code], 'score':round(v*10,1)})
    for k,values in grouped.items(): scores[k]=round(float(np.mean(values))*10,1)
    covered=sum(CATEGORIES[k] for k,v in scores.items() if v is not None)
    if not covered: raise DataError('No comparable data for this country.')
    # Equal weight per category, including when sustainability has two series.
    # Use integer tenths for consistent half-up rounding in Python and JS.
    points = [round(v*10) for v in scores.values() if v is not None]
    overall = (2*sum(points)+len(points))//(2*len(points)) if len(points)>=4 else None
    # Use only features measured for the requested destination AND candidate countries.
    cols=[f['indicator'] for f in observed]
    eligible=[c for c in countries if all(c in ranks[col] for col in cols)]
    plot=None; neighbors=[]; silhouette=None; cluster_size=None; cluster_count=None
    if len(cols)>=2 and len(eligible)>=5:
        X=np.array([[ranks[col][c] for col in cols] for c in eligible])
        target=eligible.index(code)
        nn=NearestNeighbors(n_neighbors=min(4,len(eligible))).fit(X)
        distances,indices=nn.kneighbors(X[target:target+1])
        neighbors=[{'name':countries[eligible[int(i)]]['name'],'distance':round(float(d),3)} for d,i in zip(distances[0],indices[0]) if int(i)!=target][:3]
        k=min(3,len(np.unique(X,axis=0)))
        if k>=2 and len(eligible)>k:
            labels=KMeans(n_clusters=k,random_state=42,n_init=10).fit_predict(X)
            if 1<len(set(labels))<len(X):
                plot=cluster_plot(X,labels,[countries[c]["name"] for c in eligible],target)
                silhouette=round(float(silhouette_score(X,labels)),3)
                cluster_size=int(np.sum(labels==labels[target])); cluster_count=len(set(labels))
    return {'plot':plot,'country':country,'scores':scores,'score':overall,'coverage':covered,'features':observed,'neighbors':neighbors,'sample_size':len(eligible),'silhouette':silhouette,'cluster_size':cluster_size,'cluster_count':cluster_count,'fetched_at':ds['fetched_at'],'failed_indicators':ds['failures'],'source':ds.get('source','World Bank API'),'fallback':False}

def capital_weather(country):
    try:
        lat,lon=float(country['latitude']),float(country['longitude'])
        if not country.get('capitalCity'): return None
        current=get_json('https://api.open-meteo.com/v1/forecast',{'latitude':lat,'longitude':lon,'current':'temperature_2m,precipitation','timezone':'auto'})['current']
        return f"{country['capitalCity']}: {current['temperature_2m']} °C, precipitation {current['precipitation']} mm ({current['time']} local; Open-Meteo current estimate, not a trip forecast)."
    except Exception: return None
