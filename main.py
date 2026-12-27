from pathlib import Path
import asyncio, json
from statistics import median
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from ml_engine import CATEGORIES, DataError, dataset, analyze_country, capital_weather, offline_analysis, recommend_sites, ROOT
from ml_engine import get_json
from verification import configured, verify
from insights import router as insights_router

BASE=Path(__file__).resolve().parent
# Country pages from https://www.gov.uk/api/content/foreign-travel-advice
ADVICE_PATHS = json.loads((BASE/'data'/'advice_paths.json').read_bytes())
app=FastAPI(title='Smavel Scikit-learn API',docs_url='/docs')
app.include_router(insights_router)
class Request(BaseModel):
    country:str=Field(min_length=2,max_length=80)
    nationality:str=Field(default='Indian',max_length=80)
    budget:str=Field(default='mid-range',max_length=40)
    month:str=Field(default='flexible',max_length=40)
    interests:str=Field(default='culture, nature',max_length=150)
@app.get('/')
def home(): return FileResponse(BASE/'static'/'index.html')
@app.get('/api/countries')
def country_names():
    countries = json.loads((ROOT/'data'/'worldbank_snapshot.json').read_bytes())['countries']
    return sorted(c['name'] for c in countries.values())

@app.get('/health')
def health(): return {'status':'ok','configured_providers':['scikit-learn']+[name for name,_ in configured()],'api_key_configured':bool(configured()),'note':'AI reviewers are optional and never set scores.'}
@app.get('/api/models')
def models(): return {'configured_providers':health()['configured_providers'],'models':{'scikit-learn':'QuantileTransformer, NearestNeighbors, KMeans'}}
@app.get('/api/advice/{code}')
def advice(code: str):
    path = ADVICE_PATHS.get(code.upper())
    if not path:
        raise HTTPException(404, 'No advisory page mapped')
    try:
        page = get_json('https://www.gov.uk/api/content'+path, {}, timeout=4)
        alerts = page['details']['alert_status']
        if page['base_path'] != path or not isinstance(alerts,list):
            raise ValueError
        return dict(alerts=alerts, updated=page['public_updated_at'], title=page['title'])
    except Exception as exc:
        raise HTTPException(503, 'Advisory unavailable') from exc

@app.post('/api/analyze')
async def analyze(req:Request):
    try: result=await asyncio.to_thread(lambda:analyze_country(req.country,dataset()))
    except (KeyError,DataError):
        try: result=await asyncio.to_thread(offline_analysis,req.country)
        except KeyError as exc: raise HTTPException(404,'Country not found in the public or fallback dataset.') from exc
    country=result['country']; scores=result['scores']; features=result['features']; name=country['name']; capital=country.get('capitalCity')
    weather_task=asyncio.to_thread(capital_weather,country)
    weather,attractions,(reviews,places,review_notes,review_tips)=await asyncio.gather(weather_task,asyncio.to_thread(recommend_sites,country,req.interests),verify(name,[] if result.get('fallback') else features,req.interests,req.month,req.budget))
    estimates = [r for r in reviews if r['status']=='ok' and r.get('daily_budget_usd')]
    daily_budget = [median(r['daily_budget_usd'][i] for r in estimates) for i in (0,1)] if estimates else None
    coverage=result['coverage']; matched=sum(v is not None for v in scores.values())
    highlights=[f"{f['label']}: {f['value']:.4g} ({f['year']})" for f in features]
    highlights.append(weather or 'Open-Meteo weather unavailable for this capital.')
    if result['neighbors']: highlights.append('Similar measured profiles: '+', '.join(n['name'] for n in result['neighbors']))
    base_cities=[{'name':capital,'reason':'Capital listed in country metadata; check official tourism resources.'}] if capital else []
    cities=places or base_cities
    fallback=result.get('fallback',False)
    summary=(f"{result['source']}: no current World Bank benchmark is available. Historical clustering is shown if data exists; it is not a travel rating." if fallback else f"{result['source']} and UNESCO listings support {matched} of 12 categories ({coverage}% of original weight). Scores describe relative indicator rankings, not travel quality or personal safety.")
    if not fallback:
        years = [int(f['year']) for f in features]
        summary = f"{name} · Observation years {min(years)}–{max(years)}. " + summary
        labels = {'Public safety':'Historical homicide rate (lower ranks better)',
                  'Attractions':'Heritage listings','Transport':'Transport infrastructure',
                  'Healthcare':'Physician availability'}
        ranked = sorted((v,labels.get(k,k)) for k,v in scores.items() if v is not None)
        if ranked[-1][0] != ranked[0][0]:
            summary += f" Highest relative score · {ranked[-1][1]} {ranked[-1][0]}/10. Lowest · {ranked[0][1]} {ranked[0][0]}/10."
        if matched < 4:
            summary += " Overall score withheld because fewer than four categories have data."
        if result['failed_indicators']:
            summary += " Refresh incomplete. Cached or missing data for " + ", ".join(result['failed_indicators']) + "."
    else:
        summary = f"{name} · No current benchmark available. Historical data is excluded from trip guidance."
        highlights = [weather] if weather else []
    reasons = {
        'Conflict risk':'Check a current advisory for the specific regions on your itinerary.',
        'Scams':f'Check visitor warnings for {name}. Comparable fraud rates are unavailable.',
        'Language access':'Language needs vary by traveller. Check translation and signage at planned stops.',
        'Climate & disasters':'Current weather cannot establish seasonal hazards. Check local alerts for your dates.',
        'Visa ease':f'Confirm entry rules for your passport before visiting {name}. Document readiness does not establish eligibility.',
        'Accessibility':'Access varies by venue. Confirm your route and facilities before visiting.',
    }
    if weather:
        reasons['Climate & disasters'] = weather + ' Seasonal hazards remain unknown.'
    evidence = {}
    for category in scores:
        entries = [f"{f['label']}: {f['value']:.4g} ({f['year']})" for f in features if f.get('category') == category]
        evidence[category] = ', '.join(entries) or reasons.get(category, 'No comparable observation for this destination.')
    advice_path = ADVICE_PATHS.get(country.get('id'))
    return {'country':name,'code':country.get('id'),'advice_path':advice_path,'attractions':attractions,'evidence':evidence,'summary':summary,
        'recommendation':weather or (f"Capital of {name} · {capital}" if capital else f"Check local conditions in {name}."),
        'warning':'Historical homicide rates cannot predict visitor safety. Heritage site counts measure listed sites only. Check local advisories and opening conditions.',
        'cities':cities,'verification_notes':review_notes,'ai_travel_tips':review_tips,
        'highlights':highlights,'precautions':['Check official travel advisories and entry requirements before planning.','Check local transport accessibility and healthcare arrangements.'],
        'travel_tips':[f'Your budget style: {req.budget}. Compare actual accommodation and transport prices separately.',f'Planned month: {req.month}. Current weather is not a forecast for that month.',f'Interests: {req.interests}. Interests guide UNESCO site matching.','Consider lower-impact transport and respect local communities.'],
        'daily_budget_usd':daily_budget,'budget_providers':[r['provider'] for r in estimates],
        'visa_note':f'Check official embassy or immigration guidance for your stated nationality ({req.nationality}). Use the checklist below.',
        'sources_to_check':['UNESCO World Heritage List (2026) - https://data.unesco.org/explore/dataset/whc001/','World Bank Indicators — https://data.worldbank.org/','Open-Meteo — https://open-meteo.com/','Gapminder historical dataset — https://www.gapminder.org/data/ (fallback only)','Destination embassy and official tourism authority'],
        'category_scores':scores,'score':result['score'],'weights':CATEGORIES,'successful_providers':sum(r['status']=='ok' for r in reviews),
        'providers':[{'provider':'scikit-learn','status':'ok' if features else 'unavailable','score':result['score'],'model':'QuantileTransformer + NearestNeighbors + KMeans'}]+reviews,
        'ml':{k:v for k,v in result.items() if k not in ('country','scores','score')},
        'disclaimer':'Historical country-level proxies; score weights are renormalized over available categories. Missing values are not zeros. This is unsupervised benchmarking, not a validated travel suitability prediction; interests change site ranking only. AI reviewer agreement is not independent factual verification. AI suggestions do not change any scores. Historical fallback data is from 2007 and does not produce travel ratings. Different coverage makes aggregate comparisons imperfect.'}
