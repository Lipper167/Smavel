"""On-demand geography and capital climate data. No reviewer credentials required."""
import asyncio
import calendar
import json
import math
import time
from datetime import date
from functools import lru_cache
from statistics import mean

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from ml_engine import ROOT, SNAPSHOT, get_json

router = APIRouter()
COUNTRIES = json.loads(SNAPSHOT.read_bytes())['countries']


@router.get('/explore/{asset}')
def static_asset(asset: str):
    if asset not in {'land.svg', 'explore.js', 'explore.css'}:
        raise HTTPException(404)
    return FileResponse(ROOT/'static'/asset)


def location(row):
    try:
        lat, lon = float(row['latitude']), float(row['longitude'])
    except (TypeError, ValueError, KeyError):
        return None
    if row.get('capitalCity') and -90 <= lat <= 90 and -180 <= lon <= 180:
        return dict(latitude=lat, longitude=lon)


@router.get('/api/map')
def capitals():
    return [dict(code=code, name=row['name'], capital=row['capitalCity'], **coords)
            for code,row in COUNTRIES.items() if (coords := location(row))]


def valid(value):
    return type(value) in (int,float) and math.isfinite(value)


def monthly(daily, end):
    """Use complete month observations for each of five full calendar years."""
    by_date = dict(zip(daily['time'], zip(daily['temperature_2m_mean'],daily['precipitation_sum'])))
    months = []
    for month in range(1,13):
        temps, rainfall = [], []
        for year in range(end-4,end+1):
            days = calendar.monthrange(year,month)[1]
            rows = [by_date.get(date(year,month,i).isoformat(),(None,None)) for i in range(1,days+1)]
            if all(valid(t) and valid(r) and r >= 0 for t,r in rows):
                temps.append(mean(t for t,_ in rows))
                rainfall.append(sum(r for _,r in rows))
        if len(temps)==5:
            months.append(dict(month=month, temperature=round(mean(temps),1), rain=round(mean(rainfall),1)))
    return months


@lru_cache(maxsize=256)
def history(code,end):
    data = get_json('https://archive-api.open-meteo.com/v1/archive', {
        **location(COUNTRIES[code]), 'start_date':f'{end-4}-01-01', 'end_date':f'{end}-12-31',
        'daily':'temperature_2m_mean,precipitation_sum','timezone':'auto'}, timeout=12)
    rows = monthly(data['daily'],end)
    if len(rows)!=12:
        raise ValueError('Incomplete history')
    return rows


@lru_cache(maxsize=256)
def air(code,hour):
    data = get_json('https://air-quality-api.open-meteo.com/v1/air-quality', {
        **location(COUNTRIES[code]), 'current':'us_aqi,pm2_5', 'timezone':'auto'})['current']
    if not valid(data.get('us_aqi')) or data['us_aqi'] < 0:
        raise ValueError('Missing AQI')
    pm = data.get('pm2_5')
    return dict(aqi=data['us_aqi'], pm=pm if valid(pm) and pm>=0 else None, time=data['time'])


@router.get('/api/environment/{code}')
async def environment(code: str):
    row = COUNTRIES.get(code)
    if not row or not location(row):
        raise HTTPException(404,'No capital coordinates')
    today = date.today()
    end = today.year - (2 if today.month==1 and today.day<10 else 1)
    climate, current = await asyncio.gather(
        asyncio.to_thread(history,code,end), asyncio.to_thread(air,code,int(time.time()//3600)),
        return_exceptions=True)
    return dict(capital=row['capitalCity'], start=end-4, end=end,
                months=climate if isinstance(climate,list) else [],
                air=current if isinstance(current,dict) else None)
