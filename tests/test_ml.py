import unittest
from unittest.mock import patch, AsyncMock
import os, tempfile
from pathlib import Path
import ml_engine
with patch('dotenv.load_dotenv'):
    import verification
from fastapi.testclient import TestClient
from ml_engine import FEATURES, build_dataset, analyze_country, DataError
import main

class MLTests(unittest.TestCase):
    def setUp(self):
        # Synthetic fixtures only, not shipped as actual country statistics.
        countries={f'C{i}':{'id':f'C{i}','name':f'Country {i}','capitalCity':f'Capital {i}'} for i in range(10)}
        data={code:{c:{'value':float(i+1+j),'year':'2023'} for i,c in enumerate(countries)} for j,(_,code,_,_) in enumerate(FEATURES)}
        self.ds=build_dataset(countries,data)
    def test_scores(self):
        r=analyze_country('Country 0',self.ds)
        self.assertEqual(r['scores']['Affordability'],10)
        self.assertEqual(r['scores']['Healthcare'],0)
        self.assertEqual(r['scores']['Public safety'],10)
        self.assertEqual(r['coverage'],60)
        self.assertTrue(0<=r['score']<=100)
        self.assertEqual(len(r['neighbors']),3)
        self.assertIsNotNone(r['silhouette'])
    def test_sparse_profile(self):
        for _,indicator,_,_ in FEATURES[1:]:
            self.ds['ranks'][indicator].pop('C0')
        self.assertIsNone(analyze_country('C0',self.ds)['score'])

    def test_equal_categories(self):
        ds = ml_engine.read_cache(ml_engine.SNAPSHOT)
        for code in ('USA','ISR','JPN','IND'):
            result = analyze_country(code,ds)
            values = [round(v*10) for v in result['scores'].values() if v is not None]
            self.assertEqual(result['score'],int(sum(values)/len(values)+0.5))

    def test_missing(self):
        del self.ds['ranks'][FEATURES[0][1]]['C0']
        r=analyze_country('C0',self.ds)
        self.assertIsNone(r['scores']['Affordability'])
        self.assertEqual(r['coverage'],50)
    def test_api(self):
        self.addCleanup(patch.stopall)
        patch('main.verify',new=AsyncMock(return_value=([],[],[],[]))).start()
        with patch('main.dataset',return_value=self.ds), patch('main.capital_weather',return_value=None):
            client=TestClient(main.app)
            self.assertEqual(client.get('/health').status_code,200)
            self.assertEqual(client.get('/').status_code,200)
            r=client.post('/api/analyze',json={'country':'Country 2'})
            self.assertEqual(r.status_code,200)
            self.assertEqual(len(r.json()['category_scores']),12)
            self.assertEqual(client.post('/api/analyze',json={'country':'Unknown'}).status_code,404)
        with patch('main.dataset',side_effect=DataError('Offline')), patch('main.capital_weather',return_value=None):
            r=TestClient(main.app).post('/api/analyze',json={'country':'Japan'})
            self.assertEqual(r.status_code,200)
            self.assertIsNone(r.json()['score'])
            self.assertEqual(r.json()['ml']['sample_size'],142)
            self.assertIsNotNone(r.json()['ml']['silhouette'])
            self.assertTrue(all(v is None for v in r.json()['category_scores'].values()))
    def test_disk_cache(self):
        with tempfile.TemporaryDirectory() as td, patch.object(ml_engine,'CACHE',Path(td)/'cache.json'):
            ml_engine.write_cache(self.ds)
            result=ml_engine.read_cache()
            self.assertEqual(result['source'],'World Bank disk cache')
            self.assertEqual(analyze_country('Country 2',result)['score'],analyze_country('Country 2',self.ds)['score'])
    def test_review_does_not_change_scores(self):
        reviews=[{'provider':'groq','status':'ok','model':'mock'}]
        places=[{'name':'Example place','reason':'AI suggestion; not independently verified.'}]
        with patch('main.dataset',return_value=self.ds), patch('main.capital_weather',return_value=None), patch('main.verify',new=AsyncMock(return_value=(reviews,places,['Test review'],[]))):
            data=TestClient(main.app).post('/api/analyze',json={'country':'Country 2'}).json()
            self.assertEqual(data['score'],analyze_country('Country 2',self.ds)['score'])
            self.assertEqual(data['cities'],places)
            self.assertEqual(data['verification_notes'],['Test review'])
    def test_provider_agreement(self):
        import asyncio
        def mock(prompt):return 'mock',{'cities':[{'name':'Kyoto','reason':'Historic city'}],'review_notes':['Historical data only']}
        with patch('verification.configured',return_value=[('groq',mock),('openrouter',mock)]):
            providers,places,notes,tips=asyncio.run(verification.verify('Japan',[],'history','May','budget'))
            self.assertEqual(len(providers),2)
            self.assertEqual(len(places),1)
            self.assertEqual(len(places[0]['providers']),2)
            self.assertIn('Not independently verified',places[0]['reason'])

    def test_snapshot(self):
        ds = ml_engine.read_cache(ml_engine.SNAPSHOT)
        for name in ('India','Japan','USA','France'):
            result = analyze_country(name,ds)
            self.assertIsNotNone(result['silhouette'])
            self.assertIsNotNone(result['scores']['Affordability'])
            self.assertIsNone(result['scores']['Scams'])
            self.assertEqual(result['coverage'],60)
        sites = ml_engine.recommend_sites(ds['countries']['IND'],'Taj Mahal')
        self.assertEqual(sites[0]['name'],'Taj Mahal')
        self.assertGreater(sites[0]['similarity'],0)
        self.assertFalse(any(x['similarity'] for x in ml_engine.recommend_sites(ds['countries']['IND'],'zzz')))

    def test_offline_snapshot(self):
        with patch.object(ml_engine,'_cache',None), patch.object(ml_engine,'_retry_after',0), patch.object(ml_engine,'CACHE',Path('absent.json')), patch.object(ml_engine,'fetch_dataset',side_effect=OSError):
            self.assertIn('snapshot',ml_engine.dataset()['source'])

    def test_review_adapters(self):
        reply = {'choices':[{'message':{'content':'{"review_notes":["Check dates"]}'}}]}
        models = {'data':[{'id':'llama-3.3-70b'}], 'result':[{'name':'@cf/meta/llama-3.3-70b'}]}
        with patch.dict(os.environ, {'CLOUDFLARE_ACCOUNT_ID':'mock'}, clear=True), patch.object(verification,'get_json',return_value=models), patch.object(verification,'request_json',return_value=reply):
            for adapter in (verification.groq,verification.openrouter,verification.cloudflare):
                _, review = adapter('test')
                self.assertEqual(review['review_notes'],['Check dates'])

    def test_transient_retry(self):
        from io import BytesIO
        with patch.object(ml_engine,'urlopen',side_effect=[TimeoutError(),BytesIO(b'[1]')]) as get:
            self.assertEqual(ml_engine.get_json('https://example.org',{}),[1])
            self.assertEqual(get.call_count,2)

    def test_switch_destinations(self):
        ds = ml_engine.read_cache(ml_engine.SNAPSHOT)
        with patch('main.dataset',return_value=ds), patch('main.capital_weather',return_value=None), patch('main.verify',new=AsyncMock(return_value=([],[],[],[]))):
            client = TestClient(main.app)
            reports = [client.post('/api/analyze',json={'country':c}).json()
                       for c in ('India','Japan','IND')]
        self.assertEqual([r['code'] for r in reports], ['IND','JPN','IND'])
        self.assertNotEqual(reports[0]['category_scores'], reports[1]['category_scores'])
        self.assertEqual(reports[0]['category_scores'], reports[2]['category_scores'])
        self.assertNotEqual(reports[0]['attractions'], reports[1]['attractions'])

    def test_partial_refresh(self):
        previous = ml_engine.read_cache(ml_engine.SNAPSHOT)
        indicator = 'VC.IHR.PSRC.P5'
        partial = build_dataset(previous['countries'],{indicator:previous['data'][indicator]},['PPP_RATIO'])
        partial['data'][indicator] = {'IND': {'value':999,'year':'1990'}}
        with patch.object(ml_engine,'_cache',previous), patch.object(ml_engine,'_retry_after',0), patch.object(ml_engine,'write_cache'), patch.object(ml_engine,'fetch_dataset',return_value=partial):
            result = analyze_country('India',ml_engine.dataset())
            self.assertEqual(ml_engine.dataset()['data'][indicator]['IND'],previous['data'][indicator]['IND'])
            self.assertEqual(result['coverage'],60)
            self.assertIn('PPP_RATIO',result['failed_indicators'])

    def test_budget_estimates(self):
        for bad in (None,[],[1],[40,10],[False,10],[0,5],['5',20],[1,float('inf')]):
            self.assertIsNone(verification.budget_range(bad))
        def reviewer(prompt):
            return 'mock',{'review_notes':['Check local prices'],'daily_budget_usd':[35,65]}
        with patch('main.dataset',return_value=self.ds), patch('main.capital_weather',return_value=None), patch('verification.configured',return_value=[('mock',reviewer)]):
            result=TestClient(main.app).post('/api/analyze',json={'country':'Country 2'}).json()
            self.assertEqual(result['daily_budget_usd'],[35,65])
            self.assertEqual(result['budget_providers'],['mock'])

    def test_invalid_payload(self):
        with patch('ml_engine.get_json',side_effect=[ [{'message':[]}], [{'pages':1},[{'id':'ok'}]] ]):
            self.assertRaises(DataError,ml_engine.wb_rows,'country')
            self.assertEqual(ml_engine.wb_rows('country'),[{'id':'ok'}])

if __name__=='__main__': unittest.main()
