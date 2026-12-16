import unittest
from datetime import date, timedelta
from unittest.mock import patch

from fastapi.testclient import TestClient
from fastapi import FastAPI

import insights
from ml_engine import analyze_country, read_cache, SNAPSHOT


class InsightsTests(unittest.TestCase):
    def setUp(self):
        app = FastAPI()
        app.include_router(insights.router)
        self.client = TestClient(app)

    def test_country_map(self):
        places = self.client.get('/api/map').json()
        self.assertGreater(len(places), 180)
        self.assertTrue(any(row['capital']=='New Delhi' for row in places))
        self.assertEqual(self.client.get('/explore/main.py').status_code,404)
        self.assertEqual(self.client.get('/api/environment/ZZZ').status_code,404)

    def test_monthly(self):
        start = date(2021,1,1)
        n = (date(2026,1,1)-start).days
        daily = dict(time=[(start+timedelta(days=i)).isoformat() for i in range(n)],
                     temperature_2m_mean=[22]*n, precipitation_sum=[1]*n)
        months = insights.monthly(daily,2025)
        self.assertEqual(len(months),12)
        self.assertEqual(months[1]['rain'],28.2)
        daily['precipitation_sum'][0]=None
        self.assertEqual(len(insights.monthly(daily,2025)),11)

    def test_weather_failure_keeps_air(self):
        with patch('insights.history',side_effect=TimeoutError), patch('insights.air',return_value={'aqi':0}):
            data = self.client.get('/api/environment/IND').json()
            self.assertEqual(data['months'],[])
            self.assertEqual(data['air']['aqi'],0)

    def test_plot_matches_model(self):
        result = analyze_country('Japan',read_cache(SNAPSHOT))
        plot = result['plot']
        self.assertEqual(len(plot['points']),result['sample_size'])
        self.assertEqual(plot['points'][plot['target']][0],'Japan')
        self.assertEqual(len(set(point[3] for point in plot['points'])),result['cluster_count'])
        self.assertTrue(0<plot['variance']<=100)
