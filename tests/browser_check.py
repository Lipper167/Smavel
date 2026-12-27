"""Run from the project root with python -m tests.browser_check."""
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urlsplit
from fastapi.testclient import TestClient
from playwright.sync_api import sync_playwright

with patch('dotenv.load_dotenv'):
    import main
    import ml_engine


def handle(route):
    request = route.request
    url = urlsplit(request.url)
    if url.path.startswith('/api/advice/'):
        return route.fulfill(json={'title':url.path.split('/')[-1],'updated':'2026-01-01','alerts':[]})
    if url.path.startswith('/api/environment/'):
        return route.fulfill(json={'capital':'New Delhi','start':2021,'end':2025,
            'air':{'aqi':70,'pm':17,'time':'2026-04-20T14:00'},
            'months':[dict(month=i,temperature=20+i,rain=10) for i in range(1,13)]})
    if url.hostname == 'en.wikipedia.org':
        return route.fulfill(json={'coordinates':{'lat':27,'lon':78}, 'extract':'City overview',
                                   'thumbnail':{'source':'https://upload.wikimedia.org/photo.svg'}},
                             headers={'Access-Control-Allow-Origin':'*'})
    if url.hostname == 'upload.wikimedia.org':
        return route.fulfill(content_type='image/svg+xml',body='<svg xmlns="http://www.w3.org/2000/svg" width="50" height="50"/>')
    if url.hostname != 'smavel.test':
        return route.abort()
    response = client.request(request.method, url.path, content=request.post_data,
                              headers={'content-type':'application/json'})
    route.fulfill(status=response.status_code, body=response.content,
                  content_type=response.headers['content-type'])


with sync_playwright() as pw, TestClient(main.app) as client, \
        patch('verification.configured', return_value=[]), \
        patch('main.dataset', return_value=ml_engine.read_cache(ml_engine.SNAPSHOT)), \
        patch('main.capital_weather', return_value=None):
    edge = Path('C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe')
    browser = pw.chromium.launch(executable_path=str(edge) if edge.exists() else None)
    page = browser.new_page()
    errors = []
    page.on('pageerror', lambda error: errors.append(str(error)))
    page.set_default_timeout(7000)
    page.route('**/*', handle)
    page.goto('http://smavel.test/')
    assert page.locator('#search').bounding_box()['y'] < page.locator('#ai-heading').bounding_box()['y']
    assert not page.locator('#method').evaluate('e=>e.open')
    page.click('#method summary')
    assert page.locator('#method .how-cols').first.is_visible()
    page.click('#method summary')
    page.click('#theme')
    assert page.locator('html.dark').count()==1
    page.click('#explore summary')
    page.wait_for_selector('#world circle')
    page.select_option('#map-select','India')
    page.click('#map-use')
    assert page.input_value('[name=country]')=='India'
    page.click('#explore summary')
    for country in ['India', 'Japan']:
        page.fill('[name=country]', country)
        assert not page.locator('#result').is_visible()
        page.fill('[name=interests]', 'Taj Mahal')
        page.click('#go')
        page.wait_for_function("c=>document.getElementById('country').textContent===c", arg=country)
        page.wait_for_function("code=>document.getElementById('official-advice').textContent.includes(code)",arg='IND' if country=='India' else 'JPN')
        assert page.locator('#metrics .metric').count() == 12
        assert page.locator('#metrics .bar').count() == 6
        ratings = page.locator('#metrics select[data-factor]')
        assert ratings.count() == 6 and all(not item.input_value() for item in ratings.all())
        assert page.locator('#prio input:enabled').count() == 12
        assert '6 more' in page.inner_text('#fit-score')
        assert ('IND' if country=='India' else 'JPN') in page.inner_text('#regional-warning')
        if country == 'India':
            original = page.inner_text('#score')
            for rating in ratings.all():
                rating.select_option('0')
            assert 'across 12 factors' in page.inner_text('#fit-score')
            low = page.inner_text('#fit-score')
            for rating in ratings.all():
                rating.select_option('10')
            assert low != page.inner_text('#fit-score')
            assert original == page.inner_text('#score')
            ratings.first.select_option('')
            assert 'pending' in page.inner_text('#fit-score')
            ratings.first.select_option('8')
        assert country in page.inner_text('#model-title')
        assert 'clusters' in page.inner_text('#group-result')
        assert page.locator('.model-source a').is_visible()
        for index,link in enumerate(page.locator('.model-steps a').all()):
            link.click()
            assert link.get_attribute('aria-current') == 'true'
            assert page.locator('#method-data > div').count() == 3
            assert country in page.inner_text('#model-detail')
            href = page.locator('#method-source').get_attribute('href')
            assert 'github.com/Lipper167/Smavel/blob/' in href and 'ml_engine.py#L' in href
            start,end = href.split('#L')[1].split('-L')
            lines = Path('ml_engine.py').read_text(encoding='utf-8').splitlines()
            method = ['QuantileTransformer','NearestNeighbors','KMeans'][index]
            assert method in link.inner_text() and method in page.inner_text('#method-source')
            assert method in '\n'.join(lines[int(start)-1:int(end)])
        if country == 'India':
            page.click('#save-place')
            assert page.inner_text('#saved-count')=='(1)'
            page.click('#model-chart')
            assert page.locator('#projection').is_visible()
            assert page.locator('#projection circle').count()>=5
            page.click('#ml-card .section-toggle')
            page.get_by_role('button',name='Explore seasonal weather').click()
            page.wait_for_selector('#months .mini-bar')
            assert 'February' in page.inner_text('#best-month')
            assert '70' in page.inner_text('#conditions')
            page.click('#season summary')
            page.click('#carbon summary')
            page.fill('#distance','100')
            assert '3.55' in page.inner_text('#emissions')
            page.click('#carbon summary')
            page.click('#planning .section-toggle')
            page.click('#plan-link')
            assert page.locator('#currency').is_visible()
            page.fill('#stay-cost','50')
            page.fill('#food-cost','10')
            page.fill('#trip-days','3')
            page.fill('#travellers','2')
            assert '360' in page.inner_text('#plan-total')
            page.click('#budget-check summary')
            page.fill('#trip-limit','330')
            assert 'Fill all four' in page.inner_text('#budget-diff')
            page.fill('#ride-cost','0')
            page.fill('#activity-cost','0')
            assert 'over budget' in page.inner_text('#budget-diff')
            page.locator('#fixed-costs input').first.check()
            page.fill('#trip-limit','290')
            assert 'Fixed costs' in page.inner_text('#budget-diff')
            page.fill('#trip-limit','330')
            page.click('#apply-target')
            assert float(page.input_value('#stay-cost'))==50
            assert float(page.input_value('#food-cost'))==5
            assert 'matches' in page.inner_text('#budget-diff')
            page.fill('#food-cost','10')
            page.fill('#trip-limit','400')
            assert 'left in your budget' in page.inner_text('#budget-diff')
            page.evaluate('rates={INR:80}')
            page.select_option('#currency','INR')
            assert float(page.input_value('#trip-limit'))==32000
            assert float(page.input_value('#stay-cost'))==4000
            assert '28,800' in page.inner_text('#plan-total')
            page.evaluate("lastBudget=[10,20];budgetSources=['mock'];renderBudget()")
            assert 'unverified' in page.inner_text('#budget')
            assert '800' in page.inner_text('#budget')
            assert page.locator('#sites button').first.inner_text() == 'Taj Mahal'
            assert page.locator('#suggestions').evaluate('e=>e.scrollHeight>e.clientHeight')
            assert page.locator('#metrics .planning').count() == 6
            for label in ['Scams /','Accessibility /','Climate & disasters /','Conflict risk /','Language access /']:
                card = page.locator('.metric').filter(has_text=label)
                card.locator('input').first.check()
                assert card.locator('output').inner_text() == '1 of 3 checks completed'
            assert page.locator('.metric').filter(has_text='Scams /').locator('a').get_attribute('href').endswith('/india')
            page.click('.check-action')
            assert page.locator('#passport-country').evaluate('e=>document.activeElement===e')
            page.locator('#visa-docs input').first.check()
            assert page.inner_text('#document-progress').startswith('1 of')
            page.click('#review-panel .section-toggle')
            page.click('#reviews summary')
            assert page.locator('#review-notes').is_visible()
            page.click('#reviews summary')
            assert not page.locator('#review-notes').is_visible()
            page.locator('#sites button').first.click()
            page.wait_for_selector('#place-photo',state='visible')
            assert page.locator('#photo-blur').is_visible()
            assert page.locator('#photo-frame').bounding_box()['y'] < page.locator('#place-title').bounding_box()['y']
            assert page.locator('#photo-frame').bounding_box()['width'] == page.locator('#place').bounding_box()['width']
            assert 'Agra' in page.inner_text('#place-about')
            page.keyboard.press('Escape')
            page.locator('#cities button').first.click()
            page.wait_for_selector('#place-photo',state='visible')
            assert page.inner_text('#place-about') == 'City overview'
            page.click('#place .dismiss')
            assert not page.locator('#place').is_visible()
            assert page.url=='http://smavel.test/'
    assert not page.input_value('#stay-cost')
    assert page.inner_text('#document-progress').startswith('0 of')
    assert page.inner_text('#document-progress').endswith('Japan')
    assert page.locator('#cmp-body table').is_visible()
    page.click('#visa-check-btn')
    assert page.locator('#visa-result').is_visible()
    page.click('#orange-export .section-toggle')
    with page.expect_download() as download:
        page.click('#orange-download')
    assert len(download.value.path().read_text().splitlines()) == 3
    page.emulate_media(reduced_motion='reduce')
    def reveal():
        size=page.viewport_size
        page.mouse.move(size['width']//2,size['height']-3)
        page.wait_for_selector('#jump',state='visible')

    assert not page.locator('#jump').is_visible()
    reveal()
    page.mouse.move(80,80)
    page.wait_for_selector('#jump',state='hidden')
    page.keyboard.press('Alt+j')
    assert page.locator('#jump').is_visible()
    page.keyboard.press('Escape')
    assert not page.locator('#jump').is_visible()
    reveal()
    page.click('#jump a[href="#assessment"]')
    check = page.locator('#assessment .check-row input').first
    check.check()
    page.click('#assessment .section-toggle')
    assert not page.locator('#metrics').is_visible()
    reveal()
    page.click('#jump a[href="#assessment"]')
    assert check.is_visible() and check.is_checked()
    reveal()
    page.click('#jump a[href="#travel-readiness"]')
    page.click('#travel-readiness .section-toggle')
    reveal()
    page.click('#jump a[href="#assessment"]')
    page.click('.check-action')
    assert page.locator('#passport-country').is_visible()
    reveal()
    page.click('#more-links summary')
    page.click('#jump a[href="#ml-card"]')
    page.click('#ml-card .section-toggle')
    assert not page.locator('#ml-body').is_visible()
    page.emulate_media(media='print')
    assert not page.locator('#jump').is_visible()
    assert page.locator('#ml-body').is_visible()
    assert page.pdf().startswith(b'%PDF')
    page.emulate_media(media='screen')
    assert not page.locator('#ml-body').is_visible()
    for width in (320,390):
        page.set_viewport_size({'width':width,'height':740})
        page.locator('.model-steps a').first.click()
        assert 'Japan' in page.inner_text('#method-copy')
        assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
        reveal()
        assert page.locator('#jump').evaluate('n=>n.scrollWidth<=n.clientWidth')
        reveal()
        page.click('#more-links summary')
        page.click('#jump a[href="#ml-card"]')
        assert page.locator('#ml-body').is_visible()
        reveal()
        page.click('#jump a[href="#find"]')
        assert page.locator('#search').bounding_box()['y'] < 100
    page.set_viewport_size({'width':390,'height':844})
    assert page.locator('#search').bounding_box()['width'] <= 390
    page.click('#explore summary')
    assert page.locator('#saved button').first.inner_text()=='India'
    assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
    assert not errors, errors
    browser.close()
    print('Browser checks passed')
