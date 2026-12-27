# Smavel hybrid ML upgrade

Run `python -m pip install -r requirements.txt` then `python -m uvicorn main:app --reload`.

Keep the existing local `.env`. The server loads it at runtime. Groq, OpenRouter and Cloudflare use the original environment variable names; no credentials are packaged. Set `SMAVEL_AI_VERIFY=0` to disable optional external reviews. Provider quotas and possible costs depend on your existing account/model settings. No secrets are sent to model prompts. Destination, interests, month, budget style and measured indicators are sent to configured AI reviewers. Nationality is not sent. AI reviews and place suggestions are unverified and do not alter scores or measured facts. Agreement is not factual verification.

## Data and models

The World Bank snapshot and UNESCO list were retrieved on 16 December 2026. Each observation retains its own reference year. The snapshot includes 217 economies after removing aggregates. Missing values stay missing.

- World Bank country metadata comes from https://api.worldbank.org/v2/country?format=json&per_page=400
- For each World Bank series use https://api.worldbank.org/v2/country/all/indicator/SH.MED.PHYS.ZS?format=json&mrnev=1&per_page=400 with the indicator code substituted. The other series are LP.LPI.INFR.XQ, EG.FEC.RNEW.ZS, EN.ATM.PM25.MC.M3, VC.IHR.PSRC.P5 and PA.NUS.PPP. Divide PA.NUS.PPP by PA.NUS.FCRF for the same economy and year, requesting three recent exchange rates with mrnev=3 and per_page=1000.
- UNESCO site metadata comes from https://data.unesco.org/api/explore/v2.1/catalog/datasets/whc001/exports/json?select=name_en,category,iso_codes,id_no,date_inscribed . The app matches ISO country codes and counts listings. TF-IDF and cosine similarity rank site names and heritage types by interest overlap. Site counts favour larger countries and do not measure visitor experience.
- Open-Meteo supplies current capital weather via https://api.open-meteo.com/v1/forecast . This context does not affect rankings.

World Bank requests retry transient errors. A six-hour disk cache retains prior observations across partial refreshes. Failed indicator requests trigger a shorter five-minute refresh interval. A bundled snapshot supports offline scoring. The final fallback uses historical 2007 life expectancy, GDP per capita and population for clustering only. Sources include https://www.gapminder.org/data/ via Plotly Express and country metadata from https://github.com/porimol/countryinfo .

QuantileTransformer ranks each indicator separately. Lower homicide, price and pollution values rank higher. Sustainability averages available renewable energy and PM2.5 ranks. Six factors can contribute up to 60% of the original weights. The benchmark divides the weighted sum by covered weight and scales to 100. The remaining six factors need additional local or traveller-specific evidence. The scores cannot establish personal safety.

NearestNeighbors compares complete profiles using Euclidean distance. KMeans learns up to three groups. Silhouette measures cluster separation on those same profiles. There are no labelled suitability outcomes or predictive accuracy claims.

## Exploring a destination

The current benchmark weights the six measured categories equally and requires at least four. Each contributes ten percentage points of coverage. The browser keeps new comparisons under a separate storage key so previous scores using different weights stay separate. UK FCDO advisory flags and the publication date are requested separately from GOV.UK for mapped destinations. They never contribute to the numeric benchmark. Follow the linked page for affected regions and the full guidance.

Open the map beneath Search. Capital points come from the World Bank snapshot and the simplified land outlines are from [Natural Earth](https://www.naturalearthdata.com/downloads/110m-physical-vectors/110m-land/). The map selects a country. Run the search to analyse it. Bookmarks and the colour theme stay in the browser.

The report groups optional tools inside existing sections. The ML dashboard visualizes the actual fitted groups using two PCA components. The percentage shows variance retained by the projection. The clustering and silhouette calculation use all shared features.

In Practical trip planning, opening Best month fetches [Open-Meteo historical data](https://open-meteo.com/en/docs/historical-weather-api) and [CAMS air quality via Open-Meteo](https://open-meteo.com/en/docs/air-quality-api) for the capital. Five full calendar years are required. The month recommendation minimizes the absolute difference from the preferred temperature plus monthly precipitation divided by 25. This adjustable planning heuristic is separate from country scoring.

The transport comparison uses selected 2022 UK-based [Our World in Data transport factors](https://ourworldindata.org/grapher/carbon-footprint-travel-mode) in grams of CO2-equivalent per passenger-km. The calculation multiplies by the total route distance and number of travellers and divides by 1,000 to report kilograms. It excludes accommodation, food and local grid differences.

## Tests

Install test dependencies with `python -m pip install httpx playwright`. Run `python -m unittest discover -s tests -v` and `python -m tests.browser_check`. The browser check uses Edge on Windows or a Playwright Chromium installation. Tests mock external requests and disable dotenv loading.

Never commit `.env` or generated `data/worldbank_cache.json`. Existing provider settings on Render must be configured in its Environment panel. Offline tests use mocks, not live credentials.
