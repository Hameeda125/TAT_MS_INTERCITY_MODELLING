# TAT integrated application

The five-page dashboard uses the saved FULL_DL five-seed ensembles from this repository and the current training workbooks from `Hameeda125/TAT_MS_INTERCITY`. No manual Excel upload is required to update the published dashboard.

## Daily use

Open https://hameeda125.github.io/TAT_MS_INTERCITY_MODELLING/ . Use Estimator for a diesel GPS file, Energy for the paired trip records, and Model health for dataset/model freshness and evaluation results. GPS files are processed in the browser, not uploaded to a server.

Hameeda continues training with her existing Python pipeline. Push the updated training workbooks to Part 1, then push `models/` and `Results/` here after training. Each model push builds, tests and publishes a complete new website. Part 1 updates are also checked hourly by GitHub Actions (scheduled runs can be delayed). Actions > TAT dashboard > Run workflow triggers a build immediately.

Open pages check for a new deployment every minute. Home, Energy and Model health refresh automatically. Estimator offers a Load latest version button so an uploaded trip is not silently discarded. The estimator uses the saved model even when marked stale; stale means the model's training fingerprint differs from today's workbooks, not that retraining has occurred.

## Depot view

The site opens on Recorded trips (`energy.html`), which starts with an animated 3D depot. An electric truck (green) and a diesel truck (red) leave together and run through the average recorded minutes of each TAT phase, so the faster one visibly arrives first. The two columns beside the scene show the TAT breakdown so far and fill as the trucks move; click them for all seven phases. Click any object in the scene to see its figures there instead. Values marked Estimated or Assumed are not measurements, and the hatched parts of the timeline (loading, unloading, return, refuelling) have no recorded duration. Recorded corridor performance and the other charts follow below and share the corridor and same-day filters. Charging what-if is the last card on both this page and the Trip dashboard, and opens as a pop-up.

The Trip dashboard (`estimator.html`) shows the same depot after a GPS file is uploaded or the sample trip is run. There the diesel truck uses the times measured from that file and the electric truck uses the predicted times. The trucks are a drawing only: the recorded times and the model come from intercity buses, and the page says so. With several files, buttons above the scene switch between trips. The scene stays hidden until an estimate exists.

`dashboard/depot-data.js` holds the calculations, `depot-ui.js` the page section and `depot-scene.js` the Three.js scene. Sources and gaps are listed in `DATA_MAPPING.md`.

## Trips to Rupees

`month.html` turns one trip into a month of work for one vehicle, diesel beside electric, in five steps: Clock (turnaround time), Count (trips a month), Compare (utilisation efficiency), Cash (revenue) and Charge (energy).

- **Trip:** the last estimate from the Trip dashboard, the recorded averages of a corridor, or an example truck. Estimates are passed on as a small summary in this browser tab (`sessionStorage`). GPS points are never stored. A forecast that the estimator marks as out of range gives no electric result.
- **Inputs:** working hours and days, time between trips, rate, vehicles, and how charging and trips are counted. They are kept in this browser (`localStorage`). Prices, battery and charger come from Operating assumptions. Revenue stays empty until a rate is typed.
- **Recharge rule:** the Trip dashboard counts charging on the way only. A month also needs the recharge before the next trip. The energy to put back is the smaller of the trip energy and the battery between 90% and 20%. If the vehicle charges while it waits, the time between trips is the longer of the wait and the recharge. Otherwise the two are added.
- **Not included:** loan, driver, tolls, tyres, maintenance, payload, queues for a charger, battery ageing, peak tariffs and diesel refuelling time. The result is not profit.

`fleet-math.js` holds all the calculations, `month-data.js` supplies the trips and `month-ui.js` draws the page. `tools/dashboard/test_month.js` checks them.

## One-time hosting

Repository Settings > Pages > Source must be **GitHub Actions**. An owner/admin must change this if needed. The workflow requires Pages and Actions to be enabled. Each successful build also uploads a downloadable `tat-dashboard-website` artifact before deployment.

## Local build

Use Python 3.13 and Node 22. Check out the two repositories alongside one another with their original names, then in this repository:

```text
python -m pip install -r requirements-dashboard.txt
npm ci
python tools/dashboard/build.py --part1 ../TAT_MS_INTERCITY --out site
node tools/dashboard/test_dashboard.js site
node tools/dashboard/test_depot.js site
node tools/dashboard/test_month.js site
python -m http.server 8765 --bind 127.0.0.1 --directory site
```

Open http://127.0.0.1:8765 . The workflow performs the same build/test sequence. An incomplete model export fails publication, retaining the last good website. Workbook/model changes must be committed and pushed to reach the hosted application. Training itself is deliberately run by Hameeda's existing pipeline; the dashboard does not start expensive training jobs.

## Model and data contract

* Inputs: 15 ICE parameters computed from the uploaded GPS log.
* Predictions: the existing FULL_DL model, exported with its scalers, feature/target order and five saved weight sets. ReLU hidden layers and nonnegative output postprocessing match `src/dl/full_dl.py`.
* Final TAT: predicted six noncharging phase times plus the common charging rule. Direct TAT output is retained separately. Changing the backend architecture/processing rules requires corresponding adapter validation.
* Energy/cost/emissions: physics-derived estimates, not measured electricity/fuel consumption or neural-network predictions.
* Pop-ups, the page guide and all page motion live in `dashboard/smooth.js` and `dashboard/smooth.css`. Add a pop-up with `TATPop.define(id, fn)` and open it from any element with `data-pop="id"`. `scrollGraphics` there draws the truck on the menu line and the back-to-top button; they follow the scroll position and never change how the page scrolls. Motion is switched off when the visitor's system asks for reduced motion.
* Reported median absolute error is a saved pair-LOPO evaluation metric, not a confidence interval or guaranteed bound. Repeated EV trips can make pair-level validation optimistic; Model health exposes this limitation.
* 108 records in the initial dataset are two records for each of 54 pairs; they are not 108 independent recordings.

`config/dashboard_config.json` selects FULL_DL or the explicitly labelled HYBRID benchmark. The historical `retrain_on_github` setting is not used by this workflow.

SheetJS is pinned to the official 0.20.3 distribution and copied into the site at build time. React/Babel and fonts are loaded by the retained design runtime from their existing CDNs.


## Operating scenarios and reports

Open **Operating assumptions** at the bottom of the Trip dashboard, Trips to Rupees or Recorded trips, edit the fields, then choose **Apply assumptions**. The settings are saved only in this browser and shared between these pages. **Reset to project defaults** restores the reference calculations. An estimator upload can provide its own vehicle spec sheet until custom settings are applied.

Tariffs affect cost; passenger load, kerb masses and ambient temperature affect energy. Battery capacity, consumption, charger power and charging efficiency affect estimated charging. The original recorded trip times are preserved on the Energy page. These controls do not retrain the neural network or change its noncharging phase predictions.

After estimating a trip, choose **Download PDF** or **Download Excel**. Reports capture the selected trip, numeric results, phase breakdown, applied assumptions, source/model versions, saved validation metrics and warnings. Exports are generated locally; GPS files are not sent to a server. A report is a fixed snapshot, not a live workbook. Select another trip to export its report.
