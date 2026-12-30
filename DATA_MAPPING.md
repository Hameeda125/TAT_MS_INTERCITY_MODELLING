# Data mapping: 3D depot section

Every figure in the depot section, the object it belongs to and the file and field it comes from. `tools/dashboard/test_depot.js` checks the averages against the source trips.

## What TAT means here

In both repositories TAT is the **whole one-way trip, departure to arrival**, not the dwell time in a depot. It is the sum of seven phases:

| Phase in the source | Index in `TAT_TRIPS[].t` | Recorded for EV | Recorded for ICE |
| --- | --- | --- | --- |
| CHARGING_REFUELING | 0 | yes, on the Bengaluru corridors | always 0 |
| STOP | 1 | yes | yes |
| IDLE | 2 | yes | yes |
| INCHING | 3 | yes | yes |
| ACC | 4 | yes | yes |
| DEC | 5 | yes | yes |
| CRUISE | 6 | yes | yes |

Loading, unloading, boarding, cleaning, queueing and maintenance are **not** in the data.

## Where the numbers come from

```text
TAT_MS_INTERCITY/Data/Results/Master_Summary/Training_Data/
  EV_ICE_Training_STRICT.xlsx, EV_ICE_Training_NONSTRICT.xlsx   (sheet 01_Training_Data)
    -> tools/dashboard/build_dashboard.js
    -> site/data/trips.js          window.TAT_TRIPS      (one row per bus trip)
    -> site/data/model_bundle.js   TAT_BUNDLE.charging   (constants from src/prediction/charging_time.py)
    -> dashboard/depot-data.js     averages for the selected corridor
```

Averages use the same rows as the charts below: unique trips (`u = 1`), or every STRICT row when "Same-day pairs" is on. If an Excel file is loaded on the page, the depot uses it too.

Labels in the interface: no label = recorded, **Estimated** = the project's physics model (`TAT.energy` in `dashboard/tat_estimator.js`), **Assumed** = a project constant, **Not recorded** = missing from both repositories.

## Headline figures

| On screen | Field and calculation | Type |
| --- | --- | --- |
| EV TAT, ICE TAT | mean of `tripH × 60`, by `type` | Recorded |
| EV against ICE | EV TAT − ICE TAT; % of ICE TAT | Recorded |
| Trips recorded | row count | Recorded |
| Trips per day | none | Not recorded |
| Corridor buttons | the same difference for each `cor` | Recorded |
| "Leaving charging out" | difference − mean EV `t[0]` | Recorded |

There is no "all corridors" headline. The EV rows lean towards the short Pondicherry route, so a pooled average shows the EV ahead even though it is slower on both Bengaluru corridors.

## 3D objects

| Object | Field on screen | Source field | Type |
| --- | --- | --- | --- |
| **Electric truck** (drawing; recorded on an electric bus) | Total TAT | `tripH × 60` | Recorded |
| | Charging time | `t[0]` | Recorded |
| | Moving time | `movH × 60` | Recorded |
| | Stop + idle time | `t[1] + t[2]` | Recorded |
| | Energy used, energy per km | `E`; ΣE / Σ`km` | Estimated |
| | Departure SoC | `TAT_BUNDLE.charging.socStart` | Assumed |
| | Arrival SoC, trips per day | none | Not recorded |
| **Diesel truck** (drawing; recorded on a diesel bus) | Total TAT, moving time | `tripH × 60`, `movH × 60` | Recorded |
| | Refuelling time | `t[0]` (0 on every trip) | Recorded |
| | Idle time, stop time | `t[2]`, `t[1]` | Recorded |
| | Fuel used, km/L | `L`; Σ`km` / Σ`L` | Estimated |
| | Trips per day | none | Not recorded |
| **Charging station** | Trips that charged en route | EV recordings (`date` + `dir`) with `t[0] > 0` | Recorded |
| | Average, shortest, longest stop | `t[0]`, once per recording | Recorded |
| | Share of average EV TAT | mean `t[0]` / mean TAT | Recorded |
| | Charger power, battery capacity | `TAT_BUNDLE.charging.chargerKW`, `.batteryKWh`, or the values set in Operating assumptions | Assumed |
| | Utilisation, queue, peak load | none | Not recorded |
| **Rest stop** (added) | EV and ICE stop and idle time | `t[1]`, `t[2]` | Recorded |
| **Highway** | Distance | `km` | Recorded |
| | Moving time, average moving speed | `movH × 60`, `spd` | Recorded |
| | Net elevation change | `config/dashboard_config.json` `net_elevation_m`, as `dh` | Assumed |
| **Depot and platforms** | Departures, recording days, dates | row count, distinct `date` | Recorded |
| | Bay occupancy, loading, unloading | none | Not recorded |
| **Destination terminal** (added) | TAT by direction | `tripH × 60` by `dir` | Recorded |
| **Fuel station** | Refuelling stops, average time | ICE rows with `t[0] > 0`; mean `t[0]` | Recorded |
| | Fuel burned | Σ`L` over the listed trips | Estimated |
| | Diesel price | `ENERGY_DEFAULTS.dieselPrice` or Operating assumptions | Assumed |
| | Pump utilisation, fuel dispensed | none | Not recorded |
| **Maintenance and wash bay** | Downtime, vehicles serviced, washing | none | Not recorded; scenery only |

### Changes from the requested objects

- **Charging station moved to the highway.** Logged charging stops happened during the trip, several with named places such as Krishnagiri and Gudiyatham.
- **Rest stop and Destination terminal added.** Stop and idle time is a large recorded part of TAT, and direction changes the result.
- **Maintenance bay kept as scenery.** It has no data, and its card says so.

## The replay

| Element | Basis |
| --- | --- |
| Length of each phase | average recorded minutes; the total equals average TAT |
| Truck progress along the road | recorded distance per phase (`d`) |
| Order of phases, position of stops | **schematic**: the trip rows hold totals per phase, not a sequence |
| Loading, unloading, return, diesel refuelling | **illustrative**, hatched on the timeline, TAT clock stopped |
| Battery bar | **schematic**: moves between the 90 / 20 / 80 % limits in `charging_time.py`; SoC was not measured |

## TAT breakdown beside the scene

The live columns group the seven phases: Charging or refuelling = phase 0, Standing = stop + idle, Driving = inching + acceleration + deceleration + cruise. Solid = minutes so far in the replay (`elapsed()`), pale = the whole trip. The pop-up lists all seven phases.

## Charging what-if

Opened from the last card on the page.

What-if EV TAT = recorded non-charging time + `TAT.chargingFor(distance, specs)`. That function is the existing Estimator rule, ported from `charging_time.py`; the only engine change is the line that exposes it. Sliders cover charger power, battery capacity and energy use.

Departure, minimum and target SoC have no slider because the rule fixes them. A target-SoC or arrival-SoC slider would need battery readings at departure, at each charger and at arrival, plus charging power over time.

## Data gaps found

1. **ICE refuelling is 0 on every trip.** The `charging time details` sheets in `TAT_MS_INTERCITY/Data/Results/Paired` read `NO_REPLENISHMENT_EVENT` for all 17 ICE recordings.
2. **A second charging stop may be missing from charging time.** The log for the Madiwala trip of 3 October 2026 lists "35 min and 15 min"; the pipeline used 35. Total TAT is unaffected, but 15 min probably sits under another phase.
3. **One Bengaluru trip has no charging entry:** Madiwala to Maduravoyal, 20 September 2026 (about 324 km). Model health already flags it as CHG-01.
4. **Few independent EV trips.** The rows come from 18 EV recordings; one recording can appear as several trips with different start and end points.
5. **No measured SoC, kWh or litres** in either repository. Energy and fuel are model estimates.

## Pop-ups

| Pop-up | Figures | Source |
|---|---|---|
| EV TAT, ICE TAT | Average, shortest, longest, by direction, other corridors | `tripH`, `dir`, `cor` of the same trip rows as the headline |
| EV against ICE | EV minus ICE minutes per phase | `t[0..6]` averages; they add up to the headline gap |
| Trips recorded | Trips, recording days, first and last date | Count and `date` of the same rows |
| Phase | Average minutes, share of TAT, every corridor | `t[phase]`. The rule text restates section B of `phase_segmentation.py` |
| Trip pair (Model health) | TAT, moving, stop and idle, charging, hybrid estimate | The pair's row in `dashboard_data.json`. ICE refuelling is ICE TAT minus moving minus dwell |

## Trip dashboard: one uploaded trip

`estimator.html` sends each finished estimate to the same depot section (`tat-estimate` event). `tripView()` in `depot-data.js` only rearranges the result `r` of `tat_estimator.js`; it does not change any figure.

| Shown | Source | Label |
|---|---|---|
| ICE TAT, phase times, distances, speeds | `r.ice`, from the uploaded GPS file | Measured |
| EV phase times, distances, speeds | `r.ev`, from the prediction model | Predicted |
| EV charging time and stops | `r.charging`, the `charging_time.py` rule on the measured distance | Estimated |
| Battery level | Same rule: 90% at departure, never below 20%. On the way it adds only the energy the trip still needs, up to 80%. | Estimated |
| Energy, fuel and cost | `r.eEv`, `r.eIce`, the physics model | Estimated |
| Route and end points | `r.route`; if it is not recognised, no place names are shown | Measured |
| Recorded averages for comparison | `data/trips.js`, same direction | Recorded |

The order of phases in the replay is schematic. Several charging stops are drawn as one. If the estimator returns a warning, it is shown above the figures and in the EV pop-up.

## Trips to Rupees (`month.html`)

| Shown | Source | Label |
|---|---|---|
| Diesel trip time and distance, own trip | `r.ice`, from the uploaded GPS file. The distance is used for both vehicles. | Measured |
| Electric trip time, own trip | `r.ev.tatBeforeCharging`, plus charging on the way from the `charging_time.py` rule | Predicted |
| Trip times and distance, recorded route | `data/trips.js`, unique trips (`u = 1`) of the corridor, both directions | Recorded |
| Typical range | Electric time moved by the model's median absolute error, slower and quicker | Predicted |
| Recharge between trips | Same battery limits as `charging_time.py`, with the battery and charger from Operating assumptions | Estimated |
| Hours, days, time between trips, vehicles | Start values on the page: 20 h, 25 days, 60 min, 1 | Assumed, or Yours once typed |
| Rate for one trip, share of trips paid | Typed by the user. No default rate. | Yours |
| km for each litre, kWh for each km at the charger | Physics model, unless typed | Estimated, or Yours |
| Diesel price, tariff | Operating assumptions | Assumed |
| Example truck | Fixed example in `month-data.js` with its own prices. Operating assumptions do not change it. | Example |
