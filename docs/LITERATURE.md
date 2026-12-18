# Prior work, and where SETU sits

What is known about each part of the problem, what each source does and does not
show, and which of this repository's earlier statements the literature did not
support. Citations are bracketed keys prefixed with an at-sign, resolved in [`references/REFERENCES.md`](references/REFERENCES.md)
(81 entries, each resolved against Crossref or marked with how it was confirmed).
A citation records that a source exists and what it is about; a figure appears
here only if it was in the abstract returned by Crossref or Semantic Scholar.

## 1. Low-cost optical particle sensors

The central difficulty is that these instruments do not measure mass. They
count light pulses and infer a size, and the inference is wrong in structured
ways.

- **Humidity.** Water uptake changes a particle's size and refractive index.
  Corrections based on kappa-Koehler theory were proposed by [@diantonio2018],
  building on the hygroscopicity parameter of [@petters2007]; [@jayaratne2018]
  study the influence of humidity on a low-cost mass sensor. SETU's twin first
  used one empirical exponent; the optical simulation (`setu.hardware`) uses
  kappa-Koehler growth instead.
- **Composition.** [@tryner2020] exposed Plantower PMS5003, Sensirion SPS30 and a
  third sensor to ammonium sulfate, Arizona road dust, NIST urban PM and wood
  smoke, and to hygroscopic and hydrophobic aerosols at varying humidity;
  [@crilley2018] evaluate an Alphasense OPC-N2 counter, and [@crilley2020] and [@kaur2023]
  address aerosol composition and sensor type.
  Composition-dependent response is the effect the Mie simulation represents
  through refractive index and hygroscopicity.
- **Size selectivity and the coarse mode.** [@kuula2020] evaluate particle-size
  selectivity of low-cost counters in the laboratory; [@molinarueda2023] evaluate
  size-resolved field performance across reported fractions; [@caseiro2024]
  evaluate PMS5003 particle-number size distributions; [@ouimette2026pms] study
  airflow, heat transfer and humidity conditioning inside the PMS5003.
  The coarse channel SETU relies on is the least settled of the outputs.
- **Dust.** [@kaur2026] find that PMS5003/6003 sensors substantially underestimate
  PM2.5 and PM10 under elevated dust loading, identify potential dust-dominated
  periods with two thresholds on relative humidity and the sensor-reported ratio
  of coarse (2.5-10 um) to submicron (0.3-1 um) mass, and correct PM2.5 by
  non-linear regression; the correction reduced mean bias error by about 50%
  for 97 sensors against FEM monitors.
- **Physics-based assessment.** [@hagan2020physics] present a physics-based
  framework and open-source software for assessing low-cost optical particle
  sensors, because empirical comparisons rarely examine several error factors
  together. This overlaps with the Mie-scattering counter here, and the
  difference should be stated plainly: that work characterises sensor error;
  SETU uses a Mie model as a *test harness*, running an entire decision pipeline
  (calibration, attribution, response) against a sensor whose errors it was not
  built from (X007). The optical model is built on [@mie1908] and the standard
  treatment of [@bohren1983].
- **Performance targets.** The US EPA's voluntary targets [@epa2021pm25sensors]
  are what the calibration study scores against. They were written for field
  evaluation against a reference monitor; against twin truth a pass describes the
  algorithm. The widely used US-wide correction is [@barkjohn2021]; long-term
  field behaviour is in [@malings2019], [@sayahi2019], [@levyzamora2018],
  [@zheng2018] and [@kelly2017].

- **Real sensor co-location data used here.** The first real-sensor evidence is
  [@casari2023airmlp]: five SPS30 units next to a regional agency's reference
  monitor in Turin, Italy, with the sensors' own humidity and temperature. On it
  the raw SPS30 is far worse than either simulator predicts (X008, STUDY section
  8); whether the units were physically co-located with the monitor is not stated.
  X014 pools that set with [@si2019pms5003] (PMS5003, Calgary),
  [@illueca2023madrid] (Madrid hyperlocal IoT vs city references) and
  [@bulot2020pyonair] (SPS030+PMS5003 vs FIDAS, short fire event). No Indian open
  co-location series was located for that registration.

## 2. Calibration of networks, drift, and transfer

Surveys and methods for calibrating fleets rather than single units: [@maag2018]
(survey), [@desouza2022] (networks of low-cost sensors, motivated by the
uncertainty that is a barrier to decision making), [@hojeily2025] (a network
calibration algorithm in which one co-located "keystone" package trains a model
applied to 38 sites), [@campmier2023] (seasonally optimised calibrations) and
[@delia2024] (concept-drift detection and model updating). SETU's pair-based
transfer, CUSUM drift monitor and per-node intervals are in this family. None of
these is evaluated on a decision layer downstream of the calibration, which is
the gap the end-to-end studies address; equally, SETU has no field data of its
own, and the twin results do not substitute for them.

## 3. Identifying sources from low-cost or size-resolved data

- Bivariate polar plots and conditional probability functions combine
  concentration with wind direction and speed to locate sources:
  [@carslaw2012openair], [@carslaw2013polar], [@carslaw2014cleanair],
  [@ropkins2012openair_rj], [@grange2016polar], [@uriatellaetxe2014cpf].
  Applications to low-cost data include [@hodoli2023bivariate],
  [@espinozaguillen2025pm], [@bousiotis2024ssrn] (hyperlocal low-cost mobile
  sensing for pinpointing sources) and [@pope2022lowcost_egu]; the last is a conference
  abstract whose title is the closest to SETU's goal, and it should be read in
  full before any novelty is claimed.
- **Where SETU's claim stands.** [@kaur2026] is the closest published use of the
  coarse-to-submicron ratio of this sensor class, and it is a bias correction,
  not an attribution. The README formerly described it as flagging dust with a
  fixed threshold and "explicitly not a learned classifier"; the abstract does
  not say that and the sentence was removed. What SETU adds is a posterior over
  named sources with an abstention gate, feeding a response decision. The
  negative controls (X005) show the abstention is not detection of absence, so
  the claim is limited accordingly.
- Receptor studies in Delhi-NCR: [@jain2018pm10], [@jain2020seasonal],
  [@jaiprakash2016pm1]. These are why `signatures.yaml` carries published share
  bands; the bands are Delhi winter ranges applied to a Gujarat monsoon window
  and say so (LIMITATIONS section 3).
- Road dust: [@katiyar2024fugitive] measured silt loading at 259 locations in 32
  Indian cities (up to 137 g/m2 at outliers in Rajasthan, with large differences
  by road type and region); [@kumar2026silt] report silt-load measurements and
  road-cleaning effectiveness in three Indian cities; [@alshetty2022vehicular],
  [@silt2021_resuspension] and [@keisham2026road] address resuspension.
- Reanalysis used as the real background: [@inness2019cams].

## 4. Interventions: how large, and for how long

| Lever (config key) | Source | What the source reports (abstract) | Limits on using it here |
| --- | --- | --- | --- |
| Water sprinkling | [@zhang2023_sprinkling] | Baoding, China; TRAKER method; PM reduction in the road environment 37-53% on major arterials, 46-58% on branch roads, 70% on minor arterials; average effective control time 62 min on major and minor arterials; benefit gone by 72 min | One Chinese city; concentration in the road environment within an hour, not city ambient air; not Rajkot |
| Sweeping + washing | [@chou2007_sweeping_washing] | Sweeping alone: effect on ambient PM10 short-lived, no more than about 2-3 h; sweeping followed by washing: up to 24.4% of ambient PM10 | The lever joins the 24.4% (combined) with the 2-3 h (sweeping alone) |
| CaCl2 suppressant | [@shaikh2023_suppressants] | Pimpri-Chinchwad; at 30 g/m2, silt loading -99.73%, PM2.5 emission factor -97.78%, PM10 -97.59% | Short sampling windows; one city |
| Sweeping, other | [@chow1990_regenerative_sweeping], [@kuhns2003_sweepers_pm10], [@das2024_sweeping_effectiveness] | studies of vacuum sweeping and municipal sweeping effectiveness | Not used for a number |

Policy-level evidence that bears on what *not* to build: Delhi's Graded Response
Action Plan ([@singh2020_grap_taskforce], [@ravish2026_grap_stagewise],
[@singh2026_grap_egu]), odd-even restrictions ([@mohan2017_oddeven_trr],
[@oddeven2017_causal_aaqr], [@sengupta2025_oddeven_causal]), the National Clean Air
Programme ([@ncap2019_review], [@pathways2021_ncap]), and anti-smog towers and
guns ([@lewis2018_antismog_tower], [@antismoggun2025_design]). The do-not-build
list in `configs/action_table.yaml` rests on this body of work and on regulator
statements quoted there that were not independently retrieved.

## 4a. Standards, and simulation

The action level defaults to the WHO 2021 24-hour guideline for PM2.5 (15 ug/m3)
because the Indian 24-hour limit (60) is never reached in a monsoon window;
city-specific interim targets for India derived from the 2021 guidelines are
proposed in [@kesavachandran2022_who_india_targets]. Reviews of air-quality
modelling inside digital twins ([@babusaheer2025_dt_review]) are the nearest
framing for the twin used here, which is a simulator of sensors over a real
background, not a model of the city's air.

## 5. Forecasting

Graph and recurrent models for PM2.5 are reported in [@wang2020_pm25gnn],
[@teng2023_hybrid_gnn_lstm], [@chen2024_adaptive_gcrn_aq] and
[@huang2025_global_local_graph]. SETU's gradient-boosted per-node forecast loses
to persistence when pooled across walk-forward folds; a graph model was
deliberately deferred for lack of nodes and data (ROADMAP milestone 5), and this
literature is the reason that deferral has a stated condition.

## 6. Evaluation validity and inference

Why the repository registers experiments, reports its units and tests nulls:
[@kapoor2023_leakage] (leakage and reproducibility), [@lipton2019_troubling_trends],
[@dodge2019_show_your_work]. Cluster-aware inference: [@cameron2008_cluster_bootstrap],
[@cameron2015_cluster_robust_guide], [@field2007_cluster_bootstrap],
[@mackinnon2017_wild_cluster]. Permutation tests: [@phipson2010_perm_pvalues]
(a permutation p-value should never be zero; the sign-flip test here returns
(1 + hits)/(1 + draws), or an exact proportion, and reports its floor),
[@winkler2014_permutation_glm]. Multiplicity: [@holm1979]. Resampling:
[@efron1979_bootstrap]. Conformal intervals, used for the forecast band:
[@angelopoulos2023_conformal_intro], [@barber2023_conformal_nonexchangeable].

## 7. Statements checked, and what was done

| Statement as it stood | Check | Outcome |
| --- | --- | --- |
| Kaur, Mangin and Kelly use a fixed coarse/ultrafine threshold to flag dust and are explicitly not a learned classifier; quoted bias and R^2 gains | Published abstract | **Not supported as worded.** The paper thresholds RH and the coarse/submicron ratio to correct PM2.5 underestimation; it is not about attribution; the quoted figures are not in the abstract. README and code docstring corrected |
| Water sprinkling 37-53%, ~62 min, gone by 72 | Abstract of the cited paper | **Supported**, with limits the config now states (major arterial, Baoding, road-environment PM) |
| Sweeping + flushing up to 24% PM10 for 2-3 h, cited to AIRUSE Report 15 (2016) | Search; Chou et al. 2007 abstract | **Mis-cited.** AIRUSE report not located; figures match Chou et al., where 24.4% is sweeping plus washing and 2-3 h is sweeping alone. Citation and wording corrected |
| CaCl2 at 30 g/m2 gives 97.6% PM10 emission-factor reduction | Abstract | **Supported** (97.59%); "clearly worse at 24 h" was not in the abstract and was removed from the README table |
| 84% of Delhi's winter secondary inorganic aerosol arrives from beyond 30 km | Search; the quoted government report | **Not verified.** Report could not be retrieved. Recorded as quoted; the design does not depend on it |
| Delhi silt load 2.0-12.5 g/m2 against a ceiling under 2 | Search | **Not supported.** Replaced with the 32-city campaign |
| EPA sensor targets attributed to "Duvall et al. 2021" | EPA site | Cited as the agency's report EPA/600/R-20/280 (2021); author list unconfirmed |
| The twin's base sensor reflects real instruments | Optical simulation (X007) and real SPS30 data (X008) | **Optimistic.** Errors are 2-4x larger on a Mie-scattering counter, and real SPS30 units are worse again: raw MAE 9-92 ug/m3, calibrated pooled R^2 0.04-0.25, none meeting the EPA targets. The twin accuracy is an upper bound |

Not found or not verified, so not cited: the AIRUSE Report 15 text; a retrievable
copy of the Delhi government source-apportionment report; Rajkot-specific
source-apportionment reports (candidates exist without DOIs); a verified
author list for the EPA report.

## 8. What the literature says SETU does not do

- No field evidence. Every concentration comes from a twin over CAMS/IFS data.
- No instrument is characterised here; the optical simulation's wavelength,
  detector window, refractive indices and hygroscopicities are assumptions.
- No measured intervention effect in Rajkot; effect sizes are other cities'.
- Coarse-particle losses, which [@kuula2020] and [@kaur2026] indicate are
  consequential for low-cost counters, are modelled only as an assumed smooth
  inlet transmission (X009); no instrument's curve was measured, and the finding
  that the pipeline is robust to it holds for that assumption alone.
