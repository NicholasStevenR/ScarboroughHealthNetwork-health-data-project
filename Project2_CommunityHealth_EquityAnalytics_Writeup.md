# Project 2: Community Health Equity Analytics — Scarborough Catchment Population
**Target Role:** Decision Support / Data Analyst — Scarborough Health Network
**GitHub:** github.com/nicholasstevenr/ScarboroughHealthNetwork-health-data-project

## Project Overview
Developed a community health equity analytics pipeline for Scarborough Health Network's catchment population, linking SHN patient data with ON-Marg neighbourhood deprivation indices and OHIP primary care access data. The project quantifies health disparities across Scarborough's linguistically and culturally diverse communities, with actionable indicators aligned with SHN's OHT (Ontario Health Team) equity mandate.

## Business Problem
Scarborough's population is among the most ethnically diverse in Canada (>100 languages spoken in catchment). SHN leadership needed to understand whether marginalized communities in the catchment had disproportionately high ED utilization, ACSC (Ambulatory Care Sensitive Condition) admission rates, and unmet chronic disease management needs — and to identify specific postal zones where targeted community investment would reduce preventable hospitalizations.

## Methods & Technical Approach

### Data Sources
- SHN ADT/ED data linked to postal FSA for geographic aggregation
- ON-Marg 2021 deprivation index (residential instability, material deprivation, dependency, ethnic concentration) from ICES public release
- OHIP primary care attachment proxy (patients without rostered GP or NP)
- CIHI ACSC groupings (AHRQ-adapted Ontario version): diabetes, COPD, CHF, hypertension, angina
- Census 2021 population denominators by FSA

### Analytical Methods
1. **ACSC Admission Rate** — age/sex standardized rate per 10,000 population by postal zone and ON-Marg quintile (direct standardization, StatsCan 2016 standard)
2. **Ethnic Concentration Gradient** — Cochran-Armitage trend test: ACSC rate across ethnic concentration quintile Q1→Q5 (Q5 = highest concentration)
3. **Primary Care Access Gap** — % unattached patients by FSA; chi-square against all-Ontario benchmark (15%)
4. **ED Repeat Visitor Analysis** — patients with ≥5 ED visits in 12 months; logistic regression for predictors; prevalence by income quintile
5. **Geographic Clustering** — Moran's I spatial autocorrelation on ACSC rates (grid-based proxy; no shapefile required)

### Equity Reporting Framework
- Results mapped to SHN's 5 OHT priority zones (Scarborough SW, NW, Centre, East, Malvern)
- All outputs suppressed for cells n<6 (PHIPA-compliant)
- Visualized as equity dashboard in Power BI with FSA-level map layer and quintile bar charts

## Key Results
- ACSC admission rate: ON-Marg Q5 (most deprived) = 38.7/10,000 vs. Q1 = 19.2/10,000; trend p<0.001
- Ethnic concentration gradient: Q5 zones had 41% higher ACSC rate than Q1 (age/sex standardized)
- Primary care gap: 3 postal FSAs had >25% unattached population; citywide benchmark is ~15%
- ED repeat visitors (≥5/year): 8.4% of Centenary ED volume; 67% in income Q1–Q2; strongest predictor: housing instability flag (aOR 3.1, 2.4–4.0)
- Malvern OHT zone identified as highest priority for community investment based on composite equity score

## Tools
Python (pandas, numpy, scipy, matplotlib, sklearn), ON-Marg deprivation index, CIHI ACSC groupings, direct age standardization (StatsCan 2016), Cochran-Armitage trend, Moran's I, Power BI equity dashboard, PHIPA/PIPEDA-compliant simulation

## Files
- `project2_community_health_equity.py` — full equity analytics pipeline
- `Project2_CommunityHealth_EquityAnalytics_Writeup.md` — this document
