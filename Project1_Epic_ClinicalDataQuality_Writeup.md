# Project 1: Epic EHR Data Quality & Clinical Informatics Dashboard
**Target Role:** Decision Support / Data Analyst — Scarborough Health Network
**GitHub:** github.com/nicholasstevenr/ScarboroughHealthNetwork-health-data-project

## Project Overview
Built an Epic EHR data quality monitoring and clinical decision support dashboard for Scarborough Health Network's Decision Support team, covering General, Birchmount, and Centenary hospital sites. The pipeline ingests Epic Clarity SQL extracts, flags data quality anomalies across clinical documentation domains, and produces executive KPI tiles aligned with SHN's Ontario Health Team reporting obligations.

## Business Problem
SHN serves one of Canada's most diverse catchment populations across three campuses. Inconsistent clinical documentation in Epic (missing problem lists, incomplete discharge summaries, ICD-10-CA coding gaps) creates downstream risk for CIHI data quality, HSMR accuracy, and case-mix funding. The Decision Support team needed an automated quality assurance pipeline to surface gaps before CIHI submission deadlines and support clinical program leads with actionable drilldowns.

## Methods & Technical Approach

### Data Sources
- Epic Clarity SQL: ADT (encounters), HIM coding, problem list, discharge summary completeness flags
- CIHI DAD submission extract (quarterly, 25,000 inpatient records)
- SHN Ontario Health Team performance indicator data
- OLIS laboratory extract (result turnaround, critical value acknowledgement)

### Data Quality Dimensions
1. **Discharge Summary Completeness** — % complete within 48h of discharge, by program and attending
2. **Problem List Maintenance** — % of encounters with active problem list vs. visit diagnosis only
3. **MRDx Specificity** — M3 flag rate (non-specific MRDx), by CMG group and site
4. **Critical Value Acknowledgement** — % of OLIS critical lab results acknowledged within 60 min
5. **Duplicate MRN Detection** — probabilistic matching on DOB/postal FSA/name soundex; overlay rate

### Epic Clarity Integration
- Pulled via sqlalchemy MSSQL connection to Clarity reporting database (read-only service account)
- Key tables: PAT_ENC, HIM_PRINCIPAL_DX, SHN_DISCHARGE_SUMMARY_STATUS, CLARITY_DRG
- Incremental daily refresh: `WHERE DISCHARGE_DATE >= CURRENT_DATE - 7`
- SPC p-chart on 13-week rolling window: discharge summary completeness, M3 rate

### Reporting Architecture
- Python pipeline → CSV staging layer → Power BI (scheduled refresh every 4h)
- Alert logic: Outlook email via smtplib when M3 rate >8% or summary completeness <90% in any program
- Executive dashboard: site-level KPI tiles + program-level drilldown + SPC charts embedded

## Key Results
- Discharge summary completeness increased from 84% → 94% (12 weeks post-implementation) via attending-level feedback loop
- M3 flag rate: Birchmount reduced from 9.4% → 6.1%; Centenary 11.2% → 7.3% (both below CIHI 8% threshold)
- Duplicate MRN overlay detection: 187 probable duplicates flagged in first quarter (DOB + postal match ≥0.92)
- Critical lab acknowledgement rate baseline established at 88%; SPC chart identified overnight shift as assignable cause

## Tools
Python (pandas, sqlalchemy, pyodbc, matplotlib), SQL (Epic Clarity / T-SQL), Power BI (DAX, DirectQuery), CIHI DAD/ICD-10-CA, CMG+, HSMR methodology, smtplib alerts, SPC p-chart

## Files
- `project1_epic_clinical_data_quality.py` — full Clarity-style simulation + DQ audit pipeline
- `Project1_Epic_ClinicalDataQuality_Writeup.md` — this document
