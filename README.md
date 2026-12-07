# ENV-01: Thermal Inversion and CO Trapping

A Flask-based web application for analyzing near-surface carbon monoxide (CO) concentrations and preliminary temperature-based inversion indicators using CAMS Global Reanalysis (EAC4) data.

## Project Overview

ENV-01 examines the relationship between preliminary thermal inversion indicators and near-surface carbon monoxide concentrations across a selected geographical grid in the Philippines.

The application provides a secure research dashboard where authenticated users can view the dataset, run the analysis pipeline, examine statistical results, and explore static visualizations and interactive animations.

## Features

- User registration, login, and logout
- Password hashing and form validation
- CSRF protection
- SQLite database for user accounts
- Login-protected research dashboard
- Dataset overview and preview
- Automated analysis pipeline execution
- Descriptive statistics and group comparisons
- Correlation and outlier analysis
- Three static data visualizations
- Two interactive data animations with Play/Pause controls
- CSV exports of statistical results

## Dataset Information

**Data Source:** CAMS Global Reanalysis (EAC4)  
**Study Period:** December 1–31, 2024  
**Temporal Coverage:** 3-hourly observations  
**Geographical Coverage:** Selected 4 × 4 grid  
**Total Records:** 3,968  
**Total Variables:** 10  

### Dataset Variables

| Variable | Description |
|---|---|
| timestamp | Date and time of observation |
| latitude | Geographical latitude |
| longitude | Geographical longitude |
| surface_pressure_hpa | Surface atmospheric pressure |
| co_near_surface_kg_kg | Near-surface CO mass mixing ratio |
| temperature_near_surface_k | Near-surface atmospheric temperature |
| near_surface_pressure_hpa | Near-surface atmospheric pressure |
| max_temperature_increase_k | Maximum adjacent-level temperature increase |
| inversion_detected | Preliminary temperature-based inversion indicator |
| valid_levels | Number of valid atmospheric levels |

**Important:** The inversion indicator is a preliminary temperature-based proxy. It does not independently confirm a definitive meteorological thermal inversion.

## Analysis Pipeline

The analysis pipeline performs the following operations:

1. Load the cleaned CAMS dataset.
2. Clean and validate the data.
3. Calculate descriptive statistics.
4. Compare inversion and non-inversion groups.
5. Perform correlation analysis.
6. Identify potential outliers using the IQR method.
7. Generate three static graphs.
8. Generate two interactive animations.
9. Export statistical tables and analysis results.

The pipeline uses Python, Pandas, NumPy, Matplotlib, and Plotly.

## Visualizations

### Static Graphs

- CO Concentration Comparison
- Average CO by Grid Location
- Near-Surface Temperature Distribution

### Interactive Animations

- Daily CO Comparison During December 2024
- Daily Inversion Indicator by Grid Location

## Project Structure

```text
ENV-01/
│
├── analysis/
│   └── run_pipeline.py
│
├── data/
│   └── processed/
│       └── cams_cleaned_dataset.csv
│
├── outputs/
│   ├── static/
│  