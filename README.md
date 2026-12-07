
# ENV-01: Thermal Inversion and CO Trapping

A Flask-based research application for examining near-surface carbon monoxide (CO) concentrations and preliminary temperature-based inversion indicators using CAMS Global Reanalysis (EAC4) data.

## Project Overview

ENV-01 investigates the relationship between preliminary temperature-based inversion indicators and near-surface CO concentrations across a selected geographical grid in the Philippines.

The application provides an authenticated research dashboard where users can view the processed dataset, execute the analysis pipeline, examine statistical results, and explore static visualizations and interactive animations.

## Features

- User registration, login, and logout
- Password hashing and form validation
- CSRF protection
- SQLite database for persistent user accounts
- Login-protected research dashboard
- Dataset overview and preview
- Analysis pipeline execution
- Descriptive statistics and group comparisons
- Correlation and outlier analysis
- Statistical hypothesis testing
- Three static visualizations
- Two interactive data animations
- CSV and text exports of analysis results

## Dataset Information

- **Source:** CAMS Global Reanalysis (EAC4)
- **Provider:** Copernicus Atmosphere Monitoring Service
- **Study Period:** December 1–31, 2024
- **Temporal Resolution:** 3-hourly
- **Geographical Coverage:** Selected 4 × 4 grid
- **Total Records:** 3,968
- **Total Variables:** 10

**Dataset access:**  
https://ads.atmosphere.copernicus.eu/

**License:** Verify the applicable dataset license and attribution requirements from the Copernicus dataset documentation before redistribution.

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

**Important limitation:** The inversion indicator is a preliminary temperature-based proxy. It does not independently confirm a definitive meteorological thermal inversion.

## Analysis Pipeline

The application loads the prepared CAMS dataset and performs the following analysis operations:

1. Load the cleaned dataset.
2. Validate and clean data values.
3. Calculate descriptive statistics.
4. Compare inversion-indicator and non-inversion groups.
5. Perform correlation analysis.
6. Identify potential outliers using the Interquartile Range (IQR) method.
7. Generate three static graphs.
8. Generate two interactive animations.
9. Export statistical tables and analysis results.
10. Perform timestamp-level CO comparison and statistical hypothesis testing.

The timestamp-level comparison evaluates the percentage difference in mean CO concentrations between inversion-indicator and non-inversion profiles at timestamps where both groups are present.

### Statistical Methods

- Mean and median
- Sample standard deviation and variance
- Skewness
- Pearson correlation
- Interquartile Range (IQR) outlier detection
- One-sample t-test
- Wilcoxon signed-rank test
- 95% confidence interval for the mean percentage difference

Statistical results are interpreted as exploratory associations. Consecutive timestamps may not be independent, which is an important limitation of the hypothesis tests.

## Visualizations

### Static Graphs

1. CO Concentration Comparison
2. Average CO by Grid Location
3. Near-Surface Temperature Distribution

### Interactive Animations

1. CO Concentration Over Time
2. Inversion Indicator Distribution

The animations are displayed through the research dashboard and use interactive playback controls.

## Technologies Used

- Python
- Flask
- Flask-SQLAlchemy
- Flask-Login
- Flask-WTF
- SQLite
- Pandas
- NumPy
- SciPy
- Matplotlib
- Plotly
- HTML and CSS

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/dacuadycenallyson/EDS_TUPM-26-3491_Dacua.git
cd EDS_TUPM-26-3491_Dacua
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it:

**macOS/Linux:**

```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root directory.

Add a secret key:

```env
SECRET_KEY=replace_with_your_own_secret_key
```

Do not upload the `.env` file to GitHub.

### 5. Initialize the Database

Use the database initialization procedure defined in the application. The SQLite database should be created before account registration if it is not automatically initialized by the application.

### 6. Run the Application

```bash
python app.py
```

Open the application in your browser:

```text
http://127.0.0.1:5001
```

Register an account to access the protected research dashboard.

## Running the Analysis

1. Log in to the application.
2. Open the ENV-01 Research Dashboard.
3. Select **Run Analysis / Refresh Results**.
4. Wait for the analysis pipeline to complete.
5. Review the statistical tables, graphs, and animations.

The pipeline uses the existing processed CAMS dataset. It does not automatically download the original CAMS data.

## Limitations

- The study covers only a selected geographical grid and one month of data.
- The inversion indicator is a preliminary temperature-based proxy.
- The analysis identifies associations and does not establish causation.
- Timestamp-level statistical comparisons may be affected by temporal dependence.
- The findings should not be interpreted as direct proof that thermal inversion causes CO trapping.

## Author

**Dycen Allyson G. Dacua**  
Technological University of the Philippines – Manila  
Electronics Engineering Department  
Academic Year 2026–2027

## Repository

https://github.com/dacuadycenallyson/EDS_TUPM-26-3491_Dacua
