# ENV-01: Thermal Inversion and CO Trapping

## Project Overview

ENV-01 is a Flask-based web application that explores the relationship between atmospheric thermal inversion and carbon monoxide (CO) concentration using data from the Copernicus Atmosphere Monitoring Service (CAMS) Global Reanalysis EAC4.

The project analyzes atmospheric data over the Philippines for December 1–31, 2024, to examine differences in CO concentration under identified thermal inversion and non-inversion conditions.

## Objectives

- Analyze atmospheric temperature and carbon monoxide data.
- Identify potential thermal inversion conditions using atmospheric model-level data.
- Compare CO concentrations between inversion and non-inversion groups.
- Present research findings through statistical summaries, graphs, and animations.
- Provide an interactive dashboard for exploring the results.

## Technologies Used

- Python
- Flask
- HTML, CSS, and JavaScript
- Pandas and NumPy
- Matplotlib and Plotly
- SciPy
- Xarray and NetCDF4
- SQLite

## Main Features

- User registration and login
- Research dashboard
- Statistical summaries and comparisons
- CO concentration visualizations
- Temperature distribution graph
- Interactive data animations
- Analysis of atmospheric conditions

## Dataset

**Source:** Copernicus Atmosphere Monitoring Service (CAMS) Global Reanalysis EAC4

**Coverage:** December 1–31, 2024

**Temporal Resolution:** 3-hourly

**Spatial Coverage:** Selected grid points covering parts of the Philippines

The dataset contains atmospheric variables used to examine temperature profiles, pressure, and carbon monoxide concentration.

## Project Structure

```text
Lab10_Flask_Dacua/
│
├── analysis/
│   ├── pipeline.py
│   ├── create_visualizations.py
│   ├── create_animations.py
│   └── other analysis scripts
│
├── data/
│   ├── raw/
│   └── processed/
│
├── outputs/
│   ├── graphs/
│   └── animations/
│
├── templates/
│   └── research/
│       └── dashboard.html
│
├── static/
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/dacuadycenallyson/Lab10_Flask_Dacua.git
cd Lab10_Flask_Dacua
```

### 2. Create a virtual environment

```bash
python3 -m venv venv
```

### 3. Activate the virtual environment

For macOS and