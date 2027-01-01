# LabBench 🔬

**An engineering laboratory and scientific data-analysis toolkit built with Python and Streamlit.**

LabBench is a personal project designed to simplify the processing and visualisation of experimental data.

## Features

- Import experimental measurements from CSV files.
- Select variables for X and Y axes.
- Configure measurement uncertainty independently for each axis:
  - No uncertainty
  - Manually entered uncertainty
  - Uncertainty imported from a CSV column
- Generate experimental graphs with error bars.
- Calculate linear best-fit regression.
- Estimate steepest and shallowest graphical fits.
- Display regression equations and uncertainty estimates.
- View descriptive statistics.

## Installation

Clone this repository:

```bash
git clone git https://github.com/easonshifope-dev/LabBench.git
cd LabBench
```

Create a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Run LabBench:

```bash
python -m streamlit run app.py
```

## Input data

LabBench currently accepts CSV files containing at least two numerical columns.

Additional numerical columns can be selected as measurement-uncertainty data.

## Current development status

LabBench is under active development. Some analytical features, particularly graphical worst-fit uncertainty estimates, are still being refined.
https://labbench1.streamlit.app/
Feedback and suggestions are welcome.

## Technology

- Python
- Streamlit
- NumPy
- Pandas
- Matplotlib
- SciPy
