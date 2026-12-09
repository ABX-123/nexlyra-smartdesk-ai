# Nexlyra Smartdesk AI

## Description

This project is a small AI/ML decision-support prototype for a software engineering and digital services company. The system will use support ticket details available at submission time to estimate whether a support ticket may exceed its target resolution time.

## Build Instructions

Since the project is incomplete, the only runnable files are the Exploratory Data Analysis, Cleaning and training notebooks, to run them:
```
git clone https://github.com/ABX-123/nexlyra-smartdesk-ai.git
cd nexlyra-smartdesk-ai
cd notebooks
python -m jupyterlab
```
then open `EDA.ipynb`, `cleaning.ipynb` or `training.ipynb` accordingly.

## Project Structure

Regarding other files, this is how they are structured
```
smartdesk-ai/
  data/                 (original CSV file, derived data file)
  models/				(saved pipeline of the candidate model)
  notebooks/            (EDA, cleaning, training)
  reports/              (data dictionary, summary, Written Tasks (explain, compare, draw, ...))
  screenshots/          (chart screenshots)
  README.md
```