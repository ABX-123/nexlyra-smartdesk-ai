# Nexlyra Smartdesk AI

## Description

This project is a small AI/ML decision-support prototype for a software engineering and digital services company. The system will use support ticket details available at submission time to estimate whether a support ticket may exceed its target resolution time.

## Build Instructions

To run the notebook files (Exploratory Data Analysis, cleaning, training and evaluation):
```
git clone https://github.com/ABX-123/nexlyra-smartdesk-ai.git
cd nexlyra-smartdesk-ai
cd notebooks
python -m jupyterlab
```
then open `EDA.ipynb`, `cleaning.ipynb`, `training.ipynb` or `evaluation.ipynb` accordingly.


To run the streamlit application, that offers a simple GUI for setting up a support ticket and predicting its risk:
```
git clone https://github.com/ABX-123/nexlyra-smartdesk-ai.git
cd nexlyra-smartdesk-ai
cd app
python -m streamlit run ./streamlit_app.py
```

## Project Structure

Here are the project structure details
```
smartdesk-ai/
  app/                  (streamlit application with a helper script)
  data/                 (original CSV file, derived data file)
  models/		(saved pipeline and improved pipeline of the candidate model)
  notebooks/            (EDA, cleaning, training, evaluation)
  reports/              (data dictionary, summary, model card, written reports, ...)
  screenshots/          (chart screenshots)
  README.md
  requirements.txt
```