# Steam Reviews Dashboard — Thendo Mbedzi

A data analysis and NLP modelling project built for GameVault Publishing to identify games with strong acquisition potential using 14,617 Steam reviews but only 14610 analysed (7 had no review or rating) across 23 games (2010–2019).

------------------------------------------------------------------------------------

## What this does

- Cleans and analyses the Steam reviews dataset (EDA, statistical tests)
- Builds a TF-IDF + Logistic Regression NLP model to classify review sentiment
- Exports findings to 'analysis_results.json'
- Renders everything in an interactive single-page dashboard ('index.html')

------------------------------------------------------------------------------------

## Project structure

```
├── index.html            ← open this in a browser to view the dashboard
├── steam_reviews.csv     ← dataset (must stay in the same folder as index.html)
├── analyse.py            ← full analysis pipeline: EDA + stats + NLP model
├── analysis_results.json ← will  only be generated after running analyse.py
├── requirements.txt      ← Python dependencies
└── README.md
```

------------------------------------------------------------------------------------

## Running the analysis

**Requirements:** Python 3.8+

```bash
pip install -r requirements.txt
python3 analyse.py
```

This generates 'analysis_results.json'. 

-----------------------------------------------------------------------------------

## Viewing the dashboard

The dashboard reads 'analysis_results.json' and 'steam_reviews.csv' dynamically, so it needs a local server — opening 'index.html' directly will cause a CORS error.

**Option 1 — VS Code Live Server**
Right-click 'index.html' → Open with Live Server

**Option 2 — Python(i used this one)**
```bash
python3 -m http.server 8000
```
Then open 'http://localhost:8000'


-----------------------------------------------------------------------------------

## AI use disclosure

This project was built by Thendo Mbedzi. Claude AI assistance was only used to review and verify the analysis workflow and documentation steps,

----------------------------------------------------------------------------------

## Tech

- **Python** — pandas, scikit-learn, scipy
- **Chart.js 4.4.1** — all dashboard charts
- **PapaParse 5.4.1** — CSV parsing in-browser
- **React 18** — dashboard UI (loaded from CDN, no build step)