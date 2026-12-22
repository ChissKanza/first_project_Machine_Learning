# Immo Predictor: house price and building type prediction

A machine learning project that estimates a house's **sale price** (regression) and predicts its **building type** (classification), served through a Streamlit web app.

**Live demo:** https://firstprojectmachinelearning-krts4d3unkfpcjz6irvtgt.streamlit.app/

Author: Christian Mugeni Kanza, Master's in AI & Data Science (course project).

## The problem

Valuing a property quickly and consistently is hard without an expert. This project tests how far simple, explainable models can go with 15 common features (surface, rooms, quality, year built, garage, neighbourhood, etc.).

## Data

- File: `data/housing_data.csv`, 1,500 houses, 18 columns.
- The columns follow the naming of the Ames Housing dataset (`GrLivArea`, `OverallQual`, `Neighborhood`, ...).
- **Source:** dataset provided for the course. The column names follow Ames Housing, but the values behave like synthetic data: living area is not correlated with the number of rooms (r = −0.01), whereas in real housing data the two are strongly linked.

## What the app does

The app (`app.py`) has four pages:

1. **Price prediction:** enter a house's features and get an estimated price.
2. **Classification:** predict the building type (`1Fam`, `2fmCon`, `Duplex`, `Twnhs`, `TwnhsE`).
3. **Analytics dashboard:** explore the dataset.
4. **Model report:** metrics and parameters of the trained models.

## Method

The notebook `prediction_intelligente_ immobiliere_Notebook.ipynb` covers the full workflow:

1. Exploratory analysis (distributions, correlations, missing values).
2. Pre-processing in scikit-learn `Pipeline`s (numeric and categorical features).
3. Model selection with `GridSearchCV` and cross-validation.
4. Saving the best models to `models/`.

## Results

Scores on a held-out test set (20 % of the data), from `models/metadata.json`:

| Task | Model | Metric | Score |
|---|---|---|---|
| Regression | Random Forest | R² | **0.803** |
| Regression | Random Forest | MAE | about $14,800 |
| Regression | Decision Tree | R² | 0.604 |
| Classification | Random Forest | Accuracy / F1 | 0.587 / 0.44 |
| Classification | SVM | Accuracy / F1 | 0.470 / 0.42 |

## Limitations

- **Building type cannot be predicted from this dataset.** 59 % of the houses are `1Fam`, so always answering `1Fam` already scores about 59 % accuracy, the same as the best model (58.7 %). A later check with 5-fold cross-validation confirms the cause: with class weights, random forest, gradient boosting and logistic regression all reach a balanced accuracy of about 0.20, which is chance level for 5 classes. The building type is independent of every feature (average surface, lot area, quality and price are nearly identical across the 5 types). No model can learn it here; the classification page is kept to show the method, not as a usable model.
- 1,500 rows is a small dataset; scores may vary on new data.
- Prices are in US dollars and follow the dataset, not any real local market.

## Run it locally

```bash
git clone https://github.com/ChissKanza/first_project_Machine_Learning.git
cd first_project_Machine_Learning
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501.

## Project structure

```
app.py                     Streamlit app (4 pages)
utils.py                   model loading, prediction and price formatting
prediction_intelligente_ immobiliere_Notebook.ipynb   full ML notebook
requirements.txt           Python dependencies
data/housing_data.csv      dataset
data/plots/                figures from the analysis
models/                    trained models (.pkl) and metadata.json
```

The trained models are kept in the repository on purpose: the online demo loads them directly.

## Possible improvements

- Retrain the classification task on the real Ames Housing data, where building type does depend on the features.
- Add simple tests for `utils.py`.
- Try gradient boosting models for the regression task.

## License

MIT, see [LICENSE](LICENSE).
