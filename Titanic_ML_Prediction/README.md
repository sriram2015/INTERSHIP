# Titanic Survival Prediction Using Machine Learning

## Project overview
This project builds supervised classification models to predict whether a passenger survived the Titanic disaster using passenger information.

## Algorithms
- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier

## Workflow
1. Load the Titanic dataset.
2. Separate the target (`survived`) from input features.
3. Split data into training and testing sets (80:20, stratified).
4. Impute missing values, scale numeric features, and one-hot encode categorical features using a pipeline.
5. Train three classification models.
6. Compare accuracy, precision, recall, F1-score, and ROC-AUC.
7. Save confusion matrices, model comparison chart, ROC curve, and metrics.

## Project files
- `Titanic_ML_Prediction.ipynb` — step-by-step notebook.
- `train_models.py` — standalone training script.
- `requirements.txt` — dependencies.
- `outputs/` — generated charts and CSV metrics after running.

## Run locally
```bash
python -m pip install -r requirements.txt
python train_models.py
```

To use the notebook, open `Titanic_ML_Prediction.ipynb` in Jupyter Notebook or VS Code and run the cells from top to bottom.

The script/notebook downloads `titanic.csv` from the public seaborn-data GitHub repository if the file is not present locally. An internet connection is required for the first download.

## Target meaning
- `0` = Did not survive
- `1` = Survived

## Notes
- Preprocessing is fitted on training data through scikit-learn pipelines to reduce data leakage.
- `class`, `alive`, `who`, `adult_male`, `embark_town`, and `deck` are excluded to avoid duplicated target information, redundant encodings, or a highly incomplete feature.
- The model comparison is based on a fixed stratified 80/20 split. Metrics are educational estimates and are not a guarantee of performance on other data.
