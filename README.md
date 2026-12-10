# Titanic Survival Prediction

This project explores the Titanic passenger dataset and trains a logistic regression model to predict whether a passenger survived. The analysis and model are implemented in a Jupyter notebook.

## Project files

- `main.ipynb` — data exploration, preprocessing, model training, and evaluation.
- `Titanic-Dataset.csv` — passenger data used by the notebook.

## Requirements

- Python 3.9 or later
- Jupyter Notebook
- pandas
- NumPy
- Matplotlib
- Seaborn
- scikit-learn 1.4 or later

Install the packages with:

```bash
python -m pip install pandas numpy matplotlib seaborn "scikit-learn>=1.4" jupyter
```

## Run the notebook

1. Place `main.ipynb` and `Titanic-Dataset.csv` in the same directory.
2. In the notebook's data-loading cell, use a relative path:

   ```python
   df = pd.read_csv("Titanic-Dataset.csv")
   ```

   The notebook currently contains a machine-specific absolute path, which will need to be updated on other computers.
3. Start Jupyter and open the notebook:

   ```bash
   jupyter notebook main.ipynb
   ```

4. Run the cells from top to bottom.

## Workflow

The notebook:

1. Separates `Survived` as the target from the passenger features.
2. Splits the data into training and test sets.
3. Handles missing values and derives a `Deck` feature from `Cabin`.
4. One-hot encodes `Sex`, `Embarked`, and `Deck`, and scales selected numeric features.
5. Removes selected training-set outliers.
6. Fits a logistic regression model and evaluates its predictions using root mean squared error (RMSE).

The notebook's recorded RMSE is approximately `0.4727`. RMSE is an error measure, not an accuracy percentage.

## Execution note

Before rerunning the notebook, update the missing-value cells to avoid assigning the return value of `fillna` when using `inplace=True`. For example:

```python
X_Train["Age"] = X_Train["Age"].fillna(X_Train["Age"].median())
```

Use the same pattern for the other columns being imputed.
