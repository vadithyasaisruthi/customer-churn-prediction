# Customer Churn Prediction

Educational classification project comparing logistic regression, random forest and gradient boosting on the IBM Telco Customer Churn sample dataset.

## Run

```bash
pip install -r requirements.txt
python main.py
```

The script attempts to retrieve the public sample CSV from IBM's GitHub repository. If unavailable, obtain the dataset from the source below and run `python main.py --csv path/to/data.csv`.

## Method

- Remove customer identifiers and convert TotalCharges to numeric.
- Use a stratified 80/20 train/test split with seed 42.
- Fit imputation, scaling and categorical encoding only on training data.
- Compare accuracy, precision, recall and F1 for the churn class, alongside majority-class baseline accuracy.
- Generate confusion matrices, class distribution and model comparison plots.

## Results

Run the script to generate results.txt and PNG plots. No real-dataset performance is claimed before execution. The test comparison is exploratory; a separate validation set or cross-validation is needed for model selection and tuning.

## Dataset and limitations

Source: https://github.com/IBM/telco-customer-churn-on-icp4d (IBM sample dataset). This is an educational prototype, not a production churn system. Dataset rights remain with the original provider.
