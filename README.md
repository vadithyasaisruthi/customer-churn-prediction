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

## Experimental Results

### Dataset Summary

- Total customer records: 7,043
- Training samples: 5,634
- Testing samples: 1,409
- Train-test split: 80:20
- Majority class baseline accuracy: 73.46%

### Model Performance

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Logistic Regression | 80.55% | 65.72% | 55.88% | 60.40% |
| Random Forest | 78.07% | 61.17% | 47.59% | 53.53% |
| Gradient Boosting | 80.62% | 67.35% | 52.41% | 58.95% |

### Class Distribution

![Class Distribution](class_distribution.png)

### Model Comparison

![Model Comparison](model_comparison.png)

### Results and Discussion

Gradient Boosting achieved the highest accuracy of 80.62%, while Logistic Regression achieved the highest recall and F1-score.

The dataset contains more retained customers than churned customers, making accuracy alone insufficient for evaluating model performance. Precision, recall and F1-score were therefore considered during model comparison.

Logistic Regression demonstrated a better balance between precision and recall in this experiment, making it a suitable option for identifying customers at risk of leaving.

### Future Improvements

- Hyperparameter tuning using cross-validation.
- Class imbalance handling using class weights or SMOTE.
- Feature importance and explainable AI analysis.
- Decision threshold optimization.
- Deployment using Streamlit.

### Conclusion

The project demonstrates the application of supervised machine learning to customer churn prediction and highlights the importance of selecting appropriate evaluation metrics based on business objectives.
