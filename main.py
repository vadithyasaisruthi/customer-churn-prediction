import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, ConfusionMatrixDisplay

URL = 'https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv'

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--csv', default=URL)
    args = p.parse_args()
    df = pd.read_csv(args.csv)
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    y = df.pop('Churn').map({'Yes': 1, 'No': 0})
    X = df.drop(columns=['customerID'], errors='ignore')
    numeric = X.select_dtypes(include='number').columns.tolist()
    categorical = X.select_dtypes(exclude='number').columns.tolist()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.2, random_state=42, stratify=y)
    models = {'Logistic Regression': LogisticRegression(max_iter=1000), 'Random Forest': RandomForestClassifier(n_estimators=150, random_state=42), 'Gradient Boosting': GradientBoostingClassifier(random_state=42)}
    rows = []
    for name, model in models.items():
        prep = ColumnTransformer([('num', make_pipeline(SimpleImputer(strategy='median'), StandardScaler()), numeric), ('cat', make_pipeline(SimpleImputer(strategy='most_frequent'), OneHotEncoder(handle_unknown='ignore', sparse_output=False)), categorical)])
        pipe = make_pipeline(prep, model)
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        rows.append(dict(model=name, accuracy=accuracy_score(y_test,pred), precision=precision_score(y_test,pred,zero_division=0), recall=recall_score(y_test,pred,zero_division=0), f1=f1_score(y_test,pred,zero_division=0)))
        ConfusionMatrixDisplay.from_predictions(y_test,pred,display_labels=['Stay','Churn'])
        plt.title(name); plt.tight_layout(); plt.savefig(name.lower().replace(' ','_')+'_confusion.png'); plt.close()
    results = pd.DataFrame(rows)
    print(results.to_string(index=False))
    Path('results.txt').write_text(f'Rows: {len(X)}\nTrain: {len(X_train)}\nTest: {len(X_test)}\nMajority baseline accuracy: {max(y_test.mean(),1-y_test.mean()):.4f}\n'+results.to_string(index=False)+'\n')
    results.set_index('model').plot.bar(ylim=(0,1), rot=15)
    plt.ylabel('Score'); plt.tight_layout(); plt.savefig('model_comparison.png'); plt.close()
    y.value_counts().rename(index={0:'Stay',1:'Churn'}).plot.bar(rot=0)
    plt.ylabel('Customers'); plt.tight_layout(); plt.savefig('class_distribution.png'); plt.close()

if __name__ == '__main__':
    main()
