# No-Churn Telecom: Customer Churn Prediction with Flask Deployment

Machine learning project that predicts which telecom customers are likely to churn, ranks them so a retention campaign can target the highest-risk 15%, and serves the model through a simple Flask web app.

## Problem Statement
No-Churn Telecom is a telecom operator in Europe that wants to reduce customer churn. The goal is to build a model that scores every customer by churn risk, so the retention team can contact the right customers first.

## Dataset
- Source: MySQL table `telecom_churn_data` (about 240,000 customer records)
- Target: `churn` (1 = customer left, 0 = customer stayed); about 20% of customers churn
- Features: telecom partner, gender, age, state, city, registration date, number of dependents, estimated salary, calls made, SMS sent, data used

> The database password is not stored in the notebook. You will be asked for it when the connection cell runs.

## Workflow
1. **EDA**: data types, missing values, duplicates, distributions, boxplots, count plots, correlation heatmap, pair plot, and statistical tests (t-test, chi-square) of each feature against churn
2. **Data quality**: found impossible negative values in `calls_made`, `sms_sent` and `data_used`; clipped them to 0
3. **Preprocessing**: registration date converted to tenure and date parts, new ratio features, one-hot encoding, dropped identifiers (`customer_id`, `pincode`), `StandardScaler`
4. **Modeling**: Logistic Regression, Decision Tree, Random Forest, HistGradient Boosting, XGBoost, LightGBM, with a stratified train/test split and class weights for the 80/20 imbalance
5. **Evaluation**: ROC-AUC and PR-AUC (suitable for imbalanced data) instead of accuracy
6. **Diagnosis**: logistic regression coefficients, permutation importance, and a shuffled-label sanity check
7. **Campaign ranking**: top 15% of customers by churn probability are flagged (`CHURN-FLAG`), and lift over the baseline churn rate is measured
8. **Deployment**: the model, scaler, feature columns and cutoff are saved in one pickle file and served with Flask

## Key Findings
- All models score a ROC-AUC of about 0.50, and a model trained on shuffled labels scores the same, so the features in this dataset carry almost no usable signal for churn.
- Numeric features are close to uniform with skewness near 0, so a log transform was not needed.
- The campaign lift is about 1.0, so the ranking is no better than random selection on this data.
- The pipeline and web app are ready to be reused once richer data is available.

## Project Structure
```
├── app.py                    # Flask app (web page is built in)
├── churn_model.pkl           # saved model bundle created by the notebook
├── no-churn telecom.ipynb    # EDA, preprocessing, modeling, saves the pickle file
└── README.md
```

## How to Run

**1. Train and save the model**
1. Open `no-churn telecom.ipynb` in Jupyter or Google Colab
2. Run all cells in order and enter the database password when prompted
3. The last cells save `churn_model.pkl` in the same folder as `app.py`

**2. Start the web app**
```
pip install flask pandas numpy scikit-learn xgboost lightgbm
python app.py
```
Run these from inside the project folder. Open `http://127.0.0.1:5000`, fill in the customer details and click **Predict** to see the churn probability and whether the customer is in the high-risk group.

> Install the same scikit-learn, XGBoost and LightGBM versions that were used to create the pickle file. Only load pickle files you created yourself.

## Next Steps
- Collect data that usually drives churn: monthly bill, plan type, contract end date, complaints and support calls, network quality, usage trend over recent months
- Create interaction and trend features, then run feature selection and hyperparameter tuning
- Deploy the app to a cloud platform (for example Render) for public access

## Tech Stack
Python, pandas, NumPy, matplotlib, seaborn, scikit-learn, XGBoost, LightGBM, SciPy, SQLAlchemy, PyMySQL, Flask
