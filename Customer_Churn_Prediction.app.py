from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import joblib
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
 
app = Flask(__name__)
 
MODEL_PATH = "Customer_Churn_Prediction.pkl"
model = None
 
def build_and_train_demo_model():
    """Train a demo model with synthetic data if no saved model exists."""
    np.random.seed(42)
    n = 2000
 
    df = pd.DataFrame({
        'Age': np.random.randint(18, 70, n),
        'Gender': np.random.choice(['Male', 'Female'], n),
        'Tenure': np.random.randint(1, 60, n),
        'Usage Frequency': np.random.randint(1, 30, n),
        'Support Calls': np.random.randint(0, 10, n),
        'Payment Delay': np.random.randint(0, 30, n),
        'Subscription Type': np.random.choice(['Basic', 'Standard', 'Premium'], n),
        'Contract Length': np.random.choice(['Monthly', 'Quarterly', 'Annual'], n),
        'Total Spend': np.random.uniform(100, 1000, n),
        'Last Interaction': np.random.randint(1, 30, n),
    })
 
    df['Avg_Spend'] = df['Total Spend'] / (df['Tenure'] + 1)
    df['Support_Ratio'] = df['Support Calls'] / (df['Tenure'] + 1)
    df['Payment_Risk'] = df['Payment Delay'] * df['Support Calls']
    df['Usage_Intensity'] = df['Usage Frequency'] / (df['Tenure'] + 1)
    df['Engagement'] = df['Usage Frequency'] + df['Last Interaction']
 
    churn_score = (
        (df['Support Calls'] * 0.3) +
        (df['Payment Delay'] * 0.2) +
        ((30 - df['Tenure']) * 0.1) +
        np.random.normal(0, 1, n)
    )
    df['Churn'] = (churn_score > churn_score.median()).astype(int)
 
    X = df.drop('Churn', axis=1)
    y = df['Churn']
 
    num_cols = ['Age', 'Tenure', 'Usage Frequency', 'Support Calls', 'Payment Delay',
                'Total Spend', 'Last Interaction', 'Avg_Spend', 'Support_Ratio',
                'Payment_Risk', 'Usage_Intensity', 'Engagement']
    cat_cols = ['Gender', 'Subscription Type', 'Contract Length']
 
    num_pipeline = Pipeline([
        ("imp", SimpleImputer(strategy='median')),
        ("scl", StandardScaler())
    ])
    cat_pipeline = Pipeline([
        ('imp', SimpleImputer(strategy='most_frequent')),
        ('scl', OneHotEncoder(sparse_output=False, handle_unknown='ignore'))
    ])
    preprocessing = ColumnTransformer([
        ("Num", num_pipeline, num_cols),
        ("cat", cat_pipeline, cat_cols),
    ])
 
    pipeline = Pipeline([
        ("cleaning", preprocessing),
        ("model", RandomForestClassifier(n_estimators=100, random_state=42))
    ])
    pipeline.fit(X, y)
    joblib.dump(pipeline, MODEL_PATH)
    print("Demo model trained and saved.")
    return pipeline
 
 
def load_model():
    global model
    if os.path.exists(MODEL_PATH):
        try:
            model = joblib.load(MODEL_PATH)
            print("Model loaded from file.")
        except Exception as e:
            print(f"Could not load model: {e}. Training demo model...")
            model = build_and_train_demo_model()
    else:
        print("No saved model found. Training demo model...")
        model = build_and_train_demo_model()
 
 
@app.route('/')
def index():
    return render_template('index.html')
 
 
@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
 
        age = float(data['age'])
        gender = data['gender']
        tenure = float(data['tenure'])
        usage_freq = float(data['usage_frequency'])
        support_calls = float(data['support_calls'])
        payment_delay = float(data['payment_delay'])
        subscription = data['subscription_type']
        contract = data['contract_length']
        total_spend = float(data['total_spend'])
        last_interaction = float(data['last_interaction'])
 
        avg_spend = total_spend / (tenure + 1)
        support_ratio = support_calls / (tenure + 1)
        payment_risk = payment_delay * support_calls
        usage_intensity = usage_freq / (tenure + 1)
        engagement = usage_freq + last_interaction
 
        input_df = pd.DataFrame([{
            'Age': age,
            'Gender': gender,
            'Tenure': tenure,
            'Usage Frequency': usage_freq,
            'Support Calls': support_calls,
            'Payment Delay': payment_delay,
            'Subscription Type': subscription,
            'Contract Length': contract,
            'Total Spend': total_spend,
            'Last Interaction': last_interaction,
            'Avg_Spend': avg_spend,
            'Support_Ratio': support_ratio,
            'Payment_Risk': payment_risk,
            'Usage_Intensity': usage_intensity,
            'Engagement': engagement
        }])
 
        prediction = model.predict(input_df)[0]
        proba = model.predict_proba(input_df)[0]
        churn_prob = round(float(proba[1]) * 100, 1)
        stay_prob = round(float(proba[0]) * 100, 1)
 
        risk_factors = []
        if support_calls >= 5:
            risk_factors.append(f"Yüksək dəstək zəngləri ({int(support_calls)})")
        if payment_delay >= 15:
            risk_factors.append(f"Gecikmiş ödəniş ({int(payment_delay)} gün)")
        if tenure <= 6:
            risk_factors.append(f"Qısa müddətli müştəri ({int(tenure)} ay)")
        if usage_freq <= 5:
            risk_factors.append(f"Aşağı istifadə tezliyi ({int(usage_freq)})")
        if last_interaction >= 20:
            risk_factors.append(f"Son əlaqə çox qədimdir ({int(last_interaction)} gün)")
 
        return jsonify({
            'prediction': int(prediction),
            'churn_probability': churn_prob,
            'stay_probability': stay_prob,
            'risk_factors': risk_factors,
            'label': 'Tərk Edəcək' if prediction == 1 else 'Qalacaq'
        })
 
    except Exception as e:
        return jsonify({'error': str(e)}), 400
 
 
if __name__ == '__main__':
    load_model()
    print("\n✅ Server başladı: http://127.0.0.1:5000\n")
    app.run(debug=True, port=5000)