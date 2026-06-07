import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
import joblib

# --- 1. DATA PREP ---
df = pd.read_csv('telco_churn.csv')
df = df.drop('customerID', axis=1)
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df = df.dropna()

X = df.drop('Churn', axis=1)
y = df['Churn'].map({'Yes': 1, 'No': 0})
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- 2. THE PREPROCESSOR ---
numeric_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
categorical_cols = [col for col in X_train.columns if col not in numeric_cols]

preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_cols)
    ])

# --- 3. THE RANDOM FOREST PIPELINE ---
rf_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('model', RandomForestClassifier(random_state=42))
])

# --- 4. GRIDSEARCH (The Auto-Tuner) ---
# We are telling it to try 4 different combinations (50x5, 50x10, 100x5, 100x10)
param_grid = {
    'model__n_estimators': [50, 100],
    'model__max_depth': [5, 10]
}

print("Running GridSearch... (Testing different settings, please wait 10-20 seconds)")
grid_search = GridSearchCV(rf_pipeline, param_grid, cv=3)
grid_search.fit(X_train, y_train)

# --- 5. EVALUATE & EXPORT ---
print(f"\n🎯 Best settings found: {grid_search.best_params_}")
print(f"✅ Final Tuned Accuracy: {grid_search.score(X_test, y_test) * 100:.2f}%")

# Save the final, perfectly tuned machine!
joblib.dump(grid_search.best_estimator_, 'churn_pipeline.joblib')
print("💾 SUCCESS! Entire pipeline exported as 'churn_pipeline.joblib'")