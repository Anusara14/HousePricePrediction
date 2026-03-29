import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

print("=" * 60)
print("  House Sale Price Prediction — Ames Housing Dataset")
print("  Student: Anusara Ranasinghe | ADAI2401014")
print("=" * 60)

# --- 1. LOAD DATA ---
df = pd.read_csv('data/AmesHousing.csv')
print(f"\n[1] Loaded dataset: {df.shape[0]} rows, {df.shape[1]} columns")

# --- 2. DROP NON-INFORMATIVE COLUMNS ---
df.drop(columns=['Order', 'PID'], inplace=True)

# --- 3. HANDLE MISSING VALUES ---
# Categorical: NaN means feature does not exist
none_cols = ['Pool QC', 'Misc Feature', 'Alley', 'Fence', 'Fireplace Qu',
             'Garage Type', 'Garage Finish', 'Garage Qual', 'Garage Cond',
             'Bsmt Qual', 'Bsmt Cond', 'Bsmt Exposure',
             'BsmtFin Type 1', 'BsmtFin Type 2', 'Mas Vnr Type']
for col in none_cols:
    df[col] = df[col].fillna('None')

# Numeric: NaN means zero (no garage/basement)
zero_cols = ['Garage Yr Blt', 'Garage Area', 'Garage Cars', 'Mas Vnr Area',
             'BsmtFin SF 1', 'BsmtFin SF 2', 'Bsmt Unf SF', 'Total Bsmt SF',
             'Bsmt Full Bath', 'Bsmt Half Bath']
for col in zero_cols:
    df[col] = df[col].fillna(0)

# Remaining: median for numeric, mode for categorical
for col in df.select_dtypes(include=[np.number]).columns:
    df[col] = df[col].fillna(df[col].median())
for col in df.select_dtypes(include=['object']).columns:
    df[col] = df[col].fillna(df[col].mode()[0])

print(f"[2] Missing values handled: {df.isnull().sum().sum()} remaining")

# --- 4. REMOVE OUTLIERS ---
before = len(df)
df = df[~((df['Gr Liv Area'] > 4000) & (df['SalePrice'] < 200000))]
print(f"[3] Outliers removed: {before - len(df)} rows ({len(df)} remaining)")

# --- 5. FEATURE ENGINEERING ---
df['TotalSF'] = df['1st Flr SF'] + df['2nd Flr SF'] + df['Total Bsmt SF']
df['TotalBath'] = (df['Full Bath'] + df['Half Bath'] * 0.5 +
                   df['Bsmt Full Bath'] + df['Bsmt Half Bath'] * 0.5)
df['HouseAge'] = df['Yr Sold'] - df['Year Built']
df['RemodAge'] = df['Yr Sold'] - df['Year Remod/Add']
df['IsRemodeled'] = (df['Year Built'] != df['Year Remod/Add']).astype(int)
df['HasPool'] = (df['Pool Area'] > 0).astype(int)
df['HasGarage'] = (df['Garage Area'] > 0).astype(int)
print("[4] Feature engineering: 7 new features created")

# --- 6. LOG TRANSFORM TARGET ---
y = np.log1p(df['SalePrice'])
X = pd.get_dummies(df.drop(columns=['SalePrice']), drop_first=True)
print(f"[5] Encoded features: {X.shape[1]} columns")

# --- 7. TRAIN-TEST SPLIT ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)
print(f"[6] Split: {X_train.shape[0]} train / {X_test.shape[0]} test")

# --- 8. SCALE FEATURES ---
sc = StandardScaler()
X_train_s = sc.fit_transform(X_train)
X_test_s = sc.transform(X_test)
print("[7] Features scaled (StandardScaler, fit on train only)")

# --- 9. TRAIN ALL MODELS ---
print("\n" + "=" * 60)
print("  MODEL TRAINING AND EVALUATION")
print("=" * 60)

models = {
    'Linear Regression': LinearRegression(),
    'Ridge (L2, alpha=10)': Ridge(alpha=10),
    'Lasso (L1, alpha=0.001)': Lasso(alpha=0.001, max_iter=20000),
}

results = {}
for name, model in models.items():
    model.fit(X_train_s, y_train)
    y_pred = model.predict(X_test_s)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    results[name] = {'RMSE': rmse, 'R2': r2, 'MAE': mae, 'preds': y_pred}
    print(f"\n  {name}")
    print(f"    RMSE: {rmse:.4f}  |  R2: {r2:.4f}  |  MAE: {mae:.4f}")

# --- 10. BEST MODEL AND SAMPLE PREDICTIONS ---
best_name = min(results, key=lambda k: results[k]['RMSE'])
best_preds = results[best_name]['preds']

print("\n" + "=" * 60)
print(f"  BEST MODEL: {best_name}")
print(f"  RMSE: {results[best_name]['RMSE']:.4f}")
print(f"  R2:   {results[best_name]['R2']:.4f}")
print("=" * 60)

print("\n  Sample Predictions (first 10 houses):")
print(f"  {'Actual':>12s}  {'Predicted':>12s}  {'Error':>10s}")
print("  " + "-" * 38)
for a, p in zip(np.expm1(y_test.values[:10]), np.expm1(best_preds[:10])):
    err = p - a
    print(f"  ${a:>10,.0f}  ${p:>10,.0f}  ${err:>+9,.0f}")

avg_err = np.abs((np.expm1(best_preds) - np.expm1(y_test.values)) / np.expm1(y_test.values) * 100).mean()
print(f"\n  Average prediction error: {avg_err:.1f}%")
print("\n  Done. Model trained and evaluated successfully.")
