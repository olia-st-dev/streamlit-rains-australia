import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

# 1. Завантаження даних
df = pd.read_csv("data/weatherAUS.csv.zip")
df = df.dropna(subset=["RainToday", "RainTomorrow"])

# 2. Поділ за часом: train < 2015, validation = 2015, test > 2015
year = pd.to_datetime(df["Date"]).dt.year
train_df, val_df, test_df = df[year < 2015], df[year == 2015], df[year > 2015]

# 3. Ознаки та ціль
target = "RainTomorrow"
input_cols = [c for c in df.columns if c not in ("Date", target)]
numeric_cols = df[input_cols].select_dtypes(include="number").columns.tolist()
categorical_cols = [c for c in input_cols if c not in numeric_cols]

# 4. Препроцесинг: імпутація, масштабування, кодування
preprocessor = ColumnTransformer([
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="mean")),
        ("scaler", MinMaxScaler()),
    ]), numeric_cols),
    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]), categorical_cols),
])

# 5. Модель (глибину обмежено, щоб файл був невеликим і менше перенавчання)
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(class_weight="balanced",
        n_estimators=100, max_depth=21, min_samples_leaf=5,
        n_jobs=-1, random_state=42)),
])
model.fit(train_df[input_cols], train_df[target])

# 6. Оцінка якості
for name, part in [("Train", train_df), ("Validation", val_df), ("Test", test_df)]:
    pred = model.predict(part[input_cols])
    proba = model.predict_proba(part[input_cols])[:, 1]
    print(f"{name}: accuracy={accuracy_score(part[target], pred):.4f}, "
          f"ROC AUC={roc_auc_score(part[target] == 'Yes', proba):.4f}")
print(classification_report(test_df[target], model.predict(test_df[input_cols])))

# 7. Збереження всього потрібного для застосунку
joblib.dump({
    "model": model,
    "input_cols": input_cols,
    "numeric_cols": numeric_cols,
    "categorical_cols": categorical_cols,
    "numeric_stats": train_df[numeric_cols].agg(["min", "median", "max"]).to_dict(),
    "categories": {c: sorted(train_df[c].dropna().unique().tolist())
                   for c in categorical_cols},
}, "models/model.joblib", compress=3)
print("Модель збережено у models/model.joblib")
