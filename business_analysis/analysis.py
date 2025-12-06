import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
import joblib

# ==========================================
# 1. DATA GATHERING & PREPROCESSING [cite: 40, 48, 49]
# ==========================================
print("Step 1: Loading and Preprocessing Data...")
df = pd.read_csv("data.csv")

# Handle missing values (TotalCharges has some blank strings)
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df['TotalCharges'] = df['TotalCharges'].fillna(df['TotalCharges'].mean())

# Encoding Categorical Variables
# The exam requires handling categorical variables [cite: 49]
label_encoders = {}
for column in df.select_dtypes(include=['object']).columns:
    if column != 'customerID':
        le = LabelEncoder()
        df[column] = le.fit_transform(df[column])
        label_encoders[column] = le

# Define X (Inputs) and y (Target) [cite: 35, 36]
X = df.drop(['Churn', 'customerID'], axis=1) # Drop ID as it's not a feature
y = df['Churn']

# ==========================================
# 2. EXPLORATORY DATA ANALYSIS (EDA) [cite: 44, 50]
# ==========================================
print("Step 2: Generating EDA Plots...")

## Correlation Heatmap [cite: 50]
plt.figure(figsize=(12, 8))
sns.heatmap(df.select_dtypes(include=[np.number]).corr(), annot=False, cmap='coolwarm')
plt.title("Feature Correlation Matrix")
plt.savefig("eda_heatmap.png") # Save for your report
print("   -> Saved 'eda_heatmap.png'")

# ==========================================
# 3. FEATURE SELECTION (Mutual Information) [cite: 52, 53]
# ==========================================
print("Step 3: Performing Feature Selection (Mutual Information)...")

# The exam explicitly suggests Mutual Information 
selector = SelectKBest(score_func=mutual_info_classif, k=10) # Select top 10 features
X_selected = selector.fit_transform(X, y)

# Get columns to keep
cols = selector.get_support(indices=True)
selected_features_names = X.columns[cols]
print(f"   -> Top 10 Features selected: {list(selected_features_names)}")

# Save a plot of feature importance
scores = selector.scores_[cols]
plt.figure(figsize=(10, 5))
sns.barplot(x=scores, y=selected_features_names)
plt.title("Top Features by Mutual Information Score")
plt.savefig("feature_importance.png") # Save for your report
print("   -> Saved 'feature_importance.png'")

# ==========================================
# 4. MODEL TRAINING & HYPERPARAMETER TUNING [cite: 65, 70]
# ==========================================
print("Step 4: Training with Hyperparameter Tuning (Grid Search)...")

X_train, X_test, y_train, y_test = train_test_split(X_selected, y, test_size=0.2, random_state=42)

# Define the parameter grid [cite: 68]
param_grid = {
    'n_estimators': [50, 100],
    'max_depth': [None, 10, 20],
    'min_samples_split': [2, 5]
}

# Grid Search to find best parameters 
rf = RandomForestClassifier(random_state=42)
grid_search = GridSearchCV(estimator=rf, param_grid=param_grid, cv=3, verbose=1)
grid_search.fit(X_train, y_train)

best_model = grid_search.best_estimator_
print(f"   -> Best Parameters: {grid_search.best_params_}")

# ==========================================
# 5. EVALUATION (Cross-Validation & Metrics) [cite: 75, 76]
# ==========================================
print("Step 5: Evaluating Model...")

# K-Fold Cross Validation 
cv_scores = cross_val_score(best_model, X_selected, y, cv=5)
print(f"   -> 5-Fold CV Accuracy: {cv_scores.mean():.4f}")

# Predictions
y_pred = best_model.predict(X_test)
y_prob = best_model.predict_proba(X_test)[:, 1]

# Classification Report [cite: 79]
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Confusion Matrix Plot [cite: 78]
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix")
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.savefig("confusion_matrix.png") # Save for report
print("   -> Saved 'confusion_matrix.png'")

# ROC Curve [cite: 80]
fpr, tpr, _ = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)
plt.figure()
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.title('Receiver Operating Characteristic (ROC)')
plt.legend(loc="lower right")
plt.savefig("roc_curve.png") # Save for report
print("   -> Saved 'roc_curve.png'")

# Save the best model for the App
joblib.dump(best_model, 'churn_model_optimized.pkl')
# Save the list of selected features so the app knows what to expect
joblib.dump(selected_features_names, 'selected_features.pkl') 
print("\n✅ Analysis Complete. Files ready for Report and App.")