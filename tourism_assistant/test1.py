import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import joblib

# 1. Load the dataset
print("Loading data...")
data = pd.read_csv("data.csv")

# 2. Basic Data Cleaning
# 'TotalCharges' is stored as text, convert it to numbers
data['TotalCharges'] = pd.to_numeric(data['TotalCharges'], errors='coerce')
data['TotalCharges'] = data['TotalCharges'].fillna(0)

# 3. Select only the features we want to use for the app (Keep it simple)
# We will use: Tenure, MonthlyCharges, TotalCharges, Gender, Contract
features = ['tenure', 'MonthlyCharges', 'TotalCharges', 'gender', 'Contract']
target = 'Churn'

X = data[features]
y = data[target]

# 4. Convert text data to numbers (Encoding)
# Machine learning only understands numbers, not "Male"/"Female"
print("Encoding data...")
le_gender = LabelEncoder()
X.loc[:, 'gender'] = le_gender.fit_transform(X['gender'])

le_contract = LabelEncoder()
X.loc[:, 'Contract'] = le_contract.fit_transform(X['Contract'])

# 5. Train the Model
print("Training model...")
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X, y)

# 6. Save the model and the encoders
# We need to save the encoders too, so the app knows that "Male" = 1 (or 0)
print("Saving model to file...")
joblib.dump(model, 'churn_model.pkl')
joblib.dump(le_gender, 'le_gender.pkl')
joblib.dump(le_contract, 'le_contract.pkl')

print("Success! Model saved as 'churn_model.pkl'")