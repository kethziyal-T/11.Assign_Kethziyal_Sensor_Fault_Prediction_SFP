# 1. Import Libraries

import numpy as np
import pandas as pd
import pickle
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, GridSearchCV

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    classification_report,
    f1_score,
    precision_recall_curve
)

from imblearn.pipeline import Pipeline as IMBPipeline
from imblearn.over_sampling import SMOTE


# 2. Load Dataset

dataset = pd.read_csv("final_selected_sensor_data.csv")

print("Dataset Information:")
print(dataset.info())

print("\nTarget Distribution:")
print(dataset["Failure_Within_7_Days"].value_counts())


# 3. Input and Output Separation

feature_columns = [
    "Operational_Hours",
    "Temperature_C",
    "Vibration_mms",
    "Oil_Level_pct"
]

indep_X = dataset[feature_columns]
dep_Y = dataset["Failure_Within_7_Days"]


# 4. Train-Test Split

X_train, X_test, y_train, y_test = train_test_split(
    indep_X,
    dep_Y,
    test_size=0.25,
    random_state=42,
    stratify=dep_Y
)


# 5. Split Training Data into
# Sub-Training and Validation Data

X_subtrain, X_val, y_subtrain, y_val = train_test_split(
    X_train,
    y_train,
    test_size=0.20,
    random_state=42,
    stratify=y_train
)


# 6. Create Pipeline with SMOTE and Random Forest

pipeline = IMBPipeline([
    ("smote", SMOTE(random_state=42)),
    ("classifier", RandomForestClassifier(random_state=42))
])


# 7. Hyperparameter Tuning

param_grid = {
    "classifier__n_estimators": [50, 100, 200],
    "classifier__criterion": ["gini", "entropy"],
    "classifier__max_features": ["sqrt", "log2"]
}


# 8. GridSearchCV

grid = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    cv=5,
    scoring="f1",
    n_jobs=-1,
    verbose=2,
    refit=True
)

grid.fit(X_subtrain, y_subtrain)


# 9. Best Parameters

print("\nBest Parameters:")
print(grid.best_params_)

print("\nBest Cross-Validation F1 Score:")
print(grid.best_score_)


# 10. Select Best Model

threshold_model = grid.best_estimator_


# 11. Optimize Prediction Threshold

y_val_probability = threshold_model.predict_proba(X_val)[:, 1]

precision, recall, thresholds = precision_recall_curve(
    y_val,
    y_val_probability
)


# Find Thresholds with at Least 90% Recall

valid_indices = np.where(recall[:-1] >= 0.90)[0]

if len(valid_indices) == 0:
    raise ValueError("90% Recall target was not achieved.")

best_index = valid_indices[
    np.argmax(precision[valid_indices])
]

best_threshold = thresholds[best_index]

print("\nSelected Threshold:", best_threshold)
print("Validation Precision:", precision[best_index])
print("Validation Recall:", recall[best_index])


# 12. Evaluate on Unseen Test Data

test_probabilities = threshold_model.predict_proba(X_test)[:, 1]


# Default Threshold

grid_predictions = (test_probabilities >= 0.50).astype(int)


# Optimized Threshold

pred_optimized = (
    test_probabilities >= best_threshold
).astype(int)


# Default Threshold Evaluation

print("\n========== DEFAULT THRESHOLD 0.50 ==========")

print("Accuracy:",
      accuracy_score(y_test, grid_predictions))

print("Confusion Matrix:")
print(confusion_matrix(y_test, grid_predictions))

print("Classification Report:")
print(classification_report(y_test, grid_predictions))


# Optimized Threshold Evaluation

print("\n========== OPTIMIZED THRESHOLD ==========")

print("Selected Threshold:", best_threshold)

print("Accuracy:",
      accuracy_score(y_test, pred_optimized))

print("Confusion Matrix:")
print(confusion_matrix(y_test, pred_optimized))

print("Classification Report:")
print(classification_report(y_test, pred_optimized))

print("Failure Class F1 Score:",
      f1_score(y_test, pred_optimized, pos_label=1))


# 13. Feature Importance

rf_model = threshold_model.named_steps["classifier"]

importance = pd.DataFrame({
    "Feature": feature_columns,
    "Importance": rf_model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nFeature Importance:")
print(importance)


# 14. Feature Importance Visualization

plt.figure(figsize=(9, 5))

plt.barh(
    importance["Feature"],
    importance["Importance"],
    color="teal"
)

plt.xlabel("Feature Importance")
plt.ylabel("Sensor Features")
plt.title("Sensor Fault Prediction - Feature Importance")

plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()


# 15. Export Test Prediction Results

final_results = X_test.copy()

final_results["Actual"] = y_test.values
final_results["Predicted"] = pred_optimized
final_results["Failure_Probability"] = test_probabilities

final_results.to_csv(
    "sensor_fault_prediction_results.csv",
    index=False
)

print("\nTest prediction results exported successfully!")


# 16. Save Final Model, Threshold and Features

model_package = {
    "model": threshold_model,
    "threshold": best_threshold,
    "features": feature_columns
}

filename = "final_sensor_fault_model.sav"

with open(filename, "wb") as file:
    pickle.dump(model_package, file)

print("\nFinal model and threshold saved successfully!")


# 17. Load Saved Model

with open(filename, "rb") as file:
    package = pickle.load(file)

loaded_model = package["model"]
loaded_threshold = package["threshold"]
loaded_features = package["features"]

print("\nSaved model loaded successfully!")
print("Decision Threshold:", loaded_threshold)


# 18. Test Future Prediction

new_sensor_data = pd.DataFrame([{
    "Operational_Hours": 81769,
    "Temperature_C": 90.43,
    "Vibration_mms": 12.78,
    "Oil_Level_pct": 36.76
}])

new_sensor_data = new_sensor_data[loaded_features]


# Predict Failure Probability

failure_probability = loaded_model.predict_proba(
    new_sensor_data
)[0, 1]

prediction = int(
    failure_probability >= loaded_threshold
)

print("\nFailure Probability:", failure_probability)
print("Decision Threshold:", loaded_threshold)

if prediction == 1:
    print("WARNING: Potential machine failure within 7 days!")
else:
    print("No failure predicted within 7 days.")

import pickle
filename="finalized_model_SFP_DecisionTree.sav"
pickle.dump(grid,open(filename,'wb'))
loaded_model=pickle.load(open("finalized_model_SFP_DecisionTree.sav",'rb'))
result=loaded_model.predict([[94847,57.05,10.61,22.27,49.0]])  
result
    
