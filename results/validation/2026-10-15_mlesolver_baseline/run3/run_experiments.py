from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score, roc_curve, auc, confusion_matrix
import seaborn as sns

# Load dataset
X, y = load_breast_cancer(return_X_y=True)
print(X.shape, y.mean())

# Standardize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Initialize models
lr_model = LogisticRegression(random_state=42)
mlp_model = MLPClassifier(hidden_layer_sizes=(100, 100), max_iter=1000, random_state=42)

# Set up cross-validation
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Perform cross-validation for Logistic Regression
print("Evaluating Logistic Regression model...")
lr_scores_acc = cross_val_score(lr_model, X_scaled, y, cv=cv, scoring='accuracy')
lr_scores_f1 = cross_val_score(lr_model, X_scaled, y, cv=cv, scoring='f1')

# Perform cross-validation for MLP
print("Evaluating MLP model...")
mlp_scores_acc = cross_val_score(mlp_model, X_scaled, y, cv=cv, scoring='accuracy')
mlp_scores_f1 = cross_val_score(mlp_model, X_scaled, y, cv=cv, scoring='f1')

# Print results
print("\n=== LOGISTIC REGRESSION RESULTS ===")
print(f"Mean Accuracy: {lr_scores_acc.mean():.4f} (+/- {lr_scores_acc.std() * 2:.4f})")
print(f"Mean F1 Score: {lr_scores_f1.mean():.4f} (+/- {lr_scores_f1.std() * 2:.4f})")

print("\n=== MLP RESULTS ===")
print(f"Mean Accuracy: {mlp_scores_acc.mean():.4f} (+/- {mlp_scores_acc.std() * 2:.4f})")
print(f"Mean F1 Score: {mlp_scores_f1.mean():.4f} (+/- {mlp_scores_f1.std() * 2:.4f})")

# Train final models for ROC and confusion matrix
lr_model.fit(X_scaled, y)
mlp_model.fit(X_scaled, y)

# Predict probabilities for ROC curves
lr_proba = lr_model.predict_proba(X_scaled)[:, 1]
mlp_proba = mlp_model.predict_proba(X_scaled)[:, 1]

# Compute ROC curves
fpr_lr, tpr_lr, _ = roc_curve(y, lr_proba)
fpr_mlp, tpr_mlp, _ = roc_curve(y, mlp_proba)

# Compute AUC values
roc_auc_lr = auc(fpr_lr, tpr_lr)
roc_auc_mlp = auc(fpr_mlp, tpr_mlp)

# Plot ROC curves
plt.figure(figsize=(8, 6))
plt.plot(fpr_lr, tpr_lr, color='blue', lw=2, label=f'Logistic Regression (AUC = {roc_auc_lr:.2f})')
plt.plot(fpr_mlp, tpr_mlp, color='red', lw=2, label=f'MLP (AUC = {roc_auc_mlp:.2f})')
plt.plot([0, 1], [0, 1], color='gray', lw=1, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curves Comparison')
plt.legend(loc="lower right")
plt.savefig('Figure_1.png')
plt.close()

# Compute confusion matrices
lr_pred = lr_model.predict(X_scaled)
mlp_pred = mlp_model.predict(X_scaled)

# Plot confusion matrix for Logistic Regression
plt.figure(figsize=(8, 6))
cm_lr = confusion_matrix(y, lr_pred)
sns.heatmap(cm_lr, annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix - Logistic Regression')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.savefig('Figure_2.png')
plt.close()