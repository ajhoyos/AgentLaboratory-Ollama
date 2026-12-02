from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score, roc_curve, auc, confusion_matrix
import seaborn as sns

X, y = load_breast_cancer(return_X_y=True)
print(X.shape, y.mean())

# Standardize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Define models
lr_model = LogisticRegression(random_state=42)
mlp_model = MLPClassifier(hidden_layer_sizes=(100, 100), max_iter=1000, random_state=42)

# Set up 5-fold stratified cross-validation
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Perform cross-validation for logistic regression
print("Evaluating Logistic Regression model...")
lr_accuracies = cross_val_score(lr_model, X_scaled, y, cv=skf, scoring='accuracy')
lr_f1s = cross_val_score(lr_model, X_scaled, y, cv=skf, scoring='f1')

# Perform cross-validation for MLP
print("Evaluating MLP model...")
mlp_accuracies = cross_val_score(mlp_model, X_scaled, y, cv=skf, scoring='accuracy')
mlp_f1s = cross_val_score(mlp_model, X_scaled, y, cv=skf, scoring='f1')

# Print results
print("Logistic Regression Results:")
print(f"Mean Accuracy: {lr_accuracies.mean():.4f} (+/- {lr_accuracies.std() * 2:.4f})")
print(f"Mean F1 Score: {lr_f1s.mean():.4f} (+/- {lr_f1s.std() * 2:.4f})")

print("\nMLP Results:")
print(f"Mean Accuracy: {mlp_accuracies.mean():.4f} (+/- {mlp_accuracies.std() * 2:.4f})")
print(f"Mean F1 Score: {mlp_f1s.mean():.4f} (+/- {mlp_f1s.std() * 2:.4f})")

# Train models on entire dataset for ROC and confusion matrix
lr_model.fit(X_scaled, y)
mlp_model.fit(X_scaled, y)

# Get predictions
lr_pred = lr_model.predict(X_scaled)
mlp_pred = mlp_model.predict(X_scaled)

# Get prediction probabilities for ROC curves
lr_prob = lr_model.predict_proba(X_scaled)[:, 1]
mlp_prob = mlp_model.predict_proba(X_scaled)[:, 1]

# Compute ROC curves
fpr_lr, tpr_lr, _ = roc_curve(y, lr_prob)
fpr_mlp, tpr_mlp, _ = roc_curve(y, mlp_prob)

# Compute AUC values
auc_lr = auc(fpr_lr, tpr_lr)
auc_mlp = auc(fpr_mlp, tpr_mlp)

# Plot ROC curves
plt.figure(figsize=(10, 6))
plt.plot(fpr_lr, tpr_lr, label=f'Logistic Regression (AUC = {auc_lr:.3f})')
plt.plot(fpr_mlp, tpr_mlp, label=f'MLP (AUC = {auc_mlp:.3f})')
plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curves')
plt.legend()
plt.savefig('Figure_1.png')
plt.close()

# Plot confusion matrices
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
cm_lr = confusion_matrix(y, lr_pred)
sns.heatmap(cm_lr, annot=True, fmt='d', cmap='Blues')
plt.title('Logistic Regression Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')

plt.subplot(1, 2, 2)
cm_mlp = confusion_matrix(y, mlp_pred)
sns.heatmap(cm_mlp, annot=True, fmt='d', cmap='Blues')
plt.title('MLP Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')

plt.tight_layout()
plt.savefig('Figure_2.png')
plt.close()