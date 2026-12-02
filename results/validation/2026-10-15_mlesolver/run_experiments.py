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

# Define models
log_reg = LogisticRegression(random_state=42)
mlp = MLPClassifier(hidden_layer_sizes=(100, 100), max_iter=1000, random_state=42)

# Set up 5-fold stratified cross-validation
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Evaluate Logistic Regression
print("Evaluating Logistic Regression:")
log_reg_scores = cross_val_score(log_reg, X_scaled, y, cv=skf, scoring='accuracy')
log_reg_f1 = cross_val_score(log_reg, X_scaled, y, cv=skf, scoring='f1')
print(f"Logistic Regression Accuracy: {log_reg_scores.mean():.4f} (+/- {log_reg_scores.std() * 2:.4f})")
print(f"Logistic Regression F1: {log_reg_f1.mean():.4f} (+/- {log_reg_f1.std() * 2:.4f})")

# Evaluate MLP
print("Evaluating MLP:")
mlp_scores = cross_val_score(mlp, X_scaled, y, cv=skf, scoring='accuracy')
mlp_f1 = cross_val_score(mlp, X_scaled, y, cv=skf, scoring='f1')
print(f"MLP Accuracy: {mlp_scores.mean():.4f} (+/- {mlp_scores.std() * 2:.4f})")
print(f"MLP F1: {mlp_f1.mean():.4f} (+/- {mlp_f1.std() * 2:.4f})")

# Plot ROC curves
plt.figure(figsize=(10, 8))

# Logistic Regression ROC
log_reg.fit(X_scaled, y)
y_pred_proba = log_reg.predict_proba(X_scaled)[:, 1]
fpr_log, tpr_log, _ = roc_curve(y, y_pred_proba)
roc_auc_log = auc(fpr_log, tpr_log)
plt.plot(fpr_log, tpr_log, lw=2, label=f'Logistic Regression (AUC = {roc_auc_log:.2f})')

# MLP ROC
mlp.fit(X_scaled, y)
y_pred_proba_mlp = mlp.predict_proba(X_scaled)[:, 1]
fpr_mlp, tpr_mlp, _ = roc_curve(y, y_pred_proba_mlp)
roc_auc_mlp = auc(fpr_mlp, tpr_mlp)
plt.plot(fpr_mlp, tpr_mlp, lw=2, label=f'MLP (AUC = {roc_auc_mlp:.2f})')

plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curves Comparison')
plt.legend(loc="lower right")
plt.savefig('Figure_1.png')
plt.close()

# Plot Confusion Matrices
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Logistic Regression confusion matrix
log_reg_pred = log_reg.predict(X_scaled)
cm_log = confusion_matrix(y, log_reg_pred)
sns.heatmap(cm_log, annot=True, fmt='d', ax=axes[0])
axes[0].set_title('Logistic Regression Confusion Matrix')
axes[0].set_xlabel('Predicted')
axes[0].set_ylabel('Actual')

# MLP confusion matrix
mlp_pred = mlp.predict(X_scaled)
cm_mlp = confusion_matrix(y, mlp_pred)
sns.heatmap(cm_mlp, annot=True, fmt='d', ax=axes[1])
axes[1].set_title('MLP Confusion Matrix')
axes[1].set_xlabel('Predicted')
axes[1].set_ylabel('Actual')

plt.tight_layout()
plt.savefig('Figure_2.png')
plt.close()

print("Analysis complete. Figures saved as Figure_1.png and Figure_2.png")