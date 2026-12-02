from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, roc_curve, auc, confusion_matrix
import matplotlib.pyplot as plt
import numpy as np

# Load dataset
X, y = load_breast_cancer(return_X_y=True)
print(X.shape, y.mean())

# Standardize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Initialize models
lr_model = LogisticRegression(random_state=42)
mlp_model = MLPClassifier(hidden_layer_sizes=(100, 100), max_iter=1000, random_state=42)

# Set up 5-fold stratified cross-validation
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Evaluate Logistic Regression
print("Evaluating Logistic Regression model...")
lr_accuracies = cross_val_score(lr_model, X_scaled, y, cv=skf, scoring='accuracy')
lr_f1s = cross_val_score(lr_model, X_scaled, y, cv=skf, scoring='f1')

# Evaluate MLP
print("Evaluating MLP model...")
mlp_accuracies = cross_val_score(mlp_model, X_scaled, y, cv=skf, scoring='accuracy')
mlp_f1s = cross_val_score(mlp_model, X_scaled, y, cv=skf, scoring='f1')

# Print results
print("Logistic Regression Results:")
print(f"Mean Accuracy: {lr_accuracies.mean():.4f} (+/- {lr_accuracies.std() * 2:.4f})")
print(f"Mean F1 Score: {lr_f1s.mean():.4f} (+/- {lr_f1s.std() * 2:.4f})")

print("MLP Results:")
print(f"Mean Accuracy: {mlp_accuracies.mean():.4f} (+/- {mlp_accuracies.std() * 2:.4f})")
print(f"Mean F1 Score: {mlp_f1s.mean():.4f} (+/- {mlp_f1s.std() * 2:.4f})")

# Train final models to get ROC curves and confusion matrices
lr_model.fit(X_scaled, y)
mlp_model.fit(X_scaled, y)

# Get predictions for ROC curves
lr_pred_proba = lr_model.predict_proba(X_scaled)[:, 1]
mlp_pred_proba = mlp_model.predict_proba(X_scaled)[:, 1]

# Compute ROC curves
fpr_lr, tpr_lr, _ = roc_curve(y, lr_pred_proba)
roc_auc_lr = auc(fpr_lr, tpr_lr)

fpr_mlp, tpr_mlp, _ = roc_curve(y, mlp_pred_proba)
roc_auc_mlp = auc(fpr_mlp, tpr_mlp)

# Plot ROC curves
plt.figure(figsize=(8, 6))
plt.plot(fpr_lr, tpr_lr, color='blue', lw=2, label=f'Logistic Regression (AUC = {roc_auc_lr:.2f})')
plt.plot(fpr_mlp, tpr_mlp, color='red', lw=2, label=f'MLP (AUC = {roc_auc_mlp:.2f})')
plt.plot([0, 1], [0, 1], color='black', lw=1, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curves')
plt.legend(loc="lower right")
plt.savefig('Figure_1.png')
plt.close()

# Get predictions for confusion matrices
lr_pred = lr_model.predict(X_scaled)
mlp_pred = mlp_model.predict(X_scaled)

# Compute confusion matrices
cm_lr = confusion_matrix(y, lr_pred)
cm_mlp = confusion_matrix(y, mlp_pred)

# Plot confusion matrices
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

im1 = ax1.imshow(cm_lr, interpolation='nearest', cmap=plt.cm.Blues)
ax1.set_title('Logistic Regression Confusion Matrix')
ax1.set_xlabel('Predicted Label')
ax1.set_ylabel('True Label')
ax1.set_xticks([0, 1])
ax1.set_yticks([0, 1])

im2 = ax2.imshow(cm_mlp, interpolation='nearest', cmap=plt.cm.Blues)
ax2.set_title('MLP Confusion Matrix')
ax2.set_xlabel('Predicted Label')
ax2.set_ylabel('True Label')
ax2.set_xticks([0, 1])
ax2.set_yticks([0, 1])

plt.tight_layout()
plt.savefig('Figure_2.png')
plt.close()