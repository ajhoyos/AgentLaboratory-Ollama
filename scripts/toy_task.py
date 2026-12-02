"""
Toy research task shared by the validation scripts (format_compliance.py, validate_mlesolver.py):
logistic regression vs. a small MLP on scikit-learn's breast cancer dataset.
"""

TOPIC = "Compare logistic regression and a small MLP classifier on scikit-learn's breast cancer dataset."
LIT_REVIEW = (
    "Provided here is a literature review on this topic:\n"
    "arXiv ID: 2101.00001v1, Summary: Linear models remain strong baselines on small tabular medical datasets.\n"
    "arXiv ID: 2203.00002v2, Summary: Shallow MLPs match gradient boosting on small tabular data when regularized.")
PLAN = (
    "Load sklearn's breast cancer dataset, standardize features, and compare logistic regression with a "
    "2-hidden-layer MLP using 5-fold stratified cross-validation. Report mean accuracy and F1 for both. "
    "Save ROC curves as Figure_1.png and confusion matrices as Figure_2.png.")
DATASET_CODE = (
    "from sklearn.datasets import load_breast_cancer\n"
    "X, y = load_breast_cancer(return_X_y=True)\n"
    "print(X.shape, y.mean())")
EXP_CODE = [
    "from sklearn.preprocessing import StandardScaler",
    "from sklearn.linear_model import LogisticRegression",
    "from sklearn.neural_network import MLPClassifier",
    "from sklearn.model_selection import cross_val_score",
    "X_s = StandardScaler().fit_transform(X)",
    "lr = LogisticRegression(max_iter=1000)",
    "mlp = MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=500)",
    "print('LogReg acc', cross_val_score(lr, X_s, y, cv=5).mean())",
    "print('MLP acc', cross_val_score(mlp, X_s, y, cv=5).mean())",
    "print('done')",
]
EXP_RESULTS = "(569, 30) 0.627\nLogReg acc 0.9561\nMLP acc 0.9631\ndone"
INTERPRETATION = "The MLP is marginally better than logistic regression (96.3% vs 95.6%), within one standard deviation."
PAPER = [
    "\\documentclass{article}",
    "\\title{Logistic Regression vs. MLP on Breast Cancer Classification}",
    "\\begin{document}",
    "\\maketitle",
    "\\begin{abstract}",
    "We compare logistic regression and a small MLP on the Wisconsin breast cancer dataset.",
    "\\end{abstract}",
    "\\section{Introduction}",
    "Small tabular medical datasets are common.",
    "\\section{Methods}",
    "We use 5-fold cross-validation.",
    "\\section{Results}",
    "Logistic regression reaches 95.6\\% accuracy and the MLP 96.3\\%.",
    "\\section{Discussion}",
    "The difference is small.",
    "\\end{document}",
]
