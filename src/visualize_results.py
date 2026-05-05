import pandas as pd
from pathlib import Path

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier


def load_data() -> pd.DataFrame:
    project_root = Path(__file__).resolve().parent.parent
    data_path = project_root / "data" / "student_exam_data.csv"
    return pd.read_csv(data_path)


def main():
    project_root = Path(__file__).resolve().parent.parent
    output_dir = project_root / "outputs"
    output_dir.mkdir(exist_ok=True)

    df = load_data()

    X = df[["study_time", "attendance", "homework", "sleep", "phone", "stress"]]
    y = df["pass"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    models = {
        "LogisticRegression": LogisticRegression(max_iter=1000),
        "DecisionTree": DecisionTreeClassifier(random_state=42),
        "RandomForest": RandomForestClassifier(random_state=42)
    }

    scores = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        scores[name] = accuracy_score(y_test, y_pred)

    # 1. 模型准确率柱状图
    plt.figure(figsize=(8, 5))
    plt.bar(scores.keys(), scores.values())
    plt.ylabel("Accuracy")
    plt.title("Model Accuracy Comparison")
    plt.ylim(0, 1)
    plt.tight_layout()
    plt.savefig(output_dir / "model_accuracy_comparison.png", dpi=200, bbox_inches="tight")
    plt.show()
    plt.close()

    # 2. RandomForest 特征重要性
    rf = RandomForestClassifier(random_state=42)
    rf.fit(X_train, y_train)

    importances = rf.feature_importances_
    features = X.columns

    plt.figure(figsize=(8, 5))
    plt.barh(features, importances)
    plt.xlabel("Importance")
    plt.title("RandomForest Feature Importance")
    plt.tight_layout()
    plt.savefig(output_dir / "randomforest_feature_importance.png", dpi=200, bbox_inches="tight")
    plt.show()
    plt.close()

    # 3. RandomForest 混淆矩阵
    y_pred_rf = rf.predict(X_test)
    cm = confusion_matrix(y_test, y_pred_rf)

    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot()
    plt.title("RandomForest Confusion Matrix")
    plt.tight_layout()
    plt.savefig(output_dir / "randomforest_confusion_matrix.png", dpi=200, bbox_inches="tight")
    plt.show()
    plt.close()

    print(f"图片已保存到: {output_dir}")


if __name__ == "__main__":
    main()