# Student Pass Prediction Project

## Project Goal
This project uses machine learning models to predict whether a student will pass an exam based on study behavior data.

## Features
The input features are:
- `study_time`
- `attendance`
- `homework`
- `sleep`
- `phone`
- `stress`

The target label is:
- `pass` (`0 = fail`, `1 = pass`)

## Models Used
The following machine learning models are used in this project:
- Logistic Regression
- Decision Tree
- Random Forest

## Workflow
1. Generate student behavior data
2. Split the data into training and test sets
3. Train multiple machine learning models
4. Evaluate model performance using:
   - Accuracy
   - Precision
   - Recall
   - F1-score
   - Confusion Matrix
5. Visualize model comparison and feature importance

## Results
Model performance on the test set:

- **Logistic Regression**: Accuracy = **0.82**
- **Decision Tree**: Accuracy = **0.78**
- **Random Forest**: Accuracy = **0.80**

Key findings:
- Logistic Regression achieved the best performance on this dataset
- Decision Tree showed the weakest performance
- Random Forest was more stable than a single Decision Tree
- Homework, study time, and attendance were the most important features

## Output Figures
This project generates the following figures:
- `outputs/model_accuracy_comparison.png`
- `outputs/randomforest_confusion_matrix.png`
- `outputs/randomforest_feature_importance.png`

## Project Structure
student_pass_project/
│
├── data/
│   └── student_exam_data.csv
│
├── outputs/
│   ├── model_accuracy_comparison.png
│   ├── randomforest_confusion_matrix.png
│   └── randomforest_feature_importance.png
│
├── src/
│   ├── generate_data.py
│   ├── train_models.py
│   └── visualize_results.py
│
├── README.md
└── requirements.txt

## Requirements
pandas
scikit-learn
matplotlib

## How to Run

### 1. Generate data
python src/generate_data.py

### 2. Train models
python src/train_models.py

### 3. Visualize results
python src/visualize_results.py

## Conclusion
This project demonstrates a complete machine learning workflow, including data generation, feature-label construction, model training, evaluation, and visualization.
Among the tested models, Logistic Regression performed best on this dataset, which suggests that the generated data contains relatively strong linear patterns.
The project also shows that Decision Tree is more prone to overfitting, while Random Forest provides more stable performance.