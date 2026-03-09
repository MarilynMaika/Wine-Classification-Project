# Wine-Classification-Project


## Overview
This project focuses on classifying different types of wine using various machine learning algorithms. The goal is to build and evaluate several classification models to determine their effectiveness in distinguishing between wine classes based on their chemical properties. The dataset used is the well-known Wine dataset, available through scikit-learn.

## Dataset
The project utilizes the **Wine Recognition Dataset** (often referred to as the 'Wine dataset'). This dataset is a classic and is used for classification tasks. It contains the results of a chemical analysis of wines grown in the same region in Italy but derived from three different cultivars. The analysis determined the quantities of 13 constituents found in each of the three types of wines.

**Features:**
*   Alcohol
*   Malic acid
*   Ash
*   Alcalinity of ash
*   Magnesium
*   Total phenols
*   Flavanoids
*   Nonflavanoid phenols
*   Proanthocyanins
*   Color intensity
*   Hue
*   OD280/OD315 of diluted wines
*   Proline

**Target:** Three classes of wine (class_0, class_1, class_2).

## Methodology
The project follows a standard machine learning workflow:

1.  **Data Loading and Preparation**: The Wine dataset is loaded, converted into a Pandas DataFrame, and split into training and testing sets (70% train, 30% test).
2.  **Exploratory Data Analysis (EDA)**: Initial exploration of the dataset's shape, feature names, and target names was performed.
3.  **Missing Value Check**: The dataset was checked for any missing values.
4.  **Model Building**: The following classification algorithms were implemented and trained on the `X_train` and `y_train` data:
    *   Logistic Regression
    *   Decision Tree Classifier
    *   Random Forest Classifier
    *   K-Nearest Neighbors (KNN)
    *   Gaussian Naive Bayes (GaussianNB)
    *   Support Vector Machine (SVM)
5.  **Model Evaluation**: Each model's performance was evaluated using:
    *   Accuracy Score
    *   Classification Report (Precision, Recall, F1-score)
    *   Confusion Matrix (visualized using Seaborn heatmaps)
6.  **Model Comparison**: The accuracies of all models were compiled into a DataFrame for easy comparison.

## Results
After training and evaluating all the models, the following accuracies were observed:

| Model                     | Accuracy   |
| :------------------------ | :--------- |
| Logistic Regression       | 0.981      |
| Decision Tree Classifier  | 0.852      |
| Random Forest Classifier  | 1.000      |
| k-Nearest Neighbors       | 0.741      |
| GaussianNB                | 1.000      |
| Support Vector Machine    | 0.759      |

**Key Findings:**
*   The **Random Forest Classifier** and **Gaussian Naive Bayes** models achieved perfect accuracy (100%) on the test set, indicating excellent generalization to unseen data for this particular split.
*   **Logistic Regression** also performed very strongly with an accuracy of approximately 98.1%.
*   **Decision Tree Classifier**, **K-Nearest Neighbors**, and **Support Vector Machine** showed lower accuracies, ranging from 74% to 85%.

These results suggest that ensemble methods (like Random Forest) and probabilistic models (like Gaussian Naive Bayes) are highly effective for this dataset.

## How to Run the Notebook
1.  **Clone the repository** (if applicable) or **download the notebook**.
2.  **Open the notebook** in Google Colab or a Jupyter environment.
3.  **Install dependencies** (if not already present in your environment):
    ```bash
    pip install pandas numpy scikit-learn matplotlib seaborn
    ```
4.  **Run all cells** sequentially. The notebook will load the data, train the models, evaluate them, and display the results and confusion matrices.

## Dependencies
*   `pandas`
*   `numpy`
*   `scikit-learn`
*   `matplotlib`
*   `seaborn`

