# Credit Card Fraud Detection with Random Forest

Detecting fraudulent card transactions in a highly imbalanced dataset, using Python and scikit-learn. Built during my MSc at Otto von Guericke University Magdeburg (2024).

## The problem

Only **492 of 284,807 transactions (0.17%)** are fraud. A model that labels everything as "not fraud" would already be 99.8% accurate, so accuracy is the wrong measure. This project focuses on **precision** (how many flagged transactions are really fraud) and **recall** (how many frauds the model catches).

## Data

[Credit Card Fraud Detection dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (ULB, Kaggle): transactions by European cardholders over two days. Features V1–V28 are PCA-transformed for confidentiality, plus `Time` and `Amount`. Target: `Class` (1 = fraud).

## What I did

1. **Exploration:** profiling report, class distribution, amount vs. time, correlation matrix, and a 2-component PCA view of fraud vs. non-fraud.
2. **Split:** 80% train, 10% validation, 10% test.
3. **Models compared:** Random Forest, Gradient Boosting, Support Vector Machine, Logistic Regression, Decision Tree.
4. **Class imbalance:** tested random undersampling, random oversampling and SMOTE.

## Results (fraud class, original data)

| Model | Precision | Recall | F1 |
|---|---|---|---|
| **Random Forest** | **0.98** | **0.78** | **0.87** |
| Gradient Boosting | 0.83 | 0.60 | 0.69 |
| Support Vector Machine | 0.00 | 0.00 | 0.00 |

Validation set. On the 20% test split, Random Forest reached precision 0.97, recall 0.77, F1 0.86.

**Takeaways**
- Random Forest caught about 3 in 4 frauds while almost never flagging a genuine transaction.
- The SVM predicted no fraud at all on unscaled data, a reminder that SVMs need feature scaling.
- Undersampling pushed recall up but precision down to about 5%: many false alarms. In practice, the right trade-off depends on the cost of a missed fraud vs. a blocked customer.

## Limitations and next steps

- SMOTE and oversampling runs did not finish on free Google Colab because of the dataset size.
- Next: scale features, tune the decision threshold with a precision-recall curve, and use stratified cross-validation, applying resampling only inside each training fold.

## Files

- `1_full_dataset_analysis.ipynb`: full analysis on all 284,807 transactions (heavy interactive charts cleared so the notebook opens on GitHub)
- `2_small_sample_experiment.ipynb`: pipeline test on a 664-row sample. Its 100% scores are not meaningful: the sample holds only a handful of frauds, so the test set had almost none to find
- `presentation.pdf` / `presentation.pptx`: 12-slide summary of the project

## References

- V. N. Dornadula and S. Geetha, "Credit Card Fraud Detection using Machine Learning Algorithms," *Procedia Computer Science*, vol. 165, pp. 631–641, 2019. https://doi.org/10.1016/j.procs.2020.01.057
- E. Ileberi, Y. Sun and Z. Wang, "A machine learning based credit card fraud detection using the GA algorithm for feature selection," *Journal of Big Data*, vol. 9, p. 24, 2022. https://doi.org/10.1186/s40537-022-00573-8

Tools: Python, pandas, scikit-learn, imbalanced-learn, Plotly, seaborn, ydata-profiling, Google Colab.
