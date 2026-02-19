# Titanic Decision Tree Notebook

This project uses a decision tree classifier to predict survival on the Titanic dataset. The core workflow and results are contained in `Decision_Tree.ipynb`.

**Dataset**
- Source: Kaggle Titanic dataset (train_data.csv).
- File used locally: `titanic_dataset.csv`.
- Target: `Survived` (0 = did not survive, 1 = survived).

**Notebook Components (by section)**
1. **Load Libraries**
   - Imports `pandas`, `numpy`, `matplotlib`, and `scikit-learn` utilities.

2. **Read the Data File**
   - Loads `titanic_dataset.csv` into a DataFrame and previews rows with `df.head()`.

3. **Preprocessing and Feature Selection**
   - Keeps only the most relevant features:
     - `Survived`, `Age`, `Sex`, `Fare`, and all `Pclass` columns.
   - This is a minimal feature set to keep the example clear.

4. **Train/Test Split**
   - Splits data with `test_size=0.4` and `random_state=42` to keep results repeatable.

5. **Train a Simple Tree**
   - Trains `DecisionTreeClassifier(max_depth=3, random_state=42)` on the training set.

6. **Predict and Evaluate Accuracy**
   - Predicts on the test set and prints accuracy.

7. **Visualize the Tree**
   - Renders a tree diagram showing splits, class decisions, and node purity.

8. **Overfitting Demonstration**
   - Trains an unconstrained tree (no max depth).
   - Prints training accuracy and test accuracy to show overfitting behavior.

9. **Confusion Matrix**
   - Displays a confusion matrix for the shallow tree's predictions.

10. **ROC Curve and AUC**
   - Plots the ROC curve and prints AUC for probabilistic performance insight.

**Outputs You Should Expect**
- A printed **Accuracy** for the simple tree.
- A **decision tree plot** (figure).
- Printed **Deep Tree Test Accuracy** and **Training Accuracy**.
- A **confusion matrix** plot.
- A **ROC curve** plot with the AUC value in the legend.

**How to Run**
1. Open `Decision_Tree.ipynb` in Jupyter or VS Code.
2. Run all cells from top to bottom.
3. Ensure `titanic_dataset.csv` is in the same folder.

**Notes**
- The `max_depth=3` model trades a bit of accuracy for interpretability.
- The deep tree section is intentionally included to show why constraints matter.
