# Decision Trees & Random Forest
Decision trees split data recursively using Gini impurity or entropy information gain.
Single deep trees easily overfit training noise if left unpruned.
Random Forest builds an ensemble of trees using bootstrap sampling (bagging).
Each split considers a random subset of features, decorrelating individual trees.
Averaging predictions across trees lowers variance and boosts test accuracy.
