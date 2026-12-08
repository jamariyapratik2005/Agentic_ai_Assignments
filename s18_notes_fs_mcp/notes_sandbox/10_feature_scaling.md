# Feature Scaling & Data Normalisation
Many distance-based algorithms like KNN and K-Means are sensitive to feature magnitudes.
Min-Max normalisation rescales numeric features into a fixed [0, 1] range.
Standardisation (Z-score scaling) centres data at mean 0 with unit standard deviation.
Always fit scalers only on training folds to prevent data leakage into test sets.
Tree-based models do not require scaling, unlike linear and neural models.
