# Pandas Data Cleaning
Data cleaning prepares raw tabular datasets before exploratory analysis or modeling.
Use df.isna().sum() to inspect missing values across every column quickly.
Numeric gaps are often imputed with median() to stay robust against outliers.
drop_duplicates() removes repeated records based on key identifier columns.
Vectorised string methods under df['col'].str clean whitespace and casing efficiently.
