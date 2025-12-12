
# Project 2: Titanic Data Preprocessing & Modeling

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# PART 1: Initial Exploration

# Load the titanic dataset from seaborn
df = sns.load_dataset('titanic')

# First look at the data
print("First 5 rows")
print(df.head())
print("\n")

# Check structure and data types
print("Dataset Info")
print(df.info())
print("\n")

# Statistical summary of numeric columns
print("Statistical Summary")
print(df.describe())
print("\n")

# Check missing values
print("Missing Values")
print(df.isnull().sum())
print("\n")

# Check for duplicates
print(f"Number of duplicate rows: {df.duplicated().sum()}")
print("\n")


# Visualize distributions

fig, axes = plt.subplots(2, 3, figsize=(15, 10))

# Age distribution
sns.histplot(df['age'].dropna(), kde=True, ax=axes[0, 0], color='steelblue')
axes[0, 0].set_title('Age Distribution')

# Fare distribution
sns.histplot(df['fare'].dropna(), kde=True, ax=axes[0, 1], color='coral')
axes[0, 1].set_title('Fare Distribution')

# Survival count
sns.countplot(data=df, x='survived', ax=axes[0, 2], hue='survived', palette='Set2', legend=False)
axes[0, 2].set_title('Survival Count (0=Died, 1=Survived)')

# Class distribution
sns.countplot(data=df, x='pclass', ax=axes[1, 0], hue='pclass', palette='Set1', legend=False)
axes[1, 0].set_title('Passenger Class')

# Sex distribution
sns.countplot(data=df, x='sex', ax=axes[1, 1], hue='sex', palette='pastel', legend=False)
axes[1, 1].set_title('Gender Distribution')

# Embarked distribution
sns.countplot(data=df, x='embarked', ax=axes[1, 2], hue='embarked', palette='muted', legend=False)
axes[1, 2].set_title('Embarkation Port')

plt.tight_layout()
plt.savefig('titanic_eda.png', dpi=150)
plt.show()

# Correlation with target (survived)
print("=== Correlation with Survival ===")
# select only numeric columns for correlation
numeric_df = df.select_dtypes(include=[np.number])
correlation = numeric_df.corr()['survived'].sort_values(ascending=False)
print(correlation)
print("\n")

# PART 2: Data Cleaning

# Make a copy so we dont mess up original
df_clean = df.copy()

# 2.1 - Handle missing values
print("Handling Missing Values")

# Age: fill with median (robust to outliers)
df_clean['age'] = df_clean['age'].fillna(df_clean['age'].median())

# Embarked: fill with mode (most common port)
df_clean['embarked'] = df_clean['embarked'].fillna(df_clean['embarked'].mode()[0])

# embark_town: same logic
df_clean['embark_town'] = df_clean['embark_town'].fillna(df_clean['embark_town'].mode()[0])

# deck: too many missing (77%), we will drop it later
# convert to string first (it's a category type)
df_clean['deck'] = df_clean['deck'].astype(str).replace('nan', 'Unknown')

print("Missing values after cleaning:")
print(df_clean.isnull().sum())
print("\n")

# 2.2 - Drop irrelevant/redundant columns
# deck: 77% missing, not useful
# embark_town: same info as 'embarked'
# alive: same info as 'survived'
# who: derived from sex and age
# class: duplicate of pclass
# adult_male: we can derive from sex and age

columns_to_drop = ['deck', 'embark_town', 'alive', 'who', 'class', 'adult_male']
df_clean = df_clean.drop(columns=columns_to_drop)

print("Columns after dropping redundant ones:")
print(df_clean.columns.tolist())
print("\n")

# PART 3: Feature Engineering

print("Feature Engineering")

# 3.1 - Create FamilySize
df_clean['FamilySize'] = df_clean['sibsp'] + df_clean['parch'] + 1
print(f"FamilySize range: {df_clean['FamilySize'].min()} to {df_clean['FamilySize'].max()}")

# 3.2 - Create IsAlone (1 if traveling alone, 0 otherwise)
df_clean['IsAlone'] = (df_clean['FamilySize'] == 1).astype(int)
print(f"Passengers traveling alone: {df_clean['IsAlone'].sum()}")

# 3.3 - Create AgeGroup categories
# seaborn's titanic dataset doesn't have 'name' column for title extraction
# Instead, we create age groups

def get_age_group(age):
    if age < 12:
        return 'Child'
    elif age < 20:
        return 'Teen'
    elif age < 35:
        return 'YoungAdult'
    elif age < 60:
        return 'MiddleAge'
    else:
        return 'Senior'

df_clean['AgeGroup'] = df_clean['age'].apply(get_age_group)

print("\nAge Groups:")
print(df_clean['AgeGroup'].value_counts())
print("\n")

# PART 4: Categorical Encoding

print("Categorical Encoding")

# Check which columns are still categorical
print("Categorical columns:")
cat_cols = df_clean.select_dtypes(include=['object', 'category']).columns
print(cat_cols.tolist())

# 4.1 - Label Encoding for binary categories
le_sex = LabelEncoder()
df_clean['sex'] = le_sex.fit_transform(df_clean['sex'])  # female=0, male=1
print(f"Sex encoding: {dict(zip(le_sex.classes_, range(len(le_sex.classes_))))}")

# 4.2 - One-Hot Encoding for multi-class categories (embarked, AgeGroup)
# This creates separate columns for each category
df_clean = pd.get_dummies(df_clean, columns=['embarked', 'AgeGroup'], drop_first=True)

print("\nColumns after encoding:")
print(df_clean.columns.tolist())
print("\n")

# PART 5: Outlier Handling

print("Outlier Detection (IQR Method)")

# Check fare for outliers (it's the most skewed)
Q1 = df_clean['fare'].quantile(0.25)
Q3 = df_clean['fare'].quantile(0.75)
IQR = Q3 - Q1
lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR

print(f"Fare: Q1={Q1:.2f}, Q3={Q3:.2f}, IQR={IQR:.2f}")
print(f"Outlier bounds: [{lower:.2f}, {upper:.2f}]")

# Count outliers
outliers = df_clean[(df_clean['fare'] < lower) | (df_clean['fare'] > upper)]
print(f"Number of fare outliers: {len(outliers)}")

# Instead of removing, we cap the outliers (keeps more data)
df_clean['fare'] = df_clean['fare'].clip(lower=lower, upper=upper)
print("Outliers capped to bounds")

# Apply log transform to fare (reduces skewness)
df_clean['fare'] = np.log1p(df_clean['fare'])  # log1p = log(1+x), handles zeros
print("Applied log transform to fare")
print("\n")

# PART 6: Scaling

print("Scaling Numeric Features")

# Columns that need scaling
cols_to_scale = ['age', 'fare', 'sibsp', 'parch', 'FamilySize']

scaler = StandardScaler()
df_clean[cols_to_scale] = scaler.fit_transform(df_clean[cols_to_scale])

print("Scaled columns (mean≈0, std≈1):")
print(df_clean[cols_to_scale].describe().loc[['mean', 'std']])
print("\n")

# PART 7: Train / Test Split

print("Train/Test Split")

# Separate features (X) and target (y)
X = df_clean.drop(columns=['survived'])
y = df_clean['survived']

# Split: 80% train, 20% test
# stratify=y ensures same proportion of survived/died in both sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.2, 
    random_state=42,  # for reproducibility
    stratify=y
)

print(f"Training set size: {len(X_train)}")
print(f"Test set size: {len(X_test)}")
print(f"Survival rate in train: {y_train.mean():.2%}")
print(f"Survival rate in test: {y_test.mean():.2%}")
print("\n")

# PART 8: Modeling

print("Training Models")

# Model 1: Logistic Regression
lr_model = LogisticRegression(max_iter=500, random_state=42)
lr_model.fit(X_train, y_train)
lr_pred = lr_model.predict(X_test)
print("Logistic Regression trained!")

# Model 2: K-Nearest Neighbors
knn_model = KNeighborsClassifier(n_neighbors=5)
knn_model.fit(X_train, y_train)
knn_pred = knn_model.predict(X_test)
print("KNN trained!")
print("\n")

# PART 9: Evaluation

print("MODEL EVALUATION")

# Logistic Regression Results
print("\n--- Logistic Regression ---")
print(f"Accuracy: {accuracy_score(y_test, lr_pred):.4f}")
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, lr_pred))
print("\nClassification Report:")
print(classification_report(y_test, lr_pred))

# KNN Results
print("\n--- K-Nearest Neighbors (k=5) ---")
print(f"Accuracy: {accuracy_score(y_test, knn_pred):.4f}")
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, knn_pred))
print("\nClassification Report:")
print(classification_report(y_test, knn_pred))

# Comparaison & Conclusion

print("MODEL COMPARISON")

lr_acc = accuracy_score(y_test, lr_pred)
knn_acc = accuracy_score(y_test, knn_pred)

print(f"\nLogistic Regression Accuracy: {lr_acc:.4f}")
print(f"KNN Accuracy: {knn_acc:.4f}")

if lr_acc > knn_acc:
    print("\n✓ Logistic Regression performs better!")
    print("Reason: LR works well for binary classification with linear decision boundaries.")
else:
    print("\n✓ KNN performs better!")
    print("Reason: KNN captured non-linear patterns in the data.")

# Visualize confusion matrices
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

sns.heatmap(confusion_matrix(y_test, lr_pred), annot=True, fmt='d', cmap='Blues', ax=axes[0])
axes[0].set_title('Logistic Regression Confusion Matrix')
axes[0].set_xlabel('Predicted')
axes[0].set_ylabel('Actual')

sns.heatmap(confusion_matrix(y_test, knn_pred), annot=True, fmt='d', cmap='Greens', ax=axes[1])
axes[1].set_title('KNN Confusion Matrix')
axes[1].set_xlabel('Predicted')
axes[1].set_ylabel('Actual')

plt.tight_layout()
plt.savefig('titanic_confusion_matrices.png', dpi=150)
plt.show()

print("\nDone! Plots saved.")
