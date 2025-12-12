# Tutorial 05 - Data Cleaning and Visualization
# Project 01 : Medical Dataset Exercise

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler

# Create the dataset
data = {
    'PatientID': ['P001', 'P002', 'P003', 'P004', 'P005', 'P006', 'P007', 'P008', 'P009', 'P010'],
    'Age': [25, np.nan, 65, 50, 80, 120, 45, 38, np.nan, 55],
    'BloodPressure': [120, 130, np.nan, 110, 200, 95, 125, 118, 122, 210],
    'Cholesterol': [200, 180, 250, 190, 300, 180, np.nan, 210, 220, 350],
    'Gender': ['Female', 'male', 'Male', 'female', 'MALE', None, 'Female', 'female', 'FEMALE', 'Male'],
    'Diagnosis': ['Diabetes', 'Healthy', 'Diabetes', 'Healthy', 'Hypertension', 'Healthy', 'Diabetes', 'Healthy', None, 'Hypertension']
}

df = pd.DataFrame(data)

print("Original Dataset")
print(df)
print("\n")


# STEP 1: DATA CLEANING


# 1.1 - Make Gender and Diagnosis consistent (lowercase, strip spaces)
df['Gender'] = df['Gender'].str.lower().str.strip()
df['Diagnosis'] = df['Diagnosis'].str.lower().str.strip()

print("After making text consistent:")
print(df[['Gender', 'Diagnosis']])
print("\n")

# 1.2 - Fill missing categorical values with mode (most common value)
df['Gender'] = df['Gender'].fillna(df['Gender'].mode()[0])
df['Diagnosis'] = df['Diagnosis'].fillna(df['Diagnosis'].mode()[0])

print("After filling missing categorical values:")
print(df[['Gender', 'Diagnosis']])
print("\n")

# 1.3 - Fill missing numeric values with median
df['Age'] = df['Age'].fillna(df['Age'].median())
df['BloodPressure'] = df['BloodPressure'].fillna(df['BloodPressure'].median())
df['Cholesterol'] = df['Cholesterol'].fillna(df['Cholesterol'].median())

print("After filling missing numeric values:")
print(df[['Age', 'BloodPressure', 'Cholesterol']])
print("\n")

# 1.4 - Remove outliers using IQR method
def remove_outliers_iqr(dataframe, column):
    Q1 = dataframe[column].quantile(0.25)
    Q3 = dataframe[column].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    # filter out outliers
    clean_df = dataframe[(dataframe[column] >= lower_bound) & (dataframe[column] <= upper_bound)]
    return clean_df

# apply to numeric columns
numeric_cols = ['Age', 'BloodPressure', 'Cholesterol']
for col in numeric_cols:
    df = remove_outliers_iqr(df, col)

print(f"After removing outliers: {len(df)} rows remaining")
print(df)
print("\n")

# 1.5 - Encode categorical variables
le_gender = LabelEncoder()
le_diagnosis = LabelEncoder()

df['Gender_encoded'] = le_gender.fit_transform(df['Gender'])
df['Diagnosis_encoded'] = le_diagnosis.fit_transform(df['Diagnosis'])

print("After encoding categorical variables:")
print(df[['Gender', 'Gender_encoded', 'Diagnosis', 'Diagnosis_encoded']])
print("\n")

# 1.6 - Scale numeric columns
scaler = StandardScaler()
df[['Age_scaled', 'BP_scaled', 'Chol_scaled']] = scaler.fit_transform(df[['Age', 'BloodPressure', 'Cholesterol']])

print("After scaling numeric columns:")
print(df[['Age', 'Age_scaled', 'BloodPressure', 'BP_scaled', 'Cholesterol', 'Chol_scaled']])
print("\n")

# STEP 2: VISUALIZATION

# set the style
sns.set_style("whitegrid")
plt.figure(figsize=(15, 5))

# 2.1 - Scatter plot: Age vs BloodPressure by Gender
plt.subplot(1, 3, 1)
sns.scatterplot(data=df, x='Age', y='BloodPressure', hue='Gender', style='Gender', s=100)
plt.title('Age vs Blood Pressure by Gender')
plt.xlabel('Age')
plt.ylabel('Blood Pressure')

# 2.2 - Box plot: Cholesterol distribution by Diagnosis
plt.subplot(1, 3, 2)
sns.boxplot(data=df, x='Diagnosis', y='Cholesterol', hue='Diagnosis', palette='Set2', legend=False)
plt.title('Cholesterol Distribution by Diagnosis')
plt.xlabel('Diagnosis')
plt.ylabel('Cholesterol')

# 2.3 - Combine Age, BloodPressure, Cholesterol for comparison by Diagnosis
# we need to melt the data first for easy comparison because it transforms the data into a long format so seaborn can plot multiple colums in the same x-axis
plt.subplot(1, 3, 3)
df_melted = df.melt(id_vars=['PatientID', 'Diagnosis'], 
                     value_vars=['Age_scaled', 'BP_scaled', 'Chol_scaled'],
                     var_name='Metric', 
                     value_name='Scaled_Value')

sns.boxplot(data=df_melted, x='Metric', y='Scaled_Value', hue='Diagnosis', palette='pastel')
plt.title('Comparison of Metrics by Diagnosis (Scaled)')
plt.xlabel('Metric')
plt.ylabel('Scaled Value')
plt.legend(title='Diagnosis', bbox_to_anchor=(1.02, 1), loc='upper left')

plt.tight_layout()
plt.savefig('medical_analysis.png', dpi=150, bbox_inches='tight')
plt.show()

print("Plot saved as 'medical_analysis.png'")
