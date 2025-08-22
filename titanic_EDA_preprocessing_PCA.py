# -*- coding: utf-8 -*-
"""
Created on Tue Aug 19 12:48:40 2025

@author: ADMIN
"""

import seaborn as sns
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import scipy.stats as stats
from sklearn.preprocessing import MinMaxScaler, StandardScaler, PowerTransformer
from sklearn.decomposition import PCA
from imblearn.over_sampling import SMOTE
from sklearn.feature_selection import VarianceThreshold

# =========================
# Load Dataset
# =========================
titanic = sns.load_dataset("titanic")

# First look at the dataset
print(titanic.head())
'''
survived  pclass     sex   age  ...  deck  embark_town  alive  alone
0         0       3    male  22.0  ...   NaN  Southampton     no  False
1         1       1  female  38.0  ...     C    Cherbourg    yes  False
2         1       3  female  26.0  ...   NaN  Southampton    yes   True
3         1       1  female  35.0  ...     C  Southampton    yes  False
4         0       3    male  35.0  ...   NaN  Southampton     no   True

[5 rows x 15 columns]
'''
print("\nShape of dataset:", titanic.shape)
#Shape of dataset: (891, 15)
print("\nDataset Info:")
print(titanic.info())
'''
Dataset Info:
<class 'pandas.core.frame.DataFrame'>
RangeIndex: 891 entries, 0 to 890
Data columns (total 15 columns):
 #   Column       Non-Null Count  Dtype   
---  ------       --------------  -----   
 0   survived     891 non-null    int64   
 1   pclass       891 non-null    int64   
 2   sex          891 non-null    object  
 3   age          714 non-null    float64 
 4   sibsp        891 non-null    int64   
 5   parch        891 non-null    int64   
 6   fare         891 non-null    float64 
 7   embarked     889 non-null    object  
 8   class        891 non-null    category
 9   who          891 non-null    object  
 10  adult_male   891 non-null    bool    
 11  deck         203 non-null    category
 12  embark_town  889 non-null    object  
 13  alive        891 non-null    object  
 14  alone        891 non-null    bool    
dtypes: bool(2), category(2), float64(2), int64(4), object(5)
memory usage: 80.7+ KB
None
'''
# =========================
# A. Exploratory Data Analysis (EDA)
# =========================

# Select only numerical columns
num_cols = titanic.select_dtypes(include=['int64','float64']).columns

# 1. Statistical Moments
print("Statistical Moments:\n")
for col in num_cols:
    print(f"{col}:")
    print(f" Mean = {titanic[col].mean()}")    # First Moment: Central Tendency
    print(f" Variance = {titanic[col].var()} | Std = {titanic[col].std()}")  # Second Moment: Dispersion
    print(f" Skewness = {titanic[col].skew()}")  # Third Moment: Symmetry
    print(f" Kurtosis = {titanic[col].kurt()}\n") # Fourth Moment: Peakedness
'''
survived:
 Mean = 0.3838383838383838
 Variance = 0.2367722165474984 | Std = 0.4865924542648585
 Skewness = 0.4785234382949897
 Kurtosis = -1.775004671066304

pclass:
 Mean = 2.308641975308642
 Variance = 0.6990151199889065 | Std = 0.8360712409770513
 Skewness = -0.6305479068752845
 Kurtosis = -1.2800149715782825

age:
 Mean = 29.69911764705882
 Variance = 211.0191247463081 | Std = 14.526497332334044
 Skewness = 0.38910778230082704
 Kurtosis = 0.17827415364210353

sibsp:
 Mean = 0.5230078563411896
 Variance = 1.2160430774662894 | Std = 1.1027434322934275
 Skewness = 3.6953517271630565
 Kurtosis = 17.880419726645968

parch:
 Mean = 0.38159371492704824
 Variance = 0.6497282437357467 | Std = 0.8060572211299559
 Skewness = 2.7491170471010933
 Kurtosis = 9.778125179021648

fare:
 Mean = 32.204207968574636
 Variance = 2469.436845743117 | Std = 49.693428597180905
 Skewness = 4.787316519674893
 Kurtosis = 33.39814088089868

'''
# Takeaway: Moments give statistical summary – mean for central value,
# variance/SD for spread, skewness for asymmetry, kurtosis for tail heaviness.

# 2. Histograms of numerical columns
titanic[num_cols].hist(figsize=(10,8))
plt.suptitle("Histograms of Numerical Features")
plt.show()
# Takeaway: Histograms show distribution shape (normal, skewed, etc.)

# 3. Boxplot: Age vs Survival
sns.boxplot(x="survived", y="age", data=titanic)
plt.title("Boxplot: Age vs Survived")
plt.show()
# Takeaway: Boxplots highlight outliers and how distribution differs across survival.

# 4. Joint Plot between Age and Fare
sns.jointplot(x="age", y="fare", data=titanic, kind="scatter")
# Takeaway: Joint plots show relationship between two variables.

# 5. Joint Plot with hue = sex
sns.jointplot(x="age", y="fare", data=titanic, hue="sex", kind="scatter")
# Takeaway: Adding hue helps see gender differences in fare/age distribution.

# 6. Pair Plot with survival hue
sns.pairplot(titanic[["age","fare","sibsp","parch","survived"]], hue="survived")
plt.show()
# Takeaway: Pairplot shows pairwise relationships across multiple features.

# 7. Heatmap of correlation
sns.heatmap(titanic[num_cols].corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()
# Takeaway: Correlation matrix shows linear relationships between numerical features.

# 8. PDF & CDF for Age
plt.figure(figsize=(8,5))
sns.kdeplot(titanic["age"].dropna(), label="PDF")  # PDF = probability density
plt.title("PDF of Age")
plt.legend()
plt.show()

sorted_age = np.sort(titanic["age"].dropna())
cdf = np.arange(len(sorted_age))/float(len(sorted_age))
plt.plot(sorted_age, cdf, label="CDF")  # CDF = cumulative probability
plt.title("CDF of Age")
plt.legend()
plt.show()
# Takeaway: PDF shows distribution density; CDF shows cumulative probability.

# 9. Count Plot of passenger class
sns.countplot(x="class", data=titanic)
plt.title("Count Plot of Passenger Class")
plt.show()
# Takeaway: Countplots are useful for categorical frequency distribution.

# 10. Bar Graph of average fare by class
sns.barplot(x="class", y="fare", data=titanic, estimator=np.mean)
plt.title("Average Fare per Class")
plt.show()
# Takeaway: Bar graphs show aggregated values across categories.

# 11. Pie Chart of survival proportion
titanic["survived"].value_counts().plot.pie(autopct="%1.1f%%", labels=["Died","Survived"])
plt.title("Survival Proportion")
plt.ylabel("")
plt.show()
# Takeaway: Pie charts give a quick proportion view (e.g., survival rate).

# =========================
# B. Data Preprocessing
# =========================

# 3. Shape
print("\nShape:", titanic.shape)
# Takeaway: Important to know how many rows/columns we start with.
#Shape: (891, 15)

# 4. Drop columns with too many missing values
#titanic = titanic.drop(columns=["deck"])
# Takeaway: Deck has >70% missing, safe to drop.

# 5. Fill missing values
titanic["age"].fillna(titanic["age"].mean(), inplace=True)  # numerical -> mean
titanic["embarked"].fillna(titanic["embarked"].mode()[0], inplace=True)  # categorical -> mode
# Takeaway: Filling missing values avoids errors in ML pipeline.

# 6. Outlier treatment using IQR for fare
Q1, Q3 = titanic["fare"].quantile([0.25, 0.75])
IQR = Q3 - Q1
lower, upper = Q1 - 1.5*IQR, Q3 + 1.5*IQR
titanic["fare"] = np.where(titanic["fare"]>upper, upper, titanic["fare"])
titanic["fare"] = np.where(titanic["fare"]<lower, lower, titanic["fare"])
# Takeaway: IQR method caps extreme values, preventing model bias.

# 7. Normalization (Min-Max Scaling)
scaler = MinMaxScaler()
titanic["fare_norm"] = scaler.fit_transform(titanic[["fare"]])
# Takeaway: Normalization brings features into [0,1] range.

# 8. Standardization (Z-score scaling)
std_scaler = StandardScaler()
titanic["fare_std"] = std_scaler.fit_transform(titanic[["fare"]])
# Takeaway: Standardization centers features to mean=0, std=1.

# 9. Log Transformation
titanic["fare_log"] = np.log1p(titanic["fare"])
# Takeaway: Log helps reduce skewness in positively skewed data.

# 10. Box-Cox Transformation

from scipy.stats import boxcox
titanic["fare_boxcox"], _ = boxcox(titanic["fare"] + abs(titanic["fare"].min()) + 1)

# Takeaway: Box-Cox stabilizes variance, making data more normal-like.

# 11. Remove zero variance features
sel = VarianceThreshold(threshold=0.0)
titanic_var = titanic[num_cols].dropna()
sel.fit(titanic_var)
# Takeaway: Zero variance features don’t add information for ML.

# 12. One-Hot Encoding for categorical variables
# 12. One-Hot Encoding for categorical variables (encode all categorical features)
titanic_encoded = pd.get_dummies(titanic, drop_first=True)

# 13. Balance dataset using SMOTE
X = titanic_encoded.drop("survived", axis=1)
y = titanic_encoded["survived"]

smote = SMOTE(random_state=42)
X_res, y_res = smote.fit_resample(X.fillna(0), y)

print("Resampled Shape:", X_res.shape, y_res.shape)

# 14. PCA for Dimensionality Reduction
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_res)

plt.scatter(X_pca[:,0], X_pca[:,1], c=y_res, cmap="coolwarm", alpha=0.6)
plt.title("PCA - Titanic Dataset (2D)")
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.show()








