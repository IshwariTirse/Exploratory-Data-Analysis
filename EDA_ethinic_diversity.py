# -*- coding: utf-8 -*-
"""
Created on Wed Aug 13 14:51:49 2025

@author: ADMIN
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
df=pd.read_csv('C:/4 PDA/ethnic diversity.csv')
df.info()
df.describe()
#empid-slightly left skewed
#zip-right skewed
#salaries-right skewed
#age-left skewed
df.shape
#(310, 13)
from scipy import stats
print(df.mean(numeric_only=True))
print(df.median(numeric_only=True))
from scipy.stats import skew, kurtosis
print(df.var(numeric_only=True))
print(df.std(numeric_only=True))
print(df.skew(numeric_only=True))

a=df.select_dtypes(include='number').columns.tolist()
plt.figure(figsize=(8,8))
for i, val in enumerate(a):
    plt.subplot(3,2,i+1)
    sns.histplot(df[val],kde=True)
    plt.title(f"Distribution of {val}")
    plt.tight_layout()
    plt.show()
    

print(df.kurtosis(numeric_only=True))
df.isnull().sum()
df.duplicated().sum()
sns.pairplot(df)
cor=df.select_dtypes(include='number').corr()
sns.heatmap(cor,annot=True)
  