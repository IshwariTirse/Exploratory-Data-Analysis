# -*- coding: utf-8 -*-
"""
Created on Wed Aug 13 15:10:18 2025

@author: ADMIN
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
df=pd.read_csv("C:/4 PDA/bank_data.csv")
df.info()
df.describe()
#age-slightly right skewed
#y-slightly right skewed
#default-slightly right skewed
#unknown-slightly right skewed
df.shape
#first moment business decision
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
    plt.title(f"distribution of{val}")
    plt.tight_layout()
    plt.show()