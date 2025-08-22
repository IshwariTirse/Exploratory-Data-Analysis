# -*- coding: utf-8 -*-
"""
Created on Tue Aug 12 18:07:01 2025

@author: ADMIN
"""
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
df=pd.read_csv('C:/4 PDA/education.csv')
df.info()
df=df.rename(columns={'datasrno':'srno','workex':'experi','gmat':'score'})
df.dtypes
df.shape
df.describe()
'''
experience-mean is greater than median right skewed 
score-mean is greater than median so right skewed
srno-both are equal so symmentrical
'''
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
    plt.subplot(3, 2, i+1)
    sns.histplot(df[val], kde=True)
    plt.title(f'Distribution of {val}')
    plt.tight_layout()
    plt.show()
    
print(df.kurtosis(numeric_only=True))
df.isnull().sum()
#no null value
df.duplicated().sum()
#there is no duplicates
#visualization
sns.pairplot(df)
cor=df.select_dtypes(include='number').corr()
sns.heatmap(cor,annot=True)
