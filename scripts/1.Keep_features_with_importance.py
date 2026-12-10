# -*- coding: utf-8 -*-
"""
Created on Sun Dec  6 17:56:39 2026

@author: elma1
"""

#THE PROGRAM CALCULATES FEATURES IMPORTANCE
#===================================================================================================================
#Purpose
#You have 217 descriptors.
#Training on all of them invites overfitting, the model finds patterns in noise.
#Script 2 narrows the field by asking which descriptors genuinely carry signal about Active versus Not Active.
#It does this by employed different classifiers.
#A single classifier's importance ranking is unstable:
#run a Random Forest twice with different seeds and the top 20 shifts.
#So the script runs six different algorithms, repeats the whole thing for N epochs,
#and counts how often each descriptor lands in a top-20 list.
#Descriptors that keep appearing across different algorithms are the ones to trust.
#==================================================================================================================
import os
import pandas as pd
import numpy as np
import xgboost
#==============================================================================
# The six classifiers
#=========================================================================
def classyChoice(clChoice):
    if clChoice==0:
        from sklearn.ensemble import RandomForestClassifier
        clf=RandomForestClassifier(n_estimators=10)
    elif clChoice==1:
        from sklearn.tree import DecisionTreeClassifier
        clf=DecisionTreeClassifier()
    elif clChoice==2:
        from xgboost import XGBClassifier
        clf=XGBClassifier()
    elif clChoice==3:
        from sklearn.ensemble import ExtraTreesClassifier
        clf=ExtraTreesClassifier(n_estimators=10, max_depth=None,
                                 min_samples_split=2, random_state=0)
    elif clChoice==4:
        from sklearn.ensemble import AdaBoostClassifier
        clf=AdaBoostClassifier(n_estimators=100)
    elif clChoice==5:
        from sklearn.ensemble import GradientBoostingClassifier
        clf=GradientBoostingClassifier(n_estimators=100, learning_rate=1.0,
                                       max_depth=1, random_state=0)
    return clf
#===============================================================================================
namesOfClassifiers=['RandomForest','CART','XGBoost',
                    'ExtraTrees','AdaBoost','GradientBoost']

#Read training data 
path='C:\\Users\\elma1\\Desktop\\ML'    #input the right path
file='training_data_descriptors.csv'        #input the name of the file        
data=pd.read_csv(os.path.join(path, file))
label_column='Standard Text Value'

label_plus_descriptors=data.drop(columns=data.columns[:7])
label=label_plus_descriptors[label_column]
descriptors=label_plus_descriptors.drop(columns=[label_column])
print('descriptors to start with:', descriptors.shape[1])

#Remove descriptors that cannot separate the two classes:
#Constant: the same value for every molecule
#Mostly zero: zero in more than 95% of the molecules
constant=descriptors.nunique() <= 1
mostly_zero=descriptors.eq(0).mean() > 0.95
to_drop=constant | mostly_zero

print(f'  {int(constant.sum())} constant descriptors')
print(f'  {int(mostly_zero.sum())} descriptors are zero in more than 95% of molecules')
print(f'  {int(to_drop.sum())} removed in total')

#Keep only the descriptors that were NOT flagged
descriptors=descriptors.loc[:, ~to_drop]
print('descriptors kept:', descriptors.shape[1])

#Scale every descriptor to the range 0-1
descriptors=descriptors.apply(lambda c: (c - c.min()) / (c.max() - c.min()))
descriptors=descriptors.fillna(0.0)

#The three objects the rest of the script works with
#1 = Active, 0 = Not Active
X=descriptors.values.astype('float64')
y=(label=='Active').astype(int).values
fNames=np.asarray(descriptors.columns)

print(f'\nX: {X.shape}   y: {y.shape}   fNames: {fNames.shape}')
print(f'Active (1): {int((y==1).sum())}   Not Active (0): {int((y==0).sum())}')

#=========================================================================
# Vote: run every classifier many times, collect the top 20 each time
#=========================================================================
number_of_epochs=int(input('give number of epochs: '))
top_n=20

all_top_features=[]

for epoch in range(number_of_epochs):
    print(f'epoch {epoch+1} of {number_of_epochs}')

    for clChoice in range(6):
        model=classyChoice(clChoice)
        model.fit(X, y)

        importance=model.feature_importances_
        order=np.argsort(importance)[::-1]
        top_names=fNames[order][:top_n]

        for name in top_names:
            all_top_features.append(name)

print(f'\ncollected {len(all_top_features)} votes')

#Count how many times each descriptor appeared
counts=pd.Series(all_top_features).value_counts()
print(counts.head(25).to_string())

#=========================================================================
# Keep the descriptors that appeared often enough
#=========================================================================
selected=counts[counts > number_of_epochs]
print(f'\n{len(selected)} descriptors passed the threshold (>{number_of_epochs} votes)')
print(selected.to_string())

selected_names=np.asarray(selected.index)

#Find where each selected descriptor sits in fNames
ids=[]
for name in selected_names:
    position=list(fNames).index(name)
    ids.append(position)
ids=np.asarray(ids, int)

#Save both files
stem=os.path.splitext(file)[0]
names_file=os.path.join(path, stem + '_features-importance_Names.txt')
ids_file  =os.path.join(path, stem + '_features-importance_ids.txt')

np.savetxt(names_file, selected_names, fmt='%s')
np.savetxt(ids_file,   ids,            fmt='%d')

print('\nwritten:')
print(' ', names_file)
print(' ', ids_file)
