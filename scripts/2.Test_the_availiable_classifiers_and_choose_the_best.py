# -*- coding: utf-8 -*-
"""
Created on Mon Dec  7 03:34:57 2026

@author: elma1
"""
#PROGRAM FOR MACHINE LEARNING ANALYSIS
#Purpose: compare the six classifiers and see which works best on this data

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.model_selection import RepeatedKFold
from sklearn.model_selection import cross_val_score
from sklearn.metrics import confusion_matrix, roc_curve, auc
from imblearn.over_sampling import SMOTE
#-------------------------------------------------------------------
def classyChoice(clChoice):
       
        if(clChoice==0):
            from sklearn.ensemble import RandomForestClassifier
            clf = RandomForestClassifier(n_estimators=10)

        elif(clChoice==1):
            from sklearn.tree import DecisionTreeClassifier # Import Decision Tree Classifier
            clf = DecisionTreeClassifier()
        
        elif(clChoice==2):
            from xgboost import XGBClassifier
            clf = XGBClassifier()

        elif(clChoice==3):
           from sklearn.ensemble import ExtraTreesClassifier
           clf = ExtraTreesClassifier(n_estimators=10, max_depth=None,
                                      min_samples_split=2, random_state=0)
        elif(clChoice==4):
           from sklearn.ensemble import AdaBoostClassifier as c
           clf = c(n_estimators=100)

        elif(clChoice==5):
           from sklearn.ensemble import GradientBoostingClassifier as c
           clf = c(n_estimators=100,learning_rate=1.0,max_depth=1, random_state=0)
        return(clf)    
#-------------------------------------------------------------------
namesOfClassifiers=['RandomForest','CART','XGBoost',
                    'ExtraTrees','AdaBoost','GradientBoost']
#=========================================================================
# Read the data and prepare X, y, fNames  (identical to script 2)
#=========================================================================
path='C:\\Users\\elma1\\Desktop\\ML'
file='training_data_descriptors.csv'
data=pd.read_csv(os.path.join(path, file))
label_column='Standard Text Value'

label_plus_descriptors=data.drop(columns=data.columns[:7])
label=label_plus_descriptors[label_column]
descriptors=label_plus_descriptors.drop(columns=[label_column])

#Remove descriptors that cannot separate the two classes
constant=descriptors.nunique() <= 1
mostly_zero=descriptors.eq(0).mean() > 0.95
to_drop=constant | mostly_zero
descriptors=descriptors.loc[:, ~to_drop]

#Scale every descriptor to the range 0-1
descriptors=descriptors.apply(lambda c: (c - c.min()) / (c.max() - c.min()))
descriptors=descriptors.fillna(0.0)

#1 = Active, 0 = Not Active
X=descriptors.values.astype('float64')
y=(label=='Active').astype(int).values
fNames=np.asarray(descriptors.columns)

print(f'X: {X.shape}   Active (1): {int((y==1).sum())}   Not Active (0): {int((y==0).sum())}')

#=========================================================================
# Load the descriptors chosen by script 2
#=========================================================================
stem=os.path.splitext(file)[0]
ids_file  =os.path.join(path, stem + '_features-importance_ids.txt')
names_file=os.path.join(path, stem + '_features-importance_Names.txt')

id_fwi=np.loadtxt(ids_file).astype(int)
selected_names=np.loadtxt(names_file, dtype='str')

print(f'\nscript 2 selected {len(id_fwi)} descriptors')

#Safety check: the ids must point at the names script 2 saved
if list(fNames[id_fwi]) != list(selected_names):
    raise ValueError('ids and names do not match - rerun script 2')
print('ids and names agree')

#Keep only those descriptors, in importance order
X=X[:, id_fwi]
fNames=selected_names

print(f'X is now {X.shape[0]} molecules x {X.shape[1]} descriptors')
print('most important first:', list(fNames[:5]))

#=========================================================================
# Choose the classifier and how many descriptors to try
#=========================================================================
print('\nAvailable classifiers:')
for i, n in enumerate(namesOfClassifiers):
    print(f'  {i}: {n}')

clChoice=int(input('give id number of classifier (0 to 5): '))
if clChoice not in (0,1,2,3,4,5):
    raise ValueError('classifier not available')

n_features=int(input(f'give maximum number of descriptors to try (2 to {len(fNames)}): '))
if n_features<2:
    n_features=3
if n_features>len(fNames):
    n_features=len(fNames)

number_of_epochs=5
results=[]

plt.figure(figsize=(12,10))

#=========================================================================
# Train and evaluate, repeated for several epochs
#=========================================================================
for epoch in range(number_of_epochs):
    print(f'\n--- epoch {epoch+1} of {number_of_epochs} ---')

    #Split FIRST, keeping the class proportions
    X_TRAIN, X_TEST, y_TRAIN, y_TEST = train_test_split(
        X, y, test_size=0.30, stratify=y)

    #Balance ONLY the training half, so the test set stays real
    X_TRAIN, y_TRAIN = SMOTE().fit_resample(X_TRAIN, y_TRAIN)
    print(f'train: {X_TRAIN.shape[0]} molecules after SMOTE,  test: {X_TEST.shape[0]}')

    #Try the top 1 descriptor, then the top 2, then the top 3 ...
    model=classyChoice(clChoice)
    bestFeatures=[]
    maxAccuracy=0

    for n_feats in range(1, n_features+1):
        feats=np.arange(0, n_feats)

        cv=RepeatedKFold(n_splits=10, n_repeats=5, random_state=1)
        scores=cross_val_score(model, X_TRAIN[:,feats], y_TRAIN,
                               scoring='accuracy', cv=cv, n_jobs=-1)
        accuracy=scores.mean()

        print(f'   {n_feats:2d} descriptors -> cv accuracy {accuracy:.3f}')

        if accuracy>maxAccuracy:
            maxAccuracy=accuracy
            bestFeatures=feats
            
    #---------------------------------------------------------------------
    # Evaluate the best descriptor set on the untouched test data
    #---------------------------------------------------------------------
    feats=bestFeatures
    model.fit(X_TRAIN[:,feats], y_TRAIN)
    y_pred=model.predict(X_TEST[:,feats])

    TT=confusion_matrix(y_TEST, y_pred)

    #1 = Active, 0 = Not Active
    total_acc    =(TT[0,0]+TT[1,1])/np.sum(TT)
    notactive_acc=TT[0,0]/(TT[0,0]+TT[0,1])     #specificity
    active_acc   =TT[1,1]/(TT[1,1]+TT[1,0])     #sensitivity

    #ROC curve - probability of being Active
    y_score=model.predict_proba(X_TEST[:,feats])[:,1]
    fpr, tpr, _ = roc_curve(y_TEST, y_score)
    roc_auc=auc(fpr, tpr)

    plt.plot(fpr, tpr, lw=2,
             label=f'epoch {epoch+1}: AUC={roc_auc:.3f}, acc={total_acc:.3f}, '
                   f'{len(feats)} descriptors')

    print(f'  best: {len(feats)} descriptors -> {list(fNames[feats])}')
    print(f'  accuracy {total_acc:.3f}   Active {active_acc:.3f}   '
          f'Not Active {notactive_acc:.3f}   AUC {roc_auc:.3f}')
    print(f'  confusion matrix:\n{TT}')

    results.append([round(total_acc,3), round(notactive_acc,3),
                    round(active_acc,3), round(roc_auc,3), len(feats)])
    
#=========================================================================
# Final results
#=========================================================================
plt.plot([0,1],[0,1], color='navy', lw=2, linestyle='--')
plt.xlim([0,1]); plt.ylim([0,1.05])
plt.xlabel('False Positive Rate'); plt.ylabel('True Positive Rate')
plt.title(f'{file}\nClassifier: {namesOfClassifiers[clChoice]}')
plt.legend(loc='lower right'); plt.grid()
plt.show()

DF_results=pd.DataFrame(results, columns=['Total acc.','NotActive acc.',
                                          'Active acc.','ROC_AUC','No of descriptors'])
print('\n', DF_results.to_string())
print(f"\nmean accuracy       : {DF_results['Total acc.'].mean():.3f}")
print(f"mean Active acc.    : {DF_results['Active acc.'].mean():.3f}")
print(f"mean Not Active acc.: {DF_results['NotActive acc.'].mean():.3f}")
print(f"mean ROC_AUC        : {DF_results['ROC_AUC'].mean():.3f}")
