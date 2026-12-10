# -*- coding: utf-8 -*-
"""
Created on Mon Dec  7 05:31:31 2026

@author: elma1
"""

#SYSTEM DEPLOYMENT
#Trains the final model, and classifies the pharmit hits
#1 = Active, 0 = Not Active

import os
import pickle
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.model_selection import RepeatedKFold
from sklearn.model_selection import cross_val_score
from sklearn.metrics import confusion_matrix, roc_curve, auc
from imblearn.over_sampling import SMOTE

#-------------------------------------------------------------------------
def classyChoice(clChoice):
    if(clChoice==0):
        from sklearn.ensemble import RandomForestClassifier
        clf = RandomForestClassifier(n_estimators=10)
    elif(clChoice==1):
        from sklearn.tree import DecisionTreeClassifier
        clf = DecisionTreeClassifier()
    elif(clChoice==2):
        from xgboost import XGBClassifier
        clf = XGBClassifier()
    elif(clChoice==3):
        from sklearn.ensemble import ExtraTreesClassifier
        clf = ExtraTreesClassifier(n_estimators=10, max_depth=None,
                                   min_samples_split=2, random_state=0)
    elif(clChoice==4):
        from sklearn.ensemble import AdaBoostClassifier
        clf = AdaBoostClassifier(n_estimators=100)
    elif(clChoice==5):
        from sklearn.ensemble import GradientBoostingClassifier
        clf = GradientBoostingClassifier(n_estimators=100, learning_rate=1.0,
                                         max_depth=1, random_state=0)
    return clf

namesOfClassifiers=['RandomForest','CART','XGBoost',
                    'ExtraTrees','AdaBoost','GradientBoost']
#------------------------------------------------------------------------
def molport_code(name):
    """Keep only the MolPort catalogue number from the full name string."""
    for token in str(name).split():
        if token.lower().startswith('molport'):
            return token
    return str(name).split()[0]      #fallback if no MolPort id is present
#=========================================================================
# 1. Read the training data  (same preparation as scripts 2 and 3a)
#=========================================================================
path='C:\\Users\\elma1\\Desktop\\ML'
file='training_data_descriptors.csv'
hits_file='pharmit_hits_descriptors.csv'

data=pd.read_csv(os.path.join(path, file))
label_column='Standard Text Value'

#Keep the molecule ids so misclassified compounds can be named later
molecule_names=np.asarray(data['Molecule ChEMBL ID'], str)

label_plus_descriptors=data.drop(columns=data.columns[:7])
label=label_plus_descriptors[label_column]
descriptors=label_plus_descriptors.drop(columns=[label_column])

constant=descriptors.nunique() <= 1
mostly_zero=descriptors.eq(0).mean() > 0.95
to_drop=constant | mostly_zero
descriptors=descriptors.loc[:, ~to_drop]

#Keep min and max BEFORE scaling, so the hits can be scaled the same way
descriptor_min=descriptors.min()
descriptor_max=descriptors.max()

descriptors=(descriptors - descriptor_min)/(descriptor_max - descriptor_min)
descriptors=descriptors.fillna(0.0)

#1 = Active, 0 = Not Active
X=descriptors.values.astype('float64')
y=(label=='Active').astype(int).values
fNames=np.asarray(descriptors.columns)

print(f'X: {X.shape}   Active (1): {int((y==1).sum())}   Not Active (0): {int((y==0).sum())}')

#=========================================================================
# 2. Load the descriptors chosen by script 2
#=========================================================================
stem=os.path.splitext(file)[0]
id_fwi        =np.loadtxt(os.path.join(path, stem+'_features-importance_ids.txt')).astype(int)
selected_names=np.loadtxt(os.path.join(path, stem+'_features-importance_Names.txt'), dtype='str')

if list(fNames[id_fwi]) != list(selected_names):
    raise ValueError('ids and names do not match - rerun script 2')

X=X[:, id_fwi]
fNames=np.asarray([str(n) for n in selected_names])
print(f'selected descriptors: {X.shape[1]}')

#=========================================================================
# 3. Put 40 molecules aside as a true external validation set
#=========================================================================
all_idx=np.arange(len(y))
idx_design, idx_ext = train_test_split(all_idx, test_size=40,
                                       stratify=y, random_state=1234)

X_DESIGN, y_DESIGN = X[idx_design], y[idx_design]
X_EXT,    y_EXT    = X[idx_ext],    y[idx_ext]
names_EXT          = molecule_names[idx_ext]

print(f'design set: {X_DESIGN.shape}   external set: {X_EXT.shape}')
print(f'external set has {int((y_EXT==1).sum())} Active and {int((y_EXT==0).sum())} Not Active')

#=========================================================================
# 4. Build the model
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

#Split first, then balance only the training half
X_TRAIN, X_TEST, y_TRAIN, y_TEST = train_test_split(
    X_DESIGN, y_DESIGN, test_size=0.30, stratify=y_DESIGN)
X_TRAIN, y_TRAIN = SMOTE().fit_resample(X_TRAIN, y_TRAIN)
print(f'\ntrain after SMOTE: {X_TRAIN.shape}   test: {X_TEST.shape}')

model=classyChoice(clChoice)
bestFeatures=[]
maxAccuracy=0

for n_feats in range(1, n_features+1):
    feats=np.arange(0, n_feats)
    cv=RepeatedKFold(n_splits=10, n_repeats=5, random_state=1)
    accuracy=cross_val_score(model, X_TRAIN[:,feats], y_TRAIN,
                             scoring='accuracy', cv=cv, n_jobs=-1).mean()
    print(f'   {n_feats:2d} descriptors -> cv accuracy {accuracy:.3f}')
    if accuracy>maxAccuracy:
        maxAccuracy=accuracy
        bestFeatures=feats

best_names=fNames[bestFeatures]
print(f'\nbest: {len(bestFeatures)} descriptors, cv accuracy {maxAccuracy:.3f}')
print(f'descriptors used: {list(best_names)}')

#=========================================================================
# 5. Evaluate on the internal test set
#=========================================================================
model.fit(X_TRAIN[:,bestFeatures], y_TRAIN)
y_pred=model.predict(X_TEST[:,bestFeatures])

TT=confusion_matrix(y_TEST, y_pred)
total_acc    =(TT[0,0]+TT[1,1])/np.sum(TT)
notactive_acc=TT[0,0]/(TT[0,0]+TT[0,1])
active_acc   =TT[1,1]/(TT[1,1]+TT[1,0])

y_score=model.predict_proba(X_TEST[:,bestFeatures])[:,1]
fpr, tpr, _ = roc_curve(y_TEST, y_score)
roc_auc=auc(fpr, tpr)

print(f'\ninternal test: accuracy {total_acc:.3f}   Active {active_acc:.3f}   '
      f'Not Active {notactive_acc:.3f}   AUC {roc_auc:.3f}')
print(f'confusion matrix:\n{TT}')

plt.figure(figsize=(8,6))
plt.plot(fpr, tpr, lw=2, label=f'AUC={roc_auc:.3f}, accuracy={total_acc:.3f}, '
                               f'{len(bestFeatures)} descriptors')
plt.plot([0,1],[0,1], color='navy', lw=2, linestyle='--')
plt.xlim([0,1]); plt.ylim([0,1.05])
plt.xlabel('False Positive Rate'); plt.ylabel('True Positive Rate')
plt.title(f'Final model: {namesOfClassifiers[clChoice]}')
plt.legend(loc='lower right'); plt.grid()
plt.show()

#=========================================================================
# 6. Save the model and everything needed to reuse it
#=========================================================================
model_file=os.path.join(path, stem + '_best_model.sav')
pickle.dump(model, open(model_file, 'wb'))

np.savetxt(os.path.join(path, stem + '_best_features_Names.txt'), best_names, fmt='%s')

#The scaling used on the training data, so new molecules get the same treatment
scaling=pd.DataFrame({'descriptor': best_names,
                      'min': descriptor_min[best_names].values,
                      'max': descriptor_max[best_names].values})
scaling.to_csv(os.path.join(path, stem + '_scaling.csv'), index=False)

print(f'\nsaved: {model_file}')
print('saved: best feature names and scaling values')

#=========================================================================
# 7. Reload the model and test it on the untouched external 40
#=========================================================================
Mdl=pickle.load(open(model_file, 'rb'))

pred_ext=Mdl.predict(X_EXT[:,bestFeatures])
acc_ext=(pred_ext==y_EXT).mean()

DDF=pd.DataFrame({'Molecule': names_EXT,
                  'predicted': pred_ext,
                  'expected': y_EXT})
DDF['misclassified']=(DDF.predicted!=DDF.expected).astype(int)

print(f'\nEXTERNAL validation (40 unseen molecules): accuracy {acc_ext:.3f}')
print(f'misclassified: {int(DDF.misclassified.sum())} of {len(DDF)}')
print('\nmisclassified molecules:')
print(DDF[DDF.misclassified==1].to_string(index=False))

#=========================================================================
# 8. Classify the docking hits
#=========================================================================
hits=pd.read_csv(os.path.join(path, hits_file))
print(f'\nhits file: {hits.shape[0]} molecules')

#Select the descriptors BY NAME, not by position
missing=[n for n in best_names if n not in hits.columns]
if missing:
    raise KeyError(f'descriptors missing from the hits file: {missing}')

X_hits=hits[list(best_names)].values.astype('float64')

#Scale with the TRAINING min and max, not the hits' own
mn=descriptor_min[best_names].values
mx=descriptor_max[best_names].values
X_hits=(X_hits - mn)/(mx - mn)
X_hits=np.nan_to_num(X_hits, nan=0.0, posinf=0.0, neginf=0.0)
print(f'hits scaled, range {X_hits.min():.2f} to {X_hits.max():.2f} '
      f'(training range was 0 to 1)')

predicted  =Mdl.predict(X_hits)
probability=Mdl.predict_proba(X_hits)[:,1]

out=pd.DataFrame({'Molecule': [molport_code(n) for n in hits['_Name']],
                  'rmsd': hits['rmsd'],
                  'PREDICTED': predicted,
                  'prob_active': np.round(probability,3)})

print(f'\npredicted Active (1)    : {int((predicted==1).sum())}')
print(f'predicted Not Active (0): {int((predicted==0).sum())}')

#Best first, then keep one row per compound (the same molecule is docked several times)
active_ligands=out[out.PREDICTED==1].sort_values(['prob_active','rmsd'],
                                                 ascending=[False, True])
n_poses=len(active_ligands)
active_ligands=active_ligands.drop_duplicates(subset='Molecule', keep='first')
print(f'{n_poses} poses -> {len(active_ligands)} unique compounds')

out_file=os.path.join(path, 'active_ligands.xlsx')
active_ligands.to_excel(out_file, index=False)

print(f'\nwritten: {out_file}  ({len(active_ligands)} compounds)')
