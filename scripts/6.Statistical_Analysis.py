# -*- coding: utf-8 -*-
"""
Created on Mon Dec  7 06:22:43 2026

@author: elma1
"""

#PROGRAM FOR THE STATISTICAL ANALYSIS OF THE DESCRIPTORS
#Tests whether each selected descriptor differs between Active and Not Active

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

#=========================================================================
# 1. Read the data  (same preparation as the other scripts)
#=========================================================================
path='C:\\Users\\elma1\\Desktop\\ML'
file='training_data_descriptors.csv'
data=pd.read_csv(os.path.join(path, file))
label_column='Standard Text Value'

label_plus_descriptors=data.drop(columns=data.columns[:7])
label=label_plus_descriptors[label_column]
descriptors=label_plus_descriptors.drop(columns=[label_column])

constant=descriptors.nunique() <= 1
mostly_zero=descriptors.eq(0).mean() > 0.95
to_drop=constant | mostly_zero
descriptors=descriptors.loc[:, ~to_drop]

descriptors=descriptors.apply(lambda c: (c - c.min())/(c.max() - c.min()))
descriptors=descriptors.fillna(0.0)

X=descriptors.values.astype('float64')
y=(label=='Active').astype(int).values
fNames=np.asarray(descriptors.columns)

print(f'X: {X.shape}  Active: {int((y==1).sum())}  Not Active: {int((y==0).sum())}')

#Only the descriptors script 2 selected
stem=os.path.splitext(file)[0]
selected_names=np.loadtxt(os.path.join(path, stem+'_features-importance_Names.txt'), dtype='str')
selected_names=[str(n) for n in selected_names]
print(f'descriptors to test: {len(selected_names)}')

#=========================================================================
# 2. Function to draw one boxplot
#=========================================================================
def boxplot_descriptor(active_values, notactive_values, title):
    plt.figure(figsize=(5,4))
    plt.boxplot([active_values, notactive_values], showfliers=False, whis=1)
    plt.xticks([1,2], ['Active','Not Active'])
    plt.ylabel('scaled value')
    plt.title(title, fontsize=9)
    plt.grid()
    plt.show()
    
#=========================================================================
# 3. Test every selected descriptor
#=========================================================================
rows=[]
n_significant=0

for j, name in enumerate(fNames):
    if name not in selected_names:
        continue

    active_values    =X[y==1, j]
    notactive_values =X[y==0, j]

    U, p = stats.mannwhitneyu(active_values, notactive_values)

    #Rank-biserial effect size: 0 = no separation, 1 = complete separation
    effect = abs(1 - 2*U/(len(active_values)*len(notactive_values)))

    if p<0.05:
        n_significant+=1
        boxplot_descriptor(active_values, notactive_values,
                           f'{name}  p={p:.3e}  effect={effect:.2f}')
        rows.append([name, active_values.mean(), notactive_values.mean(), p, effect])

print(f'\n{n_significant} of {len(selected_names)} descriptors show a '
      f'significant difference (p<0.05)')

#=========================================================================
# 4. Results table
#=========================================================================
res=pd.DataFrame(rows, columns=['Descriptor','mean_Active','mean_NotActive',
                                'p_value','effect_size'])
res=res.sort_values('effect_size', ascending=False).reset_index(drop=True)
res['higher_in']=np.where(res.mean_Active>res.mean_NotActive, 'Active', 'Not Active')

print(res.to_string(index=False, formatters={
    'Descriptor'    : '{:<20}'.format,
    'mean_Active'   : '{:>11.3f}'.format,
    'mean_NotActive': '{:>14.3f}'.format,
    'p_value'       : '{:>10.2e}'.format,
    'effect_size'   : '{:>11.3f}'.format,
    'higher_in'     : '{:>10}'.format}))

res.to_excel(os.path.join(path, 'statistical_analysis.xlsx'), index=False)
print('\nwritten: statistical_analysis.xlsx')
