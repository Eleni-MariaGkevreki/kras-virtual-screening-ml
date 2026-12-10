# -*- coding: utf-8 -*-
"""
Created on Sat Dec  5 21:23:02 2026

@author: elma1
"""
#Extract rdkit descriptors (features) 
#Calculate descriptors for each molecule of the training data

import os
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from rdkit.ML.Descriptors import MoleculeDescriptors
import numpy as np
#==========================================================================
#Read training data 
path='C:\\Users\\elma1\\Desktop\\ML'    #input the right path
file='training_data.csv'                #input the name of the file        
data=pd.read_csv(os.path.join(path, file))

#Visualize data, confirm everything is fine
print(data.shape)
print(list(data.columns))
print(data.head(3))

#Isolote smiles column
SMILES_list=data["Smiles"]

#Used for Silencing C++ warnings
RDLogger.DisableLog('rdApp.*')

#Make a list that keeps all the descriptor names from the rdkit library
descriptor_names=[]
for d in Descriptors._descList:
    descriptor_names.append(d[0])

#Make an object that has all the availiable descriptor functions
calculator=MoleculeDescriptors.MolecularDescriptorCalculator(descriptor_names)
print(f"{len(descriptor_names)} descriptors available\n")

#Calculate the descriptors for every molecule
rows = [] #one row per molecule, every column a different descriptor
keep = [] #position of the data  (1,2,3) in the cvs file of the molecules without problematic smile

for i, smile in enumerate(SMILES_list):
    if isinstance(smile, str):
        mol=Chem.MolFromSmiles(smile)
    else:
        mol=None
    
    if mol is None:
        print(f'bad SMILES at row {i}: {smile!r}')
        continue
    
    rows.append(calculator.CalcDescriptors(mol))
    keep.append(i)
    
#Counter    
    if (i + 1) % 100 == 0:
        print(f'{i + 1} / {len(data)} molecules')

print(f'{len(rows)} of {len(data)} molecules')


#Turn the collected rows into a table, one column per descriptor
descriptor_df = pd.DataFrame(rows, columns=descriptor_names)
print(f"\nFinal data dimensions: {descriptor_df.shape[0]} rows (molecules) and {descriptor_df.shape[1]} columns (descriptors)")


#=========================================================================
# Build the final table
#=========================================================================

label_column = 'Standard Text Value'

#read_data() in the next scripts drops the first 7 and
#expects the label right after them. MolWt is left out because RDKit
#calculates it again as a descriptor.
meta_columns = ['Molecule ChEMBL ID', 'Smiles', 'Standard Type',
                'Standard Relation', 'Standard Value', 'Standard Units',
                'N Measurements']


#Keep only the rows of the molecules that parsed, and renumber them from 0 so they line up with descriptor_df
good_data=data.iloc[keep]
good_data=good_data.reset_index(drop=True) 

meta_df=good_data[meta_columns]
label_df=good_data[[label_column]]


final_data=pd.concat([meta_df, label_df, descriptor_df], axis=1)

n_rows = final_data.shape[0]
n_cols = final_data.shape[1]
print(f'\nfinal table: {n_rows} rows, {n_cols} columns')
print('column 7 is:', final_data.columns[7])
print(final_data[label_column].value_counts().to_string())


#Save
stem=os.path.splitext(file)[0]
out_path=os.path.join(path, stem + '_descriptors.csv')
final_data.to_csv(out_path, index=False)
print('\nwritten:', out_path)
