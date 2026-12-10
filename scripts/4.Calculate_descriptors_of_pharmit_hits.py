# -*- coding: utf-8 -*-
"""
Created on Mon Dec  7 05:22:53 2026

@author: elma1
"""
#THE PROGRAM CALCULATES THE DESCRIPTORS OF PHARMIT HITS USING THEIR SMILES AND RDKIT TOOL

import os
import pandas as pd
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from rdkit.ML.Descriptors import MoleculeDescriptors

#=========================================================================
# Read the hits file produced by script 3b1
#=========================================================================
path='C:\\Users\\elma1\\Desktop\\ML'
file='pharmit_hits.csv'
data=pd.read_csv(os.path.join(path, file))

print(data.shape)
print(list(data.columns))


SMILES_list=data["SMILES"]

#Silence RDKit's C++ warnings
RDLogger.DisableLog('rdApp.*')

#=========================================================================
# Calculate the descriptors
#=========================================================================
descriptor_names=[]
for d in Descriptors._descList:
    descriptor_names.append(d[0])

calculator=MoleculeDescriptors.MolecularDescriptorCalculator(descriptor_names)
print(f"{len(descriptor_names)} descriptors available\n")

rows=[]
keep=[]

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

    if (i + 1) % 100 == 0:
        print(f'{i + 1} / {len(data)} molecules')

print(f'{len(rows)} of {len(data)} molecules')

descriptor_df=pd.DataFrame(rows, columns=descriptor_names)

#=========================================================================
# Clean the descriptors
#=========================================================================
#An infinity cannot be used by the ML scripts, so turn it into NaN
descriptor_df=descriptor_df.replace([np.inf, -np.inf], np.nan)

empty_descriptors=[]
for name in descriptor_df.columns:
    if descriptor_df[name].isna().all():
        empty_descriptors.append(name)
print(f'{len(empty_descriptors)} descriptors are empty for every molecule')

descriptor_df=descriptor_df.drop(columns=empty_descriptors)
descriptor_df=descriptor_df.fillna(0.0)

#=========================================================================
# Build the output table - no label column, these are unknowns
#=========================================================================
meta_columns=['SMILES','_Name','rmsd']

good_data=data.iloc[keep]
good_data=good_data.reset_index(drop=True)

final_data=pd.concat([good_data[meta_columns], descriptor_df], axis=1)

print(f'\nfinal table: {final_data.shape[0]} rows, {final_data.shape[1]} columns')
print('first 5 columns:', list(final_data.columns[:5]))

stem=os.path.splitext(file)[0]
out_path=os.path.join(path, stem + '_descriptors.csv')
final_data.to_csv(out_path, index=False)
print('\nwritten:', out_path)
