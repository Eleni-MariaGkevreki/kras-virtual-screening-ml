# -*- coding: utf-8 -*-
"""
Created on Mon Dec  7 04:22:49 2026

@author: elma1
"""

#PROGRAM TO EXTRACT SMILES AND PROPERTIES FROM THE PHARMIT SDF FILE
import os
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog('rdApp.*')

path='C:\\Users\\elma1\\Desktop\\ML'
sdf_file='pharmit_hits.sdf'
full_path=os.path.join(path, sdf_file)

if not os.path.exists(full_path):
    raise FileNotFoundError(f'not found: {full_path}')

#The property tags to pull out of each molecule record
property_keys=['_Name','rmsd']

records=[]
bad=0

suppl=Chem.SDMolSupplier(full_path, sanitize=True, removeHs=True)

for i, mol in enumerate(suppl):
    if mol is None:
        print(f'skipping unreadable molecule at record {i}')
        bad+=1
        continue

    record={}
    record['SMILES']=Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)

    for key in property_keys:
        if mol.HasProp(key):
            record[key]=mol.GetProp(key)
        else:
            record[key]=None

    records.append(record)

    if (i+1) % 250 == 0:
        print(f'   {i+1} molecules')

print(f'\n{len(records)} molecules extracted, {bad} skipped')

df=pd.DataFrame(records)


stem=os.path.splitext(sdf_file)[0]
out_path=os.path.join(path, stem + '.csv')
df.to_csv(out_path, index=False)
print(f'\nwritten: {out_path}')
