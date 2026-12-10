# Integrated Approach for the Identification of KRAS Inhibitors utilizing Machine Learning

A two-stage pipeline for identifying candidate inhibitors of the KRAS Switch II allosteric pocket. A pharmacophore-based virtual screen finds best hits from a compound library, and a machine learning classifier trained on experimental ChEMBL bioactivity data then acts as a second filter on those hits. The advantage of this pipeline is that pharmacophore screening ranks compounds based on features against a single, static crystal pose, while the classifier uses information from in vitro experiments. Combining the two gives a ranking that neither method produces alone.

**Full report:** [KRAS\_report.pdf](KRAS_report.pdf) - *Integrated Approach for the Identification of KRAS Inhibitors, Utilizing Machine Learning*, the complete report of this study in IEEE format, with background, methods, results and references.



## Background

KRAS is a GTPase cycling between a GTP-bound active state and a GDP-bound inactive state. The transition to the inactive state requires GTPase Activating Proteins (GAPs) to interact with KRAS, accelerating GTP hydrolysis. Mutations prevent this interaction, locking KRAS in the active state.

KRAS mutations occur in over 20% of all cancers, including roughly 95% of pancreatic, 55% of thyroid, and 35% of lung and colorectal cases. The protein was characterized as undruggable: GTP binds KRAS with high affinity, so targeting the orthosteric site is not a viable option. The identification of an allosteric pocket in 2012 led to a reexamination of the possibility of finding inhibitors against KRAS.

This study targets that Switch II pocket. A ligand bound there will alter the mutant KRAS conformation, preventing the subsequent pathway activation.



## Methods



### 1\. Virtual Screening

|||
|-|-|
|Structure|4EPY (PDB)|
|Reference ligand|0QY, co-crystallized in the Switch II pocket|
|Search engine|Pharmit|
|Library|MolPort|

Five pharmacophore features were defined:

|Feature|Coordinates (x, y, z)|
|-|-|
|Hydrogen donor|23.7, -10.4, 14.2|
|Hydrogen donor|24.4, -6.8, 14.8|
|Hydrogen acceptor|23.3, -1.3, 7.1|
|Hydrophobic|22.8, 0.9, 9.0|
|Aromatic|25.1, -4.2, 13.5|

Additional filters: molecular weight ≤ 550, rotatable bonds ≤ 8.

The screen returned 1681 poses covering 1402 unique compounds, ranked by ascending RMSD to the pharmacophore (0.413-0.976), which became the test set for the classifier. The same compound can appear more than once when several poses satisfy the query, the pipeline keeps the best-scoring pose per compound at the final step.



### 2\. Machine Learning Model

ChEMBL dataset CHEMBL3736 (`data/training\\\_data.csv`):

* Compounds: 1435 (1434 unique structures)
* Activity threshold: IC50/Ki < 1000 nM = Active
* Classes: 45% Active / 55% Not Active (646 / 789)

**Descriptors:** 217 RDKit descriptors computed from SMILES. Descriptors that were constant or zero in more than 95% of compounds were removed, leaving 157. Selection was then based on six classifiers, each fitted over 10 epochs (60 runs total), with their top 20 descriptors recorded, the descriptors appearing more often than the epoch count were retained, giving 40.

**Training and evaluation:** 40 compounds were held out as an external validation set before any training. The remaining data were split 70/30 and SMOTE was applied to the training partition only, after the split, so the test set keeps its real class balance. Six classifiers were compared, evaluated internally by repeated 10-fold cross-validation and finally on the held-out set.



### Observations

**1. Accuracy rises with descriptor count, then plateaus.** Cross-validated accuracy climbs from about 0.62 with a single descriptor to roughly 0.78 at 13–15 descriptors, beyond which additional descriptors add nothing. The consensus step selects 40 candidates; the final model uses the top 14.

**2. The Pharmit ranking and the ML ranking disagree.** Several compounds Pharmit ranked highly were classified as non-active, and compounds far down the Pharmit list were classified as active. This is expected: Pharmit scores geometric fit to a small feature set against a rigid crystal structure, while the classifier scores resemblance to compounds with measured activity.



## Limitations

* CHEMBL3736 pools measurements made against different KRAS mutant forms and under heterogeneous assay conditions, with a single threshold applied across all of them.
* Descriptor selection is performed once on the full dataset, before the train/test splits, so the test sets are not entirely naive to the feature choice.
* The classifier uses 2D descriptors only, it evaluates the compound, not the docked pose.



## About the scripts

Run order: `0 → 1 → 3 → 4 → 5`. Script 2 is optional and saves nothing, script 6 is independent and can run any time after script 1.

|Script|Function|Produces|
|-|-|-|
|0|Reads the ChEMBL CSV and computes 217 RDKit descriptors from each SMILES string|`training\\\_data\\\_descriptors.csv`|
|1|Selects which descriptors matter, using six classifiers and keeping those appearing most often among each model's top 20|the two `\\\_features-importance\\\_\\\*.txt` files|
|2|Compares the six classifiers by repeated 10-fold cross-validation, then evaluates on a held-out set with ROC-AUC|ROC curves and a results table|
|3|Converts the Pharmit SDF into SMILES, keeping the RMSD tag|`pharmit\\\_hits.csv`|
|4|Applies the same descriptor calculation to the hits so they occupy the identical feature space|`pharmit\\\_hits\\\_descriptors.csv`|
|5|Builds the final model: trains, validates externally and classifies the Pharmit hits|`\\\_best\\\_model.sav`, `\\\_scaling.csv`, `active\\\_ligands.xlsx`|
|6|Mann-Whitney U test per descriptor, to determine whether actives and non-actives genuinely differ|`statistical\\\_analysis.xlsx`|

Scripts 2 and 5 prompt for a classifier (0–5) and a maximum descriptor count.



### Before running

```
pip install -r requirements.txt
```

On Anaconda, RDKit installs more reliably from conda-forge:

```
conda install -c conda-forge rdkit
pip install -r requirements.txt
```

Each script begins with a hardcoded path that must be changed to the folder holding the data files:

```python
path='C:\\\\\\\\Users\\\\\\\\elma1\\\\\\\\Desktop\\\\\\\\ML'
```



### Label encoding

|Label in CSV|Numeric class|In prediction output|
|-|-|-|
|Active|1|`PREDICTED = 1` means active|
|Not Active|0|`PREDICTED = 0` means not active|



## Repository structure

```
├── README.md                 # this file
├── KRAS\\\_report.pdf           # full report of the study (IEEE format)
├── requirements.txt          # Python packages needed to run the pipeline
├── scripts/
│   ├── 0.Calculate\\\_descriptors\\\_from\\\_training\\\_data.py
│   ├── 1.Keep\\\_features\\\_with\\\_importance.py
│   ├── 2.Test\\\_the\\\_available\\\_classifiers\\\_and\\\_choose\\\_the\\\_best.py
│   ├── 3.Extract\\\_SMILES\\\_from\\\_pharmit\\\_hits.py
│   ├── 4.Calculate\\\_descriptors\\\_of\\\_pharmit\\\_hits.py
│   ├── 5.Machine\\\_learning\\\_model.py
│   └── 6.Statistical\\\_Analysis.py
└── data/
    ├── training\\\_data.csv     # CHEMBL3736, 1435 labelled compounds (170 KB)
    └── pharmit\\\_hits.sdf      # 1681 Pharmit poses, 1402 compounds (3.6 MB)
```



## Data sources

* Bioactivity data: [ChEMBL](https://www.ebi.ac.uk/chembl/) (CHEMBL3736)
* Structure: [PDB 4EPY](https://www.rcsb.org/structure/4EPY)
* Screening: [Pharmit](https://pharmit.csb.pitt.edu/), MolPort library



## Tools

RDKit · scikit-learn · XGBoost · imbalanced-learn (SMOTE) · SciPy · pandas · NumPy · matplotlib · openpyxl · Pharmit



## Author and attribution

**Eleni Maria Gkevreki** - Biomedical Engineering (Bachelor \& Integrated Master's), University of West Attica
[LinkedIn](https://www.linkedin.com/in/eleni-gkevreki)

Carried out November 2025 - February 2026 for the Computational Drug Discovery course.

The training dataset was provided as course material by the department. My contribution was the scientific design and execution of the study: selection of the target and structure (KRAS Switch II pocket, PDB 4EPY), construction of the pharmacophore model from the 0QY reference ligand, definition of the screening parameters, analysis of the divergence between virtual screening and ML rankings, and the written report included here as `KRAS\\\_report.pdf`.



## License

Released under the MIT License. See [LICENSE](LICENSE).

