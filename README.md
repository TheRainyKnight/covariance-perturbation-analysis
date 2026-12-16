# ASL and [11C]Ro15-4513 PET covariance analysis

Code for: *Corticolimbic network perturbations in clinical high-risk and first-episode psychosis: an arterial spin labeling and [11C]Ro15-4513 positron emission tomography study* (Knight et al., Schizophrenia Bulletin).

A single Python script runs every analysis in the paper from one spreadsheet. It writes all tables, figures and intermediate CSVs to an output folder, together with a log of the run.

## Contents

```
scripts/asl_pet_covariance_analysis.py   analysis script
data/final_sheet_v5.xlsx                 participant-level data (one row per participant)
```

## Requirements

Python 3.13 with numpy, pandas, scipy, statsmodels, matplotlib, seaborn, pingouin and openpyxl. The versions used for the paper are:

```
pip install numpy==2.2.0 pandas==2.3.1 scipy==1.16.1 statsmodels==0.14.5 matplotlib==3.10.3 seaborn==0.13.2 pingouin==0.5.5 openpyxl
```

## Running

From the `scripts` folder:

```
python asl_pet_covariance_analysis.py
```

By default the script reads `../data/final_sheet_v5.xlsx` and writes to `../output/`. Other locations can be given with `--data` and `--out`. A full run (10,000 permutations) takes about 10 minutes on a laptop. For a quick check, use `--n-perm 200`.

Random seeds are fixed, so a run reproduces the reported values exactly.

## Output

- `output/publication/`: every table and figure in the paper and supplement, named as in the manuscript (for example `Figure_2_rCBF_covariance_perturbation.png`, `Supplementary_Table_9_global_VT.xlsx`), and `manifest.csv` listing them.
- `output/`: the CSV files behind each table and figure.
- `output/logs/`: the log of each run, including software versions.

## Data

Each row is one participant. The main columns are:

| Column | Content |
|---|---|
| `subjects`, `group`, `age`, `sex` | ID; group (0 = HC, 1 = CHR-P, 2 = FEP); age (years); sex (1 = female) |
| `<roi>_asl`, `global_cbf` | regional and global CBF (ml/100 g/min) |
| `<roi>_pet`, `<roi>_pet_sd` | regional [11C]Ro15-4513 V_T and its standard error |
| `<roi>_gmvol` | ROI volume (mm³) |
| `*_lukow` | V_T in CIC v2.0 atlas regions (used for the global V_T, control-region and CIC-atlas analyses) |
| `Medication` | current psychotropic medication (free text; antipsychotic, antidepressant and benzodiazepine classes are derived from it) |
| `cpz_equivalent` | antipsychotic dose in chlorpromazine equivalents (mg/day; Gardner et al., 2010); 0 if no antipsychotic |
| `<substance>_current`, `cannabis_ever`, `other_drugs_ever` | substance use (1 = yes, 0 = no) |
| clinical and demographic columns | CAARMS, PANSS, HAM-A (`Anxiety`), HAM-D (`Depression`), SOFAS, IQ, ethnicity |

ROIs: amygdala, anterior cingulate, associative striatum, globus pallidus, hippocampus, midbrain, nucleus accumbens and orbitofrontal cortex. Participants without usable data for a modality have empty cells for it and are excluded from that modality's analyses.

## License

Code: MIT License (see `LICENSE`).
Data (`data/final_sheet_v5.xlsx`): Creative Commons Attribution 4.0 International (CC BY 4.0), https://creativecommons.org/licenses/by/4.0/. 
