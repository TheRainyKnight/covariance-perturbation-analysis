#!/usr/bin/env python3
"""
asl_pet_covariance_analysis.py

Analysis code for: Corticolimbic network perturbations in clinical high-risk
and first-episode psychosis: an arterial spin labeling and [11C]Ro15-4513
positron emission tomography study.

Runs every analysis from a single spreadsheet and writes all tables, figures
and CSVs reported in the paper and supplement to an output folder, together
with a log of the run.

Usage
    python asl_pet_covariance_analysis.py                       # defaults: ../data/final_sheet_v5.xlsx, ../output
    python asl_pet_covariance_analysis.py --data SHEET.xlsx --out OUTPUT_DIR
    python asl_pet_covariance_analysis.py --n-perm 200          # quick test run

Sections (for --only / --skip):
    config covariance medication modality coupling regional clinical_scores
    substance refcheck demotests demotable influence publish
"""
import argparse, sys, time, os
_p = argparse.ArgumentParser(description="ASL / [11C]Ro15-4513 PET covariance analysis")
_p.add_argument("--data", help="final_sheet.xlsx")
_p.add_argument("--out", help="output directory")
_p.add_argument("--n-perm", type=int, default=10000, help="permutations / bootstraps (default 10000)")
_p.add_argument("--skip", nargs="*", default=[], help="sections to skip")
_p.add_argument("--only", nargs="*", default=None, help="run only these sections")
_ARGS = _p.parse_args()

import matplotlib
matplotlib.use("Agg")                 # headless: figures are saved, never shown
import matplotlib.pyplot as plt
plt.show = lambda *a, **k: plt.close("all")   # headless: free each figure after it is saved

_SECTION_KEYS = ["config", "covariance", "medication", "modality", "coupling", "regional",
                 "clinical_scores", "substance", "refcheck", "demotests", "demotable", "influence", "publish"]
_bad = [s for s in (_ARGS.skip or []) + (_ARGS.only or []) if s not in _SECTION_KEYS]
if _bad:
    raise SystemExit(f"unknown section(s) {_bad}; valid: {' '.join(_SECTION_KEYS)}")

def _need(path, section):
    """Stop with a clear message if an output of an earlier section is missing."""
    if not os.path.isfile(path):
        raise SystemExit(f"[{section}] needs {os.path.basename(path)} - run the section that "
                         f"creates it first (normally 'covariance').")

def _run_section(key):
    if _ARGS.only is not None and key not in _ARGS.only:
        return False
    return key not in _ARGS.skip


# ============================================================================
# SECTION: CONFIG  [config]
# ============================================================================
import os, sys, platform, importlib
import numpy as np
import pandas as pd

# ---------------------------------------------------------------- paths
# Defaults are relative to this script (../data, ../output); --data/--out or the
# ASL_PET_DATA / ASL_PET_OUT environment variables override them.
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT    = os.path.abspath(os.path.join(_SCRIPT_DIR, os.pardir))
_DEFAULT_SHEET = os.path.join(_PROJECT, "data", "final_sheet_v5.xlsx")
DATA_PATH  = os.path.abspath(os.path.expanduser(
    _ARGS.data or os.environ.get("ASL_PET_DATA", _DEFAULT_SHEET)))
OUTPUT_DIR = os.path.abspath(os.path.expanduser(
    _ARGS.out or os.environ.get("ASL_PET_OUT",
                                os.path.join(_PROJECT, "output")))) + "/"
if not os.path.isfile(DATA_PATH):
    sys.exit(f"Data sheet not found: {DATA_PATH}\n"
             f"Pass --data /full/path/to/final_sheet_v5.xlsx.")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------------------------------------------------------------- run log
# Everything printed from here on (stdout and stderr, including warnings and
# tracebacks) is also written to OUTPUT_DIR/logs/run_<timestamp>.log, and the
# same text is copied to OUTPUT_DIR/run_latest.log at exit. The command line,
# data path and start time are recorded first.
import datetime as _dt, atexit as _atexit, shutil as _shutil
class _Tee:
    def __init__(self, stream, fh): self.stream, self.fh = stream, fh
    def write(self, s): self.stream.write(s); self.fh.write(s); self.fh.flush()
    def flush(self): self.stream.flush(); self.fh.flush()
    def __getattr__(self, name): return getattr(self.stream, name)
if not isinstance(sys.stdout, _Tee):
    _log_dir = os.path.join(OUTPUT_DIR, "logs"); os.makedirs(_log_dir, exist_ok=True)
    RUN_LOG_PATH = os.path.join(_log_dir, "run_" + _dt.datetime.now().strftime("%Y%m%d_%H%M%S") + ".log")
    _log_fh = open(RUN_LOG_PATH, "w", encoding="utf-8")
    sys.stdout = _Tee(sys.stdout, _log_fh); sys.stderr = _Tee(sys.stderr, _log_fh)
    def _close_log():
        try:
            print(f"\n[log] full output saved to {RUN_LOG_PATH}")
            _log_fh.flush(); _shutil.copyfile(RUN_LOG_PATH, os.path.join(OUTPUT_DIR, "run_latest.log"))
        except Exception: pass
    _atexit.register(_close_log)
    print(f"[log] {RUN_LOG_PATH}")
    print(f"[log] started {_dt.datetime.now():%Y-%m-%d %H:%M:%S}  command: {' '.join(sys.argv)}")

# Data check: sex counts per group in the ASL sample (participants with rCBF in all
# eight ROIs), coded as in the sheet (1 = female). Sex is a covariate in every
# analysis, so the run stops if the sheet disagrees.
EXPECTED_SEX = {0: {"female": 15, "male": 8},    # HC   (n = 23, ASL sample)
                1: {"female": 15, "male": 9},    # CHR  (n = 24)
                2: {"female": 3,  "male": 7}}    # FEP  (n = 10)
SEX_FEMALE_CODE = 1
CHECK_SEX_CODING = True

ASL_ROI_COLS = ["amygdala_asl", "anterior_cingulate_asl", "associative_striatum_asl", "globus_pallidus_asl",
                "hippocampus_asl", "midbrain_asl", "nucleus_accumbens_asl", "orbitofrontal_asl"]

def asl_sample(df):
    """Rows with rCBF in all eight ROIs: the analysed ASL sample (Table 1)."""
    cols = [c for c in ASL_ROI_COLS if c in df.columns]
    return df[df[cols].notna().all(axis=1)].copy() if cols else df.copy()

def load_data():
    """Load the data sheet. The index (row order) is the subject_id used in the
    exported CSVs. Derives %SE of V_T, resolves the imputed-value participants and
    checks the sex coding."""
    df = pd.read_excel(DATA_PATH)
    df = df.loc[:, ~df.columns.duplicated()]                      # drop duplicated columns, if any
    # %SE of V_T from the per-fit SD columns (<roi>_pet_sd; case-insensitive), if present
    lower = {c.lower(): c for c in df.columns}
    for roi in ["amygdala", "anterior_cingulate", "associative_striatum", "globus_pallidus",
                "hippocampus", "midbrain", "nucleus_accumbens", "orbitofrontal", "putamen"]:
        vt, sdc, pct = f"{roi}_pet", lower.get(f"{roi}_pet_sd"), f"{roi}{PET_PCT_SE_COLS_SUFFIX}"
        if vt in df.columns and sdc is not None and pct not in df.columns:
            df[pct] = 100.0 * df[sdc].astype(float) / df[vt].astype(float)
    # resolve imputed-subject IDs to row indices once, so every section can use the index list
    global EXCLUDE_IMPUTED_SUBJECT_IDS
    if EXCLUDE_IMPUTED_SUBJECTS and SUBJECT_ID_COL in df.columns:
        ids = df.index[df[SUBJECT_ID_COL].astype(str).isin(EXCLUDE_IMPUTED_SUBJECTS)].tolist()
        missing = set(EXCLUDE_IMPUTED_SUBJECTS) - set(df.loc[ids, SUBJECT_ID_COL].astype(str))
        if missing:
            print(f"[warn] imputed subjects not found in sheet: {sorted(missing)}")
        EXCLUDE_IMPUTED_SUBJECT_IDS = sorted(set(EXCLUDE_IMPUTED_SUBJECT_IDS) | set(ids))
    if CHECK_SEX_CODING and {"group", "sex"} <= set(df.columns):
        bad = []
        _asl = asl_sample(df)
        if _asl["sex"].isna().any():
            raise ValueError(f"sex missing for {int(_asl['sex'].isna().sum())} participant(s) in the ASL sample")
        for g, exp in EXPECTED_SEX.items():
            s = _asl.loc[_asl["group"] == g, "sex"]
            f, m = int((s == SEX_FEMALE_CODE).sum()), int((s != SEX_FEMALE_CODE).sum())
            if (f, m) != (exp["female"], exp["male"]):
                bad.append(f"group {g}: sheet {f}F/{m}M, expected {exp['female']}F/{exp['male']}M")
        if bad:
            raise ValueError("Sex coding in the ASL sample does not match EXPECTED_SEX - fix the "
                             "sheet before running any analysis:\n  " + "\n  ".join(bad))
    df = add_medication_classes(df)
    if ETHNICITY_COL in df.columns:
        _blank = df[ETHNICITY_COL].isna() | df[ETHNICITY_COL].astype(str).str.strip().isin(["", "nan"])
        if _blank.any():
            print(f"[warn] {int(_blank.sum())} participant(s) with blank '{ETHNICITY_COL}' "
                  f"(counted as non-Asian in the ethnicity analyses)")
    return df

# ---------------------------------------------------------------- randomness
N_PERMUTATIONS = _ARGS.n_perm
N_BOOT         = _ARGS.n_perm
RANDOM_SEED    = 43     # covariance perturbation and coupling permutation tests
RNG_SEED       = 42     # cross-modal bootstrap / permutation tests

# ---------------------------------------------------------------- data-specific settings
# Participants whose regional V_T was imputed from the CHR group mean in the sheet
# (sub-110 midbrain, sub-169 nucleus accumbens); excluded in a sensitivity analysis.
EXCLUDE_IMPUTED_SUBJECTS    = ["sub-110", "sub-169"]
EXCLUDE_IMPUTED_SUBJECT_IDS = []          # filled with the matching row indices by load_data()
SUBJECT_ID_COL = "subjects"

RUN_PET_GLOBAL_NORMALISATION = True
GLOBAL_PET_COL   = "Brain_lukow"          # whole-brain V_T (CIC v2.0 atlas, same scans)

INCLUDE_NAC_IN_COUPLING = True
CONTROL_PET_COLS = ["Cerebellum_lukow", "Brain_lukow"]   # control regions outside the circuit (CIC atlas)
# CIC-atlas analogues of the eight MAGeT ROIs (Supplementary Table 15): brain stem for
# midbrain, frontal lobe for orbitofrontal, putamen for associative striatum.
LUKOW_ANALOGUE_COLS = ["Amygdala_lukow", "Anterior_Cingulate_lukow", "Putamen_lukow", "Globus_Pallidus_lukow",
                       "Hippocampus_lukow", "Brain_Stem_lukow", "Accumbens_lukow", "Frontal_Lobe_lukow"]
ALTERNATIVE_SEED_ASL_COLS = ["orbitofrontal_asl", "associative_striatum_asl"]

ETHNICITY_COL = "Ethnicity"
ASIAN_LABEL   = "Asian"
IQ_COL        = "Total IQ"


SUBSTANCE_COLS = {                        # 0/1 flags (1 = use)
    "cannabis_current": "Current cannabis use (n)",
    "cannabis_ever":    "Lifetime cannabis use (n)",
    "tobacco_current":  "Current tobacco use (n)",
    "alcohol_current":  "Current alcohol use (n)",
    "caffeine_current": "Current caffeine use (n)",
    "other_drugs_ever": "Lifetime other drug use (n)",
}
SUBSTANCE_COVARIATES = ["cannabis_current", "tobacco_current", "alcohol_current", "caffeine_current"]

# medication classes are derived from the free-text "Medication" column
# (drug names; minor misspellings tolerated) when the sheet has no 0/1 columns
# "antipsychotic" / "antidepressant" / "benzodiazepine". Every entry and its
# classification is printed in the demotable section for checking.
import re as _re_med, difflib as _difflib
MED_CLASS_NAMES = {
    "antidepressant": ["citalopram", "escitalopram", "sertraline", "fluoxetine", "paroxetine", "fluvoxamine",
                       "mirtazapine", "venlafaxine", "desvenlafaxine", "duloxetine", "vortioxetine", "bupropion",
                       "trazodone", "amitriptyline", "nortriptyline", "clomipramine", "imipramine", "agomelatine",
                       "reboxetine", "phenelzine", "moclobemide"],
    "antipsychotic":  ["aripiprazole", "risperidone", "olanzapine", "quetiapine", "paliperidone", "haloperidol",
                       "clozapine", "amisulpride", "lurasidone", "ziprasidone", "chlorpromazine", "zuclopenthixol",
                       "flupentixol", "sulpiride", "cariprazine", "brexpiprazole", "asenapine", "trifluoperazine",
                       "perphenazine"],
    "benzodiazepine": ["diazepam", "lorazepam", "clonazepam", "alprazolam", "temazepam", "chlordiazepoxide",
                       "oxazepam", "nitrazepam", "midazolam", "clobazam"],
    "other":          ["zopiclone", "zolpidem", "promethazine", "pregabalin", "gabapentin", "lithium",
                       "lamotrigine", "valproate", "propranolol", "melatonin", "hydroxyzine"],
}
_NAME2CLASS = {n: c for c, ns in MED_CLASS_NAMES.items() for n in ns}
NEGATIVE_MED = ("no", "none", "n", "0", "no medication", "nil")

def classify_medication(value):
    """Return (classes, matched names, unrecognised tokens) for one 'Medication' entry.
    Drug names are matched to MED_CLASS_NAMES allowing for minor misspellings."""
    if value is None or (isinstance(value, float) and value != value):
        return None, [], []
    s = str(value).strip().lower()
    if s in ("", "nan", "na") :
        return None, [], []
    if s in NEGATIVE_MED:
        return set(), [], []
    classes, names, unknown = set(), [], []
    for tok in _re_med.split(r"[,;/+&]|\band\b", _re_med.sub(r"\(.*?\)", " ", s)):
        tok = _re_med.sub(r"[^a-z ]", " ", tok).strip()
        if not tok:
            continue
        for word in tok.split():
            m = _difflib.get_close_matches(word, _NAME2CLASS, n=1, cutoff=0.8)
            if m:
                names.append(m[0]); classes.add(_NAME2CLASS[m[0]])
                break
        else:
            unknown.append(tok)
    return classes, names, unknown

def add_medication_classes(df):
    """Add 0/1 columns antipsychotic / antidepressant / benzodiazepine from 'Medication'
    if they are not already in the sheet (blank Medication -> NaN)."""
    if "Medication" not in df.columns:
        return df
    res = df["Medication"].apply(classify_medication)
    for cls in ("antipsychotic", "antidepressant", "benzodiazepine"):
        if cls not in df.columns:
            df[cls] = [np.nan if r[0] is None else float(cls in r[0]) for r in res]
    return df
PET_PCT_SE_COLS_SUFFIX = "_pet_pctse"     # %SE of V_T, derived from <roi>_pet_sd
PET_PCT_SE_THRESHOLD   = 10.0

# ---------------------------------------------------------------- figure export
# Figures that appear in the paper are written directly under their manuscript
# name (PUBLICATION_FIGURES maps the pipeline's internal file name to it) into
# OUTPUT_DIR/publication/, as .svg and 300-dpi .png. Figures not in the map keep
# their internal name in OUTPUT_DIR. Implemented once here by patching
# Figure.savefig, so no analysis section has to know about the numbering; change
# the numbering in this dictionary only.
PUBLICATION_FIGURES = {
    "figure_covariance_CBF.svg":                       "Figure_2_rCBF_covariance_perturbation",
    "figure_covariance_PET.svg":                       "Figure_3_a5GABAAR_covariance_perturbation",
    "figure_coupling_primary.svg":                     "Figure_4_hippocampal_rCBF_a5_coupling",
    "figure_group_differences_raw_rois.svg":           "Supplementary_Figure_8_regional_group_differences",
    "figure_covariance_CBF_sensitivity_no_nacc.svg":   "Supplementary_Figure_2_rCBF_covariance_noNAc",
    "figure_covariance_PET_sensitivity_no_nacc.svg":   "Supplementary_Figure_4_a5GABAAR_covariance_noNAc",
    "figure_medication_sensitivity_combined.svg":      "Supplementary_Figure_3_medication_sensitivity",
    "figure_crossmodal_composite.svg":                 "Supplementary_Figure_5_crossmodal_correspondence",
    "figure_perturbation_scores_clinical_measures.svg":"Supplementary_Figure_7_clinical_correlations",
    "figure_hc_reference_matrices.svg":                "Supplementary_Figure_1_HC_reference_matrices",
    "figure_coupling_control_analyses.svg":            "Supplementary_Figure_6_coupling_control_analyses",
    "figure_regional_rcbf_a5_scatter.svg":             "Supplementary_Figure_9_regional_rCBF_a5_scatter",
}
PUBLICATION_DIR = os.path.join(OUTPUT_DIR, "publication"); os.makedirs(PUBLICATION_DIR, exist_ok=True)
# Display label for the clinical high-risk group. Internal names stay "CHR"; every figure
# text element (titles, axis and tick labels, legends, annotations) and every publication
# table is relabelled "CHR-P" on export.
import re as _re
_CHR_FIG = _re.compile(r"\bCHR\b(?!-P)")
_CHR_TAB = _re.compile(r"(?<![A-Za-z])CHR(?!-P)(?![A-Za-z])")
def _chrp(s, pat=_CHR_TAB):
    return pat.sub("CHR-P", s) if isinstance(s, str) else s
def _relabel_figure(fig):
    import matplotlib.text as _mtext, matplotlib.ticker as _mtick
    for ax in fig.get_axes():
        for axis in (ax.xaxis, ax.yaxis):
            for fmt in (axis.get_major_formatter(), axis.get_minor_formatter()):
                if isinstance(fmt, _mtick.FixedFormatter):
                    fmt.seq = [_chrp(t, _CHR_FIG) for t in fmt.seq]
    for t in fig.findobj(_mtext.Text):
        old = t.get_text(); new = _chrp(old, _CHR_FIG)
        if new != old: t.set_text(new)
PNG_DPI = 300
import matplotlib.figure as _mfig
if not getattr(_mfig.Figure, "_pub_name_patched", False):
    _orig_savefig = _mfig.Figure.savefig
    def _savefig_pub(self, fname, *args, **kwargs):
        try:
            _relabel_figure(self)
        except Exception as _e:
            print(f"[warn] CHR-P relabelling skipped for {fname}: {_e}")
        if isinstance(fname, str) and fname.lower().endswith(".svg"):
            base = os.path.basename(fname)
            if base in PUBLICATION_FIGURES:
                fname = os.path.join(PUBLICATION_DIR, PUBLICATION_FIGURES[base] + ".svg")
            out = _orig_savefig(self, fname, *args, **kwargs)
            kw = dict(kwargs); kw["dpi"] = PNG_DPI
            _orig_savefig(self, fname[:-4] + ".png", *args, **kw)
            return out
        return _orig_savefig(self, fname, *args, **kwargs)
    _mfig.Figure.savefig = _savefig_pub
    _mfig.Figure._pub_name_patched = True

def pubname(internal_basename):
    """Publication file name for an internal figure name (for print statements)."""
    return PUBLICATION_FIGURES.get(internal_basename, internal_basename)

print("Python", sys.version.split()[0], "|", platform.platform())
for m in ["numpy", "pandas", "scipy", "statsmodels", "matplotlib", "seaborn", "pingouin"]:
    try:
        print(f"  {m:12s} {importlib.import_module(m).__version__}")
    except Exception as e:
        print(f"  {m:12s} not importable ({e})")
_df0 = load_data()
_pct = [c for c in _df0.columns if c.endswith(PET_PCT_SE_COLS_SUFFIX)]
if _pct:
    print("%SE of V_T (median | n > 10% | n > 20%):")
    for c in _pct:
        v = _df0[c]; print(f"  {c:38s} {v.median():6.1f}% | {int((v > PET_PCT_SE_THRESHOLD).sum()):3d} | {int((v > 20).sum()):3d}")
print("DATA_PATH :", DATA_PATH)
print("OUTPUT_DIR:", OUTPUT_DIR)

# ============================================================================
# SECTION: COVARIANCE PERTURBATION (primary + sensitivity)  [covariance]
# ============================================================================
if _run_section("covariance"):
    print("\n" + "#"*76 + f"\n# COVARIANCE PERTURBATION (primary + sensitivity)\n" + "#"*76)
    _t0 = time.time()
    """
    Individual-level covariance connectome analysis (PET + CBF/ASL data)

    Individual covariance perturbation: the HC reference partial-correlation matrix
    (adjusted for age and sex, plus global CBF for rCBF) is recomputed with each
    clinical participant added (each HC left out in turn), and the change is
    expressed as a z-score per edge. Mean |Z| and mean signed Z are computed
    network-wide and for hippocampal edges, and groups are compared with one-tailed
    permutation tests (p = (b + 1)/(B + 1)), FDR-corrected across the four metrics.

    Analysis structure:
      PRIMARY:
        PET — 8 ROIs (no putamen), covariates: age, sex
        CBF — 8 ROIs (no putamen), covariates: age, sex, global_cbf

      SENSITIVITY (no nucleus accumbens):
        PET — 7 ROIs, covariates: age, sex
        CBF — 7 ROIs, covariates: age, sex, global_cbf

    ROI order PRIMARY (8-ROI):         ROI order SENSITIVITY (7-ROI, no NAcc):
      0  amygdala                        0  amygdala
      1  anterior_cingulate              1  anterior_cingulate
      2  associative_striatum            2  associative_striatum
      3  globus_pallidus                 3  globus_pallidus
      4  hippocampus  <- hippo_idx=4     4  hippocampus  <- hippo_idx=4
      5  midbrain                        5  midbrain
      6  nucleus_accumbens               6  orbitofrontal
      7  orbitofrontal
    """

    import numpy as np
    import pandas as pd
    import seaborn as sns
    import matplotlib.pyplot as plt
    from scipy.spatial.distance import squareform
    import os

    # N_PERMUTATIONS / RANDOM_SEED are defined in CONFIG
    USE_PROPER_Z   = True
    from statsmodels.stats.multitest import multipletests
    from scipy import stats

    sns.set_theme(style="white", context="talk")
    plt.rcParams['svg.fonttype'] = 'none'

    COL_HC  = "#85C1E9"
    COL_CHR = "#F7DC6F"
    COL_FEP = "#EC7063"

    # ================================================================
    # CORE FUNCTIONS
    # ================================================================
    def partial_corr_matrix(X, Z):
        n, p = X.shape
        Z_int = np.column_stack([np.ones(n), Z])
        residuals = np.zeros_like(X)
        for j in range(p):
            beta = np.linalg.lstsq(Z_int, X[:, j], rcond=None)[0]
            residuals[:, j] = X[:, j] - Z_int @ beta
        R = np.corrcoef(residuals, rowvar=False)
        return (R + R.T) / 2

    def safe_squareform(mat):
        m = (mat + mat.T) / 2
        np.fill_diagonal(m, 0)
        return squareform(m)

    def z_factor(n):
        return np.sqrt(n - 1) if USE_PROPER_Z else n - 1

    def to_3d(IC, nROIs):
        n_subj = IC.shape[0]
        arr = np.zeros((nROIs, nROIs, n_subj))
        for i in range(n_subj):
            m = squareform(IC[i])
            np.fill_diagonal(m, 0)
            arr[:, :, i] = m
        return arr

    def build_loo(X, age, sex, ref_conn, nROIs, extra_covs=None):
        n = X.shape[0]
        IC = np.zeros((n, len(safe_squareform(ref_conn))))
        denom = safe_squareform(1 - ref_conn ** 2)
        zf = z_factor(n)
        for i in range(n):
            idx = np.delete(np.arange(n), i)
            cov_parts = [age[idx], sex[idx]]
            if extra_covs is not None:
                cov_parts.append(extra_covs[idx])
            Z = np.column_stack(cov_parts)
            reduced = partial_corr_matrix(X[idx], Z)
            # HC: reference (with i) minus leave-one-out (without i) = the change
            # produced by adding participant i, the same direction as build_perturb
            # (augmented minus reference) for clinical participants.
            IC[i] = safe_squareform(ref_conn - reduced) / denom * zf
        return to_3d(IC, nROIs)

    def build_perturb(X_ref, age_ref, sex_ref, X_clin, age_clin, sex_clin,
                      ref_conn, n_ref, nROIs,
                      extra_covs_ref=None, extra_covs_clin=None):
        n_clin = X_clin.shape[0]
        IC = np.zeros((n_clin, len(safe_squareform(ref_conn))))
        denom = safe_squareform(1 - ref_conn ** 2)
        zf = z_factor(n_ref)
        for i in range(n_clin):
            Xp = np.vstack([X_ref, X_clin[i]])
            age_combined = np.append(age_ref, age_clin[i])
            sex_combined = np.append(sex_ref, sex_clin[i])
            cov_parts = [age_combined, sex_combined]
            if extra_covs_ref is not None and extra_covs_clin is not None:
                cov_parts.append(np.vstack([extra_covs_ref,
                                            extra_covs_clin[i].reshape(1, -1)]))
            Zp = np.column_stack(cov_parts)
            pert = partial_corr_matrix(Xp, Zp)
            IC[i] = safe_squareform(pert - ref_conn) / denom * zf
        return to_3d(IC, nROIs)

    def extract_subject_metrics(indv_array, hippo_idx):
        n_subj = indv_array.shape[2]
        network_absZ    = np.zeros(n_subj)
        network_signedZ = np.zeros(n_subj)
        hippo_absZ      = np.zeros(n_subj)
        hippo_signedZ   = np.zeros(n_subj)
        for subj in range(n_subj):
            mat = indv_array[:, :, subj]
            lower_mask = np.tril(np.ones_like(mat, dtype=bool), k=-1)
            network_edges = mat[lower_mask]
            network_absZ[subj]    = np.mean(np.abs(network_edges))
            network_signedZ[subj] = np.mean(network_edges)
            hippo_edges = np.concatenate([mat[hippo_idx, :hippo_idx],
                                          mat[hippo_idx, hippo_idx+1:]])
            hippo_absZ[subj]    = np.mean(np.abs(hippo_edges))
            hippo_signedZ[subj] = np.mean(hippo_edges)
        return {
            'network_absZ':    network_absZ,
            'network_signedZ': network_signedZ,
            'hippo_absZ':      hippo_absZ,
            'hippo_signedZ':   hippo_signedZ,
        }

    def extract_roi_level_metrics(indv_array):
        n_rois = indv_array.shape[0]
        n_subj = indv_array.shape[2]
        roi_absZ = np.zeros((n_rois, n_subj))
        for roi in range(n_rois):
            for subj in range(n_subj):
                mat = indv_array[:, :, subj]
                roi_edges = np.concatenate([mat[roi, :roi], mat[roi, roi+1:]])
                roi_absZ[roi, subj] = np.mean(np.abs(roi_edges))
        return roi_absZ

    def permutation_test_one_tailed(group1, group2, n_perm=10000, seed=42):
        """
        One-tailed permutation test of mean(group2) - mean(group1) > 0.

        p = (b + 1) / (B + 1) (Phipson & Smyth 2010).

        Returns (observed_diff, p_one_tailed, p_two_tailed, perm_diffs).
        """
        np.random.seed(seed)
        observed_diff = np.mean(group2) - np.mean(group1)
        combined = np.concatenate([group1, group2])
        n1 = len(group1)
        perm_diffs = np.array([
            np.mean(combined[p[n1:]]) - np.mean(combined[p[:n1]])
            for p in (np.random.permutation(len(combined)) for _ in range(n_perm))
        ])
        p_one = (np.sum(perm_diffs >= observed_diff) + 1) / (n_perm + 1)
        p_two = (np.sum(np.abs(perm_diffs) >= np.abs(observed_diff)) + 1) / (n_perm + 1)
        return observed_diff, p_one, p_two, perm_diffs

    # ================================================================
    # JITTERED SCATTER OVERLAY FOR BAR PLOTS
    # ================================================================
    def add_jitter_scatter(ax, x_center, values, color, width=0.25, seed=0):
        """Overlay individual subject points with horizontal jitter on a bar."""
        rng = np.random.default_rng(seed)
        jitter = rng.uniform(-width * 0.35, width * 0.35, len(values))
        ax.scatter(x_center + jitter, values,
                   c=color, s=25, alpha=0.6,
                   edgecolors='black', linewidth=0.3, zorder=3)

    # ================================================================
    # MAIN ANALYSIS FUNCTION
    # ================================================================
    def run_analysis(df_full, roi_cols, label, output_dir, hippo_idx,
                     covariate_cols=None, covariate_col=None):
        """
        covariate_cols : list of column names partialled out of every
                         partial-correlation matrix IN ADDITION to age and sex
                         (e.g. ["global_cbf"], ["global_cbf", "gm_volume"]).
        covariate_col  : single-column alternative to covariate_cols.
        """
        if covariate_col is not None and covariate_cols is None:
            covariate_cols = [covariate_col]
        covariate_cols = list(covariate_cols) if covariate_cols else []
        print(f"\n{'='*60}")
        print(f"ANALYSIS: {label}")
        print(f"  covariates: age, sex" + (", " + ", ".join(covariate_cols) if covariate_cols else ""))
        print(f"{'='*60}")

        # short display labels for figure titles
        MODALITY_DISPLAY = {"PET": r"α5-GABA$_{A}$R", "CBF": "rCBF"}
        SENS_DISPLAY = {
            "no_nacc":          "no NAcc",
            "global_covariate": "global V$_T$ covariate",
            "global_ratio":     "V$_T$ / global",
            "no_imputed":       "imputed excluded",
            "nonasian_ref":     "non-Asian HC ref.",
            "ethnicity_iq_cov": "ethnicity + IQ cov.",
            "gm_cov":           "GM volume cov.",
            "unmedicated_CHR":  "unmedicated CHR",
            "substance_cov":    "substance-use covariates",
            "pctse_excluded_20pct":   "%SE > 20% excluded",
            "pctse_gross_failures_removed": "gross fit failures removed",
        }
        if label == "PET_cic_atlas_8ROI":
            MODALITY_DISPLAY["PET_cic_atlas_8ROI"] = r"α5-GABA$_{A}$R, CIC-atlas analogues"
        _mod, _, _sens = label.partition("_sensitivity_")
        display_label = MODALITY_DISPLAY.get(_mod, _mod)
        if _sens:
            display_label += ", " + SENS_DISPLAY.get(_sens, _sens.replace("_", " "))

        required_cols = roi_cols + ["age", "sex", "group"] + covariate_cols

        df = df_full.dropna(subset=required_cols).copy()
        print(f"Subjects after NA removal: {len(df)} "
              f"(dropped {len(df_full) - len(df)})")

        hc   = df[df["group"] == 0]
        chr_ = df[df["group"] == 1]
        fep  = df[df["group"] == 2]
        print(f"Sample sizes: HC={len(hc)}, CHR={len(chr_)}, FEP={len(fep)}")
        if len(hc) < 10 or len(chr_) < 5:
            print(f"[skip] {label}: too few participants after NA removal to estimate a "
                  f"{len(roi_cols)}x{len(roi_cols)} reference network.")
            return None

        nROIs = len(roi_cols)
        ROI_labels = [
            c.replace("_asl", "").replace("_pet", "").replace("_", " ").title()
            for c in roi_cols
        ]
        # Shorter display names for specific ROIs
        ROI_labels = [
            "Pallidum" if l == "Globus Pallidus"
            else "Accumbens" if l == "Nucleus Accumbens"
            else l
            for l in ROI_labels
        ]

        X_HC  = hc[roi_cols].values
        X_CHR = chr_[roi_cols].values
        X_FEP = fep[roi_cols].values
        Age_HC,  Sex_HC  = hc["age"].values,  hc["sex"].values
        Age_CHR, Sex_CHR = chr_["age"].values, chr_["sex"].values
        Age_FEP, Sex_FEP = fep["age"].values,  fep["sex"].values

        extra_HC = extra_CHR = extra_FEP = None
        if covariate_cols:
            extra_HC  = hc[covariate_cols].values.astype(float)
            extra_CHR = chr_[covariate_cols].values.astype(float)
            extra_FEP = fep[covariate_cols].values.astype(float)

        cov_ref = np.column_stack(
            [Age_HC, Sex_HC] + ([extra_HC] if extra_HC is not None else []))
        Reference = partial_corr_matrix(X_HC, cov_ref)

        # HC reference partial-correlation matrix
        pd.DataFrame(Reference, index=ROI_labels, columns=ROI_labels).to_csv(
            f'{output_dir}hc_reference_matrix_{label}.csv')
        print(f"+ Exported hc_reference_matrix_{label}.csv")

        print("Computing influence scores...")
        indv_HC  = build_loo(X_HC, Age_HC, Sex_HC, Reference, nROIs,
                             extra_covs=extra_HC)
        indv_CHR = build_perturb(X_HC, Age_HC, Sex_HC, X_CHR, Age_CHR, Sex_CHR,
                                  Reference, len(hc), nROIs,
                                  extra_covs_ref=extra_HC,
                                  extra_covs_clin=extra_CHR)
        indv_FEP = build_perturb(X_HC, Age_HC, Sex_HC, X_FEP, Age_FEP, Sex_FEP,
                                  Reference, len(hc), nROIs,
                                  extra_covs_ref=extra_HC,
                                  extra_covs_clin=extra_FEP)

        metrics_HC  = extract_subject_metrics(indv_HC,  hippo_idx)
        metrics_CHR = extract_subject_metrics(indv_CHR, hippo_idx)
        metrics_FEP = extract_subject_metrics(indv_FEP, hippo_idx)

        roi_absZ_HC  = extract_roi_level_metrics(indv_HC)
        roi_absZ_CHR = extract_roi_level_metrics(indv_CHR)
        roi_absZ_FEP = extract_roi_level_metrics(indv_FEP)

        # ----------------------------------------------------------------
        # Permutation tests: CHR vs HC
        # ----------------------------------------------------------------
        print("\nPRIMARY ANALYSIS: CHR vs HC")
        obs_diff,    p_raw,    p2_raw,    _ = permutation_test_one_tailed(
            metrics_HC['network_absZ'],    metrics_CHR['network_absZ'],   N_PERMUTATIONS, RANDOM_SEED)
        obs_diff_s,  p_raw_s,  p2_raw_s,  _ = permutation_test_one_tailed(
            metrics_CHR['network_signedZ'], metrics_HC['network_signedZ'], N_PERMUTATIONS, RANDOM_SEED)
        obs_diff_h,  p_raw_h,  p2_raw_h,  _ = permutation_test_one_tailed(
            metrics_HC['hippo_absZ'],      metrics_CHR['hippo_absZ'],     N_PERMUTATIONS, RANDOM_SEED)
        obs_diff_hs, p_raw_hs, p2_raw_hs, _ = permutation_test_one_tailed(
            metrics_CHR['hippo_signedZ'],  metrics_HC['hippo_signedZ'],   N_PERMUTATIONS, RANDOM_SEED)

        # Benjamini-Hochberg FDR across the four metrics within the comparison;
        # uncorrected p values are kept in the output CSVs.
        _, (p_val, p_val_s, p_val_h, p_val_hs), _, _ = multipletests(
            [p_raw, p_raw_s, p_raw_h, p_raw_hs], method="fdr_bh")

        for name, hcv, gv, diff, pr, p2, pf in [
            ("Network |Z|",          metrics_HC['network_absZ'],    metrics_CHR['network_absZ'],    obs_diff,    p_raw,    p2_raw,    p_val),
            ("Network Signed Z",     metrics_HC['network_signedZ'], metrics_CHR['network_signedZ'], obs_diff_s,  p_raw_s,  p2_raw_s,  p_val_s),
            ("Hippocampal |Z|",      metrics_HC['hippo_absZ'],      metrics_CHR['hippo_absZ'],      obs_diff_h,  p_raw_h,  p2_raw_h,  p_val_h),
            ("Hippocampal Signed Z", metrics_HC['hippo_signedZ'],   metrics_CHR['hippo_signedZ'],   obs_diff_hs, p_raw_hs, p2_raw_hs, p_val_hs),
        ]:
            print(f"\n  {name}")
            print(f"    HC:  {np.mean(hcv):.4f}+/-{np.std(hcv, ddof=1):.4f}")
            print(f"    CHR: {np.mean(gv):.4f}+/-{np.std(gv, ddof=1):.4f}")
            print(f"    Diff (CHR-HC)={np.mean(gv) - np.mean(hcv):.4f}, p_perm(1-tailed)={pr:.4f}, p_FDR={pf:.4f}, p_two_tailed={p2:.4f}")

        # ----------------------------------------------------------------
        # Permutation tests: FEP vs HC
        # ----------------------------------------------------------------
        print("\nSENSITIVITY ANALYSIS: FEP vs HC")
        obs_diff_fep,    p_raw_fep,    p2_raw_fep,    _ = permutation_test_one_tailed(
            metrics_HC['network_absZ'],    metrics_FEP['network_absZ'],   N_PERMUTATIONS, RANDOM_SEED)
        obs_diff_fep_s,  p_raw_fep_s,  p2_raw_fep_s,  _ = permutation_test_one_tailed(
            metrics_FEP['network_signedZ'], metrics_HC['network_signedZ'], N_PERMUTATIONS, RANDOM_SEED)
        obs_diff_fep_h,  p_raw_fep_h,  p2_raw_fep_h,  _ = permutation_test_one_tailed(
            metrics_HC['hippo_absZ'],      metrics_FEP['hippo_absZ'],     N_PERMUTATIONS, RANDOM_SEED)
        obs_diff_fep_hs, p_raw_fep_hs, p2_raw_fep_hs, _ = permutation_test_one_tailed(
            metrics_FEP['hippo_signedZ'],  metrics_HC['hippo_signedZ'],   N_PERMUTATIONS, RANDOM_SEED)

        _, (p_val_fep, p_val_fep_s, p_val_fep_h, p_val_fep_hs), _, _ = multipletests(
            [p_raw_fep, p_raw_fep_s, p_raw_fep_h, p_raw_fep_hs], method="fdr_bh")

        for name, hcv, gv, diff, pr, p2, pf in [
            ("Network |Z|",          metrics_HC['network_absZ'],    metrics_FEP['network_absZ'],    obs_diff_fep,    p_raw_fep,    p2_raw_fep,    p_val_fep),
            ("Network Signed Z",     metrics_HC['network_signedZ'], metrics_FEP['network_signedZ'], obs_diff_fep_s,  p_raw_fep_s,  p2_raw_fep_s,  p_val_fep_s),
            ("Hippocampal |Z|",      metrics_HC['hippo_absZ'],      metrics_FEP['hippo_absZ'],      obs_diff_fep_h,  p_raw_fep_h,  p2_raw_fep_h,  p_val_fep_h),
            ("Hippocampal Signed Z", metrics_HC['hippo_signedZ'],   metrics_FEP['hippo_signedZ'],   obs_diff_fep_hs, p_raw_fep_hs, p2_raw_fep_hs, p_val_fep_hs),
        ]:
            print(f"\n  {name}")
            print(f"    HC:  {np.mean(hcv):.4f}+/-{np.std(hcv, ddof=1):.4f}")
            print(f"    FEP: {np.mean(gv):.4f}+/-{np.std(gv, ddof=1):.4f}")
            print(f"    Diff (FEP-HC)={np.mean(gv) - np.mean(hcv):.4f}, p_perm(1-tailed)={pr:.4f}, p_FDR={pf:.4f}, p_two_tailed={p2:.4f}")

        # ----------------------------------------------------------------
        # Export subject-level metrics
        # ----------------------------------------------------------------
        def build_group_df(original_df, metrics, group_label):
            return pd.DataFrame({
                'subject_id':           original_df.index.values,
                'group':                group_label,
                'network_mean_absZ':    metrics['network_absZ'],
                'network_mean_signedZ': metrics['network_signedZ'],
                'hippo_mean_absZ':      metrics['hippo_absZ'],
                'hippo_mean_signedZ':   metrics['hippo_signedZ'],
            })

        pd.concat([
            build_group_df(hc,   metrics_HC,  'HC'),
            build_group_df(chr_, metrics_CHR, 'CHR'),
            build_group_df(fep,  metrics_FEP, 'FEP'),
        ], ignore_index=True).to_csv(
            f'{output_dir}subject_level_metrics_{label}.csv', index=False)
        print(f"\n+ Exported subject_level_metrics_{label}.csv")
        np.save(f"{output_dir}individual_deviation_matrices_{label}.npy",
                np.concatenate([indv_HC, indv_CHR, indv_FEP], axis=2))   # same order as the CSV

        # edge-level mean signed deltaZ with the HC reference r for each edge
        edge_rows = []
        for grp_name, arr in [("CHR", indv_CHR), ("FEP", indv_FEP)]:
            mean_mat = arr.mean(axis=2)
            for i in range(nROIs):
                for j in range(i):
                    r_ref = Reference[i, j]
                    dz = mean_mat[i, j]
                    if dz < 0:
                        direction = ("attenuated positive r" if r_ref > 0
                                     else "strengthened negative r")
                    else:
                        direction = ("strengthened positive r" if r_ref > 0
                                     else "attenuated negative r")
                    edge_rows.append({
                        "group": grp_name,
                        "roi_1": ROI_labels[i], "roi_2": ROI_labels[j],
                        "hc_reference_r": r_ref,
                        "mean_signed_deltaZ": dz,
                        "mean_abs_deltaZ": np.abs(arr[i, j, :]).mean(),
                        "interpretation": direction,
                    })
        pd.DataFrame(edge_rows).to_csv(
            f'{output_dir}edge_level_deltaZ_{label}.csv', index=False)
        print(f"+ Exported edge_level_deltaZ_{label}.csv")

        # ----------------------------------------------------------------
        # Shared plot helpers
        # ----------------------------------------------------------------
        x_pos = np.arange(nROIs)
        width = 0.25

        metrics_net  = ['network_absZ',  'network_signedZ']
        metrics_hipp = ['hippo_absZ',    'hippo_signedZ']
        metric_labels_net  = ['Network |Z|\n(Magnitude)',      'Network Signed Z\n(Direction)']
        metric_labels_hipp = ['Hippocampal |Z|\n(Magnitude)', 'Hippocampal Signed Z\n(Direction)']
        x_pos_net  = np.arange(len(metrics_net))
        x_pos_hipp = np.arange(len(metrics_hipp))

        def net_stats(m):
            return ([np.mean(m[k]) for k in metrics_net],
                    [np.std(m[k], ddof=1) / np.sqrt(len(m[k])) for k in metrics_net])

        def hipp_stats(m):
            return ([np.mean(m[k]) for k in metrics_hipp],
                    [np.std(m[k], ddof=1) / np.sqrt(len(m[k])) for k in metrics_hipp])

        # bracket geometry as fractions of the panel's y-range so spacing is
        # the same on every panel. CHR bracket sits BR_GAP*span above the higher
        # error bar, its label BR_TXT*span above the bracket; the FEP bracket is
        # placed BR_FEP*span above the error bar, clear of the CHR label.
        BR_GAP, BR_TICK, BR_TXT, BR_FEP = 0.07, 0.015, 0.02, 0.30

        def add_pval_bracket(ax, i, means_a, sems_a, means_b, sems_b, pval):
            span = ax.get_ylim()[1] - ax.get_ylim()[0]
            y_max = max(means_a[i] + sems_a[i], means_b[i] + sems_b[i])
            y_pos = y_max + BR_GAP * span
            ax.plot([i - width, i - width, i, i],
                    [y_pos, y_pos + BR_TICK * span, y_pos + BR_TICK * span, y_pos],
                    'k-', linewidth=1.5)
            ax.text(i - width / 2, y_pos + (BR_TICK + BR_TXT) * span,
                    f'p$_{{FDR}}$={pval:.3f}' if pval >= 0.001 else 'p$_{FDR}$<0.001',
                    ha='center', fontsize=26.0, fontweight='bold')

        # ----------------------------------------------------------------
        # FIGURE
        # Layout: 3 rows x 2 cols
        #   Row 0 left:  Panel A1 — CHR mean signed ΔZ lower-triangle matrix
        #   Row 0 right: Panel A2 — FEP mean signed ΔZ lower-triangle matrix (exploratory)
        #   Row 1 left:  Panel B  — network-wide ΔZ bar chart
        #   Row 1 right: Panel C  — hippocampal ΔZ bar chart
        #
        # Diverging PuOr_r colourmap: orange=hyper, purple=hypo.
        # Shared symmetric colour limits across A1 and A2 for direct comparison.
        # CHR/HC bars primary (brackets); FEP hatched + text p-values.
        # ----------------------------------------------------------------
        FEP_HATCH = '///'
        FEP_ALPHA = 0.55

        fep_net_means,  fep_net_sems  = net_stats(metrics_FEP)
        fep_hipp_means, fep_hipp_sems = hipp_stats(metrics_FEP)

        # x offsets for 3 groups in bar panels
        offsets = {'CHR': -width, 'HC': 0, 'FEP': width}

        # ----------------------------------------------------------------
        # Helper: mean signed ΔZ matrix (nROIs x nROIs), averaged over subjects
        # ----------------------------------------------------------------
        def mean_signed_matrix(indv_array):
            """Returns full nROIs×nROIs mean signed ΔZ matrix, averaged across subjects."""
            return indv_array.mean(axis=2)  # shape: (nROIs, nROIs)

        def make_figure(figure_suffix):

            fig = plt.figure(figsize=(26, 22))
            gs  = fig.add_gridspec(
                2, 2,
                height_ratios=[1.8, 1],
                hspace=0.55,
                wspace=0.25,
            )
            fig.subplots_adjust(top=0.96, bottom=0.08, left=0.07, right=0.97)

            hc_net_means,   hc_net_sems   = net_stats(metrics_HC)
            chr_net_means,  chr_net_sems  = net_stats(metrics_CHR)
            hc_hipp_means,  hc_hipp_sems  = hipp_stats(metrics_HC)
            chr_hipp_means, chr_hipp_sems = hipp_stats(metrics_CHR)

            cmap = plt.cm.PuOr_r  # orange=hyper, purple=hypo; distinct from group colours

            # Compute mean matrices
            mat_chr = mean_signed_matrix(indv_CHR)
            mat_fep = mean_signed_matrix(indv_FEP)

            # Shared symmetric colour limits across both panels
            vmax = max(np.abs(mat_chr).max(), np.abs(mat_fep).max())
            vmin = -vmax

            # Lower-triangle mask (NaN upper triangle + diagonal)
            mask = np.triu(np.ones((nROIs, nROIs), dtype=bool), k=0)

            def plot_matrix(ax, mat, title, show_cbar=False):
                mat_plot = mat.copy().astype(float)
                mat_plot[mask] = np.nan
                im = ax.imshow(mat_plot, cmap=cmap, vmin=vmin, vmax=vmax,
                               interpolation='nearest', aspect='equal')

                # Modern styling: no border, no tick marks
                for spine in ax.spines.values():
                    spine.set_visible(False)
                ax.tick_params(which='both', length=0)

                # Subtle white grid lines between cells
                for i in range(nROIs + 1):
                    ax.axhline(i - 0.5, color='white', linewidth=0.6, alpha=0.5)
                    ax.axvline(i - 0.5, color='white', linewidth=0.6, alpha=0.5)

                # Colourbar: slim, borderless, minimal
                if show_cbar:
                    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
                    cbar.set_label('Mean signed ΔZ', fontsize=26.0, fontweight='bold',
                                   labelpad=8)
                    cbar.ax.tick_params(labelsize=10, length=0)
                    cbar.outline.set_visible(False)

                # Annotate lower triangle cells
                for r in range(nROIs):
                    for c in range(r):
                        val = mat_plot[r, c]
                        is_hippo = (r == hippo_idx or c == hippo_idx)
                        ax.text(c, r, f'{val:+.2f}', ha='center', va='center',
                                fontsize=23.5,
                                fontweight='bold' if is_hippo else 'normal',
                                color='white' if abs(val) > vmax * 0.55 else '#333333')

                # Labels
                ax.set_xticks(np.arange(nROIs))
                ax.set_xticklabels(ROI_labels, rotation=45, ha='right', fontsize=26.0,
                                   color='#333333')
                ax.set_yticks(np.arange(nROIs))
                ax.set_yticklabels(ROI_labels, fontsize=26.0, color='#333333')
                # Two-line title
                ax.set_title(title, fontsize=28.0, fontweight='bold', loc='left', pad=12,
                             color='#222222')
                return im

            # ---- Panel A1: CHR matrix ----
            ax1 = fig.add_subplot(gs[0, 0])
            plot_matrix(ax1, mat_chr,
                        f'A. CHR — mean signed covariance\nperturbation (ΔZ) [{display_label}]')

            # ---- Panel A2: FEP matrix ----
            ax_fep = fig.add_subplot(gs[0, 1])
            im2 = plot_matrix(ax_fep, mat_fep,
                        f'B. FEP (exploratory) — mean signed covariance\nperturbation (ΔZ) [{display_label}]',
                        show_cbar=True)

            def add_pval_bracket_custom(ax, x_left, x_right, y_bot, pval, color='black'):
                """Draw a bracket between any two x positions at a given height."""
                span = ax.get_ylim()[1] - ax.get_ylim()[0]
                y_top = y_bot + BR_TICK * span
                ax.plot([x_left, x_left, x_right, x_right],
                        [y_bot, y_top, y_top, y_bot],
                        color=color, linewidth=1.5)
                ax.text((x_left + x_right) / 2, y_top + BR_TXT * span,
                        f'p$_{{FDR}}$={pval:.3f}' if pval >= 0.001 else 'p$_{FDR}$<0.001',
                        ha='center', va='bottom', fontsize=26.0, fontweight='bold',
                        color=color)

            # ---- Panel B: Network-wide ΔZ ----
            ax2 = fig.add_subplot(gs[1, 0])

            for i, key in enumerate(metrics_net):
                # CHR
                ax2.bar(i + offsets['CHR'], chr_net_means[i], width,
                        yerr=chr_net_sems[i], color=COL_CHR,
                        capsize=4, error_kw={'linewidth': 1.5}, zorder=2,
                        edgecolor='black', linewidth=0.5,
                        label='CHR' if i == 0 else '')
                # HC
                ax2.bar(i + offsets['HC'], hc_net_means[i], width,
                        yerr=hc_net_sems[i], color=COL_HC,
                        capsize=4, error_kw={'linewidth': 1.5}, zorder=2,
                        edgecolor='black', linewidth=0.5,
                        label='HC' if i == 0 else '')
                # FEP
                ax2.bar(i + offsets['FEP'], fep_net_means[i], width,
                        yerr=fep_net_sems[i], color=COL_FEP, alpha=FEP_ALPHA,
                        hatch=FEP_HATCH, capsize=4, error_kw={'linewidth': 1.5},
                        zorder=2, edgecolor='black', linewidth=0.5,
                        label='FEP (exploratory)' if i == 0 else '')
                # Jitter
                add_jitter_scatter(ax2, i + offsets['CHR'],
                                   metrics_CHR[key], COL_CHR, width)
                add_jitter_scatter(ax2, i + offsets['HC'],
                                   metrics_HC[key],  COL_HC,  width)
                add_jitter_scatter(ax2, i + offsets['FEP'],
                                   metrics_FEP[key], COL_FEP, width)

            ax2.axhline(0, color='black', linewidth=1, linestyle='--', alpha=0.5)
            ax2.set_ylabel('Mean covariance perturbation (ΔZ)',
                           fontsize=29.0, fontweight='bold')
            ax2.set_xticks(np.arange(len(metrics_net)))
            ax2.set_xticklabels(metric_labels_net, fontsize=27.0)
            # single legend, outside panel D (see ax3); in-panel legends collided with brackets
            ax2.set_title(f'C. Network-wide covariance perturbation (ΔZ)\n[{display_label}]',
                          fontsize=29.0, fontweight='bold', pad=10, loc='left')
            sns.despine(ax=ax2)

            # Draw brackets AFTER plotting so y-limits are set
            # CHR vs HC: lower bracket tier
            for i, pval in enumerate([p_val, p_val_s]):
                add_pval_bracket(ax2, i, chr_net_means, chr_net_sems,
                                 hc_net_means, hc_net_sems, pval)

            # FEP vs HC: upper bracket tier (spans FEP bar to HC bar, raised higher)
            for i, (pval, fep_m, fep_s, hc_m, hc_s) in enumerate(zip(
                    [p_val_fep, p_val_fep_s],
                    fep_net_means, fep_net_sems,
                    hc_net_means, hc_net_sems)):
                # Base height: top of CHR bracket + extra clearance
                y_chr_top = max(chr_net_means[i] + chr_net_sems[i],
                                hc_net_means[i] + hc_net_sems[i])
                y_fep_base = y_chr_top + BR_FEP * (ax2.get_ylim()[1] - ax2.get_ylim()[0])
                add_pval_bracket_custom(ax2,
                                        x_left=i + offsets['FEP'],
                                        x_right=i + offsets['HC'],
                                        y_bot=y_fep_base,
                                        pval=pval,
                                        color=COL_FEP)
            _lo, _hi = ax2.get_ylim()
            ax2.set_ylim(_lo, _hi + 0.12 * (_hi - _lo))   # headroom for the FEP label

            # ---- Panel C: Hippocampal ΔZ ----
            ax3 = fig.add_subplot(gs[1, 1])

            for i, key in enumerate(metrics_hipp):
                ax3.bar(i + offsets['CHR'], chr_hipp_means[i], width,
                        yerr=chr_hipp_sems[i], color=COL_CHR,
                        capsize=4, error_kw={'linewidth': 1.5}, zorder=2,
                        edgecolor='black', linewidth=0.5,
                        label='CHR' if i == 0 else '')
                ax3.bar(i + offsets['HC'], hc_hipp_means[i], width,
                        yerr=hc_hipp_sems[i], color=COL_HC,
                        capsize=4, error_kw={'linewidth': 1.5}, zorder=2,
                        edgecolor='black', linewidth=0.5,
                        label='HC' if i == 0 else '')
                ax3.bar(i + offsets['FEP'], fep_hipp_means[i], width,
                        yerr=fep_hipp_sems[i], color=COL_FEP, alpha=FEP_ALPHA,
                        hatch=FEP_HATCH, capsize=4, error_kw={'linewidth': 1.5},
                        zorder=2, edgecolor='black', linewidth=0.5,
                        label='FEP (exploratory)' if i == 0 else '')
                add_jitter_scatter(ax3, i + offsets['CHR'],
                                   metrics_CHR[key], COL_CHR, width)
                add_jitter_scatter(ax3, i + offsets['HC'],
                                   metrics_HC[key],  COL_HC,  width)
                add_jitter_scatter(ax3, i + offsets['FEP'],
                                   metrics_FEP[key], COL_FEP, width)

            ax3.axhline(0, color='black', linewidth=1, linestyle='--', alpha=0.5)
            ax3.set_ylabel('Mean covariance perturbation (ΔZ)',
                           fontsize=29.0, fontweight='bold')
            ax3.set_xticks(np.arange(len(metrics_hipp)))
            ax3.set_xticklabels(metric_labels_hipp, fontsize=27.0)
            ax3.legend(fontsize=26.0, loc='upper left', bbox_to_anchor=(1.02, 1.0), frameon=False)
            ax3.set_title(f'D. Hippocampal covariance perturbation (ΔZ)\n[{display_label}]',
                          fontsize=29.0, fontweight='bold', pad=10, loc='left')
            sns.despine(ax=ax3)

            # CHR vs HC: lower bracket tier
            for i, pval in enumerate([p_val_h, p_val_hs]):
                add_pval_bracket(ax3, i, chr_hipp_means, chr_hipp_sems,
                                 hc_hipp_means, hc_hipp_sems, pval)

            # FEP vs HC: upper bracket tier
            for i, (pval, fep_m, fep_s, hc_m, hc_s) in enumerate(zip(
                    [p_val_fep_h, p_val_fep_hs],
                    fep_hipp_means, fep_hipp_sems,
                    hc_hipp_means, hc_hipp_sems)):
                y_chr_top = max(chr_hipp_means[i] + chr_hipp_sems[i],
                                hc_hipp_means[i] + hc_hipp_sems[i])
                y_fep_base = y_chr_top + BR_FEP * (ax3.get_ylim()[1] - ax3.get_ylim()[0])
                add_pval_bracket_custom(ax3,
                                        x_left=i + offsets['FEP'],
                                        x_right=i + offsets['HC'],
                                        y_bot=y_fep_base,
                                        pval=pval,
                                        color=COL_FEP)
            _lo, _hi = ax3.get_ylim()
            ax3.set_ylim(_lo, _hi + 0.12 * (_hi - _lo))   # headroom for the FEP label

            fig.savefig(f'{output_dir}{figure_suffix}.svg',
                        dpi=300, bbox_inches='tight')
            print(f"+ Saved {figure_suffix}.svg -> publication/{pubname(figure_suffix + '.svg')}")
            plt.show()

        make_figure(figure_suffix=f'figure_covariance_{label}')

        # ----------------------------------------------------------------
        # Summary CSVs
        # ----------------------------------------------------------------
        def make_summary(metrics_g, g_label, obs_diffs, p_raws, p_twos, p_fdrs):
            keys  = ['network_absZ', 'network_signedZ', 'hippo_absZ', 'hippo_signedZ']
            names = ['Network |Z|', 'Network Signed Z', 'Hippocampal |Z|', 'Hippocampal Signed Z']
            rows  = []
            for k, nm, d, pr, p2, pf in zip(keys, names, obs_diffs, p_raws, p_twos, p_fdrs):
                n_g, n_h = len(metrics_g[k]), len(metrics_HC[k])
                # Cohen's d with df-weighted pooled sample SD
                pooled_sd = np.sqrt(
                    ((n_g - 1) * np.var(metrics_g[k], ddof=1) +
                     (n_h - 1) * np.var(metrics_HC[k], ddof=1)) / (n_g + n_h - 2))
                rows.append({
                    'Metric':          nm,
                    'n_HC':            n_h,
                    f'n_{g_label}':    n_g,
                    'HC_mean':         np.mean(metrics_HC[k]),
                    'HC_sd':           np.std(metrics_HC[k], ddof=1),
                    f'{g_label}_mean': np.mean(metrics_g[k]),
                    f'{g_label}_sd':   np.std(metrics_g[k], ddof=1),
                    'Difference':      np.mean(metrics_g[k]) - np.mean(metrics_HC[k]),   # group - HC
                    'p_perm_one_tailed': pr,
                    'p_fdr':           pf,
                    'p_two_tailed':    p2,
                    'Cohens_d':        (np.mean(metrics_g[k]) - np.mean(metrics_HC[k])) / pooled_sd,
                })
            return pd.DataFrame(rows)

        summary_chr = make_summary(
            metrics_CHR, 'CHR',
            [obs_diff,  obs_diff_s,  obs_diff_h,  obs_diff_hs],
            [p_raw,     p_raw_s,     p_raw_h,     p_raw_hs],
            [p2_raw,    p2_raw_s,    p2_raw_h,    p2_raw_hs],
            [p_val,     p_val_s,     p_val_h,     p_val_hs])
        summary_fep = make_summary(
            metrics_FEP, 'FEP',
            [obs_diff_fep,  obs_diff_fep_s,  obs_diff_fep_h,  obs_diff_fep_hs],
            [p_raw_fep,     p_raw_fep_s,     p_raw_fep_h,     p_raw_fep_hs],
            [p2_raw_fep,    p2_raw_fep_s,    p2_raw_fep_h,    p2_raw_fep_hs],
            [p_val_fep,     p_val_fep_s,     p_val_fep_h,     p_val_fep_hs])

        summary_chr.to_csv(f'{output_dir}summary_statistics_CHR_{label}.csv', index=False)
        summary_fep.to_csv(f'{output_dir}summary_statistics_FEP_{label}.csv', index=False)
        print(f"+ Saved summary_statistics_CHR_{label}.csv")
        print(f"+ Saved summary_statistics_FEP_{label}.csv")
        print(f"\nPRIMARY [{label}]:\n",     summary_chr.to_string(index=False))
        print(f"\nSENSITIVITY [{label}]:\n", summary_fep.to_string(index=False))


    # ================================================================
    # DATA LOADING
    # ================================================================
    df_full    = load_data()          
    output_dir = OUTPUT_DIR
    print(f"Output directory: {output_dir}")
    print(f"Total subjects loaded: {len(df_full)}")

    # ================================================================
    # ROI LISTS
    # Primary:     8 ROIs — no putamen, nucleus accumbens included
    # Sensitivity: 7 ROIs — no putamen, no nucleus accumbens
    # ================================================================
    pet_primary = [
        "amygdala_pet", "anterior_cingulate_pet", "associative_striatum_pet",
        "globus_pallidus_pet", "hippocampus_pet", "midbrain_pet",
        "nucleus_accumbens_pet", "orbitofrontal_pet",
    ]
    asl_primary = [
        "amygdala_asl", "anterior_cingulate_asl", "associative_striatum_asl",
        "globus_pallidus_asl", "hippocampus_asl", "midbrain_asl",
        "nucleus_accumbens_asl", "orbitofrontal_asl",
    ]
    pet_no_nacc = [
        "amygdala_pet", "anterior_cingulate_pet", "associative_striatum_pet",
        "globus_pallidus_pet", "hippocampus_pet", "midbrain_pet",
        "orbitofrontal_pet",
    ]
    asl_no_nacc = [
        "amygdala_asl", "anterior_cingulate_asl", "associative_striatum_asl",
        "globus_pallidus_asl", "hippocampus_asl", "midbrain_asl",
        "orbitofrontal_asl",
    ]

    # ================================================================
    # PRIMARY ANALYSES
    # ================================================================
    run_analysis(df_full, pet_primary, label="PET",
                 output_dir=output_dir, hippo_idx=4)

    run_analysis(df_full, asl_primary, label="CBF",
                 output_dir=output_dir, hippo_idx=4,
                 covariate_cols=["global_cbf"])

    # ================================================================
    # SENSITIVITY: no nucleus accumbens
    # ================================================================
    run_analysis(df_full, pet_no_nacc, label="PET_sensitivity_no_nacc",
                 output_dir=output_dir, hippo_idx=4)

    run_analysis(df_full, asl_no_nacc, label="CBF_sensitivity_no_nacc",
                 output_dir=output_dir, hippo_idx=4,
                 covariate_cols=["global_cbf"])

    # ================================================================
    # SENSITIVITY: global V_T normalisation of PET.
    # Two forms: (a) a global PET term partialled out of the reference network
    # (parallels the global_cbf adjustment used for rCBF); (b) regional V_T
    # divided by the global term (ratio normalisation). GLOBAL_PET_COL is set
    # in CONFIG; if the sheet has no whole-brain / GM V_T column, the mean of
    # the eight corticolimbic V_T values is used as a proxy and flagged.
    # ================================================================
    if RUN_PET_GLOBAL_NORMALISATION:
        df_pet = df_full.copy()
        if GLOBAL_PET_COL not in df_pet.columns:
            print(f"[warn] '{GLOBAL_PET_COL}' not found - using mean of the 8 "
                  f"corticolimbic V_T values as the global PET proxy. Replace with "
                  f"a whole-brain or GM V_T column before final reporting.")
            df_pet["global_pet_proxy"] = df_pet[pet_primary].mean(axis=1)
            global_pet_col = "global_pet_proxy"
        else:
            global_pet_col = GLOBAL_PET_COL
        run_analysis(df_pet, pet_primary, label="PET_sensitivity_global_covariate",
                     output_dir=output_dir, hippo_idx=4,
                     covariate_cols=[global_pet_col])
        pet_ratio_cols = [c + "_ratio" for c in pet_primary]
        for c, rc in zip(pet_primary, pet_ratio_cols):
            df_pet[rc] = df_pet[c] / df_pet[global_pet_col]
        run_analysis(df_pet, pet_ratio_cols, label="PET_sensitivity_global_ratio",
                     output_dir=output_dir, hippo_idx=4)

    # ================================================================
    # SENSITIVITY: excluding the two CHR participants with an imputed V_T value
    # ================================================================
    if EXCLUDE_IMPUTED_SUBJECT_IDS:
        df_noimp = df_full.drop(index=EXCLUDE_IMPUTED_SUBJECT_IDS, errors="ignore")
        print(f"[info] excluded {len(df_full) - len(df_noimp)} imputed participants")
        run_analysis(df_noimp, pet_primary, label="PET_sensitivity_no_imputed",
                     output_dir=output_dir, hippo_idx=4)
        # (no rCBF counterpart: nothing was imputed in the ASL data, so excluding these
        #  participants from the rCBF analysis would only be a two-participant power loss)
    else:
        print("[skip] imputed participants not found in the sheet - sensitivity analysis not run.")

    # ================================================================
    # SENSITIVITY: HC reference restricted to non-Asian HC,
    # and ethnicity + IQ as additional covariates. Requires ETHNICITY_COL and
    # IQ_COL (CONFIG). Ethnicity is coded Asian = 1, other = 0 for the covariate.
    # ================================================================
    if ETHNICITY_COL in df_full.columns:
        is_asian = df_full[ETHNICITY_COL].astype(str).str.strip().str.lower().eq(ASIAN_LABEL.lower())
        df_nonasian_ref = df_full[~((df_full["group"] == 0) & is_asian)]
        n_hc_left = int((df_nonasian_ref["group"] == 0).sum())
        print(f"[info] non-Asian HC reference: {n_hc_left} HC remain")
        run_analysis(df_nonasian_ref, pet_primary, label="PET_sensitivity_nonasian_ref",
                     output_dir=output_dir, hippo_idx=4)
        run_analysis(df_nonasian_ref, asl_primary, label="CBF_sensitivity_nonasian_ref",
                     output_dir=output_dir, hippo_idx=4,
                     covariate_cols=["global_cbf"])
        df_eth = df_full.copy()
        df_eth["ethnicity_asian"] = is_asian.astype(float)
        eth_covs = ["ethnicity_asian"] + ([IQ_COL] if IQ_COL in df_eth.columns else [])
        run_analysis(df_eth, pet_primary, label="PET_sensitivity_ethnicity_iq_cov",
                     output_dir=output_dir, hippo_idx=4, covariate_cols=eth_covs)
        run_analysis(df_eth, asl_primary, label="CBF_sensitivity_ethnicity_iq_cov",
                     output_dir=output_dir, hippo_idx=4,
                     covariate_cols=["global_cbf"] + eth_covs)
    else:
        print(f"[skip] '{ETHNICITY_COL}' column not found - ethnicity sensitivity not run.")

    # ================================================================
    # SENSITIVITY: partial-volume effects, two analyses.
    # (a) Per-ROI volume adjustment: each regional value is residualised on the
    #     log of its own MAGeT label volume (regression fitted in HC, applied to
    #     all groups), then the full pipeline is rerun. Requires <roi>_gmvol
    #     columns (label voxel count x voxel volume, mm^3).
    # (b) Adjacent-edge exclusion: the edges between spatially adjacent regions,
    #     where spill-in can induce covariance, are removed from the network and
    #     hippocampal means. Needs no extra data.
    # ================================================================
    ADJACENT_EDGES = [("hippocampus", "amygdala"),
                      ("nucleus_accumbens", "associative_striatum"),
                      ("globus_pallidus", "associative_striatum"),
                      ("globus_pallidus", "nucleus_accumbens")]

    def residualise_on_volume(df_in, roi_cols, suffix):
        """Return a copy with each ROI value replaced by its residual from a
        regression on log(volume), fitted in HC. Adds <roi>_volres columns and
        returns their names. ROIs without a volume column are left unchanged."""
        d = df_in.copy(); out_cols = []
        hc_mask = d["group"] == 0
        for c in roi_cols:
            vcol = c.replace(suffix, "_gmvol")
            if vcol not in d.columns or d[vcol].isna().all():
                out_cols.append(c); continue
            lv = np.log(d[vcol].astype(float))
            ok = hc_mask & d[c].notna() & lv.notna()
            b = np.polyfit(lv[ok], d.loc[ok, c].astype(float), 1)
            d[c + "_volres"] = d[c].astype(float) - (b[0] * lv + b[1]) + d.loc[ok, c].mean()
            out_cols.append(c + "_volres")
        return d, out_cols

    vol_cols_present = [c for c in df_full.columns if c.endswith("_gmvol")]
    if vol_cols_present:
        print(f"[info] ROI volumes found: {vol_cols_present}")
        # ROI value vs own volume
        diag = []
        for c in pet_primary + asl_primary:
            vcol = c.replace("_pet", "_gmvol").replace("_asl", "_gmvol")
            if vcol in df_full.columns:
                ok = df_full[[c, vcol]].dropna()
                r, pv = stats.spearmanr(ok[c], ok[vcol])
                diag.append({"measure": c, "volume": vcol, "n": len(ok), "spearman_r": r, "p": pv})
        pd.DataFrame(diag).to_csv(f"{output_dir}roi_volume_value_correlations.csv", index=False)
        print("+ Saved roi_volume_value_correlations.csv")
        df_v, pet_vr = residualise_on_volume(df_full, pet_primary, "_pet")
        df_v, asl_vr = residualise_on_volume(df_v, asl_primary, "_asl")
        run_analysis(df_v, pet_vr, label="PET_sensitivity_roivol_adjusted",
                     output_dir=output_dir, hippo_idx=4)
        run_analysis(df_v, asl_vr, label="CBF_sensitivity_roivol_adjusted",
                     output_dir=output_dir, hippo_idx=4, covariate_cols=["global_cbf"])
    else:
        print("[skip] no '*_gmvol' columns in the sheet - ROI volume adjustment not run.")

    # (b) adjacent-edge exclusion: recompute network / hippocampal means from the
    #     exported subject-level 3-D deviation matrices written by run_analysis.
    def adjacent_edge_exclusion(label, roi_cols, suffix):
        try:
            subj = pd.read_csv(f"{output_dir}subject_level_metrics_{label}.csv")
            Z = np.load(f"{output_dir}individual_deviation_matrices_{label}.npy")
        except FileNotFoundError:
            print(f"[warn] deviation matrices for {label} not found; adjacent-edge exclusion skipped"); return
        names = [c.replace(suffix, "") for c in roi_cols]
        idx = {n: i for i, n in enumerate(names)}
        mask = np.ones((len(names), len(names)), bool)
        for a, b in ADJACENT_EDGES:
            if a in idx and b in idx:
                mask[idx[a], idx[b]] = mask[idx[b], idx[a]] = False
        tri = np.tril(np.ones_like(mask), -1).astype(bool) & mask
        hrow = idx["hippocampus"]; hmask = mask[hrow].copy(); hmask[hrow] = False
        rows = []
        for k in range(Z.shape[2]):
            m = Z[:, :, k]
            rows.append({"subject_id": subj.loc[k, "subject_id"], "group": subj.loc[k, "group"],
                         "network_mean_absZ": np.abs(m[tri]).mean(), "network_mean_signedZ": m[tri].mean(),
                         "hippo_mean_absZ": np.abs(m[hrow, hmask]).mean(), "hippo_mean_signedZ": m[hrow, hmask].mean()})
        out = pd.DataFrame(rows)
        out.to_csv(f"{output_dir}subject_level_metrics_{label}_no_adjacent_edges.csv", index=False)
        res = []
        for grp in ["CHR", "FEP"]:
            hcv = out[out["group"] == "HC"]; gv = out[out["group"] == grp]
            raw = []
            for metric, direction in [("network_mean_absZ", "greater"), ("network_mean_signedZ", "less"),
                                      ("hippo_mean_absZ", "greater"), ("hippo_mean_signedZ", "less")]:
                a, b = (hcv[metric].values, gv[metric].values) if direction == "greater" else (gv[metric].values, hcv[metric].values)
                obs, p1, p2, _ = permutation_test_one_tailed(a, b, N_PERMUTATIONS, RANDOM_SEED)
                raw.append((metric, obs if direction == "greater" else -obs, p1, p2))
            pf = multipletests([r[2] for r in raw], method="fdr_bh")[1]
            for (metric, obs, p1, p2), f in zip(raw, pf):
                res.append({"comparison": f"{grp}_vs_HC", "metric": metric, "diff_group_minus_HC": obs,
                            "p_perm_one_tailed": p1, "p_fdr": f, "p_two_tailed": p2})
        res = pd.DataFrame(res)
        res.to_csv(f"{output_dir}summary_statistics_{label}_no_adjacent_edges.csv", index=False)
        print(f"\nADJACENT-EDGE EXCLUSION [{label}] (edges removed: {ADJACENT_EDGES})")
        print(res.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    adjacent_edge_exclusion("PET", pet_primary, "_pet")
    adjacent_edge_exclusion("CBF", asl_primary, "_asl")

    # ================================================================
    # SENSITIVITY: current substance use (0/1 flags) as additional covariates. Only
    # flags with at least 3 users and 3 non-users in HC can be entered.
    # ================================================================
    sub_present = [c for c in SUBSTANCE_COVARIATES if c in df_full.columns]
    if sub_present:
        hc_ref = df_full[df_full["group"] == 0]
        usable = [c for c in sub_present if hc_ref[c].notna().sum() >= 10
                  and (hc_ref[c] == 1).sum() >= 3 and (hc_ref[c] == 0).sum() >= 3]
        skipped = [c for c in sub_present if c not in usable]
        if skipped:
            print(f"[info] substance flags with too little variation in HC to enter as covariates: {skipped}")
        if usable:
            print(f"[info] substance covariates entered: {usable}")
            run_analysis(df_full, pet_primary, label="PET_sensitivity_substance_cov",
                         output_dir=output_dir, hippo_idx=4, covariate_cols=usable)
            run_analysis(df_full, asl_primary, label="CBF_sensitivity_substance_cov",
                         output_dir=output_dir, hippo_idx=4, covariate_cols=["global_cbf"] + usable)
    else:
        print("[skip] no substance-use columns in the sheet - substance covariate run not run.")

    # ================================================================
    # SENSITIVITY: precision of the V_T fits. %SE is derived in load_data() from
    # <roi>_pet_sd / <roi>_pet. A 10% threshold leaves too few participants with a
    # complete set of eight regions, so two list-wise variants are run: participants
    # with any regional %SE above 20%, and above 50% (gross fit failures), removed.
    # ================================================================
    PCTSE_RELAXED_THRESHOLD = 20.0
    PCTSE_GROSS_THRESHOLD = 50.0
    pctse_cols = {c: c.replace("_pet", PET_PCT_SE_COLS_SUFFIX) for c in pet_primary}
    present = {roi: sec for roi, sec in pctse_cols.items() if sec in df_full.columns}
    if present:
        missing_se = [r for r in pet_primary if r not in present]
        if missing_se:
            print(f"[info] %SE not available for {missing_se}; these ROIs are not screened")
        def screen(th):
            # a V_T without a %SE cannot be checked, so it counts as failing the screen
            return {roi: (df_full[sec] > th) | (df_full[sec].isna() & df_full[roi].notna())
                    for roi, sec in present.items()}
        _no_se = pd.concat({roi: df_full[sec].isna() & df_full[roi].notna() for roi, sec in present.items()}, axis=1).any(axis=1)
        if _no_se.any():
            print(f"[info] V_T without %SE (treated as failing the %SE screens): "
                  f"{df_full.loc[_no_se, SUBJECT_ID_COL].tolist() if SUBJECT_ID_COL in df_full.columns else int(_no_se.sum())}")
        for th in (PET_PCT_SE_THRESHOLD, PCTSE_RELAXED_THRESHOLD, PCTSE_GROSS_THRESHOLD):
            f = screen(th)
            print(f"%SE screen (> {th:.0f}%): " + ", ".join(
                f"{r.replace('_pet','')} {int(v.sum())}/{int(df_full[present[r]].notna().sum())}" for r, v in f.items()))
        # per-region summary of %SE
        pd.DataFrame([{"roi": r.replace("_pet", ""), "n": int(df_full[sec].notna().sum()),
                       "median_pctse": df_full[sec].median(),
                       "n_gt_10": int((df_full[sec] > PET_PCT_SE_THRESHOLD).sum()),
                       "n_gt_20": int((df_full[sec] > PCTSE_RELAXED_THRESHOLD).sum()),
                       "n_gt_50": int((df_full[sec] > PCTSE_GROSS_THRESHOLD).sum())}
                      for r, sec in present.items()]).to_csv(f"{output_dir}vt_pctse_summary.csv", index=False)
        print("+ Saved vt_pctse_summary.csv")
        # strict 10% threshold: participants with all eight regional V_T present and %SE <= 10%
        _ok10 = ~pd.concat(screen(PET_PCT_SE_THRESHOLD), axis=1).any(axis=1) & df_full[list(present)].notna().all(axis=1)
        _gn = {0: "HC", 1: "CHR-P", 2: "FEP"}
        _by = df_full.loc[_ok10, "group"].map(_gn).value_counts()
        print(f"[info] %SE <= {PET_PCT_SE_THRESHOLD:.0f}% in all eight regions: {int(_ok10.sum())} of "
              f"{int(df_full[list(present)].notna().all(axis=1).sum())} participants ("
              + ", ".join(f"{g} {int(_by.get(g, 0))}" for g in _gn.values())
              + ") - too few for an 8 x 8 reference network, so this threshold is not analysed.")
        # any regional %SE > 20%
        fail20 = screen(PCTSE_RELAXED_THRESHOLD)
        df_se3 = df_full.copy()
        for roi, bad in fail20.items(): df_se3.loc[bad, roi] = np.nan
        run_analysis(df_se3, pet_primary, label="PET_sensitivity_pctse_excluded_20pct",
                     output_dir=output_dir, hippo_idx=4)
        # any regional %SE > 50%
        gross = pd.concat(screen(PCTSE_GROSS_THRESHOLD), axis=1).any(axis=1)
        print(f"[info] gross-failure variant: {int(gross.sum())} participants with any ROI %SE > "
              f"{PCTSE_GROSS_THRESHOLD:.0f}% removed ({df_full.loc[gross, SUBJECT_ID_COL].tolist() if SUBJECT_ID_COL in df_full.columns else int(gross.sum())})")
        run_analysis(df_full[~gross], pet_primary, label="PET_sensitivity_pctse_gross_failures_removed",
                     output_dir=output_dir, hippo_idx=4)
    else:
        print("[skip] no '<roi>_pet_sd' columns in the sheet - %SE exclusion not run.")

    # ================================================================
    # SENSITIVITY: the same pipeline on CIC-atlas analogues of the eight ROIs
    # ================================================================
    if all(c in df_full.columns for c in LUKOW_ANALOGUE_COLS):
        run_analysis(df_full, LUKOW_ANALOGUE_COLS, label="PET_cic_atlas_8ROI",
                     output_dir=output_dir, hippo_idx=4)
    else:
        print(f"[skip] CIC-atlas columns missing ({[c for c in LUKOW_ANALOGUE_COLS if c not in df_full.columns]}) - CIC-atlas analysis not run.")

    print("\n" + "="*60)
    print("ALL COVARIANCE ANALYSES COMPLETE")
    print("="*60)
    print(f"[covariance] done in {time.time()-_t0:.0f} s")

# ============================================================================
# SECTION: MEDICATION SENSITIVITY (Supp. Fig. 3)  [medication]
# ============================================================================
if _run_section("medication"):
    print("\n" + "#"*76 + f"\n# MEDICATION SENSITIVITY (Supp. Fig. 3)\n" + "#"*76)
    _t0 = time.time()
    for _f in ("subject_level_metrics_CBF.csv", "subject_level_metrics_PET.csv"):
        _need(os.path.join(OUTPUT_DIR, _f), "medication")
    """
    Medication sensitivity analysis for covariance perturbation scores
    (Supplementary Figure 3). Approach: unmedicated CHR subgroup vs full HC
    reference; perturbation scores are read from subject_level_metrics_*.csv
    written by the covariance section, so the HC reference is identical.

    Signed-Z metrics are tested in the hypothesised direction (CHR < HC) and |Z|
    metrics as CHR > HC; p = (b + 1)/(B + 1); BH-FDR across the four metrics within
    each comparison. Medication coding ("Medication" column): "no", "none", "n",
    "0", "no medication" or "nil" -> unmedicated; any other entry -> medicated;
    NA -> unknown (written to medication_coding.csv).

    """

    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    import seaborn as sns
    from scipy import stats
    import os

    sns.set_theme(style="white", context="talk")
    plt.rcParams['svg.fonttype'] = 'none'

    COL_HC    = "#85C1E9"
    COL_CHR   = "#F7DC6F"
    COL_UNMED = "#82E0AA"

    from statsmodels.stats.multitest import multipletests
    output_dir = OUTPUT_DIR

    # (column, name, primary, hypothesised direction: "greater" = CHR > HC,
    #  "less" = CHR < HC); signed metrics are "less".
    METRICS = [
        ("network_mean_signedZ", "Network Signed Z",     True,  "less"),
        ("hippo_mean_signedZ",   "Hippocampal Signed Z", True,  "less"),
        ("network_mean_absZ",    "Network |Z|",          False, "greater"),
        ("hippo_mean_absZ",      "Hippocampal |Z|",      False, "greater"),
    ]
    # N_PERMUTATIONS and RANDOM_SEED come from CONFIG

    # ================================================================
    # MEDICATION CODING
    # ================================================================
    def code_medication(df):
        def _code(val):
            if pd.isna(val):
                return np.nan
            s = str(val).strip().lower()
            if s in ("na", "nan", ""):
                return np.nan
            if s in ("no", "none", "n", "0", "no medication", "nil"):
                return 0.0
            return 1.0
        df = df.copy()
        df["medicated"] = df["Medication"].apply(_code)
        _vals = sorted(set(df.loc[df["medicated"] == 1, "Medication"].astype(str).str.strip()))
        print(f"[check] Medication values coded as medicated: {_vals}")
        return df

    # ================================================================
    # PERMUTATION TEST (one-tailed, group2 > group1)
    # ================================================================
    def permutation_test(group1, group2, n_perm=10000, seed=42):
        """One-tailed test of mean(group2) - mean(group1) > 0.
        p = (b+1)/(B+1); also returns the two-tailed p."""
        np.random.seed(seed)
        obs = np.mean(group2) - np.mean(group1)
        combined = np.concatenate([group1, group2])
        n1 = len(group1)
        nulls = np.array([
            np.mean(combined[p[n1:]]) - np.mean(combined[p[:n1]])
            for p in (np.random.permutation(len(combined)) for _ in range(n_perm))
        ])
        p_one = (np.sum(nulls >= obs) + 1) / (n_perm + 1)
        p_two = (np.sum(np.abs(nulls) >= np.abs(obs)) + 1) / (n_perm + 1)
        return obs, p_one, p_two

    def directed_test(hc_vals, chr_vals, direction):
        """Orient the one-tailed test to the a-priori hypothesis.
        'greater': CHR > HC  -> permutation_test(hc, chr)
        'less'   : CHR < HC  -> permutation_test(chr, hc)  (as in the covariance section)
        Returns obs (always CHR - HC), p_one, p_two."""
        if direction == "greater":
            obs, p1, p2 = permutation_test(hc_vals, chr_vals, N_PERMUTATIONS, RANDOM_SEED)
            return obs, p1, p2
        obs, p1, p2 = permutation_test(chr_vals, hc_vals, N_PERMUTATIONS, RANDOM_SEED)
        return -obs, p1, p2

    # ================================================================
    # JITTERED SCATTER OVERLAY
    # ================================================================
    def add_jitter_scatter(ax, x_center, values, color, width=0.25, seed=0):
        rng = np.random.default_rng(seed)
        jitter = rng.uniform(-width * 0.35, width * 0.35, len(values))
        ax.scatter(x_center + jitter, values,
                   c=color, s=25, alpha=0.6,
                   edgecolors='black', linewidth=0.3, zorder=3)

    # ================================================================
    # BRACKET HELPERS
    # ================================================================
    def add_pval_bracket(ax, x_left, x_right, y_bot, pval, color='black'):
        y_top = y_bot + 0.02
        ax.plot([x_left, x_left, x_right, x_right],
                [y_bot, y_top, y_top, y_bot],
                color=color, linewidth=1.5)
        ax.text((x_left + x_right) / 2, y_top + 0.01,
                f'p$_{{FDR}}$={pval:.3f}' if pval >= 0.001 else 'p$_{FDR}$<0.001',
                ha='center', va='bottom', fontsize=14.0, fontweight='bold',
                color=color)

    # ================================================================
    # LOAD DATA
    # ================================================================
    df_raw  = code_medication(load_data())
    med_map = df_raw["medicated"].to_dict()
    df_raw[["group", "Medication", "medicated"]].to_csv(
        f"{output_dir}medication_coding.csv", index=True, index_label="subject_id")
    print("+ Saved medication_coding.csv (check n medicated vs Table 1 / supplement)")

    print("Medication breakdown:")
    for grp_code, grp_name in [(0, "HC"), (1, "CHR"), (2, "FEP")]:
        sub     = df_raw[df_raw["group"] == grp_code]
        n_med   = (sub["medicated"] == 1).sum()
        n_unmed = (sub["medicated"] == 0).sum()
        n_na    = sub["medicated"].isna().sum()
        print(f"  {grp_name}: {len(sub)} total | "
              f"{n_med} medicated | {n_unmed} unmedicated | {n_na} unknown")

    # ================================================================
    # MAIN SENSITIVITY FUNCTION
    # ================================================================
    def run_medication_sensitivity(metrics_label):
        print(f"\n{'='*60}")
        print(f"MEDICATION SENSITIVITY: {metrics_label}")
        print(f"{'='*60}")

        DISPLAY_LABELS = {
            "PET": r"α5-GABA$_{A}$R",
            "CBF": "rCBF",
        }
        display_label = DISPLAY_LABELS.get(metrics_label, metrics_label)

        df_metrics = pd.read_csv(
            f"{output_dir}subject_level_metrics_{metrics_label}.csv")
        df_metrics["medicated"] = df_metrics["subject_id"].map(med_map)

        hc_df     = df_metrics[df_metrics["group"] == "HC"]
        chr_df    = df_metrics[df_metrics["group"] == "CHR"]
        chr_unmed = chr_df[chr_df["medicated"] == 0]

        print(f"\nCHR: {len(chr_df)} total | "
              f"{int((chr_df['medicated']==1).sum())} medicated | "
              f"{len(chr_unmed)} unmedicated | "
              f"{chr_df['medicated'].isna().sum()} unknown")

        # ---- Run permutation tests ----
        results = []
        pvals = {}
        for tag, sub_df in [("full", chr_df), ("unmed", chr_unmed)]:
            print(f"\n--- {'Full' if tag=='full' else 'Unmedicated'} CHR (n={len(sub_df)}) vs HC (n={len(hc_df)}) ---")
            raw, two, obs_d = [], [], []
            for col, name, is_primary, direction in METRICS:
                obs, p1, p2 = directed_test(hc_df[col].values, sub_df[col].values, direction)
                raw.append(p1); two.append(p2); obs_d.append(obs)
            _, p_fdr, _, _ = multipletests(raw, method="fdr_bh")
            for (col, name, is_primary, direction), obs, p1, p2, pf in zip(
                    METRICS, obs_d, raw, two, p_fdr):
                print(f"  {name:22s} CHR-HC={obs:+.4f}  H1:CHR {'<' if direction=='less' else '>'} HC"
                      f"  p={p1:.4f}  p_FDR={pf:.4f}  p_2tail={p2:.4f}"
                      f"{'  *PRIMARY*' if is_primary else ''}")
                pvals[f"{tag}_{col}"] = pf          # figures annotate p_FDR
                results.append({
                    "analysis":   metrics_label,
                    "comparison": f"{tag}_CHR_vs_HC",
                    "metric":     name,
                    "primary":    is_primary,
                    "direction":  direction,
                    "n_CHR":      len(sub_df),
                    "n_HC":       len(hc_df),
                    "obs_diff_CHR_minus_HC": obs,
                    "p_perm_one_tailed": p1,
                    "p_fdr":      pf,
                    "p_two_tailed": p2,
                })

        return results, pvals, hc_df, chr_df, chr_unmed

    # ================================================================
    # RUN AND COLLECT
    # ================================================================
    all_results = []
    plot_data   = {}

    for label in ["CBF", "PET"]:
        res, pvals, hc_df, chr_df, chr_unmed = run_medication_sensitivity(label)
        all_results.extend(res)
        plot_data[label] = {
            "pvals":     pvals,
            "hc_df":     hc_df,
            "chr_df":    chr_df,
            "chr_unmed": chr_unmed,
        }

    pd.DataFrame(all_results).to_csv(
        f"{output_dir}medication_sensitivity_results.csv", index=False)
    print(f"\n+ Saved medication_sensitivity_results.csv")

    # ================================================================
    # COMBINED FIGURE: 2 rows (rCBF, α5) x 2 cols (network, hippocampal)
    # ================================================================
    DISPLAY_LABELS = {
        "PET": r"α5-GABA$_{A}$R",
        "CBF": "rCBF",
    }

    width   = 0.25
    offsets = {'HC': -width, 'CHR': 0, 'UNMED': width}

    metrics_net  = ['network_mean_absZ',  'network_mean_signedZ']
    metrics_hipp = ['hippo_mean_absZ',    'hippo_mean_signedZ']
    metric_labels_net  = ['Network |Z|\n(Magnitude)',      'Network Signed Z\n(Direction)']
    metric_labels_hipp = ['Hippocampal |Z|\n(Magnitude)', 'Hippocampal Signed Z\n(Direction)']

    def group_stats(df_group, keys):
        means = [df_group[k].mean() for k in keys]
        sems  = [df_group[k].std(ddof=1) / np.sqrt(len(df_group)) for k in keys]
        return means, sems

    fig, axes = plt.subplots(2, 2, figsize=(22, 14))

    panel_labels = [['A', 'B'], ['C', 'D']]
    modality_order = ["CBF", "PET"]  # rCBF top row, α5 bottom row

    for row_idx, label in enumerate(modality_order):
        display_label = DISPLAY_LABELS[label]
        d      = plot_data[label]
        pvals  = d["pvals"]
        hc_df     = d["hc_df"]
        chr_df    = d["chr_df"]
        chr_unmed = d["chr_unmed"]

        hc_net_means,    hc_net_sems    = group_stats(hc_df,     metrics_net)
        chr_net_means,   chr_net_sems   = group_stats(chr_df,    metrics_net)
        unmed_net_means, unmed_net_sems = group_stats(chr_unmed, metrics_net)

        hc_hipp_means,    hc_hipp_sems    = group_stats(hc_df,     metrics_hipp)
        chr_hipp_means,   chr_hipp_sems   = group_stats(chr_df,    metrics_hipp)
        unmed_hipp_means, unmed_hipp_sems = group_stats(chr_unmed, metrics_hipp)

        # ---- Network panel (left column) ----
        ax_net = axes[row_idx, 0]
        for i, key in enumerate(metrics_net):
            ax_net.bar(i + offsets['HC'], hc_net_means[i], width,
                       yerr=hc_net_sems[i], color=COL_HC,
                       capsize=4, error_kw={'linewidth': 1.5}, zorder=2,
                       edgecolor='black', linewidth=0.5,
                       label='HC' if i == 0 else '')
            add_jitter_scatter(ax_net, i + offsets['HC'],
                               hc_df[key].values, COL_HC, width)
            ax_net.bar(i + offsets['CHR'], chr_net_means[i], width,
                       yerr=chr_net_sems[i], color=COL_CHR,
                       capsize=4, error_kw={'linewidth': 1.5}, zorder=2,
                       edgecolor='black', linewidth=0.5,
                       label='CHR (all)' if i == 0 else '')
            add_jitter_scatter(ax_net, i + offsets['CHR'],
                               chr_df[key].values, COL_CHR, width)
            ax_net.bar(i + offsets['UNMED'], unmed_net_means[i], width,
                       yerr=unmed_net_sems[i], color=COL_UNMED,
                       capsize=4, error_kw={'linewidth': 1.5}, zorder=2,
                       edgecolor='black', linewidth=0.5,
                       label='CHR (unmedicated)' if i == 0 else '')
            add_jitter_scatter(ax_net, i + offsets['UNMED'],
                               chr_unmed[key].values, COL_UNMED, width)

        ax_net.axhline(0, color='black', linewidth=1, linestyle='--', alpha=0.5)
        ax_net.set_ylabel('Mean covariance perturbation (ΔZ)',
                          fontsize=17.0, fontweight='bold')
        ax_net.set_xticks(np.arange(len(metrics_net)))
        ax_net.set_xticklabels(metric_labels_net, fontsize=15.0)
        ax_net.legend(fontsize=13.0, loc='best')
        ax_net.set_title(
            f'{panel_labels[row_idx][0]}. Network-wide [{display_label}]',
            fontsize=17.0, fontweight='bold', pad=10, loc='left')
        sns.despine(ax=ax_net)

        # Brackets: full CHR vs HC
        net_pvals_full  = [pvals[f"full_{k}"] for k in metrics_net]
        net_pvals_unmed = [pvals[f"unmed_{k}"] for k in metrics_net]
        for i, pval in enumerate(net_pvals_full):
            y_max = max(abs(hc_net_means[i]) + hc_net_sems[i],
                        abs(chr_net_means[i]) + chr_net_sems[i])
            add_pval_bracket(ax_net, i + offsets['HC'], i + offsets['CHR'],
                             y_max + 0.09, pval, color='black')
        # Brackets: unmedicated CHR vs HC
        for i, pval in enumerate(net_pvals_unmed):
            y_max = max(abs(hc_net_means[i]) + hc_net_sems[i],
                        abs(chr_net_means[i]) + chr_net_sems[i],
                        abs(unmed_net_means[i]) + unmed_net_sems[i])
            add_pval_bracket(ax_net, i + offsets['HC'], i + offsets['UNMED'],
                             y_max + 0.22, pval, color='#2E8B57')

        # ---- Hippocampal panel (right column) ----
        ax_hipp = axes[row_idx, 1]
        for i, key in enumerate(metrics_hipp):
            ax_hipp.bar(i + offsets['HC'], hc_hipp_means[i], width,
                        yerr=hc_hipp_sems[i], color=COL_HC,
                        capsize=4, error_kw={'linewidth': 1.5}, zorder=2,
                        edgecolor='black', linewidth=0.5,
                        label='HC' if i == 0 else '')
            add_jitter_scatter(ax_hipp, i + offsets['HC'],
                               hc_df[key].values, COL_HC, width)
            ax_hipp.bar(i + offsets['CHR'], chr_hipp_means[i], width,
                        yerr=chr_hipp_sems[i], color=COL_CHR,
                        capsize=4, error_kw={'linewidth': 1.5}, zorder=2,
                        edgecolor='black', linewidth=0.5,
                        label='CHR (all)' if i == 0 else '')
            add_jitter_scatter(ax_hipp, i + offsets['CHR'],
                               chr_df[key].values, COL_CHR, width)
            ax_hipp.bar(i + offsets['UNMED'], unmed_hipp_means[i], width,
                        yerr=unmed_hipp_sems[i], color=COL_UNMED,
                        capsize=4, error_kw={'linewidth': 1.5}, zorder=2,
                        edgecolor='black', linewidth=0.5,
                        label='CHR (unmedicated)' if i == 0 else '')
            add_jitter_scatter(ax_hipp, i + offsets['UNMED'],
                               chr_unmed[key].values, COL_UNMED, width)

        ax_hipp.axhline(0, color='black', linewidth=1, linestyle='--', alpha=0.5)
        ax_hipp.set_ylabel('Mean covariance perturbation (ΔZ)',
                           fontsize=17.0, fontweight='bold')
        ax_hipp.set_xticks(np.arange(len(metrics_hipp)))
        ax_hipp.set_xticklabels(metric_labels_hipp, fontsize=15.0)
        ax_hipp.legend(fontsize=13.0, loc='best')
        ax_hipp.set_title(
            f'{panel_labels[row_idx][1]}. Hippocampal [{display_label}]',
            fontsize=17.0, fontweight='bold', pad=10, loc='left')
        sns.despine(ax=ax_hipp)

        # Brackets: full CHR vs HC
        hipp_pvals_full  = [pvals[f"full_{k}"] for k in metrics_hipp]
        hipp_pvals_unmed = [pvals[f"unmed_{k}"] for k in metrics_hipp]
        for i, pval in enumerate(hipp_pvals_full):
            y_max = max(abs(hc_hipp_means[i]) + hc_hipp_sems[i],
                        abs(chr_hipp_means[i]) + chr_hipp_sems[i])
            add_pval_bracket(ax_hipp, i + offsets['HC'], i + offsets['CHR'],
                             y_max + 0.09, pval, color='black')
        # Brackets: unmedicated CHR vs HC
        for i, pval in enumerate(hipp_pvals_unmed):
            y_max = max(abs(hc_hipp_means[i]) + hc_hipp_sems[i],
                        abs(chr_hipp_means[i]) + chr_hipp_sems[i],
                        abs(unmed_hipp_means[i]) + unmed_hipp_sems[i])
            add_pval_bracket(ax_hipp, i + offsets['HC'], i + offsets['UNMED'],
                             y_max + 0.22, pval, color='#2E8B57')

    plt.tight_layout(h_pad=3.0)
    fig.savefig(f"{output_dir}figure_medication_sensitivity_combined.svg",
                dpi=300, bbox_inches='tight')
    print(f"\n+ Saved figure_medication_sensitivity_combined.svg -> publication/{pubname('figure_medication_sensitivity_combined.svg')}")
    plt.show()

    print("\n" + "="*60)
    print("COMPLETE")
    print("="*60)
    print(f"[medication] done in {time.time()-_t0:.0f} s")

# ============================================================================
# SECTION: MODALITY COMPARISON (rCBF vs alpha5 deviation scores)  [modality]
# ============================================================================
if _run_section("modality"):
    print("\n" + "#"*76 + f"\n# MODALITY COMPARISON (rCBF vs alpha5 deviation scores)\n" + "#"*76)
    _t0 = time.time()
    for _f in ("subject_level_metrics_CBF.csv", "subject_level_metrics_PET.csv"):
        _need(os.path.join(OUTPUT_DIR, _f), "modality")
    """
    Modality comparison: PET vs CBF individual-level perturbation scores

    PRIMARY STATISTIC: Spearman's rho (rank correlation) on signed Z-scores,
    with 10,000-resample percentile bootstrap CIs and 10,000-permutation p-values.
    Absolute Z-scores reported as supplementary.

    Rationale for the change from ICC(2,1):
      ICC is a reliability statistic — it quantifies AGREEMENT between repeated
      measurements of the same quantity. rCBF and alpha5-GABA_A_R perturbation
      scores are not repeated measures of one quantity; the hypothesis is that
      they COVARY (shared mechanism), which is an association question.
      ICC(2,1) additionally assumes (i) two-way RANDOM effects, i.e. that the two
      "raters" are a random draw from a population of raters — but the two
      modalities are fixed by design; and (ii) ABSOLUTE agreement, which penalises
      systematic mean/scale differences between modalities that are expected here
      and are not evidence against a shared mechanism.
      ICC(3,1) (two-way mixed, consistency) is retained in the output CSV as a
      supplementary statistic only.
      Spearman is preferred over Pearson because the add-one-subject augmentation
      procedure yields heavy-tailed, outlier-sensitive deviation scores at these
      sample sizes, and bivariate normality is not assumed. Pearson r is retained
      in the CSV as a sensitivity check.

    Multiple comparisons: FDR (Benjamini-Hochberg) across the four metrics
    within each group, matching the correction strategy used elsewhere.

    Power: the minimum |rho| detectable with 80% power at alpha=.05 (two-tailed)
    is reported per group, so that null results are interpreted as inconclusive
    rather than as evidence of independence.

    ROI set: the eight ROIs (no putamen; nucleus accumbens included).

    Subjects missing PET data are excluded via inner merge on subject_id.
    """

    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    import seaborn as sns
    from scipy import stats
    from statsmodels.stats.multitest import multipletests
    import pingouin as pg
    import os

    sns.set_theme(style="white", context="talk")
    plt.rcParams['svg.fonttype'] = 'none'

    COL_HC  = "#85C1E9"
    COL_CHR = "#F7DC6F"
    COL_FEP = "#EC7063"
    GROUP_COLORS = {"HC": COL_HC, "CHR": COL_CHR, "FEP": COL_FEP}

    output_dir = OUTPUT_DIR

    N_PERM = N_PERMUTATIONS

    # ================================================================
    # CORE: Spearman with bootstrap CI and permutation p
    # ================================================================
    def spearman_with_ci(x, y, n_boot=N_BOOT, n_perm=N_PERM, seed=RNG_SEED):
        """
        Spearman's rho with a percentile bootstrap 95% CI (subject pairs resampled
        together) and a two-sided permutation p-value (y-labels shuffled).

        Returns dict: rho, ci_low, ci_high, p_perm, p_asym, n
        """
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        valid = ~(np.isnan(x) | np.isnan(y))
        x, y = x[valid], y[valid]
        n = len(x)

        rho, p_asym = stats.spearmanr(x, y)

        rng = np.random.default_rng(seed)

        # --- Bootstrap CI: resample subject PAIRS with replacement ---
        boot = np.empty(n_boot)
        for b in range(n_boot):
            idx = rng.integers(0, n, n)
            # degenerate resamples (all-identical ranks) yield nan; carry forward
            if len(np.unique(x[idx])) < 2 or len(np.unique(y[idx])) < 2:
                boot[b] = np.nan
            else:
                boot[b] = stats.spearmanr(x[idx], y[idx])[0]
        n_valid_boot = int(np.sum(~np.isnan(boot)))
        ci_low, ci_high = np.nanpercentile(boot, [2.5, 97.5])

        # --- Permutation p: shuffle one variable, two-sided ---
        null = np.empty(n_perm)
        for p_i in range(n_perm):
            null[p_i] = stats.spearmanr(x, rng.permutation(y))[0]
        p_perm = (np.sum(np.abs(null) >= np.abs(rho)) + 1) / (n_perm + 1)

        return {"rho": rho, "ci_low": ci_low, "ci_high": ci_high,
                "p_perm": p_perm, "p_asym": p_asym, "n": n,
                "n_valid_boot": n_valid_boot}


    def min_detectable_rho(n, power=0.80, alpha=0.05):
        """
        Smallest |rho| detectable with the specified power at the specified alpha
        (two-tailed), via the Fisher z approximation. Reported alongside null
        results so they are read as inconclusive rather than as evidence of
        independence.
        """
        if n <= 4:
            return np.nan
        z_a = stats.norm.ppf(1 - alpha / 2)
        z_b = stats.norm.ppf(power)
        return float(np.tanh((z_a + z_b) / np.sqrt(n - 3)))


    def icc31_consistency(pet_vals, cbf_vals, subject_ids):
        """
        SUPPLEMENTARY ONLY. ICC(3,1): two-way mixed effects, single measures,
        consistency. Reported in the CSV for completeness; not the primary
        statistic (see module docstring).

        NOTE: pingouin changed its Type labels and CI column name across versions
        (<=0.5.x: "ICC3" / "CI95%";  >=0.6.x: "ICC(C,1)" / "CI95"), so both are
        handled here. "ICC(C,1)" (consistency) is the McGraw & Wong name for
        ICC(3,1); "ICC(A,1)" (absolute agreement) is ICC(2,1), i.e. the statistic
        previously reported.
        """
        df_long = pd.DataFrame({
            "subject": np.tile(subject_ids, 2),
            "rater":   ["PET"] * len(pet_vals) + ["CBF"] * len(cbf_vals),
            "score":   np.concatenate([pet_vals, cbf_vals]),
        })
        icc_table = pg.intraclass_corr(
            data=df_long, targets="subject", raters="rater", ratings="score"
        )
        row = icc_table[icc_table["Type"].isin(["ICC3", "ICC(C,1)"])]
        if row.empty:
            raise ValueError(
                f"Could not find ICC(3,1) in pingouin output. "
                f"Types present: {icc_table['Type'].tolist()}")
        row = row.iloc[0]
        ci_col = "CI95%" if "CI95%" in icc_table.columns else "CI95"
        return {"ICC": row["ICC"], "CI_low": row[ci_col][0],
                "CI_high": row[ci_col][1], "pval": row["pval"]}


    # ================================================================
    # SCATTER PLOT: PET vs CBF
    # ================================================================
    def scatter_ax(ax, pet_vals, cbf_vals, groups, title, metric_label, res):
        for grp, col in GROUP_COLORS.items():
            mask = groups == grp
            if mask.sum() == 0:
                continue
            ax.scatter(pet_vals[mask], cbf_vals[mask], c=col, label=grp,
                       s=70, alpha=0.75, edgecolors='black', linewidth=0.5)

        # Theil-Sen line: rank-consistent, robust monotone fit for visualisation
        # (an OLS line would not correspond to the rank statistic being reported)
        slope, intercept, _, _ = stats.theilslopes(cbf_vals, pet_vals)
        x_line = np.linspace(pet_vals.min(), pet_vals.max(), 100)
        ax.plot(x_line, intercept + slope * x_line, 'k-', linewidth=1.5)

        # NOTE: identity line removed — it visualised absolute agreement, which is
        # no longer the quantity being tested.

        p_str  = (f"p={res['p_perm']:.3f}" if res['p_perm'] >= 0.001
                  else 'p<0.001')
        fdr_str = (f"FDR={res['p_fdr']:.3f}" if res['p_fdr'] >= 0.001
                   else 'FDR<0.001')
        sig = "*" if res['p_fdr'] < 0.05 else ""
        ax.text(0.05, 0.95,
                f"$\\rho$ = {res['rho']:+.3f} "
                f"[{res['ci_low']:+.3f}, {res['ci_high']:+.3f}]\n"
                f"{p_str} ({fdr_str}){sig}",
                transform=ax.transAxes, fontsize=11, va='top',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))

        ax.set_xlabel(r'$\alpha$5-GABA$_A$R' + f' ({metric_label})',
                      fontsize=13, fontweight='bold')
        ax.set_ylabel(f'rCBF ({metric_label})', fontsize=13, fontweight='bold')
        ax.set_title(title, fontsize=13, fontweight='bold', loc='left', pad=10,
                     wrap=True)
        ax.legend(fontsize=11)
        sns.despine(ax=ax)


    # ================================================================
    # FOREST PLOT: rho estimates with bootstrap CIs
    # ================================================================
    def make_forest_figure(results_rows, comparison_label):
        """
        Effect-size figure: Spearman rho with 95% bootstrap CI for every
        metric x group, with the 80%-power detectable effect shaded. Makes the
        width of the CIs — and therefore the inconclusiveness of the nulls —
        visible, as required when CIs must accompany primary results.
        """
        order = ["Network Signed Z", "Hippocampal Signed Z",
                 "Network |Z|", "Hippocampal |Z|"]
        rows = []
        for grp in ["CHR", "FEP"]:
            for met in order:
                match = [r for r in results_rows
                         if r["Metric"] == met and r["Group"] == grp]
                if match:
                    rows.append(match[0])

        fig, ax = plt.subplots(figsize=(11, 8))
        ypos = np.arange(len(rows))[::-1]

        for y, r in zip(ypos, rows):
            col = GROUP_COLORS[r["Group"]]
            ax.errorbar(r["Spearman_rho"], y,
                        xerr=[[r["Spearman_rho"] - r["rho_CI_lower"]],
                              [r["rho_CI_upper"] - r["Spearman_rho"]]],
                        fmt='o', color=col, ecolor='black', elinewidth=1.4,
                        capsize=4, markersize=11, markeredgecolor='black',
                        markeredgewidth=0.6, zorder=3)

        # Shade the region of effects the study is not powered to detect
        mde_chr = rows[0]["MDE_80pct_power"] if rows else np.nan
        if np.isfinite(mde_chr):
            ax.axvspan(-mde_chr, mde_chr, color='grey', alpha=0.12, zorder=0)
            ax.text(0.0, len(rows) - 0.35,
                    f"|$\\rho$| < {mde_chr:.2f}: <80% power (CHR)",
                    ha='center', va='center', fontsize=11, color='dimgrey')

        ax.axvline(0, color='black', linewidth=1, linestyle='--', alpha=0.6,
                   zorder=1)
        ax.set_yticks(ypos)
        ax.set_yticklabels([f"{r['Metric']}\n{r['Group']} (n={r['N']})"
                            for r in rows], fontsize=12)
        ax.set_xlabel("Spearman $\\rho$ (rCBF vs " + r'$\alpha$5-GABA$_A$R' + ")",
                      fontsize=14, fontweight='bold')
        ax.set_xlim(-1, 1)
        ax.tick_params(labelsize=12)
        sns.despine(ax=ax)
        fig.tight_layout()
        fig.savefig(f"{output_dir}figure_modality_rho_forest_{comparison_label}.svg",
                    dpi=300, bbox_inches='tight')
        print(f"+ Saved figure_modality_rho_forest_{comparison_label}.svg")
        plt.show()


    # ================================================================
    # MAIN COMPARISON FUNCTION
    # ================================================================
    def run_modality_comparison(pet_label, cbf_label, comparison_label):
        print(f"\n{'='*60}")
        print(f"MODALITY COMPARISON: {comparison_label}")
        print(f"  PET file: subject_level_metrics_{pet_label}.csv")
        print(f"  CBF file: subject_level_metrics_{cbf_label}.csv")
        print(f"  Primary statistic: Spearman's rho "
              f"({N_BOOT} bootstrap CI, {N_PERM} permutation p)")
        print(f"{'='*60}")

        pet_df = pd.read_csv(f"{output_dir}subject_level_metrics_{pet_label}.csv")
        cbf_df = pd.read_csv(f"{output_dir}subject_level_metrics_{cbf_label}.csv")

        merged = pd.merge(
            pet_df, cbf_df,
            on=["subject_id", "group"],
            suffixes=("_pet", "_cbf")
        )
        print(f"Subjects in comparison (intersection): {len(merged)}")
        print(f"  (excluded {len(cbf_df) - len(merged)} subjects missing PET data)")
        print(f"  Group breakdown: {merged['group'].value_counts().to_dict()}")

        # HC excluded: their scores are derived via leave-one-out against a
        # reference built from the remaining HCs — a fundamentally different
        # estimation procedure from clinical perturbation scores.
        # Analysis restricted to CHR (primary) and FEP (exploratory).
        merged_chr = merged[merged["group"] == "CHR"]
        merged_fep = merged[merged["group"] == "FEP"]
        print(f"  Restricted to: CHR (n={len(merged_chr)}), "
              f"FEP exploratory (n={len(merged_fep)})")

        for grp_label, grp_df in [("CHR", merged_chr), ("FEP", merged_fep)]:
            mde = min_detectable_rho(len(grp_df))
            print(f"  {grp_label}: minimum |rho| detectable at 80% power, "
                  f"alpha=.05 two-tailed = {mde:.3f}")

        metrics = {
            "network_mean_signedZ": ("Network Signed Z",     "signed Z", True),
            "hippo_mean_signedZ":   ("Hippocampal Signed Z", "signed Z", True),
            "network_mean_absZ":    ("Network |Z|",          "|Z|",      False),
            "hippo_mean_absZ":      ("Hippocampal |Z|",      "|Z|",      False),
        }

        # ----------------------------------------------------------------
        # Spearman results — CHR primary, FEP exploratory
        # ----------------------------------------------------------------
        results_rows = []
        res_cache = {}
        for metric_key, (metric_name, metric_label, is_primary) in metrics.items():
            for grp_label, grp_df, is_expl in [
                    ("CHR", merged_chr, False),
                    ("FEP", merged_fep, True)]:
                pet_vals = grp_df[f"{metric_key}_pet"].values
                cbf_vals = grp_df[f"{metric_key}_cbf"].values

                res = spearman_with_ci(pet_vals, cbf_vals)
                res["metric_key"] = metric_key
                res["group"]      = grp_label
                res_cache[(metric_key, grp_label)] = res

                # Sensitivity / supplementary statistics
                r_pearson, p_pearson = stats.pearsonr(pet_vals, cbf_vals)
                icc_row = icc31_consistency(pet_vals, cbf_vals,
                                            grp_df["subject_id"].values)

                results_rows.append({
                    "Metric":            metric_name,
                    "Group":             grp_label,
                    "Exploratory":       is_expl,
                    "Primary":           is_primary,
                    "N":                 res["n"],
                    "Spearman_rho":      res["rho"],
                    "rho_CI_lower":      res["ci_low"],
                    "rho_CI_upper":      res["ci_high"],
                    "rho_p_perm":        res["p_perm"],
                    "rho_p_asymptotic":  res["p_asym"],
                    "MDE_80pct_power":   min_detectable_rho(res["n"]),
                    # sensitivity / supplementary
                    "Pearson_r":         r_pearson,
                    "Pearson_p":         p_pearson,
                    "ICC3_1_consistency":      icc_row["ICC"],
                    "ICC3_1_CI_lower":         icc_row["CI_low"],
                    "ICC3_1_CI_upper":         icc_row["CI_high"],
                    "ICC3_1_p":                icc_row["pval"],
                })

        # ---- FDR across the four metrics within each group ----
        for grp_label in ["CHR", "FEP"]:
            idx = [i for i, r in enumerate(results_rows) if r["Group"] == grp_label]
            pvals = [results_rows[i]["rho_p_perm"] for i in idx]
            _, p_fdr, _, _ = multipletests(pvals, method="fdr_bh")
            for i, pf in zip(idx, p_fdr):
                results_rows[i]["rho_p_FDR"] = pf
                key = (results_rows[i]["Metric"], grp_label)
                # push back into cache for plotting
                mk = [k for k, (nm, _, _) in metrics.items()
                      if nm == results_rows[i]["Metric"]][0]
                res_cache[(mk, grp_label)]["p_fdr"] = pf

        # ---- Console report ----
        for row in results_rows:
            expl_str = " [EXPLORATORY]" if row["Exploratory"] else ""
            tag = "[PRIMARY]" if row["Primary"] else "[SUPPLEMENTARY]"
            print(f"\n  {tag} {row['Metric']} — {row['Group']}{expl_str} "
                  f"(n={row['N']})")
            print(f"    Spearman rho = {row['Spearman_rho']:+.3f} "
                  f"[95% CI: {row['rho_CI_lower']:+.3f}, "
                  f"{row['rho_CI_upper']:+.3f}], "
                  f"p_perm={row['rho_p_perm']:.4f}, "
                  f"p_FDR={row['rho_p_FDR']:.4f}")
            print(f"    (sensitivity) Pearson r = {row['Pearson_r']:+.3f}, "
                  f"p={row['Pearson_p']:.4f}")
            print(f"    (supplementary) ICC(3,1) consistency = "
                  f"{row['ICC3_1_consistency']:+.3f} "
                  f"[{row['ICC3_1_CI_lower']:+.3f}, "
                  f"{row['ICC3_1_CI_upper']:+.3f}]")

        pd.DataFrame(results_rows).to_csv(
            f"{output_dir}modality_comparison_{comparison_label}.csv", index=False)
        print(f"\n+ Saved modality_comparison_{comparison_label}.csv")

        # ----------------------------------------------------------------
        # FIGURE 1: 2 rows x 4 cols (unchanged layout)
        # Rows: signed Z (primary), |Z| (supplementary)
        # Cols: Network CHR, Network FEP (exploratory),
        #       Hippocampal CHR, Hippocampal FEP (exploratory)
        # ----------------------------------------------------------------
        fig = plt.figure(figsize=(24, 14))
        gs  = gridspec.GridSpec(2, 4, hspace=0.6, wspace=0.4)

        row_metrics = [
            ("network_mean_signedZ", "hippo_mean_signedZ", "Signed Z"),
            ("network_mean_absZ",    "hippo_mean_absZ",    "|Z|"),
        ]

        for row_idx, (net_key, hipp_key, zlabel) in enumerate(row_metrics):
            col_idx = 0
            for key, region in [(net_key, "Network"), (hipp_key, "Hippocampal")]:
                for grp_label, grp_df in [("CHR", merged_chr), ("FEP", merged_fep)]:
                    expl_str = " (exploratory)" if grp_label == "FEP" else ""
                    pet_vals = grp_df[f"{key}_pet"].values
                    cbf_vals = grp_df[f"{key}_cbf"].values
                    res      = res_cache[(key, grp_label)]
                    n        = len(grp_df)

                    ax = fig.add_subplot(gs[row_idx, col_idx])
                    scatter_ax(
                        ax,
                        pet_vals, cbf_vals,
                        grp_df["group"].values,
                        title=f'{region} {zlabel}\n{grp_label}{expl_str} (n={n})',
                        metric_label=zlabel,
                        res=res,
                    )
                    col_idx += 1

        fig.savefig(f"{output_dir}figure_modality_comparison_{comparison_label}.svg",
                    dpi=300, bbox_inches='tight')
        print(f"+ Saved figure_modality_comparison_{comparison_label}.svg")
        plt.show()

        # ----------------------------------------------------------------
        # FIGURE 2: forest plot of rho with bootstrap CIs
        # ----------------------------------------------------------------
        make_forest_figure(results_rows, comparison_label)

        return pd.DataFrame(results_rows)


    # ================================================================
    # RUN COMPARISON
    # ================================================================
    results_primary = run_modality_comparison(
        pet_label="PET",
        cbf_label="CBF",
        comparison_label="primary_8ROI"
    )

    print("\n" + "="*60)
    print("MODALITY COMPARISON COMPLETE")
    print("="*60)
    print("\nGenerated files:")
    print("  modality_comparison_primary_8ROI.csv")
    print("  figure_modality_comparison_primary_8ROI.svg")
    print("  figure_modality_rho_forest_primary_8ROI.svg")
    print(f"[modality] done in {time.time()-_t0:.0f} s")

# ============================================================================
# SECTION: rCBF–alpha5 COUPLING (Figure 4 + controls)  [coupling]
# ============================================================================
if _run_section("coupling"):
    print("\n" + "#"*76 + f"\n# rCBF–alpha5 COUPLING (Figure 4 + controls)\n" + "#"*76)
    _t0 = time.time()
    """
    Hippocampal rCBF vs regional alpha5-GABA_A R (V_T) coupling
    Partial correlations per group; Fisher Z-tests for group differences
    (CHR vs HC primary; FEP vs HC exploratory); FDR across ROIs within comparison.

    Partial correlations use the residual method; Fisher Z standard errors account
    for the k covariates, SE = sqrt(1/(n1 - 3 - k) + 1/(n2 - 3 - k)). Because the
    regional tests share the seed and participants, an omnibus permutation test on
    the mean Fisher-z difference across ROIs is also reported. Leave-one-out
    influence per group x ROI and sensitivity runs (no global-CBF covariate, no
    covariates, control-region V_T, alternative rCBF seeds, imputed values
    excluded) are written to CSV.
    """

    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    import seaborn as sns
    from scipy import stats
    from statsmodels.stats.multitest import multipletests
    import os

    sns.set_theme(style="white", context="talk")
    plt.rcParams['svg.fonttype'] = 'none'

    COL_HC  = "#85C1E9"
    COL_CHR = "#F7DC6F"
    COL_FEP = "#EC7063"
    GROUP_COLORS = {"HC": COL_HC, "CHR": COL_CHR, "FEP": COL_FEP}

    output_dir = OUTPUT_DIR
    df_full    = load_data()

    COUPLING_ROIS = [
        "amygdala_pet", "anterior_cingulate_pet", "associative_striatum_pet",
        "globus_pallidus_pet", "hippocampus_pet", "midbrain_pet",
        "nucleus_accumbens_pet", "orbitofrontal_pet",
    ]
    if not INCLUDE_NAC_IN_COUPLING:
        COUPLING_ROIS = [c for c in COUPLING_ROIS if c != "nucleus_accumbens_pet"]

    def pretty(col):
        l = col.replace("_pet", "").replace("_asl", "").replace("_", " ").title()
        l = l.replace(" Lukow", " (CIC)")
        return {"Globus Pallidus": "Pallidum", "Nucleus Accumbens": "Accumbens",
                "Cerebellum (CIC)": "Cerebellum (control)", "Grey Matter (CIC)": "Whole-brain GM (control)",
                "Brain (CIC)": "Whole brain (control)"}.get(l, l)

    # ================================================================
    # STATISTICS
    # ================================================================
    def partial_corr(x, y, covariates):
        """
        Partial correlation of x and y given covariates (residual method).
        Returns r, t, two-tailed p, n, k, and a 95% CI on r (Fisher z with
        n - 3 - k degrees of freedom).
        """
        n = len(x)
        if covariates is None or covariates.size == 0:
            k = 0
            rx, ry = x - x.mean(), y - y.mean()
        else:
            k = covariates.shape[1]
            Z = np.column_stack([np.ones(n), covariates])
            def residualise(v):
                beta = np.linalg.lstsq(Z, v, rcond=None)[0]
                return v - Z @ beta
            rx, ry = residualise(x), residualise(y)
        r = np.corrcoef(rx, ry)[0, 1]
        df = n - 2 - k
        t = r * np.sqrt(df / max(1 - r**2, 1e-12))
        p = 2 * stats.t.sf(np.abs(t), df)
        se_z = 1 / np.sqrt(max(n - 3 - k, 1))
        z = np.arctanh(np.clip(r, -0.9999, 0.9999))
        ci = np.tanh([z - 1.96 * se_z, z + 1.96 * se_z])
        return r, t, p, n, k, ci[0], ci[1]

    def fisher_z_test(r1, n1, r2, n2, k=0):
        """
        Two-tailed Fisher Z-test comparing two independent partial correlations.
        k = number of covariates partialled out (same in both groups).
        """
        if min(n1, n2) - 3 - k <= 0:
            print(f"[warn] Fisher Z undefined for n = {n1}/{n2} with k = {k} covariates; NaN returned")
            return np.nan, np.nan, np.nan
        z1 = np.arctanh(np.clip(r1, -0.9999, 0.9999))
        z2 = np.arctanh(np.clip(r2, -0.9999, 0.9999))
        se = np.sqrt(1 / (n1 - 3 - k) + 1 / (n2 - 3 - k))
        z  = (z1 - z2) / se
        p  = 2 * stats.norm.sf(np.abs(z))
        return z, p, se

    def omnibus_mean_z_diff(df_a, df_b, seed_col, roi_cols, cov_cols,
                            n_perm=N_PERMUTATIONS, seed=RANDOM_SEED):
        """
        Permutation test on the MEAN Fisher-z difference across ROIs between two
        groups, shuffling group labels. One test for the whole pattern, which
        respects the dependence between ROI-wise comparisons.
        """
        def mean_z(d):
            covs = d[cov_cols].values.astype(float) if cov_cols else None
            zs = []
            for roi in roi_cols:
                r = partial_corr(d[seed_col].values.astype(float),
                                 d[roi].values.astype(float), covs)[0]
                zs.append(np.arctanh(np.clip(r, -0.9999, 0.9999)))
            return np.mean(zs)
        obs = mean_z(df_a) - mean_z(df_b)
        pooled = pd.concat([df_a, df_b], ignore_index=True)
        na = len(df_a)
        rng = np.random.default_rng(seed)
        null = np.empty(n_perm)
        for i in range(n_perm):
            idx = rng.permutation(len(pooled))
            null[i] = mean_z(pooled.iloc[idx[:na]]) - mean_z(pooled.iloc[idx[na:]])
        p = (np.sum(np.abs(null) >= np.abs(obs)) + 1) / (n_perm + 1)
        return obs, p

    # ================================================================
    # ONE COUPLING RUN
    # ================================================================
    def run_coupling(df_in, seed_col, roi_cols, cov_cols, label,
                     make_figures=True, run_loo=True, run_omnibus=True):
        print(f"\n{'='*60}\nCOUPLING: {label}\n  seed={seed_col}  covariates={cov_cols or 'none'}\n{'='*60}")
        required = [seed_col] + roi_cols + list(cov_cols) + ["group"]
        df = df_in.dropna(subset=required).copy()
        print(f"Subjects after NA removal: {len(df)} (dropped {len(df_in)-len(df)})")
        groups = {"HC": df[df["group"] == 0], "CHR": df[df["group"] == 1],
                  "FEP": df[df["group"] == 2]}
        print("Sample sizes:", {k: len(v) for k, v in groups.items()})
        roi_labels = [pretty(c) for c in roi_cols]
        k = len(cov_cols)

        # --- per-group partial correlations ---
        results = {}
        for gname, gdf in groups.items():
            covs = gdf[list(cov_cols)].values.astype(float) if cov_cols else None
            seed = gdf[seed_col].values.astype(float)
            rows = []
            for roi, rl in zip(roi_cols, roi_labels):
                r, t, p, n, kk, lo, hi = partial_corr(seed, gdf[roi].values.astype(float), covs)
                rows.append({"ROI": rl, "roi_col": roi, "r": r, "ci_low": lo, "ci_high": hi,
                             "t": t, "p": p, "n": n, "k": kk})
            _ok = [r_ for r_ in rows if not np.isnan(r_["p"])]
            if _ok:
                _, pf, _, _ = multipletests([r_["p"] for r_ in _ok], method="fdr_bh")
                for r_, f in zip(_ok, pf):
                    r_["p_fdr"] = f
            for r_ in rows:
                r_.setdefault("p_fdr", np.nan)
            results[gname] = rows
            print(f"\n{gname} (n={len(gdf)}):")
            for r_ in rows:
                print(f"  {r_['ROI']:22s} r={r_['r']:+.3f} [{r_['ci_low']:+.2f},{r_['ci_high']:+.2f}]"
                      f"  p={r_['p']:.4f}  p_fdr={r_['p_fdr']:.4f}{' *' if r_['p_fdr']<.05 else ''}")

        # --- Fisher Z group comparisons ---
        fisher = {}
        for ga, gb in [("CHR", "HC"), ("FEP", "HC")]:
            rows = []
            for i, (roi, rl) in enumerate(zip(roi_cols, roi_labels)):
                ra, na = results[ga][i]["r"], results[ga][i]["n"]
                rb, nb = results[gb][i]["r"], results[gb][i]["n"]
                z, p, se = fisher_z_test(ra, na, rb, nb, k=k)
                rows.append({"ROI": rl, "roi_col": roi, f"r_{ga}": ra, f"r_{gb}": rb,
                             f"n_{ga}": na, f"n_{gb}": nb, "k": k, "SE": se,
                             "Fisher_Z": z, "p": p})
            _ok = [r_ for r_ in rows if not np.isnan(r_["p"])]
            if _ok:
                _, pf, _, _ = multipletests([r_["p"] for r_ in _ok], method="fdr_bh")
                for r_, f in zip(_ok, pf):
                    r_["p_fdr"] = f
            for r_ in rows:
                r_.setdefault("p_fdr", np.nan)
            fisher[f"{ga}_vs_{gb}"] = rows
            print(f"\nFisher Z {ga} vs {gb} (k={k}):")
            for r_ in rows:
                print(f"  {r_['ROI']:22s} Z={r_['Fisher_Z']:+.3f}"
                      f"  p={r_['p']:.4f}  p_fdr={r_['p_fdr']:.4f}{' *' if r_['p_fdr']<.05 else ''}")
            if run_omnibus:
                obs, p_omni = omnibus_mean_z_diff(groups[ga], groups[gb], seed_col,
                                                  roi_cols, list(cov_cols))
                print(f"  OMNIBUS mean Fisher-z difference across ROIs: {obs:+.3f}, p_perm={p_omni:.4f}")
                for r_ in rows:
                    r_["omnibus_mean_z_diff"] = obs
                    r_["omnibus_p_perm"] = p_omni

        # --- export ---
        out = []
        for g, rows in results.items():
            for r_ in rows:
                out.append({"Analysis": label, "Group": g, **{kk: v for kk, v in r_.items() if kk != "roi_col"}})
        for comp, rows in fisher.items():
            for r_ in rows:
                out.append({"Analysis": label, "Group": comp, **{kk: v for kk, v in r_.items() if kk != "roi_col"}})
        pd.DataFrame(out).to_csv(f"{output_dir}coupling_{label}.csv", index=False)
        print(f"+ Saved coupling_{label}.csv")

        # --- leave-one-out influence ---
        if run_loo:
            loo_rows = []
            for gname, gdf in groups.items():
                for roi, rl in zip(roi_cols, roi_labels):
                    r_full = [r_ for r_ in results[gname] if r_["roi_col"] == roi][0]["r"]
                    r_drop = []
                    for idx in gdf.index:
                        sub = gdf.drop(index=idx)
                        covs = sub[list(cov_cols)].values.astype(float) if cov_cols else None
                        r_drop.append(partial_corr(sub[seed_col].values.astype(float),
                                                   sub[roi].values.astype(float), covs)[0])
                    r_drop = np.array(r_drop)
                    worst = int(np.argmax(np.abs(r_drop - r_full)))
                    loo_rows.append({"Analysis": label, "Group": gname, "ROI": rl,
                                     "r_full": r_full, "r_loo_min": r_drop.min(),
                                     "r_loo_max": r_drop.max(),
                                     "max_abs_shift": np.abs(r_drop - r_full).max(),
                                     "most_influential_subject_index": gdf.index[worst]})
            pd.DataFrame(loo_rows).to_csv(f"{output_dir}coupling_{label}_leave_one_out.csv", index=False)
            print(f"+ Saved coupling_{label}_leave_one_out.csv")

        if make_figures:
            make_coupling_figures(df, groups, results, fisher, roi_cols, roi_labels,
                                  seed_col, list(cov_cols), label)
        return results, fisher

    # ================================================================
    # FIGURES
    # ================================================================
    def make_coupling_figures(df, groups, results, fisher, roi_cols, roi_labels,
                              seed_col, cov_cols, label):
        """One figure: A (partial r by group) and B (Fisher Z) on top, C (per-region
        scatterplots) below. Saved as figure_coupling_{label}.svg; for the primary
        run the CONFIG hook writes it under the Figure 4 publication name."""
        n_rois = len(roi_cols)
        x = np.arange(n_rois); width = 0.25
        comp_colors = {"CHR_vs_HC": COL_CHR, "FEP_vs_HC": COL_FEP}
        comp_labels = {"CHR_vs_HC": "CHR vs HC", "FEP_vs_HC": "FEP vs HC"}
        offsets = {"CHR_vs_HC": -0.15, "FEP_vs_HC": 0.15}
        seed_label = pretty(seed_col)
        ncols = 4; nrows = int(np.ceil(n_rois / ncols))

        fig = plt.figure(figsize=(32, 13 + 8 * nrows))
        top = gridspec.GridSpec(1, 2, figure=fig, left=0.06, right=0.98, top=0.96, bottom=0.66, wspace=0.3)
        bot = gridspec.GridSpec(nrows, ncols, figure=fig, left=0.06, right=0.98, top=0.50, bottom=0.05, hspace=0.6, wspace=0.35)
        fig.text(0.06, 0.545, f"C. {seed_label} rCBF vs α5-GABA$_A$R by region  (* = FDR p<0.05)",
                 fontsize=29.0, fontweight='bold', ha='left', va='bottom')

        # ---- A ----
        ax_bar = fig.add_subplot(top[0, 0])
        for i, (grp_name, color) in enumerate(GROUP_COLORS.items()):
            r_vals = [results[grp_name][j]["r"] for j in range(n_rois)]
            p_fdr  = [results[grp_name][j]["p_fdr"] for j in range(n_rois)]
            bars = ax_bar.bar(x + (i - 1) * width, r_vals, width, label=grp_name,
                              color=color, edgecolor='black', linewidth=0.5)
            for bar, pf in zip(bars, p_fdr):
                if pf < 0.05:
                    ax_bar.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02 * np.sign(bar.get_height()),
                                '*', ha='center', va='bottom', fontsize=29.0, fontweight='bold')
        ax_bar.axhline(0, color='black', linewidth=1, linestyle='--', alpha=0.5)
        ax_bar.set_xticks(x); ax_bar.set_xticklabels(roi_labels, rotation=45, ha='right', fontsize=27.0)
        ax_bar.set_ylabel('Partial correlation (r)', fontsize=28.0, fontweight='bold')
        ax_bar.set_title(f'A. {seed_label} rCBF vs α5-GABA$_A$R:\npartial r by group  (* = FDR p<0.05)',
                         fontsize=29.0, fontweight='bold', loc='left')
        ax_bar.legend(fontsize=27.0, loc='lower left'); sns.despine(ax=ax_bar)

        # ---- B ----
        ax_fish = fig.add_subplot(top[0, 1])
        for comp_key, rows in fisher.items():
            z_vals = [row["Fisher_Z"] for row in rows]; p_fdr = [row["p_fdr"] for row in rows]
            xpos = x + offsets[comp_key]
            ax_fish.scatter(xpos, z_vals, color=comp_colors[comp_key], s=160, zorder=3,
                            label=comp_labels[comp_key], edgecolors='black', linewidth=0.7)
            for xi, zi, pf in zip(xpos, z_vals, p_fdr):
                ax_fish.plot([xi, xi], [0, zi], color=comp_colors[comp_key], linewidth=1.5, alpha=0.6)
                if pf < 0.05:
                    ax_fish.text(xi, zi + 0.05 * np.sign(zi), '*', ha='center', va='bottom', fontsize=29.0, fontweight='bold')
        ax_fish.axhline(0, color='black', linewidth=1, linestyle='--', alpha=0.5)
        ax_fish.set_xticks(x); ax_fish.set_xticklabels(roi_labels, rotation=45, ha='right', fontsize=27.0)
        ax_fish.set_ylabel("Fisher Z (group difference)", fontsize=28.0, fontweight='bold')
        ax_fish.set_title(f"B. Group differences in {seed_label} rCBF–α5-GABA$_A$R coupling\n(Fisher Z, covariate-adjusted SE; * = FDR p<0.05)",
                          fontsize=29.0, fontweight='bold', loc='left')
        ax_fish.legend(fontsize=27.0, loc='upper left'); sns.despine(ax=ax_fish)

        # ---- C ----
        for j, (roi_col, roi_label) in enumerate(zip(roi_cols, roi_labels)):
            ax = fig.add_subplot(bot[j // ncols, j % ncols])
            for grp_name, grp_df in groups.items():
                if cov_cols:
                    Z = np.column_stack([np.ones(len(grp_df)), grp_df[cov_cols].values.astype(float)])
                    resid = lambda v: v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]
                else:
                    resid = lambda v: v - v.mean()
                rx = resid(grp_df[seed_col].values.astype(float)); ry = resid(grp_df[roi_col].values.astype(float))
                r = results[grp_name][j]["r"]; sig = "*" if results[grp_name][j]["p_fdr"] < 0.05 else ""
                ax.scatter(rx, ry, c=GROUP_COLORS[grp_name], label=f"{grp_name} r={r:+.2f}{sig}",
                           s=80, alpha=0.75, edgecolors='black', linewidth=0.4)
                if len(rx) > 2:
                    m, b_ = np.polyfit(rx, ry, 1); xl = np.linspace(rx.min(), rx.max(), 50)
                    ax.plot(xl, m * xl + b_, color=GROUP_COLORS[grp_name], linewidth=1.5)
            ax.set_title(roi_label, fontsize=27.0, fontweight='bold')
            ax.set_xlabel(f"{seed_label} rCBF (residual)", fontsize=24.0, fontweight='bold')
            ax.set_ylabel(r"α5-GABA$_A$R" + f" {roi_label} (residual)", fontsize=24.0, fontweight='bold')
            ax.legend(fontsize=21.0, loc='best'); sns.despine(ax=ax)
        fig.savefig(f"{output_dir}figure_coupling_{label}.svg", dpi=300, bbox_inches='tight')
        print(f"+ Saved {pubname(f'figure_coupling_{label}.svg')}")
        plt.show()

    # ================================================================
    # RUNS
    # ================================================================
    PRIMARY_COVS = ["age", "sex", "global_cbf"]

    # Primary (Figure 4): hippocampal rCBF seed, age + sex + global CBF
    run_coupling(df_full, "hippocampus_asl", COUPLING_ROIS, PRIMARY_COVS, "primary")

    # sensitivity to global-CBF adjustment
    run_coupling(df_full, "hippocampus_asl", COUPLING_ROIS, ["age", "sex"],
                 "no_global_cbf", make_figures=False, run_loo=False)

    # correlations before any covariate adjustment
    run_coupling(df_full, "hippocampus_asl", COUPLING_ROIS, [],
                 "no_covariates", make_figures=False, run_loo=False)

    # control-region V_T outside the corticolimbic circuit.
    # Any of CONTROL_PET_COLS present in the sheet are appended to the ROI list.
    ctrl_present = [c for c in CONTROL_PET_COLS if c in df_full.columns]
    if ctrl_present:
        run_coupling(df_full, "hippocampus_asl", COUPLING_ROIS + ctrl_present, PRIMARY_COVS,
                     "with_control_regions", make_figures=True, run_loo=False)
    else:
        print(f"[skip] none of {CONTROL_PET_COLS} found - control-region analysis not run.")

    # alternative (non-hippocampal) rCBF seeds
    for seed in ALTERNATIVE_SEED_ASL_COLS:
        if seed in df_full.columns:
            run_coupling(df_full, seed, COUPLING_ROIS, PRIMARY_COVS,
                         f"seed_{seed.replace('_asl', '')}", make_figures=False, run_loo=False)

    # without the two CHR participants with imputed V_T
    if EXCLUDE_IMPUTED_SUBJECT_IDS:
        run_coupling(df_full.drop(index=EXCLUDE_IMPUTED_SUBJECT_IDS, errors="ignore"),
                     "hippocampus_asl", COUPLING_ROIS, PRIMARY_COVS,
                     "no_imputed", make_figures=False, run_loo=False)

    print("\n" + "=" * 60 + "\nCOUPLING ANALYSES COMPLETE\n" + "=" * 60)
    print(f"[coupling] done in {time.time()-_t0:.0f} s")

# ============================================================================
# SECTION: REGIONAL GROUP DIFFERENCES  [regional]
# ============================================================================
if _run_section("regional"):
    print("\n" + "#"*76 + f"\n# REGIONAL GROUP DIFFERENCES\n" + "#"*76)
    _t0 = time.time()
    """
    Group differences on raw ROI values — α5-GABAAR and rCBF
    Mann-Whitney U test per ROI, FDR-corrected (Benjamini-Hochberg)
    Effect size: rank-biserial correlation (r = 2U/(n1*n2) - 1; positive = clinical > HC)
    Comparisons: CHR vs HC, FEP vs HC

    Two modalities:
      α5-GABAAR — 8 ROIs (no putamen, nucleus accumbens included)
      rCBF      — 8 ROIs (no putamen, nucleus accumbens included)
    """

    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns
    from scipy import stats
    from statsmodels.stats.multitest import multipletests
    import os

    sns.set_theme(style="white", context="talk")
    plt.rcParams['svg.fonttype'] = 'none'

    COL_HC  = "#85C1E9"
    COL_CHR = "#F7DC6F"
    COL_FEP = "#EC7063"

    output_dir = OUTPUT_DIR

    PET_ROIS = [
        "amygdala_pet", "anterior_cingulate_pet", "associative_striatum_pet",
        "globus_pallidus_pet", "hippocampus_pet", "midbrain_pet",
        "nucleus_accumbens_pet", "orbitofrontal_pet",
    ]
    ASL_ROIS = [
        "amygdala_asl", "anterior_cingulate_asl", "associative_striatum_asl",
        "globus_pallidus_asl", "hippocampus_asl", "midbrain_asl",
        "nucleus_accumbens_asl", "orbitofrontal_asl",
    ]
    ROI_LABELS = [
        "Amygdala", "Anterior Cingulate", "Associative Striatum",
        "Pallidum", "Hippocampus", "Midbrain",
        "Nucleus Accumbens", "Orbitofrontal",
    ]

    # ================================================================
    # CORE: Mann-Whitney U + rank-biserial r
    # ================================================================
    def mannwhitney_effect(a, b):
        """
        Mann-Whitney U test with rank-biserial correlation as effect size.
        U is SciPy's statistic for the first sample, so r = 2U / (n1 * n2) - 1
        ranges -1 to +1 and is positive when group a (clinical) tends to be higher.
        """
        u_stat, p = stats.mannwhitneyu(a, b, alternative='two-sided')
        n1, n2 = len(a), len(b)
        r = (2 * u_stat) / (n1 * n2) - 1
        return u_stat, p, r, n1, n2

    # ================================================================
    # RUN FOR ONE MODALITY
    # ================================================================
    def run_modality(df_full, roi_cols, modality_label):
        print(f"\n{'='*60}")
        print(f"MODALITY: {modality_label}")
        print(f"{'='*60}")

        required = roi_cols + ["group"]
        df = df_full.dropna(subset=required).copy()
        print(f"Subjects after NA removal: {len(df)} (dropped {len(df_full)-len(df)})")

        hc  = df[df["group"] == 0]
        chr_ = df[df["group"] == 1]
        fep  = df[df["group"] == 2]
        print(f"Sample sizes: HC={len(hc)}, CHR={len(chr_)}, FEP={len(fep)}")

        comparisons = [
            ("CHR", chr_, "HC", hc),
            ("FEP", fep,  "HC", hc),
        ]

        all_rows = []
        for grp_a_name, grp_a, grp_b_name, grp_b in comparisons:
            rows = []
            for roi_col, roi_label in zip(roi_cols, ROI_LABELS):
                u, p, r, n_a, n_b = mannwhitney_effect(
                    grp_a[roi_col].values,
                    grp_b[roi_col].values,
                )
                rows.append({
                    "Modality":    modality_label,
                    "Comparison":  f"{grp_a_name}_vs_{grp_b_name}",
                    "ROI":         roi_label,
                    "roi_col":     roi_col,
                    f"median_{grp_a_name}": grp_a[roi_col].median(),
                    f"IQR_{grp_a_name}":   grp_a[roi_col].quantile(0.75) - grp_a[roi_col].quantile(0.25),
                    f"median_{grp_b_name}": grp_b[roi_col].median(),
                    f"IQR_{grp_b_name}":   grp_b[roi_col].quantile(0.75) - grp_b[roi_col].quantile(0.25),
                    f"n_{grp_a_name}": n_a,
                    f"n_{grp_b_name}": n_b,
                    "U":           u,
                    "p":           p,
                    "r_rb":        r,   # rank-biserial r
                })

            # FDR correction across the 8 ROIs within this comparison
            _, p_fdr, _, _ = multipletests([row["p"] for row in rows], method="fdr_bh")
            for row, pf in zip(rows, p_fdr):
                row["p_fdr"] = pf

            print(f"\n  {grp_a_name} vs HC:")
            for row in rows:
                sig = "*" if row["p_fdr"] < 0.05 else " "
                print(f"    {row['ROI']:25s}  U={row['U']:.0f}  "
                      f"r={row['r_rb']:+.3f}  p={row['p']:.4f}  p_fdr={row['p_fdr']:.4f} {sig}")

            all_rows.extend(rows)

        return all_rows, df, hc, chr_, fep

    # ================================================================
    # FIGURE FUNCTION
    # ================================================================
    def make_figure(pet_rows, asl_rows, df_pet, df_asl,
                    hc_pet, chr_pet, fep_pet,
                    hc_asl, chr_asl, fep_asl):

        comparisons = ["CHR_vs_HC", "FEP_vs_HC"]
        comp_colors = {"CHR_vs_HC": COL_CHR, "FEP_vs_HC": COL_FEP}
        comp_labels = {"CHR_vs_HC": "CHR vs HC", "FEP_vs_HC": "FEP vs HC"}
        n_rois = len(ROI_LABELS)
        x = np.arange(n_rois)
        width = 0.35

        fig, axes = plt.subplots(2, 2, figsize=(22, 14))
        fig.subplots_adjust(hspace=0.45, wspace=0.3)

        modality_data = [
            (r"α5-GABA$_A$R", pet_rows, axes[0]),
            ("rCBF", asl_rows, axes[1]),
        ]

        for mod_label, rows, ax_row in modality_data:
            # Panel left: rank-biserial r
            ax_r = ax_row[0]
            for i, comp in enumerate(comparisons):
                comp_rows = [row for row in rows if row["Comparison"] == comp]
                r_vals = [row["r_rb"]  for row in comp_rows]
                p_fdrs = [row["p_fdr"] for row in comp_rows]
                offset = (i - 0.5) * width
                bars = ax_r.bar(x + offset, r_vals, width,
                                label=comp_labels[comp],
                                color=comp_colors[comp],
                                edgecolor='black', linewidth=0.5, alpha=0.85)
                for bar, pf in zip(bars, p_fdrs):
                    if pf < 0.05:
                        ypos = bar.get_height() + 0.015 * np.sign(bar.get_height())
                        ax_r.text(bar.get_x() + bar.get_width()/2, ypos,
                                  '*', ha='center', fontsize=13, fontweight='bold')

            ax_r.axhline(0, color='black', linewidth=1, linestyle='--', alpha=0.5)
            ax_r.set_xticks(x)
            ax_r.set_xticklabels(ROI_LABELS, rotation=45, ha='right', fontsize=10)
            ax_r.set_ylabel("Rank-biserial r\n(positive = clinical > HC)", fontsize=11, fontweight='bold')
            ax_r.set_title(f"{mod_label}: Effect sizes (rank-biserial r)\n* = FDR p<0.05",
                           fontsize=13, fontweight='bold', loc='left')
            ax_r.legend(fontsize=10)
            sns.despine(ax=ax_r)

            # Panel right: -log10(p_fdr) heatmap style dot plot
            ax_p = ax_row[1]
            for i, comp in enumerate(comparisons):
                comp_rows = [row for row in rows if row["Comparison"] == comp]
                log_p = [-np.log10(max(row["p_fdr"], 1e-6)) for row in comp_rows]
                r_sign = [np.sign(row["r_rb"]) for row in comp_rows]
                # colour by comparison (as in the left panel); hatched if clinical < HC
                offset = (i - 0.5) * width
                sc = ax_p.bar(x + offset, log_p, width,
                              color=comp_colors[comp], edgecolor='black',
                              linewidth=0.5, alpha=0.85,
                              label=comp_labels[comp])
                for bar, s in zip(sc, r_sign):
                    if s < 0:
                        bar.set_hatch('///')
                for bar, cr in zip(sc, [row for row in comp_rows]):
                    if cr["p_fdr"] < 0.05:
                        ax_p.text(bar.get_x() + bar.get_width()/2,
                                  bar.get_height() + 0.03,
                                  '*', ha='center', fontsize=13, fontweight='bold')

            ax_p.axhline(-np.log10(0.05), color='red', linewidth=1.5,
                         linestyle='--', alpha=0.7, label='FDR p=0.05 threshold')
            ax_p.set_xticks(x)
            ax_p.set_xticklabels(ROI_LABELS, rotation=45, ha='right', fontsize=10)
            ax_p.set_ylabel(r"$-\log_{10}$(FDR p)", fontsize=11, fontweight='bold')
            ax_p.set_title(f"{mod_label}: Significance ($-\\log_{{10}}$ FDR p)\nHatched = clinical < HC",
                           fontsize=13, fontweight='bold', loc='left')
            ax_p.legend(fontsize=9)
            sns.despine(ax=ax_p)

        fig.suptitle("Group differences in raw ROI values — Mann-Whitney U, FDR-corrected",
                     fontsize=15, fontweight='bold')
        return fig

    # ================================================================
    # MAIN
    # ================================================================
    df_full = load_data()

    pet_rows, df_pet, hc_pet, chr_pet, fep_pet = run_modality(df_full, PET_ROIS, r"α5-GABA$_A$R")
    asl_rows, df_asl, hc_asl, chr_asl, fep_asl = run_modality(df_full, ASL_ROIS, "rCBF")

    # Export combined table
    all_rows = pet_rows + asl_rows
    results_df = pd.DataFrame(all_rows).drop(columns=["roi_col"])
    results_df.to_csv(f"{output_dir}group_differences_raw_rois.csv", index=False)
    print(f"\n+ Saved group_differences_raw_rois.csv")

    # Figure
    fig = make_figure(pet_rows, asl_rows,
                      df_pet, df_asl,
                      hc_pet, chr_pet, fep_pet,
                      hc_asl, chr_asl, fep_asl)
    fig.savefig(f"{output_dir}figure_group_differences_raw_rois.svg",
                dpi=300, bbox_inches='tight')
    print(f"+ Saved figure_group_differences_raw_rois.svg -> publication/{pubname('figure_group_differences_raw_rois.svg')}")
    plt.show()

    print("\n" + "="*60)
    print("COMPLETE")
    print("="*60)
    print(f"[regional] done in {time.time()-_t0:.0f} s")

# ============================================================================
# SECTION: PERTURBATION SCORES vs CLINICAL MEASURES  [clinical_scores]
# ============================================================================
if _run_section("clinical_scores"):
    print("\n" + "#"*76 + f"\n# PERTURBATION SCORES vs CLINICAL MEASURES\n" + "#"*76)
    _t0 = time.time()
    for _f in ("subject_level_metrics_CBF.csv", "subject_level_metrics_PET.csv"):
        _need(os.path.join(OUTPUT_DIR, _f), "clinical_scores")
    """
    Exploratory correlations: perturbation scores and hippocampal values
    vs clinical measures (symptoms, cognition, functioning, affect).

    FIGURE 1 — Perturbation scores vs clinical measures (CHR only)
      Layout: rows = clinical measures, cols = rCBF Signed Z | rCBF |Z| | α5-GABAAR Signed Z | α5-GABAAR |Z|
      Spearman, FDR corrected across all tests within each modality separately.
      Saved: figure_perturbation_scores_clinical_measures.svg

    FIGURE 2 — Hippocampal ROI values vs clinical measures (partial Spearman)
      Layout: rows = clinical measures, cols = rCBF | α5-GABAAR
      CAARMS: CHR + FEP overlaid. IQ/SOFAS/Anxiety/Depression: CHR only.
      Covariates: age + sex (+ global_cbf for rCBF). Uncorrected p.
      Saved: figure_hippocampal_clinical_measures.svg
    """

    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    import seaborn as sns
    from scipy.stats import spearmanr
    from scipy import stats
    from statsmodels.stats.multitest import multipletests
    import os

    sns.set_theme(style="white", context="talk")
    plt.rcParams['svg.fonttype'] = 'none'

    COL_CHR = "#F7DC6F"
    COL_FEP = "#EC7063"
    GROUP_COLORS = {"CHR": COL_CHR, "FEP": COL_FEP}

    output_dir = OUTPUT_DIR

    MODALITY_DISPLAY = {"PET": r"α5-GABA$_A$R", "CBF": "rCBF"}

    # ================================================================
    # OUTCOME COLUMNS
    # ================================================================
    CLINICAL_MEASURES = {
        "CAARMS_positive":  "CAARMS Positive",
        "CAARMS_negative":  "CAARMS Negative",
        "Total IQ":         "Total IQ",
        "SOFAS Past Month": "SOFAS (Past Month)",
        "Anxiety":          "Anxiety",
        "Depression":       "Depression",
    }

    # Network-level metrics only for perturbation scores
    METRIC_COLS = {
        "network_mean_signedZ": "Network Signed Z",
        "network_mean_absZ":    "Network |Z|",
    }

    # Hippocampal ROI columns and their covariates
    HIPPO_MODALITIES = {
        "rCBF":          ("hippocampus_asl", "global_cbf"),
        r"α5-GABA$_A$R": ("hippocampus_pet", None),
    }

    # CAARMS includes FEP; IQ/SOFAS/Anx/Dep CHR only
    CAARMS_COLS = {"CAARMS_positive", "CAARMS_negative"}

    # ================================================================
    # LOAD DATA
    # ================================================================
    df_raw = load_data()
    print(f"Total subjects: {len(df_raw)}")

    outcome_map = {}
    for col in CLINICAL_MEASURES:
        if col not in df_raw.columns:
            print(f"WARNING: '{col}' not found in datasheet — skipping.")
        else:
            outcome_map[col] = df_raw[col].to_dict()
    print(f"Loaded outcome columns: {sorted(outcome_map.keys())}")

    # ================================================================
    # HELPER: partial residuals
    # ================================================================
    def partial_spearman(x, y, covs):
        """Rank-based partial correlation: rank x, y and each covariate, residualise the
        ranks on the ranked covariates, Pearson r of the residuals; p from t with
        n - 2 - k df (k = number of covariates)."""
        x = stats.rankdata(np.asarray(x, float)); y = stats.rankdata(np.asarray(y, float))
        c = np.column_stack([stats.rankdata(np.asarray(covs, float)[:, j]) for j in range(np.asarray(covs).shape[1])])
        Z = np.column_stack([np.ones(len(x)), c])
        rx = x - Z @ np.linalg.lstsq(Z, x, rcond=None)[0]
        ry = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
        r = np.corrcoef(rx, ry)[0, 1]
        dfree = len(x) - 2 - c.shape[1]
        t = r * np.sqrt(dfree / max(1e-12, 1 - r ** 2))
        return r, 2 * stats.t.sf(abs(t), dfree)

    def partial_resid(df, value_col, cov_cols):
        vals = pd.to_numeric(df[value_col], errors='coerce').values.astype(float)
        Z    = np.column_stack([np.ones(len(df)),
                                df[cov_cols].apply(pd.to_numeric,
                                                   errors='coerce').values])
        beta = np.linalg.lstsq(Z, vals, rcond=None)[0]
        return vals - Z @ beta

    # ================================================================
    # PART 1: PERTURBATION SCORE CORRELATIONS
    # ================================================================
    print("\n" + "="*60)
    print("PART 1: PERTURBATION SCORES vs CLINICAL MEASURES (CHR)")
    print("="*60)

    def run_perturbation_correlations(modality_label):
        disp = MODALITY_DISPLAY.get(modality_label, modality_label)
        print(f"\n--- {disp} ---")

        df_metrics = pd.read_csv(
            f"{output_dir}subject_level_metrics_{modality_label}.csv")

        for col in outcome_map:
            df_metrics[col] = pd.to_numeric(
                df_metrics["subject_id"].map(outcome_map[col]), errors='coerce')

        chr_df = df_metrics[df_metrics["group"] == "CHR"].copy()
        chr_df = chr_df.dropna(subset=list(METRIC_COLS.keys()))
        n = len(chr_df)
        print(f"  CHR n={n}")
        if n < 5:
            return []

        rows = []
        for out_col, out_label in CLINICAL_MEASURES.items():
            if out_col not in chr_df.columns:
                continue
            out_vals = chr_df[out_col].values
            for met_col, met_label in METRIC_COLS.items():
                met_vals = chr_df[met_col].values
                valid    = ~(np.isnan(pd.to_numeric(out_vals, errors='coerce')) |
                             np.isnan(met_vals))
                if valid.sum() < 5:
                    continue
                r, p = spearmanr(met_vals[valid],
                                 pd.to_numeric(out_vals, errors='coerce')[valid])
                rows.append({
                    "modality": modality_label,
                    "group":    "CHR",
                    "outcome":  out_label,
                    "out_col":  out_col,
                    "metric":   met_label,
                    "met_col":  met_col,
                    "r":        r,
                    "p":        p,
                    "n":        int(valid.sum()),
                })

        _, p_fdr, _, _ = multipletests([row["p"] for row in rows], method="fdr_bh")
        for row, pf in zip(rows, p_fdr):
            row["p_fdr"] = pf

        for out_col, out_label in CLINICAL_MEASURES.items():
            print(f"\n    {out_label}:")
            for row in [r for r in rows if r["out_col"] == out_col]:
                sig = "*" if row["p_fdr"] < 0.05 else " "
                print(f"      {row['metric']:30s} r={row['r']:+.3f}  "
                      f"p={row['p']:.4f}  p_fdr={row['p_fdr']:.4f} {sig}")
        return rows

    all_pert_results = []
    for mod_label in ["PET", "CBF"]:
        all_pert_results.extend(run_perturbation_correlations(mod_label))

    # ================================================================
    # FIGURE 1: single combined figure
    # rows = clinical measures, cols = rCBF Signed Z | rCBF |Z| | α5-GABAAR Signed Z | α5-GABAAR |Z|
    # ================================================================
    def make_combined_perturbation_figure(all_results):
        # Build lookup: (modality, out_col, met_col) -> result row
        res_lookup = {(r["modality"], r["out_col"], r["met_col"]): r
                      for r in all_results}

        # Load both modality dataframes
        data = {}
        for mod_label in ["CBF", "PET"]:
            df_metrics = pd.read_csv(
                f"{output_dir}subject_level_metrics_{mod_label}.csv")
            for col in outcome_map:
                df_metrics[col] = pd.to_numeric(
                    df_metrics["subject_id"].map(outcome_map[col]), errors='coerce')
            data[mod_label] = df_metrics[df_metrics["group"] == "CHR"].copy()

        # Column order: rCBF Signed Z, rCBF |Z|, α5-GABAAR Signed Z, α5-GABAAR |Z|
        col_spec = [
            ("CBF", "network_mean_signedZ", "rCBF\nNetwork Signed Z"),
            ("CBF", "network_mean_absZ",    "rCBF\nNetwork |Z|"),
            ("PET", "network_mean_signedZ", r"α5-GABA$_A$R" + "\nNetwork Signed Z"),
            ("PET", "network_mean_absZ",    r"α5-GABA$_A$R" + "\nNetwork |Z|"),
        ]
        n_rows = len(CLINICAL_MEASURES)
        n_cols = len(col_spec)

        fig = plt.figure(figsize=(5.5 * n_cols, 5 * n_rows))
        gs  = gridspec.GridSpec(n_rows, n_cols, hspace=0.6, wspace=0.4)

        for row_idx, (out_col, out_label) in enumerate(CLINICAL_MEASURES.items()):
            for col_idx, (mod_label, met_col, col_title) in enumerate(col_spec):
                ax  = fig.add_subplot(gs[row_idx, col_idx])
                chr_df  = data[mod_label]
                color   = COL_CHR

                met_vals = pd.to_numeric(chr_df[met_col], errors='coerce').values
                if out_col in chr_df.columns:
                    out_vals = pd.to_numeric(chr_df[out_col], errors='coerce').values
                else:
                    ax.set_visible(False)
                    continue

                valid = ~(np.isnan(met_vals) | np.isnan(out_vals))
                mv, ov = met_vals[valid], out_vals[valid]

                ax.scatter(mv, ov, c=color, s=55, alpha=0.75,
                           edgecolors='black', linewidth=0.4)
                if len(mv) > 2:
                    m, b = np.polyfit(mv, ov, 1)
                    xl = np.linspace(mv.min(), mv.max(), 50)
                    ax.plot(xl, m * xl + b, color='black',
                            linewidth=1.5, alpha=0.7)

                res = res_lookup.get((mod_label, out_col, met_col))
                if res:
                    sig = "*" if res["p_fdr"] < 0.05 else ""
                    ax.text(0.05, 0.95,
                            f"r={res['r']:+.3f}\n"
                            f"p={res['p']:.3f} (FDR={res['p_fdr']:.3f}){sig}",
                            transform=ax.transAxes, fontsize=13,
                            va='top', ha='left',
                            bbox=dict(boxstyle='round,pad=0.3',
                                      facecolor='white', alpha=0.7))

                # Column header on top row only
                if row_idx == 0:
                    ax.set_title(col_title, fontsize=15, fontweight='bold',
                                 loc='center', pad=10)

                ax.set_xlabel("Perturbation score", fontsize=14, fontweight='bold')
                ax.tick_params(labelsize=12)
                ax.set_ylabel(out_label, fontsize=14, fontweight='bold')
                sns.despine(ax=ax)

        fig.savefig(f"{output_dir}figure_perturbation_scores_clinical_measures.svg",
                    dpi=300, bbox_inches='tight')
        print(f"+ Saved figure_perturbation_scores_clinical_measures.svg")
        plt.show()

    make_combined_perturbation_figure(all_pert_results)

    # ================================================================
    # PART 2: HIPPOCAMPAL PARTIAL CORRELATIONS
    # All 6 clinical measures, rCBF and α5-GABAAR side by side
    # CAARMS: CHR + FEP; IQ/SOFAS/Anx/Dep: CHR only
    # ================================================================
    print("\n" + "="*60)
    print("PART 2: HIPPOCAMPAL VALUES vs CLINICAL MEASURES (partial Spearman)")
    print("="*60)

    df = load_data()
    hippo_results = []
    panel_data    = []

    for mod_label, (hippo_col, global_cov) in HIPPO_MODALITIES.items():
        for out_col, out_label in CLINICAL_MEASURES.items():
            if out_col not in outcome_map:
                continue

            # Determine which groups to include
            groups_to_run = [("CHR", 1), ("FEP", 2)] if out_col in CAARMS_COLS \
                            else [("CHR", 1)]

            panel = {"mod_label": mod_label, "hippo_col": hippo_col,
                     "global_cov": global_cov, "out_col": out_col,
                     "out_label": out_label, "groups": []}

            for grp_name, grp_code in groups_to_run:
                required = [hippo_col, out_col, "age", "sex"]
                if global_cov:
                    required.append(global_cov)
                grp_df = df[df["group"] == grp_code].dropna(subset=required)
                n = len(grp_df)
                if n < 5:
                    continue

                cov_cols = ["age", "sex"] + ([global_cov] if global_cov else [])
                hr = partial_resid(grp_df, hippo_col, cov_cols)     # plotted
                sr = partial_resid(grp_df, out_col,   cov_cols)
                r, p = partial_spearman(pd.to_numeric(grp_df[hippo_col], errors="coerce"),
                                        pd.to_numeric(grp_df[out_col], errors="coerce"),
                                        grp_df[cov_cols].apply(pd.to_numeric, errors="coerce").values)
                sig = " *" if p < 0.05 else ""
                fep_tag = " [exploratory]" if grp_name == "FEP" else ""
                print(f"  {mod_label:20s}  {grp_name}{fep_tag:14s}  "
                      f"{out_label:22s}  r={r:+.3f}  p={p:.4f}  n={n}{sig}")

                hippo_results.append({
                    "modality": mod_label, "group": grp_name,
                    "outcome":  out_label, "r": r, "p": p, "n": n,
                })
                panel["groups"].append({
                    "grp_name": grp_name, "color": GROUP_COLORS[grp_name],
                    "hippo_resid": hr, "out_resid": sr,
                    "r": r, "p": p, "n": n,
                })

            panel_data.append(panel)

    # ================================================================
    # FIGURE 2: rows = clinical measures, cols = rCBF | α5-GABAAR
    # ================================================================
    mod_list = list(HIPPO_MODALITIES.keys())   # ["rCBF", "α5-GABAAR"]
    out_list = list(CLINICAL_MEASURES.items()) # [(col, label), ...]
    n_rows   = len(out_list)
    n_cols   = len(mod_list)

    fig2 = plt.figure(figsize=(6 * n_cols, 5.5 * n_rows))
    gs2  = gridspec.GridSpec(n_rows, n_cols, hspace=0.55, wspace=0.45)

    for row_idx, (out_col, out_label) in enumerate(out_list):
        for col_idx, mod_label in enumerate(mod_list):
            ax = fig2.add_subplot(gs2[row_idx, col_idx])

            panel = next((p for p in panel_data
                          if p["mod_label"] == mod_label
                          and p["out_col"] == out_col), None)

            if panel is None or not panel["groups"]:
                ax.set_visible(False)
                continue

            for grp in panel["groups"]:
                sig = "*" if grp["p"] < 0.05 else ""
                ax.scatter(grp["hippo_resid"], grp["out_resid"],
                           c=grp["color"], s=70, alpha=0.8,
                           edgecolors="black", linewidth=0.4,
                           label=(f"{grp['grp_name']} (n={grp['n']}, "
                                  f"r={grp['r']:+.2f}, p={grp['p']:.3f}{sig})"))
                if len(grp["hippo_resid"]) > 2:
                    m, b = np.polyfit(grp["hippo_resid"], grp["out_resid"], 1)
                    xl   = np.linspace(grp["hippo_resid"].min(),
                                       grp["hippo_resid"].max(), 50)
                    ax.plot(xl, m * xl + b, color=grp["color"],
                            linewidth=2, alpha=0.8)

            cov_note = " + gCBF" if panel["global_cov"] else ""
            ax.set_xlabel(f"Hippocampus {mod_label} residual\n"
                          f"(age, sex{cov_note})",
                          fontsize=12, fontweight="bold")
            ax.set_ylabel(f"{out_label} residual",
                          fontsize=12, fontweight="bold")

            chr_fep = "CHR + FEP" if out_col in CAARMS_COLS else "CHR"
            if row_idx == 0:
                ax.set_title(f"{mod_label}\n({chr_fep})",
                             fontsize=14, fontweight="bold", loc="center", pad=10)

            ax.axhline(0, color="gray", linewidth=0.8, linestyle=":", alpha=0.5)
            ax.axvline(0, color="gray", linewidth=0.8, linestyle=":", alpha=0.5)
            ax.legend(fontsize=10, loc="best", framealpha=0.8)
            sns.despine(ax=ax)

    fig2.text(0.5, 0.995,
              "Hippocampal Values vs Clinical Measures — partial Spearman\n"
              "(age + sex [+ gCBF] covaried) * = uncorrected p<0.05",
              ha='center', va='top', fontsize=15, fontweight='bold')

    fig2.savefig(f"{output_dir}figure_hippocampal_clinical_measures.svg",
                 dpi=300, bbox_inches='tight')
    print(f"+ Saved figure_hippocampal_clinical_measures.svg")
    plt.show()

    # ================================================================
    # EXPORT
    # ================================================================
    pd.DataFrame(all_pert_results).drop(
        columns=["out_col", "met_col"], errors='ignore').to_csv(
        f"{output_dir}perturbation_correlations.csv", index=False)
    print(f"+ Saved perturbation_correlations.csv")

    pd.DataFrame(hippo_results).to_csv(
        f"{output_dir}hippocampal_correlations.csv", index=False)
    print(f"+ Saved hippocampal_correlations.csv")

    print("\n" + "="*60)
    print("COMPLETE")
    print("="*60)
    print("""
    OUTPUT FILES:
      perturbation_correlations.csv
      hippocampal_correlations.csv
      figure_perturbation_scores_clinical_measures.svg
          rows=outcomes, cols=rCBF SignedZ | rCBF |Z| | α5-GABAAR SignedZ | α5-GABAAR |Z|
          CHR only. FDR corrected within modality.
      figure_hippocampal_clinical_measures.svg
          rows=outcomes, cols=rCBF | α5-GABAAR
          CAARMS: CHR+FEP. IQ/SOFAS/Anx/Dep: CHR only. Uncorrected p.

    NOTES:
      Perturbation FDR: applied within modality across all 6 outcomes × 2 metrics = 12 tests.
      Hippocampal: uncorrected p (pre-specified, small number of tests).
      FEP excluded from perturbation analyses (n=10, near-universal medication).
    """)
    print(f"[clinical_scores] done in {time.time()-_t0:.0f} s")

# ============================================================================
# SECTION: SUBSTANCE USE vs IMAGING  [substance]
# ============================================================================
if _run_section("substance"):
    print("\n" + "#"*76 + "\n# SUBSTANCE USE vs IMAGING\n" + "#"*76)
    _t0 = time.time()
    """
    Substance use vs imaging measures.

    Uses the binary flags in SUBSTANCE_COLS (1 = use, 0 = none). Doses are not analysed: participants were drug-
    screened and asked to abstain from alcohol for 24 h before scanning, and self-
    reported quantities are not reliable enough to model.

    For each substance with both users and non-users present:
      A. Perturbation scores: Mann-Whitney U, users vs non-users, on the four
         metrics (network |Z|, network signed Z, hippocampal |Z|, hippocampal
         signed Z) in each modality, pooled across groups and within CHR only.
      B. Regional values: Mann-Whitney U on each ROI's V_T and rCBF, pooled.
    Rank-biserial r as effect size; BH-FDR within each (substance x modality x
    family) block. Output: substance_use_tests.csv and a Table-1-style count
    summary in substance_use_counts.csv.
    """
    import numpy as np
    import pandas as pd
    from scipy import stats
    from statsmodels.stats.multitest import multipletests

    output_dir = OUTPUT_DIR
    df = load_data()
    flags = [c for c in SUBSTANCE_COLS if c in df.columns]
    if not flags:
        print("[skip] no substance-use columns in the sheet")
    else:
        GROUPS = {0: "HC", 1: "CHR", 2: "FEP"}
        pet_rois = ["amygdala_pet", "anterior_cingulate_pet", "associative_striatum_pet", "globus_pallidus_pet",
                    "hippocampus_pet", "midbrain_pet", "nucleus_accumbens_pet", "orbitofrontal_pet"]
        asl_rois = [c.replace("_pet", "_asl") for c in pet_rois]
        metrics = ["network_mean_absZ", "network_mean_signedZ", "hippo_mean_absZ", "hippo_mean_signedZ"]

        # counts by group (Supplementary Table 5; same sample as Table 1, i.e. the ASL sample)
        rows = []
        df_counts = asl_sample(df)
        for f in flags:
            for g, name in GROUPS.items():
                v = df_counts.loc[df_counts["group"] == g, f]
                rows.append({"substance": f, "group": name, "n_users": int((v == 1).sum()),
                             "n_nonusers": int((v == 0).sum()), "n_missing": int(v.isna().sum())})
            ct = pd.crosstab(df_counts["group"], df_counts[f])
            if ct.shape[1] == 2:
                chi2, p, dof, _ = stats.chi2_contingency(ct)
                rows.append({"substance": f, "group": "chi2 across groups", "chi2": chi2, "p": p, "dof": dof})
        counts = pd.DataFrame(rows); counts.to_csv(f"{output_dir}substance_use_counts.csv", index=False)
        print(counts.to_string(index=False))

        def mwu(a, b):
            a, b = a.dropna(), b.dropna()
            if len(a) < 3 or len(b) < 3: return np.nan, np.nan, np.nan
            u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
            r = 2 * u / (len(a) * len(b)) - 1      # rank-biserial; positive = users higher
            return u, r, p

        out = []
        for f in flags:
            for mod, metric_file in [("PET", "subject_level_metrics_PET.csv"), ("CBF", "subject_level_metrics_CBF.csv")]:
                try:
                    m = pd.read_csv(f"{output_dir}{metric_file}")
                except FileNotFoundError:
                    print(f"[warn] {metric_file} missing; run the covariance section first"); continue
                idcol = "subject_id" if "subject_id" in m.columns else m.columns[0]
                m = m.set_index(idcol)
                use = df[f].reindex(m.index)
                for scope, mask in [("all", pd.Series(True, index=m.index)),
                                    ("CHR", m["group"].astype(str).isin(["1", "CHR"]) if "group" in m.columns else df["group"].reindex(m.index) == 1)]:
                    block = []
                    for k in metrics:
                        if k not in m.columns: continue
                        u, r, p = mwu(m.loc[mask & (use == 1), k], m.loc[mask & (use == 0), k])
                        block.append({"substance": f, "family": f"perturbation_{mod}", "scope": scope, "measure": k,
                                      "n_users": int((mask & (use == 1)).sum()), "n_nonusers": int((mask & (use == 0)).sum()),
                                      "U": u, "rank_biserial_r": r, "p": p})
                    ps = [b["p"] for b in block if not np.isnan(b["p"])]
                    if ps:
                        adj = iter(multipletests(ps, method="fdr_bh")[1])
                        for b in block: b["p_fdr"] = next(adj) if not np.isnan(b["p"]) else np.nan
                    out += block
            for mod, rois in [("PET", pet_rois), ("CBF", asl_rois)]:
                block = []
                for roi in rois:
                    if roi not in df.columns: continue
                    u, r, p = mwu(df.loc[df[f] == 1, roi], df.loc[df[f] == 0, roi])
                    block.append({"substance": f, "family": f"regional_{mod}", "scope": "all", "measure": roi,
                                  "n_users": int(((df[f] == 1) & df[roi].notna()).sum()),
                                  "n_nonusers": int(((df[f] == 0) & df[roi].notna()).sum()),
                                  "U": u, "rank_biserial_r": r, "p": p})
                ps = [b["p"] for b in block if not np.isnan(b["p"])]
                if ps:
                    adj = iter(multipletests(ps, method="fdr_bh")[1])
                    for b in block: b["p_fdr"] = next(adj) if not np.isnan(b["p"]) else np.nan
                out += block
        res = pd.DataFrame(out)
        res.to_csv(f"{output_dir}substance_use_tests.csv", index=False)
        sig = res[res["p_fdr"] < 0.05] if "p_fdr" in res else res.iloc[0:0]
        print(f"\n{len(res)} tests; {len(sig)} significant after FDR")
        if len(sig): print(sig.to_string(index=False))
    print(f"[substance] done in {time.time()-_t0:.0f} s")

# ============================================================================
# SECTION: REFERENCE COMPOSITION CHECK  [refcheck]
# ============================================================================
if _run_section("refcheck"):
    print("\n" + "#"*76 + "\n# REFERENCE COMPOSITION CHECK\n" + "#"*76)
    _t0 = time.time()
    """
    Reference-group composition check (ethnicity and IQ).

    The concern is that the larger Asian proportion and higher IQ in HC bias the
    HC reference network. Two direct tests on the existing outputs:

      A. Within HC, each participant's leave-one-out deviation scores (network |Z|,
         network signed Z, hippocampal |Z|, hippocampal signed Z; both modalities)
         are compared between Asian and non-Asian HC (Mann-Whitney U, rank-biserial
         r). If Asian HC do not deviate from the reference more than other HC, the
         subgroup is not distorting it. This uses all HC and avoids the power loss
         of the restricted non-Asian reference.
      B. IQ by ethnicity: Asian HC vs non-Asian HC, and each HC subgroup vs CHR and
         FEP, to show whether the IQ gradient is carried by the Asian subgroup or is
         a general HC-vs-clinical difference.
      C. Regional V_T and rCBF, Asian vs non-Asian HC (Mann-Whitney, FDR within
         modality), as the raw-signal version of A.

    Outputs: reference_composition_tests.csv
    """
    import numpy as np
    import pandas as pd
    from scipy import stats
    from statsmodels.stats.multitest import multipletests

    output_dir = OUTPUT_DIR
    df = load_data()
    if ETHNICITY_COL not in df.columns:
        print(f"[skip] '{ETHNICITY_COL}' not in sheet; reference-composition check skipped")
    else:
        asian = df[ETHNICITY_COL].astype(str).str.strip().str.lower().eq(ASIAN_LABEL.lower())
        hc = df["group"] == 0
        print(f"HC: {int((hc & asian).sum())} Asian, {int((hc & ~asian).sum())} non-Asian")

        def mwu(a, b):
            a, b = pd.Series(a).dropna(), pd.Series(b).dropna()
            if len(a) < 3 or len(b) < 3: return np.nan, np.nan, np.nan
            u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
            return u, 2 * u / (len(a) * len(b)) - 1, p      # positive = first group higher

        rows = []
        # A. HC leave-one-out deviation scores by ethnicity
        for mod in ["PET", "CBF"]:
            try:
                m = pd.read_csv(f"{output_dir}subject_level_metrics_{mod}.csv")
            except FileNotFoundError:
                print(f"[warn] subject_level_metrics_{mod}.csv missing; run the covariance section first"); continue
            idc = "subject_id" if "subject_id" in m.columns else m.columns[0]
            m = m.set_index(idc)
            m = m[m["group"].astype(str).isin(["0", "HC"])] if "group" in m.columns else m.loc[m.index.intersection(df.index[hc])]
            eth = asian.reindex(m.index)
            block = []
            for k in ["network_mean_absZ", "network_mean_signedZ", "hippo_mean_absZ", "hippo_mean_signedZ"]:
                if k not in m.columns: continue
                u, r, p = mwu(m.loc[eth == True, k], m.loc[eth == False, k])
                block.append({"family": f"HC_LOO_deviation_{mod}", "measure": k,
                              "group_a": "Asian HC", "group_b": "non-Asian HC",
                              "mean_a": m.loc[eth == True, k].mean(), "mean_b": m.loc[eth == False, k].mean(),
                              "n_a": int((eth == True).sum()), "n_b": int((eth == False).sum()),
                              "U": u, "rank_biserial_r": r, "p": p})
            ps = [b["p"] for b in block if not np.isnan(b["p"])]
            if ps:
                adj = iter(multipletests(ps, method="fdr_bh")[1])
                for b in block: b["p_fdr"] = next(adj) if not np.isnan(b["p"]) else np.nan
            rows += block

        # B. IQ by ethnicity and group
        if IQ_COL in df.columns:
            # IQ comparisons use the ASL sample, as for the IQ group comparison in Table 1
            ina = df.index.isin(asl_sample(df).index)
            iq = df[IQ_COL].where(ina)
            comps = {"AsianHC_vs_nonAsianHC": (hc & asian, hc & ~asian),
                     "AsianHC_vs_CHR": (hc & asian, df["group"] == 1),
                     "nonAsianHC_vs_CHR": (hc & ~asian, df["group"] == 1),
                     "AsianHC_vs_FEP": (hc & asian, df["group"] == 2),
                     "nonAsianHC_vs_FEP": (hc & ~asian, df["group"] == 2)}
            for name, (a, b) in comps.items():
                u, r, p = mwu(iq[a], iq[b])
                t, pt = stats.ttest_ind(iq[a].dropna(), iq[b].dropna(), equal_var=False)
                ga, gb = name.split("_vs_")
                rows.append({"family": "IQ", "measure": name, "group_a": ga, "group_b": gb,
                             "mean_a": iq[a].mean(), "mean_b": iq[b].mean(),
                             "n_a": int(iq[a].notna().sum()), "n_b": int(iq[b].notna().sum()),
                             "U": u, "rank_biserial_r": r, "p": p, "welch_t": t, "welch_p": pt})
        else:
            print(f"[skip] '{IQ_COL}' not in sheet; IQ-by-ethnicity check skipped")

        # C. Regional values, Asian vs non-Asian HC
        for mod, rois in [("PET", [c for c in df.columns if c.endswith("_pet")]),
                          ("CBF", [c for c in df.columns if c.endswith("_asl")])]:
            block = []
            for roi in rois:
                u, r, p = mwu(df.loc[hc & asian, roi], df.loc[hc & ~asian, roi])
                block.append({"family": f"HC_regional_{mod}", "measure": roi,
                              "group_a": "Asian HC", "group_b": "non-Asian HC",
                              "mean_a": df.loc[hc & asian, roi].mean(), "mean_b": df.loc[hc & ~asian, roi].mean(),
                              "n_a": int((hc & asian & df[roi].notna()).sum()), "n_b": int((hc & ~asian & df[roi].notna()).sum()),
                              "U": u, "rank_biserial_r": r, "p": p})
            ps = [b["p"] for b in block if not np.isnan(b["p"])]
            if ps:
                adj = iter(multipletests(ps, method="fdr_bh")[1])
                for b in block: b["p_fdr"] = next(adj) if not np.isnan(b["p"]) else np.nan
            rows += block

        res = pd.DataFrame(rows)
        res.to_csv(f"{output_dir}reference_composition_tests.csv", index=False)
        pd.set_option("display.width", 200)
        print(res[[c for c in ["family", "measure", "group_a", "group_b", "mean_a", "mean_b", "n_a", "n_b",
                                "rank_biserial_r", "p", "p_fdr", "welch_p"] if c in res.columns]]
              .to_string(index=False, float_format=lambda x: f"{x:.3f}"))
        print("+ Saved reference_composition_tests.csv")
    print(f"[refcheck] done in {time.time()-_t0:.0f} s")

# ============================================================================
# SECTION: DEMOGRAPHIC TESTS  [demotests]
# ============================================================================
if _run_section("demotests"):
    print("\n" + "#"*76 + f"\n# DEMOGRAPHIC TESTS\n" + "#"*76)
    _t0 = time.time()
    """
    Demographic and clinical group comparisons (HC, CHR, FEP)
    Full ASL sample (Table 1) and PET subsample (Supplementary Table 1).

    Sex: Pearson chi-square; ethnicity: permutation chi-square (10,000
    permutations); age, HAM-D, HAM-A, IQ, SOFAS and global CBF: one-way ANOVA;
    BH-FDR across all tests; Tukey HSD for ANOVAs with p_FDR < .05. The full sample
    is the ASL sample (Table 1); the PET subsample is every participant with V_T
    in all eight ROIs (Supplementary Table 1).
    """

    import numpy as np
    import pandas as pd
    from scipy import stats
    from statsmodels.stats.multitest import multipletests
    from statsmodels.stats.multicomp import pairwise_tukeyhsd

    output_dir = OUTPUT_DIR
    DEMO_SEED  = 42

    COL_GROUP      = "group"
    COL_SUBJECT    = "subjects"
    COL_SEX        = "sex"
    COL_ETHNICITY  = "Ethnicity"
    COL_AGE        = "age"
    COL_HAMD       = "Depression"
    COL_HAMA       = "Anxiety"
    COL_TOTAL_IQ   = "Total IQ"
    COL_SOFAS      = "SOFAS Past Month"
    COL_GLOBAL_CBF = "global_cbf"
    CONTINUOUS     = [COL_AGE, COL_HAMD, COL_HAMA, COL_TOTAL_IQ, COL_SOFAS, COL_GLOBAL_CBF]
    GROUP_NAMES    = {0: "HC", 1: "CHR", 2: "FEP"}

    PET_ROI_COLS = [
        "amygdala_pet", "anterior_cingulate_pet", "associative_striatum_pet",
        "globus_pallidus_pet", "hippocampus_pet", "midbrain_pet",
        "nucleus_accumbens_pet", "orbitofrontal_pet",
    ]

    # ================================================================
    # TESTS
    # ================================================================
    def chi_square_test(df, var, group_col):
        ct = pd.crosstab(df[group_col], df[var])
        chi2, p, dof, _ = stats.chi2_contingency(ct)
        return {"variable": var, "test": "Chi-square", "statistic": chi2, "df": str(dof), "p": p}

    def permutation_chi_square(df, var, group_col, n_perm=N_PERMUTATIONS, seed=DEMO_SEED):
        rng = np.random.default_rng(seed)
        sub = df[[group_col, var]].dropna()
        ct_obs = pd.crosstab(sub[group_col], sub[var])
        chi2_obs, _, dof, _ = stats.chi2_contingency(ct_obs)
        labels = sub[group_col].values.copy()
        count = 0
        for _ in range(n_perm):
            rng.shuffle(labels)
            chi2_perm, _, _, _ = stats.chi2_contingency(pd.crosstab(labels, sub[var].values))
            if chi2_perm >= chi2_obs:
                count += 1
        return {"variable": var, "test": f"Permutation chi-square ({n_perm:,} perms)",
                "statistic": chi2_obs, "df": str(dof), "p": (count + 1) / (n_perm + 1)}

    def anova_test(df, var, group_col):
        samples = [g[var].dropna().values for _, g in df.groupby(group_col)]
        f_stat, p = stats.f_oneway(*samples)
        return {"variable": var, "test": "One-way ANOVA", "statistic": f_stat,
                "df": f"{len(samples) - 1}, {sum(len(s) for s in samples) - len(samples)}", "p": p}

    # ================================================================
    # ONE RUN
    # ================================================================
    def run_demographic_tests(df, tag):
        print(f"\n{'=' * 70}\nDEMOGRAPHIC TESTS: {tag}  (n = {df[COL_GROUP].map(GROUP_NAMES).value_counts().to_dict()})\n{'=' * 70}")
        results = [chi_square_test(df, COL_SEX, COL_GROUP),
                   permutation_chi_square(df, COL_ETHNICITY, COL_GROUP)]
        results += [anova_test(df, v, COL_GROUP) for v in CONTINUOUS if v in df.columns]
        res = pd.DataFrame(results)
        res["p_FDR"] = multipletests(res["p"], method="fdr_bh")[1]
        res["sample"] = tag
        print(res[["variable", "test", "statistic", "df", "p", "p_FDR"]].to_string(
            index=False, float_format=lambda x: f"{x:.4f}"))

        # descriptives
        print("\nDescriptives (mean ± SD, ddof=1):")
        for v in CONTINUOUS:
            if v not in df.columns:
                continue
            parts = []
            for code, name in GROUP_NAMES.items():
                vals = df.loc[df[COL_GROUP] == code, v].dropna()
                parts.append(f"{name} {vals.mean():.2f} ± {vals.std(ddof=1):.2f} (n={len(vals)})")
            print(f"  {v:18s} " + " | ".join(parts))
        # Tukey post hoc for FDR-significant ANOVAs
        sig = res[(res["test"] == "One-way ANOVA") & (res["p_FDR"] < 0.05)]["variable"].tolist()
        ph = []
        for v in sig:
            sub = df[[COL_GROUP, v]].dropna()
            tk = pairwise_tukeyhsd(endog=sub[v], groups=sub[COL_GROUP].map(GROUP_NAMES), alpha=0.05)
            print(f"\nTukey HSD — {v}:\n{tk.summary()}")
            summ = pd.DataFrame(tk.summary().data[1:], columns=tk.summary().data[0])
            summ.insert(0, "variable", v)
            ph.append(summ)
        posthoc = pd.concat(ph, ignore_index=True) if ph else pd.DataFrame()
        posthoc["sample"] = tag if len(posthoc) else None

        res.to_csv(f"{output_dir}group_comparison_results_{tag}.csv", index=False)
        posthoc.to_csv(f"{output_dir}posthoc_tukey_results_{tag}.csv", index=False)
        print(f"\n+ Saved group_comparison_results_{tag}.csv, posthoc_tukey_results_{tag}.csv")
        return res, posthoc

    # ================================================================
    # RUN: full ASL sample (Table 1) and PET subsample (Supp. Table 1)
    # ================================================================
    df_demo = load_data()
    demo_full, posthoc_full = run_demographic_tests(asl_sample(df_demo), "full")   # Table 1: ASL sample

    pet_mask = df_demo[PET_ROI_COLS].notna().all(axis=1) if all(c in df_demo.columns for c in PET_ROI_COLS) \
               else pd.Series(True, index=df_demo.index)
    df_pet = df_demo[pet_mask].copy()
    demo_pet, posthoc_pet = run_demographic_tests(df_pet, "pet")
    print(f"[demotests] done in {time.time()-_t0:.0f} s")

# ============================================================================
# SECTION: DEMOGRAPHICS TABLE (Table 1)  [demotable]
# ============================================================================
if _run_section("demotable"):
    print("\n" + "#"*76 + f"\n# DEMOGRAPHICS TABLE (Table 1)\n" + "#"*76)
    _t0 = time.time()
    """
    Demographics and clinical characteristics: Table 1 (ASL sample) and the
    descriptive part of Supplementary Table 1 (PET subsample). Test statistics and
    p_FDR are taken from the demographic-tests section (group_comparison_results_*.csv).
    Medication rows use the columns "antidepressant", "benzodiazepine" (0/1) and
    "cpz_equivalent" (mg) and are omitted if the columns are absent.
    """

    import numpy as np
    import pandas as pd
    import statsmodels.api as sm
    from scipy import stats
    from scipy.stats import chi2_contingency, f_oneway
    import os

    output_dir = OUTPUT_DIR

    GROUP_COL   = "group"
    GROUP_NAMES = {0: "HC", 1: "CHR-P", 2: "FEP"}

    PET_ROI_COLS = ["amygdala_pet", "anterior_cingulate_pet", "associative_striatum_pet", "globus_pallidus_pet",
                    "hippocampus_pet", "midbrain_pet", "nucleus_accumbens_pet", "orbitofrontal_pet"]

    def make_table(df, tag):
        """tag 'full': ASL sample (Table 1); tag 'pet': PET subsample (Supplementary Table 1)."""
        df["group_name"] = df[GROUP_COL].map(GROUP_NAMES)
        groups = {name: df[df[GROUP_COL] == code]
                  for code, name in GROUP_NAMES.items()}
        ns = {name: len(g) for name, g in groups.items()}
        print(f"Sample sizes: {ns}")

        # ================================================================
        # HELPERS
        # ================================================================
        def mean_sd(series):
            v = series.dropna()
            if len(v) == 0:
                return "-"
            return f"{v.mean():.2f} ({v.std(ddof=1):.2f})"

        def anova_3(groups_dict, col):
            vals = [g[col].dropna().values for g in groups_dict.values()]
            vals = [v for v in vals if len(v) > 1]
            if len(vals) < 2:
                return np.nan, np.nan
            stat, p = f_oneway(*vals)
            return stat, p

        def fmt_p(p):
            if np.isnan(p):
                return "-"
            if p < .001:
                return "<.001"
            return f"{p:.3f}"

        def fmt_stat(s, decimals=3):
            if np.isnan(s):
                return "-"
            return f"{s:.{decimals}f}"

        # ================================================================
        # TABLE ROWS
        # Each row: dict with keys:
        #   Variable, Subvariable, HC, CHR-P, FEP, stat_label, stat, p
        # ================================================================
        rows = []

        def add_row(var, subvar, hc, chr_p, fep, stat_label="", stat=np.nan, p=np.nan):
            rows.append({
                "Variable":    var,
                "Subvariable": subvar,
                "HC":          hc,
                "CHR-P":       chr_p,
                "FEP":         fep,
                "stat_label":  stat_label,
                "stat":        fmt_stat(stat),
                "p":           fmt_p(p),
            })

        # ----------------------------------------------------------------
        # n participants
        # ----------------------------------------------------------------
        add_row("n participants", "",
                str(ns["HC"]), str(ns["CHR-P"]), str(ns["FEP"]),
                stat_label="-", stat=np.nan, p=np.nan)

        # ----------------------------------------------------------------
        # Sex: Male (Female)
        # ----------------------------------------------------------------
        sex_strs, sex_n_female = {}, {}
        for name, g in groups.items():
            n_f = int((g["sex"] == 1).sum())
            n_m = ns[name] - n_f
            sex_strs[name] = f"{n_m} ({n_f})"
            sex_n_female[name] = n_f

        ct_sex = pd.crosstab(df["group_name"], df["sex"])
        chi2_s, p_sex, dof_sex, _ = chi2_contingency(ct_sex)
        add_row("Sex: Male (Female)", "",
                sex_strs["HC"], sex_strs["CHR-P"], sex_strs["FEP"],
                stat_label=f"χ²({dof_sex})", stat=chi2_s, p=p_sex)

        # ----------------------------------------------------------------
        # Ethnicity
        # ----------------------------------------------------------------
        ct_eth = pd.crosstab(df["group_name"], df["Ethnicity"])
        chi2_e, p_eth, dof_eth, _ = chi2_contingency(ct_eth)
        expected = chi2_contingency(ct_eth)[3]
        min_exp  = expected.min()
        pct_low  = (expected < 5).sum() / expected.size * 100
        print(f"\nEthnicity chi-square validity: min expected={min_exp:.2f}, "
              f"{pct_low:.0f}% cells <5")
        if pct_low > 20:
            print("  WARNING: chi-square unreliable — consider reporting counts only")

        eth_cats = sorted(df["Ethnicity"].dropna().unique())
        for i, eth in enumerate(eth_cats):
            eth_strs = {}
            for name, g in groups.items():
                n_e = int((g["Ethnicity"] == eth).sum())
                pct = 100 * n_e / ns[name]
                eth_strs[name] = f"{n_e} ({pct:.0f}%)"
            stat_val = chi2_e if i == 0 else np.nan
            p_val    = p_eth  if i == 0 else np.nan
            add_row("Ethnicity" if i == 0 else "",
                    eth,
                    eth_strs["HC"], eth_strs["CHR-P"], eth_strs["FEP"],
                    stat_label=f"χ²({dof_eth})" if i == 0 else "",
                    stat=stat_val, p=p_val)

        # ----------------------------------------------------------------
        # Age — ANOVA
        # ----------------------------------------------------------------
        stat_a, p_a = anova_3(groups, "age")
        add_row("Age", "",
                mean_sd(groups["HC"]["age"]),
                mean_sd(groups["CHR-P"]["age"]),
                mean_sd(groups["FEP"]["age"]),
                stat_label="F", stat=stat_a, p=p_a)

        # ----------------------------------------------------------------
        # IQ and SOFAS (tested in demotests; were missing from the table)
        # ----------------------------------------------------------------
        for col, lab in [("Total IQ", "IQ (WAIS-III)"), ("SOFAS Past Month", "Global functioning (SOFAS past month)")]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
                groups = {name: df[df[GROUP_COL] == code] for code, name in GROUP_NAMES.items()}
                s_v, p_v = anova_3(groups, col)
                add_row(lab, "", *[mean_sd(g[col]) for g in groups.values()], stat_label="F", stat=s_v, p=p_v)
            else:
                print(f"[skip] '{col}' not in sheet - row omitted.")

        # ----------------------------------------------------------------
        # CAARMS (HC + CHR only; FEP uses PANSS)
        # ----------------------------------------------------------------
        for subvar, col in [("Positive", "CAARMS_positive"),
                            ("Negative", "CAARMS_negative")]:
            add_row("CAARMS" if subvar == "Positive" else "",
                    subvar,
                    mean_sd(groups["HC"][col]),
                    mean_sd(groups["CHR-P"][col]),
                    "-",
                    stat_label="-", stat=np.nan, p=np.nan)

        # ----------------------------------------------------------------
        # PANSS (FEP only)
        # ----------------------------------------------------------------
        for subvar, col in [("Positive", "PANSS_positive"),
                            ("Negative", "PANSS_negative"),
                            ("General",  "PANSS_general")]:
            add_row("PANSS" if subvar == "Positive" else "",
                    subvar,
                    "-", "-",
                    mean_sd(groups["FEP"][col]),
                    stat_label="-", stat=np.nan, p=np.nan)

        # ----------------------------------------------------------------
        # Anxiety (HAM-A) — all groups, ANOVA
        # ----------------------------------------------------------------
        df["Anxiety"]    = pd.to_numeric(df["Anxiety"],    errors="coerce")
        df["Depression"] = pd.to_numeric(df["Depression"], errors="coerce")
        # Rebuild groups after coercion
        groups = {name: df[df[GROUP_COL] == code] for code, name in GROUP_NAMES.items()}
        stat_anx, p_anx = anova_3(groups, "Anxiety")
        add_row("Anxiety (HAM-A)", "",
                mean_sd(groups["HC"]["Anxiety"]),
                mean_sd(groups["CHR-P"]["Anxiety"]),
                mean_sd(groups["FEP"]["Anxiety"]),
                stat_label="F", stat=stat_anx, p=p_anx)

        # ----------------------------------------------------------------
        # Depression (HAM-D) — all groups, ANOVA
        # ----------------------------------------------------------------
        stat_dep, p_dep = anova_3(groups, "Depression")
        add_row("Depression (HAM-D)", "",
                mean_sd(groups["HC"]["Depression"]),
                mean_sd(groups["CHR-P"]["Depression"]),
                mean_sd(groups["FEP"]["Depression"]),
                stat_label="F", stat=stat_dep, p=p_dep)

        # ----------------------------------------------------------------
        # Medication (omitted if the columns are absent); CPZ is mean (SD) over
        # medicated FEP (cpz > 0).
        # ----------------------------------------------------------------
        if "cpz_equivalent" in df.columns:
            fep_cpz = pd.to_numeric(groups["FEP"]["cpz_equivalent"], errors="coerce")
            add_row("Antipsychotics (CPZ, mg)", "", "-", "-",
                    f"{mean_sd(fep_cpz[fep_cpz > 0])}  [n = {int((fep_cpz > 0).sum())}]",
                    stat_label="-", stat=np.nan, p=np.nan)
        else:
            print("[skip] 'cpz_equivalent' not in sheet - antipsychotic dose row omitted "
                  "('Dose' is free text in mg of each drug and is not converted here).")
        if "Medication" in df.columns:
            print("[check] Medication entries and derived classes (group: entry -> classes; unrecognised):")
            for _g, _v in df[[GROUP_COL, "Medication"]].dropna().itertuples(index=False):
                _c, _n, _u = classify_medication(_v)
                if _c:
                    print(f"    {GROUP_NAMES[_g]:5s}: {str(_v)[:50]:50s} -> {', '.join(sorted(_c))}{'; UNRECOGNISED ' + str(_u) if _u else ''}")
        for col, lab in [("antipsychotic", "Antipsychotics (n prescribed)"),
                         ("antidepressant", "Antidepressants (n prescribed)"),
                         ("benzodiazepine", "Benzodiazepines (n prescribed)")]:
            if col in df.columns:
                add_row(lab, "", *[str(int((g[col] == 1).sum())) for g in groups.values()],
                        stat_label="-", stat=np.nan, p=np.nan)
            else:
                print(f"[skip] '{col}' not in sheet - row omitted.")

        # ----------------------------------------------------------------
        # Substance use
        # ----------------------------------------------------------------
        for col, lab in SUBSTANCE_COLS.items():
            if col not in df.columns:
                print(f"[skip] substance column '{col}' not in sheet - row omitted.")
                continue
            if set(df[col].dropna().unique()) <= {0, 1}:
                ct = pd.crosstab(df["group_name"], df[col])
                chi2_v, p_v, dof_v, _ = chi2_contingency(ct)
                add_row(lab, "", *[str(int((g[col] == 1).sum())) for g in groups.values()],
                        stat_label=f"χ²({dof_v})", stat=chi2_v, p=p_v)
            else:
                s_v, p_v = anova_3(groups, col)
                add_row(lab, "", *[mean_sd(g[col]) for g in groups.values()],
                        stat_label="F", stat=s_v, p=p_v)

        # ----------------------------------------------------------------
        # ROI volumes by group (<roi>_gmvol columns)
        # ----------------------------------------------------------------
        gm_cols = [c for c in df.columns if c.endswith("_gmvol")]
        if gm_cols:
            # Volumes are absolute (mm^3), which is the quantity relevant to partial-volume
            # effects; intracranial volume is not available, so group comparisons are
            # adjusted for sex and age (ANCOVA) rather than ICV-normalised.
            import statsmodels.formula.api as smf
            vol_rows = []
            for c in gm_cols:
                dd = df[["group_name", "sex", "age", c]].dropna().rename(columns={c: "vol"})
                try:
                    m = smf.ols("vol ~ C(group_name) + sex + age", data=dd).fit()
                    a = sm.stats.anova_lm(m, typ=2)
                    F_v, p_v = float(a.loc["C(group_name)", "F"]), float(a.loc["C(group_name)", "PR(>F)"])
                except Exception:
                    F_v, p_v = anova_3(groups, c)
                add_row("ROI volume (mm³; sex- and age-adjusted F)" if c == gm_cols[0] else "",
                        c.replace("_gmvol", "").replace("_", " ").title(),
                        *[mean_sd(g[c]) for g in groups.values()],
                        stat_label="F", stat=F_v, p=p_v)
                vol_rows.append({"roi": c.replace("_gmvol", ""), "F_adj_sex_age": F_v, "p": p_v,
                                 **{f"{k}_mean": g[c].mean() for k, g in groups.items()},
                                 **{f"{k}_sd": g[c].std(ddof=1) for k, g in groups.items()}})
            if tag == "full":
                pd.DataFrame(vol_rows).to_csv(f"{output_dir}roi_volumes_by_group.csv", index=False)
                print("+ Saved roi_volumes_by_group.csv (absolute volumes; group F adjusted for sex and age)")
        else:
            print("[skip] no '*_gmvol' columns in sheet - ROI volume rows omitted.")

        # ----------------------------------------------------------------
        # Global rCBF — all groups, ANOVA
        # ----------------------------------------------------------------
        stat_cbf, p_cbf = anova_3(groups, "global_cbf")
        add_row("Global rCBF", "",
                mean_sd(groups["HC"]["global_cbf"]),
                mean_sd(groups["CHR-P"]["global_cbf"]),
                mean_sd(groups["FEP"]["global_cbf"]),
                stat_label="F", stat=stat_cbf, p=p_cbf)

        # ================================================================
        # PRINT — manuscript format
        # ================================================================
        grp_cols = ["HC", "CHR-P", "FEP"]
        w_var, w_sub, w_grp, w_stat = 30, 12, 22, 12

        print("\n" + "="*100)
        print("DEMOGRAPHICS AND CLINICAL CHARACTERISTICS")
        print("="*100)

        header = (f"{'Variable':<{w_var}}"
                  f"{'':>{w_sub}}"
                  + "".join(f"{f'{g} (n={ns[g]})':>{w_grp}}" for g in grp_cols)
                  + f"{'Statistic':>{w_stat}}"
                  + f"{'p':>{w_stat}}")
        print(header)
        print("-" * len(header))

        for row in rows:
            var_str  = row["Variable"]
            sub_str  = row["Subvariable"]
            stat_str = (f"{row['stat_label']}={row['stat']}"
                        if row['stat_label'] not in ("-", "")
                        else row['stat_label'])
            line = (f"{var_str:<{w_var}}"
                    f"{sub_str:>{w_sub}}"
                    + "".join(f"{row[g]:>{w_grp}}" for g in grp_cols)
                    + f"{stat_str:>{w_stat}}"
                    + f"{row['p']:>{w_stat}}")
            print(line)

        print("="*100)
        print("Continuous variables: Mean (SD). "
              "Categorical variables: n (%) or n.")
        print("CAARMS used for HC and CHR-P; PANSS used for FEP.")
        print("Anxiety = HAM-A total; Depression = HAM-D total.")

        # ================================================================
        # EXPORT CSV
        # ================================================================
        out_df = pd.DataFrame(rows)[
            ["Variable", "Subvariable", "HC", "CHR-P", "FEP", "stat_label", "stat", "p"]]

        # test statistics and p values from the demographic-tests section; rows it
        # does not cover keep their own (uncorrected) p
        ROW_TO_TEST = {"Sex: Male (Female)": "sex", "Ethnicity": "Ethnicity", "Age": "age",
                       "IQ (WAIS-III)": "Total IQ", "Global functioning (SOFAS past month)": "SOFAS Past Month",
                       "Anxiety (HAM-A)": "Anxiety", "Depression (HAM-D)": "Depression",
                       "Global rCBF": "global_cbf"}
        out_df = out_df.rename(columns={"p": "p_uncorrected"})
        out_df["p_FDR"] = "-"
        try:
            gcr = pd.read_csv(f"{output_dir}group_comparison_results_{tag}.csv").set_index("variable")
            for i, r in out_df.iterrows():
                v = ROW_TO_TEST.get(r["Variable"])
                if v in gcr.index:
                    out_df.at[i, "stat"]  = f"{gcr.at[v, 'statistic']:.3f}"
                    out_df.at[i, "p_FDR"] = fmt_p(gcr.at[v, "p_FDR"])
                    out_df.at[i, "p_uncorrected"] = fmt_p(gcr.at[v, "p"])
            print("+ p_FDR / statistics merged from group_comparison_results_full.csv")
        except FileNotFoundError:
            print("[warn] group comparison results not found - run the demotests section first; "
                  "table written with uncorrected p only.")
        fname = "demographics_table.csv" if tag == "full" else "demographics_table_pet.csv"
        out_df.to_csv(f"{output_dir}{fname}", index=False)
        print(f"\n+ Saved {fname}")

    _all = load_data()
    print("\n--- Table 1: ASL sample ---")
    make_table(asl_sample(_all), "full")
    print("\n--- Supplementary Table 1: PET subsample ---")
    make_table(_all[_all[PET_ROI_COLS].notna().all(axis=1)].copy(), "pet")
    print(f"[demotable] done in {time.time()-_t0:.0f} s")

# ============================================================================
# SECTION: COUPLING INFLUENCE + REGIONAL SCATTER  [influence]
# ============================================================================
if _run_section("influence"):
    print("\n" + "#"*76 + f"\n# COUPLING INFLUENCE + REGIONAL SCATTER\n" + "#"*76)
    _t0 = time.time()
    """
    Influence of single participants on the hippocampal rCBF - regional
    alpha5-GABAAR coupling difference between CHR and HC, and the regional rCBF
    vs alpha5 scatter figure.

    The leave-one-out table from the coupling section reports how each group's r
    changes when one participant is dropped; it does not re-test the group
    difference. This section does, using the same definitions as the coupling section
    (residual-method partial correlation; Fisher Z with n - 3 - k; omnibus
    statistic = mean Fisher-z difference across ROIs; p = (b + 1) / (B + 1)):
      1. Case deletion: each HC and CHR participant is removed in turn and the
         omnibus statistic and ROI-wise Fisher Z tests are recomputed; the
         omnibus permutation test is re-run without each of the INFLUENCE_TOP
         most influential participants.
      2. Cook's distance per group x ROI on the covariate-adjusted values,
         summarised as the number of ROIs in which a participant exceeds 4/n.
      3. Percentile bootstrap CI for the omnibus statistic (participants
         resampled within group, covariate adjustment repeated per resample).
      4. The omnibus test with partial Spearman correlations.
    Outputs (-> Supplementary Table 14): coupling_influence_summary.csv,
    coupling_influence_case_deletion.csv, coupling_influence_cooks.csv,
    coupling_influence_spearman.csv.

    Figure (-> Supplementary Figure 9): for each ROI, alpha5-GABAAR V_T (x)
    against rCBF in the SAME ROI (y), by group, raw values, with the Pearson r
    per group; the partial r (age, sex, global CBF) is written to
    regional_rcbf_a5_correlations.csv.
    """
    import numpy as np
    import pandas as pd
    from scipy import stats
    import matplotlib.pyplot as plt

    INFLUENCE_TOP = 3
    I_SEED = "hippocampus_asl"
    I_COVS = ["age", "sex", "global_cbf"]
    I_K = len(I_COVS)
    I_ROIS = ["amygdala", "anterior_cingulate", "associative_striatum", "globus_pallidus",
              "hippocampus", "midbrain", "nucleus_accumbens", "orbitofrontal"]
    I_LABEL = {"amygdala": "Amygdala", "anterior_cingulate": "Anterior cingulate",
               "associative_striatum": "Associative striatum", "globus_pallidus": "Pallidum",
               "hippocampus": "Hippocampus", "midbrain": "Midbrain",
               "nucleus_accumbens": "Nucleus accumbens", "orbitofrontal": "Orbitofrontal cortex"}
    I_PET = [r + "_pet" for r in I_ROIS]
    I_COLORS = {"HC": "#85C1E9", "CHR": "#F7DC6F", "FEP": "#EC7063"}

    df_i = load_data()
    if SUBJECT_ID_COL not in df_i.columns:
        df_i[SUBJECT_ID_COL] = ["row%d" % i for i in df_i.index]
    df_c = df_i.dropna(subset=[I_SEED] + I_PET + I_COVS + ["group"]).copy()
    G_i = {"HC": df_c[df_c["group"] == 0].reset_index(drop=True),
           "CHR": df_c[df_c["group"] == 1].reset_index(drop=True)}
    print("Sample sizes:", {g: len(d) for g, d in G_i.items()})

    def i_resid(v, covs):
        Z = np.column_stack([np.ones(len(v)), covs])
        return v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]

    def i_adj(d, col, rank=False):
        v = d[col].values.astype(float); c = d[I_COVS].values.astype(float)
        if rank:
            v = stats.rankdata(v); c = np.column_stack([stats.rankdata(c[:, j]) for j in range(c.shape[1])])
        return i_resid(v, c)

    def i_r(d, roi, rank=False):
        return np.corrcoef(i_adj(d, I_SEED, rank), i_adj(d, roi, rank))[0, 1]

    def i_fz(r):
        return np.arctanh(np.clip(r, -0.9999, 0.9999))

    def i_meanz(d, rank=False):
        return np.mean([i_fz(i_r(d, roi, rank)) for roi in I_PET])

    def i_stat(d_hc, d_chr, rank=False):
        return i_meanz(d_chr, rank) - i_meanz(d_hc, rank)

    def i_perm(d_hc, d_chr, rank=False):
        obs = i_stat(d_hc, d_chr, rank)
        pooled = pd.concat([d_chr, d_hc], ignore_index=True); na = len(d_chr)
        rng = np.random.default_rng(RANDOM_SEED); null = np.empty(N_PERMUTATIONS)
        for b in range(N_PERMUTATIONS):
            idx = rng.permutation(len(pooled))
            null[b] = i_meanz(pooled.iloc[idx[:na]], rank) - i_meanz(pooled.iloc[idx[na:]], rank)
        return obs, (np.sum(np.abs(null) >= abs(obs)) + 1) / (N_PERMUTATIONS + 1)

    def i_bh(pv):
        pv = np.asarray(pv, float); n = len(pv); order = np.argsort(pv); adj = np.empty(n); c = 1.0
        for rank_, j in zip(range(n, 0, -1), order[::-1]):
            c = min(c, pv[j] * n / rank_); adj[j] = c
        return adj

    def i_fisher(d_hc, d_chr):
        if min(len(d_chr), len(d_hc)) - 3 - I_K <= 0:
            raise SystemExit("[influence] Fisher Z undefined: a group has n - 3 - k <= 0")
        se = np.sqrt(1 / (len(d_chr) - 3 - I_K) + 1 / (len(d_hc) - 3 - I_K))
        z = np.array([(i_fz(i_r(d_chr, roi)) - i_fz(i_r(d_hc, roi))) / se for roi in I_PET])
        pv = 2 * stats.norm.sf(np.abs(z))
        return z, pv, i_bh(pv)

    # ---- full sample
    obs_full, p_full = i_perm(G_i["HC"], G_i["CHR"])
    z_full, pv_full, pf_full = i_fisher(G_i["HC"], G_i["CHR"])
    summary = [{"analysis": "Full sample", "removed": "", "group": "", "n_HC": len(G_i["HC"]), "n_CHR": len(G_i["CHR"]),
                "omnibus_stat": obs_full, "omnibus_p_perm": p_full,
                "n_roi_p_lt_05": int((pv_full < .05).sum()), "n_roi_fdr_lt_05": int((pf_full < .05).sum())}]
    print(f"Full sample: omnibus {obs_full:+.3f}, p_perm={p_full:.4f}, {int((pf_full < .05).sum())}/8 ROIs after FDR")

    # ---- 1. case deletion on the test statistic
    rows = []
    for g in ("HC", "CHR"):
        for i in range(len(G_i[g])):
            d_hc = G_i["HC"].drop(index=i).reset_index(drop=True) if g == "HC" else G_i["HC"]
            d_ch = G_i["CHR"].drop(index=i).reset_index(drop=True) if g == "CHR" else G_i["CHR"]
            st = i_stat(d_hc, d_ch); z, pv, pf = i_fisher(d_hc, d_ch)
            rows.append({"group": g, "participant": G_i[g][SUBJECT_ID_COL].iloc[i], "row_in_group": i,
                         "omnibus_stat_without": st, "change_in_omnibus_stat": st - obs_full,
                         "pct_change": 100 * (st - obs_full) / obs_full,
                         "n_roi_p_lt_05": int((pv < .05).sum()), "n_roi_fdr_lt_05": int((pf < .05).sum()),
                         **{f"Z_{I_LABEL[r]}": zz for r, zz in zip(I_ROIS, z)}})
    cd = pd.DataFrame(rows).sort_values("change_in_omnibus_stat", key=np.abs, ascending=False).reset_index(drop=True)
    cd.to_csv(os.path.join(OUTPUT_DIR, "coupling_influence_case_deletion.csv"), index=False)
    for _, r_ in cd.head(INFLUENCE_TOP).iterrows():
        d_hc = G_i["HC"].drop(index=r_.row_in_group).reset_index(drop=True) if r_.group == "HC" else G_i["HC"]
        d_ch = G_i["CHR"].drop(index=r_.row_in_group).reset_index(drop=True) if r_.group == "CHR" else G_i["CHR"]
        o, pp = i_perm(d_hc, d_ch); z, pv, pf = i_fisher(d_hc, d_ch)
        summary.append({"analysis": "Participant removed", "removed": r_.participant, "group": r_.group,
                        "n_HC": len(d_hc), "n_CHR": len(d_ch), "omnibus_stat": o, "omnibus_p_perm": pp,
                        "n_roi_p_lt_05": int((pv < .05).sum()), "n_roi_fdr_lt_05": int((pf < .05).sum())})
        print(f"  without {r_.participant} ({r_.group}): omnibus {o:+.3f}, p_perm={pp:.4f}, {int((pf < .05).sum())}/8 ROIs after FDR")

    # ---- 2. Cook's distance (covariate-adjusted values), summarised per participant
    rows = []
    for g in ("HC", "CHR"):
        y = i_adj(G_i[g], I_SEED); n = len(y)
        for roi in I_ROIS:
            x = i_adj(G_i[g], roi + "_pet"); X = np.column_stack([np.ones(n), x])
            H = X @ np.linalg.inv(X.T @ X) @ X.T; h = np.diag(H); e = y - H @ y
            s2 = e @ e / (n - 2 - I_K)
            cook = (e ** 2 / (2 * s2)) * h / (1 - h) ** 2
            for i in range(n):
                rows.append({"group": g, "roi": I_LABEL[roi], "participant": G_i[g][SUBJECT_ID_COL].iloc[i],
                             "cooks_d": cook[i], "flag": bool(cook[i] > 4 / n)})
    ck = pd.DataFrame(rows)
    ck_sum = (ck[ck.flag].groupby(["group", "participant"]).agg(n_rois_cooks_gt_4_over_n=("roi", "count"), max_cooks_d=("cooks_d", "max"))
              .reset_index().sort_values("n_rois_cooks_gt_4_over_n", ascending=False))
    ck_sum.to_csv(os.path.join(OUTPUT_DIR, "coupling_influence_cooks.csv"), index=False)
    print("Cook's D > 4/n:\n" + (ck_sum.round(3).to_string(index=False) if len(ck_sum) else "  none"))

    # ---- 3. bootstrap CI for the omnibus statistic
    rng = np.random.default_rng(RANDOM_SEED); boot = np.empty(N_BOOT)
    for b in range(N_BOOT):
        boot[b] = i_stat(G_i["HC"].iloc[rng.integers(0, len(G_i["HC"]), len(G_i["HC"]))],
                         G_i["CHR"].iloc[rng.integers(0, len(G_i["CHR"]), len(G_i["CHR"]))])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    summary[0]["boot_ci_low"], summary[0]["boot_ci_high"] = lo, hi
    print(f"Bootstrap 95% CI for the omnibus statistic: [{lo:+.3f}, {hi:+.3f}]")

    # ---- 4. partial Spearman
    obs_s, p_s = i_perm(G_i["HC"], G_i["CHR"], rank=True)
    summary.append({"analysis": "Partial Spearman", "removed": "", "group": "", "n_HC": len(G_i["HC"]), "n_CHR": len(G_i["CHR"]),
                    "omnibus_stat": obs_s, "omnibus_p_perm": p_s})
    pd.DataFrame({"roi": [I_LABEL[r] for r in I_ROIS],
                  "rho_HC": [i_r(G_i["HC"], r, True) for r in I_PET], "rho_CHR": [i_r(G_i["CHR"], r, True) for r in I_PET],
                  "r_HC": [i_r(G_i["HC"], r) for r in I_PET], "r_CHR": [i_r(G_i["CHR"], r) for r in I_PET]}
                 ).to_csv(os.path.join(OUTPUT_DIR, "coupling_influence_spearman.csv"), index=False)
    print(f"Partial Spearman: omnibus {obs_s:+.3f}, p_perm={p_s:.4f}")
    pd.DataFrame(summary).to_csv(os.path.join(OUTPUT_DIR, "coupling_influence_summary.csv"), index=False)
    print("+ Saved coupling_influence_summary.csv, _case_deletion.csv, _cooks.csv, _spearman.csv")

    # ---- Supplementary Figure 9: rCBF vs alpha5 V_T within the same ROI
    need = [r + "_asl" for r in I_ROIS] + I_PET + I_COVS + ["group"]
    df_s = df_i.dropna(subset=need).copy()
    GS = {"HC": df_s[df_s["group"] == 0], "CHR": df_s[df_s["group"] == 1], "FEP": df_s[df_s["group"] == 2]}
    fig, axes = plt.subplots(2, 4, figsize=(17, 8.5)); rows = []
    for ax, roi in zip(axes.ravel(), I_ROIS):
        for g, d in GS.items():
            x = d[roi + "_pet"].values.astype(float); y = d[roi + "_asl"].values.astype(float)
            r_raw = np.corrcoef(x, y)[0, 1]
            c = d[I_COVS].values.astype(float)
            r_par = np.corrcoef(i_resid(x, c), i_resid(y, c))[0, 1]
            rows.append({"roi": I_LABEL[roi], "group": g, "n": len(d), "pearson_r_raw": r_raw, "partial_r_age_sex_globalCBF": r_par})
            ax.scatter(x, y, s=42, color=I_COLORS[g], edgecolor="k", linewidth=0.4, alpha=0.9, label=f"{g} r = {r_raw:+.2f}", zorder=3)
            m, b0 = np.polyfit(x, y, 1); xl = np.array([x.min(), x.max()])
            ax.plot(xl, m * xl + b0, color=I_COLORS[g], linewidth=2, zorder=2)
        ax.set_title(I_LABEL[roi], fontsize=12, fontweight="bold", loc="left")
        ax.legend(fontsize=8, frameon=False, loc="best"); ax.tick_params(labelsize=9)
        for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
    fig.supxlabel(r"$\alpha$5-GABA$_A$R availability (V$_T$)", fontsize=12)
    fig.supylabel("rCBF in the same region (ml/100 g/min)", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "figure_regional_rcbf_a5_scatter.svg"))
    plt.close(fig)
    pd.DataFrame(rows).to_csv(os.path.join(OUTPUT_DIR, "regional_rcbf_a5_correlations.csv"), index=False)
    print("+ Saved " + pubname("figure_regional_rcbf_a5_scatter.svg") + " and regional_rcbf_a5_correlations.csv")
    print(f"[influence] done in {time.time()-_t0:.0f} s")

# ============================================================================
# SECTION: PUBLICATION OUTPUTS (named figures/tables + manifest)  [publish]
# ============================================================================
if _run_section("publish"):
    print("\n" + "#"*76 + f"\n# PUBLICATION OUTPUTS (named figures/tables + manifest)\n" + "#"*76)
    _t0 = time.time()
    """
    Publication outputs: copies every figure and table that appears in the paper
    into OUTPUT_DIR/publication/ under its manuscript / supplement name, builds the
    two composite supplementary figures that have no single source file (HC
    reference matrices; Figure-4 control analyses), and writes manifest.csv
    mapping each publication name to the internal file it came from.

    Numbering follows the revised manuscript:
      Figure 2  rCBF covariance            Figure 3  alpha5 covariance
      Figure 4  hippocampal rCBF-alpha5 coupling
      Supplementary figures and tables are numbered in order of first mention in the main text:
      Supp Fig 1 HC reference matrices           Supp Fig 2 rCBF no-NAc
      Supp Fig 3 medication sensitivity          Supp Fig 4 alpha5 no-NAc
      Supp Fig 5 cross-modal correspondence      Supp Fig 6 Figure-4 control analyses
      Supp Fig 7 clinical correlations           Supp Fig 8 regional group differences
      Supp Fig 9 regional rCBF vs alpha5 scatter
      Table 1    demographics (full sample)
      Supp Table 1 demographic tests, PET subsample   Supp Table 2 primary perturbation results
      Supp Table 3 no-NAc perturbation results        Supp Table 4 non-Asian HC reference; ethnicity + IQ covariates
      Supp Table 5 substance use by group             Supp Table 6 substance-use covariates
      Supp Table 7 ROI volumes by group               Supp Table 8 ROI-volume adjustment; adjacent edges excluded
      Supp Table 9 global V_T covariate / normalisation   Supp Table 10 %SE of V_T by region
      Supp Table 11 imputed values / unstable fits excluded   Supp Table 12 cross-modal correspondence
      Supp Table 13 Fisher Z detail + omnibus         Supp Table 14 coupling sensitivity and influence
      Supp Table 15 CIC-atlas rerun
      Source data (not numbered in the supplement): edge-level deltaZ (Figures 2-3), coupling control analyses (Supp Fig 6)
      Group label: the clinical high-risk group is "CHR" in the data sheet, internal file names and
      the log, and is written "CHR-P" in every figure and publication table (see _chrp in CONFIG).
    File names match the wording used in the text ("Figure_2_rCBF_covariance_perturbation", "Supplementary_Figure_5A_crossmodal_correspondence",
    "Supplementary_Table_9_global_VT"); descriptions live in manifest.csv. Edit the names here if numbering changes.
    """
    import os, shutil, glob
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns

    pub = os.path.join(OUTPUT_DIR, "publication"); os.makedirs(pub, exist_ok=True)
    # remove figures left by earlier runs under superseded numbers
    _current = set(PUBLICATION_FIGURES.values())
    for _old in glob.glob(os.path.join(pub, "Supplementary_Figure_*.svg")) + glob.glob(os.path.join(pub, "Supplementary_Figure_*.png")):
        if os.path.splitext(os.path.basename(_old))[0] not in _current:
            os.remove(_old)
    # remove tables left by earlier runs under superseded names (all are rebuilt below)
    for _old in glob.glob(os.path.join(pub, "Supplementary_Table_*.xlsx")) + glob.glob(os.path.join(pub, "Source_data_*.xlsx")):
        os.remove(_old)
    manifest = []
    DESCRIPTIONS = {
     "Figure_2_rCBF_covariance_perturbation": "rCBF covariance perturbation (panels A–D)",
     "Figure_3_a5GABAAR_covariance_perturbation": "α5-GABAAR covariance perturbation (panels A–D)",
     "Supplementary_Figure_8_regional_group_differences": "regional group differences (Mann–Whitney)",
     "Supplementary_Figure_2_rCBF_covariance_noNAc": "rCBF covariance perturbation without NAc",
     "Supplementary_Figure_4_a5GABAAR_covariance_noNAc": "α5-GABAAR covariance perturbation without NAc",
     "Supplementary_Figure_3_medication_sensitivity": "medication sensitivity (unmedicated CHR)",
     "Supplementary_Figure_7_clinical_correlations": "perturbation scores vs clinical measures",
     "Supplementary_Figure_1_HC_reference_matrices": "HC reference partial-correlation matrices",
     "Table_1_demographics": "demographics, full sample (+ tests, Tukey)",
     "Supplementary_Table_1_demographics_PET_subsample": "demographics and tests, PET subsample",
     "Supplementary_Table_2_primary_perturbation": "primary perturbation results",
     "Supplementary_Table_3_noNAc_perturbation": "perturbation results without NAc",
     "Supplementary_Table_12_crossmodal_correspondence": "cross-modal correspondence",
     "Supplementary_Table_13_FisherZ_detail_omnibus": "Fisher Z detail (r, CI, Z, p, pFDR) and omnibus test",
     "Supplementary_Table_14_coupling_sensitivity": "coupling sensitivity: no global CBF, imputed excluded, influence of single participants",
     "Supplementary_Table_9_global_VT": "a5 perturbation with whole-brain V_T as covariate and after normalisation; HC reference matrices",
     "Supplementary_Table_15_CIC_atlas_rerun": "a5 perturbation on CIC-atlas analogues of the eight ROIs",
     "Supplementary_Table_4_ethnicity_IQ": "non-Asian HC reference; ethnicity + IQ covariates; reference-composition tests",
     "Supplementary_Table_5_substance_use": "substance use by group; user vs non-user tests",
     "Supplementary_Table_6_substance_covariates": "perturbation with current substance-use covariates (see log: 'substance covariates entered')",
     "Supplementary_Table_7_ROI_volumes": "ROI volumes by group",
     "Supplementary_Table_8_ROI_volume_adjacent_edges": "ROI-volume-adjusted perturbation; adjacent edges excluded; HC reference matrices; value-volume correlations",
     "Supplementary_Table_10_VT_pctSE": "%SE of regional V_T estimates",
     "Supplementary_Table_11_imputed_unstable_fits_excluded": "a5 perturbation excluding imputed values and unstable fits (%SE > 20%, > 50%)",
     "Source_data_Figures_2_3_edge_level_deltaZ": "edge-level mean deltaZ with HC reference r (values shown in Figures 2-3)",
     "Source_data_Supplementary_Figure_6_coupling_controls": "coupling control analyses plotted in Supplementary Figure 6",
    }


    def put(src_name, pub_stem, kind):
        """Figures are written under their publication name by the savefig hook in
        CONFIG; here we only record whether the file exists (and copy any that an
        older run left under the internal name)."""
        dst = os.path.join(pub, pub_stem + ".svg"); src = os.path.join(OUTPUT_DIR, src_name)
        if not os.path.isfile(dst) and os.path.isfile(src):
            shutil.copyfile(src, dst)
            if os.path.isfile(src.replace(".svg", ".png")): shutil.copyfile(src.replace(".svg", ".png"), dst.replace(".svg", ".png"))
        manifest.append({"publication_name": pub_stem, "description": DESCRIPTIONS.get(pub_stem, ""), "source": src_name,
                         "kind": kind, "status": "ok" if os.path.isfile(dst) else "MISSING"})

    def put_table(src_names, pub_stem, sheet_names=None):
        """Combine one or more CSVs into a single Excel workbook (one sheet each)."""
        found = [(s, os.path.join(OUTPUT_DIR, s)) for s in src_names if os.path.isfile(os.path.join(OUTPUT_DIR, s))]
        if not found:
            manifest.append({"publication_name": pub_stem, "description": DESCRIPTIONS.get(pub_stem, ""), "source": "; ".join(src_names), "kind": "table", "status": "MISSING"}); return
        with pd.ExcelWriter(os.path.join(pub, pub_stem + ".xlsx")) as xw:
            for i, (s, f) in enumerate(found):
                name = (sheet_names[src_names.index(s)] if sheet_names else os.path.splitext(s)[0])[:31]
                d_ = pd.read_csv(f)
                d_.columns = [_chrp(c) for c in d_.columns]
                for c_ in d_.columns:
                    if not pd.api.types.is_numeric_dtype(d_[c_]): d_[c_] = d_[c_].map(_chrp)
                d_.to_excel(xw, sheet_name=_chrp(name)[:31], index=False)
        missing = [s for s in src_names if s not in [f[0] for f in found]]
        manifest.append({"publication_name": pub_stem, "description": DESCRIPTIONS.get(pub_stem, ""), "source": "; ".join(src_names), "kind": "table",
                         "status": "ok" if not missing else f"partial (missing: {missing})"})

    # ---------------- composite 1: HC reference matrices (Supp Fig 1) ----------------
    refs = [("CBF", "rCBF", "partial r (age, sex, global CBF)"), ("PET", r"α5-GABA$_A$R", "partial r (age, sex)")]
    if all(os.path.isfile(os.path.join(OUTPUT_DIR, f"hc_reference_matrix_{m}.csv")) for m, _, _ in refs):
        fig, axes = plt.subplots(1, 2, figsize=(22, 9))
        for ax, (m, title, cbl) in zip(axes, refs):
            R = pd.read_csv(os.path.join(OUTPUT_DIR, f"hc_reference_matrix_{m}.csv"), index_col=0)
            short = [s.replace("Associative Striatum", "Assoc. striatum").replace("Anterior Cingulate", "Ant. cingulate") for s in R.index]
            R.index = short; R.columns = short
            mask = np.triu(np.ones_like(R, dtype=bool))
            sns.heatmap(R, mask=mask, cmap="RdBu_r", vmin=-1, vmax=1, center=0, annot=True, fmt="+.2f",
                        square=True, cbar_kws={"label": cbl, "shrink": 0.75, "pad": 0.02}, ax=ax, annot_kws={"size": 11})
            ax.set_title(f"HC reference partial-correlation matrix\n[{title}]", fontsize=14, fontweight="bold", loc="left", pad=12)
            ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right", fontsize=11)
            ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=11)
        fig.subplots_adjust(wspace=0.45, bottom=0.22, top=0.88)
        fig.savefig(os.path.join(OUTPUT_DIR, "figure_hc_reference_matrices.svg"), bbox_inches="tight")
        plt.close(fig)

    # ---------------- composite 2: Figure-4 control analyses (Supp Fig 6, panels A-D) ----------------
    ctrl = [("primary", "Primary (age, sex, global CBF)"), ("no_global_cbf", "No global-CBF adjustment"),
            ("no_covariates", "No covariates"), ("seed_orbitofrontal", "OFC rCBF seed"),
            ("seed_associative_striatum", "Assoc. striatum rCBF seed")]
    avail = [(k, lab) for k, lab in ctrl if os.path.isfile(os.path.join(OUTPUT_DIR, f"coupling_{k}.csv"))]
    has_ctrl = os.path.isfile(os.path.join(OUTPUT_DIR, "coupling_with_control_regions.csv"))
    if avail:
        fig, axes = plt.subplots(2 if has_ctrl else 1, 2, figsize=(22, 14 if has_ctrl else 7))
        axes = np.atleast_2d(axes)
        width = 0.8 / len(avail)
        def panel(ax, grp, col, ttl, runs, rois=None):
            for i, (k, lab) in enumerate(runs):
                d = pd.read_csv(os.path.join(OUTPUT_DIR, f"coupling_{k}.csv")); d = d[d["Group"] == grp]
                if rois is None: rois = list(d["ROI"])
                vals = d.set_index("ROI")[col].reindex(rois).values
                sig = d.set_index("ROI")["p_fdr"].reindex(rois).values < 0.05
                xx = np.arange(len(rois)) + (i - len(runs) / 2 + 0.5) * (0.8 / len(runs))
                ax.bar(xx, vals, 0.8 / len(runs), label=lab, edgecolor="black", linewidth=0.4)
                for xi, v, s in zip(xx, vals, sig):
                    if s: ax.text(xi, v + (0.02 if v >= 0 else -0.08), "*", ha="center", fontsize=12, fontweight="bold")
            ax.axhline(0, color="black", lw=0.8, ls="--")
            ax.set_xticks(np.arange(len(rois))); ax.set_xticklabels(rois, rotation=45, ha="right", fontsize=10)
            ax.set_title(ttl, fontsize=13, fontweight="bold", loc="left"); ax.legend(fontsize=9, ncol=2, loc="best")
            sns.despine(ax=ax); return rois
        panel(axes[0, 0], "HC", "r", "A. HC partial r, hippocampal rCBF vs regional V$_T$, by analysis", avail)
        panel(axes[0, 1], "CHR_vs_HC", "Fisher_Z", "B. CHR vs HC Fisher Z (covariate-adjusted SE), by analysis", avail)
        if has_ctrl:
            cr = [("with_control_regions", "Primary covariates, incl. control regions")]
            panel(axes[1, 0], "HC", "r", "C. HC partial r including cerebellar and whole-brain V$_T$ as control regions", cr)
            panel(axes[1, 1], "CHR_vs_HC", "Fisher_Z", "D. CHR vs HC Fisher Z including control regions", cr)
        fig.subplots_adjust(hspace=0.55, wspace=0.25, bottom=0.12, top=0.94)
        fig.savefig(os.path.join(OUTPUT_DIR, "figure_coupling_control_analyses.svg"), bbox_inches="tight")
        plt.close(fig)

    # ---------------- composite 3: cross-modal correspondence (Supp Fig 5, A over B) ----------------
    # The modality section writes two figures; they are stacked here from their PNGs.
    try:
        from PIL import Image
        pa = os.path.join(OUTPUT_DIR, "figure_modality_comparison_primary_8ROI.png")
        pb = os.path.join(OUTPUT_DIR, "figure_modality_rho_forest_primary_8ROI.png")
        if os.path.isfile(pa) and os.path.isfile(pb):
            A, B = Image.open(pa).convert("RGB"), Image.open(pb).convert("RGB")
            w = max(A.width, B.width)
            fig = plt.figure(figsize=(w / 300, (A.height + B.height) / 300), dpi=300)
            axA = fig.add_axes([0, B.height / (A.height + B.height), 1, A.height / (A.height + B.height)]); axA.imshow(A); axA.axis("off")
            axA.text(0.005, 0.98, "A", transform=axA.transAxes, fontsize=14, fontweight="bold", va="top")
            axB = fig.add_axes([0, 0, 1, B.height / (A.height + B.height)]); axB.imshow(B); axB.axis("off")
            axB.text(0.005, 0.98, "B", transform=axB.transAxes, fontsize=14, fontweight="bold", va="top")
            fig.savefig(os.path.join(OUTPUT_DIR, "figure_crossmodal_composite.svg"), dpi=300)
            plt.close(fig)
    except Exception as e:
        print(f"[warn] cross-modal composite not built: {e}")

    # ---------------- main figures (Figure 1, the circuit schematic, is not generated by the pipeline) ----------------
    put("figure_covariance_CBF.svg", "Figure_2_rCBF_covariance_perturbation", "figure")
    put("figure_covariance_PET.svg", "Figure_3_a5GABAAR_covariance_perturbation", "figure")
    put("figure_coupling_primary.svg", "Figure_4_hippocampal_rCBF_a5_coupling", "figure")
    # ---------------- supplementary figures ----------------
    put("figure_group_differences_raw_rois.svg", "Supplementary_Figure_8_regional_group_differences", "figure")
    put("figure_covariance_CBF_sensitivity_no_nacc.svg", "Supplementary_Figure_2_rCBF_covariance_noNAc", "figure")
    put("figure_covariance_PET_sensitivity_no_nacc.svg", "Supplementary_Figure_4_a5GABAAR_covariance_noNAc", "figure")
    put("figure_medication_sensitivity_combined.svg", "Supplementary_Figure_3_medication_sensitivity", "figure")
    put("figure_crossmodal_composite.svg", "Supplementary_Figure_5_crossmodal_correspondence", "figure")
    put("figure_perturbation_scores_clinical_measures.svg", "Supplementary_Figure_7_clinical_correlations", "figure")
    put("figure_hc_reference_matrices.svg", "Supplementary_Figure_1_HC_reference_matrices", "figure")
    put("figure_coupling_control_analyses.svg", "Supplementary_Figure_6_coupling_control_analyses", "figure")
    put("figure_regional_rcbf_a5_scatter.svg", "Supplementary_Figure_9_regional_rCBF_a5_scatter", "figure")
    # ---------------- tables ----------------
    put_table(["demographics_table.csv", "group_comparison_results_full.csv", "posthoc_tukey_results_full.csv"],
              "Table_1_demographics", ["Table1", "tests_full", "tukey_full"])
    put_table(["demographics_table_pet.csv", "group_comparison_results_pet.csv", "posthoc_tukey_results_pet.csv"],
              "Supplementary_Table_1_demographics_PET_subsample", ["Table_S1", "tests_pet", "tukey_pet"])
    put_table(["summary_statistics_CHR_CBF.csv", "summary_statistics_FEP_CBF.csv",
               "summary_statistics_CHR_PET.csv", "summary_statistics_FEP_PET.csv"],
              "Supplementary_Table_2_primary_perturbation", ["CHR_rCBF", "FEP_rCBF", "CHR_a5", "FEP_a5"])
    put_table(["summary_statistics_CHR_CBF_sensitivity_no_nacc.csv", "summary_statistics_FEP_CBF_sensitivity_no_nacc.csv",
               "summary_statistics_CHR_PET_sensitivity_no_nacc.csv", "summary_statistics_FEP_PET_sensitivity_no_nacc.csv"],
              "Supplementary_Table_3_noNAc_perturbation", ["CHR_rCBF", "FEP_rCBF", "CHR_a5", "FEP_a5"])
    put_table(["modality_comparison_primary_8ROI.csv"], "Supplementary_Table_12_crossmodal_correspondence", ["correspondence"])
    put_table(["coupling_primary.csv"], "Supplementary_Table_13_FisherZ_detail_omnibus", ["coupling_primary"])
    def stat_files(labels):
        """summary_statistics file / sheet-name pairs for CHR and FEP of each analysis label."""
        return [(f"summary_statistics_{g}_{lab}.csv", f"{g}_{lab.replace('_sensitivity_', '_')}") for lab in labels for g in ["CHR", "FEP"]]
    def put_pairs(pairs, pub_stem):
        put_table([p for p, _ in pairs], pub_stem, [n for _, n in pairs])

    put_pairs([("coupling_no_global_cbf.csv", "coupling_no_global_cbf"), ("coupling_no_imputed.csv", "coupling_no_imputed"),
               ("coupling_influence_summary.csv", "influence_summary"), ("coupling_influence_case_deletion.csv", "influence_case_deletion"),
               ("coupling_influence_cooks.csv", "influence_cooks"), ("coupling_influence_spearman.csv", "influence_spearman"),
               ("coupling_primary_leave_one_out.csv", "coupling_LOO")],
              "Supplementary_Table_14_coupling_sensitivity")
    put_pairs(stat_files(["PET_sensitivity_global_covariate", "PET_sensitivity_global_ratio"]) +
              [("hc_reference_matrix_PET.csv", "HC_ref_primary"),
               ("hc_reference_matrix_PET_sensitivity_global_covariate.csv", "HC_ref_global_covariate"),
               ("hc_reference_matrix_PET_sensitivity_global_ratio.csv", "HC_ref_global_ratio")],
              "Supplementary_Table_9_global_VT")
    put_table(["summary_statistics_CHR_PET_cic_atlas_8ROI.csv", "summary_statistics_FEP_PET_cic_atlas_8ROI.csv",
               "hc_reference_matrix_PET_cic_atlas_8ROI.csv"],
              "Supplementary_Table_15_CIC_atlas_rerun", ["CHR", "FEP", "HC_reference"])
    put_pairs(stat_files(["CBF_sensitivity_nonasian_ref", "PET_sensitivity_nonasian_ref",
                     "CBF_sensitivity_ethnicity_iq_cov", "PET_sensitivity_ethnicity_iq_cov"]) +
              [("reference_composition_tests.csv", "reference_composition")],
              "Supplementary_Table_4_ethnicity_IQ")
    put_table(["substance_use_counts.csv", "substance_use_tests.csv"],
              "Supplementary_Table_5_substance_use", ["substance_counts", "substance_tests"])
    put_pairs(stat_files(["CBF_sensitivity_substance_cov", "PET_sensitivity_substance_cov"]), "Supplementary_Table_6_substance_covariates")
    put_table(["roi_volumes_by_group.csv"], "Supplementary_Table_7_ROI_volumes", ["roi_volumes_by_group"])
    put_pairs(stat_files(["CBF_sensitivity_roivol_adjusted", "PET_sensitivity_roivol_adjusted"]) +
              [("summary_statistics_CBF_no_adjacent_edges.csv", "CBF_no_adjacent_edges"),
               ("summary_statistics_PET_no_adjacent_edges.csv", "PET_no_adjacent_edges"),
               ("hc_reference_matrix_CBF_sensitivity_roivol_adjusted.csv", "HC_ref_CBF_roivol"),
               ("hc_reference_matrix_PET_sensitivity_roivol_adjusted.csv", "HC_ref_PET_roivol"),
               ("roi_volume_value_correlations.csv", "roi_volume_vs_value")],
              "Supplementary_Table_8_ROI_volume_adjacent_edges")
    put_table(["vt_pctse_summary.csv"], "Supplementary_Table_10_VT_pctSE", ["pctSE_by_region"])
    put_pairs(stat_files(["PET_sensitivity_no_imputed", "PET_sensitivity_pctse_excluded_20pct",
                     "PET_sensitivity_pctse_gross_failures_removed"]),
              "Supplementary_Table_11_imputed_unstable_fits_excluded")
    put_table(["edge_level_deltaZ_CBF.csv", "edge_level_deltaZ_PET.csv"], "Source_data_Figures_2_3_edge_level_deltaZ", ["rCBF_edges", "a5_edges"])
    put_pairs([("coupling_no_covariates.csv", "coupling_no_cov"), ("coupling_seed_orbitofrontal.csv", "coupling_seed_OFC"),
               ("coupling_seed_associative_striatum.csv", "coupling_seed_AS"),
               ("coupling_with_control_regions.csv", "coupling_control_regions")],
              "Source_data_Supplementary_Figure_6_coupling_controls")

    man = pd.DataFrame(manifest)
    def _order(name):
        grp = 0 if name.startswith("Figure_") else 1 if name.startswith("Table_") else 2 if name.startswith("Supplementary_Figure_") else 3 if name.startswith("Supplementary_Table_") else 4
        num = _re.search(r"_(\d+)_", name)
        return (grp, int(num.group(1)) if num else 0)
    man = man.iloc[sorted(range(len(man)), key=lambda i: _order(man["publication_name"].iloc[i]))].reset_index(drop=True)
    man["description"] = man["description"].map(_chrp)
    man.to_csv(os.path.join(pub, "manifest.csv"), index=False)
    pd.set_option("display.max_colwidth", 60)
    print(man[["publication_name", "status", "description"]].to_string(index=False))
    print(f"\n+ publication outputs in {pub}  ({int((man['status']=='ok').sum())} ok, "
          f"{int(man['status'].str.startswith('MISSING').sum())} missing, "
          f"{int(man['status'].str.startswith('partial').sum())} partial)")
    print(f"[publish] done in {time.time()-_t0:.0f} s")


print("\nALL SECTIONS COMPLETE. Outputs in:", OUTPUT_DIR)
