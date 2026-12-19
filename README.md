# Air Quality Prediction

This project predicts the CO level (Very low, Low, Moderate, High, Very High) from hourly
gas sensor measurements in the [Air Quality UCI dataset](https://archive.ics.uci.edu/dataset/360/air+quality).
We tried three classifiers: a decision tree, a random forest and K nearest neighbors.
The random forest worked best.

![Python](https://img.shields.io/badge/Python-3.11%2B-blue?style=flat-square&logo=python&logoColor=white)
![scikit learn](https://img.shields.io/badge/scikit--learn-1.9%2B-orange?style=flat-square&logo=scikit-learn&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-UCI%20Air%20Quality-teal?style=flat-square&logo=open-access&logoColor=white)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg?style=flat-square)](LICENSE)
[![Report](https://img.shields.io/badge/Report-LaTeX%20PDF-darkgreen?style=flat-square)](report/main.pdf)

Course: CSE 422, Artificial Intelligence. Section 14, Group 07, BRAC University.
Submitted by Arnab Das (19301029). First submitted 6 January 2025. This copy was revised in December 2026.

## Results

Test set has 2,303 rows that the models never saw during training.

| Model | Train accuracy | Test accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Decision tree | 0.9987 | 0.7416 | 0.7414 | 0.7416 | 0.7414 |
| Random forest | 0.9987 | 0.8137 | 0.8149 | 0.8137 | 0.8134 |
| K nearest neighbors (k = 3) | 0.8963 | 0.7794 | 0.7813 | 0.7794 | 0.7793 |

Precision, recall and F1 are weighted by class size. The decision tree and random forest both fit
the training rows almost perfectly. The tree then loses the most on unseen rows, which is what
overfitting looks like in practice. The random forest keeps more of its training performance
because it averages 200 trees.

![Train and test accuracy](report/figs/accuracy_comparison.png)

![Test precision recall and F1](report/figs/prf_comparison.png)

Per class, the random forest gets F1 scores of 0.82 (Very low), 0.80 (Low), 0.85 (Moderate),
0.74 (High) and 0.76 (Very High). Very High is the hardest level. It is also the rarest, with
only 165 rows in the whole dataset and 50 rows in the test set.

![Confusion matrices](report/figs/confusion_matrices.png)

Most of the remaining mistakes are between neighbouring levels, for example Low predicted as
Moderate. Those hours are near the bin edges used to define the target, so some confusion is
expected no matter which model we use.

## Dataset

The raw UCI file has 9,357 rows and 15 columns. Missing sensor readings are stored as -200.
After replacing -200 with NaN and dropping the rows whose CO_GT value is missing (their CO level
cannot be trusted), 7,674 rows remain for modelling. NMHC_GT was dropped as a column because
90.2% of its values are missing.

The target, CO_level, does not exist in the original UCI file. We created it by binning CO_GT:

| CO level | CO_GT range (mg/m3) | Rows |
|---|---|---:|
| Very low | below 1 | 1,556 |
| Low | 1 to below 2 | 2,569 |
| Moderate | 2 to below 4 | 2,660 |
| High | 4 to below 6 | 724 |
| Very High | 6 or more | 165 |

![Class distribution](report/figs/target_distribution.png)

Eleven numeric columns are used as inputs: PT08_S1_CO, C6H6_GT, PT08_S2_NMHC, Nox_GT,
PT08_S3_Nox, NO2_GT, PT08_S4_NO2, PT08_S5_O3, T, RH and AH. Date and Time are not used.
CO_GT is also not used as an input, because the target is built from it. Feeding it to the
models was the main bug in the first version, and it is why the decision tree appeared to score
a perfect 1.0000.

## How to run

Install the packages first:

```bash
pip install -r requirements.txt
```

Then either run the script, which downloads the dataset if it is not already in `data/`:

```bash
python air_quality_prediction.py
```

or open the notebook and run all cells (for local notebook use you also need Jupyter, which
is commented out in `requirements.txt` as optional: `pip install jupyterlab nbconvert`).
The script writes the results table to `results/metrics.csv` and saves the figures in
`report/figs/`.

If you already have a copy of `AirQualityUCI.csv`, put it in `data/`. Both the original UCI
file (semicolons between columns, commas as decimal marks) and a normal comma separated file
work. On Google Colab you can upload the notebook alone and run it, since the data downloads
itself.

To rebuild the report (this needs a LaTeX installation such as MiKTeX or TeX Live, with
`pdflatex` on your PATH; run it twice so the contents list and references settle):

```bash
cd report
pdflatex main.tex
pdflatex main.tex
```

## Files in this repo

```
CSE422_Lab_Fall24_Section14_Group07_Project_Code.ipynb   notebook, runs top to bottom
air_quality_prediction.py                                 same pipeline as a script
requirements.txt                                          python packages needed
data/                                                     dataset goes here (downloaded automatically)
results/metrics.csv                                       results table from the last run
report/main.tex                                           report source
report/main.pdf                                           compiled report, 9 pages
report/figs/                                              figures used in the report and above
```

## How the modelling works

The data is split once, 70% training and 30% test, with stratification so that every CO level
appears in both parts in the same proportion. Imputation and scaling are fitted after this
split, on the training rows only. The one unsupervised decision made beforehand is dropping
columns that are more than 80% missing (above); computed on the training rows alone it drops
the same single column, NMHC_GT.

Each model is a pipeline. The first step fills missing values with the column median, calculated
on the training rows only. K nearest neighbors also gets a MinMaxScaler step, because it measures
distances and is sensitive to the scale of each column. The decision tree and random forest do
not get a scaler. Their splits only depend on the order of values, so scaling would not change
anything for them.

In the first version the scaler was fitted on the whole dataset before the split, which leaks
information from the test rows into training. It also reused a single scaler object for every
column. Both problems are gone now.

## What was wrong in the first version

Testing accuracy in the first version was 1.0000 (decision tree), 0.9968 (random forest) and
0.8857 (KNN). Those numbers came from mistakes, not from good models. The list below is what we
changed, roughly in order of how much it mattered.

1. CO_GT was used as an input feature while the target was derived from CO_GT. Models only had
   to memorise the bin thresholds. CO_GT is now excluded from the inputs.
2. Imputation and scaling were fitted on all rows before splitting. They now happen inside
   pipelines fitted on the training rows only.
3. Rows with missing CO_GT kept labels that had been assigned from the -200 sentinel value, and
   their CO_GT was then filled with the mean. Those 1,683 rows are now dropped.
4. Precision and recall were called with the arguments swapped, and the confusion matrices were
   transposed. Both now use (y_true, y_pred).
5. Precision and recall were micro averaged, which in a multiclass problem just gives the
   accuracy again. We report weighted averages and a per class report instead.
6. Columns were selected by position with slices such as `iloc[:, 2:14]`. These broke whenever
   a column was dropped, and they excluded AH from imputation entirely. Columns are now
   selected by name.
7. Date and Time were label encoded and used as features, and the first correlation matrix was
   computed on those encoded timestamps. Timestamps are now dropped.
8. There was no stratification and no fixed random seed for the models, so results changed
   between runs. The seed is now fixed everywhere.
9. The notebook hard coded a Google Colab path and assumed a modified CSV that was never
   uploaded. The data is now found locally or downloaded from UCI.
10. The notebook had grown to 133 cells, many of them unused helper functions, and a few cells
    started with indentation that raised an error on a clean run. It is now 13 cells and runs
    from top to bottom without errors.

One thing to keep in mind about the results above: the split is random, so similar neighbouring
hours can end up on both sides. The test scores are probably a bit optimistic compared with
predicting on a later month. A split by time would be a stricter test for future work.

## References

De Vito, S., Massera, E., Piga, M., Martinotto, L., & Di Francia, G. (2008). Air Quality [Dataset].
UCI Machine Learning Repository. https://doi.org/10.24432/C59K5F

U.S. Environmental Protection Agency (2022). Carbon Monoxide Pollution in Outdoor Air.
https://www.epa.gov/co-pollution

Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. Journal of Machine
Learning Research, 12, 2825 to 2830.

Licensed under the GNU General Public License version 3. See LICENSE.
