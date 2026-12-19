# Air Quality Prediction

We use hourly readings from a gas sensor array to predict the CO level (Very low, Low,
Moderate, High or Very High). The data comes from the
[Air Quality UCI dataset](https://archive.ics.uci.edu/dataset/360/air+quality). We compared
three classifiers: a decision tree, a random forest and K nearest neighbors. The random
forest gave the best results.

![Python](https://img.shields.io/badge/Python-3.11%2B-blue?style=flat-square&logo=python&logoColor=white)
![scikit learn](https://img.shields.io/badge/scikit--learn-1.9%2B-orange?style=flat-square&logo=scikit-learn&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-UCI%20Air%20Quality-teal?style=flat-square&logo=open-access&logoColor=white)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg?style=flat-square)](LICENSE)
[![Report](https://img.shields.io/badge/Report-LaTeX%20PDF-darkgreen?style=flat-square)](report/main.pdf)

This was our CSE 422 Artificial Intelligence project (Section 14, Group 07, BRAC University).
Submitted by Arnab Das (19301029).

## Results

We kept 2,303 rows aside as a test set, so none of the models saw them during training.

| Model | Train accuracy | Test accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Decision tree | 0.9987 | 0.7416 | 0.7414 | 0.7416 | 0.7414 |
| Random forest | 0.9987 | 0.8137 | 0.8149 | 0.8137 | 0.8134 |
| K nearest neighbors (k = 3) | 0.8963 | 0.7794 | 0.7813 | 0.7794 | 0.7793 |

Precision, recall and F1 are weighted by class size. The decision tree and random forest both
scored almost perfectly on the training data (0.9987). On unseen rows the decision tree drops
to 0.7416, which is a clear case of overfitting. The random forest holds up better (0.8137)
because it averages 200 trees.

![Train and test accuracy](report/figs/accuracy_comparison.png)

![Test precision recall and F1](report/figs/prf_comparison.png)

Looking at the random forest by class, the F1 scores are 0.82 for Very low, 0.80 for Low,
0.85 for Moderate, 0.74 for High and 0.76 for Very High. Very High is the toughest class for
the model, and it is also the rarest: only 165 rows in the full dataset and 50 in the test set.

![Confusion matrices](report/figs/confusion_matrices.png)

Most of the remaining errors are between neighbouring classes, such as Low being predicted as
Moderate. Many of those hours fall close to the bin edges we used to build the target, so a
little confusion there is hard to avoid.

One caveat is worth keeping in mind: we split the rows at random, so hours close together in
time can land on both sides of the split. The test scores are probably a little optimistic
compared with forecasting a later month. A time based split would be a stricter test, and we
leave that for future work.

## Dataset

The raw UCI file has 9,357 rows and 15 columns, with missing sensor readings stored as -200.
We replaced -200 with NaN and dropped the rows where CO_GT is missing, since we cannot trust
their CO level. That leaves 7,674 rows for modelling. We also dropped NMHC_GT because 90.2%
of its values are missing.

CO_level is not a column in the raw UCI file. We made it by binning CO_GT:

| CO level | CO_GT range (mg/m3) | Rows |
|---|---|---:|
| Very low | below 1 | 1,556 |
| Low | 1 to below 2 | 2,569 |
| Moderate | 2 to below 4 | 2,660 |
| High | 4 to below 6 | 724 |
| Very High | 6 or more | 165 |

![Class distribution](report/figs/target_distribution.png)

Eleven numeric columns go into the models: PT08_S1_CO, C6H6_GT, PT08_S2_NMHC, Nox_GT,
PT08_S3_Nox, NO2_GT, PT08_S4_NO2, PT08_S5_O3, T, RH and AH. We leave out Date and Time.
CO_GT is left out too, because the target is built from it.

## How to run

First install the packages:

```bash
pip install -r requirements.txt
```

Then either run the script. It will download the dataset to `data/` if it is not there yet:

```bash
python air_quality_prediction.py
```

Or open the notebook and run all cells. If you want to run the notebook outside Colab you will
also need Jupyter, which we left commented out in `requirements.txt` as optional
(`pip install jupyterlab nbconvert`). The script writes the results table to
`results/metrics.csv` and saves the figures in `report/figs/`.

If you already have `AirQualityUCI.csv`, drop it into `data/`. The loader accepts both the raw
UCI file (semicolons between columns and commas for decimals) and a regular comma separated
file. On Google Colab you only need to upload the notebook, since it fetches the data on its
own.

To rebuild the report you need a LaTeX installation such as MiKTeX or TeX Live with `pdflatex`
on your PATH. Run it twice so the table of contents and references settle:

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

We split the data once, 70% for training and 30% for testing, keeping the class proportions
the same on both sides (a stratified split). Imputation and scaling are fitted after the split,
using only the training rows. Before splitting, we only drop columns that are more than 80%
missing, which removes NMHC_GT and nothing else.

Each model is a scikit-learn pipeline. The first step fills missing values with the column
median, again calculated from the training rows only. K nearest neighbors also gets a
MinMaxScaler step, since it relies on distances and cares about feature scales. We leave the
tree models unscaled: their splits depend only on the order of values, so scaling would not
change a thing for them.

## References

De Vito, S., Massera, E., Piga, M., Martinotto, L., & Di Francia, G. (2008). Air Quality [Dataset].
UCI Machine Learning Repository. https://doi.org/10.24432/C59K5F

U.S. Environmental Protection Agency (2022). Carbon Monoxide Pollution in Outdoor Air.
https://www.epa.gov/co-pollution

Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. Journal of Machine
Learning Research, 12, 2825 to 2830.

Licensed under the GNU General Public License version 3. See LICENSE.
