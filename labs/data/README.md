# Lab 1 data

`lab1_synthetic.npz`: synthetic logistic-regression data built by the course (`make_lab1_data.py`, seed 1001):
2,000 points, 20 independent features whose scales spread geometrically over a factor of 30, one fixed orthogonal
matrix `R`, and labels drawn from a logistic model. Released with the course materials.

`lab1_dry_bean.npz`: the Dermason and Sira rows of the Dry Bean dataset (6,182 grains, 16 features measured from
images), from the UCI Machine Learning Repository: M. Koklu and I. A. Ozkan, Dry Bean Dataset,
https://doi.org/10.24432/C50S4B. Licensed under the Creative Commons Attribution 4.0 International license
(https://creativecommons.org/licenses/by/4.0/). Changes: only the two varieties kept, labels recoded as +1 for Sira
and -1 for Dermason, stored as NumPy arrays.

The Lab 1 notebook checks each file's SHA-256 before using it.
