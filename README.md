# Optimization learner materials

Public learner notebooks for the Optimization course sequence, 6.7205.1x to 6.7205.4x. The current build holds
the Module 1 and Module 4 labs described below.

## Start here

Open notebooks from their course pages and make a copy in Google Drive before working. Each lab's setup cell
downloads what it needs from this repository and checks every file's digest: Lab 1 its two data files, Lab 4 its
package and provided code. Learners do not need to clone this repository.

The course pages link to notebooks by their path in this repository, `codey-m/optimization` on the `main` branch,
so renaming a notebook, moving it, or renaming the repository breaks its Colab button.

## Current notebook build

| Notebook | Learner work | Course location |
|---|---|---|
| [`labs/lab1_standardizing.ipynb`](labs/lab1_standardizing.ipynb) | Write the logistic regression gradient, heavy ball, AdaGrad and a Newton step; compare them with gradient descent and Adam on one dataset presented two ways, scaled and mixed; rerun the diagnostic on real Dry Bean measurements for checkpoint 3 | Lab 1, 6.7205.1x |
| [`labs/lab4_exploitability.ipynb`](labs/lab4_exploitability.ipynb) | Write regret matching, the sequence form, counterfactual values and a best response; run CFR and its CFR+ refinements on a fixed-opening phantom tic-tac-toe; compare a head-to-head table with exploitability; submit the strategy from an issued run | Lab 4, 6.7205.4x |

The labs follow the courses' common pattern: changed readiness cases test whether the learner's functions
transfer beyond the notebook's examples; later checkpoints ask what a record must hold, which claims the evidence
supports, and what stays fixed in a next experiment. In Lab 4, exploitability is reported, never required.

## Lab runtime notes

- **Lab 1** needs only a CPU, with numpy and SciPy, which Colab provides. Its computation takes a few minutes on
  free Colab. The setup cell limits numpy to one thread, because extra threads slow these small problems down.
- **Lab 4** runs on CPU threads; a GPU adds nothing. Its game, phantom tic-tac-toe with both opening moves fixed,
  has 76,259 information sets. On free Colab one traversal with the learner's own functions takes about a
  second, and the notebook's computation about 15 minutes in all.
- The submission is the average strategy from the learner's issued run, in the format of the original course
  challenge: a zipped NumPy array, one row per information set, nine columns.

## Data

[`labs/data/`](labs/data/) holds Lab 1's two data files, described in [its README](labs/data/README.md):

- `lab1_synthetic.npz`: synthetic logistic regression data built for the course.
- `lab1_dry_bean.npz`: the Dermason and Sira rows of the Dry Bean dataset from the UCI Machine Learning
  Repository, by M. Koklu and I. A. Ozkan ([doi:10.24432/C50S4B](https://doi.org/10.24432/C50S4B)), used under the
  [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/) license. Only the two varieties
  are kept, and the labels are recoded as +1 and -1.

## The game package

Lab 4 uses [exp-a-spiel](https://github.com/gabrfarina/exp-a-spiel) by Gabriele Farina (MIT license), with a patch
that adds phantom tic-tac-toe with a fixed opening. [`third_party/exp-a-spiel/`](third_party/exp-a-spiel/) holds
the patch, the upstream license and the commit it applies to. This repository's CI builds a wheel from upstream
plus the patch and attaches it to a release; the notebook installs that wheel and checks its digest.

## For maintainers

Do not edit the notebooks, `labs/helpers/` or `labs/data/` by hand. `_workfiles/practice/build_practice.py` in
the private course repository, `codey-m/optimization_olx`, writes each notebook with its solved reference copy,
which stays private; `make_lab4_helpers.py` copies Lab 4's provided code here; and `make_lab1_data.py` wrote
Lab 1's data once. Those data files are the source of truth: the notebook checks their digests, and the course's
checkpoint keys are computed from them, so rewriting one means rebuilding the notebook and the checkpoints. Nothing
with a solution in it belongs here. A changed patch
needs a new release tag; never move a tag a published notebook reads.
