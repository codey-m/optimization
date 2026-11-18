# Optimization learner materials

Public learner notebooks for the Optimization course sequence, 6.7205.1x to 6.7205.4x. The current build holds
the Module 1, Module 2 and Module 4 labs described below.

## Start here

Open notebooks from their course pages and make a copy in Google Drive before working. Each lab's setup cell
downloads what it needs and checks file digests: Lab 1 its two data files, Lab 2 its steel and Hillstrom extracts,
and Lab 4 its package and provided code. Learners do not need to clone this repository.

The course pages link to notebooks by their path in this repository, `codey-m/optimization` on the `main` branch,
so renaming a notebook, moving it, or renaming the repository breaks its Colab button.

## Current notebook build

| Notebook | Learner work | Course location |
|---|---|---|
| [`labs/lab1_standardizing.ipynb`](labs/lab1_standardizing.ipynb) | Write the logistic regression gradient, heavy ball, AdaGrad and a Newton step; compare them with gradient descent and Adam on one dataset presented two ways, scaled and mixed; rerun the diagnostic on real Dry Bean measurements for checkpoint 3 | Lab 1, 6.7205.1x |
| [`labs/lab2_policy_evaluation.ipynb`](labs/lab2_policy_evaluation.ipynb) | Write importance-weighted rewards, policy advantages, bootstrap intervals and a comparison of two fixed policies; investigate misleading replay estimates, then apply the evaluator to steel-fault labels with simulated logging and a real randomized email experiment | Lab 2, 6.7205.2x; review build, not yet wired into the course |
| [`labs/lab4_exploitability.ipynb`](labs/lab4_exploitability.ipynb) | Write regret matching, the sequence form, counterfactual values and a best response; run CFR and its CFR+ refinements on a fixed-opening phantom tic-tac-toe; compare a head-to-head table with exploitability; submit the strategy from an issued run | Lab 4, 6.7205.4x |

The labs follow the courses' common pattern: changed readiness cases test whether the learner's functions
transfer beyond the notebook's examples; later checkpoints ask what a record must hold, which claims the evidence
supports, and what stays fixed in a next experiment. In Lab 4, exploitability is reported, never required.

Lab 2 is available as a student review notebook with four coding tasks and no saved outputs. Its solved reference
and assessment keys remain private. Fresh local reference execution and numerical checks pass; fresh Colab execution,
rendering, accessibility and Studio checks remain open. The Hillstrom use basis will be confirmed with the course
team before launch.

[Open Lab 2 in Colab](https://colab.research.google.com/github/codey-m/optimization/blob/main/labs/lab2_policy_evaluation.ipynb).
Make a copy before working; the notebook's coding tasks and reflections are not directly auto-graded.

## Lab runtime notes

- **Lab 1** needs only a CPU, with numpy and SciPy, which Colab provides. Its computation takes a few minutes on
  free Colab. The setup cell limits numpy to one thread, because extra threads slow these small problems down.
- **Lab 2** uses Python's standard library on a CPU. A full solved run took about 36 seconds locally; Colab runtime
  and learner completion time have not yet been measured. Data downloads use this repository.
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

Lab 2 also uses:

- [`lab2_steel.json`](labs/data/lab2_steel.json): a course-prepared split and fitted policies derived from
  Buscema, Terzi and Tastle's [Steel Plates Faults dataset](https://doi.org/10.24432/C5J88N), under
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Actions and logging are simulated; the notebook
  documents the transformations and distinguishes classification rewards from factory interventions.
- [`hillstrom/`](labs/data/hillstrom/): a four-field, 15,933-customer development extract from Kevin Hillstrom's
  2008 MineThatData email experiment. See its [dataset card](labs/data/hillstrom/README.md),
  [manifest](labs/data/hillstrom/manifest.json) and [rights notice](labs/data/hillstrom/RIGHTS.md). The course's
  proposed basis is fair use for this instructional activity; no CC licence or blanket downstream permission is
  asserted over the source data. Reserved evaluation customers are excluded.

Data stays on GitHub for the current build. A later Hugging Face migration should preserve these files for older
notebook copies and retain their payload checksums.

## The game package

Lab 4 uses [exp-a-spiel](https://github.com/gabrfarina/exp-a-spiel) by Gabriele Farina (MIT license), with a patch
that adds phantom tic-tac-toe with a fixed opening. [`third_party/exp-a-spiel/`](third_party/exp-a-spiel/) holds
the patch, the upstream license and the commit it applies to. This repository's CI builds a wheel from upstream
plus the patch and attaches it to a release; the notebook installs that wheel and checks its digest.

## For maintainers

Do not edit the notebooks, `labs/helpers/` or `labs/data/` by hand. `_workfiles/practice/build_practice.py` in
the private course repository, `codey-m/optimization_olx`, writes each notebook with its solved reference copy,
which stays private; `make_lab4_helpers.py` copies Lab 4's provided code here; and `make_lab1_data.py` wrote
Lab 1's data once. `make_lab2_data.py` builds the steel artifact, while
`make_lab2_hillstrom_delivery.py --public --build` writes the local public Hillstrom package from its source
and documentation templates. Neither command publishes files. Those data files are the source of truth: the notebook checks their digests, and the course's
checkpoint keys are computed from them, so rewriting one means rebuilding the notebook and the checkpoints. Nothing
with a solution in it belongs here. A changed patch
needs a new release tag; never move a tag a published notebook reads.
