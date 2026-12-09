# The Elements of Statistical Learning — Notebook Guide

One notebook per chapter (18 chapters, 2 languages = 36 notebooks) companion to *The Elements of Statistical
Learning* (2nd ed.) by Hastie, Tibshirani & Friedman. Each chapter notebook is organized into subsections — theory
(with the key formulas) immediately followed by a runnable demo of that specific idea.

- `python/ch01_introduction.ipynb` … `python/ch18_high_dimensional_problems.ipynb` — Python (numpy, pandas,
  scikit-learn, matplotlib, statsmodels). Shared toy datasets live in `python/_datasets.py`.
- `r/ch01_introduction.ipynb` … `r/ch18_high_dimensional_problems.ipynb` — R (MASS, splines, rpart, nnet, e1071,
  randomForest, gbm, glmnet, class, cluster, mgcv, glasso, leaps). Shared toy datasets live in `r/_datasets.R`.

Both languages use the same synthetic/toy datasets (1D and multi-feature regression, two-moons classification,
iris) so results are directly comparable. All 36 notebooks have been executed end-to-end with no errors.

## Chapters

1. Introduction
2. Overview of Supervised Learning
3. Linear Methods for Regression
4. Linear Methods for Classification
5. Basis Expansions and Regularization
6. Kernel Smoothing Methods
7. Model Assessment and Selection
8. Model Inference and Averaging
9. Additive Models, Trees, and Related Methods
10. Boosting and Additive Trees
11. Neural Networks
12. Support Vector Machines and Flexible Discriminants
13. Prototype Methods and Nearest-Neighbors
14. Unsupervised Learning
15. Random Forests
16. Ensemble Learning
17. Undirected Graphical Models
18. High-Dimensional Problems: p ≫ N
