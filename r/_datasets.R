# Shared toy datasets reused across every ESL chapter notebook in this folder.
# Run via source("_datasets.R") as the first code cell of each chapter notebook.

suppressMessages({
  library(MASS)
  library(splines)
  library(rpart)
  library(nnet)
  library(e1071)
  library(randomForest)
  library(gbm)
  library(glmnet)
  library(class)
  library(cluster)
  library(mgcv)
  library(glasso)
  library(leaps)
})
set.seed(42)

## --- Dataset 1: 1-D regression toy, y = 2*sin(2*pi*x) + noise ---
n_reg1 <- 100
x1 <- sort(runif(n_reg1, 0, 1))
y1 <- 2 * sin(2 * pi * x1) + rnorm(n_reg1, 0, 0.5)

## --- Dataset 2: multi-feature regression, p=20, only 5 features truly matter ---
n_reg2 <- 100; p_reg2 <- 20
X2 <- matrix(rnorm(n_reg2 * p_reg2), nrow = n_reg2, ncol = p_reg2)
beta_true <- rep(0, p_reg2)
beta_true[1:5] <- c(3, -2, 1.5, 0, -1)   # feature 4 is a decoy with coef 0
y2 <- X2 %*% beta_true + rnorm(n_reg2, 0, 1)

## --- Dataset 3: two-moons binary classification (same formula as sklearn's make_moons) ---
make_moons <- function(n_samples = 300, noise = 0.25) {
  n_out <- n_samples %/% 2; n_in <- n_samples - n_out
  outer_x <- cos(seq(0, pi, length.out = n_out))
  outer_y <- sin(seq(0, pi, length.out = n_out))
  inner_x <- 1 - cos(seq(0, pi, length.out = n_in))
  inner_y <- 1 - sin(seq(0, pi, length.out = n_in)) - 0.5
  X <- rbind(cbind(outer_x, outer_y), cbind(inner_x, inner_y))
  y <- c(rep(0, n_out), rep(1, n_in))
  X <- X + matrix(rnorm(length(X), 0, noise), nrow(X), ncol(X))
  colnames(X) <- c("x1", "x2")
  list(X = X, y = y)
}
moons <- make_moons(300, noise = 0.25)
X3 <- moons$X; y3 <- moons$y

## --- Dataset 4: iris (multiclass, base R) ---
X4 <- as.matrix(iris[, 1:4])
y4 <- iris$Species

cat("Toy datasets ready:\n")
cat(sprintf("  reg1 (1D):       x1[%d], y1[%d]\n", length(x1), length(y1)))
cat(sprintf("  reg2 (multi-p):  X2[%d,%d], y2[%d]\n", nrow(X2), ncol(X2), length(y2)))
cat(sprintf("  moons (2-class): X3[%d,%d], y3[%d], classes=%s\n", nrow(X3), ncol(X3), length(y3), paste(unique(y3), collapse=",")))
cat(sprintf("  iris (3-class):  X4[%d,%d], y4[%d], classes=%s\n", nrow(X4), ncol(X4), length(y4), paste(levels(y4), collapse=",")))
