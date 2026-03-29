#include "PolynomialRegression.h"
#include <cmath>
#include <stdexcept>
#include <algorithm>
#include <numeric>

// Constructeur
PolynomialRegression::PolynomialRegression(int degree, bool fit_intercept)
    : degree_(degree), fit_intercept_(fit_intercept) {
    if (degree_ < 1) throw std::invalid_argument("Degree must be >= 1");
}

// Transformation polynomiale : [1, x, x^2, ..., x^d]
Matrix PolynomialRegression::polynomialFeatures(const Matrix& X) const {
    if (X.empty() || X[0].empty())
        throw std::invalid_argument("Empty input matrix");
    if (X[0].size() != 1)
        throw std::invalid_argument("Only 1 feature supported in this naive version");

    size_t n = X.size();
    int n_poly = degree_ + 1;
    Matrix X_poly(n, Vector(n_poly));

    for (size_t i = 0; i < n; ++i) {
        double x = X[i][0];
        for (int j = 0; j <= degree_; ++j) {
            X_poly[i][j] = std::pow(x, j);
        }
    }

    // Si on ne veut pas d'intercept, on supprime la première colonne
    if (!fit_intercept_) {
        Matrix X_poly_no_int(n, Vector(degree_));
        for (size_t i = 0; i < n; ++i) {
            for (int j = 1; j <= degree_; ++j) {
                X_poly_no_int[i][j-1] = X_poly[i][j];
            }
        }
        return X_poly_no_int;
    }
    return X_poly;
}

// Transposition
Matrix PolynomialRegression::transpose(const Matrix& A) const {
    if (A.empty()) return {};
    size_t rows = A.size();
    size_t cols = A[0].size();
    Matrix T(cols, Vector(rows));
    for (size_t i = 0; i < rows; ++i)
        for (size_t j = 0; j < cols; ++j)
            T[j][i] = A[i][j];
    return T;
}

// Multiplication de deux matrices
Matrix PolynomialRegression::multiply(const Matrix& A, const Matrix& B) const {
    if (A.empty() || B.empty()) return {};
    size_t m = A.size();
    size_t n = A[0].size();
    size_t p = B[0].size();
    if (n != B.size()) throw std::invalid_argument("Incompatible matrix dimensions");

    Matrix C(m, Vector(p, 0.0));
    for (size_t i = 0; i < m; ++i)
        for (size_t k = 0; k < n; ++k)
            for (size_t j = 0; j < p; ++j)
                C[i][j] += A[i][k] * B[k][j];
    return C;
}

// Multiplication matrice * vecteur (vecteur colonne)
Matrix PolynomialRegression::multiply(const Matrix& A, const Vector& v) const {
    if (A.empty() || A[0].size() != v.size())
        throw std::invalid_argument("Incompatible dimensions");
    size_t m = A.size();
    Matrix res(m, Vector(1, 0.0));
    for (size_t i = 0; i < m; ++i)
        for (size_t j = 0; j < v.size(); ++j)
            res[i][0] += A[i][j] * v[j];
    return res;
}

// Inverse d'une matrice carrée (Gauss-Jordan, simple)
Matrix PolynomialRegression::inverse(const Matrix& A) const {
    size_t n = A.size();
    if (n == 0) throw std::invalid_argument("Empty matrix");
    if (A[0].size() != n) throw std::invalid_argument("Matrix not square");

    // Créer une matrice augmentée [A | I]
    Matrix aug(n, Vector(2 * n, 0.0));
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < n; ++j) {
            aug[i][j] = A[i][j];
        }
        aug[i][n + i] = 1.0;
    }

    // Élimination de Gauss-Jordan
    for (size_t i = 0; i < n; ++i) {
        // Chercher le pivot (valeur non nulle)
        size_t pivot = i;
        while (pivot < n && std::abs(aug[pivot][i]) < 1e-12) ++pivot;
        if (pivot == n) throw std::runtime_error("Singular matrix, cannot invert");
        if (pivot != i) std::swap(aug[i], aug[pivot]);

        // Normaliser la ligne i
        double diag = aug[i][i];
        for (size_t j = 0; j < 2 * n; ++j) aug[i][j] /= diag;

        // Éliminer les autres lignes
        for (size_t k = 0; k < n; ++k) {
            if (k != i) {
                double factor = aug[k][i];
                for (size_t j = 0; j < 2 * n; ++j) {
                    aug[k][j] -= factor * aug[i][j];
                }
            }
        }
    }

    // Extraire la partie droite (inverse)
    Matrix inv(n, Vector(n));
    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j < n; ++j)
            inv[i][j] = aug[i][n + j];
    return inv;
}

// Résolution par équations normales : β = (X^T X)^{-1} X^T y
Vector PolynomialRegression::solveNormalEquations(const Matrix& X_poly, const Vector& y) const {
    Matrix Xt = transpose(X_poly);               // d' × n
    Matrix XtX = multiply(Xt, X_poly);           // d' × d'
    Matrix XtX_inv = inverse(XtX);               // d' × d'
    Matrix Xt_y = multiply(Xt, y);               // d' × 1
    Matrix beta_mat = multiply(XtX_inv, Xt_y);   // d' × 1

    Vector beta(beta_mat.size());
    for (size_t i = 0; i < beta_mat.size(); ++i)
        beta[i] = beta_mat[i][0];
    return beta;
}

// Entraînement
void PolynomialRegression::fit(const Matrix& X, const Vector& y) {
    if (X.size() != y.size() || X.empty())
        throw std::invalid_argument("X and y size mismatch or empty");
    Matrix X_poly = polynomialFeatures(X);
    coefficients_ = solveNormalEquations(X_poly, y);
}

// Prédiction
Vector PolynomialRegression::predict(const Matrix& X) {
    if (coefficients_.empty())
        throw std::runtime_error("Model not trained yet");
    Matrix X_poly = polynomialFeatures(X);
    Vector preds(X_poly.size(), 0.0);
    for (size_t i = 0; i < X_poly.size(); ++i) {
        double sum = 0.0;
        for (size_t j = 0; j < coefficients_.size(); ++j) {
            sum += X_poly[i][j] * coefficients_[j];
        }
        preds[i] = sum;
    }
    return preds;
}