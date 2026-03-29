#ifndef POLYNOMIALREGRESSION_H
#define POLYNOMIALREGRESSION_H

#include "Regressor.h"

class PolynomialRegression : public Regressor {
private:
    int degree_;
    bool fit_intercept_;
    Vector coefficients_;

    // Fonctions internes pour les calculs matriciels simples
    Matrix polynomialFeatures(const Matrix& X) const;
    Matrix transpose(const Matrix& A) const;
    Matrix multiply(const Matrix& A, const Matrix& B) const;
    Matrix multiply(const Matrix& A, const Vector& v) const;
    Matrix inverse(const Matrix& A) const; // pour petites matrices (d+1)
    Vector solveNormalEquations(const Matrix& X_poly, const Vector& y) const;

public:
    // Constructeur explicite
    PolynomialRegression(int degree = 2, bool fit_intercept = true);

    // Méthodes imposées
    void fit(const Matrix& X, const Vector& y) override;
    Vector predict(const Matrix& X) override;

    // Accesseur (optionnel)
    Vector getCoefficients() const { return coefficients_; }
};

#endif