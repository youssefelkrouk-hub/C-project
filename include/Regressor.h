#ifndef REGRESSOR_H
#define REGRESSOR_H

#include "SupervisedModel.h"
#include <cmath>
#include <stdexcept>

class Regressor : public SupervisedModel {
public:
    virtual ~Regressor() = default;

    // Implémentation par défaut du score R²
    double score(const Matrix& X, const Vector& y) override {
        Vector y_pred = predict(X);
        return r2_score(y, y_pred);
    }

protected:
    static double r2_score(const Vector& y_true, const Vector& y_pred) {
        if (y_true.size() != y_pred.size() || y_true.empty()) {
            throw std::invalid_argument("Invalid arguments for R² score");
        }
        double ss_res = 0.0; // somme des carrés des résidus
        double ss_tot = 0.0; // somme des carrés totaux
        double y_mean = 0.0;

        for (double v : y_true) y_mean += v;
        y_mean /= y_true.size();

        for (size_t i = 0; i < y_true.size(); ++i) {
            double resid = y_true[i] - y_pred[i];
            ss_res += resid * resid;
            double dev = y_true[i] - y_mean;
            ss_tot += dev * dev;
        }

        if (ss_tot == 0.0) return 1.0;
        return 1.0 - (ss_res / ss_tot);
    }
};

#endif