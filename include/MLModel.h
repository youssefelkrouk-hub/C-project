#ifndef MLMODEL_H
#define MLMODEL_H

#include <vector>

using Matrix = std::vector<std::vector<double>>;
using Vector = std::vector<double>;

class MLModel {
public:
    virtual void fit(const Matrix& X, const Vector& y) = 0;
    virtual Vector predict(const Matrix& X) = 0;
    virtual double score(const Matrix& X, const Vector& y) = 0;
    virtual ~MLModel() = default;
};

#endif