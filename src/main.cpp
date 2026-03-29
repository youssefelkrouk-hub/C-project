#include "PolynomialRegression.h"
#include <iostream>
#include <iomanip>
#include <random>
using namespace std;
int main() {
    // Génération de données synthétiques : y = 1 + 2x - 0.5x^2 + 0.1x^3 + bruit
    random_device rd;
    mt19937 gen(rd());
    uniform_real_distribution<> x_dist(-3.0, 3.0);
    normal_distribution<> noise_dist(0.0, 0.2);

    const int N = 200;
    Matrix X(N, Vector(1));
    Vector y(N);

    for (int i = 0; i < N; ++i) {
        double x = x_dist(gen);
        X[i][0] = x;
        double y_true = 1.0 + 2.0*x - 0.5*x*x + 0.1*x*x*x;
        y[i] = y_true + noise_dist(gen);
    }

    // Séparation train/test (80% / 20%)
    int train_size = static_cast<int>(0.8 * N);
    Matrix X_train(X.begin(), X.begin() + train_size);
    Vector y_train(y.begin(), y.begin() + train_size);
    Matrix X_test(X.begin() + train_size, X.end());
    Vector y_test(y.begin() + train_size, y.end());

    // Test de différents degrés
    cout << std::fixed << std::setprecision(4);
    cout << "=== Polynomial Regression ===\n";
    cout << "Degree\tTrain R²\tTest R²\n";
    cout << "--------------------------------\n";

    for (int deg = 1; deg <= 5; ++deg) {
        PolynomialRegression model(deg, true);
        model.fit(X_train, y_train);
        double train_score = model.score(X_train, y_train);
        double test_score = model.score(X_test, y_test);
        cout << deg << "\t" << train_score << "\t\t" << test_score << "\n";
    }

    // Meilleur modèle : degré 3
    PolynomialRegression best(3, true);
    best.fit(X_train, y_train);
    Vector coeffs = best.getCoefficients();
    cout << "\nCoefficients for degree 3:\n";
    for (size_t i = 0; i < coeffs.size(); ++i)
        cout << "beta" << i << " = " << coeffs[i] << "\n";
    cout << "Test R² = " << best.score(X_test, y_test) << "\n";

    return 0;
}