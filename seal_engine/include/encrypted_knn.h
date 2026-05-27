#pragma once

#include "seal_context_manager.h"
#include <vector>
#include <string>

class EncryptedKNN {
public:
    EncryptedKNN(SealContextManager& ctx, int k = 5, int n_threads = 1);

    // Loads X_train and y_train from a CSV file where the last column is the label
    void load_model_from_csv(const std::string& filepath);

    // Predict a single test sample homomorphically
    double predict(const std::vector<double>& test_sample);

    // Predict a batch of test samples
    std::vector<double> predict_batch(const std::vector<std::vector<double>>& test_data);

private:
    SealContextManager& ctx_;
    int k_;
    int n_threads_;

    std::vector<std::vector<double>> X_train_;
    std::vector<double> y_train_;

    // Helper to compute sum of vector elements over SEAL slots
    seal::Ciphertext rotate_and_sum(seal::Ciphertext& ct, size_t num_features);
};
