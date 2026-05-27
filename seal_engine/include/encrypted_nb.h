#pragma once

#include "seal_context_manager.h"
#include <vector>
#include <string>

class EncryptedNB {
public:
    EncryptedNB(SealContextManager& ctx, int n_threads = 1);

    // Loads NB parameters from a CSV file
    void load_model_from_csv(const std::string& filepath);

    // Predict a single test sample homomorphically
    double predict(const std::vector<double>& test_sample);

    // Predict a batch of test samples
    std::vector<double> predict_batch(const std::vector<std::vector<double>>& test_data);

private:
    SealContextManager& ctx_;
    int n_threads_;
    
    std::vector<double> class_log_priors_;
    std::vector<std::vector<double>> means_;
    std::vector<std::vector<double>> variances_;

    // Pre-computed values
    std::vector<std::vector<double>> log_norms_;
    std::vector<std::vector<double>> inv_2var_;

    // Helper to compute sum of vector elements over SEAL slots
    seal::Ciphertext rotate_and_sum(seal::Ciphertext& ct, size_t num_features);
};
