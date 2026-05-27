#pragma once

#include "seal_context_manager.h"
#include <vector>
#include <string>

/**
 * EncryptedSVM
 * ────────────
 * Privacy-Preserving Support Vector Machine (SVM) classifier using Microsoft SEAL.
 * Evaluates f(x) = w·x + b in the encrypted domain using homomorphic multiplication
 * and rotate-and-add (secSum) aggregation.
 */
class EncryptedSVM {
public:
    EncryptedSVM(SealContextManager& ctx, int n_threads = 1);

    void load_model(const std::vector<double>& weights, double bias);
    void load_model_from_csv(const std::string& filepath);

    double predict(const std::vector<double>& test_sample);
    std::vector<double> predict_batch(const std::vector<std::vector<double>>& test_data);

private:
    SealContextManager& ctx_;
    int n_threads_;
    std::vector<double> weights_;
    double bias_;

    seal::Ciphertext rotate_and_sum(seal::Ciphertext& ct, size_t num_features);
    double compute_encrypted_score(const seal::Ciphertext& enc_test);
};
