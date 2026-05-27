#pragma once

#include "seal_context_manager.h"
#include <vector>
#include <string>

/**
 * EncryptedLR
 * ──────────
 * Privacy-Preserving Logistic Regression (LR) classifier using Microsoft SEAL.
 * Evaluates z = w·x + b in the encrypted domain using homomorphic multiplication
 * and rotate-and-add (secSum) aggregation.
 */
class EncryptedLR {
public:
    EncryptedLR(SealContextManager& ctx, int n_threads = 1);

    /** Loads model weights and bias directly from vectors */
    void load_model(const std::vector<double>& weights, double bias);

    /** Loads model weights from a CSV file (last row is bias) */
    void load_model_from_csv(const std::string& filepath);

    /** Encrypts a single query, computes w·x + b, and returns the plaintext z-score */
    double predict(const std::vector<double>& test_sample);

    /** Processes a batch of queries and returns z-scores */
    std::vector<double> predict_batch(const std::vector<std::vector<double>>& test_data);

private:
    SealContextManager& ctx_;
    int n_threads_;
    std::vector<double> weights_;
    double bias_;

    seal::Ciphertext rotate_and_sum(seal::Ciphertext& ct, size_t num_features);
    double compute_encrypted_score(const seal::Ciphertext& enc_test);
};
