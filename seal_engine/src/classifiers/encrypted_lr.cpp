#include "encrypted_lr.h"
#include <fstream>
#include <sstream>
#include <iostream>
#include <cmath>
#include <thread>
#include <mutex>

using namespace seal;
using namespace std;

EncryptedLR::EncryptedLR(SealContextManager& ctx, int n_threads)
    : ctx_(ctx), n_threads_(n_threads), bias_(0.0) {}

void EncryptedLR::load_model(const vector<double>& weights, double bias) {
    weights_ = weights;
    bias_ = bias;
}

void EncryptedLR::load_model_from_csv(const string& filepath) {
    ifstream file(filepath);
    if (!file.is_open()) {
        throw runtime_error("Could not open model file: " + filepath);
    }

    weights_.clear();
    string line;
    while (getline(file, line)) {
        if (line.empty()) continue;
        try {
            weights_.push_back(stod(line));
        } catch (...) {}
    }

    if (!weights_.empty()) {
        bias_ = weights_.back();
        weights_.pop_back();
    }
}

Ciphertext EncryptedLR::rotate_and_sum(Ciphertext& ct, size_t num_features) {
    Ciphertext result = ct;
    for (size_t shift = 1; shift < num_features; shift <<= 1) {
        Ciphertext rotated;
        ctx_.evaluator().rotate_vector(result, static_cast<int>(shift),
                                       ctx_.galois_keys(), rotated);
        ctx_.evaluator().add_inplace(result, rotated);
    }
    return result;
}

double EncryptedLR::compute_encrypted_score(const Ciphertext& enc_test) {
    // Step 1: Enc(x) × w → Enc(w ⊙ x)
    Plaintext pt_weights = ctx_.encode(weights_);
    Ciphertext ct_prod;
    ctx_.evaluator().multiply_plain(enc_test, pt_weights, ct_prod);
    ctx_.evaluator().rescale_to_next_inplace(ct_prod);

    // Step 2: Rotate-and-Sum → slot 0 = Σ(wi×xi)
    Ciphertext summed = rotate_and_sum(ct_prod, weights_.size());

    // Step 3: Add bias
    Plaintext pt_bias;
    ctx_.encoder().encode(bias_, summed.scale(), pt_bias);
    ctx_.evaluator().mod_switch_to_inplace(pt_bias, summed.parms_id());
    ctx_.evaluator().add_plain_inplace(summed, pt_bias);

    // Decrypt → z = w·x + b
    vector<double> result = ctx_.decrypt_vector(summed);
    return result[0];
}

double EncryptedLR::predict(const vector<double>& test_sample) {
    Ciphertext enc_test = ctx_.encrypt_vector(test_sample);
    double score = compute_encrypted_score(enc_test);
    return score;
}

vector<double> EncryptedLR::predict_batch(const vector<vector<double>>& test_data) {
    vector<double> scores;
    scores.reserve(test_data.size());

    for (size_t i = 0; i < test_data.size(); i++) {
        scores.push_back(predict(test_data[i]));
    }
    return scores;
}
