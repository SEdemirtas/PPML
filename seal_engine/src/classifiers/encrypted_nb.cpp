#include "encrypted_nb.h"
#include <fstream>
#include <sstream>
#include <iostream>
#include <cmath>
#include <algorithm>

using namespace seal;
using namespace std;

EncryptedNB::EncryptedNB(SealContextManager& ctx, int n_threads)
    : ctx_(ctx), n_threads_(n_threads) {}

void EncryptedNB::load_model_from_csv(const string& filepath) {
    ifstream file(filepath);
    if (!file.is_open()) {
        throw runtime_error("Could not open NB data file: " + filepath);
    }

    string line;
    vector<vector<double>> all_lines;
    
    while (getline(file, line)) {
        if (line.empty()) continue;
        vector<double> row;
        stringstream ss(line);
        string val;
        while (getline(ss, val, ',')) {
            try {
                row.push_back(stod(val));
            } catch (...) {}
        }
        all_lines.push_back(row);
    }

    if (all_lines.size() < 3) {
        throw runtime_error("Invalid NB weights CSV format. Expected at least 3 lines.");
    }

    // Line 0: log priors
    class_log_priors_ = all_lines[0];
    int n_classes = class_log_priors_.size();

    // Next n_classes lines: means
    for (int i = 0; i < n_classes; ++i) {
        means_.push_back(all_lines[1 + i]);
    }

    // Next n_classes lines: variances
    for (int i = 0; i < n_classes; ++i) {
        variances_.push_back(all_lines[1 + n_classes + i]);
    }

    // Precompute log_norms and inv_2var
    log_norms_.resize(n_classes);
    inv_2var_.resize(n_classes);

    for (int c = 0; c < n_classes; ++c) {
        for (size_t f = 0; f < variances_[c].size(); ++f) {
            double v = variances_[c][f];
            log_norms_[c].push_back(-0.5 * log(2.0 * M_PI * v));
            inv_2var_[c].push_back(1.0 / (2.0 * v));
        }
    }
}

Ciphertext EncryptedNB::rotate_and_sum(Ciphertext& ct, size_t num_features) {
    Ciphertext result = ct;
    for (size_t shift = 1; shift < num_features; shift <<= 1) {
        Ciphertext rotated;
        ctx_.evaluator().rotate_vector(result, static_cast<int>(shift),
                                       ctx_.galois_keys(), rotated);
        ctx_.evaluator().add_inplace(result, rotated);
    }
    return result;
}

double EncryptedNB::predict(const vector<double>& test_sample) {
    Ciphertext query_ct = ctx_.encrypt_vector(test_sample);
    int n_classes = class_log_priors_.size();
    size_t n_features = test_sample.size();
    vector<double> class_scores;

    for (int c = 0; c < n_classes; ++c) {
        // Step 1: Enc(q) - mu_c
        Plaintext pt_mean = ctx_.encode(means_[c]);
        Ciphertext diff_ct;
        ctx_.evaluator().sub_plain(query_ct, pt_mean, diff_ct);

        // Step 2: (Enc(q) - mu_c)^2
        Ciphertext diff_sq_ct;
        ctx_.evaluator().square(diff_ct, diff_sq_ct);
        ctx_.evaluator().relinearize_inplace(diff_sq_ct, ctx_.relin_keys());
        ctx_.evaluator().rescale_to_next_inplace(diff_sq_ct);

        // Step 3: multiply by -1/(2*sigma^2)
        vector<double> neg_inv_2var_vec;
        for (double v : inv_2var_[c]) {
            neg_inv_2var_vec.push_back(-v);
        }
        Plaintext pt_scale;
        ctx_.encoder().encode(neg_inv_2var_vec, diff_sq_ct.scale(), pt_scale);
        
        Ciphertext scaled_ct;
        ctx_.evaluator().multiply_plain(diff_sq_ct, pt_scale, scaled_ct);
        ctx_.evaluator().rescale_to_next_inplace(scaled_ct);

        // Step 4: rotate_and_sum over features
        Ciphertext sum_ct = rotate_and_sum(scaled_ct, n_features);

        // Step 5: add log_const (log_prior + sum(log_norms))
        double log_const = class_log_priors_[c];
        for (double ln : log_norms_[c]) {
            log_const += ln;
        }

        Plaintext pt_log_const;
        ctx_.encoder().encode(log_const, sum_ct.scale(), pt_log_const);
        ctx_.evaluator().mod_switch_to_inplace(pt_log_const, sum_ct.parms_id());
        ctx_.evaluator().add_plain_inplace(sum_ct, pt_log_const);

        // Step 6: Decrypt score
        vector<double> res = ctx_.decrypt_vector(sum_ct);
        class_scores.push_back(res[0]);
    }

    // Client-side simulation: argmax
    int best_class = 0;
    double max_score = class_scores[0];
    for (int c = 1; c < n_classes; ++c) {
        if (class_scores[c] > max_score) {
            max_score = class_scores[c];
            best_class = c;
        }
    }

    return static_cast<double>(best_class);
}

vector<double> EncryptedNB::predict_batch(const vector<vector<double>>& test_data) {
    vector<double> scores;
    scores.reserve(test_data.size());

    for (size_t i = 0; i < test_data.size(); i++) {
        scores.push_back(predict(test_data[i]));
    }
    return scores;
}
