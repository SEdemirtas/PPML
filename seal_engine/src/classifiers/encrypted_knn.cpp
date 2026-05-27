#include "encrypted_knn.h"
#include <fstream>
#include <sstream>
#include <iostream>
#include <cmath>
#include <algorithm>
#include <numeric>
#include <map>

using namespace seal;
using namespace std;

EncryptedKNN::EncryptedKNN(SealContextManager& ctx, int k, int n_threads)
    : ctx_(ctx), k_(k), n_threads_(n_threads) {}

void EncryptedKNN::load_model_from_csv(const string& filepath) {
    ifstream file(filepath);
    if (!file.is_open()) {
        throw runtime_error("Could not open KNN data file: " + filepath);
    }

    X_train_.clear();
    y_train_.clear();
    string line;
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
        if (row.size() > 1) {
            y_train_.push_back(row.back());
            row.pop_back();
            X_train_.push_back(row);
        }
    }
}

Ciphertext EncryptedKNN::rotate_and_sum(Ciphertext& ct, size_t num_features) {
    Ciphertext result = ct;
    for (size_t shift = 1; shift < num_features; shift <<= 1) {
        Ciphertext rotated;
        ctx_.evaluator().rotate_vector(result, static_cast<int>(shift),
                                       ctx_.galois_keys(), rotated);
        ctx_.evaluator().add_inplace(result, rotated);
    }
    return result;
}

double EncryptedKNN::predict(const vector<double>& test_sample) {
    Ciphertext query_ct = ctx_.encrypt_vector(test_sample);
    vector<double> distances;

    for (size_t i = 0; i < X_train_.size(); ++i) {
        // Step 1: Enc(q) - t_i
        Plaintext pt_train = ctx_.encode(X_train_[i]);
        Ciphertext diff_ct;
        ctx_.evaluator().sub_plain(query_ct, pt_train, diff_ct);

        // Step 2: (Enc(q) - t_i)^2
        Ciphertext diff_sq_ct;
        ctx_.evaluator().square(diff_ct, diff_sq_ct);
        ctx_.evaluator().relinearize_inplace(diff_sq_ct, ctx_.relin_keys());
        ctx_.evaluator().rescale_to_next_inplace(diff_sq_ct);

        // Step 3: Sum the squared differences over the features
        Ciphertext dist_ct = rotate_and_sum(diff_sq_ct, test_sample.size());

        // Step 4: Decrypt to get the distance
        vector<double> res = ctx_.decrypt_vector(dist_ct);
        distances.push_back(res[0]);
    }

    // Client-side simulation: argsort and majority vote
    vector<size_t> indices(distances.size());
    iota(indices.begin(), indices.end(), 0);
    sort(indices.begin(), indices.end(), [&distances](size_t i1, size_t i2) {
        return distances[i1] < distances[i2];
    });

    map<int, int> class_counts;
    for (int i = 0; i < k_ && i < indices.size(); ++i) {
        int label = static_cast<int>(y_train_[indices[i]]);
        class_counts[label]++;
    }

    int majority_label = -1;
    int max_count = -1;
    for (auto const& [label, count] : class_counts) {
        if (count > max_count) {
            max_count = count;
            majority_label = label;
        }
    }

    return static_cast<double>(majority_label);
}

vector<double> EncryptedKNN::predict_batch(const vector<vector<double>>& test_data) {
    vector<double> scores;
    scores.reserve(test_data.size());

    for (size_t i = 0; i < test_data.size(); i++) {
        scores.push_back(predict(test_data[i]));
    }
    return scores;
}
