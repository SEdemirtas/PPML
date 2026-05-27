#include "seal_context_manager.h"
#include "encrypted_lr.h"
#include "encrypted_svm.h"
#include "encrypted_knn.h"
#include "encrypted_nb.h"
#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <chrono>

using namespace std;

// Helper to read test data from CSV (no headers, just floats)
vector<vector<double>> read_csv_data(const string& filepath) {
    vector<vector<double>> data;
    ifstream file(filepath);
    if (!file.is_open()) {
        throw runtime_error("Could not open data file: " + filepath);
    }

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
        if (!row.empty()) {
            data.push_back(row);
        }
    }
    return data;
}

// Helper to save scores
void save_scores(const string& filepath, const vector<double>& scores) {
    ofstream file(filepath);
    for (double score : scores) {
        file << score << "\n";
    }
}

int main(int argc, char* argv[]) {
    string algo = "";
    string weights_path = "";
    string data_path = "";
    string output_path = "predictions.csv";

    for (int i = 1; i < argc; i++) {
        string arg = argv[i];
        if (arg == "--algo" && i + 1 < argc) { algo = argv[++i]; }
        if (arg == "--weights" && i + 1 < argc) { weights_path = argv[++i]; }
        if (arg == "--data" && i + 1 < argc) { data_path = argv[++i]; }
        if (arg == "--output" && i + 1 < argc) { output_path = argv[++i]; }
    }

    if (algo.empty() || weights_path.empty() || data_path.empty()) {
        cerr << "Usage: seal_engine --algo <lr|svm|knn|nb> --weights <w.csv> --data <d.csv> [--output <out.csv>]\n";
        return 1;
    }

    try {
        cout << "[C++ SEAL] Initializing SEAL Context (N=8192)...\n";
        SealContextManager ctx(8192, {60, 40, 40, 60}, 40);

        cout << "[C++ SEAL] Loading data from " << data_path << "...\n";
        auto test_data = read_csv_data(data_path);
        cout << "[C++ SEAL] Loaded " << test_data.size() << " samples.\n";

        vector<double> scores;

        auto t_start = chrono::high_resolution_clock::now();

        if (algo == "lr") {
            EncryptedLR elr(ctx, 1);
            elr.load_model_from_csv(weights_path);
            cout << "[C++ SEAL] Running Encrypted LR inference...\n";
            scores = elr.predict_batch(test_data);
        } 
        else if (algo == "svm") {
            EncryptedSVM esvm(ctx, 1);
            esvm.load_model_from_csv(weights_path);
            cout << "[C++ SEAL] Running Encrypted SVM inference...\n";
            scores = esvm.predict_batch(test_data);
        } 
        else if (algo == "knn") {
            EncryptedKNN eknn(ctx, 5, 1);
            eknn.load_model_from_csv(weights_path);
            cout << "[C++ SEAL] Running Encrypted KNN inference...\n";
            scores = eknn.predict_batch(test_data);
        }
        else if (algo == "nb") {
            EncryptedNB enb(ctx, 1);
            enb.load_model_from_csv(weights_path);
            cout << "[C++ SEAL] Running Encrypted NB inference...\n";
            scores = enb.predict_batch(test_data);
        } 
        else {
            cerr << "Unknown algorithm: " << algo << "\n";
            return 1;
        }

        auto t_end = chrono::high_resolution_clock::now();
        double elapsed_ms = chrono::duration<double, milli>(t_end - t_start).count();

        cout << "[C++ SEAL] Inference completed in " << elapsed_ms << " ms.\n";
        cout << "[C++ SEAL] Saving scores to " << output_path << "...\n";
        save_scores(output_path, scores);

    } catch (const exception& e) {
        cerr << "[C++ SEAL Error] " << e.what() << "\n";
        return 1;
    }

    return 0;
}
