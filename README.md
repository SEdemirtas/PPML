
# Privacy-Preserving Machine Learning (PPML)

A research-oriented prototype combining Python-based machine learning with a C++ homomorphic encryption engine using Microsoft SEAL and the CKKS encryption scheme.

## Research Background

This project was developed as part of our collaborative undergraduate graduation thesis, **Privacy-Preserving Machine Learning and Its Applications in Cybersecurity (2026)**, at Istanbul Sabahattin Zaim University.

- **Research Team:** Ömer Demirtaş and Taha İslam Güven
- **Academic Advisor:** Dr. Artrim Kjamilji
- **Repository Author:** Ömer Demirtaş

This repository contains my individual implementation developed as part of our collaborative graduation research.

## Research Objectives

- Enable machine learning inference over encrypted data.
- Investigate homomorphic encryption for privacy-preserving computation.
- Integrate Python-based model training with C++ cryptographic operations.
- Evaluate classification accuracy and computational performance.
- Explore privacy-preserving applications in cybersecurity.

## System Architecture

```mermaid
flowchart TD
    A[Dataset] --> B[Python Data Preprocessing]
    B --> C[Machine Learning Training]
    C --> D[Model Parameters]
    B --> E[Test Data]
    D --> F[C++ Microsoft SEAL Engine]
    E --> G[CKKS Encryption]
    G --> F
    F --> H[Homomorphic Computation]
    H --> I[Decryption and Classification]
    I --> J[Performance Evaluation]
```

## Implemented Algorithms

| Algorithm | Framework |
|---|---|
| Logistic Regression | Microsoft SEAL / CKKS |
| Support Vector Machine | Microsoft SEAL / CKKS |
| K-Nearest Neighbors | Microsoft SEAL / CKKS |
| Gaussian Naive Bayes | Microsoft SEAL / CKKS |

## Cryptographic Configuration

| Parameter | Value |
|---|---|
| Encryption Scheme | CKKS |
| Polynomial Modulus Degree | 8192 |
| Coefficient Modulus Bits | 60, 40, 40, 60 |
| Scaling Factor | 2^40 |
| Cryptographic Library | Microsoft SEAL 4.1 |
| Programming Standard | C++17 |

## Technologies

- Python
- C++17
- Microsoft SEAL
- Homomorphic Encryption
- CKKS
- Scikit-learn
- NumPy
- Pandas
- CMake

## Repository Structure

```text
PPML/
├── datasets/
│   └── synthetic_data.csv
├── seal_engine/
│   ├── include/
│   ├── src/
│   │   ├── classifiers/
│   │   ├── secure_ops/
│   │   └── main.cpp
│   └── CMakeLists.txt
├── transfer_data/
├── train_and_orchestrate.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Usage

### Prerequisites

- Python 3.8 or later
- C++17-compatible compiler
- CMake 3.14 or later
- Microsoft SEAL 4.1

### Install Python Dependencies

```bash
python -m pip install -r requirements.txt
```

### Build the C++ Engine

The current CMake configuration expects Microsoft SEAL to be installed in a directory named `seal_install` alongside the repository.

From the repository root:

```bash
cmake -S seal_engine -B seal_engine/build
cmake --build seal_engine/build --parallel
```

### Run the Framework

```bash
python train_and_orchestrate.py
```

The framework trains machine learning models, exports model parameters, invokes the C++ inference engine and evaluates classification accuracy.

## Research Scope and Limitations

The collaborative graduation thesis investigated privacy-preserving network intrusion detection using the UNSW-NB15 dataset.

This repository uses synthetic data and a separate CKKS parameter configuration. Results obtained in the graduation thesis should not be interpreted as benchmark results of this implementation.

The current implementation is a local research prototype. Training, intermediate CSV storage, encryption and decryption occur locally. It does not implement a distributed client-cloud security architecture or bootstrapping.

This project is intended for academic research and educational purposes rather than production deployment.

## Author

**Ömer Demirtaş**

Software Engineer | MSc Student | Cybersecurity & Applied Cryptography

[LinkedIn](https://www.linkedin.com/in/ömer-demirtaş/) | [GitHub](https://github.com/SEdemirtas)
