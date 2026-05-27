#include "seal_context_manager.h"
#include <iostream>
#include <stdexcept>
#include <cmath>

using namespace seal;
using namespace std;

SealContextManager::SealContextManager(size_t poly_modulus_degree,
                                       const vector<int>& coeff_modulus_bits,
                                       int scale_power) {
    // ── CKKS parameters ──
    EncryptionParameters parms(seal::scheme_type::ckks);
    parms.set_poly_modulus_degree(poly_modulus_degree);
    parms.set_coeff_modulus(CoeffModulus::Create(poly_modulus_degree, coeff_modulus_bits));

    context_ = std::make_shared<SEALContext>(parms);
    scale_ = pow(2.0, scale_power);

    // ── Key generation ──
    KeyGenerator keygen(*context_);
    auto secret_key = keygen.secret_key();

    PublicKey public_key;
    keygen.create_public_key(public_key);

    keygen.create_relin_keys(relin_keys_);
    keygen.create_galois_keys(galois_keys_);

    // ── Modules ──
    encryptor_ = make_unique<Encryptor>(*context_, public_key);
    evaluator_ = make_unique<Evaluator>(*context_);
    decryptor_ = make_unique<Decryptor>(*context_, secret_key);
    encoder_   = make_unique<CKKSEncoder>(*context_);
    slot_count_ = encoder_->slot_count();

    cout << "[SealContextManager] Initialized:" << endl;
    cout << "  poly_modulus_degree = " << poly_modulus_degree << endl;
    cout << "  slot_count          = " << slot_count_ << endl;
    cout << "  scale               = 2^" << scale_power << endl;
}

Plaintext SealContextManager::encode(const vector<double>& vec) const {
    Plaintext pt;
    encoder_->encode(vec, scale_, pt);
    return pt;
}

Ciphertext SealContextManager::encrypt(const Plaintext& pt) const {
    Ciphertext ct;
    encryptor_->encrypt(pt, ct);
    return ct;
}

Ciphertext SealContextManager::encrypt_vector(const vector<double>& vec) const {
    Plaintext pt;
    encoder_->encode(vec, scale_, pt);
    Ciphertext ct;
    encryptor_->encrypt(pt, ct);
    return ct;
}

vector<double> SealContextManager::decrypt_vector(const Ciphertext& ct) const {
    Plaintext pt;
    decryptor_->decrypt(ct, pt);
    vector<double> result;
    encoder_->decode(pt, result);
    return result;
}
