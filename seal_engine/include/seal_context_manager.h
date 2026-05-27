#pragma once

#include "seal/seal.h"
#include <memory>
#include <vector>

/**
 * SealContextManager
 * ─────────────────
 * Manages SEAL parameters, performs key generation, and provides
 * encoder, encryptor, evaluator, and decryptor instances.
 *
 * All algorithms share a single SEAL context via this class.
 */
class SealContextManager {
public:
    /**
     * @param poly_modulus_degree  Polynomial modulus degree (e.g., 8192 or 16384)
     * @param coeff_modulus_bits   Coeff modulus bit sizes, e.g., {60,40,40,60}
     * @param scale_power          Scale = 2^scale_power (usually 40)
     */
    SealContextManager(size_t poly_modulus_degree,
                       const std::vector<int>& coeff_modulus_bits,
                       int scale_power = 40);

    // ── Accessors ──────────────────────────────────────────
    seal::SEALContext&    context()    { return *context_; }
    seal::Encryptor&      encryptor()  { return *encryptor_; }
    seal::Evaluator&      evaluator()  { return *evaluator_; }
    seal::Decryptor&      decryptor()  { return *decryptor_; }
    seal::CKKSEncoder&    encoder()    { return *encoder_; }
    seal::RelinKeys&      relin_keys() { return relin_keys_; }
    seal::GaloisKeys&     galois_keys(){ return galois_keys_; }
    double                scale() const{ return scale_; }
    size_t                slot_count() const { return slot_count_; }

    // ── Helpers ─────────────────────────────────────────────
    /** Encodes a vector of doubles into a plaintext polynomial */
    seal::Plaintext encode(const std::vector<double>& vec) const;

    /** Encrypts a plaintext into a ciphertext */
    seal::Ciphertext encrypt(const seal::Plaintext& pt) const;

    /** Encodes and encrypts a vector in one step */
    seal::Ciphertext encrypt_vector(const std::vector<double>& vec) const;

    /** Decrypts and decodes a ciphertext back to a vector of doubles */
    std::vector<double> decrypt_vector(const seal::Ciphertext& ct) const;

private:
    std::shared_ptr<seal::SEALContext>    context_;
    std::unique_ptr<seal::Encryptor>      encryptor_;
    std::unique_ptr<seal::Evaluator>      evaluator_;
    std::unique_ptr<seal::Decryptor>      decryptor_;
    std::unique_ptr<seal::CKKSEncoder>    encoder_;
    seal::RelinKeys   relin_keys_;
    seal::GaloisKeys  galois_keys_;
    double            scale_;
    size_t            slot_count_;
};
