#pragma once

// Plan IR content sha256 (S1.2 / IR-M1).
//
// The plan builder pins provenance["plan_sha256"] =
// sha256(json.dumps(raw_plan, sort_keys=True).encode()) computed BEFORE the
// "lowered" and "native" blocks are embedded and before
// provenance["plan_sha256"] itself is added. Reproducing that digest in C++
// therefore means: copy the plan, erase "lowered" / "native" /
// provenance["plan_sha256"], serialize exactly like Python's
// json.dumps(..., sort_keys=True) (default separators ", " / ": ",
// ensure_ascii escaping), and hash the bytes.
//
// Self-contained on purpose (only nlohmann/json + the std library) so it can
// be unit-tested standalone against Python's json.dumps + hashlib.

#include "nlohmann/json.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>

namespace infinilm::models::ir_model {
namespace plan_sha {

// ---------------------------------------------------------------------------
// sha256 over raw bytes; 32-byte digest rendered as lowercase hex. No sha
// helper existed in the repo, so a compact public-domain-style implementation
// lives here.
// ---------------------------------------------------------------------------

inline uint32_t sha_rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }

inline std::string sha256_hex(const std::vector<uint8_t> &data) {
    static constexpr uint32_t k[64] = {
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
    uint32_t h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                     0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    std::vector<uint8_t> msg = data;
    const uint64_t bit_len = static_cast<uint64_t>(msg.size()) * 8;
    msg.push_back(0x80);
    while (msg.size() % 64 != 56) {
        msg.push_back(0x00);
    }
    for (int i = 7; i >= 0; --i) {
        msg.push_back(static_cast<uint8_t>((bit_len >> (8 * i)) & 0xFF));
    }
    for (size_t off = 0; off < msg.size(); off += 64) {
        uint32_t w[64];
        for (int t = 0; t < 16; ++t) {
            w[t] = (static_cast<uint32_t>(msg[off + 4 * t]) << 24) |
                   (static_cast<uint32_t>(msg[off + 4 * t + 1]) << 16) |
                   (static_cast<uint32_t>(msg[off + 4 * t + 2]) << 8) |
                   static_cast<uint32_t>(msg[off + 4 * t + 3]);
        }
        for (int t = 16; t < 64; ++t) {
            const uint32_t s0 = sha_rotr(w[t - 15], 7) ^ sha_rotr(w[t - 15], 18) ^ (w[t - 15] >> 3);
            const uint32_t s1 = sha_rotr(w[t - 2], 17) ^ sha_rotr(w[t - 2], 19) ^ (w[t - 2] >> 10);
            w[t] = w[t - 16] + s0 + w[t - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int t = 0; t < 64; ++t) {
            const uint32_t S1 = sha_rotr(e, 6) ^ sha_rotr(e, 11) ^ sha_rotr(e, 25);
            const uint32_t ch = (e & f) ^ (~e & g);
            const uint32_t temp1 = hh + S1 + ch + k[t] + w[t];
            const uint32_t S0 = sha_rotr(a, 2) ^ sha_rotr(a, 13) ^ sha_rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = S0 + maj;
            hh = g; g = f; f = e; e = d + temp1;
            d = c; c = b; b = a; a = temp1 + temp2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }
    char hex[65];
    for (int i = 0; i < 8; ++i) {
        std::snprintf(hex + 8 * i, 9, "%08x", h[i]);
    }
    return std::string(hex, 64);
}

inline std::string sha256_hex(const std::string &data) {
    return sha256_hex(std::vector<uint8_t>(data.begin(), data.end()));
}

// ---------------------------------------------------------------------------
// Python json.dumps(..., sort_keys=True)-compatible canonical serializer.
// ---------------------------------------------------------------------------

inline void append_escaped_string(std::string &out, const std::string &s) {
    out.push_back('"');
    // Python ensure_ascii: non-ASCII code points become \uXXXX (surrogate
    // pairs above BMP); UTF-8 byte order equals code-point order, so a
    // decoder-in-place walk over the raw bytes is sufficient.
    for (size_t i = 0; i < s.size();) {
        const auto c = static_cast<unsigned char>(s[i]);
        switch (c) {
        case '"': out += "\\\""; ++i; continue;
        case '\\': out += "\\\\"; ++i; continue;
        case '\n': out += "\\n"; ++i; continue;
        case '\r': out += "\\r"; ++i; continue;
        case '\t': out += "\\t"; ++i; continue;
        case '\b': out += "\\b"; ++i; continue;
        case '\f': out += "\\f"; ++i; continue;
        default: break;
        }
        if (c < 0x20) {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "\\u%04x", c);
            out += buf;
            ++i;
            continue;
        }
        if (c < 0x80) {
            out.push_back(static_cast<char>(c));
            ++i;
            continue;
        }
        // Decode one UTF-8 sequence to a code point.
        uint32_t cp = 0;
        size_t len = 0;
        if ((c & 0xE0) == 0xC0) { cp = c & 0x1Fu; len = 2; }
        else if ((c & 0xF0) == 0xE0) { cp = c & 0x0Fu; len = 3; }
        else { cp = c & 0x07u; len = 4; }
        for (size_t j = 1; j < len && i + j < s.size(); ++j) {
            cp = (cp << 6) | (static_cast<unsigned char>(s[i + j]) & 0x3Fu);
        }
        i += len;
        if (cp > 0xFFFF) {
            cp -= 0x10000;
            const uint32_t hi = 0xD800 + (cp >> 10);
            const uint32_t lo = 0xDC00 + (cp & 0x3FF);
            char buf[16];
            std::snprintf(buf, sizeof(buf), "\\u%04x\\u%04x", hi, lo);
            out += buf;
        } else {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "\\u%04x", cp);
            out += buf;
        }
    }
    out.push_back('"');
}

// Python repr(float): shortest round-trip digits (probe precisions 1..17 with
// snprintf "%.*e" + strtod round-trip check), then fixed notation when
// -4 <= adjusted_exp < 16 (integral values always get ".0"), else scientific
// like 1e-06 / 1e+16 (sign always, >= 2 exponent digits).
inline void append_python_double(std::string &out, double value) {
    if (!std::isfinite(value)) {
        // json.dumps emits non-finite floats as bare NaN/Infinity tokens; a
        // plan carrying one is malformed and the digest cannot be reproduced
        // portably — emit the Python spelling anyway for determinism.
        if (std::isnan(value)) { out += "NaN"; return; }
        out += value > 0 ? "Infinity" : "-Infinity";
        return;
    }
    bool negative = std::signbit(value);
    double v = negative ? -value : value;
    char buf[64];
    int prec = 17;
    for (int p = 1; p <= 17; ++p) {
        std::snprintf(buf, sizeof(buf), "%.*e", p, v);
        if (std::strtod(buf, nullptr) == v) {
            prec = p;
            break;
        }
        prec = p;
    }
    std::snprintf(buf, sizeof(buf), "%.*e", prec, v);
    // buf: "-d.ddd...e±XX" (no sign for v >= 0). Split mantissa digits and exponent.
    std::string digits;
    int exp10 = 0;
    {
        const char *p = buf;
        if (*p == '-') { ++p; }
        digits.push_back(*p++);
        if (*p == '.') {
            ++p;
            while (*p != 'e' && *p != 'E') { digits.push_back(*p++); }
        }
        while (*p != 'e' && *p != 'E') { ++p; }
        exp10 = std::atoi(p + 1); // adjusted exponent (value = d.ddd × 10^exp10)
    }
    // Strip trailing zeros of the digit string ("1" stays "1").
    while (digits.size() > 1 && digits.back() == '0') {
        digits.pop_back();
    }
    std::string body;
    if (exp10 >= -4 && exp10 < 16) {
        if (exp10 >= 0) {
            const size_t int_len = static_cast<size_t>(exp10) + 1;
            if (digits.size() <= int_len) {
                body = digits + std::string(int_len - digits.size(), '0') + ".0";
            } else {
                body = digits.substr(0, int_len) + "." + digits.substr(int_len);
            }
        } else {
            body = "0." + std::string(static_cast<size_t>(-exp10) - 1, '0') + digits;
        }
    } else {
        body = digits.substr(0, 1);
        if (digits.size() > 1) {
            body += "." + digits.substr(1);
        }
        char ebuf[16];
        std::snprintf(ebuf, sizeof(ebuf), "e%+03d", exp10);
        body += ebuf;
    }
    out += negative ? "-" + body : body;
}

inline void append_canonical(std::string &out, const nlohmann::json &value) {
    if (value.is_null()) {
        out += "null";
    } else if (value.is_boolean()) {
        out += value.get<bool>() ? "true" : "false";
    } else if (value.is_number_unsigned()) {
        out += std::to_string(value.get<uint64_t>());
    } else if (value.is_number_integer()) {
        out += std::to_string(value.get<int64_t>());
    } else if (value.is_number_float()) {
        append_python_double(out, value.get<double>());
    } else if (value.is_string()) {
        append_escaped_string(out, value.get<std::string>());
    } else if (value.is_array()) {
        out.push_back('[');
        bool first = true;
        for (const auto &item : value) {
            if (!first) { out += ", "; }
            first = false;
            append_canonical(out, item);
        }
        out.push_back(']');
    } else if (value.is_object()) {
        // nlohmann's default object_t is std::map<std::string, json>, i.e.
        // keys iterate in byte order == Python's sort_keys order for UTF-8.
        // A std::map pass makes the guarantee explicit regardless of json type.
        std::map<std::string, const nlohmann::json *> sorted;
        for (auto it = value.begin(); it != value.end(); ++it) {
            sorted.emplace(it.key(), &it.value());
        }
        out.push_back('{');
        bool first = true;
        for (const auto &kv : sorted) {
            if (!first) { out += ", "; }
            first = false;
            append_escaped_string(out, kv.first);
            out += ": ";
            append_canonical(out, *kv.second);
        }
        out.push_back('}');
    } else {
        // Unexpected node kind; fail loudly rather than emit a wrong digest.
        throw std::runtime_error("plan_sha: unsupported JSON node kind");
    }
}

// Reproduce provenance["plan_sha256"]: copy the plan, erase "lowered" and
// "native" and provenance["plan_sha256"], serialize canonically (Python
// json.dumps(raw_plan, sort_keys=True)), hash.
inline std::string canonical_plan_sha256(const nlohmann::json &plan) {
    nlohmann::json copy = plan;
    copy.erase("lowered");
    copy.erase("native");
    if (copy.contains("provenance") && copy["provenance"].is_object()) {
        copy["provenance"].erase("plan_sha256");
    }
    std::string canonical;
    append_canonical(canonical, copy);
    return sha256_hex(canonical);
}

} // namespace plan_sha
} // namespace infinilm::models::ir_model
