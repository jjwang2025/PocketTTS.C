#include "../include/pocket_tts.hpp"

#ifdef POCKET_TTS_C_ENABLE_ORT
#include <onnxruntime_cxx_api.h>
#define POCKET_TTS_C_HAS_ORT 1
#else
#include "ort_stub.hpp"
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <numeric>
#include <regex>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace pocket_tts {
namespace {

struct JsonValue {
    enum class Type {
        Null,
        Bool,
        Number,
        String,
        Array,
        Object,
    };

    Type type = Type::Null;
    bool bool_value = false;
    double number_value = 0.0;
    std::string string_value;
    std::vector<JsonValue> array_value;
    std::unordered_map<std::string, JsonValue> object_value;

    const JsonValue& At(const std::string& key) const {
        const auto it = object_value.find(key);
        if (it == object_value.end()) {
            throw std::runtime_error("Missing JSON key: " + key);
        }
        return it->second;
    }

    bool Has(const std::string& key) const {
        return object_value.find(key) != object_value.end();
    }
};

class JsonParser {
public:
    explicit JsonParser(std::string text)
        : text_(std::move(text)) {
    }

    JsonValue Parse() {
        SkipWhitespace();
        JsonValue value = ParseValue();
        SkipWhitespace();
        if (position_ != text_.size()) {
            throw std::runtime_error("Unexpected trailing JSON content");
        }
        return value;
    }

private:
    JsonValue ParseValue() {
        SkipWhitespace();
        if (position_ >= text_.size()) {
            throw std::runtime_error("Unexpected end of JSON input");
        }

        const char ch = text_[position_];
        if (ch == '{') {
            return ParseObject();
        }
        if (ch == '[') {
            return ParseArray();
        }
        if (ch == '"') {
            JsonValue value;
            value.type = JsonValue::Type::String;
            value.string_value = ParseString();
            return value;
        }
        if (ch == 't' || ch == 'f') {
            return ParseBool();
        }
        if (ch == 'n') {
            return ParseNull();
        }
        if (ch == '-' || (ch >= '0' && ch <= '9')) {
            return ParseNumber();
        }
        throw std::runtime_error(std::string("Unexpected JSON character: ") + ch);
    }

    JsonValue ParseObject() {
        JsonValue value;
        value.type = JsonValue::Type::Object;
        Expect('{');
        SkipWhitespace();
        if (TryConsume('}')) {
            return value;
        }

        while (true) {
            SkipWhitespace();
            const std::string key = ParseString();
            SkipWhitespace();
            Expect(':');
            SkipWhitespace();
            value.object_value.emplace(key, ParseValue());
            SkipWhitespace();
            if (TryConsume('}')) {
                break;
            }
            Expect(',');
        }
        return value;
    }

    JsonValue ParseArray() {
        JsonValue value;
        value.type = JsonValue::Type::Array;
        Expect('[');
        SkipWhitespace();
        if (TryConsume(']')) {
            return value;
        }

        while (true) {
            SkipWhitespace();
            value.array_value.push_back(ParseValue());
            SkipWhitespace();
            if (TryConsume(']')) {
                break;
            }
            Expect(',');
        }
        return value;
    }

    JsonValue ParseBool() {
        JsonValue value;
        value.type = JsonValue::Type::Bool;
        if (text_.compare(position_, 4, "true") == 0) {
            value.bool_value = true;
            position_ += 4;
            return value;
        }
        if (text_.compare(position_, 5, "false") == 0) {
            value.bool_value = false;
            position_ += 5;
            return value;
        }
        throw std::runtime_error("Invalid JSON boolean");
    }

    JsonValue ParseNull() {
        if (text_.compare(position_, 4, "null") != 0) {
            throw std::runtime_error("Invalid JSON null");
        }
        position_ += 4;
        return JsonValue{};
    }

    JsonValue ParseNumber() {
        const std::size_t start = position_;
        if (text_[position_] == '-') {
            ++position_;
        }
        while (position_ < text_.size() && std::isdigit(static_cast<unsigned char>(text_[position_])) != 0) {
            ++position_;
        }
        if (position_ < text_.size() && text_[position_] == '.') {
            ++position_;
            while (position_ < text_.size() && std::isdigit(static_cast<unsigned char>(text_[position_])) != 0) {
                ++position_;
            }
        }
        JsonValue value;
        value.type = JsonValue::Type::Number;
        value.number_value = std::stod(text_.substr(start, position_ - start));
        return value;
    }

    std::string ParseString() {
        Expect('"');
        std::string value;
        while (position_ < text_.size()) {
            char ch = text_[position_++];
            if (ch == '"') {
                return value;
            }
            if (ch == '\\') {
                if (position_ >= text_.size()) {
                    throw std::runtime_error("Invalid JSON escape");
                }
                char escaped = text_[position_++];
                switch (escaped) {
                case '"':
                case '\\':
                case '/':
                    value.push_back(escaped);
                    break;
                case 'b':
                    value.push_back('\b');
                    break;
                case 'f':
                    value.push_back('\f');
                    break;
                case 'n':
                    value.push_back('\n');
                    break;
                case 'r':
                    value.push_back('\r');
                    break;
                case 't':
                    value.push_back('\t');
                    break;
                case 'u':
                    if (position_ + 4 > text_.size()) {
                        throw std::runtime_error("Invalid JSON unicode escape");
                    }
                    value.push_back('?');
                    position_ += 4;
                    break;
                default:
                    throw std::runtime_error("Unsupported JSON escape");
                }
                continue;
            }
            value.push_back(ch);
        }
        throw std::runtime_error("Unterminated JSON string");
    }

    void SkipWhitespace() {
        while (position_ < text_.size() && std::isspace(static_cast<unsigned char>(text_[position_])) != 0) {
            ++position_;
        }
    }

    bool TryConsume(char expected) {
        if (position_ < text_.size() && text_[position_] == expected) {
            ++position_;
            return true;
        }
        return false;
    }

    void Expect(char expected) {
        if (position_ >= text_.size() || text_[position_] != expected) {
            throw std::runtime_error(std::string("Expected JSON character: ") + expected);
        }
        ++position_;
    }

    std::string text_;
    std::size_t position_ = 0;
};

struct StateTensorSpec {
    std::string name;
    std::string module_name;
    std::string key;
    std::string dtype;
    std::vector<std::int64_t> shape;
};

struct RuntimeManifest {
    std::filesystem::path manifest_path;
    std::filesystem::path voice_encoder_path;
    std::filesystem::path flow_lm_prefill_path;
    std::filesystem::path flow_lm_step_path;
    std::filesystem::path mimi_decoder_step_path;
    std::filesystem::path default_voice_state_path;
    std::filesystem::path flow_state_spec_path;
    std::filesystem::path mimi_state_spec_path;
    std::filesystem::path tokenizer_path;
    std::filesystem::path tokenizer_vocab_path;
    int sample_rate = 24000;
    bool pad_with_spaces_for_short_inputs = false;
    bool remove_semicolons = false;
};

struct TokenPiece {
    std::string piece;
    std::int64_t id = -1;
    double score = 0.0;
};

struct TokenizerData {
    bool add_dummy_prefix = true;
    bool remove_extra_whitespaces = false;
    bool escape_whitespaces = true;
    std::int64_t unk_id = 0;
    std::int64_t bos_id = 1;
    std::int64_t eos_id = 2;
    std::int64_t pad_id = 3;
    std::unordered_map<std::string, std::int64_t> byte_fallback_ids;
    std::unordered_map<std::int64_t, std::string> id_to_piece;
    std::unordered_map<std::int64_t, unsigned char> id_to_byte_fallback;
    std::vector<TokenPiece> pieces;
    std::unordered_set<std::size_t> piece_lengths;
    std::size_t max_piece_length = 0;
};

struct VoiceStateTensor {
    std::string key;
    ONNXTensorElementDataType type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
    std::vector<std::int64_t> shape;
    std::vector<std::uint8_t> bytes;
};

bool FileExists(const std::filesystem::path& path) {
    std::ifstream stream(path, std::ios::binary);
    return stream.good();
}

std::string ReadTextFile(const std::filesystem::path& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) {
        throw std::runtime_error("Failed to open file: " + path.string());
    }
    return std::string(std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>());
}

std::filesystem::path ResolveManifestPath(const std::string& manifest_path) {
    std::filesystem::path path(manifest_path);
    if (path.is_absolute()) {
        return path;
    }
    return std::filesystem::absolute(path);
}

std::filesystem::path ResolveRelativeToManifest(
    const std::filesystem::path& manifest_path, const std::string& relative_path
) {
    const std::filesystem::path path(relative_path);
    if (path.is_absolute()) {
        return path;
    }
    return std::filesystem::weakly_canonical(manifest_path.parent_path() / path);
}

int JsonInt(const JsonValue& value) {
    return static_cast<int>(value.number_value);
}

std::string JsonString(const JsonValue& value) {
    return value.string_value;
}

bool JsonBool(const JsonValue& value) {
    return value.bool_value;
}

std::vector<StateTensorSpec> LoadStateSpec(const std::filesystem::path& path) {
    const JsonValue root = JsonParser(ReadTextFile(path)).Parse();
    std::vector<StateTensorSpec> result;
    for (const JsonValue& item : root.array_value) {
        StateTensorSpec spec;
        spec.name = JsonString(item.At("name"));
        spec.module_name = JsonString(item.At("module_name"));
        spec.key = JsonString(item.At("key"));
        spec.dtype = JsonString(item.At("dtype"));
        for (const JsonValue& dim : item.At("shape").array_value) {
            spec.shape.push_back(static_cast<std::int64_t>(dim.number_value));
        }
        result.push_back(std::move(spec));
    }
    return result;
}

RuntimeManifest LoadManifest(const std::string& manifest_path_string) {
    RuntimeManifest manifest;
    manifest.manifest_path = ResolveManifestPath(manifest_path_string);
    const JsonValue root = JsonParser(ReadTextFile(manifest.manifest_path)).Parse();
    manifest.sample_rate = JsonInt(root.At("sample_rate"));
    if (root.Has("pad_with_spaces_for_short_inputs")) {
        manifest.pad_with_spaces_for_short_inputs = JsonBool(root.At("pad_with_spaces_for_short_inputs"));
    }
    if (root.Has("remove_semicolons")) {
        manifest.remove_semicolons = JsonBool(root.At("remove_semicolons"));
    }
    manifest.voice_encoder_path =
        ResolveRelativeToManifest(manifest.manifest_path, JsonString(root.At("graphs").At("voice_encoder").At("path")));
    manifest.flow_lm_prefill_path = ResolveRelativeToManifest(
        manifest.manifest_path, JsonString(root.At("graphs").At("flow_lm_prefill").At("path")));
    manifest.flow_lm_step_path = ResolveRelativeToManifest(
        manifest.manifest_path, JsonString(root.At("graphs").At("flow_lm_step").At("path")));
    manifest.mimi_decoder_step_path = ResolveRelativeToManifest(
        manifest.manifest_path, JsonString(root.At("graphs").At("mimi_decoder_step").At("path")));
    manifest.default_voice_state_path =
        ResolveRelativeToManifest(manifest.manifest_path, JsonString(root.At("default_voice_state")));
    manifest.flow_state_spec_path = ResolveRelativeToManifest(
        manifest.manifest_path, JsonString(root.At("state_specs").At("flow_lm")));
    manifest.mimi_state_spec_path = ResolveRelativeToManifest(
        manifest.manifest_path, JsonString(root.At("state_specs").At("mimi")));
    if (root.Has("tokenizer")) {
        manifest.tokenizer_path =
            ResolveRelativeToManifest(manifest.manifest_path, JsonString(root.At("tokenizer").At("path")));
        if (root.At("tokenizer").Has("vocab_path")) {
            manifest.tokenizer_vocab_path = ResolveRelativeToManifest(
                manifest.manifest_path, JsonString(root.At("tokenizer").At("vocab_path")));
        }
    }
    return manifest;
}

std::string DecodeBase64(const std::string& input) {
    static const std::string alphabet =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::vector<int> table(256, -1);
    for (std::size_t i = 0; i < alphabet.size(); ++i) {
        table[static_cast<unsigned char>(alphabet[i])] = static_cast<int>(i);
    }

    std::string output;
    int val = 0;
    int valb = -8;
    for (unsigned char c : input) {
        if (table[c] == -1) {
            if (c == '=') {
                break;
            }
            continue;
        }
        val = (val << 6) + table[c];
        valb += 6;
        if (valb >= 0) {
            output.push_back(static_cast<char>((val >> valb) & 0xFF));
            valb -= 8;
        }
    }
    return output;
}

TokenizerData LoadTokenizerData(const std::filesystem::path& path) {
    const JsonValue root = JsonParser(ReadTextFile(path)).Parse();
    TokenizerData data;
    if (root.Has("normalizer")) {
        const JsonValue& normalizer = root.At("normalizer");
        data.add_dummy_prefix = JsonBool(normalizer.At("add_dummy_prefix"));
        data.remove_extra_whitespaces = JsonBool(normalizer.At("remove_extra_whitespaces"));
        data.escape_whitespaces = JsonBool(normalizer.At("escape_whitespaces"));
    }
    data.unk_id = static_cast<std::int64_t>(root.At("unk_id").number_value);
    data.bos_id = static_cast<std::int64_t>(root.At("bos_id").number_value);
    data.eos_id = static_cast<std::int64_t>(root.At("eos_id").number_value);
    data.pad_id = static_cast<std::int64_t>(root.At("pad_id").number_value);

    if (root.Has("byte_fallback_ids")) {
        for (const auto& entry : root.At("byte_fallback_ids").object_value) {
            const std::int64_t token_id = static_cast<std::int64_t>(entry.second.number_value);
            data.byte_fallback_ids.emplace(entry.first, token_id);
            data.id_to_byte_fallback.emplace(token_id, static_cast<unsigned char>(std::stoi(entry.first)));
        }
    }

    data.pieces.reserve(root.At("pieces").array_value.size());
    for (const JsonValue& item : root.At("pieces").array_value) {
        TokenPiece piece;
        piece.id = static_cast<std::int64_t>(item.At("id").number_value);
        piece.score = item.At("score").number_value;
        piece.piece = DecodeBase64(JsonString(item.At("piece_base64")));
        data.id_to_piece.emplace(piece.id, piece.piece);
        data.max_piece_length = std::max(data.max_piece_length, piece.piece.size());
        data.piece_lengths.insert(piece.piece.size());
        data.pieces.push_back(std::move(piece));
    }
    std::sort(data.pieces.begin(), data.pieces.end(), [](const TokenPiece& a, const TokenPiece& b) {
        if (a.piece.size() != b.piece.size()) {
            return a.piece.size() > b.piece.size();
        }
        return a.score > b.score;
    });
    return data;
}

ONNXTensorElementDataType ParseTensorType(const std::string& dtype) {
    if (dtype == "float32" || dtype == "F32") {
        return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
    }
    if (dtype == "int64" || dtype == "I64") {
        return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
    }
    if (dtype == "bool" || dtype == "BOOL") {
        return ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL;
    }
    throw std::runtime_error("Unsupported tensor dtype: " + dtype);
}

std::size_t ElementSize(ONNXTensorElementDataType type) {
    switch (type) {
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:
        return sizeof(float);
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64:
        return sizeof(std::int64_t);
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL:
        return sizeof(bool);
    default:
        throw std::runtime_error("Unsupported element type");
    }
}

std::size_t ElementCount(const std::vector<std::int64_t>& shape) {
    if (shape.empty()) {
        return 1;
    }
    std::size_t count = 1;
    for (std::int64_t dim : shape) {
        count *= static_cast<std::size_t>(std::max<std::int64_t>(dim, 0));
    }
    return count;
}

template <typename T>
T ReadLittleEndian(const std::vector<std::uint8_t>& data, std::size_t offset) {
    T value{};
    std::memcpy(&value, data.data() + offset, sizeof(T));
    return value;
}

std::uint64_t ReadU64(const std::vector<std::uint8_t>& data, std::size_t offset) {
    return ReadLittleEndian<std::uint64_t>(data, offset);
}

std::uint32_t ReadU32(const std::vector<std::uint8_t>& data, std::size_t offset) {
    return ReadLittleEndian<std::uint32_t>(data, offset);
}

std::vector<VoiceStateTensor> LoadSafeTensors(const std::filesystem::path& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) {
        throw std::runtime_error("Failed to open safetensors file: " + path.string());
    }
    std::vector<std::uint8_t> file_data(
        (std::istreambuf_iterator<char>(stream)), std::istreambuf_iterator<char>());

    if (file_data.size() < 8) {
        throw std::runtime_error("Invalid safetensors file: too small");
    }

    const std::uint64_t header_size = ReadU64(file_data, 0);
    const std::size_t header_offset = 8;
    const std::size_t data_offset = header_offset + static_cast<std::size_t>(header_size);
    if (data_offset > file_data.size()) {
        throw std::runtime_error("Invalid safetensors file: bad header size");
    }

    std::string header_text(
        reinterpret_cast<const char*>(file_data.data() + header_offset), static_cast<std::size_t>(header_size));
    const JsonValue header = JsonParser(header_text).Parse();

    std::vector<VoiceStateTensor> result;
    for (const auto& entry : header.object_value) {
        if (entry.first == "__metadata__") {
            continue;
        }

        const JsonValue& tensor_info = entry.second;
        VoiceStateTensor tensor;
        tensor.key = entry.first;
        tensor.type = ParseTensorType(JsonString(tensor_info.At("dtype")));
        for (const JsonValue& dim : tensor_info.At("shape").array_value) {
            tensor.shape.push_back(static_cast<std::int64_t>(dim.number_value));
        }

        const JsonValue& offsets = tensor_info.At("data_offsets");
        const std::size_t begin = static_cast<std::size_t>(offsets.array_value[0].number_value);
        const std::size_t end = static_cast<std::size_t>(offsets.array_value[1].number_value);
        if (data_offset + end > file_data.size() || end < begin) {
            throw std::runtime_error("Invalid safetensors tensor offsets: " + tensor.key);
        }
        tensor.bytes.assign(file_data.begin() + static_cast<std::ptrdiff_t>(data_offset + begin),
                            file_data.begin() + static_cast<std::ptrdiff_t>(data_offset + end));
        result.push_back(std::move(tensor));
    }

    std::sort(result.begin(), result.end(), [](const VoiceStateTensor& a, const VoiceStateTensor& b) {
        return a.key < b.key;
    });
    return result;
}

std::vector<std::int64_t> BuildPlaceholderTokens(const std::string& text) {
    const std::size_t token_count = 8;
    std::vector<std::int64_t> tokens(token_count, 1);
    for (std::size_t i = 0; i < token_count; ++i) {
        tokens[i] = 1 + static_cast<std::int64_t>(((text.size() + i) % 64));
    }
    return tokens;
}

std::string NormalizeForSentencePiece(const TokenizerData& tokenizer, const std::string& text) {
    std::string normalized = text;
    if (tokenizer.remove_extra_whitespaces) {
        normalized = std::regex_replace(normalized, std::regex("[[:space:]]+"), " ");
        if (!normalized.empty() && normalized.front() == ' ') {
            normalized.erase(normalized.begin());
        }
        if (!normalized.empty() && normalized.back() == ' ') {
            normalized.pop_back();
        }
    }
    if (tokenizer.add_dummy_prefix) {
        normalized.insert(normalized.begin(), ' ');
    }
    if (tokenizer.escape_whitespaces) {
        normalized = std::regex_replace(normalized, std::regex(" "), "\xE2\x96\x81");
    }
    return normalized;
}

std::vector<std::int64_t> TokenizeWithExportedVocab(const TokenizerData& tokenizer, const std::string& text) {
    const std::string normalized = NormalizeForSentencePiece(tokenizer, text);
    const std::size_t n = normalized.size();
    constexpr double kNegativeInfinity = -1.0e30;
    std::vector<double> best_score(n + 1, kNegativeInfinity);
    std::vector<std::int64_t> best_id(n + 1, tokenizer.unk_id);
    std::vector<std::size_t> best_next(n + 1, n);
    best_score[n] = 0.0;

    for (std::ptrdiff_t start = static_cast<std::ptrdiff_t>(n) - 1; start >= 0; --start) {
        bool matched = false;
        for (const TokenPiece& piece : tokenizer.pieces) {
            const std::size_t length = piece.piece.size();
            if (start + static_cast<std::ptrdiff_t>(length) > static_cast<std::ptrdiff_t>(n)) {
                continue;
            }
            if (normalized.compare(static_cast<std::size_t>(start), length, piece.piece) != 0) {
                continue;
            }
            const double score = piece.score + best_score[static_cast<std::size_t>(start) + length];
            if (!matched || score > best_score[static_cast<std::size_t>(start)]) {
                matched = true;
                best_score[static_cast<std::size_t>(start)] = score;
                best_id[static_cast<std::size_t>(start)] = piece.id;
                best_next[static_cast<std::size_t>(start)] = static_cast<std::size_t>(start) + length;
            }
        }

        if (!matched) {
            const unsigned char byte = static_cast<unsigned char>(normalized[static_cast<std::size_t>(start)]);
            const auto it = tokenizer.byte_fallback_ids.find(std::to_string(static_cast<int>(byte)));
            best_id[static_cast<std::size_t>(start)] =
                it != tokenizer.byte_fallback_ids.end() ? it->second : tokenizer.unk_id;
            best_score[static_cast<std::size_t>(start)] = best_score[static_cast<std::size_t>(start) + 1] - 100.0;
            best_next[static_cast<std::size_t>(start)] = static_cast<std::size_t>(start) + 1;
        }
    }

    std::vector<std::int64_t> tokens;
    for (std::size_t position = 0; position < n; position = best_next[position]) {
        tokens.push_back(best_id[position]);
        if (best_next[position] <= position) {
            break;
        }
    }
    if (tokens.empty()) {
        tokens.push_back(tokenizer.unk_id);
    }
    return tokens;
}

std::string TrimAsciiWhitespace(const std::string& text) {
    std::size_t start = 0;
    while (start < text.size() && std::isspace(static_cast<unsigned char>(text[start])) != 0) {
        ++start;
    }
    std::size_t end = text.size();
    while (end > start && std::isspace(static_cast<unsigned char>(text[end - 1])) != 0) {
        --end;
    }
    return text.substr(start, end - start);
}

std::string DecodeTokensWithExportedVocab(
    const TokenizerData& tokenizer, const std::vector<std::int64_t>& tokens, std::size_t begin, std::size_t end
) {
    std::string text;
    for (std::size_t i = begin; i < end; ++i) {
        const auto it = tokenizer.id_to_piece.find(tokens[i]);
        if (it != tokenizer.id_to_piece.end()) {
            text += it->second;
            continue;
        }
        const auto byte_it = tokenizer.id_to_byte_fallback.find(tokens[i]);
        if (byte_it != tokenizer.id_to_byte_fallback.end()) {
            text.push_back(static_cast<char>(byte_it->second));
        }
    }

    if (tokenizer.escape_whitespaces) {
        const std::string marker = "\xE2\x96\x81";
        std::string restored;
        for (std::size_t i = 0; i < text.size();) {
            if (i + marker.size() <= text.size() && text.compare(i, marker.size(), marker) == 0) {
                restored.push_back(' ');
                i += marker.size();
            } else {
                restored.push_back(text[i]);
                ++i;
            }
        }
        text = restored;
    }

    return TrimAsciiWhitespace(text);
}


int CountWords(const std::string& text) {
    int number_of_words = 0;
    bool in_word = false;
    for (char ch : text) {
        const bool is_space = std::isspace(static_cast<unsigned char>(ch)) != 0;
        if (!is_space && !in_word) {
            ++number_of_words;
            in_word = true;
        } else if (is_space) {
            in_word = false;
        }
    }
    return number_of_words;
}

std::pair<std::string, int> PrepareTextPrompt(
    const std::string& text, bool pad_with_spaces_for_short_inputs, bool remove_semicolons
) {
    std::string prepared = TrimAsciiWhitespace(text);
    if (prepared.empty()) {
        throw std::runtime_error("Text prompt cannot be empty");
    }

    std::replace(prepared.begin(), prepared.end(), '\n', ' ');
    std::replace(prepared.begin(), prepared.end(), '\r', ' ');
    prepared = std::regex_replace(prepared, std::regex("[ ]{2,}"), " ");
    prepared = std::regex_replace(prepared, std::regex("\\bPocketTTS\\.C\\b"), "Pocket T T S dot C");
    if (remove_semicolons) {
        std::replace(prepared.begin(), prepared.end(), ';', ',');
    }

    const int number_of_words = CountWords(prepared);
    const int frames_after_eos_guess = number_of_words <= 4 ? 3 : 1;

    if (!prepared.empty()) {
        const unsigned char first = static_cast<unsigned char>(prepared.front());
        if (std::isupper(first) == 0) {
            prepared[0] = static_cast<char>(std::toupper(first));
        }
    }

    if (!prepared.empty()) {
        const unsigned char last = static_cast<unsigned char>(prepared.back());
        if (std::isalnum(last) != 0) {
            prepared.push_back('.');
        }
    }

    if (pad_with_spaces_for_short_inputs && number_of_words < 5) {
        prepared.insert(0, 8, ' ');
    }

    return {prepared, frames_after_eos_guess};
}

std::unordered_set<std::int64_t> BoundaryTokenSet(
    const TokenizerData& tokenizer, const std::string& text
) {
    std::vector<std::int64_t> tokens = TokenizeWithExportedVocab(tokenizer, text);
    if (tokens.size() > 1) {
        tokens.erase(tokens.begin());
    }
    return std::unordered_set<std::int64_t>(tokens.begin(), tokens.end());
}

std::vector<std::size_t> FindBoundaryIndices(
    const std::vector<std::int64_t>& list_of_tokens, const std::unordered_set<std::int64_t>& boundary_tokens
) {
    std::vector<std::size_t> indices = {0};
    bool previous_was_boundary = false;
    for (std::size_t idx = 0; idx < list_of_tokens.size(); ++idx) {
        if (boundary_tokens.find(list_of_tokens[idx]) != boundary_tokens.end()) {
            previous_was_boundary = true;
        } else {
            if (previous_was_boundary) {
                indices.push_back(idx);
            }
            previous_was_boundary = false;
        }
    }
    indices.push_back(list_of_tokens.size());
    return indices;
}

std::vector<std::pair<std::size_t, std::string>> SegmentsFromBoundaries(
    const TokenizerData& tokenizer,
    const std::vector<std::int64_t>& list_of_tokens,
    const std::vector<std::size_t>& boundary_indices
) {
    std::vector<std::pair<std::size_t, std::string>> segments;
    for (std::size_t i = 0; i + 1 < boundary_indices.size(); ++i) {
        const std::size_t start = boundary_indices[i];
        const std::size_t end = boundary_indices[i + 1];
        const std::string text = DecodeTokensWithExportedVocab(tokenizer, list_of_tokens, start, end);
        segments.emplace_back(end - start, text);
    }
    return segments;
}

std::vector<std::string> BuildTextChunks(
    const std::string& text,
    const TokenizerData* tokenizer,
    std::size_t max_tokens,
    bool pad_with_spaces_for_short_inputs,
    bool remove_semicolons
) {
    const std::string fallback_text = TrimAsciiWhitespace(text);
    if (fallback_text.empty()) {
        return {};
    }
    if (tokenizer == nullptr) {
        return {fallback_text};
    }

    const std::string prepared_text =
        PrepareTextPrompt(text, pad_with_spaces_for_short_inputs, remove_semicolons).first;
    const std::vector<std::int64_t> tokens = TokenizeWithExportedVocab(*tokenizer, TrimAsciiWhitespace(prepared_text));
    const std::unordered_set<std::int64_t> end_of_sentence_tokens = BoundaryTokenSet(*tokenizer, ".!...?");
    const std::vector<std::size_t> sentence_boundaries = FindBoundaryIndices(tokens, end_of_sentence_tokens);
    std::vector<std::pair<std::size_t, std::string>> refined_segments =
        SegmentsFromBoundaries(*tokenizer, tokens, sentence_boundaries);

    const std::unordered_set<std::int64_t> fallback_tokens = BoundaryTokenSet(*tokenizer, ",;:");
    std::vector<std::pair<std::size_t, std::string>> split_segments;
    for (const auto& segment : refined_segments) {
        if (segment.first <= max_tokens) {
            split_segments.push_back(segment);
            continue;
        }

        const std::string segment_text = TrimAsciiWhitespace(segment.second);
        const std::vector<std::int64_t> sub_tokens = TokenizeWithExportedVocab(*tokenizer, segment_text);
        const std::vector<std::size_t> sub_boundaries = FindBoundaryIndices(sub_tokens, fallback_tokens);
        const std::vector<std::pair<std::size_t, std::string>> sub_segments =
            SegmentsFromBoundaries(*tokenizer, sub_tokens, sub_boundaries);
        if (sub_segments.size() > 1) {
            split_segments.insert(split_segments.end(), sub_segments.begin(), sub_segments.end());
        } else {
            split_segments.push_back(segment);
        }
    }

    std::vector<std::string> chunks;
    std::string current_chunk;
    std::size_t current_token_count = 0;
    for (const auto& segment : split_segments) {
        const std::string sentence = TrimAsciiWhitespace(segment.second);
        if (sentence.empty()) {
            continue;
        }
        if (current_chunk.empty()) {
            current_chunk = sentence;
            current_token_count = segment.first;
            continue;
        }

        if (current_token_count + segment.first > max_tokens) {
            chunks.push_back(TrimAsciiWhitespace(current_chunk));
            current_chunk = sentence;
            current_token_count = segment.first;
        } else {
            current_chunk += " " + sentence;
            current_token_count += segment.first;
        }
    }

    if (!current_chunk.empty()) {
        chunks.push_back(TrimAsciiWhitespace(current_chunk));
    }
    if (chunks.empty()) {
        chunks.push_back(fallback_text);
    }
    return chunks;
}

int GuessFramesAfterEos(const std::string& text) {
    int number_of_words = 0;
    bool in_word = false;
    for (char ch : text) {
        const bool is_space = std::isspace(static_cast<unsigned char>(ch)) != 0;
        if (!is_space && !in_word) {
            ++number_of_words;
            in_word = true;
        } else if (is_space) {
            in_word = false;
        }
    }
    return number_of_words <= 4 ? 3 : 1;
}

int EstimateMaxGenLen(int token_count) {
    constexpr double tokens_per_second_estimate = 3.0;
    constexpr double gen_seconds_padding = 0.5;
    constexpr double frame_rate = 12.5;
    const double gen_len_sec = token_count / tokens_per_second_estimate + gen_seconds_padding;
    return static_cast<int>(std::ceil(gen_len_sec * frame_rate));
}

std::vector<float> ReadMonoWav16(const std::filesystem::path& path, int target_sample_rate) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) {
        throw std::runtime_error("Failed to open wav file: " + path.string());
    }

    std::vector<std::uint8_t> bytes((std::istreambuf_iterator<char>(stream)), std::istreambuf_iterator<char>());
    if (bytes.size() < 44 || std::string(reinterpret_cast<const char*>(bytes.data()), 4) != "RIFF") {
        throw std::runtime_error("Unsupported wav file: " + path.string());
    }

    std::uint16_t channels = 0;
    std::uint32_t sample_rate = 0;
    std::uint16_t bits_per_sample = 0;
    std::size_t data_chunk_offset = 0;
    std::uint32_t data_chunk_size = 0;

    std::size_t chunk_offset = 12;
    while (chunk_offset + 8 <= bytes.size()) {
        const std::string chunk_id(reinterpret_cast<const char*>(bytes.data() + chunk_offset), 4);
        const std::uint32_t chunk_size = ReadLittleEndian<std::uint32_t>(bytes, chunk_offset + 4);
        const std::size_t payload_offset = chunk_offset + 8;
        if (payload_offset + chunk_size > bytes.size()) {
            break;
        }

        if (chunk_id == "fmt ") {
            channels = ReadLittleEndian<std::uint16_t>(bytes, payload_offset + 2);
            sample_rate = ReadLittleEndian<std::uint32_t>(bytes, payload_offset + 4);
            bits_per_sample = ReadLittleEndian<std::uint16_t>(bytes, payload_offset + 14);
        } else if (chunk_id == "data") {
            data_chunk_offset = payload_offset;
            data_chunk_size = chunk_size;
            break;
        }

        chunk_offset = payload_offset + chunk_size + (chunk_size % 2);
    }

    if (channels == 0 || sample_rate == 0 || bits_per_sample != 16 || data_chunk_offset == 0) {
        throw std::runtime_error("Only 16-bit PCM wav with fmt/data chunks is supported for voice audio");
    }

    {
        const std::size_t sample_count = data_chunk_size / sizeof(std::int16_t) / channels;
            std::vector<float> mono(sample_count, 0.0f);
            const std::int16_t* pcm = reinterpret_cast<const std::int16_t*>(bytes.data() + data_chunk_offset);
            for (std::size_t i = 0; i < sample_count; ++i) {
                double acc = 0.0;
                for (std::uint16_t ch = 0; ch < channels; ++ch) {
                    acc += static_cast<double>(pcm[i * channels + ch]) / 32768.0;
                }
                mono[i] = static_cast<float>(acc / channels);
            }

            if (sample_rate == static_cast<std::uint32_t>(target_sample_rate)) {
                return mono;
            }

            const double ratio = static_cast<double>(target_sample_rate) / static_cast<double>(sample_rate);
            const std::size_t out_count = static_cast<std::size_t>(mono.size() * ratio);
            std::vector<float> resampled(out_count, 0.0f);
            for (std::size_t i = 0; i < out_count; ++i) {
                const double src = static_cast<double>(i) / ratio;
                const std::size_t left = static_cast<std::size_t>(src);
                const std::size_t right = std::min(left + 1, mono.size() - 1);
                const double frac = src - static_cast<double>(left);
                resampled[i] = static_cast<float>((1.0 - frac) * mono[left] + frac * mono[right]);
            }
            return resampled;
    }
}

#ifdef POCKET_TTS_C_HAS_ORT
Ort::Value MakeTensor(
    Ort::MemoryInfo& memory_info,
    const std::vector<std::int64_t>& shape,
    ONNXTensorElementDataType type,
    void* data,
    std::size_t byte_size
) {
    switch (type) {
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:
        return Ort::Value::CreateTensor<float>(
            memory_info, static_cast<float*>(data), byte_size / sizeof(float), shape.data(), shape.size());
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64:
        return Ort::Value::CreateTensor<std::int64_t>(
            memory_info, static_cast<std::int64_t*>(data), byte_size / sizeof(std::int64_t), shape.data(), shape.size());
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL:
        return Ort::Value::CreateTensor<bool>(
            memory_info, static_cast<bool*>(data), byte_size / sizeof(bool), shape.data(), shape.size());
    default:
        throw std::runtime_error("Unsupported tensor element type for creation");
    }
}

std::vector<const char*> ToCStrings(const std::vector<std::string>& values) {
    std::vector<const char*> result;
    result.reserve(values.size());
    for (const std::string& value : values) {
        result.push_back(value.c_str());
    }
    return result;
}
#endif

void WriteLittleEndian16(std::ofstream& stream, std::uint16_t value) {
    stream.put(static_cast<char>(value & 0xFF));
    stream.put(static_cast<char>((value >> 8) & 0xFF));
}

void WriteLittleEndian32(std::ofstream& stream, std::uint32_t value) {
    stream.put(static_cast<char>(value & 0xFF));
    stream.put(static_cast<char>((value >> 8) & 0xFF));
    stream.put(static_cast<char>((value >> 16) & 0xFF));
    stream.put(static_cast<char>((value >> 24) & 0xFF));
}

}  // namespace

class Engine::Impl {
public:
    Impl()
#ifdef POCKET_TTS_C_HAS_ORT
        : env_(ORT_LOGGING_LEVEL_WARNING, "pocket_tts_c"), memory_info_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)) {
    }
#else
    {
    }
#endif

#ifdef POCKET_TTS_C_HAS_ORT
    void EnsureLoaded(const std::string& manifest_path_string, const std::string& voice_path_override) {
        if (loaded_manifest_path_ == manifest_path_string && loaded_voice_path_ == voice_path_override) {
            return;
        }

        manifest_ = LoadManifest(manifest_path_string);
        flow_state_spec_ = LoadStateSpec(manifest_.flow_state_spec_path);
        mimi_state_spec_ = LoadStateSpec(manifest_.mimi_state_spec_path);
        if (!manifest_.tokenizer_vocab_path.empty()) {
            tokenizer_data_ = LoadTokenizerData(manifest_.tokenizer_vocab_path);
            has_tokenizer_data_ = true;
        } else {
            has_tokenizer_data_ = false;
        }

        const std::filesystem::path voice_path =
            voice_path_override.empty() ? manifest_.default_voice_state_path : std::filesystem::absolute(voice_path_override);
        voice_state_ = LoadSafeTensors(voice_path);

        voice_encoder_ = CreateSession(manifest_.voice_encoder_path);
        flow_prefill_ = CreateSession(manifest_.flow_lm_prefill_path);
        flow_step_ = CreateSession(manifest_.flow_lm_step_path);
        mimi_step_ = CreateSession(manifest_.mimi_decoder_step_path);

        loaded_manifest_path_ = manifest_path_string;
        loaded_voice_path_ = voice_path_override;
    }

    AudioBuffer Synthesize(const std::string& text, const SynthesisOptions& options) {
        EnsureLoaded(options.manifest_path, options.voice_path);

        const TokenizerData* tokenizer = has_tokenizer_data_ ? &tokenizer_data_ : nullptr;
        const int cache_capacity = static_cast<int>(CacheCapacity(flow_state_spec_));
        const int initial_offset = options.voice_audio_path.empty() ? static_cast<int>(InitialOffset(voice_state_)) : 0;
        const int dynamic_max_tokens = std::max(16, std::min(50, (cache_capacity - initial_offset - 32) / 6));
        const std::vector<std::string> chunks = BuildTextChunks(
            text,
            tokenizer,
            dynamic_max_tokens,
            manifest_.pad_with_spaces_for_short_inputs,
            manifest_.remove_semicolons);
        std::cerr << "[PocketTTS.C] chunks=" << chunks.size() << " max_tokens=" << dynamic_max_tokens
                  << " cache_capacity=" << cache_capacity << " initial_offset=" << initial_offset << "\n";

        std::vector<float> shared_audio_conditioning;
        if (!options.voice_audio_path.empty()) {
            const std::vector<float> prompt_audio = ReadMonoWav16(options.voice_audio_path, manifest_.sample_rate);
            shared_audio_conditioning = RunVoiceEncoder(prompt_audio);
        }

        std::vector<float> concatenated_audio;
        for (std::size_t chunk_index = 0; chunk_index < chunks.size(); ++chunk_index) {
            const std::string& chunk = chunks[chunk_index];
            const std::vector<float> chunk_audio = SynthesizeChunk(chunk, options, shared_audio_conditioning);
            std::cerr << "[PocketTTS.C] chunk=" << (chunk_index + 1) << "/" << chunks.size()
                      << " seconds=" << (static_cast<double>(chunk_audio.size()) / manifest_.sample_rate)
                      << " text=\"" << chunk.substr(0, std::min<std::size_t>(80, chunk.size()))
                      << (chunk.size() > 80 ? "..." : "") << "\"\n";
            concatenated_audio.insert(concatenated_audio.end(), chunk_audio.begin(), chunk_audio.end());
        }

        AudioBuffer result;
        result.sample_rate = options.sample_rate > 0 ? options.sample_rate : manifest_.sample_rate;
        result.samples = std::move(concatenated_audio);
        return result;
    }

private:
    std::vector<float> SynthesizeChunk(
        const std::string& text, const SynthesisOptions& options, const std::vector<float>& shared_audio_conditioning
    ) {
        const TokenizerData* tokenizer = has_tokenizer_data_ ? &tokenizer_data_ : nullptr;

        std::vector<std::int64_t> text_tokens;
        try {
            if (has_tokenizer_data_) {
                text_tokens = TokenizeWithExportedVocab(tokenizer_data_, text);
            }
        } catch (...) {
        }
        if (text_tokens.empty()) {
            text_tokens = BuildPlaceholderTokens(text);
        }

        const int cache_capacity = static_cast<int>(CacheCapacity(flow_state_spec_));
        const int initial_offset = options.voice_audio_path.empty() ? static_cast<int>(InitialOffset(voice_state_)) : 0;
        const int estimated_generation_steps = std::max(8, EstimateMaxGenLen(static_cast<int>(text_tokens.size())));
        const int cache_safety_margin = 8;
        const int required_budget = initial_offset + static_cast<int>(text_tokens.size()) + estimated_generation_steps + cache_safety_margin;
        if (required_budget >= cache_capacity && tokenizer != nullptr && text_tokens.size() > 8) {
            const std::size_t split_budget = std::max<std::size_t>(8, text_tokens.size() / 2);
            const std::vector<std::string> subchunks = BuildTextChunks(
                text,
                tokenizer,
                split_budget,
                manifest_.pad_with_spaces_for_short_inputs,
                manifest_.remove_semicolons);
            if (subchunks.size() > 1) {
                std::vector<float> combined_audio;
                for (const std::string& subchunk : subchunks) {
                    const std::vector<float> subchunk_audio = SynthesizeChunk(subchunk, options, shared_audio_conditioning);
                    combined_audio.insert(combined_audio.end(), subchunk_audio.begin(), subchunk_audio.end());
                }
                return combined_audio;
            }
        }

        std::vector<float> audio_conditioning;
        std::vector<std::vector<std::uint8_t>> flow_state_buffers;
        if (!options.voice_audio_path.empty()) {
            audio_conditioning = shared_audio_conditioning;
            flow_state_buffers = BuildZeroStateBuffers(flow_state_spec_);
        } else {
            audio_conditioning.clear();
            flow_state_buffers = BuildStateBuffers(
                flow_state_spec_, voice_state_, CacheCapacity(flow_state_spec_));
        }
        RunFlowPrefill(text_tokens, audio_conditioning, flow_state_buffers);

        std::vector<std::vector<std::uint8_t>> mimi_state_buffers = BuildZeroStateBuffers(mimi_state_spec_);
        std::vector<float> audio;

        const int max_safe_generation_steps = std::max(
            8,
            cache_capacity - initial_offset - static_cast<int>(text_tokens.size()) - 8
        );
        const int generation_steps = std::min(estimated_generation_steps, max_safe_generation_steps);
        const int frames_after_eos = GuessFramesAfterEos(text);
        std::vector<float> latent_frame(32, std::numeric_limits<float>::quiet_NaN());
        int eos_step = -1;
        int actual_steps = 0;
        for (int step = 0; step < generation_steps; ++step) {
            const int current_offset = static_cast<int>(CurrentOffset(flow_state_spec_, flow_state_buffers));
            if (current_offset >= cache_capacity - cache_safety_margin) {
                break;
            }

            bool is_eos = false;
            RunFlowStep(latent_frame, flow_state_buffers, latent_frame, is_eos);
            RunMimiStep(latent_frame, mimi_state_buffers, audio);
            actual_steps = step + 1;
            if (is_eos && eos_step < 0) {
                eos_step = step;
            }
            if (eos_step >= 0 && step >= eos_step + frames_after_eos) {
                break;
            }
        }

        std::cerr << "[PocketTTS.C]   tokens=" << text_tokens.size()
                  << " est_steps=" << estimated_generation_steps
                  << " max_safe_steps=" << max_safe_generation_steps
                  << " actual_steps=" << actual_steps
                  << " eos_step=" << eos_step
                  << " frames_after_eos=" << frames_after_eos
                  << " seconds=" << (static_cast<double>(audio.size()) / manifest_.sample_rate)
                  << "\n";

        return audio;
    }

    Ort::SessionOptions CreateSessionOptions() const {
        Ort::SessionOptions options;
        options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        options.SetIntraOpNumThreads(1);
        options.SetInterOpNumThreads(1);
        return options;
    }

    std::unique_ptr<Ort::Session> CreateSession(const std::filesystem::path& path) {
        if (!FileExists(path)) {
            throw std::runtime_error("Required ONNX file not found: " + path.string());
        }
        const std::wstring wide_path = path.wstring();
        return std::make_unique<Ort::Session>(env_, wide_path.c_str(), CreateSessionOptions());
    }

    std::vector<std::vector<std::uint8_t>> BuildZeroStateBuffers(const std::vector<StateTensorSpec>& spec) const {
        std::vector<std::vector<std::uint8_t>> buffers;
        for (const StateTensorSpec& item : spec) {
            buffers.push_back(std::vector<std::uint8_t>(ElementCount(item.shape) * ElementSize(ParseTensorType(item.dtype)), 0));
        }
        return buffers;
    }

    std::vector<std::int64_t> ResizeStateShape(
        const StateTensorSpec& item, std::int64_t required_sequence_length
    ) const {
        std::vector<std::int64_t> shape = item.shape;
        if (item.key == "cache" && shape.size() >= 3) {
            shape[2] = std::max(shape[2], required_sequence_length);
        }
        return shape;
    }

    std::int64_t CacheCapacity(const std::vector<StateTensorSpec>& spec) const {
        for (const StateTensorSpec& item : spec) {
            if (item.key == "cache" && item.shape.size() >= 3) {
                return item.shape[2];
            }
        }
        return 512;
    }

    std::int64_t InitialOffset(const std::vector<VoiceStateTensor>& tensors) const {
        for (const VoiceStateTensor& tensor : tensors) {
            if (
                tensor.key.size() >= 7 &&
                tensor.key.compare(tensor.key.size() - 7, 7, "/offset") == 0 &&
                tensor.bytes.size() >= sizeof(std::int64_t)
            ) {
                return ReadLittleEndian<std::int64_t>(tensor.bytes, 0);
            }
        }
        return 0;
    }

    std::int64_t CurrentOffset(
        const std::vector<StateTensorSpec>& spec, const std::vector<std::vector<std::uint8_t>>& buffers
    ) const {
        for (std::size_t i = 0; i < spec.size(); ++i) {
            if (spec[i].key == "offset" && buffers[i].size() >= sizeof(std::int64_t)) {
                return ReadLittleEndian<std::int64_t>(buffers[i], 0);
            }
        }
        return 0;
    }

    std::vector<std::vector<std::uint8_t>> BuildZeroStateBuffers(
        const std::vector<StateTensorSpec>& spec, std::int64_t required_sequence_length
    ) const {
        std::vector<std::vector<std::uint8_t>> buffers;
        for (const StateTensorSpec& item : spec) {
            const std::vector<std::int64_t> shape = ResizeStateShape(item, required_sequence_length);
            buffers.push_back(std::vector<std::uint8_t>(ElementCount(shape) * ElementSize(ParseTensorType(item.dtype)), 0));
        }
        return buffers;
    }

    std::vector<std::vector<std::uint8_t>> BuildStateBuffers(
        const std::vector<StateTensorSpec>& spec,
        const std::vector<VoiceStateTensor>& tensors,
        std::int64_t required_sequence_length
    ) const {
        std::vector<std::vector<std::uint8_t>> buffers = BuildZeroStateBuffers(spec, required_sequence_length);
        std::unordered_map<std::string, const VoiceStateTensor*> lookup;
        for (const VoiceStateTensor& tensor : tensors) {
            lookup.emplace(tensor.key, &tensor);
        }

        for (std::size_t i = 0; i < spec.size(); ++i) {
            const std::string key = spec[i].module_name + "/" + spec[i].key;
            const auto it = lookup.find(key);
            if (it == lookup.end()) {
                continue;
            }

            const VoiceStateTensor& tensor = *it->second;
            if (spec[i].key == "offset") {
                buffers[i] = tensor.bytes;
                continue;
            }

            const std::vector<std::int64_t> target_shape = ResizeStateShape(spec[i], required_sequence_length);
            if (target_shape.size() == 5 && tensor.shape.size() == 5 && target_shape[2] >= tensor.shape[2]) {
                const std::size_t element_size = ElementSize(ParseTensorType(spec[i].dtype));
                const std::size_t head_block = static_cast<std::size_t>(target_shape[3] * target_shape[4]);
                const std::size_t source_frames = static_cast<std::size_t>(tensor.shape[2]);
                const std::size_t target_frames = static_cast<std::size_t>(target_shape[2]);
                for (std::size_t kv = 0; kv < 2; ++kv) {
                    const std::size_t source_offset = kv * source_frames * head_block * element_size;
                    const std::size_t target_offset = kv * target_frames * head_block * element_size;
                    std::memcpy(
                        buffers[i].data() + static_cast<std::ptrdiff_t>(target_offset),
                        tensor.bytes.data() + static_cast<std::ptrdiff_t>(source_offset),
                        source_frames * head_block * element_size);
                }
            }
        }

        return buffers;
    }

    std::vector<Ort::Value> BuildStateInputs(
        const std::vector<StateTensorSpec>& spec,
        std::vector<std::vector<std::uint8_t>>& buffers,
        std::int64_t required_sequence_length
    ) {
        std::vector<Ort::Value> values;
        values.reserve(spec.size());
        for (std::size_t i = 0; i < spec.size(); ++i) {
            const std::vector<std::int64_t> shape = ResizeStateShape(spec[i], required_sequence_length);
            values.push_back(MakeTensor(
                memory_info_, shape, ParseTensorType(spec[i].dtype), buffers[i].data(), buffers[i].size()));
        }
        return values;
    }

    void UpdateStateFromOutputs(
        const std::vector<StateTensorSpec>& spec,
        const std::vector<Ort::Value>& outputs,
        std::size_t first_output_index,
        std::vector<std::vector<std::uint8_t>>& buffers
    ) {
        for (std::size_t i = 0; i < spec.size(); ++i) {
            Ort::TensorTypeAndShapeInfo info = outputs[first_output_index + i].GetTensorTypeAndShapeInfo();
            const std::size_t byte_size = info.GetElementCount() * ElementSize(ParseTensorType(spec[i].dtype));
            buffers[i].resize(byte_size);
            std::memcpy(buffers[i].data(), outputs[first_output_index + i].GetTensorRawData(), byte_size);
        }
    }

    void RunFlowPrefill(
        const std::vector<std::int64_t>& text_tokens,
        const std::vector<float>& audio_conditioning,
        std::vector<std::vector<std::uint8_t>>& flow_state_buffers
    ) {
        std::vector<std::int64_t> token_shape = {1, static_cast<std::int64_t>(text_tokens.size())};
        std::vector<std::int64_t> conditioning_shape = {
            1, static_cast<std::int64_t>(audio_conditioning.size() / 1024), 1024};

        Ort::Value token_tensor = Ort::Value::CreateTensor<std::int64_t>(
            memory_info_, const_cast<std::int64_t*>(text_tokens.data()), text_tokens.size(), token_shape.data(), token_shape.size());
        Ort::Value conditioning_tensor = Ort::Value::CreateTensor<float>(
            memory_info_, const_cast<float*>(audio_conditioning.data()), audio_conditioning.size(), conditioning_shape.data(), conditioning_shape.size());

        std::vector<Ort::Value> state_inputs = BuildStateInputs(
            flow_state_spec_, flow_state_buffers, CacheCapacity(flow_state_spec_));
        std::vector<std::string> input_names = {"text_tokens", "audio_conditioning"};
        for (const StateTensorSpec& item : flow_state_spec_) {
            input_names.push_back("in_" + item.name);
        }
        std::vector<std::string> output_names;
        for (const StateTensorSpec& item : flow_state_spec_) {
            output_names.push_back("out_" + item.name);
        }

        std::vector<Ort::Value> inputs;
        inputs.reserve(2 + state_inputs.size());
        inputs.push_back(std::move(token_tensor));
        inputs.push_back(std::move(conditioning_tensor));
        for (Ort::Value& value : state_inputs) {
            inputs.push_back(std::move(value));
        }

        std::vector<const char*> input_name_ptrs = ToCStrings(input_names);
        std::vector<const char*> output_name_ptrs = ToCStrings(output_names);
        std::vector<Ort::Value> outputs = flow_prefill_->Run(
            Ort::RunOptions{nullptr}, input_name_ptrs.data(), inputs.data(), inputs.size(), output_name_ptrs.data(), output_name_ptrs.size());
        UpdateStateFromOutputs(flow_state_spec_, outputs, 0, flow_state_buffers);
    }

    std::vector<float> RunVoiceEncoder(const std::vector<float>& audio) {
        std::vector<std::int64_t> audio_shape = {1, 1, static_cast<std::int64_t>(audio.size())};
        Ort::Value audio_tensor = Ort::Value::CreateTensor<float>(
            memory_info_, const_cast<float*>(audio.data()), audio.size(), audio_shape.data(), audio_shape.size());

        std::vector<std::string> input_names = {"audio"};
        std::vector<std::string> output_names = {"voice_conditioning"};
        std::vector<const char*> input_name_ptrs = ToCStrings(input_names);
        std::vector<const char*> output_name_ptrs = ToCStrings(output_names);
        std::vector<Ort::Value> outputs = voice_encoder_->Run(
            Ort::RunOptions{nullptr}, input_name_ptrs.data(), &audio_tensor, 1, output_name_ptrs.data(), output_name_ptrs.size());

        Ort::TensorTypeAndShapeInfo info = outputs[0].GetTensorTypeAndShapeInfo();
        const std::size_t count = info.GetElementCount();
        const float* data = outputs[0].GetTensorData<float>();
        return std::vector<float>(data, data + count);
    }

    void RunFlowStep(
        const std::vector<float>& latent_frame,
        std::vector<std::vector<std::uint8_t>>& flow_state_buffers,
        std::vector<float>& next_latent,
        bool& is_eos
    ) {
        std::vector<std::int64_t> latent_shape = {1, 1, 32};

        Ort::Value latent_tensor = Ort::Value::CreateTensor<float>(
            memory_info_, const_cast<float*>(latent_frame.data()), latent_frame.size(), latent_shape.data(), latent_shape.size());

        std::vector<Ort::Value> state_inputs = BuildStateInputs(
            flow_state_spec_, flow_state_buffers, CacheCapacity(flow_state_spec_));
        std::vector<std::string> input_names = {"backbone_input_latents"};
        for (const StateTensorSpec& item : flow_state_spec_) {
            input_names.push_back("in_" + item.name);
        }
        std::vector<std::string> output_names = {"next_latent", "is_eos"};
        for (const StateTensorSpec& item : flow_state_spec_) {
            output_names.push_back("out_" + item.name);
        }

        std::vector<Ort::Value> inputs;
        inputs.reserve(1 + state_inputs.size());
        inputs.push_back(std::move(latent_tensor));
        for (Ort::Value& value : state_inputs) {
            inputs.push_back(std::move(value));
        }

        std::vector<const char*> input_name_ptrs = ToCStrings(input_names);
        std::vector<const char*> output_name_ptrs = ToCStrings(output_names);
        std::vector<Ort::Value> outputs = flow_step_->Run(
            Ort::RunOptions{nullptr}, input_name_ptrs.data(), inputs.data(), inputs.size(), output_name_ptrs.data(), output_name_ptrs.size());

        const float* latent_output = outputs[0].GetTensorData<float>();
        next_latent.assign(latent_output, latent_output + 32);
        const bool* eos_output = outputs[1].GetTensorData<bool>();
        is_eos = eos_output[0];
        UpdateStateFromOutputs(flow_state_spec_, outputs, 2, flow_state_buffers);
    }

    void RunMimiStep(
        const std::vector<float>& latent_frame,
        std::vector<std::vector<std::uint8_t>>& mimi_state_buffers,
        std::vector<float>& audio
    ) {
        std::vector<std::int64_t> latent_shape = {1, 1, 32};
        Ort::Value latent_tensor = Ort::Value::CreateTensor<float>(
            memory_info_, const_cast<float*>(latent_frame.data()), latent_frame.size(), latent_shape.data(), latent_shape.size());

        std::vector<Ort::Value> state_inputs = BuildStateInputs(
            mimi_state_spec_, mimi_state_buffers, CacheCapacity(mimi_state_spec_));
        std::vector<std::string> input_names = {"latent_frame"};
        for (const StateTensorSpec& item : mimi_state_spec_) {
            input_names.push_back("in_" + item.name);
        }
        std::vector<std::string> output_names = {"audio_chunk"};
        for (const StateTensorSpec& item : mimi_state_spec_) {
            output_names.push_back("out_" + item.name);
        }

        std::vector<Ort::Value> inputs;
        inputs.reserve(1 + state_inputs.size());
        inputs.push_back(std::move(latent_tensor));
        for (Ort::Value& value : state_inputs) {
            inputs.push_back(std::move(value));
        }

        std::vector<const char*> input_name_ptrs = ToCStrings(input_names);
        std::vector<const char*> output_name_ptrs = ToCStrings(output_names);
        std::vector<Ort::Value> outputs = mimi_step_->Run(
            Ort::RunOptions{nullptr}, input_name_ptrs.data(), inputs.data(), inputs.size(), output_name_ptrs.data(), output_name_ptrs.size());

        Ort::TensorTypeAndShapeInfo info = outputs[0].GetTensorTypeAndShapeInfo();
        const std::size_t sample_count = info.GetElementCount();
        const float* samples = outputs[0].GetTensorData<float>();
        audio.insert(audio.end(), samples, samples + sample_count);
        UpdateStateFromOutputs(mimi_state_spec_, outputs, 1, mimi_state_buffers);
    }

    RuntimeManifest manifest_;
    TokenizerData tokenizer_data_;
    bool has_tokenizer_data_ = false;
    std::vector<StateTensorSpec> flow_state_spec_;
    std::vector<StateTensorSpec> mimi_state_spec_;
    std::vector<VoiceStateTensor> voice_state_;
    std::string loaded_manifest_path_;
    std::string loaded_voice_path_;

    Ort::Env env_;
    Ort::MemoryInfo memory_info_{nullptr};
    std::unique_ptr<Ort::Session> voice_encoder_;
    std::unique_ptr<Ort::Session> flow_prefill_;
    std::unique_ptr<Ort::Session> flow_step_;
    std::unique_ptr<Ort::Session> mimi_step_;
#else
    void EnsureLoaded(const std::string& manifest_path_string, const std::string&) {
        if (!FileExists(manifest_path_string)) {
            throw std::runtime_error("Pocket TTS runtime manifest not found: " + manifest_path_string);
        }
    }

    AudioBuffer Synthesize(const std::string& text, const SynthesisOptions& options) {
        EnsureLoaded(options.manifest_path, options.voice_path);
        AudioBuffer audio;
        audio.sample_rate = options.sample_rate;
        audio.samples.assign(static_cast<std::size_t>(audio.sample_rate / 2), 0.0f);
        return audio;
    }
#endif
};

Engine::Engine()
    : impl_(std::make_unique<Impl>()) {
}

Engine::~Engine() = default;

Engine::Engine(Engine&& other) noexcept = default;

Engine& Engine::operator=(Engine&& other) noexcept = default;

AudioBuffer Engine::Synthesize(const std::string& text, const SynthesisOptions& options) {
    if (text.empty()) {
        throw std::runtime_error("input text must not be empty");
    }
    return impl_->Synthesize(text, options);
}

bool Engine::SaveWav(const std::string& path, const AudioBuffer& audio, std::string* error) const {
    try {
        const std::filesystem::path output_path(path);
        if (output_path.has_parent_path()) {
            std::filesystem::create_directories(output_path.parent_path());
        }

        std::ofstream stream(path, std::ios::binary);
        if (!stream) {
            throw std::runtime_error("failed to open output file");
        }

        const std::uint16_t num_channels = 1;
        const std::uint16_t bits_per_sample = 16;
        const std::uint32_t byte_rate = static_cast<std::uint32_t>(audio.sample_rate * num_channels * bits_per_sample / 8);
        const std::uint16_t block_align = static_cast<std::uint16_t>(num_channels * bits_per_sample / 8);
        const std::uint32_t data_size = static_cast<std::uint32_t>(audio.samples.size() * sizeof(std::int16_t));

        stream.write("RIFF", 4);
        WriteLittleEndian32(stream, 36u + data_size);
        stream.write("WAVE", 4);
        stream.write("fmt ", 4);
        WriteLittleEndian32(stream, 16u);
        WriteLittleEndian16(stream, 1u);
        WriteLittleEndian16(stream, num_channels);
        WriteLittleEndian32(stream, static_cast<std::uint32_t>(audio.sample_rate));
        WriteLittleEndian32(stream, byte_rate);
        WriteLittleEndian16(stream, block_align);
        WriteLittleEndian16(stream, bits_per_sample);
        stream.write("data", 4);
        WriteLittleEndian32(stream, data_size);

        for (float sample : audio.samples) {
            const float clamped = std::max(-1.0f, std::min(1.0f, sample));
            const auto pcm = static_cast<std::int16_t>(std::lrint(clamped * 32767.0f));
            WriteLittleEndian16(stream, static_cast<std::uint16_t>(pcm));
        }

        return true;
    } catch (const std::exception& ex) {
        if (error != nullptr) {
            *error = ex.what();
        }
        return false;
    }
}

}  // namespace pocket_tts
