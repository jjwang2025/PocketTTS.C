#ifndef POCKET_TTS_C_ORT_STUB_HPP
#define POCKET_TTS_C_ORT_STUB_HPP

#include <memory>

constexpr int ORT_LOGGING_LEVEL_WARNING = 2;

enum GraphOptimizationLevel {
    ORT_ENABLE_ALL,
};

namespace Ort {

class Env {
public:
    Env(int, const char*) {}
};

class SessionOptions {
public:
    void SetGraphOptimizationLevel(GraphOptimizationLevel) {}
    void SetIntraOpNumThreads(int) {}
    void SetInterOpNumThreads(int) {}
};

class Session {
public:
    Session(Env&, const wchar_t*, const SessionOptions&) {}
};

}  // namespace Ort

#endif
