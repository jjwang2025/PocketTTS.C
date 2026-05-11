#ifndef POCKET_TTS_C_HPP
#define POCKET_TTS_C_HPP

#include <memory>
#include <string>
#include <vector>

namespace pocket_tts {

struct SynthesisOptions {
    std::string voice = "default";
    float speed = 1.0f;
    int sample_rate = 24000;
    std::string manifest_path = "assets/config/runtime_manifest.json";
    std::string voice_path = "assets/voices/default.safetensors";
    std::string voice_audio_path;
    std::string config_path;
    bool input_is_tokens = false;
};

struct AudioBuffer {
    std::vector<float> samples;
    int sample_rate = 24000;
};

class Engine {
public:
    Engine();
    ~Engine();

    Engine(Engine&& other) noexcept;
    Engine& operator=(Engine&& other) noexcept;

    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    AudioBuffer Synthesize(const std::string& text, const SynthesisOptions& options = {});
    bool SaveWav(const std::string& path, const AudioBuffer& audio, std::string* error = nullptr) const;

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace pocket_tts

#endif
