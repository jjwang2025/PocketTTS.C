#include "../include/pocket_tts_c.hpp"

#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>

int main() {
    pocket_tts::Engine engine;
    std::filesystem::create_directories("outputs");

    pocket_tts::SynthesisOptions options;
    options.voice = "default";
    options.speed = 1.0f;
    options.sample_rate = 24000;
    options.manifest_path = "assets/config/runtime_manifest.json";
    options.voice_path = "assets/voices/default.safetensors";

    const std::string text =
        "Hello from PocketTTS.C. This demo synthesizes speech from the public C plus plus API.";

    pocket_tts::AudioBuffer audio;
    try {
        audio = engine.Synthesize(text, options);
    } catch (const std::exception& ex) {
        std::cerr << "synthesis failed: " << ex.what() << '\n';
        return 1;
    }

    std::string error;
    if (!engine.SaveWav("outputs/demo.wav", audio, &error)) {
        std::cerr << "failed to write wav: " << error << '\n';
        return 1;
    }

    std::cout << "generated outputs/demo.wav with " << audio.samples.size() << " samples at "
              << audio.sample_rate << " Hz\n";
    return 0;
}
