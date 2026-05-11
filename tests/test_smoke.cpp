#include "../include/pocket_tts_c.hpp"

#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>

int main() {
    try {
        pocket_tts::Engine engine;

        pocket_tts::SynthesisOptions options;
        options.manifest_path = "assets/config/runtime_manifest.json";
        options.voice_path = "assets/voices/default.safetensors";
        options.sample_rate = 24000;

        const pocket_tts::AudioBuffer audio = engine.Synthesize(
            "PocketTTS.C automated smoke test for ONNX Runtime synthesis.", options);

        if (audio.sample_rate != 24000) {
            throw std::runtime_error("unexpected sample rate");
        }
        if (audio.samples.empty()) {
            throw std::runtime_error("synthesis returned no samples");
        }

        const std::filesystem::path output_path = "outputs/test-smoke.wav";
        std::string error;
        if (!engine.SaveWav(output_path.string(), audio, &error)) {
            throw std::runtime_error("failed to save wav: " + error);
        }
        if (!std::filesystem::exists(output_path)) {
            throw std::runtime_error("expected output wav was not created");
        }

        pocket_tts::SynthesisOptions voice_audio_options = options;
        voice_audio_options.voice_audio_path = output_path.string();
        const pocket_tts::AudioBuffer audio_from_prompt = engine.Synthesize(
            "PocketTTS.C voice encoder smoke test.", voice_audio_options);
        if (audio_from_prompt.samples.empty()) {
            throw std::runtime_error("voice encoder synthesis returned no samples");
        }

        const std::filesystem::path prompt_output_path = "outputs/test-smoke-voice-audio.wav";
        if (!engine.SaveWav(prompt_output_path.string(), audio_from_prompt, &error)) {
            throw std::runtime_error("failed to save voice-audio wav: " + error);
        }
        if (!std::filesystem::exists(prompt_output_path)) {
            throw std::runtime_error("expected voice-audio wav was not created");
        }

        std::cout << "smoke test produced " << audio.samples.size() << " samples\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "smoke test failed: " << ex.what() << '\n';
        return 1;
    }
}
