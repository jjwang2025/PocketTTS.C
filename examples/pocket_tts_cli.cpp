#include "../include/pocket_tts_c.hpp"

#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>

namespace {

void PrintUsage() {
    std::cerr << "Usage: pocket_tts_cli --text \"Hello world\" [--text-file input.txt] [--output out.wav] [--voice default] [--voice-path path.safetensors] [--voice-audio prompt.wav] [--manifest runtime_manifest.json] [--config config.json] [--speed 1.0] [--tokens]\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::string text;
    std::string text_file;
    std::string output = "outputs/pocket_tts_cli.wav";
    std::string voice = "default";
    std::string voice_path = "assets/voices/default.safetensors";
    std::string voice_audio_path;
    std::string manifest_path = "assets/config/runtime_manifest.json";
    std::string config_path;
    float speed = 1.0f;
    bool input_is_tokens = false;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--text" && i + 1 < argc) {
            text = argv[++i];
        } else if (arg == "--text-file" && i + 1 < argc) {
            text_file = argv[++i];
        } else if (arg == "--output" && i + 1 < argc) {
            output = argv[++i];
        } else if (arg == "--voice" && i + 1 < argc) {
            voice = argv[++i];
        } else if (arg == "--voice-path" && i + 1 < argc) {
            voice_path = argv[++i];
        } else if (arg == "--voice-audio" && i + 1 < argc) {
            voice_audio_path = argv[++i];
        } else if (arg == "--manifest" && i + 1 < argc) {
            manifest_path = argv[++i];
        } else if (arg == "--config" && i + 1 < argc) {
            config_path = argv[++i];
        } else if (arg == "--speed" && i + 1 < argc) {
            speed = std::stof(argv[++i]);
        } else if (arg == "--tokens") {
            input_is_tokens = true;
        } else {
            PrintUsage();
            return 1;
        }
    }

    if (!text_file.empty()) {
        std::ifstream input(text_file, std::ios::binary);
        if (!input) {
            std::cerr << "failed to read text file: " << text_file << '\n';
            return 1;
        }
        text.assign(std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>());
    }

    if (text.empty()) {
        PrintUsage();
        return 1;
    }

    pocket_tts::SynthesisOptions options;
    options.voice = voice;
    options.voice_path = voice_path;
    options.voice_audio_path = voice_audio_path;
    options.manifest_path = manifest_path;
    options.config_path = config_path;
    options.speed = speed;
    options.sample_rate = 24000;
    options.input_is_tokens = input_is_tokens;

    try {
        pocket_tts::Engine engine;
        const pocket_tts::AudioBuffer audio = engine.Synthesize(text, options);

        std::string error;
        if (!engine.SaveWav(output, audio, &error)) {
            std::cerr << "failed to write wav: " << error << '\n';
            return 1;
        }

        std::cout << "generated " << output << " with " << audio.samples.size() << " samples at "
                  << audio.sample_rate << " Hz\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "synthesis failed: " << ex.what() << '\n';
        return 1;
    }
}
