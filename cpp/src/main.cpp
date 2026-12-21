#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include <unistd.h>

#include <cuda_runtime_api.h>

#include "trt_engine.hpp"

namespace {

using embodied_infer::CudaBuffer;
using embodied_infer::CudaStream;
using embodied_infer::InferenceStats;
using embodied_infer::TensorRTEngine;
using embodied_infer::computeStats;
using embodied_infer::readFloatBinary;
using embodied_infer::writeFloatBinary;

struct Options {
    std::string engine;
    std::string input;
    std::string output;
    std::string mode{"both"};
    int warmup{10};
    int iterations{50};
};

double processMemoryMib() {
    FILE* pipe = popen("nvidia-smi --query-compute-apps=pid,used_gpu_memory --format=csv,noheader,nounits", "r");
    if (pipe == nullptr) return -1.0;
    char line[512];
    const std::string pid = std::to_string(static_cast<long long>(getpid()));
    while (fgets(line, sizeof(line), pipe) != nullptr) {
        const std::string row(line);
        const auto comma = row.find(',');
        if (comma == std::string::npos) continue;
        if (row.substr(0, comma).find(pid) != std::string::npos) {
            const std::string value = row.substr(comma + 1);
            pclose(pipe);
            return std::atof(value.c_str());
        }
    }
    pclose(pipe);
    return -1.0;
}

std::string jsonEscape(std::string value) {
    std::string out;
    for (char c : value) {
        if (c == '\\' || c == '"') out.push_back('\\');
        out.push_back(c);
    }
    return out;
}

void writeStats(std::ofstream& out, const std::string& name, const InferenceStats& stats,
                double loadMs, double firstMs, double memAfterLoad, double memAfter) {
    out << "  \"" << name << "\": {\n"
        << "    \"load_time_s\": " << std::fixed << std::setprecision(6) << loadMs / 1000.0 << ",\n"
        << "    \"first_inference_ms\": " << firstMs << ",\n"
        << "    \"latency\": {\n"
        << "      \"runs\": " << stats.count << ",\n"
        << "      \"mean_ms\": " << stats.meanMs << ",\n"
        << "      \"p50_ms\": " << stats.p50Ms << ",\n"
        << "      \"p95_ms\": " << stats.p95Ms << ",\n"
        << "      \"p99_ms\": " << stats.p99Ms << ",\n"
        << "      \"min_ms\": " << stats.minMs << ",\n"
        << "      \"max_ms\": " << stats.maxMs << ",\n"
        << "      \"throughput_samples_per_s\": " << stats.throughput << "\n"
        << "    },\n"
        << "    \"process_gpu_memory_mib\": {\n"
        << "      \"after_load\": " << memAfterLoad << ",\n"
        << "      \"after_benchmark\": " << memAfter << "\n"
        << "    }\n"
        << "  }";
}

Options parseOptions(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--engine" && i + 1 < argc) options.engine = argv[++i];
        else if (arg == "--input" && i + 1 < argc) options.input = argv[++i];
        else if (arg == "--output" && i + 1 < argc) options.output = argv[++i];
        else if (arg == "--mode" && i + 1 < argc) options.mode = argv[++i];
        else if (arg == "--warmup" && i + 1 < argc) options.warmup = std::atoi(argv[++i]);
        else if (arg == "--iterations" && i + 1 < argc) options.iterations = std::atoi(argv[++i]);
        else if (arg == "--help") {
            std::cout << "usage: trt_infer --engine ENGINE --input INPUT [--output OUTPUT] "
                         "[--mode e2e|device|both] [--warmup 10] [--iterations 50]\n";
            std::exit(0);
        } else {
            throw std::invalid_argument("unknown or incomplete argument: " + arg);
        }
    }
    if (options.engine.empty() || options.input.empty()) {
        throw std::invalid_argument("--engine and --input are required");
    }
    if (options.warmup < 0 || options.iterations <= 0) {
        throw std::invalid_argument("warmup must be >=0 and iterations must be >0");
    }
    if (options.mode != "e2e" && options.mode != "device" && options.mode != "both") {
        throw std::invalid_argument("--mode must be e2e, device, or both");
    }
    return options;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Options options = parseOptions(argc, argv);
        embodied_infer::ConsoleLogger logger;
        TensorRTEngine engine(logger);

        const auto inputReadStart = std::chrono::steady_clock::now();
        const std::size_t expectedInput = static_cast<std::size_t>(1) * 3 * 512 * 512;
        const std::vector<float> hostInput = readFloatBinary(options.input, expectedInput);
        const double inputReadMs = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - inputReadStart).count();

        engine.load(options.engine);
        const double memAfterLoad = processMemoryMib();
        std::vector<float> hostOutput(static_cast<std::size_t>(1) * 64 * 960, 0.0F);

        std::vector<double> e2eLatency;
        std::vector<double> deviceLatency;
        double e2eFirstMs = 0.0;
        double deviceFirstMs = 0.0;

        if (options.mode == "e2e" || options.mode == "both") {
            for (int i = 0; i < options.warmup; ++i) engine.infer(hostInput.data(), hostOutput.data());
            e2eFirstMs = engine.firstInferenceMs();
            engine.beginMeasurement();
            for (int i = 0; i < options.iterations; ++i) {
                const auto start = std::chrono::steady_clock::now();
                engine.infer(hostInput.data(), hostOutput.data());
                e2eLatency.push_back(std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - start).count());
            }
            if (!options.output.empty()) {
                writeFloatBinary(options.output, hostOutput.data(), hostOutput.size());
            }
        }

        if (options.mode == "device" || options.mode == "both") {
            CudaBuffer deviceInput(hostInput.size() * sizeof(float));
            CudaBuffer deviceOutput(hostOutput.size() * sizeof(float));
            CudaStream stream;
            deviceInput.copyFromHost(hostInput.data(), hostInput.size() * sizeof(float), stream.get());
            stream.synchronize();
            engine.resetStats();
            for (int i = 0; i < options.warmup; ++i) {
                engine.inferDevice(deviceInput.data(), deviceOutput.data());
            }
            deviceFirstMs = engine.firstInferenceMs();
            engine.beginMeasurement();
            for (int i = 0; i < options.iterations; ++i) {
                const auto start = std::chrono::steady_clock::now();
                engine.inferDevice(deviceInput.data(), deviceOutput.data());
                deviceLatency.push_back(std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - start).count());
            }
            if (!options.output.empty() && options.mode == "device") {
                deviceOutput.copyToHost(hostOutput.data(), hostOutput.size() * sizeof(float), stream.get());
                stream.synchronize();
                writeFloatBinary(options.output, hostOutput.data(), hostOutput.size());
            }
        }

        const double memAfter = processMemoryMib();
        const InferenceStats e2eStats = computeStats(e2eLatency);
        const InferenceStats deviceStats = computeStats(deviceLatency);

        if (!options.output.empty() && options.mode == "both") {
            std::cout << "output written: " << options.output << "\n";
        }
        std::cout << "engine: " << options.engine << "\n"
                  << "trt_cpp_version_int: " << engine.trtVersion() << "\n"
                  << "input_shape: [1,3,512,512]\n"
                  << "output_shape: [1,64,960]\n"
                  << "engine_load_ms: " << engine.loadTimeMs() << "\n"
                  << "input_read_ms: " << inputReadMs << "\n";
        if (options.mode == "e2e" || options.mode == "both") {
            std::cout << "e2e_mean_ms: " << e2eStats.meanMs << "\n";
        }
        if (options.mode == "device" || options.mode == "both") {
            std::cout << "device_resident_mean_ms: " << deviceStats.meanMs << "\n";
        }

        const std::string summaryPath = options.output.empty()
            ? std::string("cpp_benchmark_summary.json")
            : options.output + ".summary.json";
        std::ofstream summary(summaryPath);
        if (summary) {
            summary << "{\n"
                    << "  \"backend\": \"C++ TensorRT FP32\",\n"
                    << "  \"engine\": \"" << jsonEscape(options.engine) << "\",\n"
                    << "  \"input\": \"" << jsonEscape(options.input) << "\",\n"
                    << "  \"mode\": \"" << jsonEscape(options.mode) << "\",\n"
                    << "  \"warmup_runs\": " << options.warmup << ",\n"
                    << "  \"measured_runs\": " << options.iterations << ",\n"
                    << "  \"trt_version_int\": \"" << engine.trtVersion() << "\",\n"
                    << "  \"input_read_ms\": " << inputReadMs << ",\n"
                    << "  \"engine_load_ms\": " << engine.loadTimeMs() << ",\n"
                    << "  \"memory_source\": \"nvidia-smi compute-apps for this process\",\n";
            writeStats(summary, "e2e_cpu_to_cpu", e2eStats, engine.loadTimeMs(), e2eFirstMs,
                       memAfterLoad, memAfter);
            summary << ",\n";
            writeStats(summary, "device_resident", deviceStats, engine.loadTimeMs(), deviceFirstMs,
                       memAfterLoad, memAfter);
            summary << "\n}\n";
        }

        if (!options.output.empty()) {
            const std::string csvPath = options.output + ".latency.csv";
            std::ofstream csv(csvPath);
            csv << "scope,iteration,wall_ms\n";
            for (std::size_t i = 0; i < e2eLatency.size(); ++i) {
                csv << "e2e_cpu_to_cpu," << i + 1 << "," << e2eLatency[i] << "\n";
            }
            for (std::size_t i = 0; i < deviceLatency.size(); ++i) {
                csv << "device_resident," << i + 1 << "," << deviceLatency[i] << "\n";
            }
        }
        return 0;
    } catch (const std::exception& exc) {
        std::cerr << "ERROR: " << exc.what() << std::endl;
        return 1;
    }
}
