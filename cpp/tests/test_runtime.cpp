#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "trt_engine.hpp"

namespace {

int failures = 0;

void expect(bool condition, const std::string& name) {
    if (condition) {
        std::cout << "[PASS] " << name << "\n";
    } else {
        std::cerr << "[FAIL] " << name << "\n";
        ++failures;
    }
}

}  // namespace

int main(int argc, char** argv) {
    using namespace embodied_infer;

    expect(computeStats({}).count == 0, "empty stats");
    const InferenceStats stats = computeStats({10.0, 12.0, 14.0, 16.0});
    expect(std::fabs(stats.meanMs - 13.0) < 1e-9, "mean latency");
    expect(std::fabs(stats.p50Ms - 13.0) < 1e-9, "p50 latency");

    bool missingThrew = false;
    try {
        ConsoleLogger logger;
        TensorRTEngine engine(logger);
        engine.load("/nonexistent/engine.engine");
    } catch (const std::exception&) {
        missingThrew = true;
    }
    expect(missingThrew, "missing engine throws");

    bool shortInputThrew = false;
    try {
        readFloatBinary("/nonexistent/input.bin", 3);
    } catch (const std::exception&) {
        shortInputThrew = true;
    }
    expect(shortInputThrew, "missing input throws");

    {
        const std::string invalidPath = "/tmp/embodied_infer_cpp_invalid_input.bin";
        std::ofstream invalid(invalidPath, std::ios::binary);
        invalid.write("bad", 3);
        invalid.close();
        bool lengthThrew = false;
        try {
            readFloatBinary(invalidPath, 1U * 3U * 512U * 512U);
        } catch (const std::exception&) {
            lengthThrew = true;
        }
        expect(lengthThrew, "input length mismatch throws");
    }

    if (argc >= 3) {
        const std::string enginePath = argv[1];
        const std::string inputPath = argv[2];
        try {
            ConsoleLogger logger;
            TensorRTEngine engine(logger);
            engine.load(enginePath);
            expect(engine.inputTensor().shape == std::vector<std::int64_t>({1, 3, 512, 512}),
                   "engine input shape");
            expect(engine.outputTensor().shape == std::vector<std::int64_t>({1, 64, 960}),
                   "engine output shape");
            const auto input = readFloatBinary(inputPath, 1U * 3U * 512U * 512U);
            std::vector<float> output(static_cast<std::size_t>(1) * 64 * 960, 0.0F);
            engine.infer(input.data(), output.data());
            bool finite = true;
            for (float value : output) {
                if (!std::isfinite(value)) finite = false;
            }
            expect(finite, "real GPU inference output finite");
            const std::string outputPath = "/tmp/embodied_infer_cpp_test_output.bin";
            writeFloatBinary(outputPath, output.data(), output.size());
            std::ifstream written(outputPath, std::ios::binary | std::ios::ate);
            expect(written.good() && written.tellg() == static_cast<std::streamoff>(output.size() * sizeof(float)),
                   "output binary generated");
        } catch (const std::exception& exc) {
            std::cerr << "real engine test exception: " << exc.what() << "\n";
            ++failures;
        }
    }

    return failures == 0 ? 0 : 1;
}
