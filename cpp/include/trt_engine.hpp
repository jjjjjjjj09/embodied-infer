#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <NvInfer.h>

#include "cuda_buffer.hpp"

namespace embodied_infer {

class ConsoleLogger : public nvinfer1::ILogger {
public:
    void log(nvinfer1::ILogger::Severity severity, const char* msg) noexcept override;
};

struct TensorInfo {
    std::string name;
    std::vector<std::int64_t> shape;
    std::string dtype;
    nvinfer1::DataType trtDtype{nvinfer1::DataType::kFLOAT};
    std::size_t elementCount{0};
    std::size_t byteSize{0};
};

struct InferenceStats {
    std::size_t count{0};
    double meanMs{0.0};
    double p50Ms{0.0};
    double p95Ms{0.0};
    double p99Ms{0.0};
    double minMs{0.0};
    double maxMs{0.0};
    double throughput{0.0};
};

class TensorRTEngine {
public:
    explicit TensorRTEngine(ConsoleLogger& logger);
    ~TensorRTEngine();

    TensorRTEngine(const TensorRTEngine&) = delete;
    TensorRTEngine& operator=(const TensorRTEngine&) = delete;

    void load(const std::string& enginePath);
    void infer(const float* hostInput, float* hostOutput);
    void inferDevice(const float* deviceInput, float* deviceOutput);
    void inferDevice(void* deviceInput, void* deviceOutput);

    const TensorInfo& inputTensor() const;
    const TensorInfo& outputTensor() const;
    std::vector<TensorInfo> ioTensors() const;
    std::string getStats() const;
    std::vector<double> takeLatencies();
    void resetStats();
    void beginMeasurement();
    double loadTimeMs() const noexcept { return loadTimeMs_; }
    double firstInferenceMs() const noexcept { return firstInferenceMs_; }
    std::string trtVersion() const;
    void close();

private:
    void inspectIo();
    void validateIo();
    void allocateBuffers();
    void setAddresses(void* input, void* output);
    void execute();

    ConsoleLogger& logger_;
    nvinfer1::IRuntime* runtime_{nullptr};
    nvinfer1::ICudaEngine* engine_{nullptr};
    nvinfer1::IExecutionContext* context_{nullptr};

    std::string enginePath_;
    std::vector<TensorInfo> io_;
    TensorInfo input_;
    TensorInfo output_;

    std::unique_ptr<CudaBuffer> inputDevice_;
    std::unique_ptr<CudaBuffer> outputDevice_;
    std::unique_ptr<CudaStream> stream_;

    double loadTimeMs_{0.0};
    double firstInferenceMs_{0.0};
    bool firstInferenceRecorded_{false};
    std::vector<double> latencies_;
};

std::vector<float> readFloatBinary(const std::string& path, std::size_t expectedElements);
void writeFloatBinary(const std::string& path, const float* data, std::size_t elements);
InferenceStats computeStats(const std::vector<double>& values);

}  // namespace embodied_infer
