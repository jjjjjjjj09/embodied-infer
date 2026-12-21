#include "trt_engine.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>

namespace embodied_infer {

namespace {

std::string dtypeName(nvinfer1::DataType dtype) {
    switch (dtype) {
        case nvinfer1::DataType::kFLOAT: return "float32";
        case nvinfer1::DataType::kHALF: return "float16";
        case nvinfer1::DataType::kINT32: return "int32";
        case nvinfer1::DataType::kINT64: return "int64";
        default: return "unknown";
    }
}

std::size_t elementCount(const nvinfer1::Dims& dims) {
    if (dims.nbDims < 0) {
        throw std::runtime_error("negative tensor rank");
    }
    std::size_t count = 1;
    for (int i = 0; i < dims.nbDims; ++i) {
        if (dims.d[i] <= 0) {
            throw std::runtime_error("dynamic or invalid tensor dimension in fixed-shape engine");
        }
        count *= static_cast<std::size_t>(dims.d[i]);
    }
    return count;
}

std::vector<std::int64_t> dimsVector(const nvinfer1::Dims& dims) {
    std::vector<std::int64_t> result;
    for (int i = 0; i < dims.nbDims; ++i) {
        result.push_back(dims.d[i]);
    }
    return result;
}

std::string shapeString(const std::vector<std::int64_t>& shape) {
    std::ostringstream out;
    out << "[";
    for (std::size_t i = 0; i < shape.size(); ++i) {
        if (i) out << ",";
        out << shape[i];
    }
    out << "]";
    return out.str();
}

double percentile(std::vector<double> values, double q) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    const double pos = (values.size() - 1) * q / 100.0;
    const std::size_t lo = static_cast<std::size_t>(std::floor(pos));
    const std::size_t hi = static_cast<std::size_t>(std::ceil(pos));
    if (lo == hi) return values[lo];
    return values[lo] + (values[hi] - values[lo]) * (pos - lo);
}

}  // namespace

void ConsoleLogger::log(nvinfer1::ILogger::Severity severity, const char* msg) noexcept {
    if (severity <= nvinfer1::ILogger::Severity::kWARNING) {
        std::cerr << "[TensorRT] " << (msg ? msg : "") << std::endl;
    }
}

TensorRTEngine::TensorRTEngine(ConsoleLogger& logger) : logger_(logger) {}

TensorRTEngine::~TensorRTEngine() { close(); }

void TensorRTEngine::load(const std::string& enginePath) {
    close();
    const auto started = std::chrono::steady_clock::now();
    std::ifstream input(enginePath, std::ios::binary | std::ios::ate);
    if (!input) {
        throw std::runtime_error("engine file not found: " + enginePath);
    }
    const std::streampos end = input.tellg();
    if (end <= 0) {
        throw std::runtime_error("empty engine file: " + enginePath);
    }
    const std::size_t bytes = static_cast<std::size_t>(end);
    input.seekg(0, std::ios::beg);
    std::vector<char> data(bytes);
    input.read(data.data(), static_cast<std::streamsize>(bytes));
    if (!input) {
        throw std::runtime_error("failed to read engine file: " + enginePath);
    }

    runtime_ = nvinfer1::createInferRuntime(logger_);
    if (runtime_ == nullptr) {
        throw std::runtime_error("failed to create TensorRT runtime");
    }
    engine_ = runtime_->deserializeCudaEngine(data.data(), bytes);
    if (engine_ == nullptr) {
        throw std::runtime_error("failed to deserialize TensorRT engine: " + enginePath);
    }
    context_ = engine_->createExecutionContext();
    if (context_ == nullptr) {
        throw std::runtime_error("failed to create TensorRT execution context");
    }

    enginePath_ = enginePath;
    inspectIo();
    validateIo();
    allocateBuffers();
    loadTimeMs_ = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - started).count();
    firstInferenceMs_ = 0.0;
    firstInferenceRecorded_ = false;
}

void TensorRTEngine::inspectIo() {
    io_.clear();
    const int count = engine_->getNbIOTensors();
    if (count <= 0) {
        throw std::runtime_error("engine has no IO tensors");
    }
    for (int i = 0; i < count; ++i) {
        const char* name = engine_->getIOTensorName(i);
        if (name == nullptr) {
            throw std::runtime_error("null IO tensor name");
        }
        const auto dtype = engine_->getTensorDataType(name);
        const auto shape = engine_->getTensorShape(name);
        const std::size_t elements = elementCount(shape);
        TensorInfo info;
        info.name = name;
        info.shape = dimsVector(shape);
        info.dtype = dtypeName(dtype);
        info.trtDtype = dtype;
        info.elementCount = elements;
        info.byteSize = elements * (dtype == nvinfer1::DataType::kFLOAT ? 4U : 0U);
        info.name += "|mode=" + std::string(
            engine_->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT ? "input" : "output");
        io_.push_back(info);
    }
}

void TensorRTEngine::validateIo() {
    int inputs = 0;
    int outputs = 0;
    for (const auto& info : io_) {
        if (info.name.find("|mode=input") != std::string::npos) {
            ++inputs;
            input_ = info;
        } else {
            ++outputs;
            output_ = info;
        }
    }
    if (inputs != 1 || outputs != 1) {
        throw std::runtime_error("expected exactly one input and one output tensor");
    }
    if (input_.trtDtype != nvinfer1::DataType::kFLOAT ||
        output_.trtDtype != nvinfer1::DataType::kFLOAT) {
        throw std::runtime_error("expected FP32 input and output tensors");
    }
    if (input_.shape != std::vector<std::int64_t>({1, 3, 512, 512})) {
        throw std::runtime_error("unexpected input shape: " + shapeString(input_.shape));
    }
    if (output_.shape != std::vector<std::int64_t>({1, 64, 960})) {
        throw std::runtime_error("unexpected output shape: " + shapeString(output_.shape));
    }
}

void TensorRTEngine::allocateBuffers() {
    inputDevice_ = std::make_unique<CudaBuffer>(input_.byteSize);
    outputDevice_ = std::make_unique<CudaBuffer>(output_.byteSize);
    stream_ = std::make_unique<CudaStream>();
}

void TensorRTEngine::setAddresses(void* input, void* output) {
    const std::string inputName = input_.name.substr(0, input_.name.find("|mode="));
    const std::string outputName = output_.name.substr(0, output_.name.find("|mode="));
    if (!context_->setTensorAddress(inputName.c_str(), input)) {
        throw std::runtime_error("setTensorAddress failed for input");
    }
    if (!context_->setTensorAddress(outputName.c_str(), output)) {
        throw std::runtime_error("setTensorAddress failed for output");
    }
}

void TensorRTEngine::execute() {
    const auto started = std::chrono::steady_clock::now();
    if (!context_->enqueueV3(stream_->get())) {
        throw std::runtime_error("enqueueV3 failed");
    }
    stream_->synchronize();
    const double elapsed = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - started).count();
    if (!firstInferenceRecorded_) {
        firstInferenceMs_ = elapsed;
        firstInferenceRecorded_ = true;
    } else {
        latencies_.push_back(elapsed);
    }
}

void TensorRTEngine::infer(const float* hostInput, float* hostOutput) {
    if (context_ == nullptr) {
        throw std::runtime_error("engine not loaded");
    }
    if (hostInput == nullptr || hostOutput == nullptr) {
        throw std::invalid_argument("host input/output pointers must not be null");
    }
    inputDevice_->copyFromHost(hostInput, input_.byteSize, stream_->get());
    setAddresses(inputDevice_->data(), outputDevice_->data());
    execute();
    outputDevice_->copyToHost(hostOutput, output_.byteSize, stream_->get());
    stream_->synchronize();
}

void TensorRTEngine::inferDevice(const float* deviceInput, float* deviceOutput) {
    inferDevice(static_cast<void*>(const_cast<float*>(deviceInput)),
                static_cast<void*>(deviceOutput));
}

void TensorRTEngine::inferDevice(void* deviceInput, void* deviceOutput) {
    if (context_ == nullptr) {
        throw std::runtime_error("engine not loaded");
    }
    if (deviceInput == nullptr || deviceOutput == nullptr) {
        throw std::invalid_argument("device input/output pointers must not be null");
    }
    setAddresses(deviceInput, deviceOutput);
    execute();
}

const TensorInfo& TensorRTEngine::inputTensor() const {
    if (context_ == nullptr) throw std::runtime_error("engine not loaded");
    return input_;
}

const TensorInfo& TensorRTEngine::outputTensor() const {
    if (context_ == nullptr) throw std::runtime_error("engine not loaded");
    return output_;
}

std::vector<TensorInfo> TensorRTEngine::ioTensors() const { return io_; }

std::string TensorRTEngine::getStats() const {
    const InferenceStats stats = computeStats(latencies_);
    std::ostringstream out;
    out << "{\"count\":" << stats.count
        << ",\"mean_ms\":" << stats.meanMs
        << ",\"p50_ms\":" << stats.p50Ms
        << ",\"p95_ms\":" << stats.p95Ms
        << ",\"p99_ms\":" << stats.p99Ms
        << ",\"min_ms\":" << stats.minMs
        << ",\"max_ms\":" << stats.maxMs
        << ",\"throughput_samples_per_s\":" << stats.throughput
        << ",\"first_inference_ms\":" << firstInferenceMs_
        << ",\"load_time_ms\":" << loadTimeMs_ << "}";
    return out.str();
}

std::vector<double> TensorRTEngine::takeLatencies() { return latencies_; }

void TensorRTEngine::resetStats() {
    latencies_.clear();
    firstInferenceMs_ = 0.0;
    firstInferenceRecorded_ = false;
}

void TensorRTEngine::beginMeasurement() {
    latencies_.clear();
    firstInferenceRecorded_ = true;
}

std::string TensorRTEngine::trtVersion() const {
    std::ostringstream out;
    out << ::getInferLibVersion();
    return out.str();
}

void TensorRTEngine::close() {
    if (context_ != nullptr) {
        delete context_;
        context_ = nullptr;
    }
    if (engine_ != nullptr) {
        delete engine_;
        engine_ = nullptr;
    }
    if (runtime_ != nullptr) {
        delete runtime_;
        runtime_ = nullptr;
    }
    inputDevice_.reset();
    outputDevice_.reset();
    stream_.reset();
    io_.clear();
}

std::vector<float> readFloatBinary(const std::string& path, std::size_t expectedElements) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input) {
        throw std::runtime_error("input file not found: " + path);
    }
    const std::streampos end = input.tellg();
    const std::size_t bytes = end > 0 ? static_cast<std::size_t>(end) : 0;
    const std::size_t expectedBytes = expectedElements * sizeof(float);
    if (bytes != expectedBytes) {
        throw std::runtime_error("input file length mismatch: got " + std::to_string(bytes) +
                                 " bytes, expected " + std::to_string(expectedBytes));
    }
    input.seekg(0, std::ios::beg);
    std::vector<float> values(expectedElements);
    input.read(reinterpret_cast<char*>(values.data()), static_cast<std::streamsize>(bytes));
    if (!input) {
        throw std::runtime_error("failed to read input file: " + path);
    }
    return values;
}

void writeFloatBinary(const std::string& path, const float* data, std::size_t elements) {
    std::ofstream output(path, std::ios::binary);
    if (!output || elements == 0) {
        throw std::runtime_error("failed to open output file: " + path);
    }
    output.write(reinterpret_cast<const char*>(data),
                 static_cast<std::streamsize>(elements * sizeof(float)));
    if (!output) {
        throw std::runtime_error("failed to write output file: " + path);
    }
}

InferenceStats computeStats(const std::vector<double>& values) {
    InferenceStats stats;
    stats.count = values.size();
    if (values.empty()) return stats;
    const double sum = std::accumulate(values.begin(), values.end(), 0.0);
    stats.meanMs = sum / values.size();
    stats.p50Ms = percentile(values, 50.0);
    stats.p95Ms = percentile(values, 95.0);
    stats.p99Ms = percentile(values, 99.0);
    stats.minMs = *std::min_element(values.begin(), values.end());
    stats.maxMs = *std::max_element(values.begin(), values.end());
    stats.throughput = 1000.0 / stats.meanMs;
    return stats;
}

}  // namespace embodied_infer
