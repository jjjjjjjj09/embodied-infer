#include "cuda_buffer.hpp"

#include <sstream>

namespace embodied_infer {

const char* cudaErrorString(cudaError_t error) {
    return cudaGetErrorString(error);
}

void checkCuda(cudaError_t error, const char* context) {
    if (error != cudaSuccess) {
        std::ostringstream message;
        message << context << " failed: " << cudaGetErrorName(error) << " ("
                << cudaGetErrorString(error) << ")";
        throw std::runtime_error(message.str());
    }
}

CudaBuffer::CudaBuffer(std::size_t bytes) : size_(bytes) {
    if (bytes == 0) {
        throw std::invalid_argument("CudaBuffer size must be positive");
    }
    checkCuda(cudaMalloc(&data_, bytes), "cudaMalloc");
}

CudaBuffer::~CudaBuffer() {
    if (data_ != nullptr) {
        cudaFree(data_);
        data_ = nullptr;
    }
}

void CudaBuffer::copyFromHost(const void* host, std::size_t bytes, cudaStream_t stream) {
    if (bytes != size_) {
        throw std::invalid_argument("cudaMemcpyAsync H2D size mismatch");
    }
    checkCuda(cudaMemcpyAsync(data_, host, bytes, cudaMemcpyHostToDevice, stream),
              "cudaMemcpyAsync H2D");
}

void CudaBuffer::copyToHost(void* host, std::size_t bytes, cudaStream_t stream) const {
    if (bytes != size_) {
        throw std::invalid_argument("cudaMemcpyAsync D2H size mismatch");
    }
    checkCuda(cudaMemcpyAsync(host, data_, bytes, cudaMemcpyDeviceToHost, stream),
              "cudaMemcpyAsync D2H");
}

CudaStream::CudaStream() {
    checkCuda(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "cudaStreamCreate");
}

CudaStream::~CudaStream() {
    if (stream_ != nullptr) {
        cudaStreamDestroy(stream_);
        stream_ = nullptr;
    }
}

void CudaStream::synchronize() const {
    checkCuda(cudaStreamSynchronize(stream_), "cudaStreamSynchronize");
}

}  // namespace embodied_infer
