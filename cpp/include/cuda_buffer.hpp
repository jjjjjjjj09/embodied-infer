#pragma once

#include <cstddef>
#include <stdexcept>
#include <string>

#include <cuda_runtime_api.h>

namespace embodied_infer {

const char* cudaErrorString(cudaError_t error);

void checkCuda(cudaError_t error, const char* context);

class CudaBuffer {
public:
    explicit CudaBuffer(std::size_t bytes);
    ~CudaBuffer();

    CudaBuffer(const CudaBuffer&) = delete;
    CudaBuffer& operator=(const CudaBuffer&) = delete;

    void* data() noexcept { return data_; }
    const void* data() const noexcept { return data_; }
    std::size_t size() const noexcept { return size_; }

    void copyFromHost(const void* host, std::size_t bytes, cudaStream_t stream);
    void copyToHost(void* host, std::size_t bytes, cudaStream_t stream) const;

private:
    void* data_{nullptr};
    std::size_t size_{0};
};

class CudaStream {
public:
    CudaStream();
    ~CudaStream();

    CudaStream(const CudaStream&) = delete;
    CudaStream& operator=(const CudaStream&) = delete;

    cudaStream_t get() const noexcept { return stream_; }
    void synchronize() const;

private:
    cudaStream_t stream_{nullptr};
};

}  // namespace embodied_infer
