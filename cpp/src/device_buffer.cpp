#include "epb/device_buffer.hpp"

namespace epb {

#if EPB_HAS_ACL

DeviceBuffer::DeviceBuffer(std::size_t size) : size_(size) {
    EPB_ACL_CHECK(aclrtMalloc(&data_, size, ACL_MEM_MALLOC_NORMAL_ONLY));
}

DeviceBuffer::~DeviceBuffer() noexcept {
    reset();
}

DeviceBuffer::DeviceBuffer(DeviceBuffer&& other) noexcept
    : data_(std::exchange(other.data_, nullptr)),
      size_(std::exchange(other.size_, 0)) {}

DeviceBuffer& DeviceBuffer::operator=(DeviceBuffer&& other) noexcept {
    if (this != &other) {
        reset();
        data_ = std::exchange(other.data_, nullptr);
        size_ = std::exchange(other.size_, 0);
    }
    return *this;
}

void DeviceBuffer::reset() noexcept {
    if (data_ != nullptr) {
        // 析构/reset 不抛：finalize 顺序敏感，错误不回传。
        (void)aclrtFree(data_);
        data_ = nullptr;
        size_ = 0;
    }
}

#else  // EPB_HAS_ACL == 0：骨架阶段仅保证可编译、可跑 sanitizer

DeviceBuffer::DeviceBuffer(std::size_t size) : size_(size) {
    throw AclError("DeviceBuffer requires ACL (EPB_HAS_ACL=0)", -1);
}

DeviceBuffer::~DeviceBuffer() noexcept = default;

DeviceBuffer::DeviceBuffer(DeviceBuffer&& other) noexcept
    : data_(std::exchange(other.data_, nullptr)),
      size_(std::exchange(other.size_, 0)) {}

DeviceBuffer& DeviceBuffer::operator=(DeviceBuffer&& other) noexcept {
    if (this != &other) {
        data_ = std::exchange(other.data_, nullptr);
        size_ = std::exchange(other.size_, 0);
    }
    return *this;
}

void DeviceBuffer::reset() noexcept {
    data_ = nullptr;
    size_ = 0;
}

#endif

}  // namespace epb
