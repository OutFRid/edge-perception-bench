#pragma once

#include <cstddef>
#include <utility>

#include "epb/acl_error.hpp"

#if EPB_HAS_ACL
#include <acl/acl.h>
#endif

namespace epb {

// device 侧缓冲的 RAII 封装：move-only、析构 noexcept、构造失败抛 AclError。
//
// 设计要点：
//   1. 只管 device 内存。Host 侧缓冲走 BufferPool（W6），两者不混在同一对象里，
//      避免 R12 踩过的「device / Host 双口径混报导致归因错一个数量级」。
//   2. 析构绝不抛异常。ACL 的 finalize 顺序敏感，析构里的错误只吞掉不回传。
//   3. 显式 move、禁用 copy：device 内存的所有权必须唯一，
//      对应 R11 踩过的「bench_one 自带 finalize，单进程不可连续第二个 OM」。
class DeviceBuffer {
public:
    DeviceBuffer() = default;

    explicit DeviceBuffer(std::size_t size);

    ~DeviceBuffer() noexcept;

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    DeviceBuffer(DeviceBuffer&& other) noexcept;
    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept;

    void* data() noexcept { return data_; }
    const void* data() const noexcept { return data_; }
    std::size_t size() const noexcept { return size_; }
    bool empty() const noexcept { return data_ == nullptr; }

    void reset() noexcept;

private:
    void* data_ = nullptr;
    std::size_t size_ = 0;
};

}  // namespace epb
