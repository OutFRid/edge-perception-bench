#pragma once

#include <condition_variable>
#include <cstddef>
#include <mutex>
#include <utility>
#include <vector>

namespace epb {

// 单生产者/单消费者环形队列，容量固定，满时覆盖最旧元素。
//
// 语义对齐 scripts/r14_e2e_stream.py 的「容量 1 覆盖式队列」：
// 供帧端按 30fps 节拍推进，永不阻塞；丢帧由消费端统计，
// 对应 E2E 口径里的丢帧率（1 路 41% → 4 路 89%）。
//
// TODO(W5)：扩展为 MPMC（多路并发），并补 TSan 压测与背压策略对比。
//           当前实现已加锁，MPMC 的正确性改造点在 head_/size_ 的更新语义。
template <typename T>
class RingQueue {
public:
    explicit RingQueue(std::size_t capacity)
        : cap_(capacity == 0 ? 1 : capacity), buf_(cap_) {}

    // 生产者：满则覆盖最旧元素并计数，永不阻塞。
    //
    // 用完美转发而非 `T&&`：后者只接受右值，调用方传左值（如循环变量）会编译失败；
    // 用按值传 `T item` 则会让含大缓冲的 Frame 多一次拷贝。
    // 转发后：左值走拷贝赋值，右值走移动赋值，无额外开销。
    template <typename U>
    void push_overwrite(U&& item) {
        std::lock_guard<std::mutex> lk(mu_);
        if (size_ == cap_) {
            head_ = (head_ + 1) % cap_;
            --size_;
            ++dropped_;
        }
        buf_[(head_ + size_) % cap_] = std::forward<U>(item);
        ++size_;
        cv_.notify_one();
    }

    // 消费者：阻塞直到有元素或队列被 close；close 且空时返回 false。
    bool pop(T& out) {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [this] { return size_ > 0 || closed_; });
        if (size_ == 0) {
            return false;
        }
        out = std::move(buf_[head_]);
        head_ = (head_ + 1) % cap_;
        --size_;
        return true;
    }

    void close() {
        std::lock_guard<std::mutex> lk(mu_);
        closed_ = true;
        cv_.notify_all();
    }

    std::size_t dropped() const {
        std::lock_guard<std::mutex> lk(mu_);
        return dropped_;
    }

    std::size_t size() const {
        std::lock_guard<std::mutex> lk(mu_);
        return size_;
    }

private:
    const std::size_t cap_;
    std::vector<T> buf_;
    std::size_t head_ = 0;
    std::size_t size_ = 0;
    std::size_t dropped_ = 0;
    bool closed_ = false;
    mutable std::mutex mu_;
    std::condition_variable cv_;
};

}  // namespace epb
