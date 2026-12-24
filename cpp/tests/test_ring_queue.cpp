#include <atomic>
#include <cstdio>
#include <thread>

#include "epb/ring_queue.hpp"

// SPSC 并发压测：配合 -DEPB_SANITIZE=thread 验证无数据竞争。
// 不变量：consumed + dropped == kFrames（每帧要么被消费，要么被覆盖丢弃）。
int main() {
    constexpr std::size_t kFrames = 100000;
    constexpr std::size_t kCap = 4;

    epb::RingQueue<int> q(kCap);
    std::atomic<std::size_t> consumed{0};

    std::thread producer([&] {
        for (int i = 0; i < static_cast<int>(kFrames); ++i) {
            q.push_overwrite(i);
        }
        q.close();
    });

    std::thread consumer([&] {
        int v = 0;
        while (q.pop(v)) {
            ++consumed;
        }
    });

    producer.join();
    consumer.join();

    const std::size_t got = consumed.load();
    const std::size_t lost = q.dropped();
    if (got + lost != kFrames) {
        std::fprintf(stderr, "FAIL: consumed %zu + dropped %zu != %zu\n",
                     got, lost, kFrames);
        return 1;
    }

    std::printf("ring_queue OK (consumed=%zu dropped=%zu capacity=%zu)\n",
                got, lost, kCap);
    return 0;
}
