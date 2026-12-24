#include <cstdio>

#include "epb/acl_error.hpp"
#include "epb/ring_queue.hpp"

int main() {
    // 1) AclError 必须保留原始错误码（后续要与 rt_error_codes.h 对照定位）
    try {
        throw epb::AclError("aclrtMalloc", 507008);
    } catch (const epb::AclError& e) {
        if (e.code() != 507008) {
            std::fprintf(stderr, "FAIL: AclError code mismatch, got %d\n", e.code());
            return 1;
        }
    }

    // 2) RingQueue 覆盖式语义：容量 2 推 3 个，最旧的 1 应被丢弃
    epb::RingQueue<int> q(2);
    q.push_overwrite(1);
    q.push_overwrite(2);
    q.push_overwrite(3);

    int v = 0;
    if (!q.pop(v) || v != 2) {
        std::fprintf(stderr, "FAIL: expect 2 after overwrite, got %d\n", v);
        return 1;
    }
    if (q.dropped() != 1) {
        std::fprintf(stderr, "FAIL: dropped expect 1, got %zu\n", q.dropped());
        return 1;
    }

    // close 之前队列里还剩 1 个元素（3），必须先被消费完；
    // close 且空之后 pop 才应返回 false。
    if (!q.pop(v) || v != 3) {
        std::fprintf(stderr, "FAIL: expect remaining 3, got %d\n", v);
        return 1;
    }

    q.close();
    if (q.pop(v)) {
        std::fprintf(stderr, "FAIL: closed+empty queue should return false\n");
        return 1;
    }

    std::printf("smoke OK\n");
    return 0;
}
