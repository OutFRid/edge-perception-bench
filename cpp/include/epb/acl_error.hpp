#pragma once

#include <stdexcept>
#include <string>

namespace epb {

// ACL 返回码的薄包装：保留原始码，便于与 CANN 文档及
// cann-runtime-src/include/external/acl/error_codes/rt_error_codes.h 对照。
class AclError : public std::runtime_error {
public:
    AclError(const char* what_arg, int code)
        : std::runtime_error(build(what_arg, code)), code_(code) {}

    int code() const noexcept { return code_; }

private:
    static std::string build(const char* what_arg, int code) {
        return std::string(what_arg) + " (acl error " + std::to_string(code) + ")";
    }

    int code_;
};

// 统一检查宏：失败抛 AclError，不吞错误码、不静默降级。
// 用法：EPB_ACL_CHECK(aclrtMalloc(&p, size, ACL_MEM_MALLOC_NORMAL_ONLY));
#define EPB_ACL_CHECK(expr)                                     \
    do {                                                        \
        const int epb_acl_ret = (expr);                         \
        if (epb_acl_ret != 0) {                                 \
            throw ::epb::AclError(#expr, epb_acl_ret);          \
        }                                                       \
    } while (0)

}  // namespace epb
