#ifndef EIGEN_COMPAT_H
#define EIGEN_COMPAT_H

#include <exception>

namespace Eigen {

// 定义缺失的异常类
struct eigen_assert_exception : public std::exception {
    eigen_assert_exception() {}
    virtual ~eigen_assert_exception() throw() {}
    virtual const char* what() const throw() {
        return "Eigen assertion failed";
    }
};

struct eigen_static_assert_exception : public std::exception {
    eigen_static_assert_exception() {}
    virtual ~eigen_static_assert_exception() throw() {}
    virtual const char* what() const throw() {
        return "Eigen static assertion failed";
    }
};

} // namespace Eigen

#endif // EIGEN_COMPAT_H 