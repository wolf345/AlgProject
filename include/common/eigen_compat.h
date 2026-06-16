/**
 * @file eigen_compat.h
 * @brief Eigen 异常类兼容补丁
 *
 * 部分 Android / 旧编译环境下 Eigen 头文件依赖的异常类型缺失，
 * 在此补充定义后再包含 Eigen 即可。
 */

#ifndef EIGEN_COMPAT_H
#define EIGEN_COMPAT_H

#include <exception>

namespace Eigen {

/** Eigen 运行时断言失败异常 */
struct eigen_assert_exception : public std::exception {
    eigen_assert_exception() {}
    virtual ~eigen_assert_exception() throw() {}
    virtual const char* what() const throw() {
        return "Eigen assertion failed";
    }
};

/** Eigen 编译期静态断言失败异常 */
struct eigen_static_assert_exception : public std::exception {
    eigen_static_assert_exception() {}
    virtual ~eigen_static_assert_exception() throw() {}
    virtual const char* what() const throw() {
        return "Eigen static assertion failed";
    }
};

} // namespace Eigen

#endif // EIGEN_COMPAT_H
