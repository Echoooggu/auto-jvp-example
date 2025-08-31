#ifndef FLOAT_GRAD_DOUBLE_H
#define FLOAT_GRAD_DOUBLE_H

#include "cuda/float_grad_float.h"

#include <type_traits>

template <typename T>
using is_double_type = std::is_same<std::decay_t<decltype(get_data(std::declval<T>()))>, double>;

template <typename T>
using is_scalar_type = std::bool_constant<
    is_float_type<T>::value || is_double_type<T>::value
>;

//////////////////////////////////////////////////////////////////////////////
/// Additional builtin functions
/// Need to be very careful about these functions so that they don't get 
/// picked for scalar types like int, double, etc.
//////////////////////////////////////////////////////////////////////////////

template <typename T>
__host__ __device__
inline std::enable_if_t<is_double_type<T>::value
                        && is_float_grad<T>::value, FloatGrad<double>>
operator+(T x) {
    return FloatGrad<double>(x);
}

template <typename T>
__host__ __device__
inline std::enable_if_t<is_double_type<T>::value
                        && is_float_grad<T>::value, FloatGrad<double>>
operator-(T x) {
    return FloatGrad<double>(-get_data(x), -get_grad(x));
}

template <typename T>
__host__ __device__
inline std::enable_if_t<is_double_type<T>::value
                        && is_float_grad<T>::value, FloatGrad<double>>
fabs(T x) {
    return x >= 0.0 ? FloatGrad<double>(x) : FloatGrad<double>(-x);
}

template <typename T>
__host__ __device__
inline std::enable_if_t<is_scalar_type<T>::value
                        && is_float_grad<T>::value, FloatGrad<double>>
sqrt(T a) {
    double data = sqrt(get_data(a));
    double grad = get_grad(a) / (2.0 * data);
    return FloatGrad<double>(data, grad);
}

template <typename T>
__host__ __device__
inline std::enable_if_t<is_scalar_type<T>::value
                        && is_float_grad<T>::value, FloatGrad<double>>
floor(T x) {
    return FloatGrad<double>(floor(get_data(x)), 0.0);
}

template <typename T>
__host__ __device__
inline std::enable_if_t<is_scalar_type<T>::value
                        && is_float_grad<T>::value, FloatGrad<double>>
ceil(T x) {
    return FloatGrad<double>(ceil(get_data(x)), 0.0);
}

template <typename T>
__host__ __device__
inline std::enable_if_t<is_scalar_type<T>::value
                        && is_float_grad<T>::value, FloatGrad<double>>
round(T x) {
    return FloatGrad<double>(round(get_data(x)), 0.0);
}

template <typename T>
__host__ __device__
inline std::enable_if_t<is_scalar_type<T>::value
                        && is_float_grad<T>::value, FloatGrad<double>>
trunc(T x) {
    return x >= 0.0 ? floor(x) : ceil(x);
}

template <typename T1, typename T2>
inline __host__ __device__
std::enable_if_t<is_scalar_type<T1>::value && is_scalar_type<T2>::value
                 && (is_float_grad<T1>::value || is_float_grad<T2>::value), FloatGrad<double>>
mod(const T1 x, const T2 y) {
    return x - y * trunc(x / y);
}

template <typename T>
__host__ __device__
inline std::enable_if_t<is_scalar_type<T>::value
                        && is_float_grad<T>::value, FloatGrad<double>>
exp(T x) {
    double data = exp(get_data(x));
    double grad = data * get_grad(x);
    return FloatGrad<double>(data, grad);
}

#endif // FLOAT_GRAD_DOUBLE_H
