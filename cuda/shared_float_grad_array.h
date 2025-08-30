#ifndef SHARED_FLOAT_GRAD_ARRAY_H
#define SHARED_FLOAT_GRAD_ARRAY_H

#include "float_grad_base.h"

template <typename FloatType>
struct SharedFloatGradArray {
    __shared__ FloatType* data_arr_;
    __shared__ FloatType* grad_arr_;

    __host__ __device__
    SharedFloatGradArray() : data_arr_(nullptr), grad_arr_(nullptr) {}

    __host__ __device__
    SharedFloatGradArray(FloatType* data, FloatType* grad)
        : data_arr_(data), grad_arr_(grad) {}

    __host__ __device__
    SharedFloatGradArray& operator=(const SharedFloatGradArray& other) {
        data_arr_ = other.data_arr_;
        grad_arr_ = other.grad_arr_;
        return *this;
    }

    template <typename OtherType,
              typename = std::enable_if_t<is_float_grad_array<OtherType>::value>>
    __host__ __device__
    SharedFloatGradArray& operator=(const OtherType& other) {
        data_arr_ = other.data_ptr();
        grad_arr_ = other.grad_ptr();
        return *this;
    }

    __host__ __device__
    bool operator==(const SharedFloatGradArray& other) const {
        return data_arr_ == other.data_ptr() 
               && grad_arr_ == other.grad_ptr();
    }

    __host__ __device__
    bool operator!=(const SharedFloatGradArray& other) const {
        return data_arr_ != other.data_ptr() 
               && grad_arr_ != other.grad_ptr();
    }

    __host__ __device__
    FloatGradRef<FloatType> operator*() {
        return FloatGradRef<FloatType>(data_arr_, grad_arr_);
    }

    __host__ __device__
    FloatGradRef<const FloatType> operator*() const {
        return FloatGradRef<const FloatType>(data_arr_, grad_arr_);
    }

    __host__ __device__
    FloatGradRef<FloatType> operator[](int index) {
        return FloatGradRef<FloatType>(data_arr_ + index, grad_arr_ + index);
    }

    __host__ __device__
    FloatGradRef<const FloatType> operator[](int index) const {
        return FloatGradRef<const FloatType>(data_arr_ + index, grad_arr_ + index);
    }

    template <typename CastType>
    __host__ __device__
    SharedFloatGradArray<CastType> cast() const {
        return SharedFloatGradArray<CastType>(
            reinterpret_cast<CastType*>(data_arr_),
            reinterpret_cast<CastType*>(grad_arr_)
        );
    }

    template <typename OffsetType>
    __host__ __device__
    SharedFloatGradArray operator+(OffsetType offset) const {
        return SharedFloatGradArray(data_arr_ + offset, grad_arr_ + offset);
    }


    __host__ __device__
    FloatType* data_ptr() {
        return data_arr_;
    }
    __host__ __device__
    const FloatType* data_ptr() const {
        return data_arr_;
    }
    __host__ __device__
    FloatType* grad_ptr() {
        return grad_arr_;
    }
    __host__ __device__
    const FloatType* grad_ptr() const {
        return grad_arr_;
    }
};

#endif // SHARED_FLOAT_GRAD_ARRAY_H
