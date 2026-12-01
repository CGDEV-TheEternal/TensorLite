#pragma once
#include <numeric>
#include <random>
#include <algorithm>
#include "tensor.hpp"

namespace tensorlite
{
    //creates an empty tensor of the given shape
    tensorlite::Tensor empty(const std::vector<int32_t> &shape)
    {
        int32_t num=1;
        if(shape.size()>0)
        {
            for(int32_t i:shape)
            {
                if(i<0) throw std::runtime_error("Shape cannot contain negatives!");
                num=num*i;
            }
        }
        std::shared_ptr<tensorlite::internal::Storage> storage_ = std::make_shared<tensorlite::internal::Storage>(num);
        std::shared_ptr<std::vector<int32_t>> shape_ = std::make_shared<std::vector<int32_t>>(shape);
        std::shared_ptr<std::vector<int32_t>> stride_ = std::make_shared<std::vector<int32_t>>(std::move(tensorlite::internal::contiguous_strides(*shape_)));
        return tensorlite::Tensor(storage_, shape_, stride_);
    }

    //returns a tensor filled up with zeros
    tensorlite::Tensor zeros(const std::vector<int32_t> &shape)
    {
        tensorlite::Tensor res=empty(shape);
        res.fill_(0.0f);
        return res;
    }

    //returns a tensor filled up with ones
    tensorlite::Tensor ones(const std::vector<int32_t> &shape)
    {
        tensorlite::Tensor res=empty(shape);
        res.fill_(1.0f);
        return res;
    }

    //returns a tensor filled with random uniform values
    tensorlite::Tensor rand(const std::vector<int32_t> &shape)
    {
        tensorlite::Tensor res=empty(shape);
        std::random_device rd;
        std::mt19937 gen(rd());
        std::uniform_real_distribution<float> dis(0.0f, 1.0f);
        std::generate((res._storage_)->_data_, (res._storage_)->_data_ + (res._storage_)->_size_, [&](){return dis(gen);});
        return res;
    }

    //returns a tensor filled with random normal values
    tensorlite::Tensor randn(const std::vector<int32_t> &shape)
    {
        tensorlite::Tensor res=empty(shape);
        std::random_device rd;
        std::mt19937 gen(rd());
        std::normal_distribution<float> dis(0.0f, 1.0f);
        std::generate((res._storage_)->_data_, (res._storage_)->_data_ + (res._storage_)->_size_, [&](){return dis(gen);});
        return res;
    }
}
