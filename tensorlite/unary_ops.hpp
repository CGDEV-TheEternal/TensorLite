#pragma once
#include "tensor.hpp"
#include <numeric>
namespace tensorlite
{
    namespace internal
    {
        //Performs a unary operation on a tensor by accepting a tensor and the operation to perform
        template<typename Op>
        Tensor unary_op(const Tensor &t, const Op &op)
        {
            Tensor res=empty(t.shape());
            for(int32_t i=0; i<res.numel(); i++)
            {
                (res._storage_->_data_)[i]=op((t._storage_->_data_)[i]);
            }
            return res;
        }
    }

    //returns max(0, x) for each element x in tensor
    Tensor relu(const Tensor &t)
    {
        return internal::unary_op(t, [](float x){return std::max(0.0f, x);});
    }

    //returns softmax of a tensor across the given dimension
    Tensor softmax(const Tensor &t, int32_t dim)
    {
        if(t.ndim()==0)
        {
            if(dim==0) return Tensor(1.0);
            else throw std::runtime_error("dim must be 0 for 0D tensor!");
        }
        if(dim<0 || dim>t.ndim()-1) throw std::runtime_error("dim must be in range [0, "+std::to_string(t.ndim()-1)+"]!");
        std::shared_ptr<tensorlite::internal::Storage> storage=std::make_shared<tensorlite::internal::Storage>(t.numel());
        const float *data=t.data();
        const std::vector<int32_t> &original_shape=t.shape();
        const std::vector<int32_t> &original_stride=t.stride();
        std::shared_ptr<std::vector<int32_t>> out_original_stride=std::make_shared<std::vector<int32_t>>(std::move(tensorlite::internal::contiguous_strides(original_shape)));
        std::vector<int32_t> shape, stride, out_stride;
        shape.reserve(original_shape.size()-1);
        stride.reserve(original_stride.size()-1);
        out_stride.reserve(out_original_stride->size()-1);
        for(int32_t i=0; i<t.ndim(); i++)
        {
            if(i!=dim)
            {
                shape.push_back(original_shape[i]);
                stride.push_back(original_stride[i]);
                out_stride.push_back((*out_original_stride)[i]);
            }
        }
        std::vector<int32_t> index(shape.size(), 0);
        int32_t loop_times=std::accumulate(shape.begin(), shape.end(), 1, std::multiplies<int32_t>());
        int32_t dim_times=original_shape[dim];
        int32_t base, jump=original_stride[dim], idx, out_base, out_idx, out_jump=(*out_original_stride)[dim];
        for(int32_t i=0; i<loop_times; i++)
        {
            base=out_base=0;
            for(int32_t j=0; j<stride.size(); j++)
            {
                base+=index[j]*stride[j];
                out_base+=index[j]*out_stride[j];
            }
            idx = base;
            float max_val = -std::numeric_limits<float>::infinity();

            for(int32_t j = 0; j < dim_times; j++)
            {
                max_val = std::max(max_val, data[idx]);
                idx += jump;
            }

            idx = base;
            float sum = 0.0f;

            for(int32_t j = 0; j < dim_times; j++)
            {
                sum += std::exp(data[idx] - max_val);
                idx += jump;
            }
            idx=base;
            out_idx=out_base;
            for(int32_t j=0; j<dim_times; j++)
            {
                (storage->_data_)[out_idx]=std::exp(data[idx]-max_val)/sum;
                idx+=jump;
                out_idx+=out_jump;
            }
            tensorlite::internal::next_index(index, shape);
        }
        return Tensor(storage, t._shape_, out_original_stride);
    }
}

tensorlite::Tensor operator-(const tensorlite::Tensor &t)
{
    return tensorlite::internal::unary_op(t, [](float x){ return x;});
}