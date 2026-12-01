#pragma once
#include "tensor.hpp"
#include "broadcast.hpp"

namespace tensorlite
{
    namespace internal
    {
        //Performs a binary operation by accepting 2 tensors and the operation to perform
        template<typename Op>
        tensorlite::Tensor binary_op(const tensorlite::Tensor &tensor_1, const tensorlite::Tensor &tensor_2, const Op &op)
        {
            /*Binary Ops Logic:
            If both the input tensors are of same shape and both are contiguous, then result.data[i]=tensor1.data[i] op tensor2.data[i] where, op stands for the operation.
            Otherwise, perform the following steps:
                1. Get a hold of the strides of tensor1 and tensor2(stride1 and stride2 respectively) and work on the temporary copies of these strides. If a dim in shape1 is 1, then replace that corresponding dim in stride1 with a 0. Similar action must be taken for stride2.
                2. For every flattened index i in the output tensor "result", calculate the multi-index {i0,i1,i2,...,i(k-1)} for "result".
                3. Calculate the flattened index of tensor1 for the multi-index {i0, i1, i2, ..., i(k-1)} by index1 = i(k-1) * stride1[stride1.size()-1] + i(k-2) * stride1[stride1.size()-2] + i(k-3) * stride1[stride1.size()-3] + .......... + i(k-stride1.size()) * stride1[0]
                4. Calculate the flattened index of tensor2 for the multi-index {i0, i1, i2, ..., i(k-1)} by index2 = i(k-1) * stride2[stride2.size()-1] + i(k-2) * stride2[stride2.size()-2] + i(k-3) * stride2[stride2.size()-3] + .......... + i(k-stride2.size()) * stride2[0]
                5. Calculate result.data[i]=tensor1.data[index1] op tensor2.data[index2] where, op stands for operation.
            */
            std::vector<int32_t> out_shape;
            broadcasted_shape(tensor_1.shape().cbegin(), tensor_1.shape().cend(), tensor_2.shape().cbegin(), tensor_2.shape().cend(), out_shape);
            tensorlite::Tensor res=tensorlite::empty(out_shape);

            if(tensor_1.ndim()==0)
            {
                for(int32_t i=0; i<tensor_2.numel(); i++) (res._storage_->_data_)[i]=op((tensor_1._storage_->_data_)[0], (tensor_2._storage_->_data_)[i]);
                return res;
            }
            else if(tensor_2.ndim()==0)
            {
                for(int32_t i=0; i<tensor_1.numel(); i++) (res._storage_->_data_)[i]=op((tensor_1._storage_->_data_)[i], (tensor_2._storage_->_data_)[0]);
                return res;
            }
            
            if(tensor_1.shape()==tensor_2.shape() && tensor_1.is_contiguous() && tensor_2.is_contiguous())
            {
                for(int32_t i=0; i<res.numel(); i++)
                {
                    (res._storage_->_data_)[i] = op((tensor_1._storage_->_data_)[i], (tensor_2._storage_->_data_)[i]);
                }
            }
            else
            {
                std::vector<int32_t> new_stride_1=tensor_1.stride();
                std::vector<int32_t> new_stride_2=tensor_2.stride();
                std::vector<int32_t> out_idx(out_shape.size(), 0);

                for(int32_t i=0; i<tensor_1.shape().size(); i++)
                {
                    if(tensor_1.shape()[i]==1) new_stride_1[i]=0;
                }
                for(int32_t i=0; i<tensor_2.shape().size(); i++)
                {
                    if(tensor_2.shape()[i]==1) new_stride_2[i]=0;
                }
                for(int32_t i=0; i<res.numel(); i++)
                {
                    int idx_1=0, idx_2=0;
                    for(int32_t j=-1; j>=-tensor_1.shape().size(); j--)
                    {
                        idx_1+=out_idx[out_shape.size()+j] * new_stride_1[new_stride_1.size()+j];
                    }
                    for(int32_t j=-1; j>=-tensor_2.shape().size(); j--)
                    {
                        idx_2+=out_idx[out_shape.size()+j] * new_stride_2[new_stride_2.size()+j];
                    }
                    (res._storage_->_data_)[i] = op((tensor_1._storage_->_data_)[idx_1], (tensor_2._storage_->_data_)[idx_2]);
                    next_index(out_idx, out_shape);
                }
            }
            return res;
        }
    }
}

//addition operator
tensorlite::Tensor operator +(const tensorlite::Tensor &tensor_1, const tensorlite::Tensor & tensor_2)
{
    return tensorlite::internal::binary_op(tensor_1, tensor_2, [](float x, float y){return x + y;});
}

//subtraction operator
tensorlite::Tensor operator -(const tensorlite::Tensor &tensor_1, const tensorlite::Tensor & tensor_2)
{
    return tensorlite::internal::binary_op(tensor_1, tensor_2, [](float x, float y){return x - y;});
}

//multiplication operator
tensorlite::Tensor operator *(const tensorlite::Tensor &tensor_1, const tensorlite::Tensor & tensor_2)
{
    return tensorlite::internal::binary_op(tensor_1, tensor_2, [](float x, float y){return x * y;});
}

//division operator
tensorlite::Tensor operator /(const tensorlite::Tensor &tensor_1, const tensorlite::Tensor & tensor_2)
{
    return tensorlite::internal::binary_op(tensor_1, tensor_2, [](float x, float y){return x / y;});
}
