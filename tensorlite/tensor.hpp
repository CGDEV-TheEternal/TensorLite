#pragma once
#include <iostream>
#include <memory>
#include <cstdint>
#include <string>
#include <algorithm>
#include "storage.hpp"
#include "helper.hpp"

namespace tensorlite
{
    //Forward declarations

    //Tensor class
    class Tensor;
    //creates an empty tensor of the given shape
    Tensor empty(const std::vector<int32_t> &shape);
    //returns a tensor filled with random uniform values
    Tensor rand(const std::vector<int32_t> &shape);
    //returns a tensor filled with random normal values
    Tensor randn(const std::vector<int32_t> &shape);
    //returns softmax of a tensor across the given dimension
    Tensor softmax(const Tensor &t, int32_t dim);
    namespace internal
    {
        //Performs a binary operation by accepting 2 tensors and the operation to perform
        template<typename Op>
        Tensor binary_op(const Tensor &tensor_1, const Tensor &tensor_2, const Op &op);

        //Performs a unary operation on a tensor by accepting a tensor and the operation to perform
        template<typename Op>
        Tensor unary_op(const Tensor &t, const Op &op);

        //Internal function for performing matmul
        Tensor matmul(const tensorlite::Tensor &tensor_1, const tensorlite::Tensor &tensor_2);
    }

    class Tensor
    {
        private:
            std::shared_ptr<tensorlite::internal::Storage> _storage_;
            std::shared_ptr<std::vector<int32_t>> _shape_;
            std::shared_ptr<std::vector<int32_t>> _stride_;

        public:
            //0D tensor
            Tensor(float data)
            {
                _storage_=std::make_shared<tensorlite::internal::Storage>(std::vector<float>({data}));
                _shape_=std::make_shared<std::vector<int32_t>>(std::vector<int32_t>({}));
                _stride_=std::make_shared<std::vector<int32_t>>(std::vector<int32_t>({}));
            }

            //1D tensor, 2D tensor, 3D tensor, 4d tensor, 5D tensor,.......
            Tensor(const std::vector<float> &data, const std::vector<int32_t> &shape)
            {
                if(shape.size()==0) throw std::runtime_error("Use Tensor(float data) for a scalar!");

                int32_t num=1;
                for(int32_t i:shape)
                {
                    if(i<0) throw std::runtime_error("Shape cannot contain negatives!");
                    num=num*i;
                }
                if(num!=data.size()) throw std::runtime_error("Mismatch between no. of elements in data vs no. of elements expected from shape!");
                
                _storage_=std::make_shared<tensorlite::internal::Storage>(data);
                _shape_=std::make_shared<std::vector<int32_t>>(shape);
                _stride_=std::make_shared<std::vector<int32_t>>(std::move(tensorlite::internal::contiguous_strides(*_shape_)));
            }

            //returns a const read-only ptr to how the data is stored in memory
            const float * data() const
            {
                return _storage_->_data_;
            }

            //checks whether a tensor is contiguous
            bool is_contiguous() const
            {
                return *_stride_==tensorlite::internal::contiguous_strides(*_shape_);
            }

            //returns shape of a tensor
            const std::vector<int32_t> &shape() const
            {
                return *_shape_;
            }

            //returns stride of a tensor
            const std::vector<int32_t> &stride() const
            {
                return *_stride_;
            }

            //returns number of elements in tensor
            int32_t numel() const
            {
                return _storage_->_size_;
            }

            //returns number of dimensions of tensor
            int32_t ndim() const
            {
                return (*_shape_).size();
            }

            //returns reference to element at a given index(checked bounds and slow)
            float & at(const std::vector<int32_t> &index) const
            {
                if(index.size()!=(*_shape_).size()) throw std::runtime_error("Index size and shape size doesn't match!");
                int32_t ind=0;
                for(int i=0; i<index.size(); i++)
                {
                    if(index[i]>=(*_shape_)[i]) throw std::runtime_error("Index at dim "+std::to_string(i)+" in index should be less than no. of elements in shape at dim "+std::to_string(i)+"!");
                    else if(index[i]<0) throw std::runtime_error("Index cannot contain negatives!");
                    ind += index[i] * (*_stride_)[i];
                }
                return _storage_->at(ind);
            }

        private:
            //internal function for creating nD tensor when storage, shape, stride passed as parameters[no checks, very fast]
            Tensor(const std::shared_ptr<tensorlite::internal::Storage> &storage,const std::shared_ptr<std::vector<int32_t>> &shape,const std::shared_ptr<std::vector<int32_t>> &stride)
            {
                _storage_=storage;
                _shape_=shape;
                _stride_=stride;
            }

            //returns reference to element at a given index(unchecked bounds and fast for internal use)
            float & unchecked_at(const std::vector<int32_t> &index) const
            {
                int32_t ind=0;
                for(int i=0; i<index.size(); i++) ind += index[i] * (*_stride_)[i];
                return _storage_->at(ind);
            }

        
        public:
            //print out a tensor
            friend std::ostream &operator<<(std::ostream &os, const tensorlite::Tensor &t);

            friend Tensor empty(const std::vector<int32_t> & shape);
            friend Tensor rand(const std::vector<int32_t> &shape);
            friend Tensor randn(const std::vector<int32_t> &shape);
            template<typename Op>
            friend Tensor internal::binary_op(const Tensor &tensor_1, const Tensor &tensor_2, const Op &op);
            template<typename Op>
            friend Tensor internal::unary_op(const Tensor &t, const Op &op);
            friend Tensor internal::matmul(const tensorlite::Tensor &tensor_1, const tensorlite::Tensor &tensor_2);
            friend Tensor softmax(const Tensor &t, int32_t dim);



            //returns a transpose view of a tensor
            Tensor transpose() const
            {
                std::shared_ptr<tensorlite::internal::Storage> storage = _storage_;
                std::shared_ptr<std::vector<int32_t>> shape=std::make_shared<std::vector<int32_t>>((*_shape_).rbegin(), (*_shape_).rend());
                std::shared_ptr<std::vector<int32_t>> stride=std::make_shared<std::vector<int32_t>>((*_stride_).rbegin(),(*_stride_).rend());
                return Tensor(storage, shape, stride);
            }

            //returns a transpose view of a tensor by swapping 2 dimensions
            Tensor transpose(int32_t dim0, int32_t dim1) const
            {
                if(ndim()==0)
                {
                    if(dim0==0 && dim1==0) return *this;
                    else throw std::runtime_error("dim0 and dim1 must be in the range of [0, 0]!");
                }
                if(dim0<0 || dim0>ndim()-1 || dim1<0 || dim1>ndim()-1) throw std::runtime_error("dim0 and dim1 must be in the range of [0, "+std::to_string(ndim()-1)+std::string("]!"));
                std::shared_ptr<tensorlite::internal::Storage> storage = _storage_;
                std::shared_ptr<std::vector<int32_t>> shape=std::make_shared<std::vector<int32_t>>(*_shape_);
                std::swap((*shape)[dim0],(*shape)[dim1]);
                std::shared_ptr<std::vector<int32_t>> stride=std::make_shared<std::vector<int32_t>>(*_stride_);
                std::swap((*stride)[dim0],(*stride)[dim1]);
                return Tensor(storage, shape, stride);
            }

            //returns dot product of two 1D tensors
            Tensor dot(const Tensor &t) const
            {
                if(ndim()!=1 || t.ndim()!=1) throw std::runtime_error("Both tensors must be 1D for dot product!");
                if(shape()!=t.shape()) throw std::runtime_error("Both tensors must contain same no. of elements for dot product!");
                float res=0.0f;
                for(int32_t i=0; i<numel(); i++) res+=(_storage_->_data_)[i] * (t._storage_ ->_data_)[i];
                return Tensor(res);
            }

            //returns matmul of two tensors
            Tensor matmul(const Tensor &t) const
            {
                return internal::matmul(*this, t);
            }

            //fills a tensor in-place with given value , doesn't return anything
            void fill_(float val)
            {
                std::fill(_storage_->_data_, _storage_->_data_ + _storage_->_size_, val);
            }
            
    };
}

namespace tensorlite
{

//print out a tensor
std::ostream & operator<<(std::ostream& os, const tensorlite::Tensor &t)
{
    constexpr int32_t CHUNK_SIZE = 100;

    os<<"Tensor(\n  "<<"data:";

    if(t.ndim()==0)
    {
        os<<(t._storage_)->_data_[0]<<",\n  "<<"shape:{}\n)";
        return os;
    }

    os<<"{";

    if(t.is_contiguous())
    {
        for(int i=0; i<t.numel(); i++)
        {
            os<<(t._storage_)->_data_[i];
            if(i<t.numel()-1) os<<", ";
            if((i+1)%CHUNK_SIZE==0) os.flush();
        }
    }
    else
    {
        std::vector<int> index((t._shape_)->size(), 0);
        for(int i=0; i<t.numel(); i++)
        {
            os<<t.unchecked_at(index);
            tensorlite::internal::next_index(index, *(t._shape_));
            if(i<t.numel()-1) os<<", ";
            if((i+1)%CHUNK_SIZE==0) os.flush();
        }
    }
    os<<"},\n  shape:{";

    for(int i=0; i<(t._shape_)->size(); i++)
    {
        os<<(*(t._shape_))[i];
        if(i<(t._shape_)->size()-1) os<<", ";
    }
    os<<"}\n)";

    return os;
}
}