#pragma once
#include <cstdint>
#include <string>
#include <numeric>
#include "tensor.hpp"
#include "broadcast.hpp"
#include "tensorFactories.hpp"

namespace tensorlite
{
    namespace internal
    {
        //Performs matmul for 2D matrices(both contiguous and non-contiguous)
        void matmul_2D(const float *data_1, const float *data_2, float *out_data, int32_t b_offset, int32_t offset_1, int32_t offset_2, int32_t M, int32_t N, int32_t P, const std::vector<int32_t> &virtual_stride_out, const std::vector<int32_t> &virtual_stride_1, const std::vector<int32_t> &virtual_stride_2)
        {
            const int32_t TILE=160; //change accordingly the TILE size

            const int32_t stride_1_1=virtual_stride_1[virtual_stride_1.size()-2];   //1st stride's first
            const int32_t stride_1_2=virtual_stride_1[virtual_stride_1.size()-1];   //1st stride's second
            const int32_t stride_2_1=virtual_stride_2[virtual_stride_2.size()-2];   //2nd stride's first
            const int32_t stride_2_2=virtual_stride_2[virtual_stride_2.size()-1];   //2nd stride's second
            const int32_t stride_out_1=virtual_stride_out[virtual_stride_out.size()-2];    //Out stride's first
            const int32_t stride_out_2=virtual_stride_out[virtual_stride_out.size()-1];    //Out stride's second
 
            int32_t out_idx, idx_1, idx_2;
            int32_t end_ii, end_jj, end_kk;
            #pragma omp parallel for
            for(int32_t i=0; i<M; i+=TILE)
            {
                end_ii=std::min(i+TILE, M);
                for(int32_t k=0; k<N; k+=TILE)
                {
                    end_kk=std::min(k+TILE, N);
                    for(int32_t j=0; j<P; j+=TILE)
                    {
                        end_jj=std::min(j+TILE, P);
                        for(int32_t ii=i; ii<end_ii; ii++)
                        {
                            for(int32_t kk=k; kk<end_kk; kk++)
                            {
                                idx_1=offset_1 + ii * stride_1_1 + kk * stride_1_2;
                                for(int32_t jj=j; jj<end_jj; jj++)
                                {
                                    out_idx=b_offset + ii * stride_out_1 + jj * stride_out_2;
                                    idx_2=offset_2 + kk * stride_2_1 + jj * stride_2_2;
                                    out_data[out_idx]+=data_1[idx_1] * data_2[idx_2];
                                }
                            }
                        }
                        
                    }
                }
            }
        }


        //Internal function for performing matmul
        tensorlite::Tensor matmul(const tensorlite::Tensor &tensor_1, const tensorlite::Tensor &tensor_2)
        {
            //any one of the tensors is a 0D tensor => matmul() not supported
            if(tensor_1.ndim()==0 || tensor_2.ndim()==0) throw std::runtime_error("matmul() is not supported for 0D tensors!");

            //1D and 1D tensors => Dot product
            if(tensor_1.ndim()==1 && tensor_2.ndim()==1) return tensor_1.dot(tensor_2);

            std::vector<int32_t> out_shape, virtual_stride_out;
            std::vector<int32_t> virtual_stride_1, virtual_stride_2;
            int32_t M, N, P, matrix_dims_out;

            //1D and nD tensors(n>=2)
            if(tensor_1.ndim()==1 && tensor_2.ndim()>1)
            {
                if(tensor_1.shape()[0]!=tensor_2.shape()[tensor_2.ndim()-2]) throw std::runtime_error("Last dim of tensor_1 of shape "+tensorlite::internal::vec_to_str(tensor_1.shape())+" and 2nd last dim of tensor_2 of shape "+tensorlite::internal::vec_to_str(tensor_2.shape())+" must be equal for matmul!");
                out_shape.reserve(tensor_2.shape().size()-1);
                for(int32_t i=0; i<tensor_2.shape().size()-2; i++)
                {
                    out_shape.push_back(tensor_2.shape()[i]);
                }
                out_shape.push_back(tensor_2.shape()[tensor_2.shape().size()-1]);
                matrix_dims_out=1;
                const std::vector<int32_t> & out_stride=tensorlite::internal::contiguous_strides(out_shape);
                virtual_stride_out.reserve(tensor_2.ndim());
                for(int32_t i=0; i<out_stride.size()-1; i++)
                {
                    virtual_stride_out.push_back(out_stride[i]);
                }
                virtual_stride_out.push_back(0);
                virtual_stride_out.push_back(out_stride[out_stride.size()-1]);
                virtual_stride_1={0, tensor_1.stride()[0]};
                virtual_stride_2.reserve(tensor_2.ndim());
                for(int32_t i=0; i<tensor_2.ndim()-2; i++)
                {
                    virtual_stride_2.push_back((tensor_2.shape()[i]==1?0:tensor_2.stride()[i]));
                }
                virtual_stride_2.push_back((tensor_2.stride()[tensor_2.ndim()-2]));
                virtual_stride_2.push_back((tensor_2.stride()[tensor_2.ndim()-1]));
                M=1, N=tensor_1.shape()[0], P=tensor_2.shape()[tensor_2.shape().size()-1];
            }

            //nD and 1D tensors(n>=2)
            else if(tensor_1.ndim()>1 && tensor_2.ndim()==1)
            {
                if(tensor_1.shape()[tensor_1.ndim()-1]!=tensor_2.shape()[0]) throw std::runtime_error("Last dim of tensor_1 of shape "+tensorlite::internal::vec_to_str(tensor_1.shape())+" and 2nd last dim of tensor_2 of shape "+tensorlite::internal::vec_to_str(tensor_2.shape())+" must be equal for matmul!");
                out_shape.reserve(tensor_1.shape().size()-1);
                for(int32_t i=0; i<tensor_1.shape().size()-1; i++)
                {
                    out_shape.push_back(tensor_1.shape()[i]);
                }
                matrix_dims_out=1;
                const std::vector<int32_t> & out_stride=tensorlite::internal::contiguous_strides(out_shape);
                virtual_stride_out.reserve(tensor_1.ndim());
                for(int32_t i=0; i<out_stride.size(); i++)
                {
                    virtual_stride_out.push_back(out_stride[i]);
                }
                virtual_stride_out.push_back(0);
                virtual_stride_1.reserve(tensor_1.ndim());
                for(int32_t i=0; i<tensor_1.ndim()-2; i++)
                {
                    virtual_stride_1.push_back((tensor_1.shape()[i]==1?0:tensor_1.stride()[i]));
                }
                virtual_stride_1.push_back((tensor_1.stride()[tensor_1.ndim()-2]));
                virtual_stride_1.push_back((tensor_1.stride()[tensor_1.ndim()-1]));
                virtual_stride_2={tensor_2.stride()[0],0};
                M=tensor_1.shape()[tensor_1.shape().size()-2], N=tensor_2.shape()[0], P=1;
            }

            //mD and nD tensors(m>=2 and n>=2)
            else
            {
                if(tensor_1.shape()[tensor_1.ndim()-1]!=tensor_2.shape()[tensor_2.ndim()-2]) throw std::runtime_error("Last dim of tensor_1 of shape "+tensorlite::internal::vec_to_str(tensor_1.shape())+" and 2nd last dim of tensor_2 of shape "+tensorlite::internal::vec_to_str(tensor_2.shape())+" must be equal for matmul!");
                out_shape.reserve(std::max(tensor_1.ndim(), tensor_2.ndim()));
                tensorlite::internal::broadcasted_shape(tensor_1.shape().cbegin(), tensor_1.shape().cend()-2, tensor_2.shape().cbegin(), tensor_2.shape().cend()-2, out_shape);
                out_shape.push_back(tensor_1.shape()[tensor_1.shape().size()-2]);
                out_shape.push_back(tensor_2.shape()[tensor_2.shape().size()-1]);
                matrix_dims_out=2;
                virtual_stride_out=tensorlite::internal::contiguous_strides(out_shape);

                virtual_stride_1.reserve(tensor_1.ndim());
                virtual_stride_2.reserve(tensor_2.ndim());
                for(int32_t i=0; i<tensor_1.ndim()-2; i++)
                {
                    virtual_stride_1.push_back((tensor_1.shape()[i]==1?0:tensor_1.stride()[i]));
                }
                virtual_stride_1.push_back(tensor_1.stride()[tensor_1.ndim()-2]);
                virtual_stride_1.push_back(tensor_1.stride()[tensor_1.ndim()-1]);
                for(int32_t i=0; i<tensor_2.ndim()-2; i++)
                {
                    virtual_stride_2.push_back((tensor_2.shape()[i]==1?0:tensor_2.stride()[i]));
                }
                virtual_stride_2.push_back((tensor_2.stride()[tensor_2.ndim()-2]));
                virtual_stride_2.push_back((tensor_2.stride()[tensor_2.ndim()-1]));
                M=tensor_1.shape()[tensor_1.shape().size()-2];
                N=tensor_1.shape()[tensor_1.shape().size()-1];
                P=tensor_2.shape()[tensor_2.shape().size()-1];
            }

            tensorlite::Tensor res=tensorlite::zeros(out_shape);
            int32_t num_batches=std::accumulate(out_shape.begin(), out_shape.end()-matrix_dims_out, 1, std::multiplies<int32_t>());
            std::vector<int32_t> batch_index_out(virtual_stride_out.size()-2, 0);
            int32_t offset_1, offset_2, b_offset; 
            int32_t min_batch_dim_1=std::min(batch_index_out.size(), virtual_stride_1.size()-2);
            int32_t min_batch_dim_2=std::min(batch_index_out.size(), virtual_stride_2.size()-2);

            std::vector<int32_t>batch_shape_out(out_shape.begin(), out_shape.end()-matrix_dims_out);
            int32_t k;
            for(int32_t b=0; b<num_batches; b++)
            {
                offset_1=0, offset_2=0, b_offset=b*M*P;
                k=-1;
                for(int32_t i=-3; i>-3-min_batch_dim_1; i--)
                {
                    offset_1+=virtual_stride_1[virtual_stride_1.size()+i]*batch_index_out[batch_index_out.size()+k];
                    k--;
                }
                k=-1;
                for(int32_t i=-3; i>-3-min_batch_dim_2; i--)
                {
                    offset_2+=virtual_stride_2[virtual_stride_2.size()+i]*batch_index_out[batch_index_out.size()+k];
                    k--;
                }

                matmul_2D(tensor_1._storage_->_data_, tensor_2._storage_->_data_, res._storage_->_data_, b_offset, offset_1, offset_2, M, N, P, virtual_stride_out, virtual_stride_1, virtual_stride_2);
                next_index(batch_index_out, batch_shape_out);
            }
            return res;
        }
    }
}