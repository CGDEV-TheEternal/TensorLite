#pragma once
#include <vector>
#include <stdexcept>
#include <string>
#include "helper.hpp"

namespace tensorlite
{
    namespace internal
    {
        //does in-place broadcasted shape of two input tensor shapes, takes iterators to the starts and ends of the two shapes and takes in the output_shape vector
        void broadcasted_shape(std::vector<int32_t>::const_iterator start_1, std::vector<int32_t>::const_iterator end_1, std::vector<int32_t>::const_iterator start_2, std::vector<int32_t>::const_iterator end_2, std::vector<int32_t> &out_shape)
        {
            /* Broadcasting Logic:
            Starts checking from the rightmost dimension towards the leftmost dimension for both the input tensors.
            Two dimensions are compatible when:
               1. they are equal, or
               2. one of them is 1. 
            The two input tensors do not need to be of same dimensions.
            Output tensor will have the same no. of dimensions as the input tensor with the greatest no. of dimensions.
            The size of each dimension in the output tensor is the largest size of the corresponding dimension among the input tensors. The missing dimensions are assumed to be 1.*/

            int32_t min_dim, max_dim, diff_dim;
            int32_t shape_1_size=end_1-start_1;
            int32_t shape_2_size=end_2-start_2;
            if(shape_1_size>=shape_2_size)
            {
                max_dim=shape_1_size;
                min_dim=shape_2_size;
                diff_dim=max_dim-min_dim;
                out_shape.reserve(max_dim);
                for(auto it=start_1; it!=start_1+diff_dim; ++it) out_shape.push_back(*it);
            }
            else
            {
                max_dim=shape_2_size;
                min_dim=shape_1_size;
                diff_dim=max_dim-min_dim;
                out_shape.reserve(max_dim);
                for(auto it=start_2; it!=start_2+diff_dim; ++it) out_shape.push_back(*it);
            }
            std::vector<int32_t>::const_iterator idx_1, idx_2;
            for(int32_t i=-min_dim; i<=-1; i++)
            {
                idx_1=i+end_1;
                idx_2=i+end_2;

                if(*idx_1==*idx_2 || *idx_1==1 || *idx_2==1)  out_shape.push_back(std::max(*idx_1, *idx_2));
                else
                {
                    std::string err_msg="The 2 tensor shapes "+tensorlite::internal::vec_to_str(std::vector<int32_t>(start_1, end_1))+" and "+tensorlite::internal::vec_to_str(std::vector<int32_t>(start_2, end_2))+" are not compatible for broadcasting!";
                    throw std::runtime_error(err_msg);
                }
            }
        }
    }
}