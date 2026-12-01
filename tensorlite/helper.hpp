#pragma once
#include <vector>
#include <string>
namespace tensorlite
{
    namespace internal
    {
        /*an odometer-takes the current state and shape and modifies it to the next state
        on completion of full cycle goes back to initial state*/
        void next_index(std::vector<int32_t> &curr_index, const std::vector<int32_t> &shape)
        {
            for(int32_t i=static_cast<int32_t>(curr_index.size())-1; i>=0; i--)
            {
                curr_index[i]+=1;
                if(curr_index[i]<shape[i]) break;

                curr_index[i]=0;
            }
        }

        /*converts a vector into a string - takes a vector as an argument and returns the string representation of it.*/
        template<typename T>
        std::string vec_to_str(const std::vector<T> &vec)
        {
            std::string res="{";
            for(int32_t i=0; i<vec.size(); i++)
            {
                res+=std::to_string(vec[i]);
                if(i!=vec.size()-1) res+=", ";
            }
            res+="}";
            return res;
        }

        //computes the contiguous stride from the shape
        std::vector<int32_t> contiguous_strides(const std::vector<int32_t> &shape)
        {
            int32_t stride=1;
            std::vector<int32_t> strides(shape.size());
            for(int32_t i=static_cast<int32_t>(strides.size())-1; i>=0; i--)
            {
                strides[i]=stride;
                stride=stride*shape[i];
            }
            return strides;
        }
    }
}