#pragma once
#include <iostream>
#include <vector>
#include <cstdint>

namespace tensorlite
{
    namespace internal
    {
        class Storage
        {
            public:
                float * _data_=nullptr;
                int32_t _size_;

                //Allocates memory for size elems
                explicit Storage(int32_t size)
                {
                    _data_=static_cast<float *>(::operator new(sizeof(float)*size));
                    _size_=size;
                }

                //Copies a vector into a own container
                explicit Storage(const std::vector<float> & vec)
                {
                    _data_=static_cast<float *>(::operator new(sizeof(float)*vec.size()));
                    std::copy(vec.begin(), vec.end(), _data_);
                    _size_=vec.size();
                }

                //Frees up the memory held
                ~Storage()
                {
                    ::operator delete(_data_);
                }

                //Returns reference to an element at a valid flat index "index"
                float & at(int32_t index)
                {
                    return _data_[index];
                }
        };
    }
}