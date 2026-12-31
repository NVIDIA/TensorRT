/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/** 

{{plugin description}}

**/

#include <NvInferPlugin.h>
#include <string>
#include <vector>
#include <algorithm>
#include <iostream>
#include <cuda_fp16.h>
#include <unordered_set>
#include <cstdarg>

{{include headers}}

typedef signed char int8_t;
typedef unsigned char uint8_t;
typedef short int16_t;
typedef unsigned short uint16_t;
typedef int int32_t;
typedef unsigned int uint32_t;
typedef float float32_t;
typedef double float64_t;

using namespace nvinfer1;

#define PLUGIN_ASSERT(assertion, message)                       \
  do{                                                  \
    if (!(assertion)) {                                \
      reportAssertion(#assertion, __FILE__, __LINE__, message); \
    }                                                  \
  }while(0);

#define PLUGIN_ASSERT_FMT(assertion, format, ...)                       \
  do{                                                  \
    if (!(assertion)) {                                \
      reportAssertionFmt(#assertion, __FILE__, __LINE__, format, __VA_ARGS__); \
    }                                                  \
  }while(0);

static void reportAssertion(char const* assertion, char const* file, int line, const std::string& message) {
  std::cerr << file << ":" << line << ": assertion " << assertion << " failed: " << message;
  std::abort();
};

static void reportAssertionFmt(char const* assertion, char const* file, int line, const char* format, ...) {
  va_list args;
  va_start(args, format);
  char buffer[1024];
  vsnprintf(buffer, sizeof(buffer), format, args);
  std::cerr << file << ":" << line << ": assertion " << assertion << " failed: " << buffer;
  va_end(args);
  std::abort();
};

struct {{class_name}}PluginAttributes{
{{definition::attribute_declarations}}
};

template<typename scalar_t>
static __device__ float scalar_to_float(scalar_t value) {
    return static_cast<float>(value);
}

template<>
__device__ float scalar_to_float<half>(half value) {
    return __half2float(value);
}

template<typename scalar_t>
static __device__ scalar_t float_to_scalar(float value) {
    return static_cast<scalar_t>(value);
}

template<>
__device__ half float_to_scalar<half>(float value) {
    return __float2half(value);
}

static __device__ __host__ int divup(int a, int b){
    return (a + b - 1) / b;
}

{{global definitions}}

{{enqueue CUDA kernels}}


class {{class_name}}Plugin : public IPluginV2DynamicExt{
public:
    virtual ~{{class_name}}Plugin();
    {{class_name}}Plugin(const {{class_name}}PluginAttributes& attributes) : attributes_(attributes){
{{definition::initialize_plugin_attributes_plugin}}
        field_collection_.nbFields = plugin_attributes_.size();
        field_collection_.fields = plugin_attributes_.data();
    }

    int getNbOutputs() const noexcept override;
    int initialize() noexcept override{return 0;}
    void terminate() noexcept override{}
    size_t getSerializationSize() const noexcept override{return sizeof(attributes_);}
    void serialize(void* buffer) const noexcept override{
        memcpy(buffer, &attributes_, sizeof(attributes_));
    }
    const char* getPluginType() const noexcept override{return "{{class_name}}";}
    const char* getPluginVersion() const noexcept override{return "1";}
    void destroy() noexcept override{}
    void setPluginNamespace(const char* pluginNamespace) noexcept override{
        namespace_ = pluginNamespace;
    }
    const char* getPluginNamespace() const noexcept override{
        return namespace_.c_str();
    }
    DataType getOutputDataType(int32_t index, DataType const *inputTypes, int32_t nbInputs) const noexcept override;
    void attachToContext(cudnnContext *, cublasContext *, IGpuAllocator *) noexcept override {};
    void detachFromContext() noexcept override {};
    IPluginV2DynamicExt* clone() const noexcept override{return new {{class_name}}Plugin(attributes_);}
    DimsExprs getOutputDimensions(int32_t outputIndex, DimsExprs const *inputs, int32_t nbInputs, IExprBuilder &exprBuilder) noexcept override;
    bool supportsFormatCombination(int32_t pos, PluginTensorDesc const *inOut, int32_t nbInputs, int32_t nbOutputs) noexcept override;
    void configurePlugin(DynamicPluginTensorDesc const *in, int32_t nbInputs, DynamicPluginTensorDesc const *out, int32_t nbOutputs) noexcept override;
    size_t getWorkspaceSize(PluginTensorDesc const *inputs, int32_t nbInputs, PluginTensorDesc const *outputs, int32_t nbOutputs) const noexcept override;
    int32_t enqueue(PluginTensorDesc const *inputDesc, PluginTensorDesc const *outputDesc, void const *const *inputs, void *const *outputs, void *workspace, cudaStream_t stream) noexcept override;

private:
    std::string namespace_;
    PluginFieldCollection field_collection_;
    std::vector<nvinfer1::PluginField> plugin_attributes_;
    {{class_name}}PluginAttributes attributes_;
{{plugin member variables}}
};

int32_t {{class_name}}Plugin::getNbOutputs() const noexcept{
    return {{value::num_outputs}};
}

DimsExprs {{class_name}}Plugin::getOutputDimensions(int32_t outputIndex, DimsExprs const *inputs, int32_t nbInputs, IExprBuilder &exprBuilder) noexcept{
{{fn::getOutputDimensions}}
}

size_t {{class_name}}Plugin::getWorkspaceSize(PluginTensorDesc const *inputs, int32_t nbInputs, PluginTensorDesc const *outputs, int32_t nbOutputs) const noexcept{
{{fn::getWorkspaceSize}}
}

bool {{class_name}}Plugin::supportsFormatCombination(int32_t pos, PluginTensorDesc const *inOut, int32_t nbInputs, int32_t nbOutputs) noexcept{
{{fn::supportsFormatCombination}}
}

void {{class_name}}Plugin::configurePlugin(DynamicPluginTensorDesc const *in, int32_t nbInputs, DynamicPluginTensorDesc const *out, int32_t nbOutputs) noexcept{
{{fn::configurePlugin}}
}

DataType {{class_name}}Plugin::getOutputDataType(int32_t index, DataType const *inputTypes, int32_t nbInputs) const noexcept{
{{fn::getOutputDataType}}
}

int32_t {{class_name}}Plugin::enqueue(PluginTensorDesc const *inputDesc, PluginTensorDesc const *outputDesc, void const *const *inputs, void *const *outputs, void *workspace, cudaStream_t stream) noexcept{
{{fn::enqueue}}
}

{{class_name}}Plugin::~{{class_name}}Plugin(){
{{fn::deconstruction}}
}

class {{class_name}}PluginCreator : public IPluginCreator{
public:
    {{class_name}}PluginCreator(){
{{definition::initialize_plugin_attributes_creator}}
        field_collection_.nbFields = plugin_attributes_.size();
        field_collection_.fields = plugin_attributes_.data();
    }

    const char* getPluginName() const noexcept override{return "{{class_name}}";}
    const char* getPluginVersion() const noexcept override{return "1";}
    const PluginFieldCollection* getFieldNames() noexcept override{return &field_collection_;}

    IPluginV2DynamicExt* createPlugin(const char* name, const PluginFieldCollection* fc) noexcept override{
        {{class_name}}PluginAttributes attributes;
{{definition::attribute_validation}}
        return new {{class_name}}Plugin(attributes);
    }

    IPluginV2DynamicExt* deserializePlugin(const char* name, const void* serialData, size_t serialLength) noexcept override{
        {{class_name}}PluginAttributes attributes;
        PLUGIN_ASSERT(serialLength == sizeof(attributes), "Invalid serial length for {{class_name}}Plugin");
        memcpy(&attributes, serialData, serialLength);
        return new {{class_name}}Plugin(attributes);
    }

    void setPluginNamespace(const char* pluginNamespace) noexcept override{
        namespace_ = pluginNamespace;
    }

    const char* getPluginNamespace() const noexcept override{
        return namespace_.c_str();
    }

private: 
    PluginFieldCollection field_collection_{};
    std::vector<nvinfer1::PluginField> plugin_attributes_;
    std::string namespace_;
};
REGISTER_TENSORRT_PLUGIN({{class_name}}PluginCreator);
