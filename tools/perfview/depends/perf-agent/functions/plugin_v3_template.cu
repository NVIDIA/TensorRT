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

class {{class_name}}Plugin : public IPluginV3,
                     public IPluginV3OneCore,
                     public IPluginV3OneBuild,
                     public IPluginV3OneRuntime {
public:
    {{class_name}}Plugin(const {{class_name}}PluginAttributes& attributes) : attributes_(attributes){
{{definition::initialize_plugin_attributes_plugin}}
        field_collection_.nbFields = plugin_attributes_.size();
        field_collection_.fields = plugin_attributes_.data();
    }

    virtual ~{{class_name}}Plugin();

    IPluginCapability* getCapabilityInterface(PluginCapabilityType type) noexcept override{
        if (type == PluginCapabilityType::kBUILD) {
            return static_cast<IPluginV3OneBuild*>(this);
        }
        if (type == PluginCapabilityType::kRUNTIME) {
            return static_cast<IPluginV3OneRuntime*>(this);
        }
        PLUGIN_ASSERT(type == PluginCapabilityType::kCORE, "Invalid plugin capability type");
        return static_cast<IPluginV3OneCore*>(this);
    }

    IPluginV3* clone() noexcept override{return new {{class_name}}Plugin(attributes_);}
    
    int getOutputShapes(DimsExprs const* inputs, int32_t nbInputs,
                        DimsExprs const* shapeInputs, int32_t nbShapeInputs,
                        DimsExprs* outputs, int32_t nbOutputs,
                        IExprBuilder& exprBuilder) noexcept override;

    bool supportsFormatCombination(int32_t pos,
                                    DynamicPluginTensorDesc const* inOut,
                                    int32_t nbInputs,
                                    int32_t nbOutputs) noexcept override;

    int32_t configurePlugin(DynamicPluginTensorDesc const* in, int32_t nbInputs,
                            DynamicPluginTensorDesc const* out,
                            int32_t nbOutputs) noexcept override;
    size_t getWorkspaceSize(DynamicPluginTensorDesc const* inputs,
                            int32_t nbInputs,
                            DynamicPluginTensorDesc const* outputs,
                            int32_t nbOutputs) const noexcept override;
    int32_t enqueue(PluginTensorDesc const* inputDesc,
                    PluginTensorDesc const* outputDesc, void const* const* inputs,
                    void* const* outputs, void* workspace,
                    cudaStream_t stream) noexcept override;

    int32_t onShapeChange(PluginTensorDesc const* in, int32_t nbInputs,
                            PluginTensorDesc const* out,
                            int32_t nbOutputs) noexcept override;

    IPluginV3* attachToContext(IPluginResourceContext* context) noexcept override{
        return this->clone();
    }

    int32_t getOutputDataTypes(DataType* outputTypes, int32_t nbOutputs,
                                DataType const* inputTypes,
                                int32_t nbInputs) const noexcept override;

    char const* getPluginName() const noexcept override{return "{{class_name}}";}
    char const* getPluginVersion() const noexcept override{return "1";}
    int32_t getNbOutputs() const noexcept override;

    PluginFieldCollection const* getFieldsToSerialize() noexcept override{return &field_collection_;}
    char const* getPluginNamespace() const noexcept override{return "";}

private:
    PluginFieldCollection field_collection_;
    std::vector<nvinfer1::PluginField> plugin_attributes_;
    {{class_name}}PluginAttributes attributes_;
{{plugin member variables}}
};

int32_t {{class_name}}Plugin::getNbOutputs() const noexcept{
    return {{value::num_outputs}};
}

int {{class_name}}Plugin::getOutputShapes(DimsExprs const* inputs, int32_t nbInputs,
                    DimsExprs const* shapeInputs, int32_t nbShapeInputs,
                    DimsExprs* outputs, int32_t nbOutputs,
                    IExprBuilder& exprBuilder) noexcept{
{{fn::getOutputShapes}}
}

size_t {{class_name}}Plugin::getWorkspaceSize(DynamicPluginTensorDesc const* inputs,
    int32_t nbInputs,
    DynamicPluginTensorDesc const* outputs,
    int32_t nbOutputs) const noexcept{
{{fn::getWorkspaceSize}}
}

bool {{class_name}}Plugin::supportsFormatCombination(int32_t pos,
                                DynamicPluginTensorDesc const* inOut,
                                int32_t nbInputs,
                                int32_t nbOutputs) noexcept{
{{fn::supportsFormatCombination}}
}

int32_t {{class_name}}Plugin::configurePlugin(DynamicPluginTensorDesc const* in, int32_t nbInputs,
    DynamicPluginTensorDesc const* out,
    int32_t nbOutputs) noexcept{
{{fn::configurePlugin}}
}

int32_t {{class_name}}Plugin::onShapeChange(
    PluginTensorDesc const* in, int32_t nbInputs, PluginTensorDesc const* out, int32_t nbOutputs) noexcept{
{{fn::onShapeChange}}
}

int32_t {{class_name}}Plugin::getOutputDataTypes(DataType* outputTypes, int32_t nbOutputs,
                            DataType const* inputTypes,
                            int32_t nbInputs) const noexcept{
{{fn::getOutputDataTypes}}
}

int32_t {{class_name}}Plugin::enqueue(PluginTensorDesc const* inputDesc,
    PluginTensorDesc const* outputDesc, void const* const* inputs,
    void* const* outputs, void* workspace,
    cudaStream_t stream) noexcept{
{{fn::enqueue}}
}

{{class_name}}Plugin::~{{class_name}}Plugin(){
{{fn::deconstruction}}
}

class {{class_name}}PluginCreator : public IPluginCreatorV3One{
public:
    {{class_name}}PluginCreator(){
{{definition::initialize_plugin_attributes_creator}}
        field_collection_.nbFields = plugin_attributes_.size();
        field_collection_.fields = plugin_attributes_.data();
    }
    char const* getPluginName() const noexcept override{return "{{class_name}}";}
    char const* getPluginVersion() const noexcept override{return "1";}
    PluginFieldCollection const* getFieldNames() noexcept override{return &field_collection_;}
    IPluginV3* createPlugin(char const* name, PluginFieldCollection const* fc, TensorRTPhase phase) noexcept override{
        {{class_name}}PluginAttributes attributes;
{{definition::attribute_validation}}
        return new {{class_name}}Plugin(attributes);
    }
    char const* getPluginNamespace() const noexcept override{return "";}

private: 
    PluginFieldCollection field_collection_;
    std::vector<nvinfer1::PluginField> plugin_attributes_;
};
REGISTER_TENSORRT_PLUGIN({{class_name}}PluginCreator);
