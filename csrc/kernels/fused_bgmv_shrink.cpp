/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "kernel_operator.h"
#include "types.h"

// Vector-core path for the latency-sensitive packed Q/K/V case. X is loaded
// once per token and reused across as many as three LoRA A slices.
template <typename scalar_t>
class FusedBGMVShrink3 {
public:
    using X_T = scalar_t;
    using W_T = scalar_t;
    using Y_T = float;

    static constexpr uint64_t TILE_LENGTH = 11776;

    __aicore__ inline FusedBGMVShrink3(AscendC::TPipe* pipe) : pipe_(pipe) {}

    __aicore__ inline void Init(__gm__ void* x, __gm__ void* weight0, __gm__ void* weight1,
                                __gm__ void* weight2, __gm__ void* indices, uint32_t indicesSize,
                                __gm__ void* y, uint32_t batchSize, uint32_t numTokensPerCore,
                                uint32_t inputHiddenDim, uint32_t maxLoRARank,
                                uint32_t numSlices, float scale)
    {
        batchSize_ = batchSize;
        numTokensPerCore_ = numTokensPerCore;
        inputHiddenDim_ = inputHiddenDim;
        maxLoRARank_ = maxLoRARank;
        numSlices_ = numSlices;
        scale_ = scale;
        singleLoRAWeightLen_ = inputHiddenDim_ * maxLoRARank_;

        xGm_.SetGlobalBuffer((__gm__ X_T*)x);
        w0Gm_.SetGlobalBuffer((__gm__ W_T*)weight0);
        w1Gm_.SetGlobalBuffer((__gm__ W_T*)weight1);
        w2Gm_.SetGlobalBuffer((__gm__ W_T*)weight2);
        indicesGm_.SetGlobalBuffer((__gm__ int64_t*)indices, indicesSize);
        yOutGm_.SetGlobalBuffer((__gm__ Y_T*)y);

        pipe_->InitBuffer(inQueueX_, 1, TILE_LENGTH * sizeof(X_T));
        pipe_->InitBuffer(inQueueW_, 1, TILE_LENGTH * sizeof(W_T));
        pipe_->InitBuffer(tmpBufferX_, TILE_LENGTH * sizeof(float));
        pipe_->InitBuffer(tmpBufferW_, TILE_LENGTH * sizeof(float));
        pipe_->InitBuffer(outQueueY_, 1, maxLoRARank_ * sizeof(Y_T));
        pipe_->InitBuffer(outBufferY_, maxLoRARank_ * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        int64_t startIdx = AscendC::GetBlockIdx() * numTokensPerCore_;
        int64_t endIdx = startIdx + numTokensPerCore_;
        if (endIdx > batchSize_) {
            endIdx = batchSize_;
        }
        for (int64_t idx = startIdx; idx < endIdx; ++idx) {
            reqLoRAIndex_ = indicesGm_.GetValue(idx);
            if (reqLoRAIndex_ < 0) {
                continue;
            }
            reqLoRAWeightOffset_ = reqLoRAIndex_ * singleLoRAWeightLen_;
            CopyInX(idx);
            for (currentSlice_ = 0; currentSlice_ < numSlices_; ++currentSlice_) {
                ComputeSlice();
                ScaleOutput();
                CopyOut(idx);
            }
        }
    }

private:
    __aicore__ inline void CopyInX(int64_t idx)
    {
        AscendC::LocalTensor<X_T> xLocal = inQueueX_.AllocTensor<X_T>();
        DataCopy(xLocal, xGm_[inputHiddenDim_ * idx], inputHiddenDim_);
        inQueueX_.EnQue(xLocal);
        xLocal = inQueueX_.DeQue<X_T>();
        AscendC::LocalTensor<float> xTmp = tmpBufferX_.Get<float>();
        Cast(xTmp, xLocal, AscendC::RoundMode::CAST_NONE, inputHiddenDim_);
        AscendC::PipeBarrier<PIPE_V>();
        inQueueX_.FreeTensor(xLocal);
    }

    __aicore__ inline void CopyInW(int32_t rowIdx)
    {
        uint64_t offset = reqLoRAWeightOffset_ + rowIdx * inputHiddenDim_;
        AscendC::LocalTensor<W_T> wLocal = inQueueW_.AllocTensor<W_T>();
        if (currentSlice_ == 0) {
            DataCopy(wLocal, w0Gm_[offset], inputHiddenDim_);
        } else if (currentSlice_ == 1) {
            DataCopy(wLocal, w1Gm_[offset], inputHiddenDim_);
        } else {
            DataCopy(wLocal, w2Gm_[offset], inputHiddenDim_);
        }
        inQueueW_.EnQue(wLocal);
    }

    __aicore__ inline void ComputeSlice()
    {
        AscendC::LocalTensor<float> yLocal = outBufferY_.Get<float>();
        AscendC::LocalTensor<float> xTmp = tmpBufferX_.Get<float>();
        AscendC::LocalTensor<float> wTmp = tmpBufferW_.Get<float>();
        for (int32_t row = 0; row < maxLoRARank_; ++row) {
            CopyInW(row);
            AscendC::LocalTensor<W_T> wLocal = inQueueW_.DeQue<W_T>();
            Cast(wTmp, wLocal, AscendC::RoundMode::CAST_NONE, inputHiddenDim_);
            AscendC::PipeBarrier<PIPE_V>();
            inQueueW_.FreeTensor(wLocal);
            Mul(wTmp, xTmp, wTmp, inputHiddenDim_);
            AscendC::PipeBarrier<PIPE_V>();
            ReduceSum<float>(wTmp, wTmp, wTmp, inputHiddenDim_);
            AscendC::PipeBarrier<PIPE_V>();
            yLocal.SetValue(row, wTmp.GetValue(0));
        }
    }

    __aicore__ inline void ScaleOutput()
    {
        AscendC::LocalTensor<float> yLocal = outBufferY_.Get<float>();
        AscendC::LocalTensor<Y_T> yOutLocal = outQueueY_.AllocTensor<Y_T>();
        Muls(yOutLocal, yLocal, scale_, maxLoRARank_);
        AscendC::PipeBarrier<PIPE_V>();
        outQueueY_.EnQue(yOutLocal);
    }

    __aicore__ inline void CopyOut(int64_t idx)
    {
        AscendC::LocalTensor<Y_T> yOutLocal = outQueueY_.DeQue<Y_T>();
        uint64_t offset = (currentSlice_ * batchSize_ + idx) * maxLoRARank_;
        DataCopy(yOutGm_[offset], yOutLocal, maxLoRARank_);
        outQueueY_.FreeTensor(yOutLocal);
    }

    AscendC::TPipe* pipe_;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inQueueX_, inQueueW_;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outQueueY_;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> tmpBufferX_, tmpBufferW_, outBufferY_;
    AscendC::GlobalTensor<X_T> xGm_;
    AscendC::GlobalTensor<W_T> w0Gm_, w1Gm_, w2Gm_;
    AscendC::GlobalTensor<int64_t> indicesGm_;
    AscendC::GlobalTensor<Y_T> yOutGm_;
    uint32_t batchSize_, numTokensPerCore_, inputHiddenDim_, maxLoRARank_, numSlices_;
    uint32_t singleLoRAWeightLen_, currentSlice_;
    int64_t reqLoRAIndex_;
    uint64_t reqLoRAWeightOffset_;
    float scale_;
};

#define FUSED_BGMV_SHRINK_TYPE_DECLARE(TYPE)                                                        \
    extern "C" __global__ __aicore__ void fused_bgmv_shrink3_##TYPE(                               \
        __gm__ void* x, __gm__ void* weight0, __gm__ void* weight1, __gm__ void* weight2,           \
        __gm__ void* indices, uint32_t indicesSize, __gm__ void* y, uint32_t batchSize,             \
        uint32_t numTokensPerCore, uint32_t inputHiddenDim, uint32_t maxLoRARank,                   \
        uint32_t numSlices, float scale)                                                             \
    {                                                                                                \
        AscendC::TPipe pipe;                                                                         \
        FusedBGMVShrink3<TYPE> op(&pipe);                                                            \
        op.Init(x, weight0, weight1, weight2, indices, indicesSize, y, batchSize,                    \
                numTokensPerCore, inputHiddenDim, maxLoRARank, numSlices, scale);                    \
        op.Process();                                                                                \
    }

FUSED_BGMV_SHRINK_TYPE_DECLARE(half)
#if !defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220)
FUSED_BGMV_SHRINK_TYPE_DECLARE(bfloat16_t)
#endif

namespace vllm_ascend {
extern void fused_bgmv_shrink3_impl(AscendType type, void* stream, void* x, void* weight0,
                                    void* weight1, void* weight2, void* indices,
                                    uint32_t indicesSize, void* y, uint32_t batchSize,
                                    uint32_t numTokensPerCore, uint32_t inputHiddenDim,
                                    uint32_t maxLoRARank, uint32_t numSlices, float scale)
{
    uint32_t blockDim = (batchSize + numTokensPerCore - 1) / numTokensPerCore;
    if (type == AscendType::FP16) {
        fused_bgmv_shrink3_half<<<blockDim, nullptr, stream>>>(
            x, weight0, weight1, weight2, indices, indicesSize, y, batchSize,
            numTokensPerCore, inputHiddenDim, maxLoRARank, numSlices, scale);
    } else if (type == AscendType::BF16) {
#if !defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220)
        fused_bgmv_shrink3_bfloat16_t<<<blockDim, nullptr, stream>>>(
            x, weight0, weight1, weight2, indices, indicesSize, y, batchSize,
            numTokensPerCore, inputHiddenDim, maxLoRARank, numSlices, scale);
#endif
    }
}
}  // namespace vllm_ascend
