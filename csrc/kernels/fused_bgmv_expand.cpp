/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "kernel_operator.h"
#include "types.h"

// Vector-core packed-slice expansion for rank 32. One launch processes Q/K/V
// and keeps Base rows untouched (add mode) or writes zero (overwrite mode).
template <typename scalar_t>
class FusedBGMVExpand3 {
public:
    using X_T = float;
    using W_T = scalar_t;
    using Y_T = scalar_t;

    static constexpr int32_t RANK = 32;
    static constexpr int32_t BUFFER_NUM = 2;
    static constexpr int32_t NUM_ELEMENTS_PER_REPEAT = 64;
    static constexpr int32_t MASK_COUNT = 64;
    static constexpr int32_t NUM_BLOCKS_PER_REPEAT = 8;
    static constexpr int32_t W_IN_TILE_NUM_ELEMENTS = 8192;
    static constexpr int32_t Y_OUT_TILE_NUM_ELEMENTS = 4096;
    static constexpr int32_t BLOCK_REDUCE_NUM_REPEATS = 128;
    static constexpr int32_t PAIR_REDUCE_NUM_REPEATS_16 = 16;
    static constexpr int32_t PAIR_REDUCE_NUM_REPEATS_32 = 8;

    __aicore__ inline FusedBGMVExpand3(AscendC::TPipe* pipe) : pipe_(pipe) {}

    __aicore__ inline void Init(__gm__ void* x, __gm__ void* weight0, __gm__ void* weight1,
                                __gm__ void* weight2, __gm__ void* indices, uint32_t indicesSize,
                                __gm__ void* y, uint32_t batchSize, uint32_t numTokensPerCore,
                                uint32_t outputDim0, uint32_t outputDim1, uint32_t outputDim2,
                                uint32_t numSlices, uint32_t offsetStart, uint32_t outputFullDim,
                                bool addInputs)
    {
        batchSize_ = batchSize;
        numTokensPerCore_ = numTokensPerCore;
        outputDim0_ = outputDim0;
        outputDim1_ = outputDim1;
        outputDim2_ = outputDim2;
        numSlices_ = numSlices;
        offsetStart_ = offsetStart;
        outputFullDim_ = outputFullDim;
        addInputs_ = addInputs;

        xGm_.SetGlobalBuffer((__gm__ X_T*)x);
        w0Gm_.SetGlobalBuffer((__gm__ W_T*)weight0);
        w1Gm_.SetGlobalBuffer((__gm__ W_T*)weight1);
        w2Gm_.SetGlobalBuffer((__gm__ W_T*)weight2);
        yGm_.SetGlobalBuffer((__gm__ Y_T*)y);
        indicesGm_.SetGlobalBuffer((__gm__ int64_t*)indices, indicesSize);

        pipe_->InitBuffer(inQueueX_, 1, NUM_ELEMENTS_PER_REPEAT * sizeof(X_T));
        pipe_->InitBuffer(inQueueW_, BUFFER_NUM, W_IN_TILE_NUM_ELEMENTS * sizeof(W_T));
        pipe_->InitBuffer(inQueueY_, BUFFER_NUM, Y_OUT_TILE_NUM_ELEMENTS * sizeof(Y_T));
        pipe_->InitBuffer(outQueueY_, BUFFER_NUM, Y_OUT_TILE_NUM_ELEMENTS * sizeof(Y_T));
        pipe_->InitBuffer(dupBufferX_, NUM_ELEMENTS_PER_REPEAT * sizeof(float));
        pipe_->InitBuffer(tmpBufferW_, W_IN_TILE_NUM_ELEMENTS * sizeof(float));
        pipe_->InitBuffer(inBufferY_, Y_OUT_TILE_NUM_ELEMENTS * sizeof(float));
        pipe_->InitBuffer(tmpBufferY_, Y_OUT_TILE_NUM_ELEMENTS * sizeof(float));

        numOutputElementsPerInputTile_ = BLOCK_REDUCE_NUM_REPEATS *
                                         (NUM_ELEMENTS_PER_REPEAT / RANK);
        numStreamInPerOutputTile_ = Y_OUT_TILE_NUM_ELEMENTS /
                                    numOutputElementsPerInputTile_;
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
                if (!addInputs_) {
                    ZeroBaseSlices(idx);
                }
                continue;
            }
            for (currentSlice_ = 0; currentSlice_ < numSlices_; ++currentSlice_) {
                SetSlice(idx);
                CopyInX(idx);
                int32_t numStreamOut = outputHiddenDim_ / Y_OUT_TILE_NUM_ELEMENTS;
                for (int32_t i = 0; i < numStreamOut; ++i) {
                    CopyInY(i);
                    for (int32_t j = 0; j < numStreamInPerOutputTile_; ++j) {
                        CopyInW(i * numStreamInPerOutputTile_ + j);
                        Compute(j * numOutputElementsPerInputTile_);
                    }
                    FinalizeOutput();
                    CopyOut(i);
                }
                ComputeLastIteration();
            }
        }
    }

private:
    __aicore__ inline uint32_t SliceDim(uint32_t slice) const
    {
        return slice == 0 ? outputDim0_ : (slice == 1 ? outputDim1_ : outputDim2_);
    }

    __aicore__ inline uint32_t SliceOffset(uint32_t slice) const
    {
        if (slice == 0) {
            return offsetStart_;
        }
        if (slice == 1) {
            return offsetStart_ + outputDim0_;
        }
        return offsetStart_ + outputDim0_ + outputDim1_;
    }

    __aicore__ inline void SetSlice(int64_t idx)
    {
        outputHiddenDim_ = SliceDim(currentSlice_);
        sliceOffset_ = SliceOffset(currentSlice_);
        reqLoRAWeightOffset_ = reqLoRAIndex_ * RANK * outputHiddenDim_;
        yOffset_ = outputFullDim_ * idx + sliceOffset_;
    }

    __aicore__ inline void ZeroBaseSlices(int64_t idx)
    {
        for (currentSlice_ = 0; currentSlice_ < numSlices_; ++currentSlice_) {
            outputHiddenDim_ = SliceDim(currentSlice_);
            sliceOffset_ = SliceOffset(currentSlice_);
            yOffset_ = outputFullDim_ * idx + sliceOffset_;
            int32_t fullTiles = outputHiddenDim_ / Y_OUT_TILE_NUM_ELEMENTS;
            for (int32_t tile = 0; tile < fullTiles; ++tile) {
                AscendC::LocalTensor<Y_T> yOut = outQueueY_.AllocTensor<Y_T>();
                Duplicate(yOut, static_cast<Y_T>(0), Y_OUT_TILE_NUM_ELEMENTS);
                outQueueY_.EnQue(yOut);
                CopyOut(tile);
            }
            int32_t remaining = outputHiddenDim_ % Y_OUT_TILE_NUM_ELEMENTS;
            if (remaining) {
                AscendC::LocalTensor<Y_T> yOut = outQueueY_.AllocTensor<Y_T>();
                Duplicate(yOut, static_cast<Y_T>(0), remaining);
                outQueueY_.EnQue(yOut);
                CopyOut(fullTiles, remaining);
            }
        }
    }

    __aicore__ inline void CopyInX(int64_t idx)
    {
        AscendC::LocalTensor<X_T> xLocal = inQueueX_.AllocTensor<X_T>();
        uint64_t offset = (currentSlice_ * batchSize_ + idx) * RANK;
        DataCopy(xLocal, xGm_[offset], RANK);
        inQueueX_.EnQue(xLocal);
        xLocal = inQueueX_.DeQue<X_T>();
        AscendC::LocalTensor<float> xDup = dupBufferX_.Get<float>();
        for (int32_t i = 0; i < NUM_ELEMENTS_PER_REPEAT; i += RANK) {
            for (int32_t j = 0; j < RANK; ++j) {
                xDup.SetValue(i + j, xLocal.GetValue(j));
            }
        }
        inQueueX_.FreeTensor(xLocal);
    }

    __aicore__ inline void CopyInY(int32_t progress,
                                    int32_t numElements = Y_OUT_TILE_NUM_ELEMENTS)
    {
        AscendC::LocalTensor<Y_T> yLocal = inQueueY_.AllocTensor<Y_T>();
        DataCopy(yLocal, yGm_[yOffset_ + progress * Y_OUT_TILE_NUM_ELEMENTS],
                 numElements);
        inQueueY_.EnQue(yLocal);
    }

    __aicore__ inline void CopyInW(int32_t progress,
                                    int32_t numElements = W_IN_TILE_NUM_ELEMENTS)
    {
        AscendC::LocalTensor<W_T> wLocal = inQueueW_.AllocTensor<W_T>();
        uint64_t offset = reqLoRAWeightOffset_ + progress * W_IN_TILE_NUM_ELEMENTS;
        if (currentSlice_ == 0) {
            DataCopy(wLocal, w0Gm_[offset], numElements);
        } else if (currentSlice_ == 1) {
            DataCopy(wLocal, w1Gm_[offset], numElements);
        } else {
            DataCopy(wLocal, w2Gm_[offset], numElements);
        }
        inQueueW_.EnQue(wLocal);
    }

    __aicore__ inline void ComputeLastIteration()
    {
        int32_t remainingY = outputHiddenDim_ % Y_OUT_TILE_NUM_ELEMENTS;
        if (remainingY == 0) {
            return;
        }
        int32_t numStreamOut = outputHiddenDim_ / Y_OUT_TILE_NUM_ELEMENTS;
        int32_t remainingW = remainingY * RANK;
        int32_t completeTiles = remainingW / W_IN_TILE_NUM_ELEMENTS;
        int32_t remainingWLast = remainingW % W_IN_TILE_NUM_ELEMENTS;
        CopyInY(numStreamOut, remainingY);
        int32_t outputIdx = 0;
        for (; outputIdx < completeTiles; ++outputIdx) {
            CopyInW(numStreamOut * numStreamInPerOutputTile_ + outputIdx);
            Compute(outputIdx * numOutputElementsPerInputTile_);
        }
        if (remainingWLast != 0) {
            CopyInW(numStreamOut * numStreamInPerOutputTile_ + completeTiles,
                    remainingWLast);
            int32_t lastRepeats = remainingWLast / NUM_ELEMENTS_PER_REPEAT;
            int32_t pair16 = (lastRepeats * NUM_BLOCKS_PER_REPEAT +
                              NUM_ELEMENTS_PER_REPEAT - 1) /
                             NUM_ELEMENTS_PER_REPEAT;
            int32_t pair32 = (pair16 + 1) / 2;
            Compute(outputIdx * numOutputElementsPerInputTile_, lastRepeats,
                    pair16, pair32);
        }
        FinalizeOutput(remainingY);
        CopyOut(numStreamOut, remainingY);
    }

    __aicore__ inline void FinalizeOutput(
        int32_t numElements = Y_OUT_TILE_NUM_ELEMENTS)
    {
        AscendC::LocalTensor<float> result = tmpBufferY_.Get<float>();
        AscendC::LocalTensor<Y_T> yInput = inQueueY_.DeQue<Y_T>();
        if (addInputs_) {
            AscendC::LocalTensor<float> yInputFp32 = inBufferY_.Get<float>();
            Cast(yInputFp32, yInput, AscendC::RoundMode::CAST_NONE, numElements);
            AscendC::PipeBarrier<PIPE_V>();
            Add(result, result, yInputFp32, numElements);
            AscendC::PipeBarrier<PIPE_V>();
        }
        inQueueY_.FreeTensor(yInput);
        AscendC::LocalTensor<Y_T> yOut = outQueueY_.AllocTensor<Y_T>();
        Cast(yOut, result, AscendC::RoundMode::CAST_RINT, numElements);
        AscendC::PipeBarrier<PIPE_V>();
        outQueueY_.EnQue(yOut);
    }

    __aicore__ inline void Compute(
        int32_t progress, int32_t blockRepeats = BLOCK_REDUCE_NUM_REPEATS,
        int32_t pair16 = PAIR_REDUCE_NUM_REPEATS_16,
        int32_t pair32 = PAIR_REDUCE_NUM_REPEATS_32)
    {
        AscendC::LocalTensor<float> result = tmpBufferY_.Get<float>();
        AscendC::LocalTensor<float> xDup = dupBufferX_.Get<float>();
        AscendC::LocalTensor<W_T> wLocal = inQueueW_.DeQue<W_T>();
        AscendC::LocalTensor<float> wTmp = tmpBufferW_.Get<float>();
        Cast(wTmp, wLocal, AscendC::RoundMode::CAST_NONE, MASK_COUNT,
             blockRepeats, castParams_);
        AscendC::PipeBarrier<PIPE_V>();
        inQueueW_.FreeTensor(wLocal);
        Mul(wTmp, xDup, wTmp, MASK_COUNT, blockRepeats, dotProductParams_);
        AscendC::PipeBarrier<PIPE_V>();
        BlockReduceSum(wTmp, wTmp, blockRepeats, MASK_COUNT,
                       reduceSumParams_.dstRepStride,
                       reduceSumParams_.srcBlkStride,
                       reduceSumParams_.srcRepStride);
        AscendC::PipeBarrier<PIPE_V>();
        PairReduceSum(wTmp, wTmp, pair16, MASK_COUNT,
                      reduceSumParams_.dstRepStride,
                      reduceSumParams_.srcBlkStride,
                      reduceSumParams_.srcRepStride);
        AscendC::PipeBarrier<PIPE_V>();
        PairReduceSum(result[progress], wTmp, pair32, MASK_COUNT,
                      reduceSumParams_.dstRepStride,
                      reduceSumParams_.srcBlkStride,
                      reduceSumParams_.srcRepStride);
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void CopyOut(int32_t progress,
                                    int32_t numElements = Y_OUT_TILE_NUM_ELEMENTS)
    {
        AscendC::LocalTensor<Y_T> yOut = outQueueY_.DeQue<Y_T>();
        DataCopy(yGm_[yOffset_ + progress * Y_OUT_TILE_NUM_ELEMENTS], yOut,
                 numElements);
        outQueueY_.FreeTensor(yOut);
    }

    AscendC::TPipe* pipe_;
    AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> inQueueY_, inQueueW_;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inQueueX_;
    AscendC::TQue<AscendC::QuePosition::VECOUT, BUFFER_NUM> outQueueY_;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> tmpBufferW_, dupBufferX_,
        inBufferY_, tmpBufferY_;
    AscendC::GlobalTensor<X_T> xGm_;
    AscendC::GlobalTensor<W_T> w0Gm_, w1Gm_, w2Gm_;
    AscendC::GlobalTensor<Y_T> yGm_;
    AscendC::GlobalTensor<int64_t> indicesGm_;
    uint32_t batchSize_, numTokensPerCore_, outputDim0_, outputDim1_, outputDim2_;
    uint32_t numSlices_, offsetStart_, outputFullDim_, currentSlice_;
    uint32_t outputHiddenDim_, sliceOffset_, numOutputElementsPerInputTile_;
    uint32_t numStreamInPerOutputTile_;
    int64_t reqLoRAIndex_;
    uint64_t reqLoRAWeightOffset_, yOffset_;
    bool addInputs_;
    AscendC::UnaryRepeatParams castParams_ = {1, 1, 8, 4};
    AscendC::UnaryRepeatParams reduceSumParams_ = {1, 1, 1, 8};
    AscendC::BinaryRepeatParams dotProductParams_ = {1, 1, 1, 8, 0, 8};
};

#define FUSED_BGMV_EXPAND_TYPE_DECLARE(TYPE)                                                        \
    extern "C" __global__ __aicore__ void fused_bgmv_expand3_##TYPE(                               \
        __gm__ void* x, __gm__ void* weight0, __gm__ void* weight1, __gm__ void* weight2,           \
        __gm__ void* indices, uint32_t indicesSize, __gm__ void* y, uint32_t batchSize,             \
        uint32_t numTokensPerCore, uint32_t outputDim0, uint32_t outputDim1, uint32_t outputDim2,   \
        uint32_t numSlices, uint32_t offsetStart, uint32_t outputFullDim, bool addInputs)            \
    {                                                                                                \
        AscendC::TPipe pipe;                                                                         \
        FusedBGMVExpand3<TYPE> op(&pipe);                                                            \
        op.Init(x, weight0, weight1, weight2, indices, indicesSize, y, batchSize,                    \
                numTokensPerCore, outputDim0, outputDim1, outputDim2, numSlices,                    \
                offsetStart, outputFullDim, addInputs);                                              \
        op.Process();                                                                                \
    }

FUSED_BGMV_EXPAND_TYPE_DECLARE(half)
#if !defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220)
FUSED_BGMV_EXPAND_TYPE_DECLARE(bfloat16_t)
#endif

namespace vllm_ascend {
extern void fused_bgmv_expand3_impl(AscendType type, void* stream, void* x, void* weight0,
                                    void* weight1, void* weight2, void* indices,
                                    uint32_t indicesSize, void* y, uint32_t batchSize,
                                    uint32_t numTokensPerCore, uint32_t outputDim0,
                                    uint32_t outputDim1, uint32_t outputDim2,
                                    uint32_t numSlices, uint32_t offsetStart,
                                    uint32_t outputFullDim, bool addInputs)
{
    uint32_t blockDim = (batchSize + numTokensPerCore - 1) / numTokensPerCore;
    if (type == AscendType::FP16) {
        fused_bgmv_expand3_half<<<blockDim, nullptr, stream>>>(
            x, weight0, weight1, weight2, indices, indicesSize, y, batchSize,
            numTokensPerCore, outputDim0, outputDim1, outputDim2, numSlices,
            offsetStart, outputFullDim, addInputs);
    } else if (type == AscendType::BF16) {
#if !defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220)
        fused_bgmv_expand3_bfloat16_t<<<blockDim, nullptr, stream>>>(
            x, weight0, weight1, weight2, indices, indicesSize, y, batchSize,
            numTokensPerCore, outputDim0, outputDim1, outputDim2, numSlices,
            offsetStart, outputFullDim, addInputs);
#endif
    }
}
}  // namespace vllm_ascend
