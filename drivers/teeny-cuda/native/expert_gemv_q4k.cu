// Copyright (c) 2026 teenygrad (https://teenygrad.org). Licensed under the Apache License 2.0.
//
// The Q4_K expert projection (Qwen4's down projections and Q4_K dense weights): see iq_gemv.cuh.
#include "iq_gemv.cuh"

IQ_EXPERT_GEMV(expert_gemv_q4k_native, iq::Q4k)
