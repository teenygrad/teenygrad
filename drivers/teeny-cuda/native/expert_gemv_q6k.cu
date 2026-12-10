// Copyright (c) 2026 teenygrad (https://teenygrad.org). Licensed under the Apache License 2.0.
//
// The Q6_K projection (Qwen4's output head): see iq_gemv.cuh.
#include "iq_gemv.cuh"

IQ_EXPERT_GEMV(expert_gemv_q6k_native, iq::Q6k)
