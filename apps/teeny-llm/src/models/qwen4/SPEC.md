# Qwen4 (`qwen4exp`) forward pass: implementation spec

Source of truth: llama.cpp `src/models/qwen4exp.cpp` (cited as `L<n>`), plus
`src/models/delta-net-base.cpp`, `src/models/models.h`, `src/llama-graph.cpp` (`build_moe_ffn`),
`src/llama-memory-hybrid-idx.cpp` (QSA pools), `src/llama-hparams.cpp`, `ggml/src/ggml-cpu/ops.cpp`
(reference kernels for `gated_delta_net` and `lightning_indexer`).

Notation: `E = n_embd`, `HC = hyper_connection.count`, `HCD = HC*E`, `LR = hyper_connection.low_rank`,
`T` = tokens. GGUF shapes are given ggml-style `{ne0, ne1, ...}` (ne0 = fastest = input dim of a matmul
weight). A matmul weight `{in, out}` computes `y = W x` with `x` of length `in`. `rms(x) = x / sqrt(mean(x^2) + eps)`.
All `eps` below are `attention.layernorm_rms_eps` unless stated.

## 0. Architecture in one picture

```
x0 = tok_embd[token]                                   (E)
R  = [x0, x0, ..., x0]                                 (E, HC)   "hyper-connection" residual, HC streams
for layer l in 0..n_layer:
    if l is the PLE layer: R = PLE(R)                  (sec 2)
    (h, inj) = HC_MIX(R, hc_attn_*)                    h:(E), inj:(HC)
    y = linear_attn(h)  if recurrent(l) else  gated_attn_QSA(h)
    R = R + 2*sigmoid(inj)[s] * y   for each stream s
    (h, inj) = HC_MIX(R, hc_ffn_*)
    y = MoE(h) + sigmoid(gate_shexp . h) * SharedFFN(h)
    R = R + 2*sigmoid(inj)[s] * y
(h, _) = HC_MIX(R, output_hc_*)     # this IS the final norm, no output_norm
logits = output @ h
```

## 1. Hyperparameters (prefix `qwen4exp.`)

| GGUF key | field | notes |
|---|---|---|
| `block_count` | n_layer_all | includes MTP layers |
| `nextn_predict_layers` | n_layer_nextn | trunk layers `n_layer = n_layer_all - nextn` (MTP must be 1, L592) |
| `embedding_length` | E | |
| `attention.head_count`, `.head_count_kv`, `.key_length`, `.value_length` | n_head, n_head_kv, head_dim | key_length == value_length asserted (L464) |
| `attention.layernorm_rms_eps` | eps | used by every norm (L29) |
| `attention.scale` (optional) | f_attention_scale | 0 -> `1/sqrt(head_dim)` (L1076) |
| `rope.dimension_count`, `rope.freq_base` | n_rot, theta | generic keys |
| `rope.dimension_sections` | rope_sections[4] | required (L31); rope type IMROPE (llama-model.cpp:4007) |
| `expert_count`, `expert_used_count` | n_expert, n_expert_used | |
| `expert_feed_forward_length` (scalar or per-layer array) | n_ff_exp | fallback `n_ff/n_expert_used` (L229) |
| `expert_shared_feed_forward_length` | n_ff_shexp | fallback `n_ff` (L230) |
| `ssm.conv_kernel` | d_conv | GDN conv kernel |
| `ssm.inner_size` | d_inner | must equal `d_state * n_v_heads` (L1116) |
| `ssm.state_size` | d_state | head_k_dim = head_v_dim = d_state (L232-233) |
| `ssm.time_step_rank` | n_v_heads | |
| `ssm.group_count` | n_k_heads | n_v_heads % n_k_heads == 0 |
| `hyper_connection.count` | HC (>1) | L45-52 |
| `hyper_connection.low_rank` | LR | L46 |
| `attention.indexer.head_count` | n_idx_h | L56 |
| `attention.indexer.key_length` | idx_dim | |
| `attention.indexer.top_k` | idx_top_k (in tokens) | must be divisible by kpool |
| `attention.compress_ratios` (per-layer array) | ratio[l] | 0 = dense attention; all nonzero must be equal = `kpool` (>1) (L62-79) |
| `attention.recurrent_layers` (per-layer bool array, optional) | is_recr[l] | else `full_attention_interval` (default 4): `is_recr[i] = i < n_layer && (i+1) % interval != 0` (L152-159). So layers 3,7,11,... are attention; MTP layer is attention. |
| `ple.layers` (array, exactly 1 entry) | PLE layer index | must be a recurrent layer (L162-166) |
| `ple.ngram_size` (N, 2..8), `ple.heads_per_ngram` (G), `ple.conv_kernel` (Kp) | | `ple_n_heads = (N-1)*G` (L116) |
| `ple.eos_token_id`, `ple.image_token_id` (opt) | | |
| `embedding_length_per_layer_input` | ple_head_dim | |
| `ple.layer_multipliers` (uint64[>=N]) | m[j] | |
| `ple.head_offsets`, `ple.head_vocab_sizes` (uint64[>=ple_n_heads]) | off[h], V[h] | |
| `expert_weights_scale` | NOT read by qwen4exp -> stays 0 -> no scaling | see sec 4 |

Model type: 40 layers = 35B-A3B, 48 = A3B (L168-172).

## 2. Embeddings

### 2.1 Token embedding
`token_embd.weight {E, n_vocab}`; `x0 = row[token]`. No scaling. Residual init: HC identical copies, shape
`(E, HC)` per token (L500-502).

### 2.2 PLE n-gram hash embedding (host-side hash, L1287-1386)
Per token at position i, build a context window `ctx[0..N-1]`:
- `ctx[0] = token_i` (an image/embedding position uses `image_token_id`, or `eos_token_id` if absent, L1321).
- For `s = 1..N-1`: `t = token s positions back in the same sequence` (from the cache, includes earlier
  tokens of the same ubatch). `cut |= (t missing || t < 0 || t == eos)`; `ctx[s] = cut ? eos : t`.
  So an EOS in the window replaces itself and everything older with EOS; the token's own EOS does not cut (L1349-1360).
- For each n in 2..N:
  `mixed = XOR_{j=0..n-1} ( (uint64)ctx[j] * m[j] )` (wrapping uint64 multiply),
  for g in 0..G-1: `h = (n-2)*G + g`, `row[h] = (int32)(mixed % V[h] + off[h])` (L1362-1373).
- Gather: `per_layer_token_embd.weight {ple_head_dim, n_rows}`; `emb = concat_h table[row[h]]` -> length
  `ple_head_dim * ple_n_heads`, head h at offset `h*ple_head_dim` (L1436-1440). If
  `per_layer_token_embd.scale {1}` (F32) exists, multiply by it (FP8 table, L219-222, L1437).
  `ple_head_dim*ple_n_heads` must equal E (it feeds `ple_key {E, HCD}`).

### 2.3 PLE injection, at the one PLE layer, before the attn HC mix (L514-516, L1446-1518)
Tensors: `blk.l.ple_key {E, HCD}`, `ple_value {E, E}`, `ple_norm_key|ple_norm_query|ple_norm_conv {E, HC}`,
`ple_conv1d {Kp, 1, HCD}`. "Grouped norm" = RMSNorm over each stream's E values, then multiply by column s
of the `{E, HC}` weight (gammas already folded as `1+w`; use as stored).
```
key   = gnorm(ple_key @ emb  viewed (E,HC), ple_norm_key)
value = ple_value @ emb                                   (E)
query = gnorm(R, ple_norm_query)                          (E,HC)
s[c]  = dot(key[:,c], query[:,c]) / sqrt(E)
gate[c] = sigmoid( sign(s) * sqrt(max(|s|, 1e-6)) )       # sign(0)=0 -> 0.5
gated[:,c] = value * gate[c]                              (E,HC)
xn    = gnorm(gated, ple_norm_conv) flattened to HCD (stream-major: c*E + e)
conv[ch,t] = sum_{k=0..Kp-1} w[k,ch] * xn[ch, t-(Kp-1-k)*N]   # depthwise, causal, dilation = N
conv  = silu(conv)
R     = R + gated + conv
```
History for the conv: last `(Kp-1)*N` values of `xn` per channel, prepended (zeros at sequence start, as the
recurrent state starts zeroed).

## 3. Hyper-connection mix and combine (L358-458)

`HC_MIX(R, norm{E,HC}, down{HCD,LR}, up{LR,HCD}, inject{HCD,HC})`:
```
xn   = gnorm(R, norm) flattened to HCD                     # gamma folded (1+w) by converter, L374
lo   = silu( (down @ xn) / HC )                            (LR)
gate = up @ lo                                             (HCD)
h    = (1/HC) * sum_s  xn[:,s] * sigmoid(gate[:,s])        (E)
inj  = (inject @ xn) / HC                                  (HC)   (absent for the head mixer)
```
Converter may store `hc_*_down_inject {HCD, LR+HC}`: rows `[down | inject]`, both scaled by 1/HC (L381-389).
Combine: `R[:,s] += 2*sigmoid(inj[s]) * y` (L439-453).
Head mixer: `output_hc_norm {E,HC}`, `output_hc_down`, `output_hc_up`; no inject (L577-580).
Per-layer: `blk.l.hc_attn_{norm,up,down,inject|down_inject}`, `blk.l.hc_ffn_{...}`.

## 4. Layers

### 4.1 Linear-attention layer: gated delta net (L1099-1229)
Dims: `dk = dv = d_state`, `Hk = group_count`, `Hv = time_step_rank`, `key_dim = dk*Hk`,
`value_dim = dv*Hv`, `conv_dim = 2*key_dim + value_dim`.
Tensors: `attn_qkv {E, conv_dim}` + `attn_gate {E, value_dim}` (or merged `attn_qkv_gate {E, conv_dim+value_dim}`,
rows `[qkv | z]`), `ssm_conv1d.weight {d_conv, conv_dim}` (no bias), `ssm_dt.bias {Hv}`, `ssm_a {Hv}`
(stores `-exp(A_log)`, L1150), `ssm_beta {E,Hv}` + `ssm_alpha {E,Hv}` (or merged `ssm_beta_alpha {E,2Hv}`,
rows `[beta | alpha]`), `ssm_norm.weight {dv}`, `ssm_out.weight {value_dim, E}`.
```
qkv = attn_qkv @ h ; z = attn_gate @ h
beta = sigmoid(ssm_beta @ h)                               (Hv)
g    = softplus(ssm_alpha @ h + dt_bias) * ssm_a           (Hv), log-decay (<=0)
xc   = silu(causal_conv(qkv))  : out[c,t] = sum_{k=0..d_conv-1} w[k,c] * X[c, t + k], X = [state(d_conv-1) | x]
q = xc[0:key_dim] (Hk heads of dk) ; k = xc[key_dim:2key_dim] ; v = xc[2key_dim:] (Hv heads of dv)
q,k  : L2 norm per head: x / sqrt(sum(x^2) + eps)          (models.h:14; eps = rms eps)
for each v head hv (k/q head = hv % Hk  -- TILED, not repeat_interleave; ops.cpp iq1 = iv1 % neq1):
    S  = exp(g) * S                                        S[i][j], i over dk, j over dv
    d  = beta * (v - S^T k)
    S += k d^T
    o  = (S^T q) / sqrt(dv)                                # q scaling inside the op
o  = rmsnorm(o per head, ssm_norm) * sigmoid(z per head)   # SIGMOID gate, not silu (L723-727)
y  = ssm_out @ o
```
Note: update uses the already-decayed S in `S^T k`.

### 4.2 Full-attention layer (L1022-1097)
Tensors: `attn_q {E, 2*head_dim*n_head}` (per head interleaved `[q(head_dim) | gate(head_dim)]`),
`attn_k {E, head_dim*n_head_kv}`, `attn_v {E, head_dim*n_head_kv}` (loaded via `create_tensor_qkv`, a fused
`attn_qkv` variant may exist), `attn_q_norm {head_dim}`, `attn_k_norm {head_dim}`, `attn_output {head_dim*n_head, E}`.
```
q,gate = split per head ; q = rmsnorm(q, q_norm) ; k = rmsnorm(k, k_norm) per head
q,k = IMROPE(pos)  (n_rot dims, NEOX pairing i <-> i+n_rot/2, theta_i = pos*base^(-2i/n_rot))
      text tokens: all 4 M-RoPE position components = pos, so sections are irrelevant -> plain partial NEOX rope
o = softmax(q k^T * kq_scale + mask) v      GQA, kq_scale = 1/sqrt(head_dim); no softcap, no SWA
o = o * sigmoid(gate) ; y = attn_output @ o
```
Mask: causal dense, OR the QSA selection mask (4.3) when `compress_ratios[l] > 0` (it replaces the causal mask).

### 4.3 QSA sparse selection (L823-960, memory-hybrid-idx.cpp:750-1003)
Tensors: `blk.l.indexer.q_proj {E, n_idx_h*idx_dim}`, `indexer.k_proj {E, idx_dim}`,
`indexer.q_norm {idx_dim}`, `indexer.k_norm {idx_dim}`.
- Per token cache raw `k_raw = k_proj @ h` (no norm, no rope).
- Blocks: a sequence's tokens in cache order (rank r = 0,1,2,...) are grouped into consecutive blocks of
  `kpool` tokens. Pooled key of a complete block = `rope( rmsnorm(mean(k_raw of members), k_norm), pos of FIRST member )`.
- Query: `qi = rope(rmsnorm(q_proj @ h per head, q_norm), pos)`.
- Score of block b for token r: `sum_h relu(qi_h . K_b) / sqrt(idx_dim)`; visible iff block b is complete
  and ends at rank <= r, i.e. `b < floor((r+1)/kpool)`; else -inf.
- Select top `n_top = min(n_blocks, idx_top_k/kpool)` blocks by score (only visible ones count), plus the
  tail = the last `(r+1) % kpool` tokens (ranks r, r-1, ...), always kept. Attention mask: 0 at all cells of
  the selected blocks and tail, -inf elsewhere. Note the current token is attended only through the tail or
  if its own just-completed block wins the top-k.
- Dense fallback if `kpool == 0`/no indexer cache.

### 4.4 FFN: MoE + shared expert (L1231-1285, llama-graph.cpp build_moe_ffn)
Tensors: `ffn_gate_inp {E, n_expert}`, `ffn_gate_exps/ffn_up_exps {E, n_ff_exp, n_expert}` (or
`ffn_gate_up_exps`), `ffn_down_exps {n_ff_exp, E, n_expert}`, `ffn_gate_inp_shexp {E}`,
`ffn_{gate,up}_shexp {E, n_ff_shexp}`, `ffn_down_shexp {n_ff_shexp, E}`.
```
p   = softmax(ffn_gate_inp @ h)  over all experts (no bias)
sel = top-k(p, n_expert_used); w = p[sel] / max(sum p[sel], 6.103515625e-5)   (norm_w = true)
no extra scale (expert_weights_scale not loaded -> 0 -> skipped)
moe = sum_e w_e * down_e( silu(gate_e h) * up_e h )
sh  = down_sh( silu(gate_sh h) * up_sh h ) * sigmoid(dot(ffn_gate_inp_shexp, h))
y   = moe + sh
```
If `expert_count == 0` a dense SwiGLU (`ffn_gate/up/down`) is used instead.

## 5. Output
Final norm = head HC mixer (sec 3, `output_hc_*`, il=-1). `logits = output.weight {E, n_vocab} @ h`
(falls back to tied `token_embd`). No logit softcap, no scaling (L576-587).

## 6. Decode state per sequence
- Recurrent layer: conv state `(d_conv-1) * conv_dim` floats; delta state `Hv * dv * dv` floats
  (`n_embd_s = d_state*d_inner`).
- PLE layer additionally: `(Kp-1) * N * HCD` floats (`ple_conv_state`, hparams.cpp:283).
- Attention layer: K and V `n_head_kv*head_dim` each per token.
- QSA attention layer: per token raw indexer key `idx_dim`, plus one pooled key `idx_dim` per complete block
  (stored in the block's last member's row, `raw | pooled`, 2*idx_dim per cell).
- PLE hash: the last N-1 token ids of the sequence.

## 7. Gotchas
1. Residual is HC-wide `(E,HC)`; every block sees only the HC-mixed `(E)` vector; no plain pre-norms exist.
2. 1/HC applied to both `down` and `inject` outputs (L386, L391, L423); combine weight is `2*sigmoid`, not sigmoid.
3. HC/PLE gammas `{E,HC}` are per-stream; gamma is already `1+w`. Other norm weights are used as stored.
4. GDN output gate is sigmoid (Qwen3.5 uses silu) (L723).
5. GQA mapping in GDN is tiled `hv % Hk` (ggml-cpu ops.cpp `iq1 = iv1 % neq1`); verify against weights.
6. q/k L2 norm eps sits inside the sqrt of the sum (`rms_norm(eps/n)/sqrt(n)`).
7. `attn_q` is per-head interleaved [q|gate], not [all q | all gate] (L1041-1062).
8. MoE weights are renormalised after top-k of a full softmax; clamp 6.1035e-5.
9. PLE hash: uint64 wraparound; multiplier index j = distance back; EOS / missing predecessor reset rule (L1349-1360);
   head index `(n-2)*G + g`.
10. PLE gate uses a signed sqrt with |s| clamped to 1e-6 (L1470); conv dilation = ngram size (L1491).
11. QSA: pooled keys are rotated at the first member's position; raw cached keys are unrotated; the indexer
    head weights are all `1/sqrt(idx_dim)` with ReLU per head (L883-886).
12. Text-only IMROPE == partial NEOX rope; images need real (t,h,w) sections.

## 8. MTP block (layer n_layer, L590-683)
Input: token embedding e of the next token and the trunk's final HC residual `R` (HCD, before the head mixer).
```
hn = rmsnorm(R flattened HCD, nextn.hnorm {HCD})         # one RMS over all HC*E
en = rmsnorm(e, nextn.enorm {E})
R' [:,s] = nextn.eh_proj {2E, E} @ concat(en, hn[:,s])   per stream
then one full-attention (QSA) layer + MoE FFN with HC mix/combine as in sec 3/4
logits = output @ HC_MIX(R', nextn.hc_head_{norm,down,up}); R' feeds the next draft step as h
```
