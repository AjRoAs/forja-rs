# Tests de operadores de ONNX

Generado por `examples/onnx_ops`; el resumen está en [COMPARATIVA.md](COMPARATIVA.md#operadores-de-onnx).

```sh
python -W ignore scripts/onnx_node_tests.py onnx-node   # onnx, numpy y safetensors
cargo run --release --example onnx_ops -- onnx-node --report docs/ONNX.md
```

1623 of 2228 tests pass (72.8 %) on CPU (x86_64, 20 threads); 133 of 206 operators pass all their tests.

| Operador | Pasan | Tests | Primer fallo |
|---|---|---|---|
| Abs | 1 | 1 |  |
| Acos | 0 | 2 | test_acos: operator Acos |
| Acosh | 2 | 2 |  |
| Adagrad | 0 | 2 | test_adagrad: domain "ai.onnx.preview.training" |
| Adam | 0 | 2 | test_adam: domain "ai.onnx.preview.training" |
| Add | 8 | 8 |  |
| AffineGrid | 0 | 8 | test_affine_grid_2d: operator AffineGrid |
| And | 8 | 8 |  |
| ArgMax | 16 | 16 |  |
| ArgMin | 16 | 16 |  |
| ArrayFeatureExtractor | 0 | 1 | test_ai_onnx_ml_array_feature_extractor: domain "ai.onnx.ml" |
| Asin | 0 | 2 | test_asin: operator Asin |
| Asinh | 2 | 2 |  |
| Atan | 0 | 2 | test_atan: operator Atan |
| Atanh | 2 | 2 |  |
| Attention | 175 | 186 | test_attention_3d_causal_bf16: Y[30]: got 0.224609375, want 0.2255859375 |
| AveragePool | 23 | 24 | test_averagepool_3d_dilations_large_count_include_pad_is_1_ceil_mode_is_True: y[8]: got 0.10582698881626129, want 0.08466159552335739 |
| BatchNormalization | 4 | 4 |  |
| Bernoulli | 0 | 6 | test_bernoulli: operator Bernoulli |
| Binarizer | 0 | 1 | test_ai_onnx_ml_binarizer: domain "ai.onnx.ml" |
| BitCast | 0 | 10 | test_bitcast_2d_float32_to_int32: operator BitCast |
| BitShift | 0 | 28 | test_bitshift_left_int16: operator BitShift |
| BitwiseAnd | 0 | 4 | test_bitwise_and_i16_3d: operator BitwiseAnd |
| BitwiseNot | 0 | 3 | test_bitwise_not_2d: operator BitwiseNot |
| BitwiseOr | 0 | 4 | test_bitwise_or_i16_4d: operator BitwiseOr |
| BitwiseXor | 0 | 4 | test_bitwise_xor_i16_3d: operator BitwiseXor |
| BlackmanWindow | 4 | 4 |  |
| Cast | 8 | 60 | test_cast_FLOAT16_to_FLOAT4E2M1: not stored: float4_e2m1fn tensor |
| CastLike | 16 | 112 | test_castlike_FLOAT16_to_FLOAT4E2M1: not stored: float4_e2m1fn tensor |
| CausalConvWithState | 34 | 34 |  |
| Ceil | 2 | 2 |  |
| Celu | 9 | 9 |  |
| CenterCropPad | 12 | 12 |  |
| Clip | 24 | 24 |  |
| Col2Im | 5 | 5 |  |
| Compress | 5 | 5 |  |
| Concat | 12 | 12 |  |
| Constant | 1 | 1 |  |
| ConstantOfShape | 3 | 3 |  |
| Conv | 6 | 6 |  |
| ConvInteger | 0 | 2 | test_convinteger_with_padding: operator ConvInteger |
| ConvTranspose | 11 | 11 |  |
| Cos | 2 | 2 |  |
| Cosh | 2 | 2 |  |
| CumProd | 0 | 9 | test_cumprod_1d: operator CumProd |
| CumSum | 9 | 9 |  |
| DFT | 8 | 10 | test_dft_inverse: y[101]: got 0.0000000000000030616168932349032, want 0.00000019073486612342094 |
| DeformConv | 0 | 4 | test_basic_deform_conv_with_padding: operator DeformConv |
| DepthToSpace | 4 | 4 |  |
| DequantizeLinear | 5 | 14 | test_dequantizelinear_e4m3fn: not stored: float8_e4m3fn tensor |
| DequantizePacked | 0 | 5 | test_dequantizepacked_empty: operator DequantizePacked |
| Det | 0 | 2 | test_det_2d: operator Det |
| Div | 10 | 10 |  |
| Dropout | 8 | 12 | test_training_dropout: y[0]: got 1.764052391052246, want 0 |
| DynamicQuantizeLinear | 4 | 8 | test_dynamicquantizelinear: operator DynamicQuantizeLinear |
| Einsum | 7 | 9 | test_einsum_batch_diagonal: einsum ...ii->...i |
| Elu | 9 | 9 |  |
| Equal | 8 | 10 | test_equal_string: not stored: object tensor |
| Erf | 1 | 1 |  |
| Exp | 2 | 2 |  |
| Expand | 2 | 2 |  |
| Expm1 | 14 | 14 |  |
| EyeLike | 3 | 3 |  |
| Flatten | 9 | 9 |  |
| FlexAttention | 11 | 22 | test_flexattention: domain "ai.onnx.preview" |
| Floor | 2 | 2 |  |
| GRU | 6 | 6 |  |
| Gather | 4 | 4 |  |
| GatherElements | 3 | 3 |  |
| GatherND | 4 | 4 |  |
| GeGLU | 12 | 12 |  |
| Gelu | 8 | 8 |  |
| Gemm | 42 | 44 | test_gemm_linear_empty_features_bias_expanded: panic: assertion `left == right` failed: cannot reshape [0, 7] to [2, 3, 7] |
| GlobalAveragePool | 2 | 2 |  |
| GlobalLpPool | 3 | 3 |  |
| GlobalMaxPool | 3 | 3 |  |
| Greater | 8 | 8 |  |
| GreaterOrEqual | 16 | 16 |  |
| GridSample | 0 | 18 | test_gridsample: operator GridSample |
| GroupNormalization | 4 | 4 |  |
| GroupedMatMul | 18 | 36 | test_groupedmatmul: operator GroupedMatMul |
| HammingWindow | 10 | 10 |  |
| HannWindow | 4 | 4 |  |
| HardSigmoid | 6 | 6 |  |
| HardSwish | 2 | 2 |  |
| Hardmax | 7 | 7 |  |
| Identity | 1 | 3 | test_identity_opt: not stored: list value |
| If | 0 | 3 | test_if: not stored: attribute else_branch of type GRAPH |
| ImageDecoder | 0 | 9 | test_image_decoder_decode_bmp_rgb: operator ImageDecoder |
| InstanceNormalization | 3 | 3 |  |
| IsInf | 4 | 4 |  |
| IsNaN | 2 | 2 |  |
| LRN | 3 | 3 |  |
| LSTM | 5 | 6 | test_lstm_with_peepholes: clip, activations, peepholes or input_forget |
| LabelEncoder | 0 | 4 | test_ai_onnx_ml_label_encoder_string_int: not stored: object tensor |
| LayerNormalization | 57 | 57 |  |
| LeakyRelu | 6 | 6 |  |
| Less | 8 | 8 |  |
| LessOrEqual | 16 | 16 |  |
| LinearAttention | 0 | 50 | test_linear_attention_compact_value_heads_factor_2: operator LinearAttention |
| Log | 2 | 2 |  |
| Log1p | 17 | 18 | test_log1p_near_negative_one_float64: y[0]: got -inf, want -36.7368005696771 |
| LogCumSumExp | 0 | 22 | test_logcumsumexp_axis_-1: operator LogCumSumExp |
| LogSoftmax | 62 | 80 | test_logsoftmax_small_log_probability_float16_axis_-1_expanded: y[0]: got 0, want -0.00009077787399291992 |
| Loop | 0 | 3 | test_loop11: not stored: attribute body of type GRAPH |
| LpNormalization | 7 | 7 |  |
| LpPool | 8 | 8 |  |
| MatMul | 7 | 7 |  |
| MatMulInteger | 0 | 1 | test_matmulinteger: operator MatMulInteger |
| Max | 14 | 14 |  |
| MaxPool | 18 | 19 | test_maxpool_with_argmax_2d_precomputed_strides: column-major MaxPool indices |
| MaxUnpool | 0 | 4 | test_maxunpool_export_1d: operator MaxUnpool |
| Mean | 3 | 3 |  |
| MeanVarianceNormalization | 9 | 9 |  |
| MelWeightMatrix | 1 | 1 |  |
| Min | 14 | 14 |  |
| Mish | 3 | 3 |  |
| Mod | 19 | 19 |  |
| Momentum | 0 | 3 | test_momentum: domain "ai.onnx.preview.training" |
| Mul | 9 | 9 |  |
| Neg | 2 | 2 |  |
| NegativeLogLikelihoodLoss | 36 | 36 |  |
| NonMaxSuppression | 0 | 11 | test_nonmaxsuppression_center_point_box_format: operator NonMaxSuppression |
| NonZero | 1 | 1 |  |
| Not | 3 | 3 |  |
| OneHot | 6 | 6 |  |
| OptionalGetElement | 0 | 4 | test_optional_get_element_optional_sequence: not stored: list value |
| OptionalHasElement | 0 | 7 | test_optional_has_element_empty_no_input_name_optional_input: operator OptionalHasElement |
| Or | 8 | 8 |  |
| PRelu | 4 | 4 |  |
| Pack | 0 | 12 | test_pack_3bit: operator Pack |
| Pad | 11 | 11 |  |
| Pow | 12 | 12 |  |
| QLinearConv | 0 | 1 | test_qlinearconv: operator QLinearConv |
| QLinearMatMul | 0 | 8 | test_qlinearmatmul_2D_int8_float16: operator QLinearMatMul |
| QuantizeLinear | 3 | 13 | test_quantizelinear_blocked_symmetric: y[1]: got 0, want -5 |
| RMSNormalization | 38 | 38 |  |
| RNN | 6 | 6 |  |
| Range | 4 | 8 | test_range_bfloat16_type_positive_delta_expanded: not stored: attribute body of type GRAPH |
| Reciprocal | 2 | 2 |  |
| ReduceL1 | 18 | 18 |  |
| ReduceL2 | 18 | 18 |  |
| ReduceLogSum | 10 | 10 |  |
| ReduceLogSumExp | 30 | 30 |  |
| ReduceMax | 11 | 11 |  |
| ReduceMean | 8 | 8 |  |
| ReduceMin | 10 | 10 |  |
| ReduceProd | 9 | 9 |  |
| ReduceSum | 12 | 12 |  |
| ReduceSumSquare | 18 | 18 |  |
| RegexFullMatch | 0 | 3 | test_regex_full_match_basic: not stored: object tensor |
| Relu | 2 | 2 |  |
| Reshape | 10 | 10 |  |
| Resize | 39 | 39 |  |
| ReverseSequence | 3 | 3 |  |
| RoiAlign | 0 | 3 | test_roialign_aligned_false: operator RoiAlign |
| RotaryEmbedding | 16 | 16 |  |
| Round | 1 | 1 |  |
| STFT | 2 | 2 |  |
| Scan | 0 | 4 | test_scan9_multi_state: not stored: attribute body of type GRAPH |
| Scatter | 2 | 2 |  |
| ScatterElements | 4 | 9 | test_scatter_elements_mean: reduction mean |
| ScatterND | 3 | 10 | test_scatternd_max: reduction max |
| Selu | 6 | 9 | test_selu_default_expanded_ver29: not stored: attribute then_branch of type GRAPH |
| SequenceInsert | 0 | 2 | test_sequence_insert_at_back: not stored: list value |
| SequenceMap | 0 | 12 | test_sequence_map_add_1_sequence_1_tensor: not stored: attribute body of type GRAPH |
| Shape | 12 | 12 |  |
| Shrink | 4 | 4 |  |
| Sigmoid | 2 | 2 |  |
| Sign | 1 | 1 |  |
| Sin | 2 | 2 |  |
| Sinh | 2 | 2 |  |
| Size | 2 | 2 |  |
| Slice | 8 | 8 |  |
| Softmax | 21 | 21 |  |
| SoftmaxCrossEntropyLoss | 92 | 92 |  |
| Softplus | 6 | 6 |  |
| Softsign | 4 | 4 |  |
| SpaceToDepth | 8 | 8 |  |
| Split | 16 | 16 |  |
| SplitToSequence | 0 | 3 | test_split_to_sequence_1: not stored: list value |
| Sqrt | 2 | 2 |  |
| Squeeze | 2 | 2 |  |
| StringConcat | 0 | 5 | test_string_concat: not stored: object tensor |
| StringNormalizer | 0 | 6 | test_strnormalizer_export_monday_casesensintive_lower: not stored: object tensor |
| StringSplit | 0 | 6 | test_string_split_basic: not stored: object tensor |
| Sub | 9 | 9 |  |
| Sum | 3 | 3 |  |
| SwiGLU | 6 | 6 |  |
| Swish | 2 | 2 |  |
| Tan | 2 | 2 |  |
| Tanh | 2 | 2 |  |
| TensorScatter | 0 | 3 | test_tensorscatter: operator TensorScatter |
| TfIdfVectorizer | 0 | 7 | test_tfidfvectorizer_tf_batch_onlybigrams_skip0: operator TfIdfVectorizer |
| ThresholdedRelu | 6 | 6 |  |
| Tile | 2 | 2 |  |
| TopK | 7 | 7 |  |
| Transpose | 7 | 7 |  |
| TreeEnsemble | 0 | 2 | test_ai_onnx_ml_tree_ensemble_set_membership: domain "ai.onnx.ml" |
| Trilu | 18 | 18 |  |
| Unique | 0 | 10 | test_unique_bfloat16_sorted_without_axis: operator Unique |
| Unpack | 0 | 12 | test_unpack_3bit: operator Unpack |
| Unsqueeze | 7 | 7 |  |
| Upsample | 1 | 1 |  |
| Where | 2 | 2 |  |
| Xor | 8 | 8 |  |
