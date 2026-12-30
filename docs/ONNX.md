# Tests de operadores de ONNX

[English](en/ONNX.md)

Generado por `examples/onnx_ops`, que lee cada test con el importador de modelos (`forja::graph`); el resumen está en [COMPARATIVA.md](COMPARATIVA.md#operadores-de-onnx).

```sh
python -W ignore scripts/onnx_node_tests.py onnx-node   # onnx, numpy, ml_dtypes, pillow
cargo run --release --example onnx_ops -- onnx-node --report docs/ONNX.md
```

2156 of 2228 tests pass (96.8 %) on CPU (x86_64, 20 threads); 191 of 206 operators pass all their tests.

| Operador | Pasan | Tests | Primer fallo |
|---|---|---|---|
| Abs | 1 | 1 |  |
| Acos | 2 | 2 |  |
| Acosh | 2 | 2 |  |
| Adagrad | 2 | 2 |  |
| Adam | 2 | 2 |  |
| Add | 8 | 8 |  |
| AffineGrid | 8 | 8 |  |
| And | 8 | 8 |  |
| ArgMax | 16 | 16 |  |
| ArgMin | 16 | 16 |  |
| ArrayFeatureExtractor | 1 | 1 |  |
| Asin | 2 | 2 |  |
| Asinh | 2 | 2 |  |
| Atan | 2 | 2 |  |
| Atanh | 2 | 2 |  |
| Attention | 175 | 186 | test_attention_3d_causal_bf16: output 0[30]: got 0.224609375, want 0.2255859375 |
| AveragePool | 24 | 24 |  |
| BatchNormalization | 4 | 4 |  |
| Bernoulli | 6 | 6 |  |
| Binarizer | 1 | 1 |  |
| BitCast | 9 | 10 | test_bitcast_float64_to_int64: output 0[0]: got 2147483647, want 4607182418800017400 |
| BitShift | 26 | 28 | test_bitshift_left_int32_overflow: output 0[0]: got 2147483647, want -2147483648 |
| BitwiseAnd | 4 | 4 |  |
| BitwiseNot | 3 | 3 |  |
| BitwiseOr | 4 | 4 |  |
| BitwiseXor | 4 | 4 |  |
| BlackmanWindow | 4 | 4 |  |
| Cast | 56 | 60 | test_cast_e8m0_FLOAT16_to_FLOAT8E8M0: format: output: format: ONNX data type 24 is not supported |
| CastLike | 112 | 112 |  |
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
| ConvInteger | 2 | 2 |  |
| ConvTranspose | 11 | 11 |  |
| Cos | 2 | 2 |  |
| Cosh | 2 | 2 |  |
| CumProd | 9 | 9 |  |
| CumSum | 9 | 9 |  |
| DFT | 6 | 10 | test_dft: output 0[101]: got -0.0000019073486328125, want 0.000000000000007105427357601002 |
| DeformConv | 4 | 4 |  |
| DepthToSpace | 4 | 4 |  |
| DequantizeLinear | 14 | 14 |  |
| DequantizePacked | 5 | 5 |  |
| Det | 2 | 2 |  |
| Div | 10 | 10 |  |
| Dropout | 12 | 12 |  |
| DynamicQuantizeLinear | 8 | 8 |  |
| Einsum | 9 | 9 |  |
| Elu | 9 | 9 |  |
| Equal | 8 | 10 | test_equal_string: format: : format: strings are not supported |
| Erf | 1 | 1 |  |
| Exp | 2 | 2 |  |
| Expand | 2 | 2 |  |
| Expm1 | 14 | 14 |  |
| EyeLike | 3 | 3 |  |
| Flatten | 9 | 9 |  |
| FlexAttention | 22 | 22 |  |
| Floor | 2 | 2 |  |
| GRU | 6 | 6 |  |
| Gather | 4 | 4 |  |
| GatherElements | 3 | 3 |  |
| GatherND | 4 | 4 |  |
| GeGLU | 12 | 12 |  |
| Gelu | 8 | 8 |  |
| Gemm | 44 | 44 |  |
| GlobalAveragePool | 2 | 2 |  |
| GlobalLpPool | 3 | 3 |  |
| GlobalMaxPool | 3 | 3 |  |
| Greater | 8 | 8 |  |
| GreaterOrEqual | 16 | 16 |  |
| GridSample | 18 | 18 |  |
| GroupNormalization | 4 | 4 |  |
| GroupedMatMul | 36 | 36 |  |
| HammingWindow | 10 | 10 |  |
| HannWindow | 4 | 4 |  |
| HardSigmoid | 6 | 6 |  |
| HardSwish | 2 | 2 |  |
| Hardmax | 7 | 7 |  |
| Identity | 3 | 3 |  |
| If | 3 | 3 |  |
| ImageDecoder | 0 | 9 | test_image_decoder_decode_bmp_rgb: format: ImageDecoder ImageDecoder_0: the operator is not supported |
| InstanceNormalization | 3 | 3 |  |
| IsInf | 4 | 4 |  |
| IsNaN | 2 | 2 |  |
| LRN | 3 | 3 |  |
| LSTM | 6 | 6 |  |
| LabelEncoder | 0 | 4 | test_ai_onnx_ml_label_encoder_string_int: format: : format: strings are not supported |
| LayerNormalization | 57 | 57 |  |
| LeakyRelu | 6 | 6 |  |
| Less | 8 | 8 |  |
| LessOrEqual | 16 | 16 |  |
| LinearAttention | 50 | 50 |  |
| Log | 2 | 2 |  |
| Log1p | 17 | 18 | test_log1p_near_negative_one_float64: output 0[0]: got -inf, want -36.73680114746094 |
| LogCumSumExp | 22 | 22 |  |
| LogSoftmax | 68 | 80 | test_logsoftmax_small_log_probability_float32_axis_-1_expanded: output 0[0]: got 0, want -0.000000030459958111350716 |
| Loop | 3 | 3 |  |
| LpNormalization | 7 | 7 |  |
| LpPool | 8 | 8 |  |
| MatMul | 7 | 7 |  |
| MatMulInteger | 1 | 1 |  |
| Max | 14 | 14 |  |
| MaxPool | 19 | 19 |  |
| MaxUnpool | 4 | 4 |  |
| Mean | 3 | 3 |  |
| MeanVarianceNormalization | 9 | 9 |  |
| MelWeightMatrix | 1 | 1 |  |
| Min | 14 | 14 |  |
| Mish | 3 | 3 |  |
| Mod | 19 | 19 |  |
| Momentum | 3 | 3 |  |
| Mul | 9 | 9 |  |
| Neg | 2 | 2 |  |
| NegativeLogLikelihoodLoss | 36 | 36 |  |
| NonMaxSuppression | 11 | 11 |  |
| NonZero | 1 | 1 |  |
| Not | 3 | 3 |  |
| OneHot | 6 | 6 |  |
| OptionalGetElement | 4 | 4 |  |
| OptionalHasElement | 7 | 7 |  |
| Or | 8 | 8 |  |
| PRelu | 4 | 4 |  |
| Pack | 10 | 12 | test_pack_uint32_axis: output 0[0]: got 2147483647, want 4294967295 |
| Pad | 11 | 11 |  |
| Pow | 12 | 12 |  |
| QLinearConv | 1 | 1 |  |
| QLinearMatMul | 8 | 8 |  |
| QuantizeLinear | 13 | 13 |  |
| RMSNormalization | 38 | 38 |  |
| RNN | 6 | 6 |  |
| Range | 8 | 8 |  |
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
| RegexFullMatch | 0 | 3 | test_regex_full_match_basic: format: : format: strings are not supported |
| Relu | 2 | 2 |  |
| Reshape | 10 | 10 |  |
| Resize | 39 | 39 |  |
| ReverseSequence | 3 | 3 |  |
| RoiAlign | 3 | 3 |  |
| RotaryEmbedding | 16 | 16 |  |
| Round | 1 | 1 |  |
| STFT | 2 | 2 |  |
| Scan | 4 | 4 |  |
| Scatter | 2 | 2 |  |
| ScatterElements | 9 | 9 |  |
| ScatterND | 10 | 10 |  |
| Selu | 9 | 9 |  |
| SequenceInsert | 2 | 2 |  |
| SequenceMap | 12 | 12 |  |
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
| SplitToSequence | 3 | 3 |  |
| Sqrt | 2 | 2 |  |
| Squeeze | 2 | 2 |  |
| StringConcat | 0 | 5 | test_string_concat: format: : format: strings are not supported |
| StringNormalizer | 0 | 6 | test_strnormalizer_export_monday_casesensintive_lower: format: : format: strings are not supported |
| StringSplit | 0 | 6 | test_string_split_basic: format: : format: strings are not supported |
| Sub | 9 | 9 |  |
| Sum | 3 | 3 |  |
| SwiGLU | 6 | 6 |  |
| Swish | 2 | 2 |  |
| Tan | 2 | 2 |  |
| Tanh | 2 | 2 |  |
| TensorScatter | 3 | 3 |  |
| TfIdfVectorizer | 7 | 7 |  |
| ThresholdedRelu | 6 | 6 |  |
| Tile | 2 | 2 |  |
| TopK | 7 | 7 |  |
| Transpose | 7 | 7 |  |
| TreeEnsemble | 2 | 2 |  |
| Trilu | 18 | 18 |  |
| Unique | 10 | 10 |  |
| Unpack | 12 | 12 |  |
| Unsqueeze | 7 | 7 |  |
| Upsample | 1 | 1 |  |
| Where | 2 | 2 |  |
| Xor | 8 | 8 |  |
