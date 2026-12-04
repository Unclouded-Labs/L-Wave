import clip_ops


def image(constants, state):
    v0 = constants['value_2']
    v1 = constants['value_3']
    v2 = constants['value_4']
    v3 = 1e-05
    v4 = True
    v5 = None
    v6 = False
    v7 = 6
    v8 = 0
    v9 = 1
    v10 = 2
    v11 = 768
    v12 = 9223372036854775807
    v13 = [v9, v8, v10]
    v14 = clip_ops.permute_default(state, v13)
    v15 = clip_ops.slice_Tensor(v14, v8, v8, v12, v9)
    v16 = clip_ops.select_int(v15, v9, v8)
    v17 = clip_ops.slice_Tensor(v16, v9, v8, v12, v9)
    v18 = clip_ops.to_dtype(v17, v7, v6, v6, v5)
    v19 = [v11]
    v20 = clip_ops.layer_norm_default(v18, v19, v2, v1, v3, v4)
    v21 = clip_ops.to_dtype(v20, v7, v6, v6, v5)
    v22 = clip_ops.matmul_default(v21, v0)
    return v22


def text(constants, state, tokens):
    v0 = constants['value_2']
    v1 = constants['value_3']
    v2 = constants['value_4']
    v3 = 'cpu'
    v4 = True
    v5 = 1e-05
    v6 = None
    v7 = False
    v8 = 6
    v9 = 1
    v10 = 0
    v11 = 2
    v12 = 512
    v13 = -1
    v14 = [v9, v10, v11]
    v15 = clip_ops.permute_default(state, v14)
    v16 = clip_ops.to_dtype(v15, v8, v7, v7, v6)
    v17 = [v12]
    v18 = clip_ops.layer_norm_default(v16, v17, v2, v1, v5, v4)
    v19 = clip_ops.to_dtype(v18, v8, v7, v7, v6)
    v20 = clip_ops.to_dtype(v19, v8, v7, v7, v6)
    v21 = clip_ops.size_int(v20, v10)
    v22 = clip_ops.arange_default(v21, dtype=v6, layout=v6, device=v3, pin_memory=v7)
    v23 = clip_ops.argmax_default(tokens, v13, v7)
    v24 = [v22, v23]
    v25 = clip_ops.index_Tensor(v20, v24)
    v26 = clip_ops.matmul_default(v25, v0)
    return v26


def score(constants, image, text):
    v0 = constants['value_3']
    v1 = True
    v2 = None
    v3 = 1
    v4 = 2
    v5 = [v3]
    v6 = clip_ops.linalg_vector_norm_default(image, v4, v5, v1, dtype=v2)
    v7 = clip_ops.div_Tensor(image, v6)
    v8 = [v3]
    v9 = clip_ops.linalg_vector_norm_default(text, v4, v8, v1, dtype=v2)
    v10 = clip_ops.div_Tensor(text, v9)
    v11 = clip_ops.mul_Tensor(v0, v7)
    v12 = clip_ops.t_default(v10)
    v13 = clip_ops.matmul_default(v11, v12)
    v14 = clip_ops.t_default(v13)
    return (v7, v10, v13, v14)


def image_frontend(constants, image):
    v0 = 1e-05
    v1 = constants['value_154']
    v2 = constants['value_155']
    v3 = constants['value_156']
    v4 = constants['value_157']
    v5 = 'cpu'
    v6 = True
    v7 = constants['value_160']
    v8 = None
    v9 = False
    v10 = 6
    v11 = 32
    v12 = 0
    v13 = 1
    v14 = -1
    v15 = 2
    v16 = 768
    v17 = clip_ops.to_dtype(image, v10, v9, v9, v8)
    v18 = [v11, v11]
    v19 = [v12, v12]
    v20 = [v13, v13]
    v21 = [v12, v12]
    v22 = clip_ops._convolution_default(v17, v7, v8, v18, v19, v20, v9, v21, v13, v9, v9, v6, v6)
    v23 = clip_ops.size_int(v22, v12)
    v24 = clip_ops.size_int(v22, v13)
    v25 = [v23, v24, v14]
    v26 = clip_ops.reshape_default(v22, v25)
    v27 = [v12, v15, v13]
    v28 = clip_ops.permute_default(v26, v27)
    v29 = clip_ops.size_int(v28, v12)
    v30 = clip_ops.size_int(v28, v15)
    v31 = [v29, v13, v30]
    v32 = clip_ops.zeros_default(v31, dtype=v10, layout=v8, device=v5, pin_memory=v9)
    v33 = clip_ops.add_Tensor(v4, v32, alpha=v13)
    v34 = [v33, v28]
    v35 = clip_ops.cat_default(v34, v13)
    v36 = clip_ops.add_Tensor(v35, v3, alpha=v13)
    v37 = clip_ops.to_dtype(v36, v10, v9, v9, v8)
    v38 = [v16]
    v39 = clip_ops.layer_norm_default(v37, v38, v2, v1, v0, v6)
    v40 = clip_ops.to_dtype(v39, v10, v9, v9, v8)
    v41 = [v13, v12, v15]
    v42 = clip_ops.permute_default(v40, v41)
    return v42


def image_00(constants, state):
    v0 = constants['value_137']
    v1 = constants['value_138']
    v2 = constants['value_139']
    v3 = constants['value_140']
    v4 = constants['value_141']
    v5 = constants['value_142']
    v6 = constants['value_143']
    v7 = constants['value_144']
    v8 = constants['value_145']
    v9 = 0.0
    v10 = constants['value_147']
    v11 = constants['value_148']
    v12 = 'trunc'
    v13 = constants['value_150']
    v14 = constants['value_151']
    v15 = constants['value_152']
    v16 = 1e-05
    v17 = True
    v18 = None
    v19 = False
    v20 = 6
    v21 = 0
    v22 = 1
    v23 = -1
    v24 = 2
    v25 = 768
    v26 = 3
    v27 = -2
    v28 = 12
    v29 = clip_ops.to_dtype(state, v20, v19, v19, v18)
    v30 = [v25]
    v31 = clip_ops.layer_norm_default(v29, v30, v15, v14, v16, v17)
    v32 = clip_ops.to_dtype(v31, v20, v19, v19, v18)
    v33 = clip_ops.size_int(v32, v21)
    v34 = clip_ops.NumToTensor_Scalar(v33)
    v35 = clip_ops.size_int(v32, v22)
    v36 = clip_ops.NumToTensor_Scalar(v35)
    v37 = clip_ops.size_int(v32, v24)
    v38 = clip_ops.NumToTensor_Scalar(v37)
    v39 = clip_ops.div_Tensor_mode(v38, v13, rounding_mode=v12)
    v40 = clip_ops.Int_Tensor(v39)
    v41 = clip_ops.size_int(v32, v23)
    v42 = clip_ops.linear_default(v32, v11, v10)
    v43 = [v26, v41]
    v44 = clip_ops.unflatten_int(v42, v23, v43)
    v45 = clip_ops.unsqueeze_default(v44, v21)
    v46 = clip_ops.transpose_int(v45, v21, v27)
    v47 = clip_ops.squeeze_dim(v46, v27)
    v48 = clip_ops.contiguous_default(v47, memory_format=v21)
    v49 = clip_ops.select_int(v48, v21, v21)
    v50 = clip_ops.select_int(v48, v21, v22)
    v51 = clip_ops.select_int(v48, v21, v24)
    v52 = clip_ops.mul_Tensor(v36, v13)
    v53 = clip_ops.Int_Tensor(v52)
    v54 = [v33, v53, v40]
    v55 = clip_ops.view_default(v49, v54)
    v56 = clip_ops.transpose_int(v55, v21, v22)
    v57 = clip_ops.size_int(v50, v21)
    v58 = [v57, v53, v40]
    v59 = clip_ops.view_default(v50, v58)
    v60 = clip_ops.transpose_int(v59, v21, v22)
    v61 = clip_ops.size_int(v51, v21)
    v62 = [v61, v53, v40]
    v63 = clip_ops.view_default(v51, v62)
    v64 = clip_ops.transpose_int(v63, v21, v22)
    v65 = clip_ops.size_int(v60, v22)
    v66 = [v35, v28, v33, v40]
    v67 = clip_ops.view_default(v56, v66)
    v68 = [v35, v28, v65, v40]
    v69 = clip_ops.view_default(v60, v68)
    v70 = clip_ops.view_default(v64, v68)
    v71 = clip_ops.scaled_dot_product_attention_default(v67, v69, v70, v18, v9, v19, scale=v18, enable_gqa=v19)
    v72 = [v24, v21, v22, v26]
    v73 = clip_ops.permute_default(v71, v72)
    v74 = clip_ops.contiguous_default(v73, memory_format=v21)
    v75 = clip_ops.mul_Tensor(v36, v34)
    v76 = clip_ops.Int_Tensor(v75)
    v77 = [v76, v37]
    v78 = clip_ops.view_default(v74, v77)
    v79 = clip_ops.linear_default(v78, v8, v7)
    v80 = clip_ops.size_int(v79, v22)
    v81 = [v33, v35, v80]
    v82 = clip_ops.view_default(v79, v81)
    v83 = clip_ops.add_Tensor(v29, v82, alpha=v22)
    v84 = clip_ops.to_dtype(v83, v20, v19, v19, v18)
    v85 = [v25]
    v86 = clip_ops.layer_norm_default(v84, v85, v6, v5, v16, v17)
    v87 = clip_ops.to_dtype(v86, v20, v19, v19, v18)
    v88 = clip_ops.linear_default(v87, v4, v3)
    v91 = clip_ops.quick_gelu(v88, v2)
    v92 = clip_ops.linear_default(v91, v1, v0)
    v93 = clip_ops.add_Tensor(v84, v92, alpha=v22)
    return v93


def image_01(constants, state):
    v0 = constants['value_125']
    v1 = constants['value_126']
    v2 = constants['value_127']
    v3 = constants['value_128']
    v4 = constants['value_129']
    v5 = constants['value_130']
    v6 = constants['value_131']
    v7 = constants['value_132']
    v8 = constants['value_133']
    v9 = constants['value_134']
    v10 = constants['value_135']
    v11 = constants['value_136']
    v12 = constants['value_139']
    v13 = 0.0
    v14 = 'trunc'
    v15 = constants['value_150']
    v16 = 1e-05
    v17 = True
    v18 = None
    v19 = False
    v20 = 6
    v21 = 0
    v22 = 1
    v23 = -1
    v24 = 2
    v25 = 768
    v26 = 3
    v27 = -2
    v28 = 12
    v29 = clip_ops.to_dtype(state, v20, v19, v19, v18)
    v30 = [v25]
    v31 = clip_ops.layer_norm_default(v29, v30, v11, v10, v16, v17)
    v32 = clip_ops.to_dtype(v31, v20, v19, v19, v18)
    v33 = clip_ops.size_int(v32, v21)
    v34 = clip_ops.NumToTensor_Scalar(v33)
    v35 = clip_ops.size_int(v32, v22)
    v36 = clip_ops.NumToTensor_Scalar(v35)
    v37 = clip_ops.size_int(v32, v24)
    v38 = clip_ops.NumToTensor_Scalar(v37)
    v39 = clip_ops.div_Tensor_mode(v38, v15, rounding_mode=v14)
    v40 = clip_ops.Int_Tensor(v39)
    v41 = clip_ops.size_int(v32, v23)
    v42 = clip_ops.linear_default(v32, v9, v8)
    v43 = [v26, v41]
    v44 = clip_ops.unflatten_int(v42, v23, v43)
    v45 = clip_ops.unsqueeze_default(v44, v21)
    v46 = clip_ops.transpose_int(v45, v21, v27)
    v47 = clip_ops.squeeze_dim(v46, v27)
    v48 = clip_ops.contiguous_default(v47, memory_format=v21)
    v49 = clip_ops.select_int(v48, v21, v21)
    v50 = clip_ops.select_int(v48, v21, v22)
    v51 = clip_ops.select_int(v48, v21, v24)
    v52 = clip_ops.mul_Tensor(v36, v15)
    v53 = clip_ops.Int_Tensor(v52)
    v54 = [v33, v53, v40]
    v55 = clip_ops.view_default(v49, v54)
    v56 = clip_ops.transpose_int(v55, v21, v22)
    v57 = clip_ops.size_int(v50, v21)
    v58 = [v57, v53, v40]
    v59 = clip_ops.view_default(v50, v58)
    v60 = clip_ops.transpose_int(v59, v21, v22)
    v61 = clip_ops.size_int(v51, v21)
    v62 = [v61, v53, v40]
    v63 = clip_ops.view_default(v51, v62)
    v64 = clip_ops.transpose_int(v63, v21, v22)
    v65 = clip_ops.size_int(v60, v22)
    v66 = [v35, v28, v33, v40]
    v67 = clip_ops.view_default(v56, v66)
    v68 = [v35, v28, v65, v40]
    v69 = clip_ops.view_default(v60, v68)
    v70 = clip_ops.view_default(v64, v68)
    v71 = clip_ops.scaled_dot_product_attention_default(v67, v69, v70, v18, v13, v19, scale=v18, enable_gqa=v19)
    v72 = [v24, v21, v22, v26]
    v73 = clip_ops.permute_default(v71, v72)
    v74 = clip_ops.contiguous_default(v73, memory_format=v21)
    v75 = clip_ops.mul_Tensor(v36, v34)
    v76 = clip_ops.Int_Tensor(v75)
    v77 = [v76, v37]
    v78 = clip_ops.view_default(v74, v77)
    v79 = clip_ops.linear_default(v78, v7, v6)
    v80 = clip_ops.size_int(v79, v22)
    v81 = [v33, v35, v80]
    v82 = clip_ops.view_default(v79, v81)
    v83 = clip_ops.add_Tensor(v29, v82, alpha=v22)
    v84 = clip_ops.to_dtype(v83, v20, v19, v19, v18)
    v85 = [v25]
    v86 = clip_ops.layer_norm_default(v84, v85, v5, v4, v16, v17)
    v87 = clip_ops.to_dtype(v86, v20, v19, v19, v18)
    v88 = clip_ops.linear_default(v87, v3, v2)
    v91 = clip_ops.quick_gelu(v88, v12)
    v92 = clip_ops.linear_default(v91, v1, v0)
    v93 = clip_ops.add_Tensor(v84, v92, alpha=v22)
    return v93


def image_02(constants, state):
    v0 = constants['value_113']
    v1 = constants['value_114']
    v2 = constants['value_115']
    v3 = constants['value_116']
    v4 = constants['value_117']
    v5 = constants['value_118']
    v6 = constants['value_119']
    v7 = constants['value_120']
    v8 = constants['value_121']
    v9 = constants['value_122']
    v10 = constants['value_123']
    v11 = constants['value_124']
    v12 = constants['value_139']
    v13 = 0.0
    v14 = 'trunc'
    v15 = constants['value_150']
    v16 = 1e-05
    v17 = True
    v18 = None
    v19 = False
    v20 = 6
    v21 = 0
    v22 = 1
    v23 = -1
    v24 = 2
    v25 = 768
    v26 = 3
    v27 = -2
    v28 = 12
    v29 = clip_ops.to_dtype(state, v20, v19, v19, v18)
    v30 = [v25]
    v31 = clip_ops.layer_norm_default(v29, v30, v11, v10, v16, v17)
    v32 = clip_ops.to_dtype(v31, v20, v19, v19, v18)
    v33 = clip_ops.size_int(v32, v21)
    v34 = clip_ops.NumToTensor_Scalar(v33)
    v35 = clip_ops.size_int(v32, v22)
    v36 = clip_ops.NumToTensor_Scalar(v35)
    v37 = clip_ops.size_int(v32, v24)
    v38 = clip_ops.NumToTensor_Scalar(v37)
    v39 = clip_ops.div_Tensor_mode(v38, v15, rounding_mode=v14)
    v40 = clip_ops.Int_Tensor(v39)
    v41 = clip_ops.size_int(v32, v23)
    v42 = clip_ops.linear_default(v32, v9, v8)
    v43 = [v26, v41]
    v44 = clip_ops.unflatten_int(v42, v23, v43)
    v45 = clip_ops.unsqueeze_default(v44, v21)
    v46 = clip_ops.transpose_int(v45, v21, v27)
    v47 = clip_ops.squeeze_dim(v46, v27)
    v48 = clip_ops.contiguous_default(v47, memory_format=v21)
    v49 = clip_ops.select_int(v48, v21, v21)
    v50 = clip_ops.select_int(v48, v21, v22)
    v51 = clip_ops.select_int(v48, v21, v24)
    v52 = clip_ops.mul_Tensor(v36, v15)
    v53 = clip_ops.Int_Tensor(v52)
    v54 = [v33, v53, v40]
    v55 = clip_ops.view_default(v49, v54)
    v56 = clip_ops.transpose_int(v55, v21, v22)
    v57 = clip_ops.size_int(v50, v21)
    v58 = [v57, v53, v40]
    v59 = clip_ops.view_default(v50, v58)
    v60 = clip_ops.transpose_int(v59, v21, v22)
    v61 = clip_ops.size_int(v51, v21)
    v62 = [v61, v53, v40]
    v63 = clip_ops.view_default(v51, v62)
    v64 = clip_ops.transpose_int(v63, v21, v22)
    v65 = clip_ops.size_int(v60, v22)
    v66 = [v35, v28, v33, v40]
    v67 = clip_ops.view_default(v56, v66)
    v68 = [v35, v28, v65, v40]
    v69 = clip_ops.view_default(v60, v68)
    v70 = clip_ops.view_default(v64, v68)
    v71 = clip_ops.scaled_dot_product_attention_default(v67, v69, v70, v18, v13, v19, scale=v18, enable_gqa=v19)
    v72 = [v24, v21, v22, v26]
    v73 = clip_ops.permute_default(v71, v72)
    v74 = clip_ops.contiguous_default(v73, memory_format=v21)
    v75 = clip_ops.mul_Tensor(v36, v34)
    v76 = clip_ops.Int_Tensor(v75)
    v77 = [v76, v37]
    v78 = clip_ops.view_default(v74, v77)
    v79 = clip_ops.linear_default(v78, v7, v6)
    v80 = clip_ops.size_int(v79, v22)
    v81 = [v33, v35, v80]
    v82 = clip_ops.view_default(v79, v81)
    v83 = clip_ops.add_Tensor(v29, v82, alpha=v22)
    v84 = clip_ops.to_dtype(v83, v20, v19, v19, v18)
    v85 = [v25]
    v86 = clip_ops.layer_norm_default(v84, v85, v5, v4, v16, v17)
    v87 = clip_ops.to_dtype(v86, v20, v19, v19, v18)
    v88 = clip_ops.linear_default(v87, v3, v2)
    v91 = clip_ops.quick_gelu(v88, v12)
    v92 = clip_ops.linear_default(v91, v1, v0)
    v93 = clip_ops.add_Tensor(v84, v92, alpha=v22)
    return v93


def image_03(constants, state):
    v0 = constants['value_101']
    v1 = constants['value_102']
    v2 = constants['value_103']
    v3 = constants['value_104']
    v4 = constants['value_105']
    v5 = constants['value_106']
    v6 = constants['value_107']
    v7 = constants['value_108']
    v8 = constants['value_109']
    v9 = constants['value_110']
    v10 = constants['value_111']
    v11 = constants['value_112']
    v12 = constants['value_139']
    v13 = 0.0
    v14 = 'trunc'
    v15 = constants['value_150']
    v16 = 1e-05
    v17 = True
    v18 = None
    v19 = False
    v20 = 6
    v21 = 0
    v22 = 1
    v23 = -1
    v24 = 2
    v25 = 768
    v26 = 3
    v27 = -2
    v28 = 12
    v29 = clip_ops.to_dtype(state, v20, v19, v19, v18)
    v30 = [v25]
    v31 = clip_ops.layer_norm_default(v29, v30, v11, v10, v16, v17)
    v32 = clip_ops.to_dtype(v31, v20, v19, v19, v18)
    v33 = clip_ops.size_int(v32, v21)
    v34 = clip_ops.NumToTensor_Scalar(v33)
    v35 = clip_ops.size_int(v32, v22)
    v36 = clip_ops.NumToTensor_Scalar(v35)
    v37 = clip_ops.size_int(v32, v24)
    v38 = clip_ops.NumToTensor_Scalar(v37)
    v39 = clip_ops.div_Tensor_mode(v38, v15, rounding_mode=v14)
    v40 = clip_ops.Int_Tensor(v39)
    v41 = clip_ops.size_int(v32, v23)
    v42 = clip_ops.linear_default(v32, v9, v8)
    v43 = [v26, v41]
    v44 = clip_ops.unflatten_int(v42, v23, v43)
    v45 = clip_ops.unsqueeze_default(v44, v21)
    v46 = clip_ops.transpose_int(v45, v21, v27)
    v47 = clip_ops.squeeze_dim(v46, v27)
    v48 = clip_ops.contiguous_default(v47, memory_format=v21)
    v49 = clip_ops.select_int(v48, v21, v21)
    v50 = clip_ops.select_int(v48, v21, v22)
    v51 = clip_ops.select_int(v48, v21, v24)
    v52 = clip_ops.mul_Tensor(v36, v15)
    v53 = clip_ops.Int_Tensor(v52)
    v54 = [v33, v53, v40]
    v55 = clip_ops.view_default(v49, v54)
    v56 = clip_ops.transpose_int(v55, v21, v22)
    v57 = clip_ops.size_int(v50, v21)
    v58 = [v57, v53, v40]
    v59 = clip_ops.view_default(v50, v58)
    v60 = clip_ops.transpose_int(v59, v21, v22)
    v61 = clip_ops.size_int(v51, v21)
    v62 = [v61, v53, v40]
    v63 = clip_ops.view_default(v51, v62)
    v64 = clip_ops.transpose_int(v63, v21, v22)
    v65 = clip_ops.size_int(v60, v22)
    v66 = [v35, v28, v33, v40]
    v67 = clip_ops.view_default(v56, v66)
    v68 = [v35, v28, v65, v40]
    v69 = clip_ops.view_default(v60, v68)
    v70 = clip_ops.view_default(v64, v68)
    v71 = clip_ops.scaled_dot_product_attention_default(v67, v69, v70, v18, v13, v19, scale=v18, enable_gqa=v19)
    v72 = [v24, v21, v22, v26]
    v73 = clip_ops.permute_default(v71, v72)
    v74 = clip_ops.contiguous_default(v73, memory_format=v21)
    v75 = clip_ops.mul_Tensor(v36, v34)
    v76 = clip_ops.Int_Tensor(v75)
    v77 = [v76, v37]
    v78 = clip_ops.view_default(v74, v77)
    v79 = clip_ops.linear_default(v78, v7, v6)
    v80 = clip_ops.size_int(v79, v22)
    v81 = [v33, v35, v80]
    v82 = clip_ops.view_default(v79, v81)
    v83 = clip_ops.add_Tensor(v29, v82, alpha=v22)
    v84 = clip_ops.to_dtype(v83, v20, v19, v19, v18)
    v85 = [v25]
    v86 = clip_ops.layer_norm_default(v84, v85, v5, v4, v16, v17)
    v87 = clip_ops.to_dtype(v86, v20, v19, v19, v18)
    v88 = clip_ops.linear_default(v87, v3, v2)
    v91 = clip_ops.quick_gelu(v88, v12)
    v92 = clip_ops.linear_default(v91, v1, v0)
    v93 = clip_ops.add_Tensor(v84, v92, alpha=v22)
    return v93


def image_04(constants, state):
    v0 = constants['value_89']
    v1 = constants['value_90']
    v2 = constants['value_91']
    v3 = constants['value_92']
    v4 = constants['value_93']
    v5 = constants['value_94']
    v6 = constants['value_95']
    v7 = constants['value_96']
    v8 = constants['value_97']
    v9 = constants['value_98']
    v10 = constants['value_99']
    v11 = constants['value_100']
    v12 = constants['value_139']
    v13 = 0.0
    v14 = 'trunc'
    v15 = constants['value_150']
    v16 = 1e-05
    v17 = True
    v18 = None
    v19 = False
    v20 = 6
    v21 = 0
    v22 = 1
    v23 = -1
    v24 = 2
    v25 = 768
    v26 = 3
    v27 = -2
    v28 = 12
    v29 = clip_ops.to_dtype(state, v20, v19, v19, v18)
    v30 = [v25]
    v31 = clip_ops.layer_norm_default(v29, v30, v11, v10, v16, v17)
    v32 = clip_ops.to_dtype(v31, v20, v19, v19, v18)
    v33 = clip_ops.size_int(v32, v21)
    v34 = clip_ops.NumToTensor_Scalar(v33)
    v35 = clip_ops.size_int(v32, v22)
    v36 = clip_ops.NumToTensor_Scalar(v35)
    v37 = clip_ops.size_int(v32, v24)
    v38 = clip_ops.NumToTensor_Scalar(v37)
    v39 = clip_ops.div_Tensor_mode(v38, v15, rounding_mode=v14)
    v40 = clip_ops.Int_Tensor(v39)
    v41 = clip_ops.size_int(v32, v23)
    v42 = clip_ops.linear_default(v32, v9, v8)
    v43 = [v26, v41]
    v44 = clip_ops.unflatten_int(v42, v23, v43)
    v45 = clip_ops.unsqueeze_default(v44, v21)
    v46 = clip_ops.transpose_int(v45, v21, v27)
    v47 = clip_ops.squeeze_dim(v46, v27)
    v48 = clip_ops.contiguous_default(v47, memory_format=v21)
    v49 = clip_ops.select_int(v48, v21, v21)
    v50 = clip_ops.select_int(v48, v21, v22)
    v51 = clip_ops.select_int(v48, v21, v24)
    v52 = clip_ops.mul_Tensor(v36, v15)
    v53 = clip_ops.Int_Tensor(v52)
    v54 = [v33, v53, v40]
    v55 = clip_ops.view_default(v49, v54)
    v56 = clip_ops.transpose_int(v55, v21, v22)
    v57 = clip_ops.size_int(v50, v21)
    v58 = [v57, v53, v40]
    v59 = clip_ops.view_default(v50, v58)
    v60 = clip_ops.transpose_int(v59, v21, v22)
    v61 = clip_ops.size_int(v51, v21)
    v62 = [v61, v53, v40]
    v63 = clip_ops.view_default(v51, v62)
    v64 = clip_ops.transpose_int(v63, v21, v22)
    v65 = clip_ops.size_int(v60, v22)
    v66 = [v35, v28, v33, v40]
    v67 = clip_ops.view_default(v56, v66)
    v68 = [v35, v28, v65, v40]
    v69 = clip_ops.view_default(v60, v68)
    v70 = clip_ops.view_default(v64, v68)
    v71 = clip_ops.scaled_dot_product_attention_default(v67, v69, v70, v18, v13, v19, scale=v18, enable_gqa=v19)
    v72 = [v24, v21, v22, v26]
    v73 = clip_ops.permute_default(v71, v72)
    v74 = clip_ops.contiguous_default(v73, memory_format=v21)
    v75 = clip_ops.mul_Tensor(v36, v34)
    v76 = clip_ops.Int_Tensor(v75)
    v77 = [v76, v37]
    v78 = clip_ops.view_default(v74, v77)
    v79 = clip_ops.linear_default(v78, v7, v6)
    v80 = clip_ops.size_int(v79, v22)
    v81 = [v33, v35, v80]
    v82 = clip_ops.view_default(v79, v81)
    v83 = clip_ops.add_Tensor(v29, v82, alpha=v22)
    v84 = clip_ops.to_dtype(v83, v20, v19, v19, v18)
    v85 = [v25]
    v86 = clip_ops.layer_norm_default(v84, v85, v5, v4, v16, v17)
    v87 = clip_ops.to_dtype(v86, v20, v19, v19, v18)
    v88 = clip_ops.linear_default(v87, v3, v2)
    v91 = clip_ops.quick_gelu(v88, v12)
    v92 = clip_ops.linear_default(v91, v1, v0)
    v93 = clip_ops.add_Tensor(v84, v92, alpha=v22)
    return v93


def image_05(constants, state):
    v0 = constants['value_77']
    v1 = constants['value_78']
    v2 = constants['value_79']
    v3 = constants['value_80']
    v4 = constants['value_81']
    v5 = constants['value_82']
    v6 = constants['value_83']
    v7 = constants['value_84']
    v8 = constants['value_85']
    v9 = constants['value_86']
    v10 = constants['value_87']
    v11 = constants['value_88']
    v12 = constants['value_139']
    v13 = 0.0
    v14 = 'trunc'
    v15 = constants['value_150']
    v16 = 1e-05
    v17 = True
    v18 = None
    v19 = False
    v20 = 6
    v21 = 0
    v22 = 1
    v23 = -1
    v24 = 2
    v25 = 768
    v26 = 3
    v27 = -2
    v28 = 12
    v29 = clip_ops.to_dtype(state, v20, v19, v19, v18)
    v30 = [v25]
    v31 = clip_ops.layer_norm_default(v29, v30, v11, v10, v16, v17)
    v32 = clip_ops.to_dtype(v31, v20, v19, v19, v18)
    v33 = clip_ops.size_int(v32, v21)
    v34 = clip_ops.NumToTensor_Scalar(v33)
    v35 = clip_ops.size_int(v32, v22)
    v36 = clip_ops.NumToTensor_Scalar(v35)
    v37 = clip_ops.size_int(v32, v24)
    v38 = clip_ops.NumToTensor_Scalar(v37)
    v39 = clip_ops.div_Tensor_mode(v38, v15, rounding_mode=v14)
    v40 = clip_ops.Int_Tensor(v39)
    v41 = clip_ops.size_int(v32, v23)
    v42 = clip_ops.linear_default(v32, v9, v8)
    v43 = [v26, v41]
    v44 = clip_ops.unflatten_int(v42, v23, v43)
    v45 = clip_ops.unsqueeze_default(v44, v21)
    v46 = clip_ops.transpose_int(v45, v21, v27)
    v47 = clip_ops.squeeze_dim(v46, v27)
    v48 = clip_ops.contiguous_default(v47, memory_format=v21)
    v49 = clip_ops.select_int(v48, v21, v21)
    v50 = clip_ops.select_int(v48, v21, v22)
    v51 = clip_ops.select_int(v48, v21, v24)
    v52 = clip_ops.mul_Tensor(v36, v15)
    v53 = clip_ops.Int_Tensor(v52)
    v54 = [v33, v53, v40]
    v55 = clip_ops.view_default(v49, v54)
    v56 = clip_ops.transpose_int(v55, v21, v22)
    v57 = clip_ops.size_int(v50, v21)
    v58 = [v57, v53, v40]
    v59 = clip_ops.view_default(v50, v58)
    v60 = clip_ops.transpose_int(v59, v21, v22)
    v61 = clip_ops.size_int(v51, v21)
    v62 = [v61, v53, v40]
    v63 = clip_ops.view_default(v51, v62)
    v64 = clip_ops.transpose_int(v63, v21, v22)
    v65 = clip_ops.size_int(v60, v22)
    v66 = [v35, v28, v33, v40]
    v67 = clip_ops.view_default(v56, v66)
    v68 = [v35, v28, v65, v40]
    v69 = clip_ops.view_default(v60, v68)
    v70 = clip_ops.view_default(v64, v68)
    v71 = clip_ops.scaled_dot_product_attention_default(v67, v69, v70, v18, v13, v19, scale=v18, enable_gqa=v19)
    v72 = [v24, v21, v22, v26]
    v73 = clip_ops.permute_default(v71, v72)
    v74 = clip_ops.contiguous_default(v73, memory_format=v21)
    v75 = clip_ops.mul_Tensor(v36, v34)
    v76 = clip_ops.Int_Tensor(v75)
    v77 = [v76, v37]
    v78 = clip_ops.view_default(v74, v77)
    v79 = clip_ops.linear_default(v78, v7, v6)
    v80 = clip_ops.size_int(v79, v22)
    v81 = [v33, v35, v80]
    v82 = clip_ops.view_default(v79, v81)
    v83 = clip_ops.add_Tensor(v29, v82, alpha=v22)
    v84 = clip_ops.to_dtype(v83, v20, v19, v19, v18)
    v85 = [v25]
    v86 = clip_ops.layer_norm_default(v84, v85, v5, v4, v16, v17)
    v87 = clip_ops.to_dtype(v86, v20, v19, v19, v18)
    v88 = clip_ops.linear_default(v87, v3, v2)
    v91 = clip_ops.quick_gelu(v88, v12)
    v92 = clip_ops.linear_default(v91, v1, v0)
    v93 = clip_ops.add_Tensor(v84, v92, alpha=v22)
    return v93


def image_06(constants, state):
    v0 = constants['value_65']
    v1 = constants['value_66']
    v2 = constants['value_67']
    v3 = constants['value_68']
    v4 = constants['value_69']
    v5 = constants['value_70']
    v6 = constants['value_71']
    v7 = constants['value_72']
    v8 = constants['value_73']
    v9 = constants['value_74']
    v10 = constants['value_75']
    v11 = constants['value_76']
    v12 = constants['value_139']
    v13 = 0.0
    v14 = 'trunc'
    v15 = constants['value_150']
    v16 = 1e-05
    v17 = True
    v18 = None
    v19 = False
    v20 = 6
    v21 = 0
    v22 = 1
    v23 = -1
    v24 = 2
    v25 = 768
    v26 = 3
    v27 = -2
    v28 = 12
    v29 = clip_ops.to_dtype(state, v20, v19, v19, v18)
    v30 = [v25]
    v31 = clip_ops.layer_norm_default(v29, v30, v11, v10, v16, v17)
    v32 = clip_ops.to_dtype(v31, v20, v19, v19, v18)
    v33 = clip_ops.size_int(v32, v21)
    v34 = clip_ops.NumToTensor_Scalar(v33)
    v35 = clip_ops.size_int(v32, v22)
    v36 = clip_ops.NumToTensor_Scalar(v35)
    v37 = clip_ops.size_int(v32, v24)
    v38 = clip_ops.NumToTensor_Scalar(v37)
    v39 = clip_ops.div_Tensor_mode(v38, v15, rounding_mode=v14)
    v40 = clip_ops.Int_Tensor(v39)
    v41 = clip_ops.size_int(v32, v23)
    v42 = clip_ops.linear_default(v32, v9, v8)
    v43 = [v26, v41]
    v44 = clip_ops.unflatten_int(v42, v23, v43)
    v45 = clip_ops.unsqueeze_default(v44, v21)
    v46 = clip_ops.transpose_int(v45, v21, v27)
    v47 = clip_ops.squeeze_dim(v46, v27)
    v48 = clip_ops.contiguous_default(v47, memory_format=v21)
    v49 = clip_ops.select_int(v48, v21, v21)
    v50 = clip_ops.select_int(v48, v21, v22)
    v51 = clip_ops.select_int(v48, v21, v24)
    v52 = clip_ops.mul_Tensor(v36, v15)
    v53 = clip_ops.Int_Tensor(v52)
    v54 = [v33, v53, v40]
    v55 = clip_ops.view_default(v49, v54)
    v56 = clip_ops.transpose_int(v55, v21, v22)
    v57 = clip_ops.size_int(v50, v21)
    v58 = [v57, v53, v40]
    v59 = clip_ops.view_default(v50, v58)
    v60 = clip_ops.transpose_int(v59, v21, v22)
    v61 = clip_ops.size_int(v51, v21)
    v62 = [v61, v53, v40]
    v63 = clip_ops.view_default(v51, v62)
    v64 = clip_ops.transpose_int(v63, v21, v22)
    v65 = clip_ops.size_int(v60, v22)
    v66 = [v35, v28, v33, v40]
    v67 = clip_ops.view_default(v56, v66)
    v68 = [v35, v28, v65, v40]
    v69 = clip_ops.view_default(v60, v68)
    v70 = clip_ops.view_default(v64, v68)
    v71 = clip_ops.scaled_dot_product_attention_default(v67, v69, v70, v18, v13, v19, scale=v18, enable_gqa=v19)
    v72 = [v24, v21, v22, v26]
    v73 = clip_ops.permute_default(v71, v72)
    v74 = clip_ops.contiguous_default(v73, memory_format=v21)
    v75 = clip_ops.mul_Tensor(v36, v34)
    v76 = clip_ops.Int_Tensor(v75)
    v77 = [v76, v37]
    v78 = clip_ops.view_default(v74, v77)
    v79 = clip_ops.linear_default(v78, v7, v6)
    v80 = clip_ops.size_int(v79, v22)
    v81 = [v33, v35, v80]
    v82 = clip_ops.view_default(v79, v81)
    v83 = clip_ops.add_Tensor(v29, v82, alpha=v22)
    v84 = clip_ops.to_dtype(v83, v20, v19, v19, v18)
    v85 = [v25]
    v86 = clip_ops.layer_norm_default(v84, v85, v5, v4, v16, v17)
    v87 = clip_ops.to_dtype(v86, v20, v19, v19, v18)
    v88 = clip_ops.linear_default(v87, v3, v2)
    v91 = clip_ops.quick_gelu(v88, v12)
    v92 = clip_ops.linear_default(v91, v1, v0)
    v93 = clip_ops.add_Tensor(v84, v92, alpha=v22)
    return v93


def image_07(constants, state):
    v0 = constants['value_53']
    v1 = constants['value_54']
    v2 = constants['value_55']
    v3 = constants['value_56']
    v4 = constants['value_57']
    v5 = constants['value_58']
    v6 = constants['value_59']
    v7 = constants['value_60']
    v8 = constants['value_61']
    v9 = constants['value_62']
    v10 = constants['value_63']
    v11 = constants['value_64']
    v12 = constants['value_139']
    v13 = 0.0
    v14 = 'trunc'
    v15 = constants['value_150']
    v16 = 1e-05
    v17 = True
    v18 = None
    v19 = False
    v20 = 6
    v21 = 0
    v22 = 1
    v23 = -1
    v24 = 2
    v25 = 768
    v26 = 3
    v27 = -2
    v28 = 12
    v29 = clip_ops.to_dtype(state, v20, v19, v19, v18)
    v30 = [v25]
    v31 = clip_ops.layer_norm_default(v29, v30, v11, v10, v16, v17)
    v32 = clip_ops.to_dtype(v31, v20, v19, v19, v18)
    v33 = clip_ops.size_int(v32, v21)
    v34 = clip_ops.NumToTensor_Scalar(v33)
    v35 = clip_ops.size_int(v32, v22)
    v36 = clip_ops.NumToTensor_Scalar(v35)
    v37 = clip_ops.size_int(v32, v24)
    v38 = clip_ops.NumToTensor_Scalar(v37)
    v39 = clip_ops.div_Tensor_mode(v38, v15, rounding_mode=v14)
    v40 = clip_ops.Int_Tensor(v39)
    v41 = clip_ops.size_int(v32, v23)
    v42 = clip_ops.linear_default(v32, v9, v8)
    v43 = [v26, v41]
    v44 = clip_ops.unflatten_int(v42, v23, v43)
    v45 = clip_ops.unsqueeze_default(v44, v21)
    v46 = clip_ops.transpose_int(v45, v21, v27)
    v47 = clip_ops.squeeze_dim(v46, v27)
    v48 = clip_ops.contiguous_default(v47, memory_format=v21)
    v49 = clip_ops.select_int(v48, v21, v21)
    v50 = clip_ops.select_int(v48, v21, v22)
    v51 = clip_ops.select_int(v48, v21, v24)
    v52 = clip_ops.mul_Tensor(v36, v15)
    v53 = clip_ops.Int_Tensor(v52)
    v54 = [v33, v53, v40]
    v55 = clip_ops.view_default(v49, v54)
    v56 = clip_ops.transpose_int(v55, v21, v22)
    v57 = clip_ops.size_int(v50, v21)
    v58 = [v57, v53, v40]
    v59 = clip_ops.view_default(v50, v58)
    v60 = clip_ops.transpose_int(v59, v21, v22)
    v61 = clip_ops.size_int(v51, v21)
    v62 = [v61, v53, v40]
    v63 = clip_ops.view_default(v51, v62)
    v64 = clip_ops.transpose_int(v63, v21, v22)
    v65 = clip_ops.size_int(v60, v22)
    v66 = [v35, v28, v33, v40]
    v67 = clip_ops.view_default(v56, v66)
    v68 = [v35, v28, v65, v40]
    v69 = clip_ops.view_default(v60, v68)
    v70 = clip_ops.view_default(v64, v68)
    v71 = clip_ops.scaled_dot_product_attention_default(v67, v69, v70, v18, v13, v19, scale=v18, enable_gqa=v19)
    v72 = [v24, v21, v22, v26]
    v73 = clip_ops.permute_default(v71, v72)
    v74 = clip_ops.contiguous_default(v73, memory_format=v21)
    v75 = clip_ops.mul_Tensor(v36, v34)
    v76 = clip_ops.Int_Tensor(v75)
    v77 = [v76, v37]
    v78 = clip_ops.view_default(v74, v77)
    v79 = clip_ops.linear_default(v78, v7, v6)
    v80 = clip_ops.size_int(v79, v22)
    v81 = [v33, v35, v80]
    v82 = clip_ops.view_default(v79, v81)
    v83 = clip_ops.add_Tensor(v29, v82, alpha=v22)
    v84 = clip_ops.to_dtype(v83, v20, v19, v19, v18)
    v85 = [v25]
    v86 = clip_ops.layer_norm_default(v84, v85, v5, v4, v16, v17)
    v87 = clip_ops.to_dtype(v86, v20, v19, v19, v18)
    v88 = clip_ops.linear_default(v87, v3, v2)
    v91 = clip_ops.quick_gelu(v88, v12)
    v92 = clip_ops.linear_default(v91, v1, v0)
    v93 = clip_ops.add_Tensor(v84, v92, alpha=v22)
    return v93


def image_08(constants, state):
    v0 = constants['value_41']
    v1 = constants['value_42']
    v2 = constants['value_43']
    v3 = constants['value_44']
    v4 = constants['value_45']
    v5 = constants['value_46']
    v6 = constants['value_47']
    v7 = constants['value_48']
    v8 = constants['value_49']
    v9 = constants['value_50']
    v10 = constants['value_51']
    v11 = constants['value_52']
    v12 = constants['value_139']
    v13 = 0.0
    v14 = 'trunc'
    v15 = constants['value_150']
    v16 = 1e-05
    v17 = True
    v18 = None
    v19 = False
    v20 = 6
    v21 = 0
    v22 = 1
    v23 = -1
    v24 = 2
    v25 = 768
    v26 = 3
    v27 = -2
    v28 = 12
    v29 = clip_ops.to_dtype(state, v20, v19, v19, v18)
    v30 = [v25]
    v31 = clip_ops.layer_norm_default(v29, v30, v11, v10, v16, v17)
    v32 = clip_ops.to_dtype(v31, v20, v19, v19, v18)
    v33 = clip_ops.size_int(v32, v21)
    v34 = clip_ops.NumToTensor_Scalar(v33)
    v35 = clip_ops.size_int(v32, v22)
    v36 = clip_ops.NumToTensor_Scalar(v35)
    v37 = clip_ops.size_int(v32, v24)
    v38 = clip_ops.NumToTensor_Scalar(v37)
    v39 = clip_ops.div_Tensor_mode(v38, v15, rounding_mode=v14)
    v40 = clip_ops.Int_Tensor(v39)
    v41 = clip_ops.size_int(v32, v23)
    v42 = clip_ops.linear_default(v32, v9, v8)
    v43 = [v26, v41]
    v44 = clip_ops.unflatten_int(v42, v23, v43)
    v45 = clip_ops.unsqueeze_default(v44, v21)
    v46 = clip_ops.transpose_int(v45, v21, v27)
    v47 = clip_ops.squeeze_dim(v46, v27)
    v48 = clip_ops.contiguous_default(v47, memory_format=v21)
    v49 = clip_ops.select_int(v48, v21, v21)
    v50 = clip_ops.select_int(v48, v21, v22)
    v51 = clip_ops.select_int(v48, v21, v24)
    v52 = clip_ops.mul_Tensor(v36, v15)
    v53 = clip_ops.Int_Tensor(v52)
    v54 = [v33, v53, v40]
    v55 = clip_ops.view_default(v49, v54)
    v56 = clip_ops.transpose_int(v55, v21, v22)
    v57 = clip_ops.size_int(v50, v21)
    v58 = [v57, v53, v40]
    v59 = clip_ops.view_default(v50, v58)
    v60 = clip_ops.transpose_int(v59, v21, v22)
    v61 = clip_ops.size_int(v51, v21)
    v62 = [v61, v53, v40]
    v63 = clip_ops.view_default(v51, v62)
    v64 = clip_ops.transpose_int(v63, v21, v22)
    v65 = clip_ops.size_int(v60, v22)
    v66 = [v35, v28, v33, v40]
    v67 = clip_ops.view_default(v56, v66)
    v68 = [v35, v28, v65, v40]
    v69 = clip_ops.view_default(v60, v68)
    v70 = clip_ops.view_default(v64, v68)
    v71 = clip_ops.scaled_dot_product_attention_default(v67, v69, v70, v18, v13, v19, scale=v18, enable_gqa=v19)
    v72 = [v24, v21, v22, v26]
    v73 = clip_ops.permute_default(v71, v72)
    v74 = clip_ops.contiguous_default(v73, memory_format=v21)
    v75 = clip_ops.mul_Tensor(v36, v34)
    v76 = clip_ops.Int_Tensor(v75)
    v77 = [v76, v37]
    v78 = clip_ops.view_default(v74, v77)
    v79 = clip_ops.linear_default(v78, v7, v6)
    v80 = clip_ops.size_int(v79, v22)
    v81 = [v33, v35, v80]
    v82 = clip_ops.view_default(v79, v81)
    v83 = clip_ops.add_Tensor(v29, v82, alpha=v22)
    v84 = clip_ops.to_dtype(v83, v20, v19, v19, v18)
    v85 = [v25]
    v86 = clip_ops.layer_norm_default(v84, v85, v5, v4, v16, v17)
    v87 = clip_ops.to_dtype(v86, v20, v19, v19, v18)
    v88 = clip_ops.linear_default(v87, v3, v2)
    v91 = clip_ops.quick_gelu(v88, v12)
    v92 = clip_ops.linear_default(v91, v1, v0)
    v93 = clip_ops.add_Tensor(v84, v92, alpha=v22)
    return v93


def image_09(constants, state):
    v0 = constants['value_29']
    v1 = constants['value_30']
    v2 = constants['value_31']
    v3 = constants['value_32']
    v4 = constants['value_33']
    v5 = constants['value_34']
    v6 = constants['value_35']
    v7 = constants['value_36']
    v8 = constants['value_37']
    v9 = constants['value_38']
    v10 = constants['value_39']
    v11 = constants['value_40']
    v12 = constants['value_139']
    v13 = 0.0
    v14 = 'trunc'
    v15 = constants['value_150']
    v16 = 1e-05
    v17 = True
    v18 = None
    v19 = False
    v20 = 6
    v21 = 0
    v22 = 1
    v23 = -1
    v24 = 2
    v25 = 768
    v26 = 3
    v27 = -2
    v28 = 12
    v29 = clip_ops.to_dtype(state, v20, v19, v19, v18)
    v30 = [v25]
    v31 = clip_ops.layer_norm_default(v29, v30, v11, v10, v16, v17)
    v32 = clip_ops.to_dtype(v31, v20, v19, v19, v18)
    v33 = clip_ops.size_int(v32, v21)
    v34 = clip_ops.NumToTensor_Scalar(v33)
    v35 = clip_ops.size_int(v32, v22)
    v36 = clip_ops.NumToTensor_Scalar(v35)
    v37 = clip_ops.size_int(v32, v24)
    v38 = clip_ops.NumToTensor_Scalar(v37)
    v39 = clip_ops.div_Tensor_mode(v38, v15, rounding_mode=v14)
    v40 = clip_ops.Int_Tensor(v39)
    v41 = clip_ops.size_int(v32, v23)
    v42 = clip_ops.linear_default(v32, v9, v8)
    v43 = [v26, v41]
    v44 = clip_ops.unflatten_int(v42, v23, v43)
    v45 = clip_ops.unsqueeze_default(v44, v21)
    v46 = clip_ops.transpose_int(v45, v21, v27)
    v47 = clip_ops.squeeze_dim(v46, v27)
    v48 = clip_ops.contiguous_default(v47, memory_format=v21)
    v49 = clip_ops.select_int(v48, v21, v21)
    v50 = clip_ops.select_int(v48, v21, v22)
    v51 = clip_ops.select_int(v48, v21, v24)
    v52 = clip_ops.mul_Tensor(v36, v15)
    v53 = clip_ops.Int_Tensor(v52)
    v54 = [v33, v53, v40]
    v55 = clip_ops.view_default(v49, v54)
    v56 = clip_ops.transpose_int(v55, v21, v22)
    v57 = clip_ops.size_int(v50, v21)
    v58 = [v57, v53, v40]
    v59 = clip_ops.view_default(v50, v58)
    v60 = clip_ops.transpose_int(v59, v21, v22)
    v61 = clip_ops.size_int(v51, v21)
    v62 = [v61, v53, v40]
    v63 = clip_ops.view_default(v51, v62)
    v64 = clip_ops.transpose_int(v63, v21, v22)
    v65 = clip_ops.size_int(v60, v22)
    v66 = [v35, v28, v33, v40]
    v67 = clip_ops.view_default(v56, v66)
    v68 = [v35, v28, v65, v40]
    v69 = clip_ops.view_default(v60, v68)
    v70 = clip_ops.view_default(v64, v68)
    v71 = clip_ops.scaled_dot_product_attention_default(v67, v69, v70, v18, v13, v19, scale=v18, enable_gqa=v19)
    v72 = [v24, v21, v22, v26]
    v73 = clip_ops.permute_default(v71, v72)
    v74 = clip_ops.contiguous_default(v73, memory_format=v21)
    v75 = clip_ops.mul_Tensor(v36, v34)
    v76 = clip_ops.Int_Tensor(v75)
    v77 = [v76, v37]
    v78 = clip_ops.view_default(v74, v77)
    v79 = clip_ops.linear_default(v78, v7, v6)
    v80 = clip_ops.size_int(v79, v22)
    v81 = [v33, v35, v80]
    v82 = clip_ops.view_default(v79, v81)
    v83 = clip_ops.add_Tensor(v29, v82, alpha=v22)
    v84 = clip_ops.to_dtype(v83, v20, v19, v19, v18)
    v85 = [v25]
    v86 = clip_ops.layer_norm_default(v84, v85, v5, v4, v16, v17)
    v87 = clip_ops.to_dtype(v86, v20, v19, v19, v18)
    v88 = clip_ops.linear_default(v87, v3, v2)
    v91 = clip_ops.quick_gelu(v88, v12)
    v92 = clip_ops.linear_default(v91, v1, v0)
    v93 = clip_ops.add_Tensor(v84, v92, alpha=v22)
    return v93


def image_10(constants, state):
    v0 = constants['value_17']
    v1 = constants['value_18']
    v2 = constants['value_19']
    v3 = constants['value_20']
    v4 = constants['value_21']
    v5 = constants['value_22']
    v6 = constants['value_23']
    v7 = constants['value_24']
    v8 = constants['value_25']
    v9 = constants['value_26']
    v10 = constants['value_27']
    v11 = constants['value_28']
    v12 = constants['value_139']
    v13 = 0.0
    v14 = 'trunc'
    v15 = constants['value_150']
    v16 = 1e-05
    v17 = True
    v18 = None
    v19 = False
    v20 = 6
    v21 = 0
    v22 = 1
    v23 = -1
    v24 = 2
    v25 = 768
    v26 = 3
    v27 = -2
    v28 = 12
    v29 = clip_ops.to_dtype(state, v20, v19, v19, v18)
    v30 = [v25]
    v31 = clip_ops.layer_norm_default(v29, v30, v11, v10, v16, v17)
    v32 = clip_ops.to_dtype(v31, v20, v19, v19, v18)
    v33 = clip_ops.size_int(v32, v21)
    v34 = clip_ops.NumToTensor_Scalar(v33)
    v35 = clip_ops.size_int(v32, v22)
    v36 = clip_ops.NumToTensor_Scalar(v35)
    v37 = clip_ops.size_int(v32, v24)
    v38 = clip_ops.NumToTensor_Scalar(v37)
    v39 = clip_ops.div_Tensor_mode(v38, v15, rounding_mode=v14)
    v40 = clip_ops.Int_Tensor(v39)
    v41 = clip_ops.size_int(v32, v23)
    v42 = clip_ops.linear_default(v32, v9, v8)
    v43 = [v26, v41]
    v44 = clip_ops.unflatten_int(v42, v23, v43)
    v45 = clip_ops.unsqueeze_default(v44, v21)
    v46 = clip_ops.transpose_int(v45, v21, v27)
    v47 = clip_ops.squeeze_dim(v46, v27)
    v48 = clip_ops.contiguous_default(v47, memory_format=v21)
    v49 = clip_ops.select_int(v48, v21, v21)
    v50 = clip_ops.select_int(v48, v21, v22)
    v51 = clip_ops.select_int(v48, v21, v24)
    v52 = clip_ops.mul_Tensor(v36, v15)
    v53 = clip_ops.Int_Tensor(v52)
    v54 = [v33, v53, v40]
    v55 = clip_ops.view_default(v49, v54)
    v56 = clip_ops.transpose_int(v55, v21, v22)
    v57 = clip_ops.size_int(v50, v21)
    v58 = [v57, v53, v40]
    v59 = clip_ops.view_default(v50, v58)
    v60 = clip_ops.transpose_int(v59, v21, v22)
    v61 = clip_ops.size_int(v51, v21)
    v62 = [v61, v53, v40]
    v63 = clip_ops.view_default(v51, v62)
    v64 = clip_ops.transpose_int(v63, v21, v22)
    v65 = clip_ops.size_int(v60, v22)
    v66 = [v35, v28, v33, v40]
    v67 = clip_ops.view_default(v56, v66)
    v68 = [v35, v28, v65, v40]
    v69 = clip_ops.view_default(v60, v68)
    v70 = clip_ops.view_default(v64, v68)
    v71 = clip_ops.scaled_dot_product_attention_default(v67, v69, v70, v18, v13, v19, scale=v18, enable_gqa=v19)
    v72 = [v24, v21, v22, v26]
    v73 = clip_ops.permute_default(v71, v72)
    v74 = clip_ops.contiguous_default(v73, memory_format=v21)
    v75 = clip_ops.mul_Tensor(v36, v34)
    v76 = clip_ops.Int_Tensor(v75)
    v77 = [v76, v37]
    v78 = clip_ops.view_default(v74, v77)
    v79 = clip_ops.linear_default(v78, v7, v6)
    v80 = clip_ops.size_int(v79, v22)
    v81 = [v33, v35, v80]
    v82 = clip_ops.view_default(v79, v81)
    v83 = clip_ops.add_Tensor(v29, v82, alpha=v22)
    v84 = clip_ops.to_dtype(v83, v20, v19, v19, v18)
    v85 = [v25]
    v86 = clip_ops.layer_norm_default(v84, v85, v5, v4, v16, v17)
    v87 = clip_ops.to_dtype(v86, v20, v19, v19, v18)
    v88 = clip_ops.linear_default(v87, v3, v2)
    v91 = clip_ops.quick_gelu(v88, v12)
    v92 = clip_ops.linear_default(v91, v1, v0)
    v93 = clip_ops.add_Tensor(v84, v92, alpha=v22)
    return v93


def image_11(constants, state):
    v0 = constants['value_5']
    v1 = constants['value_6']
    v2 = constants['value_7']
    v3 = constants['value_8']
    v4 = constants['value_9']
    v5 = constants['value_10']
    v6 = constants['value_11']
    v7 = constants['value_12']
    v8 = constants['value_13']
    v9 = constants['value_14']
    v10 = constants['value_15']
    v11 = constants['value_16']
    v12 = constants['value_139']
    v13 = 0.0
    v14 = 'trunc'
    v15 = constants['value_150']
    v16 = 1e-05
    v17 = True
    v18 = None
    v19 = False
    v20 = 6
    v21 = 0
    v22 = 1
    v23 = -1
    v24 = 2
    v25 = 768
    v26 = 3
    v27 = -2
    v28 = 12
    v29 = clip_ops.to_dtype(state, v20, v19, v19, v18)
    v30 = [v25]
    v31 = clip_ops.layer_norm_default(v29, v30, v11, v10, v16, v17)
    v32 = clip_ops.to_dtype(v31, v20, v19, v19, v18)
    v33 = clip_ops.size_int(v32, v21)
    v34 = clip_ops.NumToTensor_Scalar(v33)
    v35 = clip_ops.size_int(v32, v22)
    v36 = clip_ops.NumToTensor_Scalar(v35)
    v37 = clip_ops.size_int(v32, v24)
    v38 = clip_ops.NumToTensor_Scalar(v37)
    v39 = clip_ops.div_Tensor_mode(v38, v15, rounding_mode=v14)
    v40 = clip_ops.Int_Tensor(v39)
    v41 = clip_ops.size_int(v32, v23)
    v42 = clip_ops.linear_default(v32, v9, v8)
    v43 = [v26, v41]
    v44 = clip_ops.unflatten_int(v42, v23, v43)
    v45 = clip_ops.unsqueeze_default(v44, v21)
    v46 = clip_ops.transpose_int(v45, v21, v27)
    v47 = clip_ops.squeeze_dim(v46, v27)
    v48 = clip_ops.contiguous_default(v47, memory_format=v21)
    v49 = clip_ops.select_int(v48, v21, v21)
    v50 = clip_ops.select_int(v48, v21, v22)
    v51 = clip_ops.select_int(v48, v21, v24)
    v52 = clip_ops.mul_Tensor(v36, v15)
    v53 = clip_ops.Int_Tensor(v52)
    v54 = [v33, v53, v40]
    v55 = clip_ops.view_default(v49, v54)
    v56 = clip_ops.transpose_int(v55, v21, v22)
    v57 = clip_ops.size_int(v50, v21)
    v58 = [v57, v53, v40]
    v59 = clip_ops.view_default(v50, v58)
    v60 = clip_ops.transpose_int(v59, v21, v22)
    v61 = clip_ops.size_int(v51, v21)
    v62 = [v61, v53, v40]
    v63 = clip_ops.view_default(v51, v62)
    v64 = clip_ops.transpose_int(v63, v21, v22)
    v65 = clip_ops.size_int(v60, v22)
    v66 = [v35, v28, v33, v40]
    v67 = clip_ops.view_default(v56, v66)
    v68 = [v35, v28, v65, v40]
    v69 = clip_ops.view_default(v60, v68)
    v70 = clip_ops.view_default(v64, v68)
    v71 = clip_ops.scaled_dot_product_attention_default(v67, v69, v70, v18, v13, v19, scale=v18, enable_gqa=v19)
    v72 = [v24, v21, v22, v26]
    v73 = clip_ops.permute_default(v71, v72)
    v74 = clip_ops.contiguous_default(v73, memory_format=v21)
    v75 = clip_ops.mul_Tensor(v36, v34)
    v76 = clip_ops.Int_Tensor(v75)
    v77 = [v76, v37]
    v78 = clip_ops.view_default(v74, v77)
    v79 = clip_ops.linear_default(v78, v7, v6)
    v80 = clip_ops.size_int(v79, v22)
    v81 = [v33, v35, v80]
    v82 = clip_ops.view_default(v79, v81)
    v83 = clip_ops.add_Tensor(v29, v82, alpha=v22)
    v84 = clip_ops.to_dtype(v83, v20, v19, v19, v18)
    v85 = [v25]
    v86 = clip_ops.layer_norm_default(v84, v85, v5, v4, v16, v17)
    v87 = clip_ops.to_dtype(v86, v20, v19, v19, v18)
    v88 = clip_ops.linear_default(v87, v3, v2)
    v91 = clip_ops.quick_gelu(v88, v12)
    v92 = clip_ops.linear_default(v91, v1, v0)
    v93 = clip_ops.add_Tensor(v84, v92, alpha=v22)
    return v93


def text_frontend(constants, text):
    v0 = constants['value_158']
    v1 = None
    v2 = False
    v3 = constants['value_161']
    v4 = 6
    v5 = 1
    v6 = 0
    v7 = 2
    v8 = -1
    v9 = clip_ops.embedding_default(v3, text, v8, v2, v2)
    v10 = clip_ops.to_dtype(v9, v4, v2, v2, v1)
    v11 = clip_ops.add_Tensor(v10, v0, alpha=v5)
    v12 = [v5, v6, v7]
    v13 = clip_ops.permute_default(v11, v12)
    return v13


def text_00(constants, state):
    v0 = constants['value_139']
    v1 = constants['value_140']
    v2 = constants['value_141']
    v3 = constants['value_142']
    v4 = constants['value_143']
    v5 = constants['value_144']
    v6 = constants['value_145']
    v7 = constants['value_146']
    v8 = constants['value_147']
    v9 = 0.0
    v10 = constants['value_149']
    v11 = constants['value_150']
    v12 = constants['value_151']
    v13 = 'trunc'
    v14 = constants['value_153']
    v15 = True
    v16 = 1e-05
    v17 = constants['value_156']
    v18 = constants['value_157']
    v19 = None
    v20 = False
    v21 = 6
    v22 = 1
    v23 = 0
    v24 = 2
    v25 = 512
    v26 = -1
    v27 = 3
    v28 = -2
    v29 = 8
    v30 = clip_ops.to_dtype(state, v21, v20, v20, v19)
    v31 = [v25]
    v32 = clip_ops.layer_norm_default(v30, v31, v18, v17, v16, v15)
    v33 = clip_ops.to_dtype(v32, v21, v20, v20, v19)
    v34 = clip_ops.size_int(v33, v23)
    v35 = clip_ops.NumToTensor_Scalar(v34)
    v36 = clip_ops.size_int(v33, v22)
    v37 = clip_ops.NumToTensor_Scalar(v36)
    v38 = clip_ops.size_int(v33, v24)
    v39 = clip_ops.NumToTensor_Scalar(v38)
    v40 = clip_ops.div_Tensor_mode(v39, v14, rounding_mode=v13)
    v41 = clip_ops.Int_Tensor(v40)
    v42 = clip_ops.size_int(v33, v26)
    v43 = clip_ops.linear_default(v33, v12, v11)
    v44 = [v27, v42]
    v45 = clip_ops.unflatten_int(v43, v26, v44)
    v46 = clip_ops.unsqueeze_default(v45, v23)
    v47 = clip_ops.transpose_int(v46, v23, v28)
    v48 = clip_ops.squeeze_dim(v47, v28)
    v49 = clip_ops.contiguous_default(v48, memory_format=v23)
    v50 = clip_ops.select_int(v49, v23, v23)
    v51 = clip_ops.select_int(v49, v23, v22)
    v52 = clip_ops.select_int(v49, v23, v24)
    v53 = clip_ops.mul_Tensor(v37, v14)
    v54 = clip_ops.Int_Tensor(v53)
    v55 = [v34, v54, v41]
    v56 = clip_ops.view_default(v50, v55)
    v57 = clip_ops.transpose_int(v56, v23, v22)
    v58 = clip_ops.size_int(v51, v23)
    v59 = [v58, v54, v41]
    v60 = clip_ops.view_default(v51, v59)
    v61 = clip_ops.transpose_int(v60, v23, v22)
    v62 = clip_ops.size_int(v52, v23)
    v63 = [v62, v54, v41]
    v64 = clip_ops.view_default(v52, v63)
    v65 = clip_ops.transpose_int(v64, v23, v22)
    v66 = clip_ops.size_int(v61, v22)
    v67 = [v36, v29, v34, v41]
    v68 = clip_ops.view_default(v57, v67)
    v69 = [v36, v29, v66, v41]
    v70 = clip_ops.view_default(v61, v69)
    v71 = clip_ops.view_default(v65, v69)
    v72 = clip_ops.scaled_dot_product_attention_default(v68, v70, v71, v10, v9, v20, scale=v19, enable_gqa=v20)
    v73 = [v24, v23, v22, v27]
    v74 = clip_ops.permute_default(v72, v73)
    v75 = clip_ops.contiguous_default(v74, memory_format=v23)
    v76 = clip_ops.mul_Tensor(v37, v35)
    v77 = clip_ops.Int_Tensor(v76)
    v78 = [v77, v38]
    v79 = clip_ops.view_default(v75, v78)
    v80 = clip_ops.linear_default(v79, v8, v7)
    v81 = clip_ops.size_int(v80, v22)
    v82 = [v34, v36, v81]
    v83 = clip_ops.view_default(v80, v82)
    v84 = clip_ops.add_Tensor(v30, v83, alpha=v22)
    v85 = clip_ops.to_dtype(v84, v21, v20, v20, v19)
    v86 = [v25]
    v87 = clip_ops.layer_norm_default(v85, v86, v6, v5, v16, v15)
    v88 = clip_ops.to_dtype(v87, v21, v20, v20, v19)
    v89 = clip_ops.linear_default(v88, v4, v3)
    v92 = clip_ops.quick_gelu(v89, v2)
    v93 = clip_ops.linear_default(v92, v1, v0)
    v94 = clip_ops.add_Tensor(v85, v93, alpha=v22)
    return v94


def text_01(constants, state):
    v0 = constants['value_125']
    v1 = constants['value_126']
    v2 = constants['value_127']
    v3 = constants['value_128']
    v4 = constants['value_129']
    v5 = constants['value_130']
    v6 = constants['value_131']
    v7 = constants['value_132']
    v8 = constants['value_133']
    v9 = constants['value_134']
    v10 = 'cpu'
    v11 = constants['value_136']
    v12 = constants['value_137']
    v13 = constants['value_138']
    v14 = constants['value_141']
    v15 = 0.0
    v16 = 'trunc'
    v17 = constants['value_153']
    v18 = True
    v19 = 1e-05
    v20 = None
    v21 = False
    v22 = 6
    v23 = 1
    v24 = 0
    v25 = 2
    v26 = 512
    v27 = -1
    v28 = 3
    v29 = -2
    v30 = 8
    v31 = clip_ops.to_dtype(state, v22, v21, v21, v20)
    v32 = [v26]
    v33 = clip_ops.layer_norm_default(v31, v32, v13, v12, v19, v18)
    v34 = clip_ops.to_dtype(v33, v22, v21, v21, v20)
    v35 = clip_ops.to_device(v11, v10, v22, v21, v21, v20)
    v36 = clip_ops.size_int(v34, v24)
    v37 = clip_ops.NumToTensor_Scalar(v36)
    v38 = clip_ops.size_int(v34, v23)
    v39 = clip_ops.NumToTensor_Scalar(v38)
    v40 = clip_ops.size_int(v34, v25)
    v41 = clip_ops.NumToTensor_Scalar(v40)
    v42 = clip_ops.div_Tensor_mode(v41, v17, rounding_mode=v16)
    v43 = clip_ops.Int_Tensor(v42)
    v44 = clip_ops.size_int(v34, v27)
    v45 = clip_ops.linear_default(v34, v9, v8)
    v46 = [v28, v44]
    v47 = clip_ops.unflatten_int(v45, v27, v46)
    v48 = clip_ops.unsqueeze_default(v47, v24)
    v49 = clip_ops.transpose_int(v48, v24, v29)
    v50 = clip_ops.squeeze_dim(v49, v29)
    v51 = clip_ops.contiguous_default(v50, memory_format=v24)
    v52 = clip_ops.select_int(v51, v24, v24)
    v53 = clip_ops.select_int(v51, v24, v23)
    v54 = clip_ops.select_int(v51, v24, v25)
    v55 = clip_ops.unsqueeze_default(v35, v24)
    v56 = clip_ops.mul_Tensor(v39, v17)
    v57 = clip_ops.Int_Tensor(v56)
    v58 = [v36, v57, v43]
    v59 = clip_ops.view_default(v52, v58)
    v60 = clip_ops.transpose_int(v59, v24, v23)
    v61 = clip_ops.size_int(v53, v24)
    v62 = [v61, v57, v43]
    v63 = clip_ops.view_default(v53, v62)
    v64 = clip_ops.transpose_int(v63, v24, v23)
    v65 = clip_ops.size_int(v54, v24)
    v66 = [v65, v57, v43]
    v67 = clip_ops.view_default(v54, v66)
    v68 = clip_ops.transpose_int(v67, v24, v23)
    v69 = clip_ops.size_int(v64, v23)
    v70 = clip_ops.unsqueeze_default(v55, v24)
    v71 = [v38, v30, v36, v43]
    v72 = clip_ops.view_default(v60, v71)
    v73 = [v38, v30, v69, v43]
    v74 = clip_ops.view_default(v64, v73)
    v75 = clip_ops.view_default(v68, v73)
    v76 = clip_ops.scaled_dot_product_attention_default(v72, v74, v75, v70, v15, v21, scale=v20, enable_gqa=v21)
    v77 = [v25, v24, v23, v28]
    v78 = clip_ops.permute_default(v76, v77)
    v79 = clip_ops.contiguous_default(v78, memory_format=v24)
    v80 = clip_ops.mul_Tensor(v39, v37)
    v81 = clip_ops.Int_Tensor(v80)
    v82 = [v81, v40]
    v83 = clip_ops.view_default(v79, v82)
    v84 = clip_ops.linear_default(v83, v7, v6)
    v85 = clip_ops.size_int(v84, v23)
    v86 = [v36, v38, v85]
    v87 = clip_ops.view_default(v84, v86)
    v88 = clip_ops.add_Tensor(v31, v87, alpha=v23)
    v89 = clip_ops.to_dtype(v88, v22, v21, v21, v20)
    v90 = [v26]
    v91 = clip_ops.layer_norm_default(v89, v90, v5, v4, v19, v18)
    v92 = clip_ops.to_dtype(v91, v22, v21, v21, v20)
    v93 = clip_ops.linear_default(v92, v3, v2)
    v96 = clip_ops.quick_gelu(v93, v14)
    v97 = clip_ops.linear_default(v96, v1, v0)
    v98 = clip_ops.add_Tensor(v89, v97, alpha=v23)
    return v98


def text_02(constants, state):
    v0 = constants['value_113']
    v1 = constants['value_114']
    v2 = constants['value_115']
    v3 = constants['value_116']
    v4 = constants['value_117']
    v5 = constants['value_118']
    v6 = constants['value_119']
    v7 = constants['value_120']
    v8 = constants['value_121']
    v9 = constants['value_122']
    v10 = constants['value_123']
    v11 = constants['value_124']
    v12 = 'cpu'
    v13 = constants['value_136']
    v14 = constants['value_141']
    v15 = 0.0
    v16 = 'trunc'
    v17 = constants['value_153']
    v18 = True
    v19 = 1e-05
    v20 = None
    v21 = False
    v22 = 6
    v23 = 1
    v24 = 0
    v25 = 2
    v26 = 512
    v27 = -1
    v28 = 3
    v29 = -2
    v30 = 8
    v31 = clip_ops.to_device(v13, v12, v22, v21, v21, v20)
    v32 = clip_ops.to_dtype(state, v22, v21, v21, v20)
    v33 = [v26]
    v34 = clip_ops.layer_norm_default(v32, v33, v11, v10, v19, v18)
    v35 = clip_ops.to_dtype(v34, v22, v21, v21, v20)
    v36 = clip_ops.to_device(v31, v12, v22, v21, v21, v20)
    v37 = clip_ops.size_int(v35, v24)
    v38 = clip_ops.NumToTensor_Scalar(v37)
    v39 = clip_ops.size_int(v35, v23)
    v40 = clip_ops.NumToTensor_Scalar(v39)
    v41 = clip_ops.size_int(v35, v25)
    v42 = clip_ops.NumToTensor_Scalar(v41)
    v43 = clip_ops.div_Tensor_mode(v42, v17, rounding_mode=v16)
    v44 = clip_ops.Int_Tensor(v43)
    v45 = clip_ops.size_int(v35, v27)
    v46 = clip_ops.linear_default(v35, v9, v8)
    v47 = [v28, v45]
    v48 = clip_ops.unflatten_int(v46, v27, v47)
    v49 = clip_ops.unsqueeze_default(v48, v24)
    v50 = clip_ops.transpose_int(v49, v24, v29)
    v51 = clip_ops.squeeze_dim(v50, v29)
    v52 = clip_ops.contiguous_default(v51, memory_format=v24)
    v53 = clip_ops.select_int(v52, v24, v24)
    v54 = clip_ops.select_int(v52, v24, v23)
    v55 = clip_ops.select_int(v52, v24, v25)
    v56 = clip_ops.unsqueeze_default(v36, v24)
    v57 = clip_ops.mul_Tensor(v40, v17)
    v58 = clip_ops.Int_Tensor(v57)
    v59 = [v37, v58, v44]
    v60 = clip_ops.view_default(v53, v59)
    v61 = clip_ops.transpose_int(v60, v24, v23)
    v62 = clip_ops.size_int(v54, v24)
    v63 = [v62, v58, v44]
    v64 = clip_ops.view_default(v54, v63)
    v65 = clip_ops.transpose_int(v64, v24, v23)
    v66 = clip_ops.size_int(v55, v24)
    v67 = [v66, v58, v44]
    v68 = clip_ops.view_default(v55, v67)
    v69 = clip_ops.transpose_int(v68, v24, v23)
    v70 = clip_ops.size_int(v65, v23)
    v71 = clip_ops.unsqueeze_default(v56, v24)
    v72 = [v39, v30, v37, v44]
    v73 = clip_ops.view_default(v61, v72)
    v74 = [v39, v30, v70, v44]
    v75 = clip_ops.view_default(v65, v74)
    v76 = clip_ops.view_default(v69, v74)
    v77 = clip_ops.scaled_dot_product_attention_default(v73, v75, v76, v71, v15, v21, scale=v20, enable_gqa=v21)
    v78 = [v25, v24, v23, v28]
    v79 = clip_ops.permute_default(v77, v78)
    v80 = clip_ops.contiguous_default(v79, memory_format=v24)
    v81 = clip_ops.mul_Tensor(v40, v38)
    v82 = clip_ops.Int_Tensor(v81)
    v83 = [v82, v41]
    v84 = clip_ops.view_default(v80, v83)
    v85 = clip_ops.linear_default(v84, v7, v6)
    v86 = clip_ops.size_int(v85, v23)
    v87 = [v37, v39, v86]
    v88 = clip_ops.view_default(v85, v87)
    v89 = clip_ops.add_Tensor(v32, v88, alpha=v23)
    v90 = clip_ops.to_dtype(v89, v22, v21, v21, v20)
    v91 = [v26]
    v92 = clip_ops.layer_norm_default(v90, v91, v5, v4, v19, v18)
    v93 = clip_ops.to_dtype(v92, v22, v21, v21, v20)
    v94 = clip_ops.linear_default(v93, v3, v2)
    v97 = clip_ops.quick_gelu(v94, v14)
    v98 = clip_ops.linear_default(v97, v1, v0)
    v99 = clip_ops.add_Tensor(v90, v98, alpha=v23)
    return v99


def text_03(constants, state):
    v0 = constants['value_101']
    v1 = constants['value_102']
    v2 = constants['value_103']
    v3 = constants['value_104']
    v4 = constants['value_105']
    v5 = constants['value_106']
    v6 = constants['value_107']
    v7 = constants['value_108']
    v8 = constants['value_109']
    v9 = constants['value_110']
    v10 = constants['value_111']
    v11 = constants['value_112']
    v12 = 'cpu'
    v13 = constants['value_136']
    v14 = constants['value_141']
    v15 = 0.0
    v16 = 'trunc'
    v17 = constants['value_153']
    v18 = True
    v19 = 1e-05
    v20 = None
    v21 = False
    v22 = 6
    v23 = 1
    v24 = 0
    v25 = 2
    v26 = 512
    v27 = -1
    v28 = 3
    v29 = -2
    v30 = 8
    v31 = clip_ops.to_device(v13, v12, v22, v21, v21, v20)
    v32 = clip_ops.to_device(v31, v12, v22, v21, v21, v20)
    v33 = clip_ops.to_dtype(state, v22, v21, v21, v20)
    v34 = [v26]
    v35 = clip_ops.layer_norm_default(v33, v34, v11, v10, v19, v18)
    v36 = clip_ops.to_dtype(v35, v22, v21, v21, v20)
    v37 = clip_ops.to_device(v32, v12, v22, v21, v21, v20)
    v38 = clip_ops.size_int(v36, v24)
    v39 = clip_ops.NumToTensor_Scalar(v38)
    v40 = clip_ops.size_int(v36, v23)
    v41 = clip_ops.NumToTensor_Scalar(v40)
    v42 = clip_ops.size_int(v36, v25)
    v43 = clip_ops.NumToTensor_Scalar(v42)
    v44 = clip_ops.div_Tensor_mode(v43, v17, rounding_mode=v16)
    v45 = clip_ops.Int_Tensor(v44)
    v46 = clip_ops.size_int(v36, v27)
    v47 = clip_ops.linear_default(v36, v9, v8)
    v48 = [v28, v46]
    v49 = clip_ops.unflatten_int(v47, v27, v48)
    v50 = clip_ops.unsqueeze_default(v49, v24)
    v51 = clip_ops.transpose_int(v50, v24, v29)
    v52 = clip_ops.squeeze_dim(v51, v29)
    v53 = clip_ops.contiguous_default(v52, memory_format=v24)
    v54 = clip_ops.select_int(v53, v24, v24)
    v55 = clip_ops.select_int(v53, v24, v23)
    v56 = clip_ops.select_int(v53, v24, v25)
    v57 = clip_ops.unsqueeze_default(v37, v24)
    v58 = clip_ops.mul_Tensor(v41, v17)
    v59 = clip_ops.Int_Tensor(v58)
    v60 = [v38, v59, v45]
    v61 = clip_ops.view_default(v54, v60)
    v62 = clip_ops.transpose_int(v61, v24, v23)
    v63 = clip_ops.size_int(v55, v24)
    v64 = [v63, v59, v45]
    v65 = clip_ops.view_default(v55, v64)
    v66 = clip_ops.transpose_int(v65, v24, v23)
    v67 = clip_ops.size_int(v56, v24)
    v68 = [v67, v59, v45]
    v69 = clip_ops.view_default(v56, v68)
    v70 = clip_ops.transpose_int(v69, v24, v23)
    v71 = clip_ops.size_int(v66, v23)
    v72 = clip_ops.unsqueeze_default(v57, v24)
    v73 = [v40, v30, v38, v45]
    v74 = clip_ops.view_default(v62, v73)
    v75 = [v40, v30, v71, v45]
    v76 = clip_ops.view_default(v66, v75)
    v77 = clip_ops.view_default(v70, v75)
    v78 = clip_ops.scaled_dot_product_attention_default(v74, v76, v77, v72, v15, v21, scale=v20, enable_gqa=v21)
    v79 = [v25, v24, v23, v28]
    v80 = clip_ops.permute_default(v78, v79)
    v81 = clip_ops.contiguous_default(v80, memory_format=v24)
    v82 = clip_ops.mul_Tensor(v41, v39)
    v83 = clip_ops.Int_Tensor(v82)
    v84 = [v83, v42]
    v85 = clip_ops.view_default(v81, v84)
    v86 = clip_ops.linear_default(v85, v7, v6)
    v87 = clip_ops.size_int(v86, v23)
    v88 = [v38, v40, v87]
    v89 = clip_ops.view_default(v86, v88)
    v90 = clip_ops.add_Tensor(v33, v89, alpha=v23)
    v91 = clip_ops.to_dtype(v90, v22, v21, v21, v20)
    v92 = [v26]
    v93 = clip_ops.layer_norm_default(v91, v92, v5, v4, v19, v18)
    v94 = clip_ops.to_dtype(v93, v22, v21, v21, v20)
    v95 = clip_ops.linear_default(v94, v3, v2)
    v98 = clip_ops.quick_gelu(v95, v14)
    v99 = clip_ops.linear_default(v98, v1, v0)
    v100 = clip_ops.add_Tensor(v91, v99, alpha=v23)
    return v100


def text_04(constants, state):
    v0 = constants['value_89']
    v1 = constants['value_90']
    v2 = constants['value_91']
    v3 = constants['value_92']
    v4 = constants['value_93']
    v5 = constants['value_94']
    v6 = constants['value_95']
    v7 = constants['value_96']
    v8 = constants['value_97']
    v9 = constants['value_98']
    v10 = constants['value_99']
    v11 = constants['value_100']
    v12 = 'cpu'
    v13 = constants['value_136']
    v14 = constants['value_141']
    v15 = 0.0
    v16 = 'trunc'
    v17 = constants['value_153']
    v18 = True
    v19 = 1e-05
    v20 = None
    v21 = False
    v22 = 6
    v23 = 1
    v24 = 0
    v25 = 2
    v26 = 512
    v27 = -1
    v28 = 3
    v29 = -2
    v30 = 8
    v31 = clip_ops.to_device(v13, v12, v22, v21, v21, v20)
    v32 = clip_ops.to_device(v31, v12, v22, v21, v21, v20)
    v33 = clip_ops.to_device(v32, v12, v22, v21, v21, v20)
    v34 = clip_ops.to_dtype(state, v22, v21, v21, v20)
    v35 = [v26]
    v36 = clip_ops.layer_norm_default(v34, v35, v11, v10, v19, v18)
    v37 = clip_ops.to_dtype(v36, v22, v21, v21, v20)
    v38 = clip_ops.to_device(v33, v12, v22, v21, v21, v20)
    v39 = clip_ops.size_int(v37, v24)
    v40 = clip_ops.NumToTensor_Scalar(v39)
    v41 = clip_ops.size_int(v37, v23)
    v42 = clip_ops.NumToTensor_Scalar(v41)
    v43 = clip_ops.size_int(v37, v25)
    v44 = clip_ops.NumToTensor_Scalar(v43)
    v45 = clip_ops.div_Tensor_mode(v44, v17, rounding_mode=v16)
    v46 = clip_ops.Int_Tensor(v45)
    v47 = clip_ops.size_int(v37, v27)
    v48 = clip_ops.linear_default(v37, v9, v8)
    v49 = [v28, v47]
    v50 = clip_ops.unflatten_int(v48, v27, v49)
    v51 = clip_ops.unsqueeze_default(v50, v24)
    v52 = clip_ops.transpose_int(v51, v24, v29)
    v53 = clip_ops.squeeze_dim(v52, v29)
    v54 = clip_ops.contiguous_default(v53, memory_format=v24)
    v55 = clip_ops.select_int(v54, v24, v24)
    v56 = clip_ops.select_int(v54, v24, v23)
    v57 = clip_ops.select_int(v54, v24, v25)
    v58 = clip_ops.unsqueeze_default(v38, v24)
    v59 = clip_ops.mul_Tensor(v42, v17)
    v60 = clip_ops.Int_Tensor(v59)
    v61 = [v39, v60, v46]
    v62 = clip_ops.view_default(v55, v61)
    v63 = clip_ops.transpose_int(v62, v24, v23)
    v64 = clip_ops.size_int(v56, v24)
    v65 = [v64, v60, v46]
    v66 = clip_ops.view_default(v56, v65)
    v67 = clip_ops.transpose_int(v66, v24, v23)
    v68 = clip_ops.size_int(v57, v24)
    v69 = [v68, v60, v46]
    v70 = clip_ops.view_default(v57, v69)
    v71 = clip_ops.transpose_int(v70, v24, v23)
    v72 = clip_ops.size_int(v67, v23)
    v73 = clip_ops.unsqueeze_default(v58, v24)
    v74 = [v41, v30, v39, v46]
    v75 = clip_ops.view_default(v63, v74)
    v76 = [v41, v30, v72, v46]
    v77 = clip_ops.view_default(v67, v76)
    v78 = clip_ops.view_default(v71, v76)
    v79 = clip_ops.scaled_dot_product_attention_default(v75, v77, v78, v73, v15, v21, scale=v20, enable_gqa=v21)
    v80 = [v25, v24, v23, v28]
    v81 = clip_ops.permute_default(v79, v80)
    v82 = clip_ops.contiguous_default(v81, memory_format=v24)
    v83 = clip_ops.mul_Tensor(v42, v40)
    v84 = clip_ops.Int_Tensor(v83)
    v85 = [v84, v43]
    v86 = clip_ops.view_default(v82, v85)
    v87 = clip_ops.linear_default(v86, v7, v6)
    v88 = clip_ops.size_int(v87, v23)
    v89 = [v39, v41, v88]
    v90 = clip_ops.view_default(v87, v89)
    v91 = clip_ops.add_Tensor(v34, v90, alpha=v23)
    v92 = clip_ops.to_dtype(v91, v22, v21, v21, v20)
    v93 = [v26]
    v94 = clip_ops.layer_norm_default(v92, v93, v5, v4, v19, v18)
    v95 = clip_ops.to_dtype(v94, v22, v21, v21, v20)
    v96 = clip_ops.linear_default(v95, v3, v2)
    v99 = clip_ops.quick_gelu(v96, v14)
    v100 = clip_ops.linear_default(v99, v1, v0)
    v101 = clip_ops.add_Tensor(v92, v100, alpha=v23)
    return v101


def text_05(constants, state):
    v0 = constants['value_77']
    v1 = constants['value_78']
    v2 = constants['value_79']
    v3 = constants['value_80']
    v4 = constants['value_81']
    v5 = constants['value_82']
    v6 = constants['value_83']
    v7 = constants['value_84']
    v8 = constants['value_85']
    v9 = constants['value_86']
    v10 = constants['value_87']
    v11 = constants['value_88']
    v12 = 'cpu'
    v13 = constants['value_136']
    v14 = constants['value_141']
    v15 = 0.0
    v16 = 'trunc'
    v17 = constants['value_153']
    v18 = True
    v19 = 1e-05
    v20 = None
    v21 = False
    v22 = 6
    v23 = 1
    v24 = 0
    v25 = 2
    v26 = 512
    v27 = -1
    v28 = 3
    v29 = -2
    v30 = 8
    v31 = clip_ops.to_device(v13, v12, v22, v21, v21, v20)
    v32 = clip_ops.to_device(v31, v12, v22, v21, v21, v20)
    v33 = clip_ops.to_device(v32, v12, v22, v21, v21, v20)
    v34 = clip_ops.to_device(v33, v12, v22, v21, v21, v20)
    v35 = clip_ops.to_dtype(state, v22, v21, v21, v20)
    v36 = [v26]
    v37 = clip_ops.layer_norm_default(v35, v36, v11, v10, v19, v18)
    v38 = clip_ops.to_dtype(v37, v22, v21, v21, v20)
    v39 = clip_ops.to_device(v34, v12, v22, v21, v21, v20)
    v40 = clip_ops.size_int(v38, v24)
    v41 = clip_ops.NumToTensor_Scalar(v40)
    v42 = clip_ops.size_int(v38, v23)
    v43 = clip_ops.NumToTensor_Scalar(v42)
    v44 = clip_ops.size_int(v38, v25)
    v45 = clip_ops.NumToTensor_Scalar(v44)
    v46 = clip_ops.div_Tensor_mode(v45, v17, rounding_mode=v16)
    v47 = clip_ops.Int_Tensor(v46)
    v48 = clip_ops.size_int(v38, v27)
    v49 = clip_ops.linear_default(v38, v9, v8)
    v50 = [v28, v48]
    v51 = clip_ops.unflatten_int(v49, v27, v50)
    v52 = clip_ops.unsqueeze_default(v51, v24)
    v53 = clip_ops.transpose_int(v52, v24, v29)
    v54 = clip_ops.squeeze_dim(v53, v29)
    v55 = clip_ops.contiguous_default(v54, memory_format=v24)
    v56 = clip_ops.select_int(v55, v24, v24)
    v57 = clip_ops.select_int(v55, v24, v23)
    v58 = clip_ops.select_int(v55, v24, v25)
    v59 = clip_ops.unsqueeze_default(v39, v24)
    v60 = clip_ops.mul_Tensor(v43, v17)
    v61 = clip_ops.Int_Tensor(v60)
    v62 = [v40, v61, v47]
    v63 = clip_ops.view_default(v56, v62)
    v64 = clip_ops.transpose_int(v63, v24, v23)
    v65 = clip_ops.size_int(v57, v24)
    v66 = [v65, v61, v47]
    v67 = clip_ops.view_default(v57, v66)
    v68 = clip_ops.transpose_int(v67, v24, v23)
    v69 = clip_ops.size_int(v58, v24)
    v70 = [v69, v61, v47]
    v71 = clip_ops.view_default(v58, v70)
    v72 = clip_ops.transpose_int(v71, v24, v23)
    v73 = clip_ops.size_int(v68, v23)
    v74 = clip_ops.unsqueeze_default(v59, v24)
    v75 = [v42, v30, v40, v47]
    v76 = clip_ops.view_default(v64, v75)
    v77 = [v42, v30, v73, v47]
    v78 = clip_ops.view_default(v68, v77)
    v79 = clip_ops.view_default(v72, v77)
    v80 = clip_ops.scaled_dot_product_attention_default(v76, v78, v79, v74, v15, v21, scale=v20, enable_gqa=v21)
    v81 = [v25, v24, v23, v28]
    v82 = clip_ops.permute_default(v80, v81)
    v83 = clip_ops.contiguous_default(v82, memory_format=v24)
    v84 = clip_ops.mul_Tensor(v43, v41)
    v85 = clip_ops.Int_Tensor(v84)
    v86 = [v85, v44]
    v87 = clip_ops.view_default(v83, v86)
    v88 = clip_ops.linear_default(v87, v7, v6)
    v89 = clip_ops.size_int(v88, v23)
    v90 = [v40, v42, v89]
    v91 = clip_ops.view_default(v88, v90)
    v92 = clip_ops.add_Tensor(v35, v91, alpha=v23)
    v93 = clip_ops.to_dtype(v92, v22, v21, v21, v20)
    v94 = [v26]
    v95 = clip_ops.layer_norm_default(v93, v94, v5, v4, v19, v18)
    v96 = clip_ops.to_dtype(v95, v22, v21, v21, v20)
    v97 = clip_ops.linear_default(v96, v3, v2)
    v100 = clip_ops.quick_gelu(v97, v14)
    v101 = clip_ops.linear_default(v100, v1, v0)
    v102 = clip_ops.add_Tensor(v93, v101, alpha=v23)
    return v102


def text_06(constants, state):
    v0 = constants['value_65']
    v1 = constants['value_66']
    v2 = constants['value_67']
    v3 = constants['value_68']
    v4 = constants['value_69']
    v5 = constants['value_70']
    v6 = constants['value_71']
    v7 = constants['value_72']
    v8 = constants['value_73']
    v9 = constants['value_74']
    v10 = constants['value_75']
    v11 = constants['value_76']
    v12 = 'cpu'
    v13 = constants['value_136']
    v14 = constants['value_141']
    v15 = 0.0
    v16 = 'trunc'
    v17 = constants['value_153']
    v18 = True
    v19 = 1e-05
    v20 = None
    v21 = False
    v22 = 6
    v23 = 1
    v24 = 0
    v25 = 2
    v26 = 512
    v27 = -1
    v28 = 3
    v29 = -2
    v30 = 8
    v31 = clip_ops.to_device(v13, v12, v22, v21, v21, v20)
    v32 = clip_ops.to_device(v31, v12, v22, v21, v21, v20)
    v33 = clip_ops.to_device(v32, v12, v22, v21, v21, v20)
    v34 = clip_ops.to_device(v33, v12, v22, v21, v21, v20)
    v35 = clip_ops.to_device(v34, v12, v22, v21, v21, v20)
    v36 = clip_ops.to_dtype(state, v22, v21, v21, v20)
    v37 = [v26]
    v38 = clip_ops.layer_norm_default(v36, v37, v11, v10, v19, v18)
    v39 = clip_ops.to_dtype(v38, v22, v21, v21, v20)
    v40 = clip_ops.to_device(v35, v12, v22, v21, v21, v20)
    v41 = clip_ops.size_int(v39, v24)
    v42 = clip_ops.NumToTensor_Scalar(v41)
    v43 = clip_ops.size_int(v39, v23)
    v44 = clip_ops.NumToTensor_Scalar(v43)
    v45 = clip_ops.size_int(v39, v25)
    v46 = clip_ops.NumToTensor_Scalar(v45)
    v47 = clip_ops.div_Tensor_mode(v46, v17, rounding_mode=v16)
    v48 = clip_ops.Int_Tensor(v47)
    v49 = clip_ops.size_int(v39, v27)
    v50 = clip_ops.linear_default(v39, v9, v8)
    v51 = [v28, v49]
    v52 = clip_ops.unflatten_int(v50, v27, v51)
    v53 = clip_ops.unsqueeze_default(v52, v24)
    v54 = clip_ops.transpose_int(v53, v24, v29)
    v55 = clip_ops.squeeze_dim(v54, v29)
    v56 = clip_ops.contiguous_default(v55, memory_format=v24)
    v57 = clip_ops.select_int(v56, v24, v24)
    v58 = clip_ops.select_int(v56, v24, v23)
    v59 = clip_ops.select_int(v56, v24, v25)
    v60 = clip_ops.unsqueeze_default(v40, v24)
    v61 = clip_ops.mul_Tensor(v44, v17)
    v62 = clip_ops.Int_Tensor(v61)
    v63 = [v41, v62, v48]
    v64 = clip_ops.view_default(v57, v63)
    v65 = clip_ops.transpose_int(v64, v24, v23)
    v66 = clip_ops.size_int(v58, v24)
    v67 = [v66, v62, v48]
    v68 = clip_ops.view_default(v58, v67)
    v69 = clip_ops.transpose_int(v68, v24, v23)
    v70 = clip_ops.size_int(v59, v24)
    v71 = [v70, v62, v48]
    v72 = clip_ops.view_default(v59, v71)
    v73 = clip_ops.transpose_int(v72, v24, v23)
    v74 = clip_ops.size_int(v69, v23)
    v75 = clip_ops.unsqueeze_default(v60, v24)
    v76 = [v43, v30, v41, v48]
    v77 = clip_ops.view_default(v65, v76)
    v78 = [v43, v30, v74, v48]
    v79 = clip_ops.view_default(v69, v78)
    v80 = clip_ops.view_default(v73, v78)
    v81 = clip_ops.scaled_dot_product_attention_default(v77, v79, v80, v75, v15, v21, scale=v20, enable_gqa=v21)
    v82 = [v25, v24, v23, v28]
    v83 = clip_ops.permute_default(v81, v82)
    v84 = clip_ops.contiguous_default(v83, memory_format=v24)
    v85 = clip_ops.mul_Tensor(v44, v42)
    v86 = clip_ops.Int_Tensor(v85)
    v87 = [v86, v45]
    v88 = clip_ops.view_default(v84, v87)
    v89 = clip_ops.linear_default(v88, v7, v6)
    v90 = clip_ops.size_int(v89, v23)
    v91 = [v41, v43, v90]
    v92 = clip_ops.view_default(v89, v91)
    v93 = clip_ops.add_Tensor(v36, v92, alpha=v23)
    v94 = clip_ops.to_dtype(v93, v22, v21, v21, v20)
    v95 = [v26]
    v96 = clip_ops.layer_norm_default(v94, v95, v5, v4, v19, v18)
    v97 = clip_ops.to_dtype(v96, v22, v21, v21, v20)
    v98 = clip_ops.linear_default(v97, v3, v2)
    v101 = clip_ops.quick_gelu(v98, v14)
    v102 = clip_ops.linear_default(v101, v1, v0)
    v103 = clip_ops.add_Tensor(v94, v102, alpha=v23)
    return v103


def text_07(constants, state):
    v0 = constants['value_53']
    v1 = constants['value_54']
    v2 = constants['value_55']
    v3 = constants['value_56']
    v4 = constants['value_57']
    v5 = constants['value_58']
    v6 = constants['value_59']
    v7 = constants['value_60']
    v8 = constants['value_61']
    v9 = constants['value_62']
    v10 = constants['value_63']
    v11 = constants['value_64']
    v12 = 'cpu'
    v13 = constants['value_136']
    v14 = constants['value_141']
    v15 = 0.0
    v16 = 'trunc'
    v17 = constants['value_153']
    v18 = True
    v19 = 1e-05
    v20 = None
    v21 = False
    v22 = 6
    v23 = 1
    v24 = 0
    v25 = 2
    v26 = 512
    v27 = -1
    v28 = 3
    v29 = -2
    v30 = 8
    v31 = clip_ops.to_device(v13, v12, v22, v21, v21, v20)
    v32 = clip_ops.to_device(v31, v12, v22, v21, v21, v20)
    v33 = clip_ops.to_device(v32, v12, v22, v21, v21, v20)
    v34 = clip_ops.to_device(v33, v12, v22, v21, v21, v20)
    v35 = clip_ops.to_device(v34, v12, v22, v21, v21, v20)
    v36 = clip_ops.to_device(v35, v12, v22, v21, v21, v20)
    v37 = clip_ops.to_dtype(state, v22, v21, v21, v20)
    v38 = [v26]
    v39 = clip_ops.layer_norm_default(v37, v38, v11, v10, v19, v18)
    v40 = clip_ops.to_dtype(v39, v22, v21, v21, v20)
    v41 = clip_ops.to_device(v36, v12, v22, v21, v21, v20)
    v42 = clip_ops.size_int(v40, v24)
    v43 = clip_ops.NumToTensor_Scalar(v42)
    v44 = clip_ops.size_int(v40, v23)
    v45 = clip_ops.NumToTensor_Scalar(v44)
    v46 = clip_ops.size_int(v40, v25)
    v47 = clip_ops.NumToTensor_Scalar(v46)
    v48 = clip_ops.div_Tensor_mode(v47, v17, rounding_mode=v16)
    v49 = clip_ops.Int_Tensor(v48)
    v50 = clip_ops.size_int(v40, v27)
    v51 = clip_ops.linear_default(v40, v9, v8)
    v52 = [v28, v50]
    v53 = clip_ops.unflatten_int(v51, v27, v52)
    v54 = clip_ops.unsqueeze_default(v53, v24)
    v55 = clip_ops.transpose_int(v54, v24, v29)
    v56 = clip_ops.squeeze_dim(v55, v29)
    v57 = clip_ops.contiguous_default(v56, memory_format=v24)
    v58 = clip_ops.select_int(v57, v24, v24)
    v59 = clip_ops.select_int(v57, v24, v23)
    v60 = clip_ops.select_int(v57, v24, v25)
    v61 = clip_ops.unsqueeze_default(v41, v24)
    v62 = clip_ops.mul_Tensor(v45, v17)
    v63 = clip_ops.Int_Tensor(v62)
    v64 = [v42, v63, v49]
    v65 = clip_ops.view_default(v58, v64)
    v66 = clip_ops.transpose_int(v65, v24, v23)
    v67 = clip_ops.size_int(v59, v24)
    v68 = [v67, v63, v49]
    v69 = clip_ops.view_default(v59, v68)
    v70 = clip_ops.transpose_int(v69, v24, v23)
    v71 = clip_ops.size_int(v60, v24)
    v72 = [v71, v63, v49]
    v73 = clip_ops.view_default(v60, v72)
    v74 = clip_ops.transpose_int(v73, v24, v23)
    v75 = clip_ops.size_int(v70, v23)
    v76 = clip_ops.unsqueeze_default(v61, v24)
    v77 = [v44, v30, v42, v49]
    v78 = clip_ops.view_default(v66, v77)
    v79 = [v44, v30, v75, v49]
    v80 = clip_ops.view_default(v70, v79)
    v81 = clip_ops.view_default(v74, v79)
    v82 = clip_ops.scaled_dot_product_attention_default(v78, v80, v81, v76, v15, v21, scale=v20, enable_gqa=v21)
    v83 = [v25, v24, v23, v28]
    v84 = clip_ops.permute_default(v82, v83)
    v85 = clip_ops.contiguous_default(v84, memory_format=v24)
    v86 = clip_ops.mul_Tensor(v45, v43)
    v87 = clip_ops.Int_Tensor(v86)
    v88 = [v87, v46]
    v89 = clip_ops.view_default(v85, v88)
    v90 = clip_ops.linear_default(v89, v7, v6)
    v91 = clip_ops.size_int(v90, v23)
    v92 = [v42, v44, v91]
    v93 = clip_ops.view_default(v90, v92)
    v94 = clip_ops.add_Tensor(v37, v93, alpha=v23)
    v95 = clip_ops.to_dtype(v94, v22, v21, v21, v20)
    v96 = [v26]
    v97 = clip_ops.layer_norm_default(v95, v96, v5, v4, v19, v18)
    v98 = clip_ops.to_dtype(v97, v22, v21, v21, v20)
    v99 = clip_ops.linear_default(v98, v3, v2)
    v102 = clip_ops.quick_gelu(v99, v14)
    v103 = clip_ops.linear_default(v102, v1, v0)
    v104 = clip_ops.add_Tensor(v95, v103, alpha=v23)
    return v104


def text_08(constants, state):
    v0 = constants['value_41']
    v1 = constants['value_42']
    v2 = constants['value_43']
    v3 = constants['value_44']
    v4 = constants['value_45']
    v5 = constants['value_46']
    v6 = constants['value_47']
    v7 = constants['value_48']
    v8 = constants['value_49']
    v9 = constants['value_50']
    v10 = constants['value_51']
    v11 = constants['value_52']
    v12 = 'cpu'
    v13 = constants['value_136']
    v14 = constants['value_141']
    v15 = 0.0
    v16 = 'trunc'
    v17 = constants['value_153']
    v18 = True
    v19 = 1e-05
    v20 = None
    v21 = False
    v22 = 6
    v23 = 1
    v24 = 0
    v25 = 2
    v26 = 512
    v27 = -1
    v28 = 3
    v29 = -2
    v30 = 8
    v31 = clip_ops.to_device(v13, v12, v22, v21, v21, v20)
    v32 = clip_ops.to_device(v31, v12, v22, v21, v21, v20)
    v33 = clip_ops.to_device(v32, v12, v22, v21, v21, v20)
    v34 = clip_ops.to_device(v33, v12, v22, v21, v21, v20)
    v35 = clip_ops.to_device(v34, v12, v22, v21, v21, v20)
    v36 = clip_ops.to_device(v35, v12, v22, v21, v21, v20)
    v37 = clip_ops.to_device(v36, v12, v22, v21, v21, v20)
    v38 = clip_ops.to_dtype(state, v22, v21, v21, v20)
    v39 = [v26]
    v40 = clip_ops.layer_norm_default(v38, v39, v11, v10, v19, v18)
    v41 = clip_ops.to_dtype(v40, v22, v21, v21, v20)
    v42 = clip_ops.to_device(v37, v12, v22, v21, v21, v20)
    v43 = clip_ops.size_int(v41, v24)
    v44 = clip_ops.NumToTensor_Scalar(v43)
    v45 = clip_ops.size_int(v41, v23)
    v46 = clip_ops.NumToTensor_Scalar(v45)
    v47 = clip_ops.size_int(v41, v25)
    v48 = clip_ops.NumToTensor_Scalar(v47)
    v49 = clip_ops.div_Tensor_mode(v48, v17, rounding_mode=v16)
    v50 = clip_ops.Int_Tensor(v49)
    v51 = clip_ops.size_int(v41, v27)
    v52 = clip_ops.linear_default(v41, v9, v8)
    v53 = [v28, v51]
    v54 = clip_ops.unflatten_int(v52, v27, v53)
    v55 = clip_ops.unsqueeze_default(v54, v24)
    v56 = clip_ops.transpose_int(v55, v24, v29)
    v57 = clip_ops.squeeze_dim(v56, v29)
    v58 = clip_ops.contiguous_default(v57, memory_format=v24)
    v59 = clip_ops.select_int(v58, v24, v24)
    v60 = clip_ops.select_int(v58, v24, v23)
    v61 = clip_ops.select_int(v58, v24, v25)
    v62 = clip_ops.unsqueeze_default(v42, v24)
    v63 = clip_ops.mul_Tensor(v46, v17)
    v64 = clip_ops.Int_Tensor(v63)
    v65 = [v43, v64, v50]
    v66 = clip_ops.view_default(v59, v65)
    v67 = clip_ops.transpose_int(v66, v24, v23)
    v68 = clip_ops.size_int(v60, v24)
    v69 = [v68, v64, v50]
    v70 = clip_ops.view_default(v60, v69)
    v71 = clip_ops.transpose_int(v70, v24, v23)
    v72 = clip_ops.size_int(v61, v24)
    v73 = [v72, v64, v50]
    v74 = clip_ops.view_default(v61, v73)
    v75 = clip_ops.transpose_int(v74, v24, v23)
    v76 = clip_ops.size_int(v71, v23)
    v77 = clip_ops.unsqueeze_default(v62, v24)
    v78 = [v45, v30, v43, v50]
    v79 = clip_ops.view_default(v67, v78)
    v80 = [v45, v30, v76, v50]
    v81 = clip_ops.view_default(v71, v80)
    v82 = clip_ops.view_default(v75, v80)
    v83 = clip_ops.scaled_dot_product_attention_default(v79, v81, v82, v77, v15, v21, scale=v20, enable_gqa=v21)
    v84 = [v25, v24, v23, v28]
    v85 = clip_ops.permute_default(v83, v84)
    v86 = clip_ops.contiguous_default(v85, memory_format=v24)
    v87 = clip_ops.mul_Tensor(v46, v44)
    v88 = clip_ops.Int_Tensor(v87)
    v89 = [v88, v47]
    v90 = clip_ops.view_default(v86, v89)
    v91 = clip_ops.linear_default(v90, v7, v6)
    v92 = clip_ops.size_int(v91, v23)
    v93 = [v43, v45, v92]
    v94 = clip_ops.view_default(v91, v93)
    v95 = clip_ops.add_Tensor(v38, v94, alpha=v23)
    v96 = clip_ops.to_dtype(v95, v22, v21, v21, v20)
    v97 = [v26]
    v98 = clip_ops.layer_norm_default(v96, v97, v5, v4, v19, v18)
    v99 = clip_ops.to_dtype(v98, v22, v21, v21, v20)
    v100 = clip_ops.linear_default(v99, v3, v2)
    v103 = clip_ops.quick_gelu(v100, v14)
    v104 = clip_ops.linear_default(v103, v1, v0)
    v105 = clip_ops.add_Tensor(v96, v104, alpha=v23)
    return v105


def text_09(constants, state):
    v0 = constants['value_29']
    v1 = constants['value_30']
    v2 = constants['value_31']
    v3 = constants['value_32']
    v4 = constants['value_33']
    v5 = constants['value_34']
    v6 = constants['value_35']
    v7 = constants['value_36']
    v8 = constants['value_37']
    v9 = constants['value_38']
    v10 = constants['value_39']
    v11 = constants['value_40']
    v12 = 'cpu'
    v13 = constants['value_136']
    v14 = constants['value_141']
    v15 = 0.0
    v16 = 'trunc'
    v17 = constants['value_153']
    v18 = True
    v19 = 1e-05
    v20 = None
    v21 = False
    v22 = 6
    v23 = 1
    v24 = 0
    v25 = 2
    v26 = 512
    v27 = -1
    v28 = 3
    v29 = -2
    v30 = 8
    v31 = clip_ops.to_device(v13, v12, v22, v21, v21, v20)
    v32 = clip_ops.to_device(v31, v12, v22, v21, v21, v20)
    v33 = clip_ops.to_device(v32, v12, v22, v21, v21, v20)
    v34 = clip_ops.to_device(v33, v12, v22, v21, v21, v20)
    v35 = clip_ops.to_device(v34, v12, v22, v21, v21, v20)
    v36 = clip_ops.to_device(v35, v12, v22, v21, v21, v20)
    v37 = clip_ops.to_device(v36, v12, v22, v21, v21, v20)
    v38 = clip_ops.to_device(v37, v12, v22, v21, v21, v20)
    v39 = clip_ops.to_dtype(state, v22, v21, v21, v20)
    v40 = [v26]
    v41 = clip_ops.layer_norm_default(v39, v40, v11, v10, v19, v18)
    v42 = clip_ops.to_dtype(v41, v22, v21, v21, v20)
    v43 = clip_ops.to_device(v38, v12, v22, v21, v21, v20)
    v44 = clip_ops.size_int(v42, v24)
    v45 = clip_ops.NumToTensor_Scalar(v44)
    v46 = clip_ops.size_int(v42, v23)
    v47 = clip_ops.NumToTensor_Scalar(v46)
    v48 = clip_ops.size_int(v42, v25)
    v49 = clip_ops.NumToTensor_Scalar(v48)
    v50 = clip_ops.div_Tensor_mode(v49, v17, rounding_mode=v16)
    v51 = clip_ops.Int_Tensor(v50)
    v52 = clip_ops.size_int(v42, v27)
    v53 = clip_ops.linear_default(v42, v9, v8)
    v54 = [v28, v52]
    v55 = clip_ops.unflatten_int(v53, v27, v54)
    v56 = clip_ops.unsqueeze_default(v55, v24)
    v57 = clip_ops.transpose_int(v56, v24, v29)
    v58 = clip_ops.squeeze_dim(v57, v29)
    v59 = clip_ops.contiguous_default(v58, memory_format=v24)
    v60 = clip_ops.select_int(v59, v24, v24)
    v61 = clip_ops.select_int(v59, v24, v23)
    v62 = clip_ops.select_int(v59, v24, v25)
    v63 = clip_ops.unsqueeze_default(v43, v24)
    v64 = clip_ops.mul_Tensor(v47, v17)
    v65 = clip_ops.Int_Tensor(v64)
    v66 = [v44, v65, v51]
    v67 = clip_ops.view_default(v60, v66)
    v68 = clip_ops.transpose_int(v67, v24, v23)
    v69 = clip_ops.size_int(v61, v24)
    v70 = [v69, v65, v51]
    v71 = clip_ops.view_default(v61, v70)
    v72 = clip_ops.transpose_int(v71, v24, v23)
    v73 = clip_ops.size_int(v62, v24)
    v74 = [v73, v65, v51]
    v75 = clip_ops.view_default(v62, v74)
    v76 = clip_ops.transpose_int(v75, v24, v23)
    v77 = clip_ops.size_int(v72, v23)
    v78 = clip_ops.unsqueeze_default(v63, v24)
    v79 = [v46, v30, v44, v51]
    v80 = clip_ops.view_default(v68, v79)
    v81 = [v46, v30, v77, v51]
    v82 = clip_ops.view_default(v72, v81)
    v83 = clip_ops.view_default(v76, v81)
    v84 = clip_ops.scaled_dot_product_attention_default(v80, v82, v83, v78, v15, v21, scale=v20, enable_gqa=v21)
    v85 = [v25, v24, v23, v28]
    v86 = clip_ops.permute_default(v84, v85)
    v87 = clip_ops.contiguous_default(v86, memory_format=v24)
    v88 = clip_ops.mul_Tensor(v47, v45)
    v89 = clip_ops.Int_Tensor(v88)
    v90 = [v89, v48]
    v91 = clip_ops.view_default(v87, v90)
    v92 = clip_ops.linear_default(v91, v7, v6)
    v93 = clip_ops.size_int(v92, v23)
    v94 = [v44, v46, v93]
    v95 = clip_ops.view_default(v92, v94)
    v96 = clip_ops.add_Tensor(v39, v95, alpha=v23)
    v97 = clip_ops.to_dtype(v96, v22, v21, v21, v20)
    v98 = [v26]
    v99 = clip_ops.layer_norm_default(v97, v98, v5, v4, v19, v18)
    v100 = clip_ops.to_dtype(v99, v22, v21, v21, v20)
    v101 = clip_ops.linear_default(v100, v3, v2)
    v104 = clip_ops.quick_gelu(v101, v14)
    v105 = clip_ops.linear_default(v104, v1, v0)
    v106 = clip_ops.add_Tensor(v97, v105, alpha=v23)
    return v106


def text_10(constants, state):
    v0 = constants['value_17']
    v1 = constants['value_18']
    v2 = constants['value_19']
    v3 = constants['value_20']
    v4 = constants['value_21']
    v5 = constants['value_22']
    v6 = constants['value_23']
    v7 = constants['value_24']
    v8 = constants['value_25']
    v9 = constants['value_26']
    v10 = constants['value_27']
    v11 = constants['value_28']
    v12 = 'cpu'
    v13 = constants['value_136']
    v14 = constants['value_141']
    v15 = 0.0
    v16 = 'trunc'
    v17 = constants['value_153']
    v18 = True
    v19 = 1e-05
    v20 = None
    v21 = False
    v22 = 6
    v23 = 1
    v24 = 0
    v25 = 2
    v26 = 512
    v27 = -1
    v28 = 3
    v29 = -2
    v30 = 8
    v31 = clip_ops.to_device(v13, v12, v22, v21, v21, v20)
    v32 = clip_ops.to_device(v31, v12, v22, v21, v21, v20)
    v33 = clip_ops.to_device(v32, v12, v22, v21, v21, v20)
    v34 = clip_ops.to_device(v33, v12, v22, v21, v21, v20)
    v35 = clip_ops.to_device(v34, v12, v22, v21, v21, v20)
    v36 = clip_ops.to_device(v35, v12, v22, v21, v21, v20)
    v37 = clip_ops.to_device(v36, v12, v22, v21, v21, v20)
    v38 = clip_ops.to_device(v37, v12, v22, v21, v21, v20)
    v39 = clip_ops.to_device(v38, v12, v22, v21, v21, v20)
    v40 = clip_ops.to_dtype(state, v22, v21, v21, v20)
    v41 = [v26]
    v42 = clip_ops.layer_norm_default(v40, v41, v11, v10, v19, v18)
    v43 = clip_ops.to_dtype(v42, v22, v21, v21, v20)
    v44 = clip_ops.to_device(v39, v12, v22, v21, v21, v20)
    v45 = clip_ops.size_int(v43, v24)
    v46 = clip_ops.NumToTensor_Scalar(v45)
    v47 = clip_ops.size_int(v43, v23)
    v48 = clip_ops.NumToTensor_Scalar(v47)
    v49 = clip_ops.size_int(v43, v25)
    v50 = clip_ops.NumToTensor_Scalar(v49)
    v51 = clip_ops.div_Tensor_mode(v50, v17, rounding_mode=v16)
    v52 = clip_ops.Int_Tensor(v51)
    v53 = clip_ops.size_int(v43, v27)
    v54 = clip_ops.linear_default(v43, v9, v8)
    v55 = [v28, v53]
    v56 = clip_ops.unflatten_int(v54, v27, v55)
    v57 = clip_ops.unsqueeze_default(v56, v24)
    v58 = clip_ops.transpose_int(v57, v24, v29)
    v59 = clip_ops.squeeze_dim(v58, v29)
    v60 = clip_ops.contiguous_default(v59, memory_format=v24)
    v61 = clip_ops.select_int(v60, v24, v24)
    v62 = clip_ops.select_int(v60, v24, v23)
    v63 = clip_ops.select_int(v60, v24, v25)
    v64 = clip_ops.unsqueeze_default(v44, v24)
    v65 = clip_ops.mul_Tensor(v48, v17)
    v66 = clip_ops.Int_Tensor(v65)
    v67 = [v45, v66, v52]
    v68 = clip_ops.view_default(v61, v67)
    v69 = clip_ops.transpose_int(v68, v24, v23)
    v70 = clip_ops.size_int(v62, v24)
    v71 = [v70, v66, v52]
    v72 = clip_ops.view_default(v62, v71)
    v73 = clip_ops.transpose_int(v72, v24, v23)
    v74 = clip_ops.size_int(v63, v24)
    v75 = [v74, v66, v52]
    v76 = clip_ops.view_default(v63, v75)
    v77 = clip_ops.transpose_int(v76, v24, v23)
    v78 = clip_ops.size_int(v73, v23)
    v79 = clip_ops.unsqueeze_default(v64, v24)
    v80 = [v47, v30, v45, v52]
    v81 = clip_ops.view_default(v69, v80)
    v82 = [v47, v30, v78, v52]
    v83 = clip_ops.view_default(v73, v82)
    v84 = clip_ops.view_default(v77, v82)
    v85 = clip_ops.scaled_dot_product_attention_default(v81, v83, v84, v79, v15, v21, scale=v20, enable_gqa=v21)
    v86 = [v25, v24, v23, v28]
    v87 = clip_ops.permute_default(v85, v86)
    v88 = clip_ops.contiguous_default(v87, memory_format=v24)
    v89 = clip_ops.mul_Tensor(v48, v46)
    v90 = clip_ops.Int_Tensor(v89)
    v91 = [v90, v49]
    v92 = clip_ops.view_default(v88, v91)
    v93 = clip_ops.linear_default(v92, v7, v6)
    v94 = clip_ops.size_int(v93, v23)
    v95 = [v45, v47, v94]
    v96 = clip_ops.view_default(v93, v95)
    v97 = clip_ops.add_Tensor(v40, v96, alpha=v23)
    v98 = clip_ops.to_dtype(v97, v22, v21, v21, v20)
    v99 = [v26]
    v100 = clip_ops.layer_norm_default(v98, v99, v5, v4, v19, v18)
    v101 = clip_ops.to_dtype(v100, v22, v21, v21, v20)
    v102 = clip_ops.linear_default(v101, v3, v2)
    v105 = clip_ops.quick_gelu(v102, v14)
    v106 = clip_ops.linear_default(v105, v1, v0)
    v107 = clip_ops.add_Tensor(v98, v106, alpha=v23)
    return v107


def text_11(constants, state):
    v0 = constants['value_5']
    v1 = constants['value_6']
    v2 = constants['value_7']
    v3 = constants['value_8']
    v4 = constants['value_9']
    v5 = constants['value_10']
    v6 = constants['value_11']
    v7 = constants['value_12']
    v8 = constants['value_13']
    v9 = constants['value_14']
    v10 = constants['value_15']
    v11 = constants['value_16']
    v12 = 'cpu'
    v13 = constants['value_136']
    v14 = constants['value_141']
    v15 = 0.0
    v16 = 'trunc'
    v17 = constants['value_153']
    v18 = True
    v19 = 1e-05
    v20 = None
    v21 = False
    v22 = 6
    v23 = 1
    v24 = 0
    v25 = 2
    v26 = 512
    v27 = -1
    v28 = 3
    v29 = -2
    v30 = 8
    v31 = clip_ops.to_device(v13, v12, v22, v21, v21, v20)
    v32 = clip_ops.to_device(v31, v12, v22, v21, v21, v20)
    v33 = clip_ops.to_device(v32, v12, v22, v21, v21, v20)
    v34 = clip_ops.to_device(v33, v12, v22, v21, v21, v20)
    v35 = clip_ops.to_device(v34, v12, v22, v21, v21, v20)
    v36 = clip_ops.to_device(v35, v12, v22, v21, v21, v20)
    v37 = clip_ops.to_device(v36, v12, v22, v21, v21, v20)
    v38 = clip_ops.to_device(v37, v12, v22, v21, v21, v20)
    v39 = clip_ops.to_device(v38, v12, v22, v21, v21, v20)
    v40 = clip_ops.to_device(v39, v12, v22, v21, v21, v20)
    v41 = clip_ops.to_dtype(state, v22, v21, v21, v20)
    v42 = [v26]
    v43 = clip_ops.layer_norm_default(v41, v42, v11, v10, v19, v18)
    v44 = clip_ops.to_dtype(v43, v22, v21, v21, v20)
    v45 = clip_ops.to_device(v40, v12, v22, v21, v21, v20)
    v46 = clip_ops.size_int(v44, v24)
    v47 = clip_ops.NumToTensor_Scalar(v46)
    v48 = clip_ops.size_int(v44, v23)
    v49 = clip_ops.NumToTensor_Scalar(v48)
    v50 = clip_ops.size_int(v44, v25)
    v51 = clip_ops.NumToTensor_Scalar(v50)
    v52 = clip_ops.div_Tensor_mode(v51, v17, rounding_mode=v16)
    v53 = clip_ops.Int_Tensor(v52)
    v54 = clip_ops.size_int(v44, v27)
    v55 = clip_ops.linear_default(v44, v9, v8)
    v56 = [v28, v54]
    v57 = clip_ops.unflatten_int(v55, v27, v56)
    v58 = clip_ops.unsqueeze_default(v57, v24)
    v59 = clip_ops.transpose_int(v58, v24, v29)
    v60 = clip_ops.squeeze_dim(v59, v29)
    v61 = clip_ops.contiguous_default(v60, memory_format=v24)
    v62 = clip_ops.select_int(v61, v24, v24)
    v63 = clip_ops.select_int(v61, v24, v23)
    v64 = clip_ops.select_int(v61, v24, v25)
    v65 = clip_ops.unsqueeze_default(v45, v24)
    v66 = clip_ops.mul_Tensor(v49, v17)
    v67 = clip_ops.Int_Tensor(v66)
    v68 = [v46, v67, v53]
    v69 = clip_ops.view_default(v62, v68)
    v70 = clip_ops.transpose_int(v69, v24, v23)
    v71 = clip_ops.size_int(v63, v24)
    v72 = [v71, v67, v53]
    v73 = clip_ops.view_default(v63, v72)
    v74 = clip_ops.transpose_int(v73, v24, v23)
    v75 = clip_ops.size_int(v64, v24)
    v76 = [v75, v67, v53]
    v77 = clip_ops.view_default(v64, v76)
    v78 = clip_ops.transpose_int(v77, v24, v23)
    v79 = clip_ops.size_int(v74, v23)
    v80 = clip_ops.unsqueeze_default(v65, v24)
    v81 = [v48, v30, v46, v53]
    v82 = clip_ops.view_default(v70, v81)
    v83 = [v48, v30, v79, v53]
    v84 = clip_ops.view_default(v74, v83)
    v85 = clip_ops.view_default(v78, v83)
    v86 = clip_ops.scaled_dot_product_attention_default(v82, v84, v85, v80, v15, v21, scale=v20, enable_gqa=v21)
    v87 = [v25, v24, v23, v28]
    v88 = clip_ops.permute_default(v86, v87)
    v89 = clip_ops.contiguous_default(v88, memory_format=v24)
    v90 = clip_ops.mul_Tensor(v49, v47)
    v91 = clip_ops.Int_Tensor(v90)
    v92 = [v91, v50]
    v93 = clip_ops.view_default(v89, v92)
    v94 = clip_ops.linear_default(v93, v7, v6)
    v95 = clip_ops.size_int(v94, v23)
    v96 = [v46, v48, v95]
    v97 = clip_ops.view_default(v94, v96)
    v98 = clip_ops.add_Tensor(v41, v97, alpha=v23)
    v99 = clip_ops.to_dtype(v98, v22, v21, v21, v20)
    v100 = [v26]
    v101 = clip_ops.layer_norm_default(v99, v100, v5, v4, v19, v18)
    v102 = clip_ops.to_dtype(v101, v22, v21, v21, v20)
    v103 = clip_ops.linear_default(v102, v3, v2)
    v106 = clip_ops.quick_gelu(v103, v14)
    v107 = clip_ops.linear_default(v106, v1, v0)
    v108 = clip_ops.add_Tensor(v99, v107, alpha=v23)
    return v108
