//! Quantized tensors. Their formats and rounding are Burn's, so Burn's own CPU backend quantizes
//! and moves them, on the host. The device gets the values in `F32` the first time an operation
//! asks for them: this saves neither memory nor time over the original weights.

use crate::{Forja, ForjaDevice, ForjaTensor};
use burn_backend::ops::{FloatTensorOps, IntTensorOps, QTensorOps};
use burn_backend::quantization::{QuantScheme, QuantizationParametersPrimitive};
use burn_backend::{
    DType, ExecutionError, FloatDType, IntDType, Shape, Slice, TensorData, TensorMetadata,
};
use burn_flex::{Flex, FlexDevice, FlexQTensor, FlexTensor};
use std::sync::{Arc, OnceLock};

/// A quantized tensor.
#[derive(Clone, Debug)]
pub struct ForjaQTensor {
    codes: FlexQTensor,
    device: ForjaDevice,
    values: Arc<OnceLock<ForjaTensor>>,
}

type Q = ForjaQTensor;

impl TensorMetadata for ForjaQTensor {
    type Device = ForjaDevice;
    fn dtype(&self) -> DType {
        self.codes.dtype()
    }
    fn shape(&self) -> Shape {
        self.codes.shape()
    }
    fn device(&self) -> ForjaDevice {
        self.device
    }
    fn can_mut(&self) -> bool {
        false
    }
}

impl ForjaQTensor {
    fn new(codes: FlexQTensor, device: ForjaDevice) -> Q {
        Q {
            codes,
            device,
            values: Default::default(),
        }
    }
    fn moved(self, f: impl FnOnce(FlexQTensor) -> FlexQTensor) -> Q {
        Q::new(f(self.codes), self.device)
    }
}

fn host(x: &ForjaTensor) -> TensorData {
    TensorData::from_bytes_vec(x.t.to_bytes(), x.shape(), x.dtype())
}
fn floats(x: &ForjaTensor) -> FlexTensor {
    Flex::float_from_data(host(x), &FlexDevice)
}
fn indices(x: &ForjaTensor) -> FlexTensor {
    Flex::int_from_data(host(&x.cast(IntDType::I64)), &FlexDevice)
}

impl QTensorOps<Forja> for Forja {
    fn q_from_data(data: TensorData, device: &ForjaDevice) -> Q {
        Q::new(Flex::q_from_data(data, &FlexDevice), *device)
    }
    fn quantize(
        x: ForjaTensor,
        scheme: &QuantScheme,
        qparams: QuantizationParametersPrimitive<Forja>,
    ) -> Q {
        let qparams = QuantizationParametersPrimitive {
            scales: floats(&qparams.scales),
            coarser: qparams.coarser.as_ref().map(floats),
        };
        Q::new(Flex::quantize(floats(&x), scheme, qparams), x.device)
    }
    fn quantize_dynamic(x: ForjaTensor, scheme: &QuantScheme) -> Q {
        Q::new(Flex::quantize_dynamic(floats(&x), scheme), x.device)
    }
    fn dequantize(x: Q, dtype: FloatDType) -> ForjaTensor {
        let values = x.values.get_or_init(|| {
            let y = Flex::dequantize(x.codes.clone(), FloatDType::F32);
            ForjaTensor::from_data(y.into_data(), &x.device)
        });
        values.cast(dtype)
    }
    fn q_to_device(x: Q, device: &ForjaDevice) -> Q {
        if x.device == *device {
            x
        } else {
            Q::new(x.codes, *device)
        }
    }
    async fn q_into_data(x: Q) -> Result<TensorData, ExecutionError> {
        Flex::q_into_data(x.codes).await
    }

    fn q_reshape(x: Q, shape: Shape) -> Q {
        x.moved(|q| Flex::q_reshape(q, shape))
    }
    fn q_expand(x: Q, shape: Shape) -> Q {
        x.moved(|q| Flex::q_expand(q, shape))
    }
    fn q_swap_dims(x: Q, a: usize, b: usize) -> Q {
        x.moved(|q| Flex::q_swap_dims(q, a, b))
    }
    fn q_permute(x: Q, axes: &[usize]) -> Q {
        x.moved(|q| Flex::q_permute(q, axes))
    }
    fn q_flip(x: Q, axes: &[usize]) -> Q {
        x.moved(|q| Flex::q_flip(q, axes))
    }
    fn q_slice(x: Q, slices: &[Slice]) -> Q {
        x.moved(|q| Flex::q_slice(q, slices))
    }
    fn q_select(x: Q, dim: usize, idx: ForjaTensor) -> Q {
        x.moved(|q| Flex::q_select(q, dim, indices(&idx)))
    }
    fn q_gather(dim: usize, x: Q, idx: ForjaTensor) -> Q {
        x.moved(|q| Flex::q_gather(dim, q, indices(&idx)))
    }
}
