// This code is part of Qiskit.
//
// (C) Copyright IBM 2026
//
// This code is licensed under the Apache License, Version 2.0. You may
// obtain a copy of this license in the LICENSE.txt file in the root directory
// of this source tree or at https://www.apache.org/licenses/LICENSE-2.0.
//
// Any modifications or derivative works of this code must retain this
// copyright notice, and modified files need to carry a notice indicating
// that they have been altered from the originals.

//! An op joining operands along their last axis.

use thiserror::Error;

use super::{ProgramOp, QISKIT};
use crate::tensor::{
    DType, Dim, PauliTensor, Tensor, TensorError, TensorType, broadcast_dims, broadcast_shape,
};

/// Why a [`Concat`] could not be built or applied.
#[derive(Debug, Error)]
pub enum ConcatError {
    /// A concat joins at least one operand.
    #[error("a concat joins at least one operand")]
    NoOperands,

    /// An operand has no last axis to join along.
    #[error("operand {operand}: a concat joins along the last axis, and the operand has none")]
    NoAxis { operand: usize },

    /// An operand's last axis is not of a known fixed size.
    #[error("operand {operand}: a concat joins fixed last axes, got {dim}")]
    UnknownAxis { operand: usize, dim: Dim },

    /// Two operands disagree on dtype.
    #[error("operand {operand}: a concat joins one dtype, got {dtype} after {first}")]
    MixedDTypes {
        operand: usize,
        dtype: DType,
        first: DType,
    },

    /// The operands are of a dtype a concat cannot join.
    #[error("a {dtype} operand has no concat implementation")]
    UnsupportedDType { dtype: DType },

    /// The leading shapes do not broadcast.
    #[error(transparent)]
    Tensor(#[from] TensorError),
}

/// Join operands along their last axis, broadcasting the leading axes together.
///
/// This is how a collect's factor axis is reassembled: each arriving virtual gate is one slot wide,
/// and a concat lines them up in the collect's factor order.
#[derive(Clone, Debug)]
pub struct Concat {
    arity: usize,
}

impl Concat {
    /// Join `arity` operands.
    pub fn new(arity: usize) -> Result<Self, ConcatError> {
        if arity == 0 {
            return Err(ConcatError::NoOperands);
        }
        Ok(Self { arity })
    }
}

impl ProgramOp for Concat {
    type Error = ConcatError;

    fn name(&self) -> &str {
        "concat"
    }
    fn namespace(&self) -> &str {
        QISKIT
    }
    fn arity(&self) -> usize {
        self.arity
    }
    fn has_builtin_eval(&self) -> bool {
        true
    }
    fn infer_output_types(&self, inputs: &[TensorType]) -> Result<Vec<TensorType>, Self::Error> {
        let first = inputs.first().ok_or(ConcatError::NoOperands)?.dtype;
        let mut leading: Vec<Dim> = Vec::new();
        let mut total = 0;
        for (operand, input) in inputs.iter().enumerate() {
            if input.dtype != first {
                return Err(ConcatError::MixedDTypes {
                    operand,
                    dtype: input.dtype,
                    first,
                });
            }
            let (last, rest) = input
                .shape
                .split_last()
                .ok_or(ConcatError::NoAxis { operand })?;
            let &Dim::Fixed(len) = last else {
                return Err(ConcatError::UnknownAxis {
                    operand,
                    dim: *last,
                });
            };
            total += len;
            leading = broadcast_dims(&leading, rest)?;
        }
        leading.push(Dim::Fixed(total));
        Ok(vec![TensorType {
            dtype: first,
            shape: leading,
        }])
    }
    fn eval(&self, args: &[Tensor]) -> Result<Vec<Tensor>, Self::Error> {
        // The spike joins Pauli operands; other dtypes can follow when something needs them.
        let paulis: Vec<&PauliTensor> = args
            .iter()
            .map(|arg| match arg {
                Tensor::Pauli(pauli) => Ok(pauli),
                other => Err(ConcatError::UnsupportedDType {
                    dtype: other.dtype(),
                }),
            })
            .collect::<Result<_, _>>()?;
        let mut leading: Vec<usize> = Vec::new();
        for (operand, pauli) in paulis.iter().enumerate() {
            let (_, rest) = pauli
                .shape()
                .split_last()
                .ok_or(ConcatError::NoAxis { operand })?;
            leading = broadcast_shape(&leading, rest)?;
        }
        let stretched: Vec<PauliTensor> = paulis
            .iter()
            .map(|pauli| {
                let len = *pauli.shape().last().expect("every operand has a last axis");
                let mut shape = leading.clone();
                shape.push(len);
                pauli.broadcast_to(&shape)
            })
            .collect::<Result<_, TensorError>>()?;
        let parts: Vec<&PauliTensor> = stretched.iter().collect();
        Ok(vec![Tensor::Pauli(PauliTensor::concat_last(&parts))])
    }
}

#[cfg(test)]
mod test {
    use super::*;

    fn paulis(codes: &[u8], shape: &[usize]) -> Tensor {
        Tensor::Pauli(PauliTensor::from_codes(codes.iter().copied(), shape).unwrap())
    }

    fn codes(tensor: &Tensor) -> (Vec<u8>, Vec<usize>) {
        let Tensor::Pauli(pauli) = tensor else {
            panic!("{tensor:?} is not a Pauli tensor")
        };
        (pauli.to_codes(), pauli.shape().to_vec())
    }

    #[test]
    fn test_concat_joins_last_axes_in_operand_order() {
        let out = Concat::new(2)
            .unwrap()
            .eval(&[paulis(&[0, 1], &[2, 1]), paulis(&[2, 3], &[2, 1])])
            .unwrap();
        assert_eq!(codes(&out[0]), (vec![0, 2, 1, 3], vec![2, 2]));
    }

    #[test]
    fn test_concat_broadcasts_the_leading_axes() {
        // A constant identity slot stretches over the samples axis.
        let out = Concat::new(2)
            .unwrap()
            .eval(&[paulis(&[1, 2], &[2, 1]), paulis(&[0], &[1])])
            .unwrap();
        assert_eq!(codes(&out[0]), (vec![1, 0, 2, 0], vec![2, 2]));
    }

    #[test]
    fn test_concat_types_sum_the_last_axes() {
        // The leading axes have to broadcast pairwise, which keeps two bounded axes apart just as
        // it does everywhere else; fixed leading axes are the operating regime.
        let ty = |len| TensorType {
            dtype: DType::Pauli,
            shape: vec![Dim::Fixed(16), Dim::Fixed(len)],
        };
        let out = Concat::new(3)
            .unwrap()
            .infer_output_types(&[ty(1), ty(2), ty(1)])
            .unwrap();
        assert_eq!(out, vec![ty(4)]);
    }

    #[test]
    fn test_concat_refuses_mixed_dtypes() {
        let err = Concat::new(2)
            .unwrap()
            .infer_output_types(&[
                TensorType {
                    dtype: DType::Pauli,
                    shape: vec![Dim::Fixed(1)],
                },
                TensorType {
                    dtype: DType::F64,
                    shape: vec![Dim::Fixed(1)],
                },
            ])
            .unwrap_err();
        assert!(matches!(
            err,
            ConcatError::MixedDTypes {
                operand: 1,
                dtype: DType::F64,
                first: DType::Pauli,
            }
        ));
    }
}
