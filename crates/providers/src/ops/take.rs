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

//! An op selecting positions along the last axis.

use ndarray::Axis;
use thiserror::Error;

use super::{ProgramOp, QISKIT};
use crate::tensor::{DType, Dim, Tensor, TensorError, TensorType};

/// Why a [`Take`] could not be built or applied.
#[derive(Debug, Error)]
pub enum TakeError {
    /// A take selects at least one position.
    #[error("a take selects at least one position")]
    NoIndices,

    /// The operand has no axes to select along.
    #[error("a take selects along the last axis, and the operand has none")]
    NoAxis,

    /// The operand's last axis is not of a known fixed size.
    #[error("a take selects along a fixed last axis, got {0}")]
    UnknownAxis(Dim),

    /// An index is out of the last axis's bounds.
    #[error("index {index} is out of bounds of the last axis, which has {len} positions")]
    OutOfBounds { index: usize, len: usize },

    /// The operand is of a dtype a take cannot gather from.
    #[error("a {dtype} operand has no take implementation")]
    UnsupportedDType { dtype: DType },

    /// A tensor operation failed.
    #[error(transparent)]
    Tensor(#[from] TensorError),
}

/// Select positions along the operand's last axis, in the order given.
///
/// This is how an emit's placed factors are read out of its distribution's sample: the sample
/// holds every factor, and a take selects the slots one emission places.
#[derive(Clone, Debug)]
pub struct Take {
    indices: Vec<usize>,
}

impl Take {
    /// Select `indices` along the last axis.
    pub fn new(indices: impl IntoIterator<Item = usize>) -> Result<Self, TakeError> {
        let indices: Vec<usize> = indices.into_iter().collect();
        if indices.is_empty() {
            return Err(TakeError::NoIndices);
        }
        Ok(Self { indices })
    }

    /// Return the selected positions, in result order.
    pub fn indices(&self) -> &[usize] {
        &self.indices
    }

    /// Validate `indices` against a last axis of `len` positions.
    fn check_bounds(&self, len: usize) -> Result<(), TakeError> {
        match self.indices.iter().find(|&&index| index >= len) {
            Some(&index) => Err(TakeError::OutOfBounds { index, len }),
            None => Ok(()),
        }
    }
}

impl ProgramOp for Take {
    type Error = TakeError;

    fn name(&self) -> &str {
        "take"
    }
    fn namespace(&self) -> &str {
        QISKIT
    }
    fn describe(&self) -> Option<String> {
        let indices: Vec<String> = self.indices.iter().map(usize::to_string).collect();
        Some(format!("indices=[{}]", indices.join(", ")))
    }
    fn arity(&self) -> usize {
        1
    }
    fn has_builtin_eval(&self) -> bool {
        true
    }
    fn infer_output_types(&self, inputs: &[TensorType]) -> Result<Vec<TensorType>, Self::Error> {
        crate::unpack_operands!(self, inputs, [x]);
        let (last, leading) = x.shape.split_last().ok_or(TakeError::NoAxis)?;
        let &Dim::Fixed(len) = last else {
            return Err(TakeError::UnknownAxis(*last));
        };
        self.check_bounds(len)?;
        let mut shape = leading.to_vec();
        shape.push(Dim::Fixed(self.indices.len()));
        Ok(vec![TensorType {
            dtype: x.dtype,
            shape,
        }])
    }
    fn eval(&self, args: &[Tensor]) -> Result<Vec<Tensor>, Self::Error> {
        crate::unpack_operands!(self, args, [x]);
        macro_rules! select_last {
            ($variant:ident, $array:expr) => {{
                let axis = Axis($array.ndim().checked_sub(1).ok_or(TakeError::NoAxis)?);
                self.check_bounds($array.len_of(axis))?;
                Ok(vec![Tensor::$variant(
                    $array.select(axis, &self.indices).into_shared(),
                )])
            }};
        }
        match x {
            Tensor::Pauli(pauli) => {
                let (&len, _) = pauli.shape().split_last().ok_or(TakeError::NoAxis)?;
                self.check_bounds(len)?;
                Ok(vec![Tensor::Pauli(pauli.take_last(&self.indices))])
            }
            Tensor::U8(array) => select_last!(U8, array),
            Tensor::U16(array) => select_last!(U16, array),
            Tensor::U32(array) => select_last!(U32, array),
            Tensor::U64(array) => select_last!(U64, array),
            Tensor::I8(array) => select_last!(I8, array),
            Tensor::I16(array) => select_last!(I16, array),
            Tensor::I32(array) => select_last!(I32, array),
            Tensor::I64(array) => select_last!(I64, array),
            Tensor::F32(array) => select_last!(F32, array),
            Tensor::F64(array) => select_last!(F64, array),
            Tensor::C64(array) => select_last!(C64, array),
            Tensor::C128(array) => select_last!(C128, array),
            other => Err(TakeError::UnsupportedDType {
                dtype: other.dtype(),
            }),
        }
    }
}

#[cfg(test)]
mod test {
    use super::*;
    use crate::tensor::PauliTensor;

    #[test]
    fn test_take_selects_along_the_last_axis_in_the_order_given() {
        let take = Take::new([2, 0, 2]).unwrap();
        let out = take.eval(&[Tensor::from([10.0_f64, 11.0, 12.0])]).unwrap();
        assert_eq!(out, vec![Tensor::from([12.0_f64, 10.0, 12.0])]);
    }

    #[test]
    fn test_take_keeps_the_leading_axes() {
        let pauli = PauliTensor::from_codes([0, 1, 2, 3, 3, 2], &[2, 3]).unwrap();
        let out = Take::new([1])
            .unwrap()
            .eval(&[Tensor::Pauli(pauli)])
            .unwrap();
        let Tensor::Pauli(selected) = &out[0] else {
            panic!("the dtype is kept")
        };
        assert_eq!(selected.shape(), [2, 1]);
        assert_eq!(selected.to_codes(), [1, 3]);
    }

    #[test]
    fn test_take_checks_its_bounds_when_the_instruction_is_added() {
        let take = Take::new([3]).unwrap();
        let err = take
            .infer_output_types(&[TensorType {
                dtype: DType::Pauli,
                shape: vec![Dim::Fixed(2)],
            }])
            .unwrap_err();
        assert!(matches!(err, TakeError::OutOfBounds { index: 3, len: 2 }));

        let err = take
            .infer_output_types(&[TensorType {
                dtype: DType::F64,
                shape: vec![],
            }])
            .unwrap_err();
        assert!(matches!(err, TakeError::NoAxis));
    }
}
