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

//! An op gathering entries of a constant table by discrete operands.

use ndarray::ArrayD;
use thiserror::Error;

use super::{ProgramOp, QISKIT};
use crate::tensor::{
    DType, Dim, PauliTensor, Tensor, TensorError, TensorType, broadcast_dims, broadcast_shape,
};

/// Why a [`Lookup`] could not be built or applied.
#[derive(Debug, Error)]
pub enum LookupError {
    /// A lookup indexes with at least one operand.
    #[error("a lookup indexes with at least one operand")]
    NoOperands,

    /// The table's first axis does not address every joint operand value.
    #[error(
        "a table of {rows} rows cannot serve {arity} Pauli operand(s), which address {expected}"
    )]
    WrongTableLen {
        rows: usize,
        arity: usize,
        expected: usize,
    },

    /// An operand is not of a dtype a lookup can index with.
    #[error("operand {operand}: a lookup indexes with Pauli operands, got {dtype}")]
    UnsupportedIndex { operand: usize, dtype: DType },

    /// The table is of a dtype a lookup cannot gather from.
    #[error("a {dtype} table has no lookup implementation")]
    UnsupportedTable { dtype: DType },

    /// The operand shapes do not broadcast.
    #[error(transparent)]
    Tensor(#[from] TensorError),
}

/// Gather entries of a constant table, jointly indexed by discrete operands.
///
/// The operands are Pauli tensors, one per index position, broadcast together. Each element's
/// entry is addressed by the base-4 number whose digits are the operands' two-bit codes in operand
/// order, first operand most significant. The table's first axis has one row per address, and the
/// remaining axes are the entry's own; the result appends them to the broadcast operand shape.
///
/// This is the workhorse of discrete virtual-gate algebra: conjugation by a constant Clifford is a
/// table per output wire, a Pauli product is the 16-row XOR table, and the boundary conversion of
/// a Pauli into its matrix is a `[4, 2, 2]` table.
#[derive(Clone, Debug)]
pub struct Lookup {
    table: Tensor,
    arity: usize,
}

impl Lookup {
    /// Gather from `table` indexed jointly by `arity` Pauli operands.
    pub fn new(table: Tensor, arity: usize) -> Result<Self, LookupError> {
        if arity == 0 {
            return Err(LookupError::NoOperands);
        }
        if matches!(table.dtype(), DType::Bit | DType::Key(_)) {
            return Err(LookupError::UnsupportedTable {
                dtype: table.dtype(),
            });
        }
        let expected = 4_usize.pow(arity as u32);
        let rows = concrete_shape(&table).first().copied().unwrap_or(1);
        if concrete_shape(&table).is_empty() || rows != expected {
            return Err(LookupError::WrongTableLen {
                rows,
                arity,
                expected,
            });
        }
        Ok(Self { table, arity })
    }

    /// Return the 16-row table of the phaseless Pauli product, `lookup(p, q) = pq`.
    pub fn pauli_product() -> Self {
        let codes = (0..16).map(|joint: u8| (joint >> 2) ^ (joint & 3));
        let table = PauliTensor::from_codes(codes, &[16]).expect("16 codes fill 16 rows");
        Self::new(Tensor::Pauli(table), 2).expect("a 16-row table serves two operands")
    }

    /// Return the table this op gathers from.
    pub fn table(&self) -> &Tensor {
        &self.table
    }

    /// Return the shape of one gathered entry.
    fn entry_shape(&self) -> Vec<usize> {
        concrete_shape(&self.table)[1..].to_vec()
    }
}

/// Return the shape of a concrete tensor, as plain sizes.
fn concrete_shape(tensor: &Tensor) -> Vec<usize> {
    tensor
        .tensor_type()
        .shape
        .iter()
        .map(|dim| match dim {
            Dim::Fixed(size) => *size,
            _ => unreachable!("a concrete tensor has fixed dims"),
        })
        .collect()
}

/// Gather the row of a flat table addressed by each element's joint code into one preallocated
/// buffer, so no intermediate index list is built and the output never reallocates.
fn gather<T: Clone>(flat: &[T], codes: &[Vec<u8>], total: usize, entry_size: usize) -> Vec<T> {
    let mut gathered = Vec::with_capacity(total * entry_size);
    for element in 0..total {
        let index = codes
            .iter()
            .fold(0, |joint, operand| joint * 4 + operand[element] as usize);
        gathered.extend_from_slice(&flat[index * entry_size..(index + 1) * entry_size]);
    }
    gathered
}

/// Gather `entry_size`-element rows of a flat standard-layout array by joint codes.
macro_rules! gather_rows {
    ($variant:ident, $array:expr, $codes:expr, $total:expr, $entry_size:expr, $out_shape:expr) => {{
        let standard = $array.as_standard_layout();
        let flat = standard.as_slice().expect("standard layout is contiguous");
        Ok(vec![Tensor::$variant(
            ArrayD::from_shape_vec($out_shape, gather(flat, $codes, $total, $entry_size))
                .expect("the gathered elements fill the result shape")
                .into_shared(),
        )])
    }};
}

impl ProgramOp for Lookup {
    type Error = LookupError;

    fn name(&self) -> &str {
        "lookup"
    }
    fn namespace(&self) -> &str {
        QISKIT
    }
    fn describe(&self) -> Option<String> {
        let shape: Vec<String> = concrete_shape(&self.table)
            .iter()
            .map(usize::to_string)
            .collect();
        Some(format!(
            "table={}[{}]",
            self.table.dtype(),
            shape.join(", ")
        ))
    }
    fn arity(&self) -> usize {
        self.arity
    }
    fn has_builtin_eval(&self) -> bool {
        true
    }
    fn infer_output_types(&self, inputs: &[TensorType]) -> Result<Vec<TensorType>, Self::Error> {
        let mut shape: Vec<Dim> = Vec::new();
        for (operand, input) in inputs.iter().enumerate() {
            if input.dtype != DType::Pauli {
                return Err(LookupError::UnsupportedIndex {
                    operand,
                    dtype: input.dtype,
                });
            }
            shape = broadcast_dims(&shape, &input.shape)?;
        }
        shape.extend(self.entry_shape().into_iter().map(Dim::Fixed));
        Ok(vec![TensorType {
            dtype: self.table.dtype(),
            shape,
        }])
    }
    fn eval(&self, args: &[Tensor]) -> Result<Vec<Tensor>, Self::Error> {
        let paulis: Vec<&PauliTensor> = args
            .iter()
            .enumerate()
            .map(|(operand, arg)| match arg {
                Tensor::Pauli(pauli) => Ok(pauli),
                other => Err(LookupError::UnsupportedIndex {
                    operand,
                    dtype: other.dtype(),
                }),
            })
            .collect::<Result<_, _>>()?;
        let mut shape: Vec<usize> = Vec::new();
        for pauli in &paulis {
            shape = broadcast_shape(&shape, pauli.shape())?;
        }
        let codes: Vec<Vec<u8>> = paulis
            .iter()
            .map(|pauli| Ok(pauli.broadcast_to(&shape)?.to_codes()))
            .collect::<Result<_, TensorError>>()?;
        let codes = &codes;
        let total: usize = shape.iter().product();

        let entry_shape = self.entry_shape();
        let entry_size: usize = entry_shape.iter().product();
        let out_shape: Vec<usize> = shape.iter().chain(&entry_shape).copied().collect();
        match &self.table {
            Tensor::Pauli(table) => {
                let flat = table.to_codes();
                let gathered = gather(&flat, codes, total, entry_size);
                Ok(vec![Tensor::Pauli(PauliTensor::from_codes(
                    gathered, &out_shape,
                )?)])
            }
            Tensor::U8(table) => gather_rows!(U8, table, codes, total, entry_size, out_shape),
            Tensor::U16(table) => gather_rows!(U16, table, codes, total, entry_size, out_shape),
            Tensor::U32(table) => gather_rows!(U32, table, codes, total, entry_size, out_shape),
            Tensor::U64(table) => gather_rows!(U64, table, codes, total, entry_size, out_shape),
            Tensor::I8(table) => gather_rows!(I8, table, codes, total, entry_size, out_shape),
            Tensor::I16(table) => gather_rows!(I16, table, codes, total, entry_size, out_shape),
            Tensor::I32(table) => gather_rows!(I32, table, codes, total, entry_size, out_shape),
            Tensor::I64(table) => gather_rows!(I64, table, codes, total, entry_size, out_shape),
            Tensor::F32(table) => gather_rows!(F32, table, codes, total, entry_size, out_shape),
            Tensor::F64(table) => gather_rows!(F64, table, codes, total, entry_size, out_shape),
            Tensor::C64(table) => gather_rows!(C64, table, codes, total, entry_size, out_shape),
            Tensor::C128(table) => gather_rows!(C128, table, codes, total, entry_size, out_shape),
            other => Err(LookupError::UnsupportedTable {
                dtype: other.dtype(),
            }),
        }
    }
}

#[cfg(test)]
mod test {
    use super::*;

    /// Return a Pauli tensor of `codes` with their count as its shape.
    fn paulis(codes: &[u8]) -> Tensor {
        Tensor::Pauli(
            PauliTensor::from_codes(codes.iter().copied(), &[codes.len()])
                .expect("one code per element"),
        )
    }

    /// Return the codes of a Pauli tensor.
    fn codes(tensor: &Tensor) -> Vec<u8> {
        let Tensor::Pauli(pauli) = tensor else {
            panic!("{tensor:?} is not a Pauli tensor")
        };
        pauli.to_codes()
    }

    #[test]
    fn test_a_table_must_address_every_joint_value() {
        let table = PauliTensor::from_codes(0..4, &[4]).unwrap();
        assert!(Lookup::new(Tensor::Pauli(table.clone()), 1).is_ok());
        assert!(matches!(
            Lookup::new(Tensor::Pauli(table.clone()), 2),
            Err(LookupError::WrongTableLen {
                rows: 4,
                arity: 2,
                expected: 16,
            })
        ));
        assert!(matches!(
            Lookup::new(Tensor::Pauli(table), 0),
            Err(LookupError::NoOperands)
        ));
    }

    #[test]
    fn test_a_single_operand_lookup_permutes() {
        // The table swaps X and Z and fixes I and Y: conjugation by a Hadamard.
        let table = paulis(&[0, 2, 1, 3]);
        let lookup = Lookup::new(table, 1).unwrap();
        assert_eq!(lookup.full_name(), "qiskit.lookup");
        let out = lookup.eval(&[paulis(&[0, 1, 2, 3])]).unwrap();
        assert_eq!(codes(&out[0]), [0, 2, 1, 3]);
    }

    #[test]
    fn test_the_pauli_product_is_the_xor_table() {
        let product = Lookup::pauli_product();
        let lhs = paulis(&[0, 1, 2, 3]);
        let rhs = paulis(&[3, 3, 3, 3]);
        let out = product.eval(&[lhs, rhs]).unwrap();
        assert_eq!(codes(&out[0]), [3, 2, 1, 0], "multiplying by Y inverts");
    }

    #[test]
    fn test_operands_broadcast_together() {
        let product = Lookup::pauli_product();
        let scalar = Tensor::Pauli(PauliTensor::from_codes([1], &[]).unwrap());
        let out = product.eval(&[paulis(&[0, 1, 2, 3]), scalar]).unwrap();
        assert_eq!(codes(&out[0]), [1, 0, 3, 2], "a scalar Z multiplies each");
    }

    #[test]
    fn test_an_entry_may_have_its_own_axes() {
        // A [4, 2] F64 table: each Pauli maps to a pair.
        let table = Tensor::from(
            ArrayD::from_shape_vec(vec![4, 2], vec![0.0_f64, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5])
                .unwrap(),
        );
        let lookup = Lookup::new(table, 1).unwrap();

        let out_type = lookup
            .infer_output_types(&[TensorType {
                dtype: DType::Pauli,
                shape: vec![Dim::Fixed(3)],
            }])
            .unwrap();
        assert_eq!(
            out_type,
            vec![TensorType {
                dtype: DType::F64,
                shape: vec![Dim::Fixed(3), Dim::Fixed(2)],
            }]
        );

        let out = lookup.eval(&[paulis(&[3, 0, 3])]).unwrap();
        assert_eq!(
            out[0],
            Tensor::from(
                ArrayD::from_shape_vec(vec![3, 2], vec![3.0_f64, 3.5, 0.0, 0.5, 3.0, 3.5]).unwrap()
            )
        );
    }

    #[test]
    fn test_a_non_pauli_operand_is_rejected() {
        let lookup = Lookup::pauli_product();
        let err = lookup
            .infer_output_types(&[
                TensorType {
                    dtype: DType::Pauli,
                    shape: vec![],
                },
                TensorType {
                    dtype: DType::F64,
                    shape: vec![],
                },
            ])
            .unwrap_err();
        assert!(matches!(
            err,
            LookupError::UnsupportedIndex {
                operand: 1,
                dtype: DType::F64,
            }
        ));
    }
}
