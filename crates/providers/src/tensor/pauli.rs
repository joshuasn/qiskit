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

//! Packed storage for an array of Pauli operators.

use super::{BitTensor, TensorError};

/// A dense array of single-qubit Pauli operators, without phase.
///
/// Each element is stored in the symplectic representation as a pair of bits `(x, z)`.
#[derive(Clone, Debug, PartialEq)]
pub struct PauliTensor {
    x: BitTensor,
    z: BitTensor,
}

impl PauliTensor {
    /// Return a tensor of logical shape `shape` over the bits `x` and `z`, each taken in row-major
    /// order.
    ///
    /// Returns [`TensorError::BitCount`] if `x` or `z` does not yield one bit per element of
    /// `shape`.
    pub fn from_bools<X, Z>(x: X, z: Z, shape: &[usize]) -> Result<Self, TensorError>
    where
        X: IntoIterator<Item = bool>,
        X::IntoIter: ExactSizeIterator,
        Z: IntoIterator<Item = bool>,
        Z::IntoIter: ExactSizeIterator,
    {
        Ok(Self {
            x: BitTensor::from_bools(x, shape)?,
            z: BitTensor::from_bools(z, shape)?,
        })
    }

    /// Return the logical shape of this tensor.
    pub fn shape(&self) -> &[usize] {
        self.x.shape()
    }

    /// Return the `x` bits of this tensor.
    pub fn x(&self) -> &BitTensor {
        &self.x
    }

    /// Return the `z` bits of this tensor.
    pub fn z(&self) -> &BitTensor {
        &self.z
    }

    /// Return each element as the two-bit code `(x << 1) | z`, in row-major order.
    ///
    /// The codes are `0` for I, `1` for Z, `2` for X and `3` for Y.
    pub fn to_codes(&self) -> Vec<u8> {
        self.x
            .to_bool_vec()
            .into_iter()
            .zip(self.z.to_bool_vec())
            .map(|(x, z)| ((x as u8) << 1) | z as u8)
            .collect()
    }

    /// Return a tensor of logical shape `shape` over two-bit codes `(x << 1) | z`, taken in
    /// row-major order.
    ///
    /// Returns [`TensorError::BitCount`] if `codes` does not yield one code per element of `shape`.
    pub fn from_codes<I>(codes: I, shape: &[usize]) -> Result<Self, TensorError>
    where
        I: IntoIterator<Item = u8>,
        I::IntoIter: ExactSizeIterator + Clone,
    {
        let codes = codes.into_iter();
        Self::from_bools(
            codes.clone().map(|code| code & 2 != 0),
            codes.map(|code| code & 1 != 0),
            shape,
        )
    }

    /// Join tensors along their last axis, without unpacking any row.
    ///
    /// # Panics
    ///
    /// Panics if `parts` is empty, if a part has no axes, or if two parts differ in their leading
    /// shape.
    pub fn concat_last(parts: &[&Self]) -> Self {
        let x: Vec<&BitTensor> = parts.iter().map(|part| part.x()).collect();
        let z: Vec<&BitTensor> = parts.iter().map(|part| part.z()).collect();
        Self {
            x: BitTensor::concat_last(&x),
            z: BitTensor::concat_last(&z),
        }
    }

    /// Select positions along the last axis, in the order given, without unpacking any row.
    ///
    /// # Panics
    ///
    /// Panics if this tensor has no axes, or if an index is not within the last one.
    pub fn take_last(&self, indices: &[usize]) -> Self {
        Self {
            x: self.x.take_last(indices),
            z: self.z.take_last(indices),
        }
    }

    /// Broadcast this tensor to `shape`, right aligning the shapes.
    ///
    /// Returns [`TensorError::ShapeMismatch`] if `shape` cannot be reached.
    pub fn broadcast_to(&self, shape: &[usize]) -> Result<Self, TensorError> {
        Ok(Self {
            x: self.x.broadcast_to(shape)?,
            z: self.z.broadcast_to(shape)?,
        })
    }

    /// Return a tensor over the bits `x` and `z`.
    ///
    /// # Panics
    ///
    /// Panics if `x` and `z` have different shapes.
    pub(crate) fn new(x: BitTensor, z: BitTensor) -> Self {
        assert_eq!(x.shape(), z.shape(), "the x and z bits have one shape");
        Self { x, z }
    }

    /// Conjugate each block of `width` qubits by the projective symplectic map that `table` holds.
    ///
    /// The last axis is the qubit axis. It divides into `qubits / width` blocks, and each block
    /// gets its own map. Such a map is linear over GF(2), so the image of a block is the `xor` of
    /// the images of the parts of its key, and `table` holds one sub-table per part.
    ///
    /// `table` has the logical shape `[..batch, blocks, 2 * chunks, 1 << chunk_bits, width]`, where
    /// `chunks` is `width` divided by `chunk_bits` and rounded up. Sub-table `chunk` of a block is
    /// keyed by `chunk_bits` of that block's `x` bits while `chunk` is less than `chunks`, and by its
    /// `z` bits after that, so the first half of the sub-tables reads `x` and the second half
    /// reads `z`. Each entry is the image of its key. A sub-table whose key is short, which
    /// happens for the last part when `chunk_bits` does not divide `width`, leaves its upper
    /// entries unread.
    ///
    /// The batch axes of `table` are either absent, which shares one layer of maps over the whole
    /// batch, or the batch axes of this tensor.
    ///
    /// Returns [`TensorError::ShapeMismatch`] if `table` does not have that shape.
    ///
    /// # Panics
    ///
    /// This function panics unless `width` and `chunk_bits` are nonzero, `chunk_bits` is at most
    /// `width`, `width` is at most 64, `chunk_bits` is under 32, and `width` divides the number of
    /// qubits.
    pub fn conjugate(
        &self,
        table: &Self,
        width: usize,
        chunk_bits: usize,
    ) -> Result<Self, TensorError> {
        assert!(
            width > 0 && chunk_bits > 0 && chunk_bits <= width && width <= 64 && chunk_bits < 32,
            "the caller checks the widths before the kernel reads them"
        );
        let qubits = self.x.num_bits();
        assert_eq!(
            qubits % width,
            0,
            "the caller checks that whole blocks fill the register"
        );
        let blocks = qubits / width;
        let chunks = width.div_ceil(chunk_bits);
        let entries = 1_usize << chunk_bits;
        let batch = &self.shape()[..self.shape().len() - 1];
        let tail = [blocks, 2 * chunks, entries, width];
        let mismatch = || {
            let mut wanted = batch.to_vec();
            wanted.extend_from_slice(&tail);
            TensorError::ShapeMismatch {
                lhs: table.shape().to_vec(),
                rhs: wanted,
            }
        };
        let shape = table.shape();
        if shape.len() < tail.len() || shape[shape.len() - tail.len()..] != tail {
            return Err(mismatch());
        }
        let table_batch = &shape[..shape.len() - tail.len()];
        if !table_batch.is_empty() && table_batch != batch {
            return Err(mismatch());
        }
        // A shared layer of maps reads the same entries for every batch element.
        let layer = if table_batch.is_empty() {
            0
        } else {
            blocks * 2 * chunks * entries
        };

        // Every entry is read once per batch element, so unpack the whole table up front. A table
        // is sized by the width of one block, never by the register, so this pass is short.
        let entry_bytes = table.x.bytes_per_row();
        let unpack = |bytes: &[u8]| {
            (0..table.x.num_rows())
                .map(|entry| {
                    read_bits(
                        &bytes[entry * entry_bytes..(entry + 1) * entry_bytes],
                        0,
                        width,
                    )
                })
                .collect::<Vec<u64>>()
        };
        let images_x = unpack(table.x.as_bytes());
        let images_z = unpack(table.z.as_bytes());

        let rows = self.x.num_rows();
        let row_bytes = self.x.bytes_per_row();
        let (keys_x, keys_z) = (self.x.as_bytes(), self.z.as_bytes());
        let mut out_x = vec![0_u8; rows * row_bytes];
        let mut out_z = vec![0_u8; rows * row_bytes];
        for row in 0..rows {
            let span = row * row_bytes..(row + 1) * row_bytes;
            let (key_x, key_z) = (&keys_x[span.clone()], &keys_z[span.clone()]);
            let (image_x, image_z) = (&mut out_x[span.clone()], &mut out_z[span]);
            for block in 0..blocks {
                let offset = block * width;
                for chunk in 0..2 * chunks {
                    let (plane, part) = if chunk < chunks {
                        (key_x, chunk)
                    } else {
                        (key_z, chunk - chunks)
                    };
                    let low = part * chunk_bits;
                    let key = read_bits(plane, offset + low, chunk_bits.min(width - low));
                    let entry = layer * row + (block * 2 * chunks + chunk) * entries + key as usize;
                    xor_bits(image_x, offset, images_x[entry], width);
                    xor_bits(image_z, offset, images_z[entry], width);
                }
            }
        }
        let shape = self.shape().to_vec();
        Ok(Self {
            x: BitTensor::new(out_x, shape.clone()),
            z: BitTensor::new(out_z, shape),
        })
    }
}

/// Return the `width` bits of `bytes` at the bit offset `offset`, least significant bit first.
fn read_bits(bytes: &[u8], offset: usize, width: usize) -> u64 {
    let mut value = 0_u64;
    let mut done = 0;
    let mut byte = offset / 8;
    let mut bit = offset % 8;
    while done < width {
        let take = (8 - bit).min(width - done);
        value |= u64::from(bytes[byte] >> bit & low_mask(take)) << done;
        done += take;
        byte += 1;
        bit = 0;
    }
    value
}

/// Apply the low `width` bits of `value` to `bytes` at the bit offset `offset`, by `xor`.
fn xor_bits(bytes: &mut [u8], offset: usize, mut value: u64, width: usize) {
    let mut done = 0;
    let mut byte = offset / 8;
    let mut bit = offset % 8;
    while done < width {
        let take = (8 - bit).min(width - done);
        bytes[byte] ^= (value as u8 & low_mask(take)) << bit;
        value >>= take;
        done += take;
        byte += 1;
        bit = 0;
    }
}

/// Return a mask over the low `width` bits of a byte.
fn low_mask(width: usize) -> u8 {
    if width >= 8 {
        u8::MAX
    } else {
        (1_u8 << width) - 1
    }
}

#[cfg(test)]
mod test {
    use super::*;

    #[test]
    fn test_from_bools_rejects_wrong_count() {
        for (x, z) in [
            (vec![true; 3], vec![true; 2]),
            (vec![true; 2], vec![true; 3]),
        ] {
            assert!(matches!(
                PauliTensor::from_bools(x, z, &[2]).unwrap_err(),
                TensorError::BitCount {
                    expected: 2,
                    actual: 3,
                    ..
                }
            ));
        }
    }

    #[test]
    fn test_broadcast_to() {
        let broadcast = PauliTensor::from_bools([true, false], [true, true], &[2])
            .unwrap()
            .broadcast_to(&[3, 2])
            .unwrap();
        assert_eq!(broadcast.shape(), [3, 2]);
        assert_eq!(broadcast.x().to_bool_vec(), [true, false].repeat(3));
        assert_eq!(broadcast.z().to_bool_vec(), [true, true].repeat(3));
    }

    #[test]
    fn test_broadcast_to_an_unreachable_shape_fails() {
        let tensor = PauliTensor::from_bools([true, false], [false, true], &[2]).unwrap();
        assert!(matches!(
            tensor.broadcast_to(&[3]).unwrap_err(),
            TensorError::ShapeMismatch { lhs, rhs } if lhs == [2] && rhs == [3]
        ));
    }

    type Map = Vec<(Vec<bool>, Vec<bool>)>;

    fn bit(seed: u64, index: u64) -> bool {
        let mut hash = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(index.wrapping_mul(1442695040888963407));
        hash ^= hash >> 33;
        hash = hash.wrapping_mul(0xff51afd7ed558ccd);
        hash ^= hash >> 33;
        hash & 1 == 1
    }

    fn sample(shape: &[usize], seed: u64) -> PauliTensor {
        let count: usize = shape.iter().product();
        PauliTensor::from_bools(
            (0..count).map(|i| bit(seed, i as u64)),
            (0..count).map(|i| bit(seed, 1 << 40 | i as u64)),
            shape,
        )
        .unwrap()
    }

    fn map(width: usize, seed: u64) -> Map {
        (0..2 * width)
            .map(|generator| {
                let generator = generator as u64;
                (
                    (0..width)
                        .map(|q| bit(seed, generator * 128 + q as u64))
                        .collect(),
                    (0..width)
                        .map(|q| bit(seed, generator * 128 + 64 + q as u64))
                        .collect(),
                )
            })
            .collect()
    }

    fn image(map: &Map, key: &[bool]) -> (Vec<bool>, Vec<bool>) {
        let width = key.len() / 2;
        let mut x = vec![false; width];
        let mut z = vec![false; width];
        for (generator, &set) in key.iter().enumerate() {
            if !set {
                continue;
            }
            for q in 0..width {
                x[q] ^= map[generator].0[q];
                z[q] ^= map[generator].1[q];
            }
        }
        (x, z)
    }

    fn table(layers: &[Vec<Map>], width: usize, chunk_bits: usize) -> PauliTensor {
        let chunks = width.div_ceil(chunk_bits);
        let entries = 1_usize << chunk_bits;
        let blocks = layers[0].len();
        let mut x = Vec::new();
        let mut z = Vec::new();
        for layer in layers {
            for map in layer {
                for chunk in 0..2 * chunks {
                    let base = if chunk < chunks { 0 } else { width };
                    let low = chunk % chunks * chunk_bits;
                    let take = chunk_bits.min(width - low);
                    for entry in 0..entries {
                        let mut key = vec![false; 2 * width];
                        for offset in 0..take {
                            key[base + low + offset] = entry >> offset & 1 == 1;
                        }
                        let (entry_x, entry_z) = image(map, &key);
                        x.extend(entry_x);
                        z.extend(entry_z);
                    }
                }
            }
        }
        let mut shape = vec![blocks, 2 * chunks, entries, width];
        if layers.len() > 1 {
            shape.insert(0, layers.len());
        }
        PauliTensor::from_bools(x, z, &shape).unwrap()
    }

    fn reference(
        paulis: &PauliTensor,
        layers: &[Vec<Map>],
        width: usize,
    ) -> (Vec<bool>, Vec<bool>) {
        let qubits = *paulis.shape().last().unwrap();
        let (xs, zs) = (paulis.x().to_bool_vec(), paulis.z().to_bool_vec());
        let mut out_x = Vec::new();
        let mut out_z = Vec::new();
        for row in 0..xs.len() / qubits {
            let maps = &layers[row % layers.len()];
            assert_eq!(
                maps.len(),
                qubits / width,
                "one map per block or the reference reads the wrong one"
            );
            for (block, map) in maps.iter().enumerate() {
                let at = row * qubits + block * width;
                let mut key = vec![false; 2 * width];
                key[..width].copy_from_slice(&xs[at..at + width]);
                key[width..].copy_from_slice(&zs[at..at + width]);
                let (block_x, block_z) = image(map, &key);
                out_x.extend(block_x);
                out_z.extend(block_z);
            }
        }
        (out_x, out_z)
    }

    #[test]
    fn test_conjugate_agrees_with_a_gf2_matrix_product() {
        for width in [1, 2, 3] {
            for blocks in [1, 2, 5, 50] {
                let layers: Vec<Vec<Map>> =
                    vec![(0..blocks).map(|b| map(width, 7 + b as u64)).collect()];
                let input = sample(&[4, blocks * width], 99);
                let (want_x, want_z) = reference(&input, &layers, width);
                for chunk_bits in 1..=width {
                    let got = input
                        .conjugate(&table(&layers, width, chunk_bits), width, chunk_bits)
                        .unwrap();
                    assert_eq!(got.shape(), input.shape());
                    assert_eq!(
                        (got.x().to_bool_vec(), got.z().to_bool_vec()),
                        (want_x.clone(), want_z.clone()),
                        "width {width}, {blocks} blocks, {chunk_bits} bits per key"
                    );
                }
            }
        }
    }

    #[test]
    fn test_conjugate_reads_one_layer_of_maps_per_batch_element() {
        let (width, blocks, rows) = (2, 3, 4);
        let layers: Vec<Vec<Map>> = (0..rows)
            .map(|r| {
                (0..blocks)
                    .map(|b| map(width, (r * 8 + b) as u64 + 1))
                    .collect()
            })
            .collect();
        assert_ne!(
            layers[0][0], layers[1][0],
            "the layers must differ or this test cannot see the batch axis"
        );
        let input = sample(&[rows, blocks * width], 21);
        let got = input
            .conjugate(&table(&layers, width, width), width, width)
            .unwrap();
        let (want_x, want_z) = reference(&input, &layers, width);
        assert_eq!(
            (got.x().to_bool_vec(), got.z().to_bool_vec()),
            (want_x, want_z)
        );
    }

    #[test]
    fn test_conjugate_by_the_named_cliffords() {
        let h: Map = vec![(vec![false], vec![true]), (vec![true], vec![false])];
        let s: Map = vec![(vec![true], vec![true]), (vec![false], vec![true])];
        let cx: Map = vec![
            (vec![true, true], vec![false, false]),
            (vec![false, true], vec![false, false]),
            (vec![false, false], vec![true, false]),
            (vec![false, false], vec![true, true]),
        ];
        let conjugate = |clifford: &Map, x: &[bool], z: &[bool]| {
            let width = x.len();
            let got = PauliTensor::from_bools(x.to_vec(), z.to_vec(), &[width])
                .unwrap()
                .conjugate(
                    &table(&[vec![clifford.clone()]], width, width),
                    width,
                    width,
                )
                .unwrap();
            (got.x().to_bool_vec(), got.z().to_bool_vec())
        };

        for (x, z, want_x, want_z) in [
            ([false], [false], [false], [false]),
            ([true], [false], [false], [true]),
            ([false], [true], [true], [false]),
            ([true], [true], [true], [true]),
        ] {
            assert_eq!(
                conjugate(&h, &x, &z),
                (want_x.to_vec(), want_z.to_vec()),
                "H sends X to Z, Z to X and fixes Y and I"
            );
        }
        for (x, z, want_x, want_z) in [
            ([true], [false], [true], [true]),
            ([false], [true], [false], [true]),
            ([true], [true], [true], [false]),
        ] {
            assert_eq!(
                conjugate(&s, &x, &z),
                (want_x.to_vec(), want_z.to_vec()),
                "S sends X to Y, Y to X and fixes Z"
            );
        }
        for (x, z, want_x, want_z) in [
            ([true, false], [false, false], [true, true], [false, false]),
            ([false, true], [false, false], [false, true], [false, false]),
            ([false, false], [true, false], [false, false], [true, false]),
            ([false, false], [false, true], [false, false], [true, true]),
        ] {
            assert_eq!(
                conjugate(&cx, &x, &z),
                (want_x.to_vec(), want_z.to_vec()),
                "CX carries X on the control onto both qubits and Z on the target onto both"
            );
        }
    }

    #[test]
    fn test_conjugate_rejects_a_table_that_is_not_shaped_for_the_op() {
        let (width, blocks) = (2, 2);
        let input = sample(&[2, width * blocks], 3);
        let layers: Vec<Vec<Map>> = vec![(0..blocks).map(|b| map(width, b as u64 + 1)).collect()];
        let batched: Vec<Vec<Map>> = (0..3)
            .map(|r| {
                (0..blocks)
                    .map(|b| map(width, (r * 4 + b) as u64 + 1))
                    .collect()
            })
            .collect();
        for (wrong, why) in [
            (
                table(&[layers[0][..1].to_vec()], width, width),
                "a table for one block cannot address two",
            ),
            (
                table(&layers, width, 1),
                "a table built for one bit per key cannot be read two bits at a time",
            ),
            (
                table(&batched, width, width),
                "a batch axis of three cannot serve two batch elements",
            ),
        ] {
            assert!(
                matches!(
                    input.conjugate(&wrong, width, width).unwrap_err(),
                    TensorError::ShapeMismatch { .. }
                ),
                "{why}"
            );
        }
    }
}
