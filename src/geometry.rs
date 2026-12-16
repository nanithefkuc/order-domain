//! Checked layout arithmetic and fallible allocation helpers shared across modules.

#![allow(dead_code)]

use alloc::vec::Vec;
use core::mem::size_of;

use crate::error::Error;

pub(crate) const fn checked_mul(
    lhs: usize,
    rhs: usize,
    resource: &'static str,
) -> Result<usize, Error> {
    match lhs.checked_mul(rhs) {
        Some(value) => Ok(value),
        None => Err(Error::GeometryOverflow { resource }),
    }
}

pub(crate) const fn checked_add(
    lhs: usize,
    rhs: usize,
    resource: &'static str,
) -> Result<usize, Error> {
    match lhs.checked_add(rhs) {
        Some(value) => Ok(value),
        None => Err(Error::GeometryOverflow { resource }),
    }
}

pub(crate) const fn align_up(
    value: usize,
    align: usize,
    resource: &'static str,
) -> Result<usize, Error> {
    debug_assert!(align.is_power_of_two());
    let mask = align - 1;
    match value.checked_add(mask) {
        Some(bumped) => Ok(bumped & !mask),
        None => Err(Error::GeometryOverflow { resource }),
    }
}

pub(crate) fn try_reserve_vec<T>(len: usize, resource: &'static str) -> Result<Vec<T>, Error> {
    let bytes = checked_mul(len, size_of::<T>(), resource)?;
    let mut vec = Vec::new();
    vec.try_reserve_exact(len)
        .map_err(|_| Error::ReserveFailed { bytes })?;
    Ok(vec)
}

pub(crate) fn try_vec_with_elem<T: Clone>(
    elem: T,
    len: usize,
    resource: &'static str,
) -> Result<Vec<T>, Error> {
    let mut vec = try_reserve_vec(len, resource)?;
    vec.resize(len, elem);
    Ok(vec)
}

pub(crate) fn try_extend_exact<T>(
    vec: &mut Vec<T>,
    additional: usize,
    resource: &'static str,
) -> Result<(), Error> {
    let bytes = checked_mul(additional, size_of::<T>(), resource)?;
    vec.try_reserve_exact(additional)
        .map_err(|_| Error::ReserveFailed { bytes })
}
