/*
 * Copyright 2026 Sebastian Tilders - All rights reserved
 */
use std::cmp::{max, min};
use std::fmt::{Debug, Formatter};
use std::ops::{Add, Index, Range, RangeFull};
use std::ptr;

/// A non-owning, range-tracked view into a slice.
///
/// Unlike a plain `&[T]`, a `SmartSlice` remembers the original backing slice
/// alongside its current `start`/`end` bounds. This allows adjacent sub-views
/// to be merged back together via [`merge`](SmartSlice::merge) or the `+`
/// operator, as long as they originate from the same allocation.
#[derive(Eq, PartialEq)]
pub struct SmartSlice<'a, T> {
    slice: &'a [T],
    start: usize,
    end: usize,
}

impl<'a, T> Copy for SmartSlice<'a, T> {}

impl<'a, T> Clone for SmartSlice<'a, T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<'a, T> SmartSlice<'a, T> {
    /// Creates a `SmartSlice` that covers the entire slice `v`.
    #[inline(always)]
    pub const fn new(v: &'a [T]) -> Self {
        Self {
            slice: v,
            start: 0,
            end: v.len(),
        }
    }

    /// Creates an empty `SmartSlice` that is anchored to the backing slice `v`
    /// (i.e. `start == end == 0`).
    ///
    /// An empty slice can later be merged with adjacent slices from the same
    /// allocation without panicking.
    #[inline(always)]
    pub const fn empty_from(v: &'a [T]) -> Self {
        Self {
            slice: v,
            start: 0,
            end: 0,
        }
    }

    /// Splits the slice into two parts at index `i`.
    ///
    /// Returns `(left, right)` where `left` covers `[0, i)` and `right` covers
    /// `[i, len)`.  If `i` is greater than or equal to the length of the
    /// backing slice the entire content is placed in `left` and `right` is
    /// empty.
    #[inline]
    pub const fn split_at<'b, 'c, 'd: 'b + 'c + 'a>(
        &'d self,
        i: usize,
    ) -> (SmartSlice<'b, T>, SmartSlice<'c, T>) {
        if i >= self.end {
            return (
                SmartSlice {
                    slice: &self.slice,
                    start: 0,
                    end: self.end,
                },
                SmartSlice {
                    slice: &self.slice,
                    start: 0,
                    end: 0,
                },
            );
        }

        (
            SmartSlice {
                slice: &self.slice,
                start: self.start,
                end: self.start + i,
            },
            SmartSlice {
                slice: &self.slice,
                start: self.start + i,
                end: self.start + self.end,
            },
        )
    }

    /// Returns `true` if this slice has no elements (i.e. `start == end`).
    #[inline(always)]
    pub const fn is_empty(&self) -> bool {
        self.start == self.end
    }

    /// Merges two adjacent sub-slices of the same backing allocation into one.
    ///
    /// The resulting slice spans from `min(self.start, other.start)` to
    /// `other.end`.  Either operand may be empty; in that case the non-empty
    /// operand is returned unchanged.
    ///
    /// # Panics
    ///
    /// * If `self` and `other` do not point to the same backing slice.
    /// * If `self` and `other` are non-overlapping and non-adjacent (i.e.
    ///   there is a gap between them).
    pub fn merge(&self, other: &SmartSlice<'a, T>) -> SmartSlice<'a, T> {
        if !ptr::eq(self.slice, other.slice) {
            panic!("Trying to merge unrelated slices");
        }

        if self.is_empty() {
            return *other;
        } else if other.is_empty() {
            return *self;
        }

        if self.start > other.end || other.start > self.end {
            panic!("Trying to merge disjunctive slices");
        }

        let start = min(self.start, other.start);
        let end = max(self.end, other.end);

        SmartSlice {
            slice: self.slice,
            start,
            end,
        }
    }

    /// Returns the active sub-slice as a plain `&[T]`.
    ///
    /// The returned reference borrows the original backing slice directly and
    /// therefore has lifetime `'a`.
    #[inline(always)]
    pub fn inner(&self) -> &'a [T] {
        &self.slice[self.start..self.end]
    }

    /// Creates a new `SmartSlice` over the given range of the backing slice.
    /// The range is relative to the current subslice.
    #[inline(always)]
    pub const fn subslice(&self, r: Range<usize>) -> SmartSlice<'a, T> {
        assert!(r.start <= self.end - self.start, "Subslice start out of bounds");
        assert!(r.end <= self.end - self.start, "Subslice end out of bounds");

        SmartSlice {
            slice: self.slice,
            start: self.start + r.start,
            end: self.start + r.end,
        }
    }

    /// Creates a new `SmartSlice` over the given range of the backing slice.
    /// The range is relative to the bounds of the backing slice.
    #[inline(always)]
    pub const fn absolute_subslice(&self, r: Range<usize>) -> SmartSlice<'a, T> {
        assert!(r.start <= self.slice.len(), "Subslice start out of bounds");
        assert!(r.end <= self.slice.len(), "Subslice end out of bounds");

        SmartSlice {
            slice: self.slice,
            start: r.start,
            end: r.end,
        }
    }
}

impl<T> Debug for SmartSlice<'_, T>
where
    [T]: Debug,
{
    fn fmt(&self, f: &mut Formatter<'_>) -> Result<(), std::fmt::Error> {
        write!(
            f,
            "SmartSlice[{}..{}] = {:?}",
            self.start,
            self.end,
            &self.slice[self.start..self.end]
        )
    }
}

impl<'a, T> Index<RangeFull> for SmartSlice<'a, T> {
    type Output = [T];

    /// Returns the entire backing slice
    fn index(&self, _: RangeFull) -> &Self::Output {
        &self.slice[self.start..self.end]
    }
}

impl<'a, T> Index<Range<usize>> for SmartSlice<'a, T> {
    type Output = [T];
    fn index(&self, range: Range<usize>) -> &Self::Output {
        self.subslice(range).inner()
    }
}

impl<'a, T> Index<usize> for SmartSlice<'a, T> {
    type Output = T;

    /// Returns a reference to the element at `index` in the backing slice.
    fn index(&self, index: usize) -> &Self::Output {
        &self.slice[self.start + index]
    }
}

impl<'a, T> Add for SmartSlice<'a, T> {
    type Output = SmartSlice<'a, T>;

    /// Merges two adjacent `SmartSlice`s using the `+` operator.
    ///
    /// This is a convenience wrapper around [`merge`](SmartSlice::merge) and
    /// carries the same panicking conditions.
    fn add(self, rhs: SmartSlice<'a, T>) -> Self::Output {
        self.merge(&rhs)
    }
}

impl<'a, T> From<&'a [T]> for SmartSlice<'a, T> {
    /// Converts a plain slice reference into a `SmartSlice` covering the full slice.
    fn from(slice: &'a [T]) -> Self {
        SmartSlice::new(slice)
    }
}

impl<'a, T> From<&'a Vec<T>> for SmartSlice<'a, T> {
    fn from(vec: &'a Vec<T>) -> Self {
        SmartSlice::new(vec.as_slice())
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_splitting() {
        println!("Test splitting");
        let v = &vec!["hello", "world"];
        let full = SmartSlice::from(&v as &[&str]);
        println!("Test split at 0");
        let (mut first, mut second) = full.split_at(0);
        assert_eq!(first.inner(), &[] as &[&str]);
        assert_eq!(second.inner(), &["hello", "world"] as &[&str]);
        println!("Test split at 1");
        (first, second) = full.split_at(1);
        assert_eq!(first.inner(), &["hello"] as &[&str]);
        assert_eq!(second.inner(), &["world"] as &[&str]);
        println!("Test split at 2");
        (first, second) = full.split_at(2);
        assert_eq!(first.inner(), &["hello", "world"] as &[&str]);
        assert_eq!(second.inner(), &[] as &[&str]);
        (first, second) = full.split_at(3);
        println!("Test split at 3");
        assert_eq!(first.inner(), &["hello", "world"] as &[&str]);
        assert_eq!(second.inner(), &[] as &[&str]);
    }

    #[test]
    fn test_subsequent_splitting() {
        let v = &vec!["hello", "to", "the", "world"];
        let slice: SmartSlice<'_, _> = v.into();
        let subslice1 = slice.subslice(1..4);
        assert_eq!(subslice1.inner(), &["to", "the", "world"] as &[&str]);
        let subslice2 = subslice1.subslice(1..3);
        assert_eq!(subslice2.inner(), &["the", "world"] as &[&str]);
        let subslice3 = subslice2.subslice(1..2);
        assert_eq!(subslice3.inner(), &["world"] as &[&str]);

    }

    #[test]
    fn test_merge() {
        let v = vec!["hello", "to", "the", "world"];
        let full = SmartSlice::from(&v as &[&str]);
        let (mut first, mut second) = full.split_at(0);
        let mut res = first + second;
        assert_eq!(full.inner(), res.inner());
        (first, second) = full.split_at(1);
        res = first + second;
        assert_eq!(full.inner(), res.inner());
        (first, second) = full.split_at(2);
        res = first + second;
        assert_eq!(full.inner(), res.inner());
        (first, second) = full.split_at(3);
        res = first + second;
        assert_eq!(full.inner(), res.inner());
    }

    #[test]
    #[should_panic]
    fn test_non_continues_slice_merge_panics() {
        let v = vec!["hello", "to", "the", "world"];
        let full = SmartSlice::from(&v as &[&str]);
        let subslice1 = full.subslice(0..1);
        let subslice2 = full.subslice(2..3);
        let _ = subslice1 + subslice2;
    }

    #[test]
    fn test_subslice_merge() {
        let v = vec!["hello", "to", "the", "world"];
        let full = SmartSlice::from(&v as &[&str]);
        let subslice1 = full.subslice(0..1);
        assert_eq!(subslice1.inner(), &["hello"] as &[&str]);
        let subslice2 = full.subslice(1..4);
        assert_eq!(subslice2.inner(), &["to", "the", "world"] as &[&str]);
        let res = subslice1 + subslice2;
        assert_eq!(full.inner(), res.inner());
    }

    #[test]
    fn test_const_eval() {
        const _SLICE: &[&str] = &["hello", "to", "the", "world"];
        const _FULL: SmartSlice<&str> = SmartSlice::new(_SLICE);
        const _SUBSLICE1: SmartSlice<&str> = _FULL.subslice(1..4);
        const _SUBSLICE2: SmartSlice<&str> = _SUBSLICE1.absolute_subslice(4..4);
        const _IS_EMPTY: bool = _SUBSLICE2.is_empty();
        assert!(_IS_EMPTY)
    }

    #[test]
    fn test_full_range_indexing_matches_wrapped_slice() {
        let v = vec!["hello", "to", "the", "world"];
        let full = SmartSlice::from(&v as &[&str]);
        assert_eq!(&full[..], ["hello", "to", "the", "world"]);
    }

    #[test]
    fn test_overlapping_range_merging() {
        let v: &[&str] = &vec!["hello", "to", "the", "world"];
        let mut full = SmartSlice::from(v);
        assert_eq!(&full[..], v);

        let subslice_big = full.subslice(1..4);
        let subslice_small = full.subslice(0..2);
        assert_eq!(subslice_big.inner(), &["to", "the", "world"]);
        assert_eq!(subslice_small.inner(), &["hello", "to"]);
        let mut merged = subslice_big + subslice_small;
        assert_eq!(merged.inner(), &["hello", "to", "the", "world"]);

        full = SmartSlice::from(v);
        let subslice_first_right = full.subslice(2..4);
        let subslice_second_left = full.subslice(0..2);
        assert_eq!(subslice_first_right.inner(), &["the", "world"]);
        assert_eq!(subslice_second_left.inner(), &["hello", "to",]);
        merged = subslice_first_right + subslice_second_left;
        assert_eq!(merged.inner(), &["hello", "to", "the", "world"]);

        merged = subslice_second_left + subslice_first_right;
        assert_eq!(merged.inner(), &["hello", "to", "the", "world"]);

        let subslice_same_a = full.subslice(1..4);
        let subslice_same_b = full.subslice(1..4);
        assert_eq!(subslice_same_a.inner(), &["to", "the", "world"]);
        assert_eq!(subslice_same_b.inner(), &["to", "the", "world"]);
        merged = subslice_same_a + subslice_same_b;
        assert_eq!(merged.inner(), &["to", "the", "world"]);

        merged = subslice_same_b + subslice_same_a;
        assert_eq!(merged.inner(), &["to", "the", "world"]);
    }
}
