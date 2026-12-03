//! A hash map with a runtime-erased value type stored inline in its table.
//!
//! The key type is static, while the value type is selected when constructing
//! the map. The table allocation uses a runtime-computed bucket stride, so keys
//! and values live directly in the same allocation rather than in per-entry
//! boxes.
//!
//! ```
//! use erased_hashmap::ErasedHashMap;
//!
//! let mut map = ErasedHashMap::<String>::new::<u64>();
//! map.insert("visits".into(), 7_u64).unwrap();
//! assert_eq!(map.get::<u64, _>("visits"), Some(&7));
//! assert!(map.get::<String, _>("visits").is_none());
//! ```

use std::alloc::{alloc, dealloc, handle_alloc_error, Layout};
use std::any::TypeId;
use std::error::Error;
use std::fmt;
use std::hash::{BuildHasher, Hash};
use std::marker::PhantomData;
use std::ptr::{self, NonNull};

use hashbrown::{DefaultHashBuilder, Equivalent};

const EMPTY: u8 = 0;
const FULL: u8 = 1;
const INITIAL_BUCKETS: usize = 8;

#[repr(C)]
#[derive(Clone, Copy)]
struct SlotHeader {
    hash: u64,
    state: u8,
}

/// The layout of one bucket, calculated at runtime and not retained by the map.
#[derive(Clone, Copy)]
struct SlotLayout {
    layout: Layout,
    key_offset: usize,
    value_offset: usize,
}

impl SlotLayout {
    fn new<K>(value_layout: Layout) -> Self {
        let (header_and_key, key_offset) = Layout::new::<SlotHeader>()
            .extend(Layout::new::<K>())
            .expect("bucket layout overflow");
        let (layout, value_offset) = header_and_key
            .extend(value_layout)
            .expect("bucket layout overflow");
        let layout = if value_layout.size() == 0 {
            layout
                .extend(Layout::new::<u8>())
                .expect("bucket layout overflow")
                .0
        } else {
            layout
        };

        Self {
            layout: layout.pad_to_align(),
            key_offset,
            value_offset,
        }
    }

    fn allocation(self, buckets: usize) -> Layout {
        let size = self
            .layout
            .size()
            .checked_mul(buckets)
            .expect("hash map capacity overflow");
        Layout::from_size_align(size, self.layout.align())
            .expect("hash map allocation layout overflow")
    }
}

/// A hash map whose values all have the type registered at construction.
///
/// The map owns one allocation for its bucket array. Each bucket stores its
/// control data, key, and erased value inline. Generic operations derive the
/// runtime value layout from `T`; the type-specific drop callback derives it
/// during cleanup. A `Layout` is not stored in the map.
///
/// `hashbrown`'s typed table fixes its bucket stride from a compile-time value
/// type, so this uses runtime-strided linear probing for the buckets while
/// reusing hashbrown's default hasher and `Equivalent` lookup semantics.
///
/// Since the value type is erased from this struct's static type, this map is
/// intentionally neither `Send` nor `Sync`.
pub struct ErasedHashMap<K: Eq + Hash, S: BuildHasher = DefaultHashBuilder> {
    slots: NonNull<u8>,
    buckets: usize,
    len: usize,
    value_type: TypeId,
    drop_table: unsafe fn(NonNull<u8>, usize, &mut usize, bool),
    hasher: S,
    _marker: PhantomData<(K, *mut ())>,
}

impl<K: Eq + Hash> ErasedHashMap<K, DefaultHashBuilder> {
    /// Creates an empty map registered for values of type `T`.
    pub fn new<T: 'static>() -> Self {
        Self::with_hasher::<T>(DefaultHashBuilder::default())
    }

    /// Creates a map registered for values of type `T`, reserving room for at
    /// least `capacity` entries.
    pub fn with_capacity<T: 'static>(capacity: usize) -> Self {
        Self::with_capacity_and_hasher::<T>(capacity, DefaultHashBuilder::default())
    }
}

impl<K: Eq + Hash, S: BuildHasher> ErasedHashMap<K, S> {
    /// Creates an empty map registered for values of type `T`, using `hasher`.
    pub fn with_hasher<T: 'static>(hasher: S) -> Self {
        Self {
            slots: NonNull::dangling(),
            buckets: 0,
            len: 0,
            value_type: TypeId::of::<T>(),
            drop_table: drop_table_of::<K, T>,
            hasher,
            _marker: PhantomData,
        }
    }

    /// Creates a map registered for values of type `T`, using `hasher` and
    /// reserving room for at least `capacity` entries.
    pub fn with_capacity_and_hasher<T: 'static>(capacity: usize, hasher: S) -> Self {
        let mut map = Self::with_hasher::<T>(hasher);
        map.reserve::<T>(capacity);
        map
    }

    /// Returns the `TypeId` fixed when this map was constructed.
    pub fn value_type_id(&self) -> TypeId {
        self.value_type
    }

    /// Inserts a value if its type matches the type registered at construction.
    ///
    /// As with `HashMap::insert`, the previous value is returned if `key` was
    /// already present. On a type mismatch, the map remains unchanged and the
    /// error retains both `key` and `value`.
    pub fn insert<T: 'static>(
        &mut self,
        key: K,
        value: T,
    ) -> Result<Option<T>, TypeMismatch<K, T>> {
        let actual = TypeId::of::<T>();
        if actual != self.value_type {
            return Err(TypeMismatch {
                expected: self.value_type,
                actual,
                key,
                value,
            });
        }

        // The type check above guarantees this is the map's registered type.
        let slot_layout = SlotLayout::new::<K>(Layout::new::<T>());
        let hash = self.hash(&key);

        if self.buckets == 0 {
            self.rehash::<T>(INITIAL_BUCKETS, slot_layout);
        }

        if let Ok(index) = self.find(&key, hash, slot_layout) {
            let value_ptr = self.value_ptr(index, slot_layout).cast::<T>();
            // SAFETY: this occupied bucket contains the registered T.
            let old_value = unsafe { value_ptr.read() };
            // SAFETY: the previous value was moved out and this bucket is
            // still allocated for the same registered T.
            unsafe { value_ptr.write(value) };
            return Ok(Some(old_value));
        }

        if self.len == max_entries(self.buckets) {
            let new_buckets = self
                .buckets
                .checked_mul(2)
                .expect("hash map capacity overflow");
            self.rehash::<T>(new_buckets, slot_layout);
        }

        let index = self
            .find(&key, hash, slot_layout)
            .expect_err("a newly grown table must have an empty bucket");

        // SAFETY: `index` is an empty bucket with enough aligned storage for K
        // and T, and the writes below cannot panic.
        unsafe {
            self.key_ptr(index, slot_layout).write(key);
            self.value_ptr(index, slot_layout).cast::<T>().write(value);
            self.header_ptr(index, slot_layout)
                .write(SlotHeader { hash, state: FULL });
        }
        self.len += 1;
        Ok(None)
    }

    /// Returns a shared reference if `T` is the registered value type and the
    /// key exists. A request for another type returns `None`.
    pub fn get<T: 'static, Q>(&self, key: &Q) -> Option<&T>
    where
        Q: Hash + Equivalent<K> + ?Sized,
    {
        let slot_layout = self.slot_layout::<T>()?;
        if self.buckets == 0 {
            return None;
        }
        let hash = self.hash(key);
        let index = self.find(key, hash, slot_layout).ok()?;

        // SAFETY: the type was checked and the located bucket is occupied.
        Some(unsafe { &*self.value_ptr(index, slot_layout).cast::<T>() })
    }

    /// Returns a mutable reference if `T` is the registered value type and the
    /// key exists. A request for another type returns `None`.
    pub fn get_mut<T: 'static, Q>(&mut self, key: &Q) -> Option<&mut T>
    where
        Q: Hash + Equivalent<K> + ?Sized,
    {
        let slot_layout = self.slot_layout::<T>()?;
        if self.buckets == 0 {
            return None;
        }
        let hash = self.hash(key);
        let index = self.find(key, hash, slot_layout).ok()?;
        let value_ptr = self.value_ptr(index, slot_layout).cast::<T>();

        // SAFETY: the type was checked and this method has exclusive map access.
        Some(unsafe { &mut *value_ptr })
    }

    /// Returns the key and value if `T` is the registered type and the key
    /// exists. A request for another type returns `None`.
    pub fn get_key_value<T: 'static, Q>(&self, key: &Q) -> Option<(&K, &T)>
    where
        Q: Hash + Equivalent<K> + ?Sized,
    {
        let slot_layout = self.slot_layout::<T>()?;
        if self.buckets == 0 {
            return None;
        }
        let hash = self.hash(key);
        let index = self.find(key, hash, slot_layout).ok()?;

        // SAFETY: the type was checked and the located bucket is occupied.
        Some(unsafe {
            (
                &*self.key_ptr(index, slot_layout),
                &*self.value_ptr(index, slot_layout).cast::<T>(),
            )
        })
    }

    /// Removes and returns a value if `T` is the registered type and the key
    /// exists. A request for another type returns `None`.
    pub fn remove<T: 'static, Q>(&mut self, key: &Q) -> Option<T>
    where
        Q: Hash + Equivalent<K> + ?Sized,
    {
        self.remove_entry::<T, Q>(key).map(|(_, value)| value)
    }

    /// Removes and returns the stored key and value if `T` is the registered
    /// type and the key exists.
    pub fn remove_entry<T: 'static, Q>(&mut self, key: &Q) -> Option<(K, T)>
    where
        Q: Hash + Equivalent<K> + ?Sized,
    {
        let slot_layout = self.slot_layout::<T>()?;
        if self.buckets == 0 {
            return None;
        }
        let hash = self.hash(key);
        let index = self.find(key, hash, slot_layout).ok()?;

        // SAFETY: the located bucket is occupied and contains the registered T.
        let (key, value) = unsafe {
            let key = self.key_ptr(index, slot_layout).read();
            let value = self.value_ptr(index, slot_layout).cast::<T>().read();
            self.header_ptr(index, slot_layout).write(SlotHeader {
                hash: 0,
                state: EMPTY,
            });
            (key, value)
        };
        self.len -= 1;
        self.close_gap::<T>(index, slot_layout);
        Some((key, value))
    }

    /// Returns whether `key` is present. `T` must be the registered value type.
    pub fn contains_key<T: 'static, Q>(&self, key: &Q) -> bool
    where
        Q: Hash + Equivalent<K> + ?Sized,
    {
        let Some(slot_layout) = self.slot_layout::<T>() else {
            return false;
        };
        if self.buckets == 0 {
            return false;
        }
        self.find(key, self.hash(key), slot_layout).is_ok()
    }

    /// Returns the number of entries in the map.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns whether the map contains no entries.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns the number of entries the map can hold without growing.
    pub fn capacity(&self) -> usize {
        max_entries(self.buckets)
    }

    /// Reserves capacity for at least `additional` more entries.
    pub fn reserve<T: 'static>(&mut self, additional: usize) {
        let slot_layout = self
            .slot_layout::<T>()
            .expect("reserve type must match the registered value type");
        let required = self
            .len
            .checked_add(additional)
            .expect("hash map capacity overflow");
        if required <= max_entries(self.buckets) {
            return;
        }

        let mut buckets = self.buckets.max(INITIAL_BUCKETS);
        while max_entries(buckets) < required {
            buckets = buckets.checked_mul(2).expect("hash map capacity overflow");
        }
        self.rehash::<T>(buckets, slot_layout);
    }

    /// Shrinks the table to the smallest bucket count that can hold its entries.
    pub fn shrink_to_fit<T: 'static>(&mut self) {
        let slot_layout = self
            .slot_layout::<T>()
            .expect("shrink_to_fit type must match the registered value type");
        if self.len == 0 {
            if self.buckets != 0 {
                let allocation = slot_layout.allocation(self.buckets);
                // SAFETY: `slots` was allocated with this exact layout.
                unsafe { dealloc(self.slots.as_ptr(), allocation) };
                self.slots = NonNull::dangling();
                self.buckets = 0;
            }
            return;
        }

        let mut buckets = INITIAL_BUCKETS;
        while max_entries(buckets) < self.len {
            buckets = buckets.checked_mul(2).expect("hash map capacity overflow");
        }
        if buckets < self.buckets {
            self.rehash::<T>(buckets, slot_layout);
        }
    }

    /// Removes all entries while keeping the bucket allocation.
    pub fn clear(&mut self) {
        if self.buckets == 0 {
            return;
        }
        // SAFETY: this callback was monomorphized for the registered K and T.
        unsafe { (self.drop_table)(self.slots, self.buckets, &mut self.len, false) };
    }

    /// Iterates over entries as `(&K, &T)`. If `T` differs from the registered
    /// type, the iterator is empty.
    pub fn iter<'a, T: 'static>(&'a self) -> impl Iterator<Item = (&'a K, &'a T)> + 'a {
        let slot_layout = self.slot_layout::<T>();
        let slots = self.slots;
        let buckets = self.buckets;

        (0..buckets).filter_map(move |index| {
            let slot_layout = slot_layout?;
            let bucket = bucket_ptr(slots, index, slot_layout);
            // SAFETY: all headers are initialized and full slots contain K and
            // the registered T. The returned shared references live with self.
            unsafe {
                let header = bucket.cast::<SlotHeader>().read();
                (header.state == FULL).then(|| {
                    (
                        &*bucket.add(slot_layout.key_offset).cast::<K>(),
                        &*bucket.add(slot_layout.value_offset).cast::<T>(),
                    )
                })
            }
        })
    }

    /// Iterates mutably over entries as `(&K, &mut T)`. If `T` differs from
    /// the registered type, the iterator is empty.
    pub fn iter_mut<'a, T: 'static>(&'a mut self) -> impl Iterator<Item = (&'a K, &'a mut T)> + 'a {
        let slot_layout = self.slot_layout::<T>();
        let slots = self.slots;
        let buckets = self.buckets;

        (0..buckets).filter_map(move |index| {
            let slot_layout = slot_layout?;
            let bucket = bucket_ptr(slots, index, slot_layout);
            // SAFETY: range iteration visits each bucket once, so yielded mutable
            // references are disjoint. The iterator borrows the map exclusively.
            unsafe {
                let header = bucket.cast::<SlotHeader>().read();
                (header.state == FULL).then(|| {
                    (
                        &*bucket.add(slot_layout.key_offset).cast::<K>(),
                        &mut *bucket.add(slot_layout.value_offset).cast::<T>(),
                    )
                })
            }
        })
    }

    /// Iterates over the keys if `T` is the registered value type.
    pub fn keys<'a, T: 'static>(&'a self) -> impl Iterator<Item = &'a K> + 'a {
        let slot_layout = self.slot_layout::<T>();
        let slots = self.slots;
        let buckets = self.buckets;

        (0..buckets).filter_map(move |index| {
            let slot_layout = slot_layout?;
            let bucket = bucket_ptr(slots, index, slot_layout);
            // SAFETY: all headers are initialized and full slots contain K.
            unsafe {
                let header = bucket.cast::<SlotHeader>().read();
                (header.state == FULL).then(|| &*bucket.add(slot_layout.key_offset).cast::<K>())
            }
        })
    }

    /// Iterates over values as `&T`. If `T` differs from the registered type,
    /// the iterator is empty.
    pub fn values<'a, T: 'static>(&'a self) -> impl Iterator<Item = &'a T> + 'a {
        self.iter::<T>().map(|(_, value)| value)
    }

    /// Returns a reference to the hasher used by the map.
    pub fn hasher(&self) -> &S {
        &self.hasher
    }

    fn slot_layout<T: 'static>(&self) -> Option<SlotLayout> {
        (TypeId::of::<T>() == self.value_type).then(|| SlotLayout::new::<K>(Layout::new::<T>()))
    }

    fn hash<Q: Hash + ?Sized>(&self, key: &Q) -> u64 {
        self.hasher.hash_one(key)
    }

    fn find<Q>(&self, key: &Q, hash: u64, slot_layout: SlotLayout) -> Result<usize, usize>
    where
        Q: Hash + Equivalent<K> + ?Sized,
    {
        debug_assert_ne!(self.buckets, 0);
        let mask = self.buckets - 1;
        let mut index = hash as usize & mask;

        for _ in 0..self.buckets {
            let header = self.read_header(index, slot_layout);
            if header.state == EMPTY {
                return Err(index);
            }
            if header.hash == hash {
                // SAFETY: full buckets contain an initialized K.
                let stored_key = unsafe { &*self.key_ptr(index, slot_layout) };
                if key.equivalent(stored_key) {
                    return Ok(index);
                }
            }
            index = (index + 1) & mask;
        }

        unreachable!("the table always retains at least one empty bucket")
    }

    fn rehash<T: 'static>(&mut self, new_buckets: usize, slot_layout: SlotLayout) {
        debug_assert!(new_buckets.is_power_of_two());
        debug_assert!(new_buckets >= INITIAL_BUCKETS);

        let new_slots = self.allocate_table(new_buckets, slot_layout);
        let old_slots = self.slots;
        let old_buckets = self.buckets;

        for old_index in 0..old_buckets {
            let old_bucket = bucket_ptr(old_slots, old_index, slot_layout);
            // SAFETY: every old bucket header was initialized.
            let header = unsafe { old_bucket.cast::<SlotHeader>().read() };
            if header.state != FULL {
                continue;
            }

            let mask = new_buckets - 1;
            let mut new_index = header.hash as usize & mask;
            loop {
                let new_bucket = bucket_ptr(new_slots, new_index, slot_layout);
                // SAFETY: every new bucket header is initialized as EMPTY.
                let new_header = unsafe { new_bucket.cast::<SlotHeader>().read() };
                if new_header.state == EMPTY {
                    // SAFETY: this destination is empty and has the same runtime
                    // bucket layout. Moving raw bytes transfers ownership of K/T.
                    unsafe {
                        let old_key = old_bucket.add(slot_layout.key_offset).cast::<K>();
                        let new_key = new_bucket.add(slot_layout.key_offset).cast::<K>();
                        new_key.write(old_key.read());

                        let value_size = Layout::new::<T>().size();
                        if value_size != 0 {
                            ptr::copy_nonoverlapping(
                                old_bucket.add(slot_layout.value_offset),
                                new_bucket.add(slot_layout.value_offset),
                                value_size,
                            );
                        }
                        new_bucket.cast::<SlotHeader>().write(header);
                        old_bucket.cast::<SlotHeader>().write(SlotHeader {
                            hash: 0,
                            state: EMPTY,
                        });
                    }
                    break;
                }
                new_index = (new_index + 1) & mask;
            }
        }

        if old_buckets != 0 {
            let old_allocation = slot_layout.allocation(old_buckets);
            // SAFETY: old_slots was allocated with this exact layout.
            unsafe { dealloc(old_slots.as_ptr(), old_allocation) };
        }

        self.slots = new_slots;
        self.buckets = new_buckets;
    }

    fn allocate_table(&self, buckets: usize, slot_layout: SlotLayout) -> NonNull<u8> {
        let allocation = slot_layout.allocation(buckets);
        // SAFETY: allocation is non-zero and has a valid runtime-computed layout.
        let raw = unsafe { alloc(allocation) };
        let slots = NonNull::new(raw).unwrap_or_else(|| handle_alloc_error(allocation));

        for index in 0..buckets {
            let header = bucket_ptr(slots, index, slot_layout).cast::<SlotHeader>();
            // SAFETY: each header is within the allocation and correctly aligned.
            unsafe {
                header.write(SlotHeader {
                    hash: 0,
                    state: EMPTY,
                });
            }
        }

        slots
    }

    fn close_gap<T: 'static>(&mut self, mut hole: usize, slot_layout: SlotLayout) {
        let mask = self.buckets - 1;
        let mut index = (hole + 1) & mask;
        let value_size = Layout::new::<T>().size();

        loop {
            let header = self.read_header(index, slot_layout);
            if header.state == EMPTY {
                return;
            }

            let home = header.hash as usize & mask;
            let hole_distance = hole.wrapping_sub(home) & mask;
            let index_distance = index.wrapping_sub(home) & mask;
            if hole_distance < index_distance {
                // SAFETY: the source is full and the hole is empty. Raw moves
                // transfer ownership without running either destructor.
                unsafe {
                    let source = bucket_ptr(self.slots, index, slot_layout);
                    let destination = bucket_ptr(self.slots, hole, slot_layout);
                    let key = source.add(slot_layout.key_offset).cast::<K>().read();
                    destination
                        .add(slot_layout.key_offset)
                        .cast::<K>()
                        .write(key);
                    if value_size != 0 {
                        ptr::copy_nonoverlapping(
                            source.add(slot_layout.value_offset),
                            destination.add(slot_layout.value_offset),
                            value_size,
                        );
                    }
                    destination.cast::<SlotHeader>().write(header);
                    source.cast::<SlotHeader>().write(SlotHeader {
                        hash: 0,
                        state: EMPTY,
                    });
                }
                hole = index;
            }
            index = (index + 1) & mask;
        }
    }

    fn header_ptr(&self, index: usize, slot_layout: SlotLayout) -> *mut SlotHeader {
        bucket_ptr(self.slots, index, slot_layout).cast::<SlotHeader>()
    }

    fn key_ptr(&self, index: usize, slot_layout: SlotLayout) -> *mut K {
        // SAFETY: the runtime slot layout places the key at this aligned offset.
        unsafe {
            bucket_ptr(self.slots, index, slot_layout)
                .add(slot_layout.key_offset)
                .cast()
        }
    }

    fn value_ptr(&self, index: usize, slot_layout: SlotLayout) -> *mut u8 {
        // SAFETY: the runtime slot layout places the value at this aligned offset.
        unsafe { bucket_ptr(self.slots, index, slot_layout).add(slot_layout.value_offset) }
    }

    fn read_header(&self, index: usize, slot_layout: SlotLayout) -> SlotHeader {
        // SAFETY: every bucket header is initialized by allocate_table.
        unsafe { self.header_ptr(index, slot_layout).read() }
    }
}

impl<K: Eq + Hash, S: BuildHasher> Drop for ErasedHashMap<K, S> {
    fn drop(&mut self) {
        if self.buckets == 0 {
            return;
        }

        // SAFETY: the callback was monomorphized for the registered K and T.
        unsafe { (self.drop_table)(self.slots, self.buckets, &mut self.len, true) };
    }
}

/// An insertion error that preserves the rejected key and value.
#[derive(Debug)]
pub struct TypeMismatch<K, T> {
    expected: TypeId,
    actual: TypeId,
    key: K,
    value: T,
}

impl<K, T> TypeMismatch<K, T> {
    /// Returns the type registered by the map.
    pub fn expected(&self) -> TypeId {
        self.expected
    }

    /// Returns the type of the rejected value.
    pub fn actual(&self) -> TypeId {
        self.actual
    }

    /// Recovers the key and value rejected by the insertion.
    pub fn into_parts(self) -> (K, T) {
        (self.key, self.value)
    }
}

impl<K, T> fmt::Display for TypeMismatch<K, T> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "value type {:?} does not match registered type {:?}",
            self.actual, self.expected
        )
    }
}

impl<K: fmt::Debug, T: fmt::Debug> Error for TypeMismatch<K, T> {}

struct AllocationGuard {
    ptr: NonNull<u8>,
    layout: Layout,
}

impl Drop for AllocationGuard {
    fn drop(&mut self) {
        // SAFETY: this guard exclusively owns this allocation and its layout.
        unsafe { dealloc(self.ptr.as_ptr(), self.layout) };
    }
}

struct ValueDropGuard {
    ptr: *mut u8,
    drop_value: unsafe fn(*mut u8),
}

impl Drop for ValueDropGuard {
    fn drop(&mut self) {
        // SAFETY: the guard is created only for a live value in a bucket.
        unsafe { (self.drop_value)(self.ptr) };
    }
}

unsafe fn drop_table_of<K, T>(
    slots: NonNull<u8>,
    buckets: usize,
    len: &mut usize,
    deallocate: bool,
) {
    if buckets == 0 {
        return;
    }

    let slot_layout = SlotLayout::new::<K>(Layout::new::<T>());
    let allocation_guard = if deallocate {
        Some(AllocationGuard {
            ptr: slots,
            layout: slot_layout.allocation(buckets),
        })
    } else {
        None
    };

    for index in 0..buckets {
        let bucket = bucket_ptr(slots, index, slot_layout);
        // SAFETY: all bucket headers were initialized by allocate_table.
        let header = unsafe { bucket.cast::<SlotHeader>().read() };
        if header.state != FULL {
            continue;
        }

        // Move the key out and install a value-drop guard before marking the
        // slot empty, so a panicking destructor cannot cause a double-drop.
        // SAFETY: a full bucket contains an initialized K and T.
        let key = unsafe { bucket.add(slot_layout.key_offset).cast::<K>().read() };
        let value_guard = ValueDropGuard {
            ptr: unsafe { bucket.add(slot_layout.value_offset) },
            drop_value: drop_value_of::<T>,
        };
        // SAFETY: the header is initialized and this entry is now being removed.
        unsafe {
            bucket.cast::<SlotHeader>().write(SlotHeader {
                hash: 0,
                state: EMPTY,
            });
        }
        *len -= 1;
        drop(key);
        drop(value_guard);
    }

    drop(allocation_guard);
}

unsafe fn drop_value_of<T>(value: *mut u8) {
    // SAFETY: callers only pass a pointer to an initialized value of this T.
    unsafe { value.cast::<T>().drop_in_place() };
}

fn bucket_ptr(slots: NonNull<u8>, index: usize, slot_layout: SlotLayout) -> *mut u8 {
    // SAFETY: callers pass an in-range index for an allocation built with this
    // slot layout. The stride is a multiple of the slot alignment.
    unsafe { slots.as_ptr().add(index * slot_layout.layout.size()) }
}

fn max_entries(buckets: usize) -> usize {
    buckets - buckets / 4
}

#[cfg(test)]
mod tests {
    use super::ErasedHashMap;
    use std::any::TypeId;
    use std::hash::{BuildHasherDefault, Hasher};
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn supports_insert_lookup_replace_remove_and_growth() {
        let mut map = ErasedHashMap::<String>::new::<u64>();
        assert_eq!(map.insert("visits".into(), 7_u64).unwrap(), None);
        assert_eq!(map.get::<u64, _>("visits"), Some(&7));
        assert!(map.get::<String, _>("visits").is_none());

        *map.get_mut::<u64, _>("visits").unwrap() += 1;
        assert_eq!(map.insert("visits".into(), 9_u64).unwrap(), Some(8));

        for index in 0..100 {
            assert!(map.insert(format!("key-{index}"), index as u64).is_ok());
        }
        for index in 0..100 {
            assert_eq!(
                map.get::<u64, _>(&format!("key-{index}")),
                Some(&(index as u64))
            );
        }
        assert_eq!(map.keys::<u64>().count(), map.len());

        map.reserve::<u64>(200);
        assert!(map.capacity() >= map.len() + 200);
        assert_eq!(map.remove::<u64, _>("visits"), Some(9));
        assert!(!map.contains_key::<u64, _>("visits"));
        map.shrink_to_fit::<u64>();
        assert!(map.capacity() >= map.len());
    }

    #[test]
    fn mismatched_insert_preserves_key_and_value_without_mutating_map() {
        let mut map = ErasedHashMap::<&str>::new::<u32>();
        assert!(map.insert("existing", 4_u32).is_ok());

        let error = map.insert("rejected", String::from("kept")).unwrap_err();
        assert_eq!(error.expected(), TypeId::of::<u32>());
        assert_eq!(error.actual(), TypeId::of::<String>());
        assert_eq!(error.into_parts(), ("rejected", String::from("kept")));
        assert_eq!(map.len(), 1);
        assert_eq!(map.get::<u32, _>("existing"), Some(&4));
        assert!(!map.contains_key::<u32, _>("rejected"));
    }

    #[derive(Default)]
    struct ConstantHasher;

    impl Hasher for ConstantHasher {
        fn finish(&self) -> u64 {
            0
        }

        fn write(&mut self, _bytes: &[u8]) {}
    }

    #[test]
    fn deletion_repairs_collision_clusters() {
        let hasher = BuildHasherDefault::<ConstantHasher>::default();
        let mut map = ErasedHashMap::<u32, _>::with_hasher::<String>(hasher);
        for key in 0..30 {
            assert!(map.insert(key, format!("{key}")).is_ok());
        }

        for key in [0, 3, 8, 14, 21, 29] {
            assert_eq!(map.remove::<String, _>(&key), Some(key.to_string()));
        }
        for key in 0..30 {
            let removed = [0, 3, 8, 14, 21, 29].contains(&key);
            assert_eq!(map.get::<String, _>(&key).is_some(), !removed);
        }
    }

    #[test]
    fn values_are_inline_in_the_table_allocation() {
        let mut map = ErasedHashMap::<u32>::new::<String>();
        for index in 0..40 {
            assert!(map.insert(index, format!("value-{index}")).is_ok());
        }

        let start = map.slots.as_ptr() as usize;
        let slot_layout = map.slot_layout::<String>().unwrap();
        let end = start + slot_layout.layout.size() * map.buckets;
        for index in 0..40 {
            let value = map.get::<String, _>(&index).unwrap() as *const String as usize;
            assert!((start..end).contains(&value));
        }
    }

    static DROPS: AtomicUsize = AtomicUsize::new(0);

    struct ZeroSizedDrop;

    impl Drop for ZeroSizedDrop {
        fn drop(&mut self) {
            DROPS.fetch_add(1, Ordering::SeqCst);
        }
    }

    #[test]
    fn zero_sized_values_are_dropped() {
        DROPS.store(0, Ordering::SeqCst);
        let mut map = ErasedHashMap::<u8>::new::<ZeroSizedDrop>();
        assert!(map.insert(1, ZeroSizedDrop).is_ok());
        map.clear();
        assert_eq!(DROPS.load(Ordering::SeqCst), 1);
    }

    #[repr(align(64))]
    struct AlignedZeroSized;

    #[test]
    fn over_aligned_zero_sized_values_have_inline_aligned_slots() {
        let mut map = ErasedHashMap::<u8>::new::<AlignedZeroSized>();
        assert!(map.insert(1, AlignedZeroSized).is_ok());

        let value = map.get::<AlignedZeroSized, _>(&1).unwrap() as *const AlignedZeroSized;
        assert_eq!(value as usize % 64, 0);
        let start = map.slots.as_ptr() as usize;
        let end =
            start + map.slot_layout::<AlignedZeroSized>().unwrap().layout.size() * map.buckets;
        assert!((start..end).contains(&(value as usize)));
    }
}
