//! Bulk coding of varint streams from and into columns of `i32`, up to four varints per byte shuffle.
//!
//! The position of a varint is known only once the previous ones are parsed. Decoding several streams
//! in one loop lets the processor overlap those dependency chains, so a single stream is first cut into
//! parts at varint boundaries, which are cheap to find.
//!
//! Every decoding function returns `None` for what it does not handle: varints of more than four bytes, zero codes
//! (the NaN marker of float streams) and truncated streams. The caller then decodes value by value, which
//! also reports the errors.

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Below this magnitude a value has a varint of at most four bytes.
pub(crate) const MAX_BLOCK_VARINT: u64 = 1 << 27;

const PARTS: usize = 4;
const MIN_PART_VALUES: usize = 16;
const CONTINUATION_BITS: u64 = 0x8080_8080_8080_8080;
const LANES: usize = 4;
const LOAD_BYTES: usize = 16;
/// The bytes of a load that one step looks at.
const STEP_BYTES: usize = 8;
const MAX_VARINT_BYTES: usize = 4;

pub(crate) fn is_supported() -> bool {
    #[cfg(target_arch = "x86_64")]
    return is_x86_feature_detected!("sse4.1") && is_x86_feature_detected!("ssse3");
    #[cfg(not(target_arch = "x86_64"))]
    cfg!(target_arch = "aarch64")
}

/// How to spread the varints within eight bytes into 32-bit lanes.
#[derive(Clone, Copy)]
#[repr(align(16))]
struct Unpack {
    shuffle: [u8; 16],
}

/// The varints and the bytes that an `Unpack` consumes. No varint means that the first one is too long.
#[derive(Clone, Copy)]
struct UnpackSize {
    values: u8,
    bytes: u8,
    /// A bit per lane that holds a varint.
    lanes: u8,
}

/// Indexed by the continuation bits of the eight bytes.
static UNPACKS: ([Unpack; 256], [UnpackSize; 256]) = create_unpacks();

const fn create_unpacks() -> ([Unpack; 256], [UnpackSize; 256]) {
    let mut unpacks = [Unpack {
        shuffle: [0x80; 16],
    }; 256];
    let mut sizes = [UnpackSize {
        values: 0,
        bytes: 0,
        lanes: 0,
    }; 256];
    let mut mask = 0;
    while mask < 256 {
        let mut start = 0;
        let mut lane = 0;
        while lane < LANES {
            let mut end = start;
            while end < STEP_BYTES && (mask >> end) & 1 == 1 {
                end += 1;
            }
            let length = end + 1 - start;
            if end == STEP_BYTES || length > MAX_VARINT_BYTES {
                break;
            }
            let mut byte = 0;
            while byte < length {
                unpacks[mask].shuffle[lane * 4 + byte] = (start + byte) as u8;
                byte += 1;
            }
            start = end + 1;
            lane += 1;
        }
        sizes[mask] = UnpackSize {
            values: lane as u8,
            bytes: start as u8,
            lanes: (1 << lane) - 1,
        };
        mask += 1;
    }
    (unpacks, sizes)
}

/// Decodes the next one to four varints at `source` into `target`. Returns how many, and their size.
///
/// # Safety
/// `source` must be valid for reading 16 bytes and `target` for writing four values.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "ssse3,sse4.1")]
unsafe fn unpack(source: *const u8, target: *mut i32) -> Option<(usize, usize)> {
    let bytes = unsafe { _mm_loadu_si128(source.cast()) };
    let mask = (_mm_movemask_epi8(bytes) & 0xff) as usize;
    let size = UNPACKS.1[mask];
    let shuffle = unsafe { _mm_load_si128(UNPACKS.0[mask].shuffle.as_ptr().cast()) };
    let lanes = _mm_and_si128(_mm_shuffle_epi8(bytes, shuffle), _mm_set1_epi8(0x7f));
    // Joins the 7-bit groups in pairs, then the pairs.
    let halves = _mm_maddubs_epi16(_mm_set1_epi16(0x8001_u16 as i16), lanes);
    let codes = _mm_madd_epi16(halves, _mm_set1_epi32(0x4000_0001));
    let zeros = _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(
        codes,
        _mm_setzero_si128(),
    )));
    if zeros as u8 != !size.lanes & 0xf || size.values == 0 {
        return None;
    }
    let zigzag = _mm_sub_epi32(codes, _mm_set1_epi32(1));
    let sign = _mm_sub_epi32(
        _mm_setzero_si128(),
        _mm_and_si128(zigzag, _mm_set1_epi32(1)),
    );
    let values = _mm_xor_si128(_mm_srli_epi32::<1>(zigzag), sign);
    unsafe { _mm_storeu_si128(target.cast(), values) };
    Some((usize::from(size.values), usize::from(size.bytes)))
}

/// Decodes the next one to four varints at `source` into `target`. Returns how many, and their size.
///
/// # Safety
/// `source` must be valid for reading 16 bytes and `target` for writing four values.
#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon")]
unsafe fn unpack(source: *const u8, target: *mut i32) -> Option<(usize, usize)> {
    let bytes = unsafe { vld1q_u8(source) };
    let word = vgetq_lane_u64::<0>(vreinterpretq_u64_u8(bytes));
    let mask =
        (((word & CONTINUATION_BITS) >> 7).wrapping_mul(0x0102_0408_1020_4080) >> 56) as usize;
    let size = UNPACKS.1[mask];
    let shuffle = unsafe { vld1q_u8(UNPACKS.0[mask].shuffle.as_ptr()) };
    let lanes = vandq_u8(vqtbl1q_u8(bytes, shuffle), vdupq_n_u8(0x7f));
    // Joins the 7-bit groups in pairs, then the pairs.
    let halves = vreinterpretq_u16_u8(lanes);
    let halves = vsraq_n_u16::<1>(
        vandq_u16(halves, vdupq_n_u16(0x7f)),
        vbicq_u16(halves, vdupq_n_u16(0x7f)),
    );
    let pairs = vreinterpretq_u32_u16(halves);
    let codes = vsraq_n_u32::<2>(
        vandq_u32(pairs, vdupq_n_u32(0xffff)),
        vbicq_u32(pairs, vdupq_n_u32(0xffff)),
    );
    let filled = vandq_u32(vtstq_u32(codes, codes), unsafe {
        vld1q_u32([1, 2, 4, 8].as_ptr())
    });
    if vaddvq_u32(filled) != u32::from(size.lanes) || size.values == 0 {
        return None;
    }
    let zigzag = vsubq_u32(codes, vdupq_n_u32(1));
    let sign = vnegq_s32(vreinterpretq_s32_u32(vandq_u32(zigzag, vdupq_n_u32(1))));
    let values = veorq_s32(vreinterpretq_s32_u32(vshrq_n_u32::<1>(zigzag)), sign);
    unsafe { vst1q_s32(target, values) };
    Some((usize::from(size.values), usize::from(size.bytes)))
}

/// Decodes varints from the start of each stream until its column is full. Returns their encoded sizes.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub(crate) fn decode_streams<const N: usize>(
    streams: [&[u8]; N],
    mut columns: [&mut [i32]; N],
) -> Option<[usize; N]> {
    if !is_supported() {
        return None;
    }
    let mut positions = [0; N];
    let mut counts = [0; N];
    // The features that this needs were detected.
    unsafe { decode_steps(streams, &mut columns, &mut positions, &mut counts)? };
    for index in 0..N {
        let mut position = [positions[index]];
        let mut count = [counts[index]];
        unsafe {
            decode_steps(
                [streams[index]],
                &mut [&mut *columns[index]],
                &mut position,
                &mut count,
            )?;
        }
        positions[index] = position[0];
        for value in &mut columns[index][count[0]..] {
            *value = decode_one(streams[index], &mut positions[index])?;
        }
    }
    Some(positions)
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
pub(crate) fn decode_streams<const N: usize>(
    _streams: [&[u8]; N],
    _columns: [&mut [i32]; N],
) -> Option<[usize; N]> {
    None
}

/// Advances all streams together, until one of them is close to its end or the end of its column.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
fn decode_steps<const N: usize>(
    streams: [&[u8]; N],
    columns: &mut [&mut [i32]; N],
    positions: &mut [usize; N],
    counts: &mut [usize; N],
) -> Option<()> {
    let sources = streams.map(<[u8]>::as_ptr);
    let targets = columns.each_mut().map(|column| column.as_mut_ptr());
    let mut position = *positions;
    let mut count = *counts;
    loop {
        let mut steps = usize::MAX;
        for index in 0..N {
            let free_steps = (columns[index].len() - count[index]) / LANES;
            let bytes_left = streams[index].len() - position[index];
            let readable_steps = (bytes_left + STEP_BYTES).saturating_sub(LOAD_BYTES) / STEP_BYTES;
            steps = steps.min(free_steps).min(readable_steps);
        }
        if steps == 0 {
            break;
        }
        for _ in 0..steps {
            for index in 0..N {
                // A step reads 16 bytes, moves by at most 8, writes four values and moves by at most
                // four, so all steps stay within the stream and the column.
                let (values, bytes) = unsafe {
                    unpack(
                        sources[index].add(position[index]),
                        targets[index].add(count[index]),
                    )?
                };
                count[index] += values;
                position[index] += bytes;
            }
        }
    }
    *positions = position;
    *counts = count;
    Some(())
}

/// Decodes varints from the start of `stream` until `column` is full. Returns their encoded size.
pub(crate) fn decode_stream(stream: &[u8], column: &mut [i32]) -> Option<usize> {
    let part = column.len() / PARTS;
    if part < MIN_PART_VALUES {
        return decode_streams([stream], [column]).map(|[size]| size);
    }
    let [start_1, start_2, start_3] = find_varint_starts(stream, [part, 2 * part, 3 * part])?;
    let (column_0, rest) = column.split_at_mut(part);
    let (column_1, rest) = rest.split_at_mut(part);
    let (column_2, column_3) = rest.split_at_mut(part);
    let streams = [
        &stream[..start_1],
        &stream[start_1..start_2],
        &stream[start_2..start_3],
        &stream[start_3..],
    ];
    let sizes = decode_streams(streams, [column_0, column_1, column_2, column_3])?;
    Some(start_3 + sizes[3])
}

fn decode_one(stream: &[u8], position: &mut usize) -> Option<i32> {
    let mut code = 0_u32;
    for shift in (0..MAX_VARINT_BYTES).map(|index| 7 * index) {
        let byte = *stream.get(*position)?;
        *position += 1;
        code |= u32::from(byte & 0x7f) << shift;
        if byte & 0x80 == 0 {
            let zigzag = code.checked_sub(1)?;
            return Some((zigzag >> 1) as i32 ^ -((zigzag & 1) as i32));
        }
    }
    None
}

/// Where the varints number `indexes` start. The indexes are ascending and not 0.
fn find_varint_starts<const N: usize>(stream: &[u8], indexes: [usize; N]) -> Option<[usize; N]> {
    let mut starts = [0; N];
    let mut found = 0;
    let mut ended = 0;
    for (word_index, bytes) in stream.chunks(8).enumerate() {
        let mut word = [0xff; 8];
        word[..bytes.len()].copy_from_slice(bytes);
        let ends = !u64::from_le_bytes(word) & CONTINUATION_BITS;
        let count = ends.count_ones() as usize;
        while indexes[found] <= ended + count {
            let mut rest = ends;
            for _ in ended + 1..indexes[found] {
                rest &= rest - 1;
            }
            starts[found] = word_index * 8 + rest.trailing_zeros() as usize / 8 + 1;
            found += 1;
            if found == N {
                return Some(starts);
            }
        }
        ended += count;
    }
    None
}

/// Runs `operation` compiled for the instructions of `is_supported`, if the processor has them. This only
/// works for code that is inlined into the closure.
#[inline(always)]
pub(crate) fn vectorized<R>(operation: impl FnOnce() -> R) -> R {
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "ssse3,sse4.1")]
        fn run<R>(operation: impl FnOnce() -> R) -> R {
            operation()
        }
        if is_supported() {
            // The features that this needs were detected.
            return unsafe { run(operation) };
        }
    }
    operation()
}

/// The varint of a value from -2^27 to 2^27 without its 7-bit groups. `i32::MIN` becomes the NaN marker 0.
#[inline(always)]
fn value_to_code(value: i32) -> u32 {
    ((value << 1) ^ (value >> 31)).wrapping_add(1) as u32
}

/// The size of the varints of `values`, or of those whose entry in `valid` is 1.
pub(crate) fn varints_size(values: &[i32], valid: Option<&[u8]>) -> usize {
    #[inline(always)]
    fn size(value: i32) -> u32 {
        let code = value_to_code(value);
        1 + u32::from(code > 0x7f) + u32::from(code > 0x3fff) + u32::from(code > 0x1f_ffff)
    }
    let size = vectorized(
        #[inline(always)]
        || match valid {
            Some(valid) => values
                .iter()
                .zip(valid)
                .map(|(value, is_valid)| size(*value) * u32::from(*is_valid))
                .sum::<u32>(),
            None => values.iter().map(|value| size(*value)).sum(),
        },
    );
    size as usize
}

/// How to move four varints of up to four bytes in 32-bit lanes to the front.
#[derive(Clone, Copy)]
#[repr(align(16))]
struct Pack {
    shuffle: [u8; 16],
}

/// Indexed by the lengths of the varints as digits of a number to the base five.
static PACKS: [Pack; 625] = create_packs();

const fn create_packs() -> [Pack; 625] {
    let mut packs = [Pack {
        shuffle: [0x80; 16],
    }; 625];
    let mut index = 0;
    while index < 625 {
        let mut lengths = index;
        let mut position = 0;
        let mut lane = 0;
        while lane < LANES {
            let mut byte = 0;
            while byte < lengths % 5 {
                packs[index].shuffle[position] = (lane * 4 + byte) as u8;
                position += 1;
                byte += 1;
            }
            lengths /= 5;
            lane += 1;
        }
        index += 1;
    }
    packs
}

/// Writes the varints of four values from -2^27 to 2^27, except for those whose lane in `valid` is 0.
/// Returns their size.
///
/// # Safety
/// `target` must be valid for writing 16 bytes.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "ssse3,sse4.1")]
unsafe fn pack(values: &[i32; LANES], valid: &[u8; LANES], target: *mut u8) -> usize {
    let values = unsafe { _mm_loadu_si128(values.as_ptr().cast()) };
    let zigzag = _mm_xor_si128(_mm_slli_epi32::<1>(values), _mm_srai_epi32::<31>(values));
    let codes = _mm_add_epi32(zigzag, _mm_set1_epi32(1));
    // Splits the codes into pairs of 7-bit groups, then those into groups.
    let halves = _mm_or_si128(
        _mm_and_si128(codes, _mm_set1_epi32(0x3fff)),
        _mm_and_si128(_mm_slli_epi32::<2>(codes), _mm_set1_epi32(0x3fff_0000)),
    );
    let groups = _mm_or_si128(
        _mm_and_si128(halves, _mm_set1_epi16(0x7f)),
        _mm_and_si128(_mm_slli_epi16::<1>(halves), _mm_set1_epi16(0x7f00)),
    );
    let has_two = _mm_cmpgt_epi32(codes, _mm_set1_epi32(0x7f));
    let has_three = _mm_cmpgt_epi32(codes, _mm_set1_epi32(0x3fff));
    let has_four = _mm_cmpgt_epi32(codes, _mm_set1_epi32(0x1f_ffff));
    let continuation = _mm_or_si128(
        _mm_and_si128(has_two, _mm_set1_epi32(0x80)),
        _mm_or_si128(
            _mm_and_si128(has_three, _mm_set1_epi32(0x8000)),
            _mm_and_si128(has_four, _mm_set1_epi32(0x80_0000)),
        ),
    );
    // A comparison that holds is -1.
    let more = _mm_add_epi32(_mm_add_epi32(has_two, has_three), has_four);
    let lengths = _mm_sub_epi32(_mm_set1_epi32(1), more);
    let valid = _mm_cvtepu8_epi32(_mm_cvtsi32_si128(i32::from_le_bytes(*valid)));
    let lengths = _mm_and_si128(lengths, _mm_sub_epi32(_mm_setzero_si128(), valid));
    let lengths = _mm_packs_epi32(lengths, lengths);
    let index = _mm_madd_epi16(lengths, _mm_setr_epi16(1, 5, 25, 125, 0, 0, 0, 0));
    let index = _mm_add_epi32(index, _mm_srli_epi64::<32>(index));
    let size = _mm_madd_epi16(lengths, _mm_setr_epi16(1, 1, 1, 1, 0, 0, 0, 0));
    let size = _mm_add_epi32(size, _mm_srli_epi64::<32>(size));
    let shuffle = unsafe {
        _mm_load_si128(
            PACKS[_mm_cvtsi128_si32(index) as usize]
                .shuffle
                .as_ptr()
                .cast(),
        )
    };
    let packed = _mm_shuffle_epi8(_mm_or_si128(groups, continuation), shuffle);
    unsafe { _mm_storeu_si128(target.cast(), packed) };
    _mm_cvtsi128_si32(size) as usize
}

/// Writes the varints of four values from -2^27 to 2^27, except for those whose lane in `valid` is 0.
/// Returns their size.
///
/// # Safety
/// `target` must be valid for writing 16 bytes.
#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon")]
unsafe fn pack(values: &[i32; LANES], valid: &[u8; LANES], target: *mut u8) -> usize {
    let values = unsafe { vld1q_s32(values.as_ptr()) };
    let zigzag = veorq_s32(vshlq_n_s32::<1>(values), vshrq_n_s32::<31>(values));
    let codes = vaddq_u32(vreinterpretq_u32_s32(zigzag), vdupq_n_u32(1));
    // Splits the codes into pairs of 7-bit groups, then those into groups.
    let halves = vorrq_u32(
        vandq_u32(codes, vdupq_n_u32(0x3fff)),
        vandq_u32(vshlq_n_u32::<2>(codes), vdupq_n_u32(0x3fff_0000)),
    );
    let halves = vreinterpretq_u16_u32(halves);
    let groups = vorrq_u16(
        vandq_u16(halves, vdupq_n_u16(0x7f)),
        vandq_u16(vshlq_n_u16::<1>(halves), vdupq_n_u16(0x7f00)),
    );
    let has_two = vcgtq_u32(codes, vdupq_n_u32(0x7f));
    let has_three = vcgtq_u32(codes, vdupq_n_u32(0x3fff));
    let has_four = vcgtq_u32(codes, vdupq_n_u32(0x1f_ffff));
    let continuation = vorrq_u32(
        vandq_u32(has_two, vdupq_n_u32(0x80)),
        vorrq_u32(
            vandq_u32(has_three, vdupq_n_u32(0x8000)),
            vandq_u32(has_four, vdupq_n_u32(0x80_0000)),
        ),
    );
    // A comparison that holds is -1.
    let more = vaddq_u32(vaddq_u32(has_two, has_three), has_four);
    let valid = valid.map(u32::from);
    let lengths = vmulq_u32(vsubq_u32(vdupq_n_u32(1), more), unsafe {
        vld1q_u32(valid.as_ptr())
    });
    let index = vaddvq_u32(vmulq_u32(lengths, unsafe {
        vld1q_u32([1, 5, 25, 125].as_ptr())
    }));
    let shuffle = unsafe { vld1q_u8(PACKS[index as usize].shuffle.as_ptr()) };
    let bytes = vorrq_u8(
        vreinterpretq_u8_u16(groups),
        vreinterpretq_u8_u32(continuation),
    );
    unsafe { vst1q_u8(target, vqtbl1q_u8(bytes, shuffle)) };
    vaddvq_u32(lengths) as usize
}

/// Appends the varints of `values`, or of those whose entry in `valid` is 1 and not 0. The values are from
/// -2^27 to 2^27, or `i32::MIN` for the NaN marker.
pub(crate) fn append_varints(values: &[i32], valid: Option<&[u8]>, output: &mut Vec<u8>) {
    let mut done = 0;
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    if is_supported() {
        // The features that this needs were detected.
        done = unsafe { append_varint_blocks(values, valid, output) };
    }
    for index in done..values.len() {
        if valid.is_none_or(|valid| valid[index] == 1) {
            let mut code = value_to_code(values[index]);
            while code > 0x7f {
                output.push(code as u8 | 0x80);
                code >>= 7;
            }
            output.push(code as u8);
        }
    }
}

/// `append_varints` for all whole groups of four values. Returns the number of values that these have.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
fn append_varint_blocks(values: &[i32], valid: Option<&[u8]>, output: &mut Vec<u8>) -> usize {
    let (blocks, _) = values.as_chunks::<LANES>();
    output.reserve(blocks.len() * LANES * MAX_VARINT_BYTES);
    let start = output.len();
    let mut size = 0;
    // The reserve above has room for 16 bytes per block, more than any block moves the end by.
    unsafe {
        let target = output.as_mut_ptr().add(start);
        match valid {
            Some(valid) => {
                let (valid_blocks, _) = valid.as_chunks::<LANES>();
                for (block, valid_block) in blocks.iter().zip(valid_blocks) {
                    size += pack(block, valid_block, target.add(size));
                }
            }
            None => {
                for block in blocks {
                    size += pack(block, &[1; LANES], target.add(size));
                }
            }
        }
        output.set_len(start + size);
    }
    blocks.len() * LANES
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::varint::append;

    fn encode(values: &[i32]) -> Vec<u8> {
        let mut stream = Vec::new();
        for value in values {
            append(i64::from(*value), &mut stream);
        }
        stream
    }

    /// Values of every encoded size up to four bytes, in changing order.
    fn mixed_values(count: usize) -> Vec<i32> {
        let mut state = 1_u32;
        (0..count)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (state as i32 >> 5) >> (7 * ((state >> 8) % 4))
            })
            .collect()
    }

    #[test]
    fn decode_stream_returns_the_encoded_values() {
        if !is_supported() {
            return;
        }
        for count in [0, 1, 3, 4, 63, 64, 65, 1000] {
            let values = mixed_values(count);
            let mut stream = encode(&values);
            let size = stream.len();
            for trailing in [0, 1, 40] {
                stream.resize(size + trailing, 0x83);
                let mut column = vec![0; count];
                assert_eq!(decode_stream(&stream, &mut column), Some(size));
                assert_eq!(column, values);
            }
        }
    }

    #[test]
    fn decode_streams_of_different_sizes() {
        if !is_supported() {
            return;
        }
        let short = vec![-3; 500];
        let long = mixed_values(700);
        let (short_stream, long_stream) = (encode(&short), encode(&long));
        let (mut short_column, mut long_column) = (vec![0; 500], vec![0; 700]);
        assert_eq!(
            decode_streams(
                [&short_stream, &long_stream],
                [&mut short_column, &mut long_column]
            ),
            Some([short_stream.len(), long_stream.len()])
        );
        assert_eq!((short_column, long_column), (short, long));
    }

    #[test]
    fn decode_stream_rejects_what_needs_the_scalar_decoder() {
        let values = mixed_values(200);
        let stream = encode(&values);
        let mut column = vec![0; 200];
        assert_eq!(
            decode_stream(&stream[..stream.len() - 1], &mut column),
            None
        );
        assert_eq!(decode_stream(&[], &mut column), None);
        for index in [0, 77, 199] {
            let start = encode(&values[..index]).len();
            let end = encode(&values[..index + 1]).len();
            for replacement in [&[0][..], &[0x80, 0x80, 0x80, 0x80, 1][..]] {
                let corrupted = [&stream[..start], replacement, &stream[end..]].concat();
                assert_eq!(decode_stream(&corrupted, &mut column), None);
            }
        }
    }

    #[test]
    fn append_varints_writes_what_the_scalar_encoder_writes() {
        for count in [0, 1, 4, 5, 999] {
            let values = mixed_values(count);
            let valid = values.iter().map(|value| u8::from(value % 3 != 0));
            let valid = valid.collect::<Vec<_>>();
            let kept = values
                .iter()
                .zip(&valid)
                .filter(|(_, is_valid)| **is_valid == 1);
            let kept = kept.map(|(value, _)| *value).collect::<Vec<_>>();
            for (valid, expected) in [(None, encode(&values)), (Some(&valid[..]), encode(&kept))] {
                let mut stream = vec![7];
                append_varints(&values, valid, &mut stream);
                assert_eq!(stream[1..], expected);
                assert_eq!(varints_size(&values, valid), expected.len());
            }
        }
    }

    #[test]
    fn append_varints_writes_nan_markers() {
        let mut stream = Vec::new();
        append_varints(&[1, i32::MIN, 1, 1, i32::MIN], None, &mut stream);
        assert_eq!(stream, [3, 0, 3, 3, 0]);
    }
}
