//! Safe wrappers around the vendored C++ codec (see `shim.cpp`).

use std::borrow::Cow;
use std::ffi::{CStr, c_char};
use std::ptr::NonNull;

use crate::codec::validate_info;
use crate::types::{EncodingInfo, EncodingOptions, FieldType, PointField};

// These crates build the C libraries that the C++ code calls.
use lz4_sys as _;
use zstd_sys as _;

type Result<T> = std::result::Result<T, String>;

const MIN_WRITE_VERSION: u8 = 3;
/// Version 7 is version 6 with the lidar model, which `pureini` does not offer.
const MAX_WRITE_VERSION: u8 = 6;

#[repr(C)]
struct CField {
    name: *const u8,
    name_size: usize,
    offset: u32,
    field_type: u8,
    /// 0 for none.
    resolution: f32,
}

#[repr(C)]
struct CInfo {
    fields: *const CField,
    field_count: usize,
    width: u32,
    height: u32,
    point_step: u32,
    encoding: u8,
    compression: u8,
    version: u8,
}

#[repr(C)]
struct RawEncoder {
    _private: [u8; 0],
}

unsafe extern "C" {
    fn pureini_encoder_new(info: *const CInfo, error: *mut ErrorText) -> *mut RawEncoder;
    fn pureini_encoder_free(encoder: *mut RawEncoder);
    fn pureini_max_payload_size(
        encoder: *const RawEncoder,
        points: usize,
        error: *mut ErrorText,
    ) -> usize;
    #[allow(clippy::too_many_arguments)]
    fn pureini_encode(
        encoder: *mut RawEncoder,
        width: u32,
        height: u32,
        data: *const u8,
        size: usize,
        output: *mut u8,
        capacity: usize,
        error: *mut ErrorText,
    ) -> usize;
    fn pureini_decode(
        info: *const CInfo,
        payload: *const u8,
        size: usize,
        output: *mut u8,
        output_size: usize,
        error: *mut ErrorText,
    ) -> bool;
}

/// Zero-terminated; the C++ side has the same type.
#[repr(C)]
struct ErrorText([c_char; 256]);

impl ErrorText {
    fn new() -> Self {
        Self([0; 256])
    }
}

impl From<ErrorText> for String {
    fn from(error: ErrorText) -> Self {
        // The C++ side never writes the last byte.
        unsafe { CStr::from_ptr(error.0.as_ptr()) }
            .to_string_lossy()
            .into_owned()
    }
}

fn with_c_info<T>(info: &EncodingInfo, call: impl FnOnce(*const CInfo) -> T) -> T {
    let fields: Vec<CField> = info
        .fields
        .iter()
        .map(|field| CField {
            name: field.name.as_ptr(),
            name_size: field.name.len(),
            offset: field.offset,
            field_type: field.field_type as u8,
            resolution: field.resolution.unwrap_or(0.0),
        })
        .collect();
    call(&CInfo {
        fields: fields.as_ptr(),
        field_count: fields.len(),
        width: info.width,
        height: info.height,
        point_step: info.point_step,
        encoding: info.encoding_opt as u8,
        compression: info.compression_opt as u8,
        version: info.version,
    })
}

pub struct Encoder(NonNull<RawEncoder>);

// The C++ encoder is not tied to a thread, and `&mut self` keeps its calls apart.
unsafe impl Send for Encoder {}

impl Drop for Encoder {
    fn drop(&mut self) {
        unsafe { pureini_encoder_free(self.0.as_ptr()) }
    }
}

impl Encoder {
    pub fn new(info: &EncodingInfo) -> Result<Self> {
        validate_info(info)?;
        if !(MIN_WRITE_VERSION..=MAX_WRITE_VERSION).contains(&info.version) {
            return Err(format!(
                "Cannot write CloudINI version {}: choose {MIN_WRITE_VERSION} to {MAX_WRITE_VERSION}",
                info.version
            ));
        }
        let mut error = ErrorText::new();
        let encoder = with_c_info(info, |info| unsafe {
            pureini_encoder_new(info, &raw mut error)
        });
        NonNull::new(encoder).map(Self).ok_or_else(|| error.into())
    }

    /// `header` followed by the encoded cloud. Of `info`, only the width and height may differ from `new`.
    pub fn encode(
        &mut self,
        info: &EncodingInfo,
        header: &[u8],
        cloud_data: &[u8],
    ) -> Result<Vec<u8>> {
        let point_step = info.point_step as usize;
        let point_count = cloud_data.len() / point_step;
        let expected = info.width as usize * info.height as usize;
        if !cloud_data.len().is_multiple_of(point_step) || point_count != expected {
            return Err(format!(
                "Input cloud_data has {} bytes, but its point count, width * height, is {expected} \
                 with {point_step} bytes each",
                cloud_data.len()
            ));
        }
        let cloud_data = replace_out_of_range_floats(info, cloud_data);

        let mut error = ErrorText::new();
        let capacity =
            unsafe { pureini_max_payload_size(self.0.as_ptr(), point_count, &raw mut error) };
        if capacity == usize::MAX {
            return Err(error.into());
        }
        let mut output: Vec<u8> = Vec::with_capacity(header.len() + capacity);
        output.extend_from_slice(header);
        let size = unsafe {
            pureini_encode(
                self.0.as_ptr(),
                info.width,
                info.height,
                cloud_data.as_ptr(),
                cloud_data.len(),
                output.as_mut_ptr().add(header.len()),
                capacity,
                &raw mut error,
            )
        };
        if size == usize::MAX {
            return Err(error.into());
        }
        // The C++ side has written `size` bytes, at most `capacity`, after the header.
        unsafe { output.set_len(header.len() + size) };

        if let Some(field) = field_with_minimum_delta(info, &cloud_data) {
            let mut decoded = vec![0; cloud_data.len()];
            decode(info, &output[header.len()..], &mut decoded).map_err(|_| {
                format!(
                    "CloudINI varint cannot represent a step of -9223372036854775808 in field '{}'",
                    field.name
                )
            })?;
        }
        Ok(output)
    }
}

/// The C++ encoder saturates lossy floats that are infinite or too large for its integers, which can also
/// change the values after them: write NaN instead.
fn replace_out_of_range_floats<'a>(info: &EncodingInfo, cloud_data: &'a [u8]) -> Cow<'a, [u8]> {
    let point_step = info.point_step as usize;
    let limits = lossy_float_limits(info);
    // Blocks of points that fit the L1 cache, as every field is a pass over them.
    let has_out_of_range = cloud_data.chunks(256 * point_step).any(|points| {
        limits.iter().any(|(field, limit)| {
            points.chunks_exact(point_step).fold(false, |found, point| {
                found | is_beyond(point, field, *limit)
            })
        })
    });
    if !has_out_of_range {
        return Cow::Borrowed(cloud_data);
    }
    let mut output = cloud_data.to_vec();
    for point in output.chunks_exact_mut(point_step) {
        for (field, limit) in &limits {
            if is_beyond(point, field, *limit) {
                let bytes = &mut point[field.offset as usize..];
                match field.field_type {
                    FieldType::Float32 => bytes[..4].copy_from_slice(&f32::NAN.to_le_bytes()),
                    _ => bytes[..8].copy_from_slice(&f64::NAN.to_le_bytes()),
                }
            }
        }
    }
    Cow::Owned(output)
}

#[inline(always)]
fn is_beyond(point: &[u8], field: &PointField, limit: f64) -> bool {
    let offset = field.offset as usize;
    match field.field_type {
        FieldType::Float32 => f64::from(read(point, offset, f32::from_le_bytes)).abs() > limit,
        _ => read(point, offset, f64::from_le_bytes).abs() > limit,
    }
}

/// The fields that are stored as a number of steps, with the largest value that fits.
fn lossy_float_limits(info: &EncodingInfo) -> Vec<(&PointField, f64)> {
    if info.encoding_opt != EncodingOptions::Lossy {
        return Vec::new();
    }
    let is_lossy_float32 =
        |field: &&PointField| field.field_type == FieldType::Float32 && field.resolution.is_some();
    let leading = info.fields.iter().take_while(is_lossy_float32).count();
    // Version 6 stores the FLOAT32 fields of a chunk with such values as they are.
    let is_float32_exempt = info.version == 6 && leading >= 3;
    // Older versions code a group of 3 or 4 leading fields with 32-bit integers.
    let group = if matches!(leading, 3 | 4) { leading } else { 0 };
    info.fields
        .iter()
        .enumerate()
        .filter(|(_, field)| match field.field_type {
            FieldType::Float32 => !is_float32_exempt,
            field_type => field_type == FieldType::Float64,
        })
        .filter_map(|(index, field)| {
            // Half of the 64-bit range: the difference of two values has to fit too.
            let steps = if index < group { 31 } else { 62 };
            let margin = 1.0 - f64::from(f32::EPSILON);
            let limit = f64::from(field.resolution?) * 2f64.powi(steps) * margin;
            Some((field, limit))
        })
        .collect()
}

/// A 64-bit field with a step of `i64::MIN` between two points, or from 0 at any point, where a chunk can start.
/// Its varint is the code for NaN, so some modes of the C++ encoder write a cloud that cannot be decoded.
fn field_with_minimum_delta<'a>(
    info: &'a EncodingInfo,
    cloud_data: &[u8],
) -> Option<&'a PointField> {
    info.fields.iter().find(|field| {
        matches!(field.field_type, FieldType::Int64 | FieldType::Uint64) && {
            let mut previous = 0;
            (field.offset as usize..cloud_data.len())
                .step_by(info.point_step as usize)
                .any(|start| {
                    let value = read::<8, _>(cloud_data, start, i64::from_le_bytes);
                    let is_minimum = value == i64::MIN || value.wrapping_sub(previous) == i64::MIN;
                    previous = value;
                    is_minimum
                })
        }
    })
}

#[inline(always)]
fn read<const N: usize, T>(data: &[u8], start: usize, convert: impl Fn([u8; N]) -> T) -> T {
    convert(data[start..start + N].try_into().unwrap())
}

/// Decodes a payload without its header. Bytes of a point that no field covers are not written.
pub fn decode(info: &EncodingInfo, payload: &[u8], output: &mut [u8]) -> Result<()> {
    validate_info(info)?;
    // A version 2 payload has no point count, and the C++ decoder accepts one with too few points. With room for
    // one point less it fails if the payload is complete.
    if info.version == 2
        && let Some(shorter) = output.len().checked_sub(info.point_step as usize)
        && decode_native(info, payload, &mut output[..shorter]).is_ok()
    {
        return Err("CloudINI version 2 payload has fewer points than its header".to_owned());
    }
    decode_native(info, payload, output)
}

fn decode_native(info: &EncodingInfo, payload: &[u8], output: &mut [u8]) -> Result<()> {
    let mut error = ErrorText::new();
    let is_decoded = with_c_info(info, |info| unsafe {
        pureini_decode(
            info,
            payload.as_ptr(),
            payload.len(),
            output.as_mut_ptr(),
            output.len(),
            &raw mut error,
        )
    });
    if is_decoded {
        Ok(())
    } else {
        Err(error.into())
    }
}
