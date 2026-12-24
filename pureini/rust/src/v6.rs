//! Reader for the CloudINI V6 codec: x, y, z as residual streams against a predictor chosen per
//! chunk, a mask of invalid points, and one stream per remaining float field. Integer fields keep
//! the V5 adaptive sections, which the caller reads after these sections.

use crate::codec::{Result, is_adaptive_integer, read_slice, read_u8, read_uvarint};
use crate::field_codec::{FieldDecoder, decoder_for_field};
use crate::types::{EncodingInfo, EncodingOptions, FieldType, PointField};
use crate::varint::decode_at as decode_varint_at;
use crate::varint_block::{decode_stream, decode_streams, is_supported};

pub(crate) const GEOMETRY_FIELDS: usize = 3;
const MAX_RESOLUTION: f32 = 1e18;

pub(crate) const MODE_RAW: u8 = 0;
pub(crate) const MODE_PREDICTED: u8 = 1;

pub(crate) const PREVIOUS: u8 = 0;
pub(crate) const LAG: u8 = 1;
pub(crate) const MEDIAN: u8 = 2;
pub(crate) const SECOND_ORDER: u8 = 3;

pub(crate) const MASK_NONE: u8 = 0;
pub(crate) const MASK_NAN: u8 = 1;
pub(crate) const MASK_ZERO: u8 = 2;

pub(crate) fn uses_v6_codec(info: &EncodingInfo) -> bool {
    info.version >= 6
        && info.encoding_opt == EncodingOptions::Lossy
        && info.fields.len() >= GEOMETRY_FIELDS
        && info.fields[..GEOMETRY_FIELDS].iter().all(is_float_column)
}

pub(crate) fn is_float_column(field: &PointField) -> bool {
    field.field_type == FieldType::Float32
        && field
            .resolution
            .is_some_and(|resolution| resolution > 0.0 && resolution < MAX_RESOLUTION)
}

#[derive(Clone, Copy)]
struct FloatColumn {
    offset: usize,
    resolution: f64,
}

impl FloatColumn {
    fn from_field(field: &PointField) -> Self {
        Self {
            offset: field.offset as usize,
            resolution: f64::from(field.resolution.expect("float columns have a resolution")),
        }
    }
}

/// How the residual streams of a chunk map to its points.
#[derive(Clone, Copy)]
struct Layout<'a> {
    predictor: u8,
    lag: usize,
    /// A bit per point, unset for the invalid ones, and the value of those.
    invalid: Option<(&'a [u8], f32)>,
}

enum Column {
    Float(FloatColumn),
    Regular(FieldDecoder),
}

pub(crate) struct V6Decoder {
    geometry: [FloatColumn; GEOMETRY_FIELDS],
    columns: Vec<Column>,
    history: Vec<[i64; GEOMETRY_FIELDS]>,
    block_history: Vec<Lanes>,
    residuals: Vec<i32>,
}

impl V6Decoder {
    pub(crate) fn from_info(info: &EncodingInfo) -> Option<Self> {
        if !uses_v6_codec(info) {
            return None;
        }
        let (geometry, others) = info.fields.split_at(GEOMETRY_FIELDS);
        Some(Self {
            geometry: std::array::from_fn(|axis| FloatColumn::from_field(&geometry[axis])),
            columns: others
                .iter()
                .filter(|field| !is_adaptive_integer(field.field_type))
                .map(|field| {
                    if is_float_column(field) {
                        Column::Float(FloatColumn::from_field(field))
                    } else {
                        Column::Regular(decoder_for_field(field, info.encoding_opt, info.version))
                    }
                })
                .collect(),
            history: Vec::new(),
            block_history: Vec::new(),
            residuals: Vec::new(),
        })
    }

    /// Decodes the sections of one chunk that come before its integer sections.
    pub(crate) fn decode(
        &mut self,
        stage: &[u8],
        position: &mut usize,
        output: &mut [u8],
        point_step: usize,
    ) -> Result<()> {
        self.decode_geometry(stage, position, output, point_step)?;
        for column in &mut self.columns {
            match column {
                Column::Float(column) => {
                    decode_float_column(
                        *column,
                        &mut self.residuals,
                        stage,
                        position,
                        output,
                        point_step,
                    )?;
                }
                Column::Regular(decoder) => {
                    decoder.reset();
                    if !decoder.decode_points(stage, position, output, point_step)? {
                        for point in output.chunks_exact_mut(point_step) {
                            decoder.decode(stage, position, point)?;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn decode_geometry(
        &mut self,
        stage: &[u8],
        position: &mut usize,
        output: &mut [u8],
        point_step: usize,
    ) -> Result<()> {
        match read_u8(stage, position, "V6 geometry mode")? {
            MODE_RAW => {
                for column in self.geometry {
                    read_raw_column(column.offset, stage, position, output, point_step)?;
                }
                return Ok(());
            }
            MODE_PREDICTED => {}
            mode => return Err(format!("V6: unknown geometry mode {mode}")),
        }
        let point_count = output.len() / point_step;
        let predictor = read_u8(stage, position, "V6 predictor")?;
        // No point has a neighbor further back than the chunk is long.
        let lag = read_uvarint(stage, position)?.min(point_count as u64 + 1) as usize;
        let invalid = match read_u8(stage, position, "V6 mask kind")? {
            MASK_NONE => None,
            kind @ (MASK_NAN | MASK_ZERO) => Some((
                read_slice(stage, position, point_count.div_ceil(8), "V6 validity mask")?,
                if kind == MASK_NAN { f32::NAN } else { 0.0 },
            )),
            kind => return Err(format!("V6: unknown mask kind {kind}")),
        };
        match predictor {
            LAG | MEDIAN if lag == 0 => return Err("V6: predictor lag is 0".to_string()),
            PREVIOUS | LAG | MEDIAN | SECOND_ORDER => {}
            _ => return Err(format!("V6: unknown predictor {predictor}")),
        }
        let x_size = read_stream_size(stage, position)?;
        let y_size = read_stream_size(stage, position)?;
        let x = read_slice(stage, position, x_size, "V6 x stream")?;
        let y = read_slice(stage, position, y_size, "V6 y stream")?;
        let z = &stage[*position..];

        let streams = [x, y, z];
        let layout = Layout {
            predictor,
            lag,
            invalid,
        };
        let consumed = match self.decode_blocks(streams, layout, output, point_step) {
            Some(consumed) => consumed,
            None => self.decode_points(streams, layout, output, point_step)?,
        };
        if consumed[0] != x.len() || consumed[1] != y.len() {
            return Err("V6: geometry stream sizes do not match their content".to_string());
        }
        *position += consumed[2];
        Ok(())
    }

    fn decode_points(
        &mut self,
        streams: [&[u8]; GEOMETRY_FIELDS],
        layout: Layout,
        output: &mut [u8],
        point_step: usize,
    ) -> Result<[usize; GEOMETRY_FIELDS]> {
        match layout.predictor {
            PREVIOUS => self.decode_points_with::<PREVIOUS>(streams, layout, output, point_step),
            LAG => self.decode_points_with::<LAG>(streams, layout, output, point_step),
            MEDIAN => self.decode_points_with::<MEDIAN>(streams, layout, output, point_step),
            _ => self.decode_points_with::<SECOND_ORDER>(streams, layout, output, point_step),
        }
    }

    /// Returns how many bytes of each stream were read. An invalid point is in no stream: it repeats
    /// the previous value for the predictors, and a NaN keeps the prediction.
    fn decode_points_with<const PREDICTOR: u8>(
        &mut self,
        streams: [&[u8]; GEOMETRY_FIELDS],
        Layout { lag, invalid, .. }: Layout,
        output: &mut [u8],
        point_step: usize,
    ) -> Result<[usize; GEOMETRY_FIELDS]> {
        let point_count = output.len() / point_step;
        let needs_history = PREDICTOR == LAG || PREDICTOR == MEDIAN;
        if needs_history {
            self.history.resize(point_count, [0; GEOMETRY_FIELDS]);
        }
        let history = &mut self.history[..];
        let geometry = self.geometry;
        let mut positions = [0; GEOMETRY_FIELDS];
        let mut previous = [0_i64; GEOMETRY_FIELDS];
        let mut second_previous = [0_i64; GEOMETRY_FIELDS];

        for (index, point) in output.chunks_exact_mut(point_step).enumerate() {
            let mut current = previous;
            if let Some((bits, value)) = invalid
                && (bits[index / 8] >> (index % 8)) & 1 == 0
            {
                for column in geometry {
                    store(point, column.offset, value);
                }
            } else {
                let (up, up_left) = match PREDICTOR {
                    LAG if index >= lag => (history[index - lag], previous),
                    MEDIAN if index > lag => (history[index - lag], history[index - lag - 1]),
                    // Without these neighbors both predictors fall back to the previous value.
                    _ => (previous, previous),
                };
                for axis in 0..GEOMETRY_FIELDS {
                    let left = previous[axis];
                    let prediction = match PREDICTOR {
                        LAG => up[axis],
                        MEDIAN => median_prediction(left, up[axis], up_left[axis]),
                        SECOND_ORDER if index >= 2 => {
                            left.wrapping_mul(2).wrapping_sub(second_previous[axis])
                        }
                        _ => left,
                    };
                    let (quantized, value) = read_value(
                        streams[axis],
                        &mut positions[axis],
                        prediction,
                        geometry[axis].resolution,
                    )?;
                    current[axis] = quantized;
                    store(point, geometry[axis].offset, value);
                }
            }
            if needs_history {
                history[index] = current;
            }
            second_previous = previous;
            previous = current;
        }
        Ok(positions)
    }
}

/// x, y, z and an unused lane.
type Lanes = [i32; 4];

const BLOCK_POINTS: usize = 64;

/// Whether `magnitude`, the bitwise or of absolute values, only has values that an `f32` holds exactly. The
/// product with an `f32` resolution then rounds like the product of `f64`s. Sums of three such values and a
/// residual of 28 bits do not overflow, so a wrong value cannot go unnoticed.
fn is_exact(magnitude: u32) -> bool {
    magnitude < 1 << 24
}

impl V6Decoder {
    /// Like `decode_points`, for streams without NaN markers and chunks of moderate values. Returns `None`,
    /// with part of the points written, for all others and on processors without the needed instructions.
    fn decode_blocks(
        &mut self,
        streams: [&[u8]; GEOMETRY_FIELDS],
        layout: Layout,
        output: &mut [u8],
        point_step: usize,
    ) -> Option<[usize; GEOMETRY_FIELDS]> {
        if !is_supported() {
            return None;
        }
        let point_count = output.len() / point_step;
        let valid_count = layout
            .invalid
            .map_or(point_count, |(bits, _)| count_ones(bits, point_count));
        self.residuals.resize(GEOMETRY_FIELDS * valid_count, 0);
        let (x, rest) = self.residuals.split_at_mut(valid_count);
        let (y, z) = rest.split_at_mut(valid_count);
        let consumed = decode_streams(streams, [&mut *x, &mut *y, &mut *z])?;

        let chunk = BlockChunk {
            residuals: [x, y, z],
            layout,
            offsets: self.geometry.map(|column| column.offset),
            resolution: self.geometry.map(|column| column.resolution as f32),
            point_step,
        };
        let history = &mut self.block_history;
        // The features that this needs were detected.
        #[allow(unused_unsafe)]
        let is_decoded = unsafe {
            match layout.predictor {
                PREVIOUS => reconstruct::<PREVIOUS>(chunk, history, output),
                LAG => reconstruct::<LAG>(chunk, history, output),
                MEDIAN => reconstruct::<MEDIAN>(chunk, history, output),
                _ => reconstruct::<SECOND_ORDER>(chunk, history, output),
            }
        };
        is_decoded.then_some(consumed)
    }
}

/// A chunk whose residuals are unpacked.
#[derive(Clone, Copy)]
struct BlockChunk<'a> {
    residuals: [&'a [i32]; GEOMETRY_FIELDS],
    layout: Layout<'a>,
    offsets: [usize; GEOMETRY_FIELDS],
    resolution: [f32; GEOMETRY_FIELDS],
    point_step: usize,
}

/// Returns `false` when a value is out of the range of `is_exact`. It is compiled for the vector instructions
/// that `is_supported` detects: x, y and z are the lanes of one register.
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "ssse3,sse4.1"))]
fn reconstruct<const PREDICTOR: u8>(
    chunk: BlockChunk,
    history: &mut Vec<Lanes>,
    output: &mut [u8],
) -> bool {
    let BlockChunk {
        residuals: [x, y, z],
        layout: Layout { lag, invalid, .. },
        offsets,
        resolution: [resolution_x, resolution_y, resolution_z],
        point_step,
    } = chunk;
    let point_count = output.len() / point_step;
    let needs_history = PREDICTOR == LAG || PREDICTOR == MEDIAN;
    if needs_history {
        history.resize(point_count, [0; 4]);
    }
    let resolution = [resolution_x, resolution_y, resolution_z, 0.0];
    let mut residuals = x.iter().zip(y).zip(z);
    let mut previous: Lanes = [0; 4];
    let mut second_previous: Lanes = [0; 4];

    for (block, points) in output.chunks_mut(point_step * BLOCK_POINTS).enumerate() {
        let first = block * BLOCK_POINTS;
        let mut valid = u64::MAX;
        let mut invalid_value = 0.0;
        if let Some((bits, value)) = invalid {
            valid = read_bits(&bits[first / 8..]);
            invalid_value = value;
        }
        let mut magnitude = [0_u32; 4];
        for (index, point) in points.chunks_exact_mut(point_step).enumerate() {
            let is_valid = (valid >> index) & 1 == 1;
            let index = first + index;
            let mut current = previous;
            let mut value = [invalid_value; 4];
            if is_valid {
                let prediction = match PREDICTOR {
                    LAG if index >= lag => history[index - lag],
                    MEDIAN if index > lag => {
                        let up = history[index - lag];
                        let up_left = history[index - lag - 1];
                        std::array::from_fn(|lane| {
                            let left = previous[lane];
                            let gradient = left.wrapping_add(up[lane]).wrapping_sub(up_left[lane]);
                            let low = left.min(up[lane]);
                            let high = left.max(up[lane]);
                            gradient.min(high).max(low)
                        })
                    }
                    SECOND_ORDER if index >= 2 => std::array::from_fn(|lane| {
                        previous[lane]
                            .wrapping_mul(2)
                            .wrapping_sub(second_previous[lane])
                    }),
                    _ => previous,
                };
                let Some(((x, y), z)) = residuals.next() else {
                    return false;
                };
                let residual = [*x, *y, *z, 0];
                current = std::array::from_fn(|lane| prediction[lane].wrapping_add(residual[lane]));
                magnitude =
                    std::array::from_fn(|lane| magnitude[lane] | current[lane].unsigned_abs());
                value = std::array::from_fn(|lane| current[lane] as f32 * resolution[lane]);
            }
            for (offset, value) in offsets.into_iter().zip(value) {
                store(point, offset, value);
            }
            if needs_history {
                history[index] = current;
            }
            second_previous = previous;
            previous = current;
        }
        if !magnitude.into_iter().all(is_exact) {
            return false;
        }
    }
    true
}

/// The first 64 bits of `bits`, or fewer at its end.
#[inline(always)]
fn read_bits(bits: &[u8]) -> u64 {
    let mut word = [0; 8];
    let size = bits.len().min(8);
    word[..size].copy_from_slice(&bits[..size]);
    u64::from_le_bytes(word)
}

/// LOCO-I median edge detector. The wrapping arithmetic only matters for corrupted streams.
#[inline(always)]
pub(crate) fn median_prediction(left: i64, up: i64, up_left: i64) -> i64 {
    let high = left.max(up);
    let low = left.min(up);
    if up_left >= high {
        low
    } else if up_left <= low {
        high
    } else {
        left.wrapping_add(up).wrapping_sub(up_left)
    }
}

/// The quantized value the predictors see, and the decoded float.
#[inline(always)]
fn read_value(
    stream: &[u8],
    position: &mut usize,
    prediction: i64,
    resolution: f64,
) -> Result<(i64, f32)> {
    if stream.get(*position) == Some(&0) {
        *position += 1;
        return Ok((prediction, f32::NAN));
    }
    let quantized = prediction.wrapping_add(decode_varint_at(stream, position)?);
    Ok((quantized, (quantized as f64 * resolution) as f32))
}

#[inline(always)]
fn store(point: &mut [u8], offset: usize, value: f32) {
    point[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}

fn read_stream_size(stage: &[u8], position: &mut usize) -> Result<usize> {
    usize::try_from(read_uvarint(stage, position)?)
        .map_err(|_| "V6: geometry stream size overflows usize".to_string())
}

fn read_raw_column(
    offset: usize,
    stage: &[u8],
    position: &mut usize,
    output: &mut [u8],
    point_step: usize,
) -> Result<()> {
    let size = output.len() / point_step * 4;
    let values = read_slice(stage, position, size, "V6 raw column")?;
    for (point, value) in output
        .chunks_exact_mut(point_step)
        .zip(values.chunks_exact(4))
    {
        point[offset..offset + 4].copy_from_slice(value);
    }
    Ok(())
}

fn decode_float_column(
    column: FloatColumn,
    residuals: &mut Vec<i32>,
    stage: &[u8],
    position: &mut usize,
    output: &mut [u8],
    point_step: usize,
) -> Result<()> {
    match read_u8(stage, position, "V6 float column mode")? {
        MODE_RAW => read_raw_column(column.offset, stage, position, output, point_step),
        MODE_PREDICTED => {
            let stream = &stage[*position..];
            residuals.resize(output.len() / point_step, 0);
            if let Some(size) = decode_stream(stream, residuals)
                && store_running_sums(residuals, column, output, point_step)
            {
                *position += size;
                return Ok(());
            }
            let mut previous = 0;
            for point in output.chunks_exact_mut(point_step) {
                let (quantized, value) = read_value(stage, position, previous, column.resolution)?;
                previous = quantized;
                store(point, column.offset, value);
            }
            Ok(())
        }
        mode => Err(format!("V6: unknown float column mode {mode}")),
    }
}

/// Stores the running sums of `residuals` as floats. Returns `false`, with part of the column written, when
/// a sum is out of the range of `is_exact`.
fn store_running_sums(
    residuals: &[i32],
    column: FloatColumn,
    output: &mut [u8],
    point_step: usize,
) -> bool {
    let resolution = column.resolution as f32;
    let mut quantized = 0_i32;
    for (points, residuals) in output
        .chunks_mut(point_step * BLOCK_POINTS)
        .zip(residuals.chunks(BLOCK_POINTS))
    {
        let mut magnitude = 0;
        for (point, residual) in points.chunks_exact_mut(point_step).zip(residuals) {
            quantized = quantized.wrapping_add(*residual);
            magnitude |= quantized.unsigned_abs();
            store(point, column.offset, quantized as f32 * resolution);
        }
        if !is_exact(magnitude) {
            return false;
        }
    }
    true
}

/// The number of set bits among the first `count` bits.
fn count_ones(bits: &[u8], count: usize) -> usize {
    let whole: u32 = bits[..count / 8].iter().map(|byte| byte.count_ones()).sum();
    let rest = (0..count % 8).filter(|bit| (bits[count / 8] >> bit) & 1 == 1);
    whole as usize + rest.count()
}
