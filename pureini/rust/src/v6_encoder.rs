//! Writer for the CloudINI V6 codec, see `v6` for the layout. The lag, the predictor of each chunk and the
//! mask kind are chosen like the C++ library chooses them for the first cloud of a stream, so that both
//! write the same bytes, unless some chunks have values that force their geometry to be raw.

use crate::codec::{append_regular_chunk, append_uvarint, is_adaptive_integer};
use crate::field_codec::{FieldEncoder, encoder_for_field};
use crate::types::EncodingInfo;
use crate::v6::{
    GEOMETRY_FIELDS, LAG, MASK_NAN, MASK_NONE, MASK_ZERO, MEDIAN, MODE_PREDICTED, MODE_RAW,
    PREVIOUS, SECOND_ORDER, is_float_column, median_prediction, uses_v6_codec,
};
use crate::varint::append as append_varint;
use crate::varint_block::{append_varints, varints_size, vectorized};

/// The predictor of a chunk is chosen on its first points.
const PREDICTOR_PROBE_POINTS: usize = 4096;
/// The lag is detected on the first points of a cloud.
const LAG_PROBE_POINTS: usize = 8192;
const LAG_PROBE_SAMPLES: usize = 64;
const MAX_LAG: usize = 2100;
/// Values are quantized with `f32` below this magnitude and with `f64` from there on.
const MAX_F32_QUANTIZED: f32 = 4_194_304.0; // 2^22
/// 1.5 * 2^23: adding it to a value below 2^22 leaves the units in the lowest bit.
const ROUNDING_OFFSET: f32 = 12_582_912.0;
/// Columns with a value from this magnitude on are stored raw.
const MAX_QUANTIZED: f64 = 1_125_899_906_842_624.0; // 2^50

/// The residual of a NaN: its varint code is 0.
const NAN_RESIDUAL: i32 = i32::MIN;

/// The points that are quantized at once, which is what makes the loops fit for vector instructions.
const BLOCK_POINTS: usize = 64;

const ALL_AXES: u8 = 0b111;

#[derive(Clone, Copy)]
struct Quantizer {
    offset: usize,
    inverse: f32,
    wide_inverse: f64,
}

impl Quantizer {
    fn new(offset: u32, resolution: f32) -> Self {
        Self {
            offset: offset as usize,
            inverse: 1.0 / resolution,
            wide_inverse: 1.0 / f64::from(resolution),
        }
    }

    #[inline(always)]
    fn read(&self, point: &[u8]) -> f32 {
        f32::from_le_bytes(point[self.offset..self.offset + 4].try_into().unwrap())
    }

    #[inline(always)]
    fn read_block(&self, points: &[u8], point_step: usize) -> [f32; BLOCK_POINTS] {
        let mut floats = [0.0; BLOCK_POINTS];
        for (point, value) in points.chunks_exact(point_step).zip(&mut floats) {
            *value = self.read(point);
        }
        floats
    }

    /// Quantizes with `f32`, a NaN to 0. The values are only right if all are below `MAX_F32_QUANTIZED`,
    /// which is returned too.
    #[inline(always)]
    fn quantize_block(&self, floats: &[f32; BLOCK_POINTS]) -> ([i32; BLOCK_POINTS], bool) {
        let mut quantized = [0; BLOCK_POINTS];
        let mut out_of_range = 0;
        for (value, quantized) in floats.iter().zip(&mut quantized) {
            // The sum has no bits left for a fraction, so it is rounded half to even.
            let sum = value * self.inverse + ROUNDING_OFFSET;
            let is_in_range = (sum - ROUNDING_OFFSET).abs() < MAX_F32_QUANTIZED;
            let difference = sum.to_bits().wrapping_sub(ROUNDING_OFFSET.to_bits()) as i32;
            *quantized = if value.is_nan() { 0 } else { difference };
            out_of_range |= i32::from(!value.is_nan() & !is_in_range);
        }
        (quantized, out_of_range == 0)
    }

    /// 0 for a NaN, `None` for a value that the streams cannot hold.
    fn quantize_wide(&self, value: f32) -> Option<i64> {
        if value.is_nan() {
            return Some(0);
        }
        let narrow = (value * self.inverse).round_ties_even();
        let quantized = if narrow.abs() < MAX_F32_QUANTIZED {
            f64::from(narrow)
        } else {
            (f64::from(value) * self.wide_inverse).round_ties_even()
        };
        (quantized.abs() < MAX_QUANTIZED).then_some(quantized as i64)
    }
}

/// Without an early exit, so that it is compiled to vector instructions.
#[inline(always)]
fn count(floats: &[f32; BLOCK_POINTS], predicate: impl Fn(f32) -> bool) -> i32 {
    floats
        .iter()
        .map(|value| i32::from(predicate(*value)))
        .sum()
}

enum Column {
    Float(Quantizer),
    Regular(FieldEncoder),
}

pub(crate) struct V6Encoder {
    geometry: [Quantizer; GEOMETRY_FIELDS],
    columns: Vec<Column>,
    /// The distance to the point that the lag predictors read: the row above in an organized cloud,
    /// otherwise detected on the first chunk that has no raw geometry.
    lag: Option<usize>,
    chunk: Chunk,
}

/// Quantized geometry of one chunk.
#[derive(Default)]
struct Chunk {
    /// What the predictors read: an invalid point repeats the previous value.
    values: [Vec<i32>; GEOMETRY_FIELDS],
    residuals: Vec<i32>,
    nan_axes: Vec<u8>,
    zero_axes: Vec<u8>,
    mask_kind: u8,
    /// 1 for a point that is in the streams, 0 for an invalid one. Empty without invalid points.
    valid: Vec<u8>,
    /// Replaces `values` when one of them does not fit there or is NaN in a valid point.
    wide_values: Option<[Vec<i64>; GEOMETRY_FIELDS]>,
}

impl V6Encoder {
    pub(crate) fn from_info(info: &EncodingInfo) -> Option<Self> {
        if !uses_v6_codec(info) {
            return None;
        }
        let quantizer = |index: usize| {
            let field = &info.fields[index];
            Quantizer::new(
                field.offset,
                field.resolution.expect("float columns have a resolution"),
            )
        };
        Some(Self {
            geometry: std::array::from_fn(quantizer),
            columns: (GEOMETRY_FIELDS..info.fields.len())
                .filter(|index| !is_adaptive_integer(info.fields[*index].field_type))
                .map(|index| {
                    let field = &info.fields[index];
                    if is_float_column(field) {
                        Column::Float(quantizer(index))
                    } else {
                        Column::Regular(encoder_for_field(field, info.encoding_opt, info.version))
                    }
                })
                .collect(),
            lag: (info.height > 1).then_some(info.width as usize),
            chunk: Chunk::default(),
        })
    }

    /// Appends the sections of one chunk that come before its integer sections, and where each starts.
    pub(crate) fn encode(
        &mut self,
        points: &[u8],
        point_step: usize,
        output: &mut Vec<u8>,
        section_starts: &mut Vec<usize>,
    ) {
        if self.chunk.quantize(&self.geometry, points, point_step) {
            self.encode_geometry(output, section_starts);
        } else {
            output.push(MODE_RAW);
            for quantizer in self.geometry {
                section_starts.push(output.len());
                append_raw_column(quantizer.offset, points, point_step, output);
            }
        }
        for column in &mut self.columns {
            section_starts.push(output.len());
            match column {
                Column::Float(quantizer) => {
                    encode_float_column(quantizer, &mut self.chunk, points, point_step, output);
                }
                Column::Regular(encoder) => {
                    encoder.reset();
                    append_regular_chunk(std::slice::from_mut(encoder), points, point_step, output);
                }
            }
        }
    }

    fn encode_geometry(&mut self, output: &mut Vec<u8>, section_starts: &mut Vec<usize>) {
        let chunk = &mut self.chunk;
        let lag = *self.lag.get_or_insert_with(|| chunk.detect_lag());
        let predictor = chunk.choose_predictor(lag);

        output.extend([MODE_PREDICTED, predictor]);
        append_uvarint(lag as u64, output);
        output.push(chunk.mask_kind);
        if chunk.mask_kind != MASK_NONE {
            output.extend(chunk.valid.chunks(8).map(|points| {
                let bits = points.iter().enumerate();
                bits.fold(0, |byte, (index, is_valid)| byte | is_valid << index)
            }));
        }
        let mut streams = Vec::new();
        let ends: [usize; GEOMETRY_FIELDS] = std::array::from_fn(|axis| {
            chunk.append_stream(axis, predictor, lag, &mut streams);
            streams.len()
        });
        append_uvarint(ends[0] as u64, output);
        append_uvarint((ends[1] - ends[0]) as u64, output);
        let start = output.len();
        section_starts.extend([start, start + ends[0], start + ends[1]]);
        output.extend_from_slice(&streams);
    }
}

impl Chunk {
    /// Returns `false` when the geometry has a value that the streams cannot hold.
    fn quantize(
        &mut self,
        geometry: &[Quantizer; GEOMETRY_FIELDS],
        points: &[u8],
        point_step: usize,
    ) -> bool {
        let point_count = points.len() / point_step;
        for axes in [&mut self.nan_axes, &mut self.zero_axes] {
            axes.clear();
            axes.resize(point_count, 0);
        }
        let mut is_narrow = true;
        for (axis, quantizer) in geometry.iter().enumerate() {
            let values = &mut self.values[axis];
            values.resize(point_count, 0);
            let (nan_axes, zero_axes) = (&mut self.nan_axes, &mut self.zero_axes);
            is_narrow &= vectorized(
                #[inline(always)]
                || {
                    let mut is_in_range = true;
                    for (((points, values), nan_axes), zero_axes) in points
                        .chunks(point_step * BLOCK_POINTS)
                        .zip(values.chunks_mut(BLOCK_POINTS))
                        .zip(nan_axes.chunks_mut(BLOCK_POINTS))
                        .zip(zero_axes.chunks_mut(BLOCK_POINTS))
                    {
                        let floats = quantizer.read_block(points, point_step);
                        let (quantized, block_is_in_range) = quantizer.quantize_block(&floats);
                        is_in_range &= block_is_in_range;
                        values.copy_from_slice(&quantized[..values.len()]);
                        if count(&floats, |value| value.is_nan()) > 0 {
                            for (axes, value) in nan_axes.iter_mut().zip(&floats) {
                                *axes |= u8::from(value.is_nan()) << axis;
                            }
                        }
                        if count(&floats, |value| value == 0.0) > 0 {
                            for (axes, value) in zero_axes.iter_mut().zip(&floats) {
                                *axes |= u8::from(*value == 0.0) << axis;
                            }
                        }
                    }
                    is_in_range
                },
            );
        }

        let count_all = |axes: &[u8]| axes.iter().filter(|axes| **axes == ALL_AXES).count();
        let nan_points = count_all(&self.nan_axes);
        let zero_points = count_all(&self.zero_axes);
        self.valid.clear();
        self.mask_kind = MASK_NONE;
        if nan_points + zero_points > 0 {
            let (kind, axes) = if nan_points >= zero_points {
                (MASK_NAN, &self.nan_axes)
            } else {
                (MASK_ZERO, &self.zero_axes)
            };
            self.mask_kind = kind;
            self.valid
                .extend(axes.iter().map(|axes| u8::from(*axes != ALL_AXES)));
        }

        self.wide_values = None;
        let has_nan_in_streams = if self.mask_kind == MASK_NAN {
            self.nan_axes
                .iter()
                .any(|axes| *axes != 0 && *axes != ALL_AXES)
        } else {
            self.nan_axes.iter().any(|axes| *axes != 0)
        };
        if !is_narrow || has_nan_in_streams {
            return self.quantize_wide(geometry, points, point_step);
        }
        if !self.valid.is_empty() {
            for values in &mut self.values {
                let mut previous = 0;
                for (value, is_valid) in values.iter_mut().zip(&self.valid) {
                    previous = if *is_valid == 1 { *value } else { previous };
                    *value = previous;
                }
            }
        }
        true
    }

    fn quantize_wide(
        &mut self,
        geometry: &[Quantizer; GEOMETRY_FIELDS],
        points: &[u8],
        point_step: usize,
    ) -> bool {
        let columns = geometry.each_ref().map(|quantizer| {
            points
                .chunks_exact(point_step)
                .map(|point| quantizer.quantize_wide(quantizer.read(point)))
                .collect::<Option<Vec<_>>>()
        });
        let [Some(x), Some(y), Some(z)] = columns else {
            return false;
        };
        self.wide_values = Some([x, y, z]);
        true
    }

    fn is_valid(&self, index: usize) -> bool {
        self.valid.get(index).is_none_or(|is_valid| *is_valid == 1)
    }

    /// The lag from 2 on with the smallest mean distance between points that far apart, on a sample. 0 for
    /// a chunk too short to tell.
    fn detect_lag(&self) -> usize {
        let count = self.nan_axes.len().min(LAG_PROBE_POINTS);
        if count < 64 {
            return 0;
        }
        let mut points = vec![[0_i64; GEOMETRY_FIELDS]; count];
        for axis in 0..GEOMETRY_FIELDS {
            let mut previous = 0;
            for (index, point) in points.iter_mut().enumerate() {
                if let Some(values) = &self.wide_values {
                    if self.is_valid(index) && (self.nan_axes[index] >> axis) & 1 == 0 {
                        previous = values[axis][index];
                    }
                } else {
                    previous = i64::from(self.values[axis][index]);
                }
                point[axis] = previous;
            }
        }

        let max_lag = MAX_LAG.min(count / 2);
        let span = count - max_lag;
        let mut best_lag = 0;
        let mut best_cost = i64::MAX;
        for lag in 2..=max_lag {
            let mut cost = 0;
            for sample in 0..LAG_PROBE_SAMPLES {
                let index = max_lag + sample * span / LAG_PROBE_SAMPLES;
                let (point, neighbor) = (points[index], points[index - lag]);
                for axis in 0..GEOMETRY_FIELDS {
                    cost += (point[axis] - neighbor[axis]).abs();
                }
                if cost >= best_cost {
                    break;
                }
            }
            if cost < best_cost {
                best_lag = lag;
                best_cost = cost;
            }
        }
        best_lag
    }

    /// The predictor with the smallest streams on the first points.
    fn choose_predictor(&mut self, lag: usize) -> u8 {
        let count = self.nan_axes.len().min(PREDICTOR_PROBE_POINTS);
        let candidates: &[u8] = if lag > 1 && lag + 1 < count {
            &[PREVIOUS, SECOND_ORDER, LAG, MEDIAN]
        } else {
            &[PREVIOUS, SECOND_ORDER]
        };
        let sizes = candidates.iter().map(|predictor| {
            let axes = 0..GEOMETRY_FIELDS;
            axes.map(|axis| self.stream_size(axis, *predictor, lag, count))
                .sum::<usize>()
        });
        // The first of the smallest ones.
        let (best, _) = sizes.enumerate().min_by_key(|(_, size)| *size).unwrap();
        candidates[best]
    }

    fn stream_size(&mut self, axis: usize, predictor: u8, lag: usize, count: usize) -> usize {
        if self.wide_values.is_some() {
            let mut stream = Vec::new();
            self.append_wide_stream(axis, predictor, lag, count, &mut stream);
            return stream.len();
        }
        self.residuals.resize(count, 0);
        store_residuals(
            &self.values[axis][..count],
            predictor,
            lag,
            &mut self.residuals,
        );
        varints_size(&self.residuals, self.valid.get(..count))
    }

    fn append_stream(&mut self, axis: usize, predictor: u8, lag: usize, output: &mut Vec<u8>) {
        let count = self.nan_axes.len();
        if self.wide_values.is_some() {
            self.append_wide_stream(axis, predictor, lag, count, output);
            return;
        }
        self.residuals.resize(count, 0);
        store_residuals(&self.values[axis], predictor, lag, &mut self.residuals);
        append_varints(&self.residuals, self.valid.get(..count), output);
    }

    fn append_wide_stream(
        &self,
        axis: usize,
        predictor: u8,
        lag: usize,
        count: usize,
        output: &mut Vec<u8>,
    ) {
        let values = self
            .wide_values
            .as_ref()
            .map(|values| &values[axis][..count])
            .expect("the chunk was quantized to wide values");
        let mut history = Vec::with_capacity(count);
        for (index, value) in values.iter().enumerate() {
            let previous = history.last().copied().unwrap_or(0);
            if !self.is_valid(index) {
                history.push(previous);
                continue;
            }
            let prediction = match predictor {
                LAG if index >= lag => history[index - lag],
                MEDIAN if index > lag => {
                    median_prediction(previous, history[index - lag], history[index - lag - 1])
                }
                SECOND_ORDER if index >= 2 => 2 * previous - history[index - 2],
                _ => previous,
            };
            if (self.nan_axes[index] >> axis) & 1 == 1 {
                history.push(prediction);
                output.push(0);
            } else {
                history.push(*value);
                append_varint(value - prediction, output);
            }
        }
    }
}

/// Stores the difference of each value and its prediction. Both are below 2^25 in magnitude.
fn store_residuals(values: &[i32], predictor: u8, lag: usize, residuals: &mut [i32]) {
    let first = match predictor {
        LAG => lag,
        MEDIAN => lag + 1,
        SECOND_ORDER => 2,
        _ => 1,
    }
    .min(values.len());
    // Without the neighbors of the predictor, the prediction is the previous value.
    let mut previous = 0;
    for (value, residual) in values[..first].iter().zip(&mut *residuals) {
        *residual = value - previous;
        previous = *value;
    }
    if first == values.len() {
        return;
    }
    let targets = residuals[first..].iter_mut().zip(&values[first..]);
    let lefts = &values[first - 1..];
    vectorized(
        #[inline(always)]
        || match predictor {
            LAG => {
                for ((residual, value), up) in targets.zip(values) {
                    *residual = value - up;
                }
            }
            MEDIAN => {
                let neighbors = lefts.iter().zip(&values[1..]).zip(values);
                for ((residual, value), ((left, up), up_left)) in targets.zip(neighbors) {
                    let gradient = left + up - up_left;
                    *residual = value - gradient.min(*left.max(up)).max(*left.min(up));
                }
            }
            SECOND_ORDER => {
                for ((residual, value), (left, second_left)) in
                    targets.zip(lefts.iter().zip(values))
                {
                    *residual = value - (2 * left - second_left);
                }
            }
            _ => {
                for ((residual, value), left) in targets.zip(lefts) {
                    *residual = value - left;
                }
            }
        },
    );
}

fn encode_float_column(
    quantizer: &Quantizer,
    chunk: &mut Chunk,
    points: &[u8],
    point_step: usize,
    output: &mut Vec<u8>,
) {
    let residuals = &mut chunk.residuals;
    residuals.resize(points.len() / point_step, 0);
    let is_narrow = vectorized(
        #[inline(always)]
        || {
            let mut is_in_range = true;
            let mut previous = 0;
            for (points, residuals) in points
                .chunks(point_step * BLOCK_POINTS)
                .zip(residuals.chunks_mut(BLOCK_POINTS))
            {
                let floats = quantizer.read_block(points, point_step);
                let (quantized, block_is_in_range) = quantizer.quantize_block(&floats);
                is_in_range &= block_is_in_range;
                if count(&floats, |value| value.is_nan()) > 0 {
                    for ((residual, value), quantized) in
                        residuals.iter_mut().zip(&floats).zip(quantized)
                    {
                        if value.is_nan() {
                            *residual = NAN_RESIDUAL;
                        } else {
                            *residual = quantized.wrapping_sub(previous);
                            previous = quantized;
                        }
                    }
                } else {
                    residuals[0] = quantized[0].wrapping_sub(previous);
                    for (residual, pair) in residuals[1..].iter_mut().zip(quantized.windows(2)) {
                        *residual = pair[1].wrapping_sub(pair[0]);
                    }
                    previous = quantized[residuals.len() - 1];
                }
            }
            is_in_range
        },
    );
    if is_narrow {
        output.push(MODE_PREDICTED);
        append_varints(residuals, None, output);
        return;
    }

    let start = output.len();
    output.push(MODE_PREDICTED);
    let mut previous = 0;
    for point in points.chunks_exact(point_step) {
        let value = quantizer.read(point);
        let Some(quantized) = quantizer.quantize_wide(value) else {
            output.truncate(start);
            output.push(MODE_RAW);
            append_raw_column(quantizer.offset, points, point_step, output);
            return;
        };
        if value.is_nan() {
            output.push(0);
        } else {
            append_varint(quantized - previous, output);
            previous = quantized;
        }
    }
}

fn append_raw_column(offset: usize, points: &[u8], point_step: usize, output: &mut Vec<u8>) {
    for point in points.chunks_exact(point_step) {
        output.extend_from_slice(&point[offset..offset + 4]);
    }
}
