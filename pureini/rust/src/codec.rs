use crate::types::{CompressionOption, EncodingInfo, EncodingOptions, FieldType, PointField};

type Result<T> = std::result::Result<T, String>;
/// The version that the encoder writes by default.
pub const ENCODING_VERSION: u8 = 5;
const MAX_ENCODING_VERSION: u8 = 7;
const MAGIC_HEADER: &[u8; 10] = b"CLOUDINI_V";
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeaderEncoding {
    Binary,
    Yaml,
}

pub fn encoding_info_to_yaml(info: &EncodingInfo) -> String {
    let mut yaml = format!(
        "version: {}\nwidth: {}\nheight: {}\npoint_step: {}\nencoding_opt: \
         {}\ncompression_opt: {}\n",
        info.version,
        info.width,
        info.height,
        info.point_step,
        info.encoding_opt.as_str(),
        info.compression_opt.as_str(),
    );
    if !info.encoding_config.is_empty() {
        yaml.push_str(&format!("encoding_config: {}\n", info.encoding_config));
    }
    yaml.push_str("fields:\n");
    for field in &info.fields {
        yaml.push_str(&format!(
            "  - name: {}\n    offset: {}\n    type: {}\n    resolution: {}\n",
            field.name,
            field.offset,
            field.field_type.as_str(),
            field
                .resolution
                .map_or_else(|| "null".to_string(), |value| value.to_string()),
        ));
    }
    yaml
}

pub fn encoding_info_from_yaml(yaml: &str) -> Result<EncodingInfo> {
    let mut info = EncodingInfo::default();
    let mut current_field: Option<PointField> = None;
    let mut has_known_key = false;
    for line in yaml.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if let Some(field_line) = trimmed.strip_prefix("- ") {
            if let Some(field) = current_field.take() {
                info.fields.push(field);
            }
            current_field = Some(PointField {
                name: String::new(),
                offset: 0,
                field_type: FieldType::Unknown,
                resolution: None,
            });
            apply_field_yaml(
                current_field.as_mut().unwrap(),
                split_yaml_entry(field_line)?,
            )?;
            has_known_key = true;
            continue;
        }

        let (key, value) = split_yaml_entry(trimmed)?;
        if let Some(field) = current_field.as_mut()
            && matches!(key, "name" | "offset" | "type" | "resolution")
        {
            apply_field_yaml(field, (key, value))?;
            continue;
        }
        match key {
            "version" => {
                info.version = parse_yaml_number(value, key)?;
                has_known_key = true;
            }
            "width" => {
                info.width = parse_yaml_number(value, key)?;
                has_known_key = true;
            }
            "height" => {
                info.height = parse_yaml_number(value, key)?;
                has_known_key = true;
            }
            "point_step" => {
                info.point_step = parse_yaml_number(value, key)?;
                has_known_key = true;
            }
            "encoding_opt" => {
                info.encoding_opt = EncodingOptions::from_str(value)
                    .ok_or_else(|| format!("Invalid encoding_opt '{value}'"))?;
                has_known_key = true;
            }
            "compression_opt" => {
                info.compression_opt = CompressionOption::from_str(value)
                    .ok_or_else(|| format!("Invalid compression_opt '{value}'"))?;
                has_known_key = true;
            }
            "encoding_config" => {
                info.encoding_config = value.to_string();
                has_known_key = true;
            }
            "fields" => {
                has_known_key = true;
            }
            _ => {}
        }
    }
    if let Some(field) = current_field {
        info.fields.push(field);
    }
    if !has_known_key {
        return Err("Malformed CloudINI YAML header: no recognized header fields".to_string());
    }
    Ok(info)
}

pub fn encode_header(info: &EncodingInfo, encoding: HeaderEncoding) -> Result<Vec<u8>> {
    if info.version > 99 {
        return Err(format!(
            "CloudINI versions must fit in two decimal digits, got {}",
            info.version
        ));
    }

    match encoding {
        HeaderEncoding::Yaml => {
            let yaml = encoding_info_to_yaml(info);
            let mut output = Vec::with_capacity(MAGIC_HEADER.len() + 3 + yaml.len() + 1);
            write_magic(info.version, &mut output);
            output.push(b'\n');
            output.extend_from_slice(yaml.as_bytes());
            output.push(0);
            Ok(output)
        }
        HeaderEncoding::Binary => {
            let mut output = Vec::new();
            write_magic(info.version, &mut output);
            output.extend_from_slice(&info.width.to_le_bytes());
            output.extend_from_slice(&info.height.to_le_bytes());
            output.extend_from_slice(&info.point_step.to_le_bytes());
            output.push(info.encoding_opt as u8);
            output.push(info.compression_opt as u8);
            let field_count = u16::try_from(info.fields.len())
                .map_err(|_| "CloudINI headers support at most 65535 fields".to_string())?;
            output.extend_from_slice(&field_count.to_le_bytes());
            for field in &info.fields {
                let name = field.name.as_bytes();
                let name_len = u16::try_from(name.len())
                    .map_err(|_| "CloudINI field names must fit in 65535 bytes".to_string())?;
                output.extend_from_slice(&name_len.to_le_bytes());
                output.extend_from_slice(name);
                output.extend_from_slice(&field.offset.to_le_bytes());
                output.push(field.field_type as u8);
                output.extend_from_slice(&field.resolution.unwrap_or(-1.0).to_le_bytes());
            }
            Ok(output)
        }
    }
}

fn decode_binary_header(
    data: &[u8],
    mut position: usize,
    version: u8,
) -> Result<(EncodingInfo, usize)> {
    let mut info = EncodingInfo {
        version,
        ..EncodingInfo::default()
    };
    info.width = read_u32(data, &mut position, "width")?;
    info.height = read_u32(data, &mut position, "height")?;
    info.point_step = read_u32(data, &mut position, "point_step")?;
    info.encoding_opt = encoding_option(read_u8(data, &mut position, "encoding option")?)?;
    info.compression_opt = compression_option(read_u8(data, &mut position, "compression option")?)?;
    let field_count = read_u16(data, &mut position, "field count")?;
    for _ in 0..field_count {
        let name_len = usize::from(read_u16(data, &mut position, "field name length")?);
        let name_bytes = read_slice(data, &mut position, name_len, "field name")?;
        let name = std::str::from_utf8(name_bytes)
            .map_err(|error| format!("Invalid UTF-8 field name: {error}"))?
            .to_string();
        let offset = read_u32(data, &mut position, "field offset")?;
        let field_type = field_type(read_u8(data, &mut position, "field type")?)?;
        let resolution =
            f32::from_le_bytes(read_array::<4>(data, &mut position, "field resolution")?);
        info.fields.push(PointField {
            name,
            offset,
            field_type,
            resolution: (resolution > 0.0).then_some(resolution),
        });
    }
    Ok((info, position))
}

pub fn decode_header(data: &[u8]) -> Result<(EncodingInfo, usize)> {
    if data.len() < MAGIC_HEADER.len() + 2 {
        return Err("Input too small to contain CloudINI header".to_string());
    }
    if &data[..MAGIC_HEADER.len()] != MAGIC_HEADER {
        return Err(format!(
            "Invalid magic header. Expected 'CLOUDINI_V', got: '{}'",
            String::from_utf8_lossy(&data[..MAGIC_HEADER.len()])
        ));
    }

    let version_digits = &data[MAGIC_HEADER.len()..MAGIC_HEADER.len() + 2];
    if !version_digits.iter().all(u8::is_ascii_digit) {
        return Err("CloudINI version is not two ASCII digits".to_string());
    }
    let version = (version_digits[0] - b'0') * 10 + version_digits[1] - b'0';
    if !(2..=MAX_ENCODING_VERSION).contains(&version) {
        return Err(format!(
            "Unsupported encoding version. Current is: {MAX_ENCODING_VERSION}, got: {version}"
        ));
    }

    let position = MAGIC_HEADER.len() + 2;
    if data.get(position) == Some(&b'\n') && data.get(position + 1) != Some(&b'{') {
        let yaml_start = position + 1;
        let looks_like_yaml = data
            .get(yaml_start)
            .is_some_and(|byte| byte.is_ascii_alphabetic() || *byte == b'#');
        if let Some(terminator) = data[yaml_start..].iter().position(|byte| *byte == 0)
            && terminator > 0
            && let Ok(yaml) = std::str::from_utf8(&data[yaml_start..yaml_start + terminator])
        {
            match encoding_info_from_yaml(yaml) {
                Ok(mut info) => {
                    info.version = version;
                    return Ok((info, yaml_start + terminator + 1));
                }
                Err(yaml_err) if looks_like_yaml => {
                    if let Ok(binary) = decode_binary_header(data, position, version) {
                        return Ok(binary);
                    }
                    return Err(yaml_err);
                }
                Err(_) => {}
            }
        } else if looks_like_yaml {
            return decode_binary_header(data, position, version)
                .map_err(|_| "Malformed YAML header: missing null terminator".to_string());
        }
    }

    decode_binary_header(data, position, version)
}

pub fn validate_info(info: &EncodingInfo) -> Result<()> {
    if info.point_step == 0 {
        return Err("point_step cannot be 0".to_string());
    }
    if !(2..=MAX_ENCODING_VERSION).contains(&info.version) {
        return Err(format!(
            "Unsupported encoding version. Current is: {MAX_ENCODING_VERSION}, got: {}",
            info.version
        ));
    }
    for field in &info.fields {
        let size = field.field_type.size_of();
        if size == 0 {
            return Err(format!("Unsupported field type for '{}'", field.name));
        }
        if field.offset as usize + size > info.point_step as usize {
            return Err(format!(
                "Field '{}' exceeds point_step {}",
                field.name, info.point_step
            ));
        }
        if let Some(resolution) = field.resolution
            && (!resolution.is_finite() || resolution <= 0.0)
        {
            return Err(format!(
                "Field '{}' resolution must be finite and positive",
                field.name
            ));
        }
        if info.encoding_opt == EncodingOptions::Lossy
            && field.field_type == FieldType::Float32
            && field
                .resolution
                .is_some_and(|resolution| !resolution.recip().is_finite())
        {
            return Err(format!(
                "Field '{}' resolution is too small for FLOAT32 lossy encoding",
                field.name
            ));
        }
    }
    Ok(())
}

fn split_yaml_entry(line: &str) -> Result<(&str, &str)> {
    let (key, value) = line
        .split_once(':')
        .ok_or_else(|| format!("Malformed CloudINI YAML line '{line}'"))?;
    Ok((key.trim(), value.trim()))
}

fn parse_yaml_number<T>(value: &str, key: &str) -> Result<T>
where
    T: std::str::FromStr,
    T::Err: std::fmt::Display,
{
    value
        .parse()
        .map_err(|error| format!("Invalid {key} '{value}': {error}"))
}

fn apply_field_yaml(field: &mut PointField, entry: (&str, &str)) -> Result<()> {
    let (key, value) = entry;
    match key {
        "name" => field.name = value.to_string(),
        "offset" => field.offset = parse_yaml_number(value, key)?,
        "type" => {
            field.field_type = FieldType::from_str(value)
                .ok_or_else(|| format!("Invalid field type '{value}'"))?;
        }
        "resolution" => {
            field.resolution = if value.eq_ignore_ascii_case("null") {
                None
            } else {
                Some(parse_yaml_number(value, key)?)
            };
        }
        _ => {}
    }
    Ok(())
}

fn write_magic(version: u8, output: &mut Vec<u8>) {
    output.extend_from_slice(MAGIC_HEADER);
    output.push(b'0' + version / 10);
    output.push(b'0' + version % 10);
}

fn encoding_option(value: u8) -> Result<EncodingOptions> {
    match value {
        0 => Ok(EncodingOptions::None),
        1 => Ok(EncodingOptions::Lossy),
        2 => Ok(EncodingOptions::Lossless),
        _ => Err(format!("Invalid CloudINI encoding option {value}")),
    }
}

fn compression_option(value: u8) -> Result<CompressionOption> {
    match value {
        0 => Ok(CompressionOption::None),
        1 => Ok(CompressionOption::Lz4),
        2 => Ok(CompressionOption::Zstd),
        _ => Err(format!("Invalid CloudINI compression option {value}")),
    }
}

fn field_type(value: u8) -> Result<FieldType> {
    match value {
        0 => Ok(FieldType::Unknown),
        1 => Ok(FieldType::Int8),
        2 => Ok(FieldType::Uint8),
        3 => Ok(FieldType::Int16),
        4 => Ok(FieldType::Uint16),
        5 => Ok(FieldType::Int32),
        6 => Ok(FieldType::Uint32),
        7 => Ok(FieldType::Float32),
        8 => Ok(FieldType::Float64),
        9 => Ok(FieldType::Int64),
        10 => Ok(FieldType::Uint64),
        _ => Err(format!("Invalid CloudINI field type {value}")),
    }
}

pub(crate) fn read_u8(data: &[u8], position: &mut usize, context: &str) -> Result<u8> {
    let value = *data
        .get(*position)
        .ok_or_else(|| format!("Truncated CloudINI data while reading {context}"))?;
    *position += 1;
    Ok(value)
}

fn read_u16(data: &[u8], position: &mut usize, context: &str) -> Result<u16> {
    Ok(u16::from_le_bytes(read_array(data, position, context)?))
}

fn read_u32(data: &[u8], position: &mut usize, context: &str) -> Result<u32> {
    Ok(u32::from_le_bytes(read_array(data, position, context)?))
}

fn read_array<const N: usize>(data: &[u8], position: &mut usize, context: &str) -> Result<[u8; N]> {
    read_slice(data, position, N, context)?
        .try_into()
        .map_err(|_| format!("Truncated CloudINI data while reading {context}"))
}

pub(crate) fn read_slice<'a>(
    data: &'a [u8],
    position: &mut usize,
    length: usize,
    context: &str,
) -> Result<&'a [u8]> {
    let end = position
        .checked_add(length)
        .ok_or_else(|| format!("CloudINI length overflow while reading {context}"))?;
    let value = data
        .get(*position..end)
        .ok_or_else(|| format!("Truncated CloudINI data while reading {context}"))?;
    *position = end;
    Ok(value)
}
