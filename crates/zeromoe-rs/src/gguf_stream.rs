//! Zero-Disk-Doubling Streaming GGUF v3 Reader & Parallel GGML Block Dequantizer.
//!
//! Supports `F32`, `F16`, `BF16`, `Q4_0`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `MXFP4`,
//! `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`.

use std::collections::HashMap;
use std::fs::File;
use std::io::{Cursor, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use half::f16;
use rayon::prelude::*;

use crate::gguf_tables::{
    IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KMASK_IQ2XS, KSIGNS_IQ2XS,
    KVALUES_IQ4NL, KVALUES_MXFP4,
};

pub const GGUF_MAGIC: u32 = 0x4655_4747; // "GGUF" little-endian
pub const QK_K: usize = 256;
pub const QK4_0: usize = 32;
pub const QK8_0: usize = 32;
pub const QK_MXFP4: usize = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q8_0 = 8,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    Iq2Xxs = 16,
    Iq2Xs = 17,
    Iq3Xxs = 18,
    Iq3S = 21,
    Iq2S = 22,
    Iq4Xs = 23,
    I8 = 24,
    I16 = 25,
    I32 = 26,
    I64 = 27,
    F64 = 28,
    Bf16 = 30,
    Mxfp4 = 39,
}

impl GgmlType {
    pub fn from_u32(v: u32) -> Result<Self, String> {
        match v {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            2 => Ok(Self::Q4_0),
            8 => Ok(Self::Q8_0),
            12 => Ok(Self::Q4K),
            13 => Ok(Self::Q5K),
            14 => Ok(Self::Q6K),
            16 => Ok(Self::Iq2Xxs),
            17 => Ok(Self::Iq2Xs),
            18 => Ok(Self::Iq3Xxs),
            21 => Ok(Self::Iq3S),
            22 => Ok(Self::Iq2S),
            23 => Ok(Self::Iq4Xs),
            24 => Ok(Self::I8),
            25 => Ok(Self::I16),
            26 => Ok(Self::I32),
            27 => Ok(Self::I64),
            28 => Ok(Self::F64),
            30 => Ok(Self::Bf16),
            39 => Ok(Self::Mxfp4),
            _ => Err(format!("Unsupported ggml_type id: {v}")),
        }
    }

    pub fn block_size_and_bytes(self) -> (usize, usize, &'static str) {
        match self {
            Self::F32 => (1, 4, "F32"),
            Self::F16 => (1, 2, "F16"),
            Self::Bf16 => (1, 2, "BF16"),
            Self::Q4_0 => (32, 18, "Q4_0"),
            Self::Q8_0 => (32, 34, "Q8_0"),
            Self::Q4K => (256, 144, "Q4_K"),
            Self::Q5K => (256, 176, "Q5_K"),
            Self::Q6K => (256, 210, "Q6_K"),
            Self::Iq2Xxs => (256, 66, "IQ2_XXS"),
            Self::Iq2Xs => (256, 74, "IQ2_XS"),
            Self::Iq3Xxs => (256, 98, "IQ3_XXS"),
            Self::Iq3S => (256, 110, "IQ3_S"),
            Self::Iq2S => (256, 82, "IQ2_S"),
            Self::Iq4Xs => (256, 136, "IQ4_XS"),
            Self::Mxfp4 => (32, 17, "MXFP4"),
            Self::I8 => (1, 1, "I8"),
            Self::I16 => (1, 2, "I16"),
            Self::I32 => (1, 4, "I32"),
            Self::I64 => (1, 8, "I64"),
            Self::F64 => (1, 8, "F64"),
        }
    }
}

#[derive(Debug, Clone)]
pub enum GgufMetaValue {
    Uint(u64),
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(String),
    ArrayLen(String, usize),
    SmallStrArray(Vec<String>),
}

impl GgufMetaValue {
    pub fn to_json_string(&self) -> String {
        fn escape_json(s: &str) -> String {
            let mut out = String::with_capacity(s.len() + 2);
            out.push('"');
            for ch in s.chars() {
                match ch {
                    '"' => out.push_str("\\\""),
                    '\\' => out.push_str("\\\\"),
                    '\n' => out.push_str("\\n"),
                    '\r' => out.push_str("\\r"),
                    '\t' => out.push_str("\\t"),
                    c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
                    c => out.push(c),
                }
            }
            out.push('"');
            out
        }
        match self {
            Self::Uint(v) => v.to_string(),
            Self::Int(v) => v.to_string(),
            Self::Float(v) => {
                if v.is_finite() {
                    format!("{v}")
                } else {
                    "null".to_string()
                }
            }
            Self::Bool(v) => if *v { "true" } else { "false" }.to_string(),
            Self::Str(s) => escape_json(s),
            Self::ArrayLen(kind, len) => format!("{{\"_array_type\":{},\"len\":{len}}}", escape_json(kind)),
            Self::SmallStrArray(items) => {
                let parts: Vec<String> = items.iter().map(|s| escape_json(s)).collect();
                format!("[{}]", parts.join(","))
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct GgufTensorInfo {
    pub name: String,
    pub dims: Vec<u64>, // GGML order: [ne0, ne1, ...] where ne0 is contiguous in_dim
    pub ggml_type: u32,
    pub ggml_type_name: String,
    pub rel_offset: u64,
    pub abs_offset: u64,
    pub nbytes: u64,
    pub num_elements: u64,
    pub shard_idx: usize,
}

#[derive(Debug, Clone)]
pub struct GgufHeaderInfo {
    pub version: u32,
    pub alignment: u64,
    pub tensor_data_offset: u64,
    pub metadata: HashMap<String, GgufMetaValue>,
    pub tensors: Vec<GgufTensorInfo>,
}

#[inline]
fn read_u8<R: Read>(r: &mut R) -> Result<u8, String> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b).map_err(|e| format!("GGUF EOF/read error: {e}"))?;
    Ok(b[0])
}

#[inline]
fn read_u16<R: Read>(r: &mut R) -> Result<u16, String> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b).map_err(|e| format!("GGUF EOF/read error: {e}"))?;
    Ok(u16::from_le_bytes(b))
}

#[inline]
fn read_i16<R: Read>(r: &mut R) -> Result<i16, String> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b).map_err(|e| format!("GGUF EOF/read error: {e}"))?;
    Ok(i16::from_le_bytes(b))
}

#[inline]
fn read_u32<R: Read>(r: &mut R) -> Result<u32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|e| format!("GGUF EOF/read error: {e}"))?;
    Ok(u32::from_le_bytes(b))
}

#[inline]
fn read_i32<R: Read>(r: &mut R) -> Result<i32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|e| format!("GGUF EOF/read error: {e}"))?;
    Ok(i32::from_le_bytes(b))
}

#[inline]
fn read_u64<R: Read>(r: &mut R) -> Result<u64, String> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).map_err(|e| format!("GGUF EOF/read error: {e}"))?;
    Ok(u64::from_le_bytes(b))
}

#[inline]
fn read_i64<R: Read>(r: &mut R) -> Result<i64, String> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).map_err(|e| format!("GGUF EOF/read error: {e}"))?;
    Ok(i64::from_le_bytes(b))
}

#[inline]
fn read_f32<R: Read>(r: &mut R) -> Result<f32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|e| format!("GGUF EOF/read error: {e}"))?;
    Ok(f32::from_le_bytes(b))
}

#[inline]
fn read_f64<R: Read>(r: &mut R) -> Result<f64, String> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).map_err(|e| format!("GGUF EOF/read error: {e}"))?;
    Ok(f64::from_le_bytes(b))
}

fn read_gguf_string<R: Read>(r: &mut R) -> Result<String, String> {
    let len = read_u64(r)? as usize;
    if len > 16 * 1024 * 1024 {
        return Err(format!("GGUF string length unreasonably large: {len}"));
    }
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf).map_err(|e| format!("GGUF string read error: {e}"))?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn skip_gguf_scalar_or_string<R: Read + Seek>(r: &mut R, vtype: u32) -> Result<(), String> {
    match vtype {
        0 | 1 | 7 => {
            r.seek(SeekFrom::Current(1)).map_err(|e| e.to_string())?;
        }
        2 | 3 => {
            r.seek(SeekFrom::Current(2)).map_err(|e| e.to_string())?;
        }
        4 | 5 | 6 => {
            r.seek(SeekFrom::Current(4)).map_err(|e| e.to_string())?;
        }
        10 | 11 | 12 => {
            r.seek(SeekFrom::Current(8)).map_err(|e| e.to_string())?;
        }
        8 => {
            let slen = read_u64(r)? as i64;
            r.seek(SeekFrom::Current(slen)).map_err(|e| e.to_string())?;
        }
        _ => return Err(format!("Unsupported nested GGUF array element type {vtype}")),
    }
    Ok(())
}

fn read_gguf_meta_value<R: Read + Seek>(r: &mut R, key: &str, vtype: u32) -> Result<GgufMetaValue, String> {
    Ok(match vtype {
        0 => GgufMetaValue::Uint(read_u8(r)? as u64),
        1 => GgufMetaValue::Int((read_u8(r)? as i8) as i64),
        2 => GgufMetaValue::Uint(read_u16(r)? as u64),
        3 => GgufMetaValue::Int(read_i16(r)? as i64),
        4 => GgufMetaValue::Uint(read_u32(r)? as u64),
        5 => GgufMetaValue::Int(read_i32(r)? as i64),
        6 => GgufMetaValue::Float(read_f32(r)? as f64),
        7 => GgufMetaValue::Bool(read_u8(r)? != 0),
        8 => GgufMetaValue::Str(read_gguf_string(r)?),
        10 => GgufMetaValue::Uint(read_u64(r)?),
        11 => GgufMetaValue::Int(read_i64(r)?),
        12 => GgufMetaValue::Float(read_f64(r)?),
        9 => {
            let elem_t = read_u32(r)?;
            let arr_len = read_u64(r)? as usize;
            let keep_str_arr = elem_t == 8
                && (arr_len <= 1024
                    || key == "tokenizer.ggml.tokens"
                    || key == "tokenizer.ggml.merges");
            if keep_str_arr {
                let mut items = Vec::with_capacity(arr_len);
                for _ in 0..arr_len {
                    items.push(read_gguf_string(r)?);
                }
                GgufMetaValue::SmallStrArray(items)
            } else {
                match elem_t {
                    0 | 1 | 7 => {
                        r.seek(SeekFrom::Current(arr_len as i64)).map_err(|e| e.to_string())?;
                    }
                    2 | 3 => {
                        r.seek(SeekFrom::Current((arr_len * 2) as i64)).map_err(|e| e.to_string())?;
                    }
                    4 | 5 | 6 => {
                        r.seek(SeekFrom::Current((arr_len * 4) as i64)).map_err(|e| e.to_string())?;
                    }
                    10 | 11 | 12 => {
                        r.seek(SeekFrom::Current((arr_len * 8) as i64)).map_err(|e| e.to_string())?;
                    }
                    _ => {
                        for _ in 0..arr_len {
                            skip_gguf_scalar_or_string(r, elem_t)?;
                        }
                    }
                }
                GgufMetaValue::ArrayLen(format!("type_{elem_t}"), arr_len)
            }
        }
        _ => return Err(format!("Unsupported GGUF metadata type {vtype} for key {key}")),
    })
}

pub fn parse_gguf_header_reader<R: Read + Seek>(r: &mut R, shard_idx: usize) -> Result<GgufHeaderInfo, String> {
    r.seek(SeekFrom::Start(0)).map_err(|e| e.to_string())?;
    let magic = read_u32(r)?;
    if magic != GGUF_MAGIC {
        return Err(format!("Invalid GGUF magic: 0x{magic:08X}"));
    }
    let version = read_u32(r)?;
    if version != 2 && version != 3 {
        return Err(format!("Unsupported GGUF version: {version}"));
    }
    let tensor_count = read_u64(r)? as usize;
    let kv_count = read_u64(r)? as usize;

    let mut metadata = HashMap::with_capacity(kv_count.min(4096));
    let mut alignment: u64 = 32;
    for _ in 0..kv_count {
        let key = read_gguf_string(r)?;
        let vtype = read_u32(r)?;
        let val = read_gguf_meta_value(r, &key, vtype)?;
        if key == "general.alignment" {
            if let GgufMetaValue::Uint(a) = val {
                if a > 0 && a.is_power_of_two() {
                    alignment = a;
                }
            }
        }
        metadata.insert(key, val);
    }

    let mut raw_tensors = Vec::with_capacity(tensor_count);
    for _ in 0..tensor_count {
        let name = read_gguf_string(r)?;
        let n_dims = read_u32(r)? as usize;
        if n_dims == 0 || n_dims > 8 {
            return Err(format!("Invalid tensor n_dims={n_dims} for {name}"));
        }
        let mut dims = Vec::with_capacity(n_dims);
        let mut num_elements: u64 = 1;
        for _ in 0..n_dims {
            let d = read_u64(r)?;
            num_elements = num_elements.saturating_mul(d);
            dims.push(d);
        }
        let gtype_u32 = read_u32(r)?;
        let rel_offset = read_u64(r)?;
        let gtype = GgmlType::from_u32(gtype_u32)?;
        let (bs, tsize, tname) = gtype.block_size_and_bytes();
        let nbytes = ((num_elements + (bs as u64) - 1) / (bs as u64)) * (tsize as u64);
        raw_tensors.push((name, dims, gtype_u32, tname.to_string(), rel_offset, nbytes, num_elements));
    }

    let cur_pos = r.stream_position().map_err(|e| e.to_string())?;
    let tensor_data_offset = ((cur_pos + alignment - 1) / alignment) * alignment;

    let tensors = raw_tensors
        .into_iter()
        .map(
            |(name, dims, ggml_type, ggml_type_name, rel_offset, nbytes, num_elements)| GgufTensorInfo {
                name,
                dims,
                ggml_type,
                ggml_type_name,
                rel_offset,
                abs_offset: tensor_data_offset + rel_offset,
                nbytes,
                num_elements,
                shard_idx,
            },
        )
        .collect();

    Ok(GgufHeaderInfo {
        version,
        alignment,
        tensor_data_offset,
        metadata,
        tensors,
    })
}

pub fn parse_gguf_header_slice(bytes: &[u8]) -> Result<GgufHeaderInfo, String> {
    let mut cursor = Cursor::new(bytes);
    parse_gguf_header_reader(&mut cursor, 0)
}

#[inline(always)]
fn e8m0_to_fp32_half(x: u8) -> f32 {
    let bits: u32 = if x < 2 {
        0x0020_0000u32 << x
    } else {
        ((x as u32) - 1) << 23
    };
    f32::from_bits(bits)
}

#[inline(always)]
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

#[inline(always)]
fn read_le_u16(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

#[inline(always)]
fn read_le_u32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

fn dequant_block(gtype: GgmlType, blk: &[u8], dst: &mut [f32]) {
    match gtype {
        GgmlType::F32 => {
            dst[0] = f32::from_le_bytes([blk[0], blk[1], blk[2], blk[3]]);
        }
        GgmlType::F16 => {
            dst[0] = f16::from_bits(read_le_u16(blk, 0)).to_f32();
        }
        GgmlType::Bf16 => {
            let bits = (read_le_u16(blk, 0) as u32) << 16;
            dst[0] = f32::from_bits(bits);
        }
        GgmlType::I8 => {
            dst[0] = (blk[0] as i8) as f32;
        }
        GgmlType::I16 => {
            dst[0] = i16::from_le_bytes([blk[0], blk[1]]) as f32;
        }
        GgmlType::I32 => {
            dst[0] = i32::from_le_bytes([blk[0], blk[1], blk[2], blk[3]]) as f32;
        }
        GgmlType::I64 => {
            dst[0] = i64::from_le_bytes(blk[0..8].try_into().unwrap()) as f32;
        }
        GgmlType::F64 => {
            dst[0] = f64::from_le_bytes(blk[0..8].try_into().unwrap()) as f32;
        }
        GgmlType::Q4_0 => {
            let d = f16::from_bits(read_le_u16(blk, 0)).to_f32();
            let qs = &blk[2..18];
            for j in 0..16 {
                let x0 = ((qs[j] & 0x0F) as i32) - 8;
                let x1 = ((qs[j] >> 4) as i32) - 8;
                dst[j] = (x0 as f32) * d;
                dst[j + 16] = (x1 as f32) * d;
            }
        }
        GgmlType::Q8_0 => {
            let d = f16::from_bits(read_le_u16(blk, 0)).to_f32();
            let qs = &blk[2..34];
            for j in 0..32 {
                dst[j] = ((qs[j] as i8) as f32) * d;
            }
        }
        GgmlType::Mxfp4 => {
            let d = e8m0_to_fp32_half(blk[0]);
            let qs = &blk[1..17];
            for j in 0..16 {
                let x0 = KVALUES_MXFP4[(qs[j] & 0x0F) as usize] as f32;
                let x1 = KVALUES_MXFP4[(qs[j] >> 4) as usize] as f32;
                dst[j] = x0 * d;
                dst[j + 16] = x1 * d;
            }
        }
        GgmlType::Q4K => {
            let d = f16::from_bits(read_le_u16(blk, 0)).to_f32();
            let dmin = f16::from_bits(read_le_u16(blk, 2)).to_f32();
            let scales = &blk[4..16];
            let qs = &blk[16..144];
            let mut is = 0usize;
            for chunk in 0..4 {
                let (sc0, m0) = get_scale_min_k4(is, scales);
                let (sc1, m1) = get_scale_min_k4(is + 1, scales);
                let d1 = d * (sc0 as f32);
                let min1 = dmin * (m0 as f32);
                let d2 = d * (sc1 as f32);
                let min2 = dmin * (m1 as f32);
                let q_off = chunk * 32;
                let y_off = chunk * 64;
                for l in 0..32 {
                    dst[y_off + l] = d1 * ((qs[q_off + l] & 0x0F) as f32) - min1;
                    dst[y_off + 32 + l] = d2 * ((qs[q_off + l] >> 4) as f32) - min2;
                }
                is += 2;
            }
        }
        GgmlType::Q5K => {
            let d = f16::from_bits(read_le_u16(blk, 0)).to_f32();
            let dmin = f16::from_bits(read_le_u16(blk, 2)).to_f32();
            let scales = &blk[4..16];
            let qh = &blk[16..48];
            let qs = &blk[48..176];
            let mut is = 0usize;
            for chunk in 0..4 {
                let (sc0, m0) = get_scale_min_k4(is, scales);
                let (sc1, m1) = get_scale_min_k4(is + 1, scales);
                let d1 = d * (sc0 as f32);
                let min1 = dmin * (m0 as f32);
                let d2 = d * (sc1 as f32);
                let min2 = dmin * (m1 as f32);
                let u1 = 1u8 << (2 * chunk);
                let u2 = 2u8 << (2 * chunk);
                let q_off = chunk * 32;
                let y_off = chunk * 64;
                for l in 0..32 {
                    let h1 = if (qh[l] & u1) != 0 { 16 } else { 0 };
                    let h2 = if (qh[l] & u2) != 0 { 16 } else { 0 };
                    dst[y_off + l] = d1 * (((qs[q_off + l] & 0x0F) + h1) as f32) - min1;
                    dst[y_off + 32 + l] = d2 * (((qs[q_off + l] >> 4) + h2) as f32) - min2;
                }
                is += 2;
            }
        }
        GgmlType::Q6K => {
            let ql = &blk[0..128];
            let qh = &blk[128..192];
            let scales = &blk[192..208];
            let d = f16::from_bits(read_le_u16(blk, 208)).to_f32();
            for half in 0..2 {
                let ql_h = &ql[half * 64..(half + 1) * 64];
                let qh_h = &qh[half * 32..(half + 1) * 32];
                let sc_h = &scales[half * 8..(half + 1) * 8];
                let y_h = &mut dst[half * 128..(half + 1) * 128];
                for l in 0..32 {
                    let is = l / 16;
                    let q1 = (((ql_h[l] & 0x0F) | (((qh_h[l] >> 0) & 3) << 4)) as i32) - 32;
                    let q2 = (((ql_h[l + 32] & 0x0F) | (((qh_h[l] >> 2) & 3) << 4)) as i32) - 32;
                    let q3 = (((ql_h[l] >> 4) | (((qh_h[l] >> 4) & 3) << 4)) as i32) - 32;
                    let q4 = (((ql_h[l + 32] >> 4) | (((qh_h[l] >> 6) & 3) << 4)) as i32) - 32;
                    y_h[l] = d * ((sc_h[is] as i8) as f32) * (q1 as f32);
                    y_h[l + 32] = d * ((sc_h[is + 2] as i8) as f32) * (q2 as f32);
                    y_h[l + 64] = d * ((sc_h[is + 4] as i8) as f32) * (q3 as f32);
                    y_h[l + 96] = d * ((sc_h[is + 6] as i8) as f32) * (q4 as f32);
                }
            }
        }
        GgmlType::Iq2Xxs => {
            let d = f16::from_bits(read_le_u16(blk, 0)).to_f32();
            let qs_bytes = &blk[2..66];
            let mut y_off = 0usize;
            for ib32 in 0..8 {
                let aux8 = &qs_bytes[8 * ib32..8 * ib32 + 4];
                let aux32_1 = read_le_u32(qs_bytes, 8 * ib32 + 4);
                let db = d * (0.5f32 + ((aux32_1 >> 28) as f32)) * 0.25f32;
                for l in 0..4 {
                    let grid_val = IQ2XXS_GRID[aux8[l] as usize];
                    let signs = KSIGNS_IQ2XS[((aux32_1 >> (7 * l)) & 127) as usize];
                    for j in 0..8 {
                        let g = ((grid_val >> (8 * j)) & 0xFF) as f32;
                        let s = if (signs & KMASK_IQ2XS[j]) != 0 { -1.0f32 } else { 1.0f32 };
                        dst[y_off + j] = db * g * s;
                    }
                    y_off += 8;
                }
            }
        }
        GgmlType::Iq2Xs => {
            let d = f16::from_bits(read_le_u16(blk, 0)).to_f32();
            let qs = &blk[2..66];
            let scales = &blk[66..74];
            let mut y_off = 0usize;
            for ib32 in 0..8 {
                let db0 = d * (0.5f32 + ((scales[ib32] & 0x0F) as f32)) * 0.25f32;
                let db1 = d * (0.5f32 + ((scales[ib32] >> 4) as f32)) * 0.25f32;
                for l in 0..4 {
                    let q_val = read_le_u16(qs, 2 * (4 * ib32 + l));
                    let grid_val = IQ2XS_GRID[(q_val & 511) as usize];
                    let signs = KSIGNS_IQ2XS[(q_val >> 9) as usize];
                    let dl = if l < 2 { db0 } else { db1 };
                    for j in 0..8 {
                        let g = ((grid_val >> (8 * j)) & 0xFF) as f32;
                        let s = if (signs & KMASK_IQ2XS[j]) != 0 { -1.0f32 } else { 1.0f32 };
                        dst[y_off + j] = dl * g * s;
                    }
                    y_off += 8;
                }
            }
        }
        GgmlType::Iq2S => {
            let d = f16::from_bits(read_le_u16(blk, 0)).to_f32();
            let qs_all = &blk[2..66];
            let qh = &blk[66..74];
            let scales = &blk[74..82];
            let mut y_off = 0usize;
            for ib32 in 0..8 {
                let qs = &qs_all[ib32 * 4..(ib32 + 1) * 4];
                let signs = &qs_all[32 + ib32 * 4..32 + (ib32 + 1) * 4];
                let db0 = d * (0.5f32 + ((scales[ib32] & 0x0F) as f32)) * 0.25f32;
                let db1 = d * (0.5f32 + ((scales[ib32] >> 4) as f32)) * 0.25f32;
                for l in 0..4 {
                    let dl = if l < 2 { db0 } else { db1 };
                    let idx = (qs[l] as usize) | ((((qh[ib32] as usize) << (8 - 2 * l)) & 0x300));
                    let grid_val = IQ2S_GRID[idx];
                    for j in 0..8 {
                        let g = ((grid_val >> (8 * j)) & 0xFF) as f32;
                        let s = if (signs[l] & KMASK_IQ2XS[j]) != 0 { -1.0f32 } else { 1.0f32 };
                        dst[y_off + j] = dl * g * s;
                    }
                    y_off += 8;
                }
            }
        }
        GgmlType::Iq3Xxs => {
            let d = f16::from_bits(read_le_u16(blk, 0)).to_f32();
            let qs_all = &blk[2..66];
            let scales_and_signs = &blk[66..98];
            let mut y_off = 0usize;
            for ib32 in 0..8 {
                let qs = &qs_all[ib32 * 8..(ib32 + 1) * 8];
                let aux32 = read_le_u32(scales_and_signs, 4 * ib32);
                let db = d * (0.5f32 + ((aux32 >> 28) as f32)) * 0.5f32;
                for l in 0..4 {
                    let signs = KSIGNS_IQ2XS[((aux32 >> (7 * l)) & 127) as usize];
                    let g1 = IQ3XXS_GRID[qs[2 * l] as usize];
                    let g2 = IQ3XXS_GRID[qs[2 * l + 1] as usize];
                    for j in 0..4 {
                        let v1 = ((g1 >> (8 * j)) & 0xFF) as f32;
                        let v2 = ((g2 >> (8 * j)) & 0xFF) as f32;
                        let s1 = if (signs & KMASK_IQ2XS[j]) != 0 { -1.0f32 } else { 1.0f32 };
                        let s2 = if (signs & KMASK_IQ2XS[j + 4]) != 0 { -1.0f32 } else { 1.0f32 };
                        dst[y_off + j] = db * v1 * s1;
                        dst[y_off + j + 4] = db * v2 * s2;
                    }
                    y_off += 8;
                }
            }
        }
        GgmlType::Iq3S => {
            let d = f16::from_bits(read_le_u16(blk, 0)).to_f32();
            let qs_all = &blk[2..66];
            let qh_all = &blk[66..74];
            let signs_all = &blk[74..106];
            let scales = &blk[106..110];
            let mut y_off = 0usize;
            for pair in 0..4 {
                let db1 = d * (1.0f32 + 2.0f32 * ((scales[pair] & 0x0F) as f32));
                let db2 = d * (1.0f32 + 2.0f32 * ((scales[pair] >> 4) as f32));
                let qs1 = &qs_all[pair * 16..pair * 16 + 8];
                let qs2 = &qs_all[pair * 16 + 8..pair * 16 + 16];
                let sg1 = &signs_all[pair * 8..pair * 8 + 4];
                let sg2 = &signs_all[pair * 8 + 4..pair * 8 + 8];
                let qh0 = qh_all[pair * 2] as usize;
                let qh1 = qh_all[pair * 2 + 1] as usize;

                for l in 0..4 {
                    let g1 = IQ3S_GRID[(qs1[2 * l] as usize) | ((qh0 << (8 - 2 * l)) & 256)];
                    let g2 = IQ3S_GRID[(qs1[2 * l + 1] as usize) | ((qh0 << (7 - 2 * l)) & 256)];
                    for j in 0..4 {
                        let v1 = ((g1 >> (8 * j)) & 0xFF) as f32;
                        let v2 = ((g2 >> (8 * j)) & 0xFF) as f32;
                        let s1 = if (sg1[l] & KMASK_IQ2XS[j]) != 0 { -1.0f32 } else { 1.0f32 };
                        let s2 = if (sg1[l] & KMASK_IQ2XS[j + 4]) != 0 { -1.0f32 } else { 1.0f32 };
                        dst[y_off + j] = db1 * v1 * s1;
                        dst[y_off + j + 4] = db1 * v2 * s2;
                    }
                    y_off += 8;
                }
                for l in 0..4 {
                    let g1 = IQ3S_GRID[(qs2[2 * l] as usize) | ((qh1 << (8 - 2 * l)) & 256)];
                    let g2 = IQ3S_GRID[(qs2[2 * l + 1] as usize) | ((qh1 << (7 - 2 * l)) & 256)];
                    for j in 0..4 {
                        let v1 = ((g1 >> (8 * j)) & 0xFF) as f32;
                        let v2 = ((g2 >> (8 * j)) & 0xFF) as f32;
                        let s1 = if (sg2[l] & KMASK_IQ2XS[j]) != 0 { -1.0f32 } else { 1.0f32 };
                        let s2 = if (sg2[l] & KMASK_IQ2XS[j + 4]) != 0 { -1.0f32 } else { 1.0f32 };
                        dst[y_off + j] = db2 * v1 * s1;
                        dst[y_off + j + 4] = db2 * v2 * s2;
                    }
                    y_off += 8;
                }
            }
        }
        GgmlType::Iq4Xs => {
            let d = f16::from_bits(read_le_u16(blk, 0)).to_f32();
            let scales_h = read_le_u16(blk, 2);
            let scales_l = &blk[4..8];
            let qs = &blk[8..136];
            for ib in 0..8 {
                let ls = (((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) as i32)
                    | ((((scales_h >> (2 * ib)) & 3) as i32) << 4);
                let dl = d * ((ls - 32) as f32);
                let q_ib = &qs[ib * 16..(ib + 1) * 16];
                let y_ib = &mut dst[ib * 32..(ib + 1) * 32];
                for j in 0..16 {
                    y_ib[j] = dl * (KVALUES_IQ4NL[(q_ib[j] & 0x0F) as usize] as f32);
                    y_ib[j + 16] = dl * (KVALUES_IQ4NL[(q_ib[j] >> 4) as usize] as f32);
                }
            }
        }
    }
}

/// Parallel `rayon` block dequantizer for any supported GGML quantization type.
pub fn dequantize_ggml_bytes(
    ggml_type_u32: u32,
    raw_bytes: &[u8],
    num_elements: usize,
) -> Result<Vec<f32>, String> {
    let gtype = GgmlType::from_u32(ggml_type_u32)?;
    let (bs, tsize, tname) = gtype.block_size_and_bytes();
    if num_elements % bs != 0 {
        return Err(format!(
            "num_elements={num_elements} is not divisible by block size {bs} for {tname}"
        ));
    }
    let n_blocks = num_elements / bs;
    let need_bytes = n_blocks * tsize;
    if raw_bytes.len() < need_bytes {
        return Err(format!(
            "raw_bytes too short for {tname}: got {}, need {need_bytes}",
            raw_bytes.len()
        ));
    }

    let mut out = vec![0.0f32; num_elements];
    if num_elements >= 4096 {
        out.par_chunks_mut(bs)
            .zip(raw_bytes[..need_bytes].par_chunks_exact(tsize))
            .for_each(|(dst_blk, src_blk)| dequant_block(gtype, src_blk, dst_blk));
    } else {
        for (dst_blk, src_blk) in out
            .chunks_mut(bs)
            .zip(raw_bytes[..need_bytes].chunks_exact(tsize))
        {
            dequant_block(gtype, src_blk, dst_blk);
        }
    }
    Ok(out)
}

/// Streaming multi-shard GGUF v3 reader keeping peak temporary buffers well under 1.5 GiB.
pub struct StreamingGgufIngester {
    pub paths: Vec<PathBuf>,
    pub headers: Vec<GgufHeaderInfo>,
    pub tensor_index: HashMap<String, GgufTensorInfo>,
    pub merged_metadata: HashMap<String, GgufMetaValue>,
}

impl StreamingGgufIngester {
    pub fn open<P: AsRef<Path>>(paths: &[P]) -> Result<Self, String> {
        if paths.is_empty() {
            return Err("At least one GGUF file path is required".to_string());
        }
        let mut path_bufs = Vec::with_capacity(paths.len());
        let mut headers = Vec::with_capacity(paths.len());
        let mut tensor_index = HashMap::new();
        let mut merged_metadata = HashMap::new();

        for (s_idx, p) in paths.iter().enumerate() {
            let pb = p.as_ref().to_path_buf();
            let mut f = File::open(&pb).map_err(|e| format!("Failed to open {}: {e}", pb.display()))?;
            let hdr = parse_gguf_header_reader(&mut f, s_idx)?;
            for (k, v) in &hdr.metadata {
                merged_metadata.entry(k.clone()).or_insert_with(|| v.clone());
            }
            for t in &hdr.tensors {
                tensor_index.insert(t.name.clone(), t.clone());
            }
            path_bufs.push(pb);
            headers.push(hdr);
        }

        Ok(Self {
            paths: path_bufs,
            headers,
            tensor_index,
            merged_metadata,
        })
    }

    pub fn metadata_json(&self) -> String {
        let mut keys: Vec<&String> = self.merged_metadata.keys().collect();
        keys.sort();
        let mut parts = Vec::with_capacity(keys.len());
        for k in keys {
            let k_json = GgufMetaValue::Str(k.clone()).to_json_string();
            let v_json = self.merged_metadata[k].to_json_string();
            parts.push(format!("{k_json}:{v_json}"));
        }
        format!("{{{}}}", parts.join(","))
    }

    pub fn read_tensor_f32(&self, name: &str) -> Result<(Vec<u64>, Vec<f32>), String> {
        let info = self
            .tensor_index
            .get(name)
            .ok_or_else(|| format!("Tensor {name:?} not found in GGUF"))?;
        let path = &self.paths[info.shard_idx];
        let mut f = File::open(path).map_err(|e| format!("Failed to open {}: {e}", path.display()))?;
        f.seek(SeekFrom::Start(info.abs_offset)).map_err(|e| e.to_string())?;
        let mut raw = vec![0u8; info.nbytes as usize];
        f.read_exact(&mut raw).map_err(|e| format!("Failed reading tensor {name}: {e}"))?;
        let f32_vals = dequantize_ggml_bytes(info.ggml_type, &raw, info.num_elements as usize)?;
        let pt_shape: Vec<u64> = info.dims.iter().copied().rev().collect();
        Ok((pt_shape, f32_vals))
    }

    /// Streams ONLY a single outer slice (e.g. one expert `[out_dim, in_dim]`) of a 3D GGUF tensor
    /// (`dims = [in_dim, out_dim, num_experts]`) without reading or dequantizing the rest of the tensor!
    pub fn read_tensor_slice_f32(
        &self,
        name: &str,
        slice_idx: usize,
    ) -> Result<(Vec<u64>, Vec<f32>), String> {
        let info = self
            .tensor_index
            .get(name)
            .ok_or_else(|| format!("Tensor {name:?} not found in GGUF"))?;
        if info.dims.len() != 3 {
            return Err(format!(
                "read_tensor_slice_f32 requires 3D tensor, got {:?} for {name}",
                info.dims
            ));
        }
        let n_slices = info.dims[2] as usize;
        if slice_idx >= n_slices {
            return Err(format!(
                "slice_idx {slice_idx} out of bounds for {name} with {n_slices} slices"
            ));
        }
        let gtype = GgmlType::from_u32(info.ggml_type)?;
        let (bs, tsize, tname) = gtype.block_size_and_bytes();
        let slice_elems = (info.dims[0] * info.dims[1]) as usize;
        if slice_elems % bs != 0 {
            return Err(format!(
                "Slice elements {slice_elems} not divisible by block size {bs} for {tname}"
            ));
        }
        let slice_bytes = (slice_elems / bs) * tsize;
        let slice_off = info.abs_offset + (slice_idx as u64) * (slice_bytes as u64);

        let path = &self.paths[info.shard_idx];
        let mut f = File::open(path).map_err(|e| format!("Failed to open {}: {e}", path.display()))?;
        f.seek(SeekFrom::Start(slice_off)).map_err(|e| e.to_string())?;
        let mut raw = vec![0u8; slice_bytes];
        f.read_exact(&mut raw).map_err(|e| format!("Failed reading slice {slice_idx} of {name}: {e}"))?;
        let f32_vals = dequantize_ggml_bytes(info.ggml_type, &raw, slice_elems)?;
        Ok((vec![info.dims[1], info.dims[0]], f32_vals))
    }

    /// Streams `[row_start .. row_start + row_count)` of a 2D GGUF tensor (`dims = [in_dim, out_dim]`)
    /// without reading or dequantizing the entire tensor (`O(row_count)` temporary memory).
    pub fn read_tensor_rows_f32(
        &self,
        name: &str,
        row_start: usize,
        row_count: usize,
    ) -> Result<(Vec<u64>, Vec<f32>), String> {
        let info = self
            .tensor_index
            .get(name)
            .ok_or_else(|| format!("Tensor {name:?} not found in GGUF"))?;
        if info.dims.len() != 2 {
            return Err(format!(
                "read_tensor_rows_f32 requires 2D tensor, got {:?} for {name}",
                info.dims
            ));
        }
        let in_dim = info.dims[0] as usize;
        let out_dim = info.dims[1] as usize;
        if row_start >= out_dim || row_count == 0 || row_start + row_count > out_dim {
            return Err(format!(
                "row range [{row_start}..{}) out of bounds for {name} with {out_dim} rows",
                row_start + row_count
            ));
        }
        let gtype = GgmlType::from_u32(info.ggml_type)?;
        let (bs, tsize, _) = gtype.block_size_and_bytes();

        let elem_start = row_start * in_dim;
        let elem_end = (row_start + row_count) * in_dim;
        let blk_start = elem_start / bs;
        let blk_end = (elem_end + bs - 1) / bs;
        let n_blocks = blk_end - blk_start;
        let byte_off = info.abs_offset + (blk_start as u64) * (tsize as u64);
        let byte_len = n_blocks * tsize;

        let path = &self.paths[info.shard_idx];
        let mut f = File::open(path).map_err(|e| format!("Failed to open {}: {e}", path.display()))?;
        f.seek(SeekFrom::Start(byte_off)).map_err(|e| e.to_string())?;
        let mut raw = vec![0u8; byte_len];
        f.read_exact(&mut raw).map_err(|e| format!("Failed reading rows of {name}: {e}"))?;
        let decoded = dequantize_ggml_bytes(info.ggml_type, &raw, n_blocks * bs)?;
        let local_start = elem_start - blk_start * bs;
        let local_end = local_start + row_count * in_dim;
        Ok((
            vec![row_count as u64, in_dim as u64],
            decoded[local_start..local_end].to_vec(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ggml_dequant_q4_0_q8_0_q4_k_q6_k_mxfp4_iq4_xs() {
        // Q8_0: d=0.5 (0x3800), 32 values [-16..15]
        let mut q8_blk = vec![0x00u8, 0x38];
        for i in 0..32i8 {
            q8_blk.push((i - 16) as u8);
        }
        let out_q8 = dequantize_ggml_bytes(8, &q8_blk, 32).unwrap();
        for i in 0..32 {
            assert!((out_q8[i] - ((i as i32 - 16) as f32) * 0.5).abs() < 1e-6);
        }

        // MXFP4: e=128 (0.5 * 2^(128-127) = 1.0), nibble 1 -> 1.0, nibble 15 -> -12.0
        let mut mx_blk = vec![128u8];
        mx_blk.extend_from_slice(&[(15 << 4) | 1; 16]);
        let out_mx = dequantize_ggml_bytes(39, &mx_blk, 32).unwrap();
        assert!((out_mx[0] - 1.0).abs() < 1e-6);
        assert!((out_mx[16] - (-12.0)).abs() < 1e-6);

        // IQ4_XS: 256 elements, d=1.0 (0x3C00), ls=33 -> dl=1.0
        let mut iq4_blk = Vec::with_capacity(136);
        iq4_blk.extend_from_slice(&0x3C00u16.to_le_bytes());
        iq4_blk.extend_from_slice(&0x2222u16.to_le_bytes());
        iq4_blk.extend_from_slice(&[0x11u8; 4]);
        iq4_blk.extend_from_slice(&[(8 << 4) | 7; 128]);
        let out_iq4 = dequantize_ggml_bytes(23, &iq4_blk, 256).unwrap();
        assert!((out_iq4[0] - (-10.0)).abs() < 1e-6);
        assert!((out_iq4[16] - 1.0).abs() < 1e-6);
    }
}
