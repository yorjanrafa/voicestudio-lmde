use super::TARGET_SAMPLE_RATE;
use cpal::traits::{DeviceTrait, HostTrait};
use cpal::{
    Device, DeviceDirection, DeviceId, Host, HostId, SampleFormat, StreamConfig,
    SupportedStreamConfigRange,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::str::FromStr;

const CANDIDATE_SAMPLE_RATES: &[u32] = &[48_000, 44_100, 96_000, 88_200, 32_000, 24_000, 16_000];
const ALSA_NOISE_PREFIXES: &[&str] = &[
    "null",
    "discard",
    "surround21",
    "surround40",
    "surround41",
    "surround50",
    "surround51",
    "surround71",
    "iec958",
    "spdif",
    "dmix",
    "dsnoop",
    "lavrate",
    "speex",
    "speexrate",
    "samplerate",
    "upmix",
    "vdownmix",
    "jack",
    "oss",
];

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum DeviceKind {
    Input,
    Output,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioDeviceInfo {
    pub id: String,
    pub name: String,
    pub kind: DeviceKind,
    pub is_default: bool,
    pub is_pipewire: bool,
    pub supports_48khz: bool,
    pub supports_f32: bool,
    pub preferred_sample_rate: u32,
    pub max_channels: u16,
    pub supported_sample_rates: Vec<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioDevicesSnapshot {
    pub host_name: String,
    pub inputs: Vec<AudioDeviceInfo>,
    pub outputs: Vec<AudioDeviceInfo>,
}

pub fn preferred_host() -> Host {
    if let Ok(pw) = cpal::host_from_id(HostId::PipeWire) {
        return pw;
    }
    cpal::default_host()
}

pub fn list_audio_devices() -> Result<AudioDevicesSnapshot, String> {
    let host = preferred_host();
    let is_pw_host = host.id() == HostId::PipeWire;
    let host_name = format!("{:?}", host.id());

    let default_input_id = host
        .default_input_device()
        .and_then(|d| d.id().ok())
        .map(|id| id.to_string());
    let default_output_id = host
        .default_output_device()
        .and_then(|d| d.id().ok())
        .map(|id| id.to_string());

    let mut inputs = Vec::new();
    if let Ok(devices) = host.input_devices() {
        for device in devices {
            if let Some(info) = build_device_info(
                &device,
                DeviceKind::Input,
                is_pw_host,
                default_input_id.as_deref(),
            ) {
                inputs.push(info);
            }
        }
    }

    let mut outputs = Vec::new();
    if let Ok(devices) = host.output_devices() {
        for device in devices {
            if let Some(info) = build_device_info(
                &device,
                DeviceKind::Output,
                is_pw_host,
                default_output_id.as_deref(),
            ) {
                outputs.push(info);
            }
        }
    }

    sort_devices(&mut inputs, is_pw_host);
    sort_devices(&mut outputs, is_pw_host);

    Ok(AudioDevicesSnapshot {
        host_name,
        inputs,
        outputs,
    })
}

fn find_device_by_id_or_name<I>(devices: I, target: &str) -> Option<Device>
where
    I: Iterator<Item = Device>,
{
    let mut fallback_match: Option<Device> = None;
    for dev in devices {
        let id_str = dev.id().map(|id| id.to_string()).unwrap_or_default();
        let desc_name = dev
            .description()
            .map(|d| d.name().to_string())
            .unwrap_or_default();
        if id_str == target || desc_name == target {
            return Some(dev);
        }
        if fallback_match.is_none() && (id_str.contains(target) || desc_name.contains(target)) {
            fallback_match = Some(dev);
        }
    }
    fallback_match
}

pub fn resolve_input_device(host: &Host, requested_id: Option<&str>) -> Result<Device, String> {
    let is_pw_host = host.id() == HostId::PipeWire;

    if let Some(target) = requested_id.filter(|s| !s.trim().is_empty()) {
        if let Ok(parsed_id) = DeviceId::from_str(target) {
            if let Some(dev) = host.device_by_id(&parsed_id) {
                return Ok(dev);
            }
        }
        if let Ok(devices) = host.input_devices() {
            if let Some(dev) = find_device_by_id_or_name(devices, target) {
                return Ok(dev);
            }
        }
        return Err(format!(
            "No se encontró el dispositivo de entrada '{target}'."
        ));
    }

    // On PipeWire, prefer the first concrete physical microphone over `input_default`
    // in case the desktop session's default source points to a speaker `.monitor`.
    if is_pw_host {
        if let Ok(devices) = host.input_devices() {
            let mut candidates: Vec<AudioDeviceInfo> = devices
                .filter_map(|d| build_device_info(&d, DeviceKind::Input, true, None))
                .collect();
            sort_devices(&mut candidates, true);
            if let Some(first) = candidates.first() {
                if let Ok(parsed_id) = DeviceId::from_str(&first.id) {
                    if let Some(dev) = host.device_by_id(&parsed_id) {
                        return Ok(dev);
                    }
                }
            }
        }
    }

    if let Some(default_dev) = host.default_input_device() {
        return Ok(default_dev);
    }

    if let Ok(mut devices) = host.input_devices() {
        if let Some(first) = devices.next() {
            return Ok(first);
        }
    }

    Err("No hay micrófonos o dispositivos de entrada de audio disponibles.".to_string())
}

pub fn resolve_output_device(host: &Host, requested_id: Option<&str>) -> Result<Device, String> {
    if let Some(target) = requested_id.filter(|s| !s.trim().is_empty()) {
        if let Ok(parsed_id) = DeviceId::from_str(target) {
            if let Some(dev) = host.device_by_id(&parsed_id) {
                return Ok(dev);
            }
        }
        if let Ok(devices) = host.output_devices() {
            if let Some(dev) = find_device_by_id_or_name(devices, target) {
                return Ok(dev);
            }
        }
        return Err(format!(
            "No se encontró el dispositivo de salida '{target}'."
        ));
    }

    if let Some(default_dev) = host.default_output_device() {
        return Ok(default_dev);
    }

    if let Ok(mut devices) = host.output_devices() {
        if let Some(first) = devices.next() {
            return Ok(first);
        }
    }

    Err("No hay dispositivos de salida de audio disponibles.".to_string())
}

fn score_stream_config(
    ranges: Vec<SupportedStreamConfigRange>,
    preferred_channels: u16,
) -> Option<(StreamConfig, SampleFormat)> {
    let mut best: Option<(i64, StreamConfig, SampleFormat)> = None;

    for range in &ranges {
        let channels = range.channels();
        if channels == 0 || channels > 8 {
            continue;
        }
        let min_r = range.min_sample_rate();
        let max_r = range.max_sample_rate();
        let rate = if min_r <= TARGET_SAMPLE_RATE && TARGET_SAMPLE_RATE <= max_r {
            TARGET_SAMPLE_RATE
        } else if min_r <= 44_100 && 44_100 <= max_r {
            44_100
        } else if min_r <= 96_000 && 96_000 <= max_r {
            96_000
        } else {
            max_r
        };

        let mut score: i64 = 0;
        if rate == TARGET_SAMPLE_RATE {
            score += 10_000;
        } else if rate == 96_000 {
            score += 5_000;
        } else if rate == 44_100 {
            score += 4_000;
        } else {
            score += 1_000 - ((rate as i64 - TARGET_SAMPLE_RATE as i64).abs() / 100);
        }

        score += match range.sample_format() {
            SampleFormat::F32 => 500,
            SampleFormat::I32 => 350,
            SampleFormat::I16 => 250,
            SampleFormat::U16 => 100,
            _ => 10,
        };

        if channels == preferred_channels {
            score += 120;
        } else if channels == 2 {
            score += 50;
        } else if channels == 1 {
            score += 40;
        } else {
            score += 15;
        }

        let candidate_cfg = range.with_sample_rate(rate);
        let fmt = candidate_cfg.sample_format();
        let stream_cfg: StreamConfig = candidate_cfg.into();

        if best
            .as_ref()
            .is_none_or(|(best_score, _, _)| score > *best_score)
        {
            best = Some((score, stream_cfg, fmt));
        }
    }

    best.map(|(_, cfg, fmt)| (cfg, fmt))
}

pub fn pick_best_input_config(
    device: &Device,
    is_pw_host: bool,
    channel_mode: &str,
) -> Result<(StreamConfig, SampleFormat), String> {
    let ranges: Vec<SupportedStreamConfigRange> = device
        .supported_input_configs()
        .map_err(|e| {
            format!("No se pudieron consultar los formatos soportados del dispositivo: {e}")
        })?
        .collect();

    let max_avail = ranges.iter().map(|r| r.channels()).max().unwrap_or(1);
    let preferred_channels = match channel_mode {
        "ch2" | "stereo" if max_avail >= 2 => 2,
        "ch1" if is_pw_host && max_avail <= 2 => 2.min(max_avail),
        "ch1" => 1,
        _ => {
            if max_avail == 1 {
                1
            } else if is_pw_host {
                2
            } else {
                1
            }
        }
    };

    if !ranges.is_empty() {
        if let Some(best) = score_stream_config(ranges, preferred_channels) {
            return Ok(best);
        }
    }

    let fallback = device
        .default_input_config()
        .map_err(|e| format!("No se encontró una configuración de captura compatible: {e}"))?;
    let fmt = fallback.sample_format();
    Ok((fallback.into(), fmt))
}

pub fn pick_best_output_config(device: &Device) -> Result<(StreamConfig, SampleFormat), String> {
    let ranges: Vec<SupportedStreamConfigRange> = device
        .supported_output_configs()
        .map_err(|e| {
            format!("No se pudieron consultar los formatos de salida soportados: {e}")
        })?
        .collect();

    if !ranges.is_empty() {
        if let Some(best) = score_stream_config(ranges, 2) {
            return Ok(best);
        }
    }

    let fallback = device
        .default_output_config()
        .map_err(|e| format!("No se encontró una configuración de salida compatible: {e}"))?;
    let fmt = fallback.sample_format();
    Ok((fallback.into(), fmt))
}

fn build_device_info(
    device: &Device,
    kind: DeviceKind,
    is_pw_host: bool,
    default_id: Option<&str>,
) -> Option<AudioDeviceInfo> {
    let dev_id = device.id().ok()?;
    let id_full = dev_id.to_string();
    let id_node = dev_id.id().to_string();
    let desc = device.description().ok()?;
    let raw_name = desc.name().to_string();
    let driver = desc.driver().map(|s| s.to_string());

    if is_pw_host {
        // Ignore transient app client nodes (e.g., pavucontrol, cinnamon meters) without hardware/virtual device driver.
        if raw_name == "unknown" && driver.is_none() {
            return None;
        }
        match kind {
            DeviceKind::Input => {
                // Exclude output sinks / monitor loopbacks from microphone input list.
                if desc.direction() != DeviceDirection::Input
                    || id_node == "sink_default"
                    || id_node.starts_with("alsa_output.")
                    || driver.as_deref() == Some("api.alsa.pcm.sink")
                    || driver.as_deref() == Some("support.null-audio-sink")
                {
                    return None;
                }
            }
            DeviceKind::Output => {
                if id_node == "sink_default" {
                    return None;
                }
            }
        }
    } else if should_skip_alsa_alias(&raw_name) {
        return None;
    }

    let ranges: Vec<SupportedStreamConfigRange> = match kind {
        DeviceKind::Input => device.supported_input_configs().ok()?.collect(),
        DeviceKind::Output => device.supported_output_configs().ok()?.collect(),
    };

    if ranges.is_empty() {
        return None;
    }

    let (supported_sample_rates, supports_48khz, supports_f32, max_channels) =
        summarize_config_ranges(&ranges);

    if max_channels == 0 {
        return None;
    }

    let preferred_sample_rate = if supports_48khz {
        TARGET_SAMPLE_RATE
    } else if supported_sample_rates.contains(&44_100) {
        44_100
    } else if let Some(&first) = supported_sample_rates.first() {
        first
    } else {
        ranges[0].max_sample_rate()
    };

    let display_name = match id_node.as_str() {
        "input_default" => "Predeterminado del sistema (PipeWire)".to_string(),
        "output_default" => "Salida predeterminada (PipeWire)".to_string(),
        _ => raw_name,
    };

    Some(AudioDeviceInfo {
        is_default: default_id.is_some_and(|d| d == id_full),
        is_pipewire: is_pw_host || is_pipewire_name(&display_name),
        id: id_full,
        name: display_name,
        kind,
        supports_48khz,
        supports_f32,
        preferred_sample_rate,
        max_channels,
        supported_sample_rates,
    })
}

fn summarize_config_ranges(
    ranges: &[SupportedStreamConfigRange],
) -> (Vec<u32>, bool, bool, u16) {
    let mut rates_set = BTreeSet::new();
    let mut supports_48khz = false;
    let mut supports_f32 = false;
    let mut max_channels = 0u16;

    for range in ranges {
        let min_r = range.min_sample_rate();
        let max_r = range.max_sample_rate();

        if min_r <= TARGET_SAMPLE_RATE && TARGET_SAMPLE_RATE <= max_r {
            supports_48khz = true;
        }
        if range.sample_format() == SampleFormat::F32 {
            supports_f32 = true;
        }
        max_channels = max_channels.max(range.channels());

        for &candidate in CANDIDATE_SAMPLE_RATES {
            if min_r <= candidate && candidate <= max_r {
                rates_set.insert(candidate);
            }
        }
    }

    let mut rates: Vec<u32> = rates_set.into_iter().collect();
    if let Some(pos) = rates.iter().position(|&r| r == TARGET_SAMPLE_RATE) {
        rates.remove(pos);
        rates.insert(0, TARGET_SAMPLE_RATE);
    }

    (rates, supports_48khz, supports_f32, max_channels)
}

fn is_pipewire_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower == "pipewire"
        || lower.starts_with("pipewire:")
        || lower == "default"
        || lower == "pulse"
        || lower.contains("pipewire")
}

fn should_skip_alsa_alias(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    ALSA_NOISE_PREFIXES
        .iter()
        .any(|prefix| lower == *prefix || lower.starts_with(&format!("{prefix}:")))
}

fn sort_devices(devices: &mut [AudioDeviceInfo], is_pw_host: bool) {
    devices.sort_by(|a, b| {
        if is_pw_host {
            // Put concrete physical PipeWire sources ahead of `input_default` so a desktop `.monitor`
            // default source never hijacks voice capture silently.
            let a_concrete = !a.id.ends_with(":input_default") && !a.id.ends_with(":output_default");
            let b_concrete = !b.id.ends_with(":input_default") && !b.id.ends_with(":output_default");
            b_concrete
                .cmp(&a_concrete)
                .then_with(|| b.is_default.cmp(&a.is_default))
                .then_with(|| b.supports_48khz.cmp(&a.supports_48khz))
                .then_with(|| a.name.cmp(&b.name))
        } else {
            b.is_default
                .cmp(&a.is_default)
                .then_with(|| b.is_pipewire.cmp(&a.is_pipewire))
                .then_with(|| b.supports_48khz.cmp(&a.supports_48khz))
                .then_with(|| b.supports_f32.cmp(&a.supports_f32))
                .then_with(|| a.name.cmp(&b.name))
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enumerates_audio_devices_without_panicking() {
        let snapshot = list_audio_devices().expect("cpal host enumeration should succeed");
        println!(
            "DEVICES_HOST={} inputs={} outputs={}",
            snapshot.host_name,
            snapshot.inputs.len(),
            snapshot.outputs.len()
        );
        for d in &snapshot.inputs {
            println!(
                "  IN: id={} name={} default={} pipewire={} 48k={} f32={} pref={} ch={}",
                d.id,
                d.name,
                d.is_default,
                d.is_pipewire,
                d.supports_48khz,
                d.supports_f32,
                d.preferred_sample_rate,
                d.max_channels
            );
        }
        assert!(!snapshot.host_name.is_empty());
        assert!(!snapshot.inputs.is_empty(), "expected at least one input source");
        if snapshot.host_name == "PipeWire" {
            assert!(
                !snapshot.inputs[0].id.ends_with(":input_default") || snapshot.inputs.len() == 1,
                "concrete physical mic should come before input_default"
            );
        }
    }
}
