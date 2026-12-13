use crate::commands::DspPresetDto;
use serde_json::Value;
use std::fs;
use std::path::PathBuf;

pub fn config_root_dir() -> PathBuf {
    if let Some(xdg) = std::env::var_os("XDG_CONFIG_HOME") {
        if !xdg.is_empty() {
            return PathBuf::from(xdg).join("voicestudio");
        }
    }
    if let Some(home) = std::env::var_os("HOME") {
        if !home.is_empty() {
            return PathBuf::from(home).join(".config").join("voicestudio");
        }
    }
    std::env::temp_dir().join("voicestudio_config")
}

fn presets_dir() -> Result<PathBuf, String> {
    let dir = config_root_dir().join("presets");
    fs::create_dir_all(&dir).map_err(|e| {
        format!(
            "No se pudo crear directorio de presets '{}': {e}",
            dir.display()
        )
    })?;
    Ok(dir)
}

fn sanitize_preset_id(raw: &str) -> Result<String, String> {
    let cleaned: String = raw
        .trim()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c.to_ascii_lowercase()
            } else {
                '_'
            }
        })
        .collect();
    let trimmed = cleaned.trim_matches('_');
    if trimmed.is_empty() {
        return Err("El ID de preset personalizado no es válido.".to_string());
    }
    Ok(trimmed.to_string())
}

pub fn list_custom_presets() -> Result<Vec<DspPresetDto>, String> {
    let dir = presets_dir()?;
    let mut presets = Vec::new();
    let Ok(entries) = fs::read_dir(&dir) else {
        return Ok(presets);
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if p.extension().and_then(|s| s.to_str()) != Some("json") {
            continue;
        }
        if let Ok(raw) = fs::read_to_string(&p) {
            if let Ok(parsed) = serde_json::from_str::<DspPresetDto>(&raw) {
                presets.push(parsed);
            }
        }
    }
    presets.sort_by(|a, b| a.name.to_lowercase().cmp(&b.name.to_lowercase()));
    Ok(presets)
}

pub fn save_custom_preset(mut preset: DspPresetDto) -> Result<Vec<DspPresetDto>, String> {
    let safe_id = sanitize_preset_id(&preset.id)?;
    preset.id = if safe_id.starts_with("custom_") {
        safe_id
    } else {
        format!("custom_{safe_id}")
    };
    if preset.name.trim().is_empty() {
        preset.name = preset.id.clone();
    }
    if preset.badge.trim().is_empty() {
        preset.badge = "Personalizado".to_string();
    }
    let dir = presets_dir()?;
    let file_path = dir.join(format!("{}.json", preset.id));
    let payload = serde_json::to_string_pretty(&preset)
        .map_err(|e| format!("Error serializando preset: {e}"))?;
    fs::write(&file_path, payload).map_err(|e| {
        format!(
            "No se pudo guardar preset '{}': {e}",
            file_path.display()
        )
    })?;
    list_custom_presets()
}

pub fn delete_custom_preset(preset_id: &str) -> Result<Vec<DspPresetDto>, String> {
    let safe_id = sanitize_preset_id(preset_id)?;
    let dir = presets_dir()?;
    let file_path = dir.join(format!("{safe_id}.json"));
    if file_path.is_file() {
        fs::remove_file(&file_path)
            .map_err(|e| format!("No se pudo eliminar preset '{}': {e}", file_path.display()))?;
    }
    list_custom_presets()
}

pub fn save_project_file(path: &str, project: Value) -> Result<(), String> {
    let p = PathBuf::from(path);
    if let Some(parent) = p.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("No se pudo crear carpeta destino: {e}"))?;
        }
    }
    let text = serde_json::to_string_pretty(&project)
        .map_err(|e| format!("Error serializando proyecto .vstudio.json: {e}"))?;
    fs::write(&p, text)
        .map_err(|e| format!("Error escribiendo archivo de proyecto '{}': {e}", p.display()))
}

pub fn load_project_file(path: &str) -> Result<Value, String> {
    let text = fs::read_to_string(path)
        .map_err(|e| format!("No se pudo abrir archivo de proyecto '{path}': {e}"))?;
    serde_json::from_str::<Value>(&text)
        .map_err(|e| format!("Archivo de proyecto '{path}' inválido: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::commands::DspParamsDto;

    #[test]
    fn saves_lists_and_deletes_custom_preset_safely() {
        let unique = format!(
            "test_voice_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_millis()
        );
        let preset = DspPresetDto {
            id: unique.clone(),
            name: "Mi Voz Broadcast".to_string(),
            subtitle: "Ajuste cálido de prueba".to_string(),
            badge: "Usuario".to_string(),
            params: DspParamsDto::default(),
        };
        let list = save_custom_preset(preset).expect("save custom preset");
        let saved_id = format!("custom_{unique}");
        assert!(list.iter().any(|p| p.id == saved_id));

        let after_del = delete_custom_preset(&saved_id).expect("delete custom preset");
        assert!(!after_del.iter().any(|p| p.id == saved_id));
    }
}
