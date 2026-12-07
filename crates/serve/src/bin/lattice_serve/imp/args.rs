/// The position of `flag` in `args`. A flag given more than once is refused, so no
/// occurrence is dropped without a message.
fn flag_index(args: &[String], flag: &str) -> Result<Option<usize>, String> {
    let mut positions = args
        .iter()
        .enumerate()
        .filter(|(_, arg)| *arg == flag)
        .map(|(index, _)| index);
    let first = positions.next();
    if positions.next().is_some() {
        return Err(format!("{flag}: given more than once"));
    }
    Ok(first)
}

pub(super) fn parse_arg(args: &[String], flag: &str) -> Result<Option<String>, String> {
    Ok(flag_index(args, flag)?
        .and_then(|i| args.get(i + 1))
        .cloned())
}

/// Presence-only boolean flag (no value): `--preload-vision`, not
/// `--preload-vision true`.
pub(super) fn parse_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

fn parse_optional_value<'a>(args: &'a [String], flag: &str) -> Result<Option<&'a str>, String> {
    let Some(index) = flag_index(args, flag)? else {
        return Ok(None);
    };
    args.get(index + 1)
        .map(|value| Some(value.as_str()))
        .ok_or_else(|| format!("{flag}: expected a value"))
}

fn parse_usize_arg(args: &[String], flag: &str) -> Result<Option<usize>, String> {
    parse_optional_value(args, flag)?
        .map(|raw| {
            raw.parse::<usize>()
                .map_err(|_| format!("{flag}: invalid value {raw:?}"))
        })
        .transpose()
}

fn parse_f32_arg(args: &[String], flag: &str) -> Result<Option<f32>, String> {
    parse_optional_value(args, flag)?
        .map(|raw| {
            let value = raw
                .parse::<f32>()
                .map_err(|_| format!("{flag}: invalid value {raw:?}"))?;
            if matches!(flag, "--temperature" | "--top-p") && !value.is_finite() {
                return Err(format!("{flag}: invalid value {raw:?}"));
            }
            Ok(value)
        })
        .transpose()
}

pub(super) fn parse_generation_defaults(
    args: &[String],
) -> Result<lattice_serve::serve::contract::GenerationDefaults, String> {
    use lattice_serve::serve::contract::GenerationDefaults;
    let standard = GenerationDefaults::standard(512);
    Ok(GenerationDefaults {
        max_tokens: parse_usize_arg(args, "--max-tokens")?.unwrap_or(standard.max_tokens),
        temperature: parse_f32_arg(args, "--temperature")?.unwrap_or(standard.temperature),
        top_k: parse_usize_arg(args, "--top-k")?.unwrap_or(standard.top_k),
        top_p: parse_f32_arg(args, "--top-p")?.unwrap_or(standard.top_p),
        repetition_penalty: parse_f32_arg(args, "--repetition-penalty")?
            .unwrap_or(standard.repetition_penalty),
        reasoning_budget: parse_usize_arg(args, "--reasoning-budget")?.filter(|&n| n > 0),
    })
}

pub(super) fn parse_max_context_args(args: &[String]) -> Result<Option<usize>, String> {
    lattice_serve::serving_provider::parse_max_context(parse_optional_value(args, "--max-context")?)
}

pub(super) fn parse_port(args: &[String], env: Option<&std::ffi::OsStr>) -> Result<u16, String> {
    if let Some(index) = flag_index(args, "--port")? {
        let raw = args
            .get(index + 1)
            .ok_or_else(|| "--port: expected a port number".to_owned())?;
        return raw
            .parse::<u16>()
            .map_err(|_| format!("--port: invalid port value {raw:?}"));
    }
    match env {
        None => Ok(11435),
        Some(value) if value.is_empty() => Ok(11435),
        Some(value) => value
            .to_str()
            .and_then(|raw| raw.parse::<u16>().ok())
            .ok_or_else(|| format!("LATTICE_SERVE_PORT: invalid port value {value:?}")),
    }
}

/// Parses `--max-pending`, rejecting a malformed or negative value
/// outright instead of silently substituting the default (issue #939):
/// the prior `.and_then(|s| s.parse().ok()).unwrap_or(DEFAULT)` chain
/// could not distinguish "flag omitted" from "flag given garbage" --
/// `--max-pending -1` silently became `32`. Range validation (zero, or
/// above `Semaphore::MAX_PERMITS`) is deliberately NOT duplicated here:
/// it happens once, downstream, in `MetalWorker::spawn`
/// (`StartupError::InvalidMaxPending`), shared with `lattice.rs`.
pub(super) fn parse_max_pending(args: &[String]) -> Result<usize, String> {
    match parse_optional_value(args, "--max-pending")? {
        Some(raw) => raw.parse::<usize>().map_err(|_| {
            format!("--max-pending: invalid value {raw:?} (expected a positive integer)")
        }),
        None => Ok(lattice_serve::serve::metal_worker::DEFAULT_MAX_PENDING_JOBS),
    }
}

pub(super) fn parse_residency_limits(
    args: &[String],
) -> Result<lattice_serve::serve::lora::ResidencyLimits, String> {
    use lattice_serve::serve::lora::{ResidencyLimits, parse_resident_limit};
    let parse = |flag: &str, default: usize| {
        let Some(index) = flag_index(args, flag)? else {
            return Ok(default);
        };
        let raw = args
            .get(index + 1)
            .ok_or_else(|| format!("{flag}: expected a positive integer"))?;
        parse_resident_limit(raw).map_err(|err| format!("{flag}: {err}"))
    };
    let defaults = ResidencyLimits::default();
    Ok(ResidencyLimits {
        max_adapters: parse("--max-resident-adapters", defaults.max_adapters)?,
        max_bytes: parse("--max-resident-adapter-bytes", defaults.max_bytes)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(parts: &[&str]) -> Vec<String> {
        parts.iter().map(|part| (*part).to_owned()).collect()
    }

    #[test]
    fn trailing_max_pending_requires_value() {
        let error = parse_max_pending(&args(&["lattice_serve", "--max-pending"]))
            .expect_err("present flag must require a value");
        assert!(error.contains("--max-pending"), "{error}");
    }

    #[test]
    fn trailing_max_context_requires_value() {
        let argv = args(&["lattice_serve", "--max-context"]);
        let error = parse_max_context_args(&argv).expect_err("present flag must require a value");
        assert!(error.contains("--max-context"), "{error}");
    }

    #[test]
    fn every_value_flag_refuses_a_second_occurrence() {
        let doubled = |flag: &str| args(&["lattice_serve", flag, "1", flag, "2"]);
        let refused = |flag: &str, error: String| {
            assert_eq!(error, format!("{flag}: given more than once"));
        };
        for flag in [
            "--model",
            "--tokenizer-dir",
            "--host",
            "--embedding-model",
            "--embedding-pooling",
        ] {
            refused(flag, parse_arg(&doubled(flag), flag).unwrap_err());
        }
        for flag in [
            "--max-tokens",
            "--temperature",
            "--top-k",
            "--top-p",
            "--repetition-penalty",
            "--reasoning-budget",
        ] {
            refused(flag, parse_generation_defaults(&doubled(flag)).unwrap_err());
        }
        refused(
            "--max-context",
            parse_max_context_args(&doubled("--max-context")).unwrap_err(),
        );
        refused(
            "--max-pending",
            parse_max_pending(&doubled("--max-pending")).unwrap_err(),
        );
        refused("--port", parse_port(&doubled("--port"), None).unwrap_err());
        for flag in ["--max-resident-adapters", "--max-resident-adapter-bytes"] {
            refused(flag, parse_residency_limits(&doubled(flag)).unwrap_err());
        }
    }

    #[test]
    fn a_repeated_flag_without_its_second_value_is_refused() {
        let argv = args(&["lattice_serve", "--max-tokens", "5", "--max-tokens"]);
        assert_eq!(
            parse_generation_defaults(&argv).unwrap_err(),
            "--max-tokens: given more than once"
        );
    }

    #[test]
    fn a_single_value_flag_still_reads_its_value() {
        let argv = args(&["lattice_serve", "--host", "0.0.0.0", "--max-tokens", "9"]);
        assert_eq!(
            parse_arg(&argv, "--host").unwrap().as_deref(),
            Some("0.0.0.0")
        );
        assert_eq!(parse_arg(&argv, "--model").unwrap(), None);
        assert_eq!(parse_generation_defaults(&argv).unwrap().max_tokens, 9);
    }

    #[test]
    fn omitted_and_valid_limits_keep_existing_behavior() {
        let empty = args(&["lattice_serve"]);
        assert_eq!(
            parse_max_pending(&empty).unwrap(),
            lattice_serve::serve::metal_worker::DEFAULT_MAX_PENDING_JOBS
        );
        assert_eq!(parse_max_context_args(&empty).unwrap(), None);
        let valid = args(&[
            "lattice_serve",
            "--max-pending",
            "4",
            "--max-context",
            "128",
        ]);
        assert_eq!(parse_max_pending(&valid).unwrap(), 4);
        assert_eq!(parse_max_context_args(&valid).unwrap(), Some(128));
    }
}

#[cfg(test)]
mod port_tests {
    use super::parse_port;

    fn args(parts: &[&str]) -> Vec<String> {
        parts.iter().map(|part| (*part).to_owned()).collect()
    }

    fn port(args: &[String], env: Option<&str>) -> Result<u16, String> {
        parse_port(args, env.map(std::ffi::OsStr::new))
    }

    #[test]
    fn standalone_port_rejects_invalid_explicit_value() {
        for raw in ["nope", "-1", "65536"] {
            let argv = args(&["lattice_serve", "--port", raw]);
            let error = port(&argv, Some("10001")).expect_err("invalid port must fail");
            assert!(error.contains("--port"), "{error}");
        }
    }

    #[test]
    fn standalone_port_rejects_missing_explicit_value() {
        let argv = args(&["lattice_serve", "--port"]);
        let error = port(&argv, Some("10001")).expect_err("missing port must fail");
        assert!(error.contains("--port"), "{error}");
    }

    #[test]
    fn standalone_port_rejects_invalid_environment() {
        let argv = args(&["lattice_serve"]);
        for raw in ["nope", "-1", "65536"] {
            let error = port(&argv, Some(raw)).expect_err("invalid environment must fail");
            assert!(
                error.contains("LATTICE_SERVE_PORT") && error.contains(raw),
                "{error}"
            );
        }
    }

    #[test]
    fn standalone_port_empty_environment_defaults_and_cli_wins() {
        let absent = args(&["lattice_serve"]);
        assert_eq!(port(&absent, Some("")).unwrap(), 11435);
        let cli = args(&["lattice_serve", "--port", "12345"]);
        assert_eq!(port(&cli, Some("invalid")).unwrap(), 12345);
    }

    #[test]
    fn standalone_port_keeps_cli_env_default_precedence() {
        let cli = args(&["lattice_serve", "--port", "12345"]);
        assert_eq!(port(&cli, Some("10001")).unwrap(), 12345);
        let ephemeral = args(&["lattice_serve", "--port", "0"]);
        assert_eq!(port(&ephemeral, Some("10001")).unwrap(), 0);
        let absent = args(&["lattice_serve"]);
        assert_eq!(port(&absent, Some("10001")).unwrap(), 10001);
        assert_eq!(port(&absent, None).unwrap(), 11435);
    }
    #[cfg(unix)]
    #[test]
    fn standalone_port_rejects_nonunicode_environment_unless_cli_wins() {
        use std::os::unix::ffi::OsStrExt;
        let invalid = std::ffi::OsStr::from_bytes(&[0xff]);
        let absent = args(&["lattice_serve"]);
        let error = parse_port(&absent, Some(invalid)).expect_err("non-UTF-8 env must fail");
        assert!(error.contains("LATTICE_SERVE_PORT"), "{error}");
        let cli = args(&["lattice_serve", "--port", "12345"]);
        assert_eq!(parse_port(&cli, Some(invalid)).unwrap(), 12345);
    }
}

#[cfg(test)]
mod generation_default_tests {
    use super::parse_generation_defaults;

    fn args(parts: &[&str]) -> Vec<String> {
        parts.iter().map(|part| (*part).to_owned()).collect()
    }

    const GENERATION_FLAGS: [&str; 6] = [
        "--max-tokens",
        "--temperature",
        "--top-k",
        "--top-p",
        "--repetition-penalty",
        "--reasoning-budget",
    ];

    #[test]
    fn generation_defaults_reject_malformed_values() {
        for flag in GENERATION_FLAGS {
            let argv = args(&["lattice_serve", flag, "invalid"]);
            let error = parse_generation_defaults(&argv).expect_err("invalid value must fail");
            assert!(
                error.contains(flag) && error.contains("invalid"),
                "{flag}: {error}"
            );
        }
    }

    #[test]
    fn generation_defaults_reject_missing_values() {
        for flag in GENERATION_FLAGS {
            let argv = args(&["lattice_serve", flag]);
            let error = parse_generation_defaults(&argv).expect_err("missing value must fail");
            assert!(error.contains(flag), "{flag}: {error}");
        }
    }

    #[test]
    fn generation_defaults_reject_nonfinite_temperature_and_top_p() {
        for flag in ["--temperature", "--top-p"] {
            for value in ["NaN", "inf", "-inf"] {
                let argv = args(&["lattice_serve", flag, value]);
                let error =
                    parse_generation_defaults(&argv).expect_err("nonfinite value must fail");
                assert!(error.contains(flag) && error.contains(value), "{error}");
            }
        }
    }

    #[test]
    fn generation_defaults_preserve_omitted_and_parsed_values() {
        let default = parse_generation_defaults(&args(&["lattice_serve"])).unwrap();
        assert_eq!(
            (default.max_tokens, default.top_k, default.reasoning_budget),
            (512, 50, None)
        );
        assert_eq!(
            (
                default.temperature,
                default.top_p,
                default.repetition_penalty
            ),
            (0.7, 0.9, 1.1)
        );
        let explicit = parse_generation_defaults(&args(&[
            "lattice_serve",
            "--max-tokens",
            "0",
            "--temperature",
            "-1",
            "--top-k",
            "0",
            "--top-p",
            "2",
            "--repetition-penalty",
            "-1",
            "--reasoning-budget",
            "0",
        ]))
        .unwrap();
        assert_eq!(
            (
                explicit.max_tokens,
                explicit.top_k,
                explicit.reasoning_budget
            ),
            (0, 0, None)
        );
        assert_eq!(
            (
                explicit.temperature,
                explicit.top_p,
                explicit.repetition_penalty
            ),
            (-1.0, 2.0, -1.0)
        );
    }
}
