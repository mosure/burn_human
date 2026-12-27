use anyhow::{Context, Result, bail};
use burn_human::{AnnyBody, AnnyInput};

fn print_usage(labels: Option<&[String]>) {
    eprintln!(
        "Usage: export_usdc [--model <path>] [--meta <path>] [--output <path>] [--list] [key=value ...]\n\
         \n\
         Options:\n\
           --model <path>   Path to .safetensors weights (default: assets/model/fullbody_default.safetensors)\n\
           --meta <path>    Path to .meta.json metadata (default: <model>.meta.json)\n\
           --output <path>  Output .usdc path (default: human.usdc)\n\
           --list           Print available phenotype labels from metadata and exit\n\
           key=value        Set phenotype parameter in [0.0, 1.0] (default: 0.5)"
    );
    if let Some(labels) = labels {
        eprintln!("\nAvailable phenotypes: {}", labels.join(", "));
    }
}

fn main() -> Result<()> {
    let mut model_path = String::from("assets/model/fullbody_default.safetensors");
    let mut meta_path: Option<String> = None;
    let mut output_path = String::from("human.usdc");
    let mut list_only = false;
    let mut overrides: Vec<(String, f64)> = Vec::new();

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                print_usage(None);
                return Ok(());
            }
            "--list" => list_only = true,
            "--model" => {
                model_path = args.next().context("--model requires a path")?;
            }
            "--meta" => {
                meta_path = Some(args.next().context("--meta requires a path")?);
            }
            "--output" | "-o" => {
                output_path = args.next().context("--output requires a path")?;
            }
            _ => {
                if let Some((key, val_str)) = arg.split_once('=') {
                    let val: f64 = val_str
                        .parse()
                        .with_context(|| format!("invalid float for '{key}': '{val_str}'"))?;
                    overrides.push((key.to_string(), val.clamp(0.0, 1.0)));
                } else if !arg.starts_with('-') && output_path == "human.usdc" {
                    output_path = arg;
                } else {
                    print_usage(None);
                    bail!("unrecognized argument: '{arg}'");
                }
            }
        }
    }

    let resolved_meta = meta_path.unwrap_or_else(|| {
        std::path::Path::new(&model_path)
            .with_extension("meta.json")
            .to_string_lossy()
            .into_owned()
    });

    let model = AnnyBody::from_reference_paths(&model_path, &resolved_meta)?;
    let labels = &model.metadata().metadata.phenotype_labels;

    if list_only {
        for (i, label) in labels.iter().enumerate() {
            println!("{i}: {label}");
        }
        return Ok(());
    }

    let mut phenotypes = vec![0.5; labels.len()];
    for (key, val) in overrides {
        let Some(idx) = labels.iter().position(|l| l == &key) else {
            bail!(
                "unknown phenotype '{key}' (available: {})",
                labels.join(", ")
            );
        };
        phenotypes[idx] = val;
    }

    let out = model.forward(AnnyInput {
        phenotype_inputs: Some(&phenotypes),
        ..Default::default()
    })?;

    model.export_usdc(&out, &output_path)?;
    println!("Exported {output_path}");
    Ok(())
}

