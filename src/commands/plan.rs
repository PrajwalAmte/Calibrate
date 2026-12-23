use anyhow::{Context, Result};

use crate::cli::{PlanArgs, PlanOutputFormat};
use crate::gpu_specs::SpecDb;
use crate::output;
use crate::plan::providers;
use crate::plan::vram::estimator as vram;
use crate::plan::{build_report, PlanParams, TrainingSetup};

pub async fn run(args: PlanArgs) -> Result<()> {
    let settings = crate::config::get();
    let seq_len = args
        .seq_len
        .or(settings.file.plan.seq_len)
        .unwrap_or(2048)
        .max(1);
    let setup = TrainingSetup {
        method: args.method,
        optimizer_lib: args.optimizer,
        quantization: args.quantization,
        micro_batch: args.batch_size,
        seq_len,
    };
    vram::validate(&setup)?;

    eprintln!("Resolving model '{}'...", args.model);
    let spec = crate::plan::model::resolver::resolve(&args.model, args.params_b)
        .await
        .with_context(|| format!("could not resolve model '{}'", args.model))?;

    let (listings, skipped, price_source) = match &args.prices_file {
        Some(p) => (providers::load_prices_file(p)?, vec![], "file".to_string()),
        None => {
            eprintln!("Fetching GPU pricing...");
            let filter = args
                .providers
                .clone()
                .or_else(|| settings.file.plan.providers.clone());
            let prices = providers::fetch_all(filter.as_deref(), args.refresh_prices).await?;
            if prices.listings.is_empty() {
                eprintln!(
                    "Warning: no provider returned prices. Check network/proxy settings or use \
                     --prices-file."
                );
            }
            (prices.listings, prices.skipped, prices.source)
        }
    };

    let specs = if settings.offline {
        SpecDb::builtin()
    } else {
        tokio::task::spawn_blocking(crate::gpu_specs::load).await?
    };
    let report = build_report(
        &spec,
        &setup,
        &PlanParams {
            dataset_rows: args.dataset_rows,
            epochs: args.epochs,
            utilization: args.mfu,
            budget: args.budget,
            availability: args.availability,
            generated_at: jiff::Timestamp::now().to_string(),
        },
        listings,
        skipped,
        price_source,
        &specs,
    );

    match args.output {
        PlanOutputFormat::Terminal => output::plan_terminal::render(&report, args.budget),
        PlanOutputFormat::Json => output::plan_json::render(&report)?,
    }
    Ok(())
}
