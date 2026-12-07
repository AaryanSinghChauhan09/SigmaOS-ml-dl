//! SigmaOS-ml-dl — linear regression CLI.
//!
//! Commands:
//!   train <file.csv> [--target COL] [--lr F] [--epochs N] [--l2 F]
//!        CSV with header; numeric features; target = last column
//!        unless --target names a column. Prints weights + metrics.
//!   predict <file.csv> [same opts]   train then predict each row,
//!                                    print predictions
//!   metrics <y_true...> <y_pred...>  mae/rmse/r2 from two lists

use sigmaos_ml_dl::{mae, r2_score, rmse, LinearRegression};
use std::process::ExitCode;

fn read_csv(path: &str) -> Result<(Vec<String>, Vec<Vec<f64>>), String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let mut lines = text.lines().filter(|l| !l.trim().is_empty());
    let header: Vec<String> = lines
        .next()
        .ok_or("empty file")?
        .split(',')
        .map(|c| c.trim().trim_matches('"').to_string())
        .collect();
    let mut rows = Vec::new();
    for (i, l) in lines.enumerate() {
        let cells: Vec<&str> = l.split(',').collect();
        if cells.len() != header.len() {
            return Err(format!(
                "row {}: {} cells, expected {}",
                i + 2,
                cells.len(),
                header.len()
            ));
        }
        let mut r = Vec::with_capacity(cells.len());
        for c in cells {
            r.push(
                c.trim()
                    .trim_matches('"')
                    .parse::<f64>()
                    .map_err(|_| format!("row {}: non-numeric cell {c:?}", i + 2))?,
            );
        }
        rows.push(r);
    }
    Ok((header, rows))
}

fn split_xy(
    header: &[String],
    rows: &[Vec<f64>],
    target: Option<&str>,
) -> Result<(Vec<Vec<f64>>, Vec<f64>), String> {
    let tidx = match target {
        Some(t) => header
            .iter()
            .position(|h| h == t)
            .ok_or("unknown --target column")?,
        None => rows[0].len() - 1,
    };
    let mut x = Vec::new();
    let mut y = Vec::new();
    for r in rows {
        let mut row = r.clone();
        let t = row.remove(tidx);
        x.push(row);
        y.push(t);
    }
    Ok((x, y))
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 2 {
        eprintln!("usage: ml-dl train|predict <file.csv> [--target COL] [--lr F] [--epochs N] [--l2 F] | metrics <yt...> <yp...>");
        return ExitCode::from(2);
    }
    let cmd = args[0].as_str();
    let fail = |e: String| {
        eprintln!("error: {e}");
        ExitCode::FAILURE
    };
    match cmd {
        "metrics" => {
            let nums: Vec<f64> = args[1..].iter().filter_map(|s| s.parse().ok()).collect();
            if !nums.len().is_multiple_of(2) || nums.len() < 4 {
                eprintln!("usage: metrics <y_true...> <y_pred...> (equal counts, >=2 pairs)");
                return ExitCode::from(2);
            }
            let half = nums.len() / 2;
            let (yt, yp) = (nums[..half].to_vec(), nums[half..].to_vec());
            match (mae(&yt, &yp), rmse(&yt, &yp), r2_score(&yt, &yp)) {
                (Ok(a), Ok(r), Ok(r2)) => {
                    println!("mae={a:.4} rmse={r:.4} r2={r2:.4}");
                    ExitCode::SUCCESS
                }
                _ => fail("metric computation failed".into()),
            }
        }
        "train" | "predict" => {
            let file = args[1].as_str();
            let mut target: Option<&str> = None;
            let mut lr = 0.01f64;
            let mut epochs = 5000usize;
            let mut l2 = 0.0f64;
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--target" => {
                        target = args.get(i + 1).map(String::as_str);
                        i += 1;
                    }
                    "--lr" => {
                        if let Some(v) = args.get(i + 1).and_then(|s| s.parse().ok()) {
                            lr = v;
                        }
                        i += 1;
                    }
                    "--epochs" => {
                        if let Some(v) = args.get(i + 1).and_then(|s| s.parse().ok()) {
                            epochs = v;
                        }
                        i += 1;
                    }
                    "--l2" => {
                        if let Some(v) = args.get(i + 1).and_then(|s| s.parse().ok()) {
                            l2 = v;
                        }
                        i += 1;
                    }
                    _ => {}
                }
                i += 1;
            }
            let (header, rows) = match read_csv(file) {
                Ok(v) => v,
                Err(e) => return fail(e),
            };
            let (x, y) = match split_xy(&header, &rows, target) {
                Ok(v) => v,
                Err(e) => return fail(e),
            };
            let model = match LinearRegression::train(&x, &y, lr, epochs, l2) {
                Ok(m) => m,
                Err(e) => return fail(e.to_string()),
            };
            let preds: Vec<f64> = x.iter().map(|r| model.predict(r)).collect();
            match (mae(&y, &preds), rmse(&y, &preds), r2_score(&y, &preds)) {
                (Ok(a), Ok(r), Ok(r2)) => {
                    println!("weights={:?}", model.weights);
                    println!("mae={a:.4} rmse={r:.4} r2={r2:.4}");
                }
                _ => return fail("metric computation failed".into()),
            }
            if cmd == "predict" {
                for ((row, p), a) in x.iter().zip(&preds).zip(&y) {
                    println!(
                        "{} -> {:.4} (actual {:.4})",
                        row.iter()
                            .map(|v| format!("{v}"))
                            .collect::<Vec<_>>()
                            .join(","),
                        p,
                        a
                    );
                }
            }
            ExitCode::SUCCESS
        }
        _ => {
            eprintln!("unknown command: {cmd}");
            ExitCode::from(2)
        }
    }
}
