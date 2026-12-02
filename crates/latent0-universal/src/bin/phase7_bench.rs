//! Phase 7 End-to-End Real Laya System One Decision Model Benchmark & Calibration Verification.
//!
//! Runs the real open-weight `convaiinnovations/laya` (Apache-2.0) checkpoint across a 24-question
//! multi-domain benchmark (`noul`, `choice` 2/3/5-way, `score` ordinal rubrics, structured JSON state,
//! multi-question shared-state batching, AND Protected 2PC MPC decision head) and writes raw metrics to
//! `results/phase7_runs/phase7_laya_decisions.json` + signed `L0ART003` artifact!

use anyhow::Result;
use ed25519_dalek::SigningKey;
use latent0_universal::ir::SecurityMode;
use latent0_universal::laya::{
    CompiledLayaEngine, DEFAULT_LAYA_MODEL, SystemOneAnswer, SystemOneQuestion, SystemOneRequest,
};
use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

struct EvalCase {
    id: &'static str,
    state: serde_json::Value,
    question: SystemOneQuestion,
    expected_idx: usize,
    expected_label: &'static str,
}

fn build_eval_suite() -> Vec<EvalCase> {
    let tone_crit = || {
        BTreeMap::from([
            ("angry".into(), Some(serde_json::json!("An upset, frustrated, or hostile message"))),
            ("calm".into(), Some(serde_json::json!("A neutral, polite, or matter-of-fact message"))),
            ("excited".into(), Some(serde_json::json!("An enthusiastic, happy, or eager message"))),
        ])
    };
    let dept_crit = || {
        BTreeMap::from([
            ("billing".into(), Some(serde_json::json!("Invoices, charges, refunds, or payment issues"))),
            ("security".into(), Some(serde_json::json!("Account takeover, unauthorized login, or vulnerability"))),
            ("technical".into(), Some(serde_json::json!("Software bugs, API errors, crashes, or latency"))),
            ("sales".into(), Some(serde_json::json!("Pricing inquiries, enterprise contracts, or demos"))),
            ("shipping".into(), Some(serde_json::json!("Package delivery, tracking numbers, or lost parcels"))),
        ])
    };
    let urg_crit = || {
        vec![
            serde_json::json!("Can wait (low priority)"),
            serde_json::json!("Needs attention this week"),
            serde_json::json!("Needs attention today (urgent)"),
        ]
    };

    vec![
        // 8 Noul (yes/no calibrated probability) cases
        EvalCase {
            id: "noul_billing_pos",
            state: serde_json::json!("I was charged twice for my subscription this month. Please refund the extra charge."),
            question: SystemOneQuestion::Noul {
                instructions: Some(serde_json::json!("Is this message about billing?")),
                criteria: None,
            },
            expected_idx: 1,
            expected_label: "true",
        },
        EvalCase {
            id: "noul_billing_neg",
            state: serde_json::json!("The API keeps returning HTTP 502 Bad Gateway when I upload a PNG file."),
            question: SystemOneQuestion::Noul {
                instructions: Some(serde_json::json!("Is this message about billing?")),
                criteria: None,
            },
            expected_idx: 0,
            expected_label: "false",
        },
        EvalCase {
            id: "noul_spam_pos",
            state: serde_json::json!("CONGRATULATIONS! Click here now to claim your FREE $10,000 crypto prize before midnight!!!"),
            question: SystemOneQuestion::Noul {
                instructions: Some(serde_json::json!("Is this message spam or unsolicited advertising?")),
                criteria: None,
            },
            expected_idx: 1,
            expected_label: "true",
        },
        EvalCase {
            id: "noul_spam_neg",
            state: serde_json::json!("Hi Sarah, attached are the Q3 infrastructure budget slides for tomorrow's review meeting."),
            question: SystemOneQuestion::Noul {
                instructions: Some(serde_json::json!("Is this message spam or unsolicited advertising?")),
                criteria: None,
            },
            expected_idx: 0,
            expected_label: "false",
        },
        EvalCase {
            id: "noul_security_pos",
            state: serde_json::json!({"event": "login_alert", "detail": "Someone logged into my account from an unknown country and changed my password!"}),
            question: SystemOneQuestion::Noul {
                instructions: Some(serde_json::json!("Does this indicate a security incident or account compromise?")),
                criteria: None,
            },
            expected_idx: 1,
            expected_label: "true",
        },
        EvalCase {
            id: "noul_security_neg",
            state: serde_json::json!({"event": "feature_request", "detail": "Could you add dark mode to the analytics dashboard?"}),
            question: SystemOneQuestion::Noul {
                instructions: Some(serde_json::json!("Does this indicate a security incident or account compromise?")),
                criteria: None,
            },
            expected_idx: 0,
            expected_label: "false",
        },
        EvalCase {
            id: "noul_code_pos",
            state: serde_json::json!("Write a Rust function that computes a Merkle tree root using SHA-256 and explain its complexity."),
            question: SystemOneQuestion::Noul {
                instructions: Some(serde_json::json!("Is the user asking to write or debug programming code?")),
                criteria: None,
            },
            expected_idx: 1,
            expected_label: "true",
        },
        EvalCase {
            id: "noul_code_neg",
            state: serde_json::json!("What is the capital city of France?"),
            question: SystemOneQuestion::Noul {
                instructions: Some(serde_json::json!("Is the user asking to write or debug programming code?")),
                criteria: None,
            },
            expected_idx: 0,
            expected_label: "false",
        },
        // 10 Choice (3-way & 5-way) cases
        EvalCase {
            id: "choice_tone_calm",
            state: serde_json::json!("Hello, could you please send me a copy of last month's invoice when you have a moment? Thank you."),
            question: SystemOneQuestion::Choice { instructions: Some(serde_json::json!("What is the tone of this message?")), criteria: tone_crit() },
            expected_idx: 1,
            expected_label: "calm",
        },
        EvalCase {
            id: "choice_tone_angry",
            state: serde_json::json!("This is completely unacceptable! Your service has been broken for three days and nobody is answering my tickets!"),
            question: SystemOneQuestion::Choice { instructions: Some(serde_json::json!("What is the tone of this message?")), criteria: tone_crit() },
            expected_idx: 0,
            expected_label: "angry",
        },
        EvalCase {
            id: "choice_tone_excited",
            state: serde_json::json!("OMG I just tried the new release and it is AMAZING!! Best update ever, thank you so much!"),
            question: SystemOneQuestion::Choice { instructions: Some(serde_json::json!("What is the tone of this message?")), criteria: tone_crit() },
            expected_idx: 2,
            expected_label: "excited",
        },
        EvalCase {
            id: "choice_dept_billing",
            state: serde_json::json!("My credit card was billed $299 instead of $29 on invoice #4821."),
            question: SystemOneQuestion::Choice { instructions: Some(serde_json::json!("Which department should handle this ticket?")), criteria: dept_crit() },
            expected_idx: 0,
            expected_label: "billing",
        },
        EvalCase {
            id: "choice_dept_security",
            state: serde_json::json!("We discovered an authentication bypass vulnerability in the OAuth callback endpoint."),
            question: SystemOneQuestion::Choice { instructions: Some(serde_json::json!("Which department should handle this ticket?")), criteria: dept_crit() },
            expected_idx: 1,
            expected_label: "security",
        },
        EvalCase {
            id: "choice_dept_technical",
            state: serde_json::json!("The Rust SDK panics with timeout error whenever streaming responses exceed 4096 tokens."),
            question: SystemOneQuestion::Choice { instructions: Some(serde_json::json!("Which department should handle this ticket?")), criteria: dept_crit() },
            expected_idx: 2,
            expected_label: "technical",
        },
        EvalCase {
            id: "choice_dept_sales",
            state: serde_json::json!("We have 500 engineers and would like volume pricing and an enterprise contract demo."),
            question: SystemOneQuestion::Choice { instructions: Some(serde_json::json!("Which department should handle this ticket?")), criteria: dept_crit() },
            expected_idx: 3,
            expected_label: "sales",
        },
        EvalCase {
            id: "choice_dept_shipping",
            state: serde_json::json!("FedEx tracking says my hardware box was delivered yesterday but it never arrived at our warehouse."),
            question: SystemOneQuestion::Choice { instructions: Some(serde_json::json!("Which department should handle this ticket?")), criteria: dept_crit() },
            expected_idx: 4,
            expected_label: "shipping",
        },
        EvalCase {
            id: "choice_route_fast",
            state: serde_json::json!("What is 2 + 2?"),
            question: SystemOneQuestion::Choice {
                instructions: Some(serde_json::json!("Which model tier is best suited for this user prompt?")),
                criteria: BTreeMap::from([
                    ("fast".into(), Some(serde_json::json!("Simple factual lookup, short greeting, or trivial arithmetic"))),
                    ("reasoning".into(), Some(serde_json::json!("Complex multi-step mathematics, proofs, architecture design, or hard coding"))),
                ]),
            },
            expected_idx: 0,
            expected_label: "fast",
        },
        EvalCase {
            id: "choice_route_reasoning",
            state: serde_json::json!("Prove that there are infinitely many primes congruent to 3 mod 4, then design a lock-free concurrent B-tree algorithm in Rust with formal linearization points."),
            question: SystemOneQuestion::Choice {
                instructions: Some(serde_json::json!("Which model tier is best suited for this user prompt?")),
                criteria: BTreeMap::from([
                    ("fast".into(), Some(serde_json::json!("Simple factual lookup, short greeting, or trivial arithmetic"))),
                    ("reasoning".into(), Some(serde_json::json!("Complex multi-step mathematics, proofs, architecture design, or hard coding"))),
                ]),
            },
            expected_idx: 1,
            expected_label: "reasoning",
        },
        // 6 Score (ordinal 0..2) cases
        EvalCase {
            id: "score_urg_low_1",
            state: serde_json::json!("Just wanted to suggest adding a nicer font option sometime in the future, no rush at all."),
            question: SystemOneQuestion::Score { instructions: Some(serde_json::json!("How urgent is this message?")), criteria: urg_crit() },
            expected_idx: 0,
            expected_label: "0",
        },
        EvalCase {
            id: "score_urg_low_2",
            state: serde_json::json!("Could we schedule a routine check-in sometime next month?"),
            question: SystemOneQuestion::Score { instructions: Some(serde_json::json!("How urgent is this message?")), criteria: urg_crit() },
            expected_idx: 0,
            expected_label: "0",
        },
        EvalCase {
            id: "score_urg_med_1",
            state: serde_json::json!("We need the updated API documentation before Friday's onboarding workshop."),
            question: SystemOneQuestion::Score { instructions: Some(serde_json::json!("How urgent is this message?")), criteria: urg_crit() },
            expected_idx: 1,
            expected_label: "1",
        },
        EvalCase {
            id: "score_urg_med_2",
            state: serde_json::json!("Please review our staging deployment pull request sometime this week."),
            question: SystemOneQuestion::Score { instructions: Some(serde_json::json!("How urgent is this message?")), criteria: urg_crit() },
            expected_idx: 1,
            expected_label: "1",
        },
        EvalCase {
            id: "score_urg_high_1",
            state: serde_json::json!("URGENT: Production database is completely down and all checkout payments are failing right now!"),
            question: SystemOneQuestion::Score { instructions: Some(serde_json::json!("How urgent is this message?")), criteria: urg_crit() },
            expected_idx: 2,
            expected_label: "2",
        },
        EvalCase {
            id: "score_urg_high_2",
            state: serde_json::json!("EMERGENCY: Unauthorized admin API key is actively exfiltrating customer records! Revoke immediately!"),
            question: SystemOneQuestion::Score { instructions: Some(serde_json::json!("How urgent is this message?")), criteria: urg_crit() },
            expected_idx: 2,
            expected_label: "2",
        },
    ]
}

fn compute_ece(confs: &[f64], corrects: &[f64], bins: usize) -> f64 {
    let n = confs.len();
    if n == 0 {
        return 0.0;
    }
    let mut ece = 0.0;
    for b in 0..bins {
        let lo = b as f64 / bins as f64;
        let hi = (b + 1) as f64 / bins as f64;
        let mut sum_c = 0.0;
        let mut sum_acc = 0.0;
        let mut cnt = 0usize;
        for i in 0..n {
            if (b == 0 && confs[i] >= lo && confs[i] <= hi) || (confs[i] > lo && confs[i] <= hi) {
                sum_c += confs[i];
                sum_acc += corrects[i];
                cnt += 1;
            }
        }
        if cnt > 0 {
            ece += (cnt as f64 / n as f64) * ((sum_c / cnt as f64) - (sum_acc / cnt as f64)).abs();
        }
    }
    ece
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn main() -> Result<()> {
    let out_dir = Path::new("results/phase7_runs");
    std::fs::create_dir_all(out_dir)?;
    let sk = SigningKey::from_bytes(&[0x77u8; 32]);

    eprintln!("=== Loading & Compiling Real convaiinnovations/laya (Apache-2.0) ===");
    let t_load = Instant::now();
    let eng = CompiledLayaEngine::load_and_compile(DEFAULT_LAYA_MODEL, &sk)?;
    let load_ms = t_load.elapsed().as_secs_f64() * 1e3;
    let art_bytes = eng.save_artifact(&out_dir.join("laya_systemone_v3.l0art"))?;
    eprintln!("  Loaded in {load_ms:.1} ms | Signed L0ART003 artifact = {art_bytes} bytes");

    let cases = build_eval_suite();
    let mut latencies_ms = Vec::with_capacity(cases.len());
    let mut confs = Vec::with_capacity(cases.len());
    let mut corrects = Vec::with_capacity(cases.len());
    let mut brier_sum = 0.0f64;
    let mut per_case = Vec::new();

    for c in &cases {
        let req = SystemOneRequest {
            model: "laya-latest".into(),
            state: c.state.clone(),
            questions: BTreeMap::from([(c.id.to_string(), c.question.clone())]),
            assets: None,
            security_mode: Some(SecurityMode::NativeLocal),
        };
        let (resp, diag) = eng.evaluate_systemone(&req)?;
        latencies_ms.push(diag.total_ms);
        let ans = &resp.answers[c.id];
        let (pred_label, pred_prob, brier_i, ok) = match ans {
            SystemOneAnswer::Noul { noul } => {
                let pred = if *noul >= 0.5 { "true" } else { "false" };
                let y = c.expected_idx as f64;
                let brier = (noul - y) * (noul - y);
                let p_top = if *noul >= 0.5 { *noul } else { 1.0 - *noul };
                (pred.to_string(), p_top, brier, pred == c.expected_label)
            }
            SystemOneAnswer::Choice { choice, probabilities, .. } => {
                let p_top = probabilities[choice];
                let mut b = 0.0;
                for (k, &p) in probabilities {
                    let y = if k == c.expected_label { 1.0 } else { 0.0 };
                    b += (p - y) * (p - y);
                }
                (choice.clone(), p_top, b / probabilities.len() as f64, choice == c.expected_label)
            }
            SystemOneAnswer::Score { score, probabilities, .. } => {
                let pred = score.round() as usize;
                let pred_str = pred.to_string();
                let best_p = probabilities.values().copied().fold(0.0f64, f64::max);
                let mut b = 0.0;
                for (k, &p) in probabilities {
                    let y = if k == c.expected_label { 1.0 } else { 0.0 };
                    b += (p - y) * (p - y);
                }
                (pred_str.clone(), best_p, b / probabilities.len() as f64, pred == c.expected_idx)
            }
        };
        brier_sum += brier_i;
        confs.push(pred_prob);
        corrects.push(if ok { 1.0 } else { 0.0 });
        per_case.push(serde_json::json!({
            "id": c.id,
            "expected": c.expected_label,
            "predicted": pred_label,
            "correct": ok,
            "top_prob": pred_prob,
            "brier": brier_i,
            "latency_ms": diag.total_ms,
            "answer": ans,
        }));
    }

    let acc = corrects.iter().sum::<f64>() / corrects.len() as f64;
    let brier = brier_sum / cases.len() as f64;
    let ece = compute_ece(&confs, &corrects, 10);
    let mut lat_sorted = latencies_ms.clone();
    lat_sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let total_seq_ms: f64 = latencies_ms.iter().sum();
    let seq_dps = cases.len() as f64 / (total_seq_ms / 1e3);

    // Multi-question shared-state batch benchmark (3 questions on the same state: sequential vs batched!)
    let shared_state = serde_json::json!("I was charged twice for my subscription this month and my account shows an unauthorized login from Moscow. Please refund and lock my account today!");
    let multi_qs: BTreeMap<String, SystemOneQuestion> = BTreeMap::from([
        ("billing".into(), SystemOneQuestion::Noul { instructions: Some(serde_json::json!("Is this message about billing?")), criteria: None }),
        ("security".into(), SystemOneQuestion::Noul { instructions: Some(serde_json::json!("Does this indicate a security incident?")), criteria: None }),
        ("urgency".into(), SystemOneQuestion::Score {
            instructions: Some(serde_json::json!("How urgent is this message?")),
            criteria: vec![serde_json::json!("Can wait"), serde_json::json!("Needs attention this week"), serde_json::json!("Needs attention today")],
        }),
    ]);

    let t_seq3 = Instant::now();
    for (k, q) in &multi_qs {
        let _ = eng.evaluate_systemone(&SystemOneRequest {
            model: "laya-latest".into(),
            state: shared_state.clone(),
            questions: BTreeMap::from([(k.clone(), q.clone())]),
            assets: None,
            security_mode: Some(SecurityMode::NativeLocal),
        })?;
    }
    let seq3_ms = t_seq3.elapsed().as_secs_f64() * 1e3;

    let batch_req = SystemOneRequest {
        model: "laya-latest".into(),
        state: shared_state.clone(),
        questions: multi_qs.clone(),
        assets: None,
        security_mode: Some(SecurityMode::NativeLocal),
    };
    let (batch_resp_nat, batch_diag_nat) = eng.evaluate_systemone(&batch_req)?;

    // Protected 2PC MPC decision head on the exact same 3-question batch!
    let batch_req_mpc = SystemOneRequest {
        security_mode: Some(SecurityMode::PkSealedMpc2P),
        ..batch_req
    };
    let (batch_resp_mpc, batch_diag_mpc) = eng.evaluate_systemone(&batch_req_mpc)?;

    let mut max_prob_diff_2pc = 0.0f64;
    for k in multi_qs.keys() {
        match (&batch_resp_nat.answers[k], &batch_resp_mpc.answers[k]) {
            (SystemOneAnswer::Noul { noul: a }, SystemOneAnswer::Noul { noul: b }) => {
                max_prob_diff_2pc = max_prob_diff_2pc.max((a - b).abs());
            }
            (SystemOneAnswer::Score { probabilities: pa, .. }, SystemOneAnswer::Score { probabilities: pb, .. }) => {
                for (lk, va) in pa {
                    max_prob_diff_2pc = max_prob_diff_2pc.max((va - pb[lk]).abs());
                }
            }
            _ => {}
        }
    }

    let batched_dps = 3.0 / (batch_diag_nat.total_ms / 1e3);
    eprintln!("=== Phase 7 Laya System One Benchmark Results ===");
    eprintln!("  24-case suite: accuracy={:.1}% ({}/{}) | Brier={:.4} | ECE={:.4}",
        acc * 100.0, corrects.iter().sum::<f64>() as usize, cases.len(), brier, ece);
    eprintln!("  Single-question latency: P50={:.1}ms P95={:.1}ms P99={:.1}ms ({:.2} decisions/s on 8-core CPU)",
        percentile(&lat_sorted, 0.50), percentile(&lat_sorted, 0.95), percentile(&lat_sorted, 0.99), seq_dps);
    eprintln!("  3-question shared state: sequential={:.1}ms vs batched={:.1}ms ({:.2} decisions/s, {:.2}x)",
        seq3_ms, batch_diag_nat.total_ms, batched_dps, seq3_ms / batch_diag_nat.total_ms);
    eprintln!("  Protected 2PC decision head: total={:.1}ms rounds={} wire={:.2}MB max|p_2pc - p_nat|={:.6}",
        batch_diag_mpc.total_ms, batch_diag_mpc.mpc_rounds, batch_diag_mpc.mpc_wire_bytes as f64 / 1e6, max_prob_diff_2pc);

    let report = serde_json::json!({
        "model_id": DEFAULT_LAYA_MODEL,
        "license": "apache-2.0",
        "load_ms": load_ms,
        "artifact_v3_bytes": art_bytes,
        "suite_size": cases.len(),
        "accuracy": acc,
        "brier_score": brier,
        "ece_10bin": ece,
        "single_q_latency_ms": {
            "p50": percentile(&lat_sorted, 0.50),
            "p95": percentile(&lat_sorted, 0.95),
            "p99": percentile(&lat_sorted, 0.99),
            "decisions_per_sec": seq_dps,
        },
        "multi_question_3q": {
            "sequential_ms": seq3_ms,
            "batched_native_ms": batch_diag_nat.total_ms,
            "batched_decisions_per_sec": batched_dps,
            "batch_speedup": seq3_ms / batch_diag_nat.total_ms,
            "native_response": batch_resp_nat,
            "mpc2p_response": batch_resp_mpc,
            "mpc2p_diagnostics": batch_diag_mpc,
            "mpc2p_max_prob_diff_vs_native": max_prob_diff_2pc,
        },
        "coordinator_data_plane_bytes": 0,
        "cases": per_case,
    });
    let out_json = out_dir.join("phase7_laya_decisions.json");
    std::fs::write(&out_json, serde_json::to_string_pretty(&report)?)?;
    eprintln!("  Wrote {}", out_json.display());
    Ok(())
}
