//! Source contract for Q4/Q8 Metal prefill and reset work.

#[path = "support/lock_contract.rs"]
mod lock_contract;
#[path = "support/prefill_pruning.rs"]
mod prefill_pruning;

use lock_contract::path_is;
use prefill_pruning::StatePolicy;
use syn::visit::Visit;
use syn::{Expr, Item, Pat, Stmt};

const Q4: &str = include_str!("../examples/bench_q4_prefill.rs");
const Q8: &str = include_str!("../examples/bench_q8_prefill.rs");

fn direct_guard(stmt: &Stmt) -> bool {
    lock_contract::guard(stmt, "_gpu_lock", false)
}

fn direct_state(stmt: &Stmt, constructor: &str, args: usize) -> bool {
    let Stmt::Local(local) = stmt else {
        return false;
    };
    let Pat::Ident(binding) = &local.pat else {
        return false;
    };
    let Some(init) = &local.init else {
        return false;
    };
    let Expr::MethodCall(expect) = init.expr.as_ref() else {
        return false;
    };
    let Expr::Call(call) = expect.receiver.as_ref() else {
        return false;
    };
    local.attrs.is_empty()
        && binding.ident == "state"
        && binding.mutability.is_some()
        && binding.by_ref.is_none()
        && binding.subpat.is_none()
        && init.diverge.is_none()
        && expect.attrs.is_empty()
        && expect.method == "expect"
        && expect.args.len() == 1
        && call.attrs.is_empty()
        && call.args.len() == args
        && path_is(&call.func, &["MetalQwen35State", constructor])
}

fn expected_metal_cfg(attrs: &[syn::Attribute]) -> bool {
    lock_contract::metal_cfg(attrs, false)
}

type Work = lock_contract::Work<StatePolicy>;

#[derive(Default)]
struct DriftCalls {
    deferred: usize,
    calls: Vec<(syn::Ident, usize)>,
}

impl lock_contract::WorkPolicy for DriftCalls {
    fn deferred(&mut self) -> &mut usize {
        &mut self.deferred
    }

    fn macro_action(&mut self, _: &syn::Macro) -> lock_contract::MacroAction {
        lock_contract::MacroAction::Walk
    }

    fn expr_method_call(&mut self, call: &syn::ExprMethodCall) {
        if self.deferred == 0
            && call.attrs.is_empty()
            && call.turbofish.is_none()
            && path_is(&call.receiver, &["state"])
        {
            self.calls.push((call.method.clone(), call.args.len()));
        }
    }
}

fn check_drift(stmts: &[Stmt]) -> Result<(), String> {
    let branch = stmts
        .iter()
        .find_map(|stmt| match stmt {
            Stmt::Expr(Expr::If(branch), _) => Some(branch),
            _ => None,
        })
        .ok_or("missing direct drift branch")?;
    if !matches!(branch.cond.as_ref(), Expr::Binary(test)
        if path_is(&test.left, &["drift"]) && matches!(test.op, syn::BinOp::Eq(_))
            && matches!(test.right.as_ref(), Expr::Lit(lit)
                if matches!(&lit.lit, syn::Lit::Str(s) if s.value() == "1")))
    {
        return Err("drift mode changed".into());
    }
    let mut work = lock_contract::Work::<DriftCalls>::default();
    work.visit_block(&branch.then_branch);
    let expected = [
        ("path_proof_snapshot", 0),
        ("reset_state", 0),
        ("try_forward_prefill", 1),
        ("try_forward_step", 2),
        ("reset_state", 0),
        ("try_forward_step", 2),
    ];
    if work.calls.len() != expected.len()
        || work
            .calls
            .iter()
            .zip(expected)
            .any(|((method, arity), (name, n))| *method != name || *arity != n)
    {
        return Err("unreviewed drift state calls".into());
    }
    Ok(())
}

fn check(source: &str, constructor: &str, args: usize) -> Result<(), String> {
    let file = lock_contract::check(source)?;
    let find_fn = |name: &str| {
        file.items
            .iter()
            .filter_map(|item| match item {
                Item::Fn(f) if f.sig.ident == name => Some(f),
                _ => None,
            })
            .collect::<Vec<_>>()
    };
    let runs = find_fn("run");
    let mains = find_fn("main");
    let ([run], [main]) = (runs.as_slice(), mains.as_slice()) else {
        return Err("expected one run and main".into());
    };
    if !expected_metal_cfg(&run.attrs) || run.sig.asyncness.is_some() {
        return Err("run cfg changed".into());
    }
    let guards: Vec<_> = run
        .block
        .stmts
        .iter()
        .enumerate()
        .filter(|(_, stmt)| direct_guard(stmt))
        .collect();
    let [(guard_index, _)] = guards.as_slice() else {
        return Err("expected one direct guard".into());
    };
    let all = lock_contract::visit_file_bodies(&file, Work::new(StatePolicy::new(false)));
    let mut inside = Work::new(StatePolicy::new(false));
    inside.visit_block(&run.block);
    let mut before = Work::new(StatePolicy::new(false));
    for stmt in &run.block.stmts[..*guard_index] {
        before.visit_stmt(stmt);
    }
    let mut entry = Work::new(StatePolicy::new(false));
    entry.visit_block(&main.block);
    let entry_calls = main
        .block
        .stmts
        .iter()
        .filter_map(|stmt| match stmt {
            Stmt::Expr(Expr::Call(call), _)
                if expected_metal_cfg(&call.attrs)
                    && path_is(&call.func, &["run"])
                    && call.args.is_empty() =>
            {
                Some(call)
            }
            _ => None,
        })
        .count();
    if main.attrs.iter().any(|attr| !attr.path().is_ident("doc"))
        || main.sig.asyncness.is_some()
        || entry_calls != 1
    {
        return Err("Metal main entry changed".into());
    }
    let states = run
        .block
        .stmts
        .iter()
        .enumerate()
        .filter(|(_, stmt)| direct_state(stmt, constructor, args))
        .collect::<Vec<_>>();
    let [(state_index, _)] = states.as_slice() else {
        return Err("expected reviewed state constructor".into());
    };
    if guard_index >= state_index {
        return Err("guard must precede state".into());
    }
    if all.bad || inside.bad {
        return Err("unreviewed guard, state, work, or entrypoint use".into());
    }
    // StatePolicy counts the infallible prefill only. Audit the fallible calls separately.
    let (receivers, resets) = if constructor == "new" {
        (10, 4)
    } else {
        (4, 2)
    };
    lock_contract::check_counts(&[
        ("inside.attributes", inside.attributes, 0),
        ("all.guard_calls", all.guard_calls, 1),
        ("all.guard_bindings", all.guard_bindings, 1),
        ("inside.guard_bindings", inside.guard_bindings, 1),
        ("all.state_bindings", all.state_bindings, 1),
        ("inside.state_bindings", inside.state_bindings, 1),
        ("all.receiver_paths", all.receiver_paths, receivers),
        ("inside.receiver_paths", inside.receiver_paths, receivers),
        ("all.prefill", all.prefill, 2),
        ("inside.prefill", inside.prefill, 2),
        ("all.reset", all.reset, resets),
        ("inside.reset", inside.reset, resets),
        ("before.receiver_paths", before.receiver_paths, 0),
        ("before.prefill", before.prefill, 0),
        ("before.reset", before.reset, 0),
        ("before.state_bindings", before.state_bindings, 0),
        ("all.run_calls", all.run_calls, 1),
        ("entry.run_calls", entry.run_calls, 1),
    ])?;
    if constructor == "new" {
        check_drift(&run.block.stmts[*state_index + 1..])?;
    }
    Ok(())
}

#[test]
fn q4_and_q8_prefill_resets_keep_the_measurement_guard() {
    assert_eq!(check(Q4, "from_q4_dir", 4), Ok(()));
    assert_eq!(check(Q8, "new", 3), Ok(()));
}

#[test]
fn prefill_contract_rejects_real_source_mutations() {
    for (source, constructor, args) in [(Q4, "from_q4_dir", 4), (Q8, "new", 3)] {
        let guard = "    let _gpu_lock = lattice_inference::measurement::gpu_test_lock();\n";
        let reset = "\n        state.reset_state();";
        let (missing_reset, double_reset) = if constructor == "new" {
            (
                "all.receiver_paths: observed 9, expected 10",
                "all.receiver_paths: observed 11, expected 10",
            )
        } else {
            (
                "all.receiver_paths: observed 3, expected 4",
                "all.receiver_paths: observed 5, expected 4",
            )
        };
        let prefill = "        let _ = state.forward_prefill(&prompt_ids);";
        for (name, anchor) in [
            ("guard", guard),
            ("reset", reset),
            ("prefill", prefill),
            ("main", "fn main() {"),
            (
                "metal cfg",
                "#[cfg(all(target_os = \"macos\", feature = \"metal-gpu\"))]",
            ),
        ] {
            assert!(source.contains(anchor), "missing {name} mutation anchor");
        }

        let mutations = [
            (
                "removed guard",
                source.replacen(guard, "", 1),
                "expected one direct guard",
            ),
            (
                "conditional main",
                source.replacen("fn main() {", "#[cfg(any())]\nfn main() {", 1),
                "Metal main entry changed",
            ),
            (
                "changed cfg",
                lock_contract::mutate_run_cfg(source),
                "run cfg changed",
            ),
            (
                "dropped guard",
                source.replacen(guard, &format!("{guard}    drop(_gpu_lock);\n"), 1),
                "unreviewed guard, state, work, or entrypoint use",
            ),
            (
                "shadowed guard",
                source.replacen(guard, &format!("{guard}    let _gpu_lock = ();\n"), 1),
                "all.guard_bindings: observed 2, expected 1",
            ),
            (
                "other reset receiver",
                source.replacen(reset, "        other.reset_state();", 1),
                "unreviewed guard, state, work, or entrypoint use",
            ),
            (
                "removed reset",
                source.replacen(reset, "", 1),
                missing_reset,
            ),
            (
                "duplicated reset",
                source.replacen(reset, &format!("{reset}\n{reset}"), 1),
                double_reset,
            ),
            (
                "other prefill receiver",
                source.replacen(
                    prefill,
                    "        let _ = other.forward_prefill(&prompt_ids);",
                    1,
                ),
                "unreviewed guard, state, work, or entrypoint use",
            ),
            (
                "deferred reset",
                source.replacen(reset, "        let deferred = || state.reset_state();", 1),
                "unreviewed guard, state, work, or entrypoint use",
            ),
            (
                "macro guard use",
                source.replacen(guard, &format!("{guard}    consume!(_gpu_lock);\n"), 1),
                "opaque or shadowed macro",
            ),
            (
                "captured state",
                source.replacen(
                    prefill,
                    &format!("{prefill}\n        println!(\"{{state:?}}\");"),
                    1,
                ),
                "unreviewed guard, state, work, or entrypoint use",
            ),
            (
                "nested guard",
                source
                    .replacen(guard, "", 1)
                    .replacen(prefill, &format!("{prefill}\n{guard}"), 1),
                "expected one direct guard",
            ),
        ];

        for (name, mutated, expected) in mutations {
            assert!(syn::parse_file(&mutated).is_ok(), "{name} must parse");
            let error = check(&mutated, constructor, args).expect_err(name);
            assert_eq!(error, expected, "{name}");
        }
    }
}

#[test]
fn drift_calls_are_direct_and_ordered() {
    let reject = |old: &str, new: &str, reason: &str| {
        let mutated = Q8.replacen(old, new, 1);
        assert_ne!(mutated, Q8, "missing {old}");
        assert!(syn::parse_file(&mutated).is_ok(), "{old} must parse");
        assert_eq!(check(&mutated, "new", 3).unwrap_err(), reason, "{old}");
    };
    let calls = "unreviewed drift state calls";
    let missing = "all.receiver_paths: observed 9, expected 10";
    let reset = "state.reset_state();";
    let forced = "state.try_forward_step(id, len + i)";
    let replay = "state.try_forward_step(id, pos)";
    reject(
        "if drift == \"1\"",
        "if drift == \"0\"",
        "drift mode changed",
    );
    reject("path_proof_snapshot()", "other_snapshot()", calls);
    reject(
        "try_forward_prefill(&ids[..len])",
        "try_forward_step(id, pos)",
        calls,
    );
    reject(forced, &format!("(|| {forced})()"), calls);
    reject(replay, "state.try_forward_step(id)", calls);
    reject(replay, "other.try_forward_step(id, pos)", missing);
    reject(reset, "", missing);
    reject(
        reset,
        &format!("{reset} {reset}"),
        "all.receiver_paths: observed 11, expected 10",
    );

    let snapshot = "let kv_f16 = state.path_proof_snapshot().kv_f16;";
    let reordered = Q8
        .replacen(snapshot, "", 1)
        .replacen(reset, &format!("{reset} {snapshot}"), 1);
    assert!(syn::parse_file(&reordered).is_ok());
    assert_eq!(check(&reordered, "new", 3).unwrap_err(), calls);
}

#[test]
fn doc_comment_main_with_metal_cfg_call_is_recognized() {
    let file = syn::parse_file(
        r#"
        /// Target documentation is inert.
        fn main() {
            #[cfg(all(target_os = "macos", feature = "metal-gpu"))]
            run();
        }
    "#,
    )
    .unwrap();
    let [Item::Fn(main)] = file.items.as_slice() else {
        panic!("expected main")
    };
    assert!(main.attrs.iter().all(|attr| attr.path().is_ident("doc")));
    let [Stmt::Expr(Expr::Call(call), Some(_))] = main.block.stmts.as_slice() else {
        panic!("expected call statement")
    };
    assert!(expected_metal_cfg(&call.attrs));
    assert!(path_is(&call.func, &["run"]));
}
