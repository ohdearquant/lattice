//! Source contract for Metal work in the layer-pruning quality benchmark.

#[path = "support/lock_contract.rs"]
mod lock_contract;

use lock_contract::path_is;
use syn::visit::Visit;
use syn::{Expr, Item, Pat, Stmt};

const SOURCE: &str = include_str!("../examples/bench_quality.rs");
#[derive(Clone, Copy)]
struct StateExpectation {
    name: &'static str,
    score_calls: usize,
}

const STATES: &[StateExpectation] = &[
    StateExpectation {
        name: "state",
        score_calls: 1,
    },
    StateExpectation {
        name: "state8",
        score_calls: 0,
    },
    StateExpectation {
        name: "state12",
        score_calls: 0,
    },
];

fn metal_cfg(attrs: &[syn::Attribute]) -> bool {
    lock_contract::metal_cfg(attrs, false)
}

fn direct_guard(stmt: &Stmt) -> bool {
    lock_contract::guard(stmt, "_gpu_lock", false)
}

fn state_index(expr: &Expr, states: &[StateExpectation]) -> Option<usize> {
    states.iter().position(|state| path_is(expr, &[state.name]))
}

fn state_binding(stmt: &Stmt, states: &[StateExpectation]) -> Option<usize> {
    let Stmt::Local(local) = stmt else {
        return None;
    };
    let Pat::Ident(binding) = &local.pat else {
        return None;
    };
    let index = states
        .iter()
        .position(|state| binding.ident == state.name)?;
    let init = local.init.as_ref()?;
    let Expr::MethodCall(expect) = init.expr.as_ref() else {
        return None;
    };
    let Expr::Call(call) = expect.receiver.as_ref() else {
        return None;
    };
    (local.attrs.is_empty()
        && binding.mutability.is_some()
        && binding.by_ref.is_none()
        && binding.subpat.is_none()
        && init.diverge.is_none()
        && expect.attrs.is_empty()
        && expect.method == "expect"
        && expect.args.len() == 1
        && call.attrs.is_empty()
        && call.args.len() == 4
        && path_is(&call.func, &["MetalQwen35State", "from_q4_dir"]))
    .then_some(index)
}

fn sensitive(tokens: proc_macro2::TokenStream, states: &[StateExpectation]) -> bool {
    let mut captures: Vec<_> = states.iter().map(|state| state.name).collect();
    captures.push("_gpu_lock");
    let mut names = captures.clone();
    names.extend([
        "gpu_test_lock",
        "reset_state",
        "forward_prefill",
        "score_layer_importance",
    ]);
    lock_contract::sensitive_tokens(tokens, &names, &captures)
}

#[derive(Clone, Copy, Default)]
struct StateVisits {
    bindings: usize,
    paths: usize,
    reset: usize,
    prefill: usize,
    score: usize,
    drops: usize,
}

#[derive(Default)]
struct QualityPolicy<'a> {
    inventory: &'a [StateExpectation],
    visits: Vec<StateVisits>,
    guard_bindings: usize,
    guard_calls: usize,
    run_calls: usize,
    attributes: usize,
    deferred: usize,
    bad: bool,
}

impl lock_contract::WorkPolicy for QualityPolicy<'_> {
    fn deferred(&mut self) -> &mut usize {
        &mut self.deferred
    }
    fn attribute(&mut self, _attr: &syn::Attribute) {
        self.attributes += 1;
    }
    fn pat_ident(&mut self, pat: &syn::PatIdent) {
        if let Some(index) = self
            .inventory
            .iter()
            .position(|state| pat.ident == state.name)
        {
            self.visits[index].bindings += 1;
        }
        self.guard_bindings += usize::from(pat.ident == "_gpu_lock");
    }
    fn expr_path(&mut self, path: &syn::ExprPath) {
        if let Some(index) = self
            .inventory
            .iter()
            .position(|state| path.path.is_ident(state.name))
        {
            self.visits[index].paths += 1;
        }
        if path.path.is_ident("_gpu_lock") {
            self.bad = true;
        }
    }
    fn expr_call(&mut self, call: &syn::ExprCall) {
        if path_is(
            &call.func,
            &["lattice_inference", "measurement", "gpu_test_lock"],
        ) {
            self.guard_calls += 1;
        }
        if path_is(&call.func, &["run"]) {
            self.run_calls += 1;
        }
        if path_is(&call.func, &["drop"])
            && call.args.len() == 1
            && let Some(index) = call
                .args
                .first()
                .and_then(|arg| state_index(arg, self.inventory))
        {
            self.bad |= self.deferred > 0 || !call.attrs.is_empty();
            self.visits[index].drops += 1;
        }
    }
    fn expr_method_call(&mut self, call: &syn::ExprMethodCall) {
        let work = call.method == "reset_state"
            || call.method == "forward_prefill"
            || call.method == "score_layer_importance";
        if let Some(index) = state_index(&call.receiver, self.inventory) {
            self.bad |= self.deferred > 0 || !call.attrs.is_empty();
            match call.method.to_string().as_str() {
                "reset_state" => self.visits[index].reset += 1,
                "forward_prefill" => self.visits[index].prefill += 1,
                "score_layer_importance" => self.visits[index].score += 1,
                _ => self.bad = true,
            }
        } else if work {
            self.bad = true;
        }
    }
    fn macro_action(&mut self, mac: &syn::Macro) -> lock_contract::MacroAction {
        self.bad |= sensitive(mac.tokens.clone(), self.inventory);
        lock_contract::MacroAction::Walk
    }
}

fn check(source: &str) -> Result<(), String> {
    check_with_states(source, STATES)
}

fn check_with_states(source: &str, states: &[StateExpectation]) -> Result<(), String> {
    let file = lock_contract::check(source)?;
    let find = |name: &str| {
        file.items
            .iter()
            .filter_map(|item| match item {
                Item::Fn(f) if f.sig.ident == name => Some(f),
                _ => None,
            })
            .collect::<Vec<_>>()
    };
    let runs = find("run");
    let mains = find("main");
    let ([run], [main]) = (runs.as_slice(), mains.as_slice()) else {
        return Err("expected one run and main".into());
    };
    if !metal_cfg(&run.attrs)
        || run.sig.asyncness.is_some()
        || main.attrs.iter().any(|attr| !attr.path().is_ident("doc"))
        || main.sig.asyncness.is_some()
    {
        return Err("entry cfg changed".into());
    }
    let entry = main.block.stmts.iter().filter(|stmt| matches!(stmt,
        Stmt::Expr(Expr::Call(call), _) if metal_cfg(&call.attrs) && path_is(&call.func, &["run"]) && call.args.is_empty())).count();
    if entry != 1 {
        return Err("expected direct Metal entry call".into());
    }
    let guards = run
        .block
        .stmts
        .iter()
        .enumerate()
        .filter(|(_, stmt)| direct_guard(stmt))
        .collect::<Vec<_>>();
    let [(guard_index, _)] = guards.as_slice() else {
        return Err("guard missing".into());
    };
    let bindings = run
        .block
        .stmts
        .iter()
        .enumerate()
        .filter_map(|(pos, stmt)| state_binding(stmt, states).map(|index| (pos, index)))
        .collect::<Vec<_>>();
    if bindings.len() != states.len()
        || bindings
            .iter()
            .enumerate()
            .any(|(i, (pos, index))| *pos <= *guard_index || *index != i)
    {
        return Err("unreviewed state construction".into());
    }
    let work = || {
        lock_contract::Work::new(QualityPolicy {
            inventory: states,
            visits: vec![StateVisits::default(); states.len()],
            ..QualityPolicy::default()
        })
    };
    let all = lock_contract::visit_file_bodies(&file, work());
    let mut inside = work();
    inside.visit_block(&run.block);
    let mut before = work();
    for stmt in &run.block.stmts[..*guard_index] {
        before.visit_stmt(stmt);
    }
    if all.bad || inside.bad {
        return Err("unreviewed guard, state or work use".into());
    }
    lock_contract::check_counts(&[
        ("inside.attributes", inside.attributes, 0),
        ("all.guard_calls", all.guard_calls, 1),
        ("all.guard_bindings", all.guard_bindings, 1),
        ("inside.guard_bindings", inside.guard_bindings, 1),
    ])?;

    for (i, state) in states.iter().enumerate() {
        let all = &all.visits[i];
        let inside = &inside.visits[i];
        let before = &before.visits[i];
        let paths = state.score_calls + 3; // reset, prefill and drop each reference the state
        for (name, observed, expected) in [
            ("all.bindings", all.bindings, 1),
            ("inside.bindings", inside.bindings, 1),
            ("all.paths", all.paths, paths),
            ("inside.paths", inside.paths, paths),
            ("all.reset", all.reset, 1),
            ("inside.reset", inside.reset, 1),
            ("all.prefill", all.prefill, 1),
            ("inside.prefill", inside.prefill, 1),
            ("all.score", all.score, state.score_calls),
            ("inside.score", inside.score, state.score_calls),
            ("all.drops", all.drops, 1),
            ("inside.drops", inside.drops, 1),
            ("before.bindings", before.bindings, 0),
            ("before.paths", before.paths, 0),
        ] {
            lock_contract::check_counts(&[(
                &format!("{name}.{}", state.name),
                observed,
                expected,
            )])?;
        }
    }
    lock_contract::check_counts(&[("all.run_calls", all.run_calls, 1)])?;
    Ok(())
}

#[test]
fn quality_benchmark_keeps_resets_prefill_and_scoring_under_guard() {
    assert_eq!(check(SOURCE), Ok(()));
}

fn fixture_for_states(states: &[StateExpectation]) -> String {
    use std::fmt::Write;

    let mut source = String::from(
        r#"#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
fn run() {
    let _gpu_lock = lattice_inference::measurement::gpu_test_lock();
"#,
    );
    for state in states {
        let name = state.name;
        writeln!(
            source,
            r#"let mut {name} = MetalQwen35State::from_q4_dir(a, b, c, d).expect("load");
    {name}.reset_state();
    {name}.forward_prefill();
"#
        )
        .unwrap();
        for _ in 0..state.score_calls {
            writeln!(source, "{name}.score_layer_importance();").unwrap();
        }
        writeln!(source, "drop({name});").unwrap();
    }
    source.push_str(
        r#"}
fn main() {
    #[cfg(all(target_os = "macos", feature = "metal-gpu"))]
    run();
}"#,
    );
    source
}

#[test]
fn quality_contract_accepts_every_configured_state() {
    assert_eq!(check(&fixture_for_states(STATES)), Ok(()));

    for state in STATES {
        let name = state.name;
        let tokens = format!(r#""{{{name}:?}}""#).parse().unwrap();
        assert!(
            sensitive(tokens, STATES),
            "missing format capture for {name}"
        );
    }
}

#[test]
fn fourth_state_checks_construction_visits_and_macro_captures() {
    let mut states = STATES.to_vec();
    states.push(StateExpectation {
        name: "state4",
        score_calls: 2,
    });
    let source = fixture_for_states(&states);
    assert_eq!(check_with_states(&source, &states), Ok(()));

    let missing_binding = source.replace("let mut state4 =", "let mut other =");
    assert_eq!(
        check_with_states(&missing_binding, &states),
        Err("unreviewed state construction".into())
    );
    let missing_score = source.replacen("state4.score_layer_importance();", "", 1);
    assert!(
        check_with_states(&missing_score, &states)
            .unwrap_err()
            .contains("state4")
    );
    let captured = source.replace(
        "state4.reset_state();",
        r#"println!("{state4:?}"); state4.reset_state();"#,
    );
    assert_eq!(
        check_with_states(&captured, &states),
        Err("unreviewed guard, state or work use".into())
    );
}

#[test]
fn quality_contract_rejects_real_source_mutations() {
    let guard = "    let _gpu_lock = lattice_inference::measurement::gpu_test_lock();\n";
    let reset = "        state.reset_state();";
    let score = "        match state.score_layer_importance(&scoring_prompts, 12) {";
    for (name, anchor) in [
        ("guard", guard),
        ("reset", reset),
        ("score", score),
        ("main", "fn main() {"),
        (
            "metal cfg",
            "#[cfg(all(target_os = \"macos\", feature = \"metal-gpu\"))]",
        ),
        ("state8 drop", "    drop(state8);"),
    ] {
        assert!(SOURCE.contains(anchor), "missing {name} mutation anchor");
    }

    let mutations = [
        (
            "hidden macro GPU work",
            lock_contract::hidden_gpu_work_mutant(SOURCE, "fn run(", guard),
            "opaque or shadowed macro",
        ),
        (
            "removed guard",
            SOURCE.replacen(guard, "", 1),
            "guard missing",
        ),
        (
            "conditional main",
            SOURCE.replacen("fn main() {", "#[cfg(any())]\nfn main() {", 1),
            "entry cfg changed",
        ),
        (
            "changed metal cfg",
            lock_contract::mutate_run_cfg(SOURCE),
            "entry cfg changed",
        ),
        (
            "dropped guard",
            SOURCE.replacen(guard, &format!("{guard}    drop(_gpu_lock);\n"), 1),
            "unreviewed guard, state or work use",
        ),
        (
            "shadowed guard",
            SOURCE.replacen(guard, &format!("{guard}    let _gpu_lock = ();\n"), 1),
            "all.guard_bindings: observed 2, expected 1",
        ),
        (
            "other reset receiver",
            SOURCE.replacen(reset, "        other.reset_state();", 1),
            "unreviewed guard, state or work use",
        ),
        (
            "removed reset",
            SOURCE.replacen(reset, "", 1),
            "all.paths.state: observed 3, expected 4",
        ),
        (
            "duplicated reset",
            SOURCE.replacen(reset, &format!("{reset}\n{reset}"), 1),
            "all.paths.state: observed 5, expected 4",
        ),
        (
            "deferred reset",
            SOURCE.replacen(reset, "        let deferred = || state.reset_state();", 1),
            "unreviewed guard, state or work use",
        ),
        (
            "conditional reset",
            SOURCE.replacen(reset, &format!("        #[cfg(any())]\n{reset}"), 1),
            "unreviewed guard, state or work use",
        ),
        (
            "other score receiver",
            SOURCE.replacen(
                score,
                "        match other.score_layer_importance(&scoring_prompts, 12) {",
                1,
            ),
            "unreviewed guard, state or work use",
        ),
        (
            "macro guard use",
            SOURCE.replacen(guard, &format!("{guard}    consume!(_gpu_lock);\n"), 1),
            "opaque or shadowed macro",
        ),
        (
            "captured state",
            SOURCE.replacen(
                reset,
                &format!("{reset}\n        println!(\"{{state:?}}\");"),
                1,
            ),
            "unreviewed guard, state or work use",
        ),
        (
            "removed drop",
            SOURCE.replacen("    drop(state8);", "    consume(state8);", 1),
            "all.drops.state8: observed 0, expected 1",
        ),
        (
            "nested guard",
            SOURCE
                .replacen(guard, "", 1)
                .replacen(reset, &format!("{reset}\n{guard}"), 1),
            "guard missing",
        ),
    ];

    for (name, mutated, expected) in mutations {
        assert!(syn::parse_file(&mutated).is_ok(), "{name} must parse");
        let error = check(&mutated).expect_err(name);
        assert_eq!(error, expected, "{name}");
    }
}

#[test]
fn top_level_guard_after_state_binding_is_rejected() {
    let guard = "    let _gpu_lock = lattice_inference::measurement::gpu_test_lock();\n";
    assert_eq!(SOURCE.matches(guard).count(), 1, "original guard anchor");
    let without_guard = SOURCE.replacen(guard, "", 1);
    let mutations = [(
        "guard after baseline state binding",
        "    let mut state = MetalQwen35State::from_q4_dir(dir, &tokenizer_path, &base_cfg, 4096)\n        .expect(\"baseline load failed\");",
        "unreviewed state construction",
    )];
    for (name, binding, expected) in mutations {
        assert_eq!(
            without_guard.matches(binding).count(),
            1,
            "{name}: binding anchor"
        );
        let mutant = without_guard.replacen(binding, &format!("{binding}\n{guard}"), 1);
        assert_eq!(mutant.matches(guard).count(), 1, "{name}: moved guard");
        let file = syn::parse_file(&mutant).expect("late-guard mutant must parse");
        let runs: Vec<_> = file
            .items
            .iter()
            .filter_map(|item| match item {
                Item::Fn(function) if function.sig.ident == "run" => Some(function),
                _ => None,
            })
            .collect();
        let [run] = runs.as_slice() else {
            panic!("{name}: expected one run");
        };
        let guard_index = run
            .block
            .stmts
            .iter()
            .position(direct_guard)
            .expect("direct guard");
        let state_index = run
            .block
            .stmts
            .iter()
            .position(|stmt| {
                let Stmt::Local(local) = stmt else {
                    return false;
                };
                matches!(&local.pat, Pat::Ident(binding) if binding.ident == "state")
            })
            .expect("direct state binding");
        assert!(
            guard_index > state_index,
            "{name}: guard must follow binding"
        );
        assert_eq!(check(&mutant), Err(expected.into()), "{name}");
    }
}

#[test]
fn quality_real_documented_main_and_cfg_call_are_recognized() {
    let file = syn::parse_file(SOURCE).unwrap();
    let main = file
        .items
        .iter()
        .find_map(|item| match item {
            Item::Fn(f) if f.sig.ident == "main" => Some(f),
            _ => None,
        })
        .unwrap();
    assert!(!main.attrs.is_empty());
    assert!(main.attrs.iter().all(|attr| attr.path().is_ident("doc")));
    assert!(main.block.stmts.iter().any(|stmt| matches!(stmt,
        Stmt::Expr(Expr::Call(call), _) if metal_cfg(&call.attrs) && path_is(&call.func, &["run"]))));
}

#[test]
fn shared_guard_mutations_are_rejected() {
    let guard = "    let _gpu_lock = lattice_inference::measurement::gpu_test_lock();\n";
    lock_contract::assert_guard_mutations(
        SOURCE,
        guard,
        guard,
        "_gpu_lock",
        [
            "unreviewed guard, state or work use",
            "all.guard_bindings: observed 2, expected 1",
            "opaque or shadowed macro",
        ],
        lock_contract::GuardVector {
            expression: "state.reset_state()",
            expected: "unreviewed guard, state or work use",
        },
        check,
    );
}
