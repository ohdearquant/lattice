//! Environment-variable contract for every `LATTICE_*` name the non-test source reads.
//!
//! Two properties, both decided on the parsed syntax tree rather than on text, because
//! rustfmt splits `var_os(..).is_some()` chains across lines and a comment that names a
//! variable must not satisfy either check:
//!
//! (a) No non-test source of a crate under `crates/` or `crates/models/` reads a
//!     `LATTICE_*` variable by presence (`NAME=0` would then enable the feature) unless the
//!     name is on `PRESENCE_ALLOWLIST` with a reason. Switches go through
//!     `crate::env_switch_enabled`.
//! (b) The set of `LATTICE_*` names that non-test source under those directories names
//!     equals the union of the inference and optional serve `CONFIG.md` tables.
//!     A name must occur in exactly one row across both tables.
//!
//! "Non-test" means: reachable from a crate root with `cfg(test)` false, and not inside an
//! item carrying `#[test]` or a `cfg` that holds only when `test` does. Variables named
//! only by tests, benches or examples are outside the table by design.
//!
//! Residual gaps, stated rather than hidden: a presence check spelled as a `match` on the
//! lookup, or as `matches!`, or through a helper that takes the name as a runtime value,
//! or by handing `std::env::var_os` itself to `map`, is not recognised by (a); an
//! unrecognised helper still has to name its variable with a string literal, so (b) sees
//! the name. `measurement.rs` reads its three GPU handoff variables that last way, as a
//! presence group set by the benchmark supervisor; CONFIG.md says so in their rows.

#[path = "support/source_graph.rs"]
#[allow(dead_code)]
mod source_graph;
use source_graph::{
    module_source_symbolic_closure, rust_sources_under, syn_attributes_formula_with_test,
};

use proc_macro2::{TokenStream, TokenTree};
use rayon::prelude::{IntoParallelIterator, ParallelIterator};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use syn::punctuated::Punctuated;
use syn::visit::Visit;
use syn::{Attribute, Expr, Meta, Token};

/// Presence-checked variables that are allowed, each with the reason it is.
const PRESENCE_ALLOWLIST: &[(&str, &str)] = &[
    (
        "LATTICE_HIDDEN_DUMP",
        "the value is the path the dump is written to, so any value turns it on",
    ),
    (
        "LATTICE_METAL_TEST_ENFORCE",
        "test-only: any value, including 0, makes a missing Metal device a failure instead of a skip",
    ),
];

const PRESENCE_METHODS: &[&str] = &["is_some", "is_none", "is_ok", "is_err"];
const UNRESOLVED_NAME: &str = "<unresolved>";

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    /// The name appears as a string literal (constant, argument, attribute value).
    Literal,
    /// Read through `env_switch_enabled(name)`.
    Switch,
    /// Read through `env::var(name)` / `env::var_os(name)` with the value used.
    Value,
    /// Read through `env::var(name)` / `env::var_os(name)` and only its presence used.
    Presence,
}

enum Read {
    Direct(Hit),
    Constant(Hit),
}

#[derive(Clone)]
struct Hit {
    name: String,
    kind: Kind,
    krate: String,
    file: String,
    scope: String,
}

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("resolve workspace root")
}

fn is_lattice_name(text: &str) -> bool {
    text.strip_prefix("LATTICE_").is_some_and(|rest| {
        !rest.is_empty()
            && rest
                .bytes()
                .all(|byte| byte.is_ascii_uppercase() || byte.is_ascii_digit() || byte == b'_')
    })
}

/// True for an item that exists only in a test build: `#[test]`-style attributes, or a
/// `cfg` that is satisfiable with `test` true and not with `test` false. Features other
/// than `test` stay free, so `cfg(not(feature = ..))` code is still scanned.
fn test_only(attributes: &[Attribute]) -> bool {
    if attributes.is_empty() {
        return false;
    }
    if attributes.iter().any(|attribute| {
        attribute
            .path()
            .segments
            .last()
            .is_some_and(|segment| segment.ident == "test")
    }) {
        return true;
    }
    let formula = syn_attributes_formula_with_test(attributes, None, "env_var_contract")
        .expect("classify symbolic cfg");
    let without = formula
        .satisfiable_with_test(Some(false))
        .expect("classify cfg without test");
    let with = formula
        .satisfiable_with_test(Some(true))
        .expect("classify cfg with test");
    with && !without
}

fn string_literal(token: &proc_macro2::Literal) -> Option<String> {
    match syn::Lit::new(token.clone()) {
        syn::Lit::Str(text) => Some(text.value()),
        _ => None,
    }
}

fn peel(mut expression: &Expr) -> &Expr {
    loop {
        match expression {
            Expr::Paren(inner) => expression = &inner.expr,
            Expr::Group(inner) => expression = &inner.expr,
            Expr::Reference(inner) => expression = &inner.expr,
            _ => return expression,
        }
    }
}

fn last_segment(path: &syn::Path) -> Option<String> {
    path.segments
        .last()
        .map(|segment| segment.ident.to_string())
}

/// `std::env::var` / `env::var_os` (or a bare imported `var` / `var_os`).
fn is_env_lookup(call: &syn::ExprCall) -> bool {
    let Expr::Path(function) = peel(&call.func) else {
        return false;
    };
    let Some(name) = last_segment(&function.path) else {
        return false;
    };
    if name != "var" && name != "var_os" {
        return false;
    }
    let qualified = function
        .path
        .segments
        .iter()
        .any(|segment| segment.ident == "env");
    qualified || function.path.segments.len() == 1
}

fn env_lookup_call(expression: &Expr) -> Option<&syn::ExprCall> {
    match peel(expression) {
        Expr::Call(call) if is_env_lookup(call) => Some(call),
        _ => None,
    }
}

/// Collects `const NAME: &str = "LATTICE_..."` so a lookup through the constant resolves.
#[derive(Default)]
struct ConstCollector(Vec<(String, String)>);

impl ConstCollector {
    fn record(&mut self, ident: &syn::Ident, expression: &Expr) {
        if let Expr::Lit(literal) = peel(expression)
            && let syn::Lit::Str(text) = &literal.lit
        {
            self.0.push((ident.to_string(), text.value()));
        }
    }
}

impl<'ast> Visit<'ast> for ConstCollector {
    fn visit_item_const(&mut self, node: &'ast syn::ItemConst) {
        if !test_only(&node.attrs) {
            self.record(&node.ident, &node.expr);
        }
    }
    fn visit_item_mod(&mut self, node: &'ast syn::ItemMod) {
        if !test_only(&node.attrs) {
            syn::visit::visit_item_mod(self, node);
        }
    }
    fn visit_item_fn(&mut self, node: &'ast syn::ItemFn) {
        if !test_only(&node.attrs) {
            syn::visit::visit_item_fn(self, node);
        }
    }
    fn visit_item_impl(&mut self, node: &'ast syn::ItemImpl) {
        if !test_only(&node.attrs) {
            syn::visit::visit_item_impl(self, node);
        }
    }
    fn visit_impl_item_const(&mut self, node: &'ast syn::ImplItemConst) {
        if !test_only(&node.attrs) {
            self.record(&node.ident, &node.expr);
        }
    }
}

struct Scanner<'a> {
    krate: &'a str,
    file: &'a str,
    scope: Vec<String>,
    reads: Vec<Read>,
}

impl<'a> Scanner<'a> {
    fn scan(krate: &'a str, file: &'a str, tree: &syn::File) -> Vec<Read> {
        let mut scanner = Self {
            krate,
            file,
            scope: Vec::new(),
            reads: Vec::new(),
        };
        scanner.visit_file(tree);
        scanner.reads
    }

    fn hit(&self, name: &str, kind: Kind) -> Hit {
        Hit {
            name: name.to_owned(),
            kind,
            krate: self.krate.to_owned(),
            file: self.file.to_owned(),
            scope: if self.scope.is_empty() {
                "<file scope>".to_owned()
            } else {
                self.scope.join("::")
            },
        }
    }

    fn record(&mut self, name: &str, kind: Kind) {
        self.reads.push(Read::Direct(self.hit(name, kind)));
    }

    fn record_lookup(&mut self, call: &syn::ExprCall, kind: Kind) {
        let argument = call.args.first().map(peel);
        if let Some(Expr::Path(path)) = argument
            && let Some(ident) = last_segment(&path.path)
        {
            self.reads.push(Read::Constant(self.hit(&ident, kind)));
        } else if let Some(Expr::Lit(syn::ExprLit {
            lit: syn::Lit::Str(text),
            ..
        })) = argument
        {
            let name = text.value();
            if is_lattice_name(&name) {
                self.record(&name, kind);
            }
        } else if kind == Kind::Presence {
            self.record(UNRESOLVED_NAME, kind);
        }
    }

    /// Token-level fallback for macro bodies that do not parse as comma-separated
    /// expressions (`?x`, `%x` fields and similar).
    fn scan_tokens(&mut self, tokens: TokenStream) {
        let flat: Vec<TokenTree> = tokens.into_iter().collect();
        for (index, tree) in flat.iter().enumerate() {
            match tree {
                TokenTree::Group(group) => self.scan_tokens(group.stream()),
                TokenTree::Literal(literal) => {
                    if let Some(text) = string_literal(literal)
                        && is_lattice_name(&text)
                    {
                        self.record(&text, Kind::Literal);
                    }
                }
                TokenTree::Ident(ident) if ident == "var" || ident == "var_os" => {
                    let Some(TokenTree::Group(arguments)) = flat.get(index + 1) else {
                        continue;
                    };
                    let tail_is_presence = matches!(
                        (flat.get(index + 2), flat.get(index + 3)),
                        (Some(TokenTree::Punct(dot)), Some(TokenTree::Ident(method)))
                            if dot.as_char() == '.'
                                && PRESENCE_METHODS.iter().any(|name| method == name)
                    );
                    if !tail_is_presence {
                        continue;
                    }
                    let name = arguments.stream().into_iter().find_map(|tree| match tree {
                        TokenTree::Literal(literal) => string_literal(&literal),
                        _ => None,
                    });
                    match name {
                        Some(text) if is_lattice_name(&text) => {
                            self.record(&text, Kind::Presence);
                        }
                        Some(_) => {}
                        None => self.record(UNRESOLVED_NAME, Kind::Presence),
                    }
                }
                _ => {}
            }
        }
    }

    fn scoped<T>(&mut self, label: String, body: impl FnOnce(&mut Self) -> T) -> T {
        self.scope.push(label);
        let result = body(self);
        self.scope.pop();
        result
    }
}

impl<'ast> Visit<'ast> for Scanner<'_> {
    fn visit_item_mod(&mut self, node: &'ast syn::ItemMod) {
        if !test_only(&node.attrs) {
            self.scoped(format!("mod {}", node.ident), |this| {
                syn::visit::visit_item_mod(this, node)
            });
        }
    }
    fn visit_item_fn(&mut self, node: &'ast syn::ItemFn) {
        if !test_only(&node.attrs) {
            self.scoped(format!("fn {}", node.sig.ident), |this| {
                syn::visit::visit_item_fn(this, node)
            });
        }
    }
    fn visit_item_impl(&mut self, node: &'ast syn::ItemImpl) {
        if !test_only(&node.attrs) {
            let label = match &*node.self_ty {
                syn::Type::Path(path) => last_segment(&path.path).unwrap_or_default(),
                _ => "impl".to_string(),
            };
            self.scoped(format!("impl {label}"), |this| {
                syn::visit::visit_item_impl(this, node)
            });
        }
    }
    fn visit_impl_item_fn(&mut self, node: &'ast syn::ImplItemFn) {
        if !test_only(&node.attrs) {
            self.scoped(format!("fn {}", node.sig.ident), |this| {
                syn::visit::visit_impl_item_fn(this, node)
            });
        }
    }
    fn visit_trait_item_fn(&mut self, node: &'ast syn::TraitItemFn) {
        if !test_only(&node.attrs) {
            self.scoped(format!("fn {}", node.sig.ident), |this| {
                syn::visit::visit_trait_item_fn(this, node)
            });
        }
    }
    fn visit_item_const(&mut self, node: &'ast syn::ItemConst) {
        if !test_only(&node.attrs) {
            self.scoped(format!("const {}", node.ident), |this| {
                syn::visit::visit_item_const(this, node)
            });
        }
    }
    fn visit_impl_item_const(&mut self, node: &'ast syn::ImplItemConst) {
        if !test_only(&node.attrs) {
            self.scoped(format!("const {}", node.ident), |this| {
                syn::visit::visit_impl_item_const(this, node)
            });
        }
    }
    fn visit_item_static(&mut self, node: &'ast syn::ItemStatic) {
        if !test_only(&node.attrs) {
            self.scoped(format!("static {}", node.ident), |this| {
                syn::visit::visit_item_static(this, node)
            });
        }
    }
    fn visit_local(&mut self, node: &'ast syn::Local) {
        if !test_only(&node.attrs) {
            syn::visit::visit_local(self, node);
        }
    }
    fn visit_arm(&mut self, node: &'ast syn::Arm) {
        if !test_only(&node.attrs) {
            syn::visit::visit_arm(self, node);
        }
    }
    fn visit_attribute(&mut self, node: &'ast Attribute) {
        match &node.meta {
            Meta::List(list)
                if !node.path().is_ident("cfg") && !node.path().is_ident("cfg_attr") =>
            {
                self.scan_tokens(list.tokens.clone());
            }
            _ => syn::visit::visit_attribute(self, node),
        }
    }
    fn visit_lit_str(&mut self, node: &'ast syn::LitStr) {
        let text = node.value();
        if is_lattice_name(&text) {
            self.record(&text, Kind::Literal);
        }
    }
    fn visit_macro(&mut self, node: &'ast syn::Macro) {
        match node.parse_body_with(Punctuated::<Expr, Token![,]>::parse_terminated) {
            Ok(arguments) => {
                for argument in &arguments {
                    self.visit_expr(argument);
                }
            }
            Err(_) => self.scan_tokens(node.tokens.clone()),
        }
    }
    fn visit_expr_call(&mut self, node: &'ast syn::ExprCall) {
        if let Expr::Path(function) = peel(&node.func)
            && last_segment(&function.path).as_deref() == Some("env_switch_enabled")
        {
            self.record_lookup(node, Kind::Switch);
        } else if is_env_lookup(node) {
            self.record_lookup(node, Kind::Value);
        }
        syn::visit::visit_expr_call(self, node);
    }
    fn visit_expr_method_call(&mut self, node: &'ast syn::ExprMethodCall) {
        if PRESENCE_METHODS.iter().any(|name| node.method == name) {
            let mut receiver = peel(&node.receiver);
            if let Expr::MethodCall(inner) = receiver
                && inner.method == "ok"
            {
                receiver = peel(&inner.receiver);
            }
            if let Some(call) = env_lookup_call(receiver) {
                self.record_lookup(call, Kind::Presence);
            }
        }
        syn::visit::visit_expr_method_call(self, node);
    }
    fn visit_expr_let(&mut self, node: &'ast syn::ExprLet) {
        if let syn::Pat::TupleStruct(pattern) = &*node.pat
            && matches!(last_segment(&pattern.path).as_deref(), Some("Some" | "Ok"))
            && pattern.elems.len() == 1
            && matches!(pattern.elems[0], syn::Pat::Wild(_))
            && let Some(call) = env_lookup_call(&node.expr)
        {
            self.record_lookup(call, Kind::Presence);
        }
        syn::visit::visit_expr_let(self, node);
    }
}

// Constants can be defined in a different crate. Resolve only after joining all scans.
fn resolve(reads: Vec<Read>, constants: &BTreeMap<String, BTreeSet<String>>) -> Vec<Hit> {
    let mut hits = Vec::new();
    for read in reads {
        match read {
            Read::Direct(hit) => hits.push(hit),
            Read::Constant(hit) => match constants.get(&hit.name) {
                Some(names) => {
                    for name in names.iter().filter(|name| is_lattice_name(name)) {
                        hits.push(Hit {
                            name: name.clone(),
                            ..hit.clone()
                        });
                    }
                }
                None if hit.kind == Kind::Presence => hits.push(Hit {
                    name: UNRESOLVED_NAME.to_owned(),
                    ..hit
                }),
                None => {}
            },
        }
    }
    hits
}

struct Population {
    hits: Vec<Hit>,
    non_test_files: usize,
    test_only_files: usize,
}

fn crate_roots(crate_dir: &Path) -> Vec<PathBuf> {
    let src = crate_dir.join("src");
    let mut roots = Vec::new();
    for name in ["lib.rs", "main.rs"] {
        if src.join(name).is_file() {
            roots.push(src.join(name));
        }
    }
    let bin = src.join("bin");
    if bin.is_dir() {
        let mut entries: Vec<_> = std::fs::read_dir(&bin)
            .expect("read src/bin")
            .map(|entry| entry.expect("read src/bin entry").path())
            .collect();
        entries.sort();
        for path in entries {
            if path.is_dir() {
                if path.join("main.rs").is_file() {
                    roots.push(path.join("main.rs"));
                }
            } else if path.extension().is_some_and(|ext| ext == "rs") {
                roots.push(path);
            }
        }
    }
    roots
}

fn closures(
    crate_dir: &Path,
    roots: &[PathBuf],
) -> (BTreeMap<PathBuf, syn::File>, BTreeSet<PathBuf>) {
    let mut non_test = BTreeMap::new();
    let mut with_tests = BTreeSet::new();
    for root in roots {
        for source in module_source_symbolic_closure(crate_dir, root, &mut non_test)
            .unwrap_or_else(|reason| panic!("module closure for {}: {reason}", root.display()))
        {
            if source
                .external_cfg
                .satisfiable_with_test(Some(true))
                .unwrap_or_else(|reason| {
                    panic!("classify module {}: {reason}", source.path.display())
                })
            {
                with_tests.insert(source.path);
            }
        }
    }
    (non_test, with_tests)
}

fn scan_population_under(crates_dir: &Path) -> Population {
    let folders = |dir: &Path| -> Vec<PathBuf> {
        std::fs::read_dir(dir)
            .expect("read crate directories")
            .map(|entry| entry.expect("crate directory entry").path())
            .filter(|path| path.is_dir())
            .collect()
    };
    let models = folders(&crates_dir.join("models"));
    // A model can have a second crate inside its folder, such as crates/models/bert/encoder.
    let inner = models.iter().flat_map(|dir| folders(dir));
    let mut crate_dirs: Vec<_> = folders(crates_dir)
        .into_iter()
        .chain(inner)
        .chain(models.iter().cloned())
        .filter(|path| path.join("src").is_dir())
        .collect();
    crate_dirs.sort();

    // Keep syn trees local to a worker. An indexed collect preserves crate and file order.
    let scan = |crate_dir: PathBuf| {
        let krate = crate_dir
            .strip_prefix(crates_dir)
            .expect("crate directory under crates/")
            .to_string_lossy()
            .replace('\\', "/");
        let roots = crate_roots(&crate_dir);
        let canonical_crate = crate_dir.canonicalize().expect("resolve crate directory");
        let (non_test, mut with_tests) = closures(&canonical_crate, &roots);
        with_tests.retain(|path| !non_test.contains_key(path));
        let orphans: BTreeSet<_> = rust_sources_under(&canonical_crate.join("src"))
            .into_iter()
            .map(|path| path.canonicalize().expect("resolve source path"))
            .filter(|path| !non_test.contains_key(path) && !with_tests.contains(path))
            .collect();
        assert!(
            orphans.is_empty(),
            "{krate}: source files reachable from no crate root in either cfg(test) setting, \
             so this guard cannot classify them: {orphans:?}"
        );
        let mut constants = ConstCollector::default();
        let mut reads = Vec::new();
        let count = non_test.len();
        for (path, tree) in non_test {
            let relative = path
                .strip_prefix(&canonical_crate)
                .unwrap_or(&path)
                .to_string_lossy();
            constants.visit_file(&tree);
            if !test_only(&tree.attrs) {
                reads.extend(Scanner::scan(&krate, &relative, &tree));
            }
        }
        (constants, reads, count, with_tests.len())
    };
    let scans: Vec<_> = crate_dirs.into_par_iter().map(scan).collect();

    let mut constants = BTreeMap::<_, BTreeSet<_>>::new();
    let mut reads = Vec::new();
    let mut non_test_files = 0;
    let mut test_only_files = 0;
    for (local, found, production, tests) in scans {
        for (ident, value) in local.0 {
            constants.entry(ident).or_default().insert(value);
        }
        reads.extend(found);
        non_test_files += production;
        test_only_files += tests;
    }
    Population {
        hits: resolve(reads, &constants),
        non_test_files,
        test_only_files,
    }
}

/// Both checks share one snapshot of the workspace.
fn scan_population() -> &'static Population {
    static POPULATION: std::sync::OnceLock<Population> = std::sync::OnceLock::new();
    POPULATION.get_or_init(|| scan_population_under(&workspace_root().join("crates")))
}

fn config_rows() -> Vec<String> {
    let inference = Path::new(env!("CARGO_MANIFEST_DIR"));
    config_rows_at(
        &inference.join("CONFIG.md"),
        &inference.join("../serve/CONFIG.md"),
    )
    .unwrap_or_else(|reason| panic!("{reason}"))
}

fn config_rows_at(inference: &Path, serve: &Path) -> Result<Vec<String>, String> {
    let mut paths = vec![inference];
    if serve
        .try_exists()
        .map_err(|reason| format!("inspect {}: {reason}", serve.display()))?
    {
        paths.push(serve);
    }
    let mut rows = Vec::new();
    let mut owners = BTreeMap::new();
    for path in paths {
        let text = std::fs::read_to_string(path)
            .map_err(|reason| format!("read {}: {reason}", path.display()))?;
        for line in text.lines() {
            let Some(rest) = line.trim_start().strip_prefix('|') else {
                continue;
            };
            let first = rest.split('|').next().unwrap_or("").trim();
            if let Some(name) = first
                .strip_prefix('`')
                .and_then(|inner| inner.strip_suffix('`'))
                && is_lattice_name(name)
            {
                if let Some(previous) = owners.insert(name.to_string(), path) {
                    return Err(format!(
                        "{name} is listed twice in CONFIG.md tables: {} and {}",
                        previous.display(),
                        path.display()
                    ));
                }
                rows.push(name.to_string());
            }
        }
    }
    Ok(rows)
}

fn config_table_agrees(source: &BTreeSet<String>, rows: &BTreeSet<String>) -> Result<(), String> {
    let missing: Vec<&String> = source.difference(rows).collect();
    let stale: Vec<&String> = rows.difference(source).collect();
    if missing.is_empty() && stale.is_empty() {
        Ok(())
    } else {
        Err(format!(
            "inference/serve CONFIG.md tables and the non-test source disagree.\n  read by source but no row: {missing:?}\n  \
             row but read by no non-test source: {stale:?}"
        ))
    }
}

fn names_of(hits: &[Hit]) -> BTreeSet<String> {
    hits.iter()
        .map(|hit| hit.name.clone())
        .filter(|name| name != UNRESOLVED_NAME)
        .collect()
}

/// Names a healthy scan must find. A scan that lost its discovery (an empty closure, a
/// parser that stopped matching) would otherwise find nothing and pass.
const ANCHORS: &[(&str, &str, Kind)] = &[
    ("LATTICE_NO_GPU", "models/qwen3-embedding", Kind::Switch),
    ("LATTICE_OFFLINE", "model-io", Kind::Switch),
    ("LATTICE_MODEL_CACHE", "embed", Kind::Value),
    ("LATTICE_MODEL_CACHE", "inference", Kind::Value),
    ("LATTICE_MODEL_CACHE", "model-io", Kind::Value),
    ("LATTICE_MODEL_CACHE", "tune", Kind::Value),
    ("LATTICE_EMBED_DIM", "embed", Kind::Value),
];

fn assert_population(population: &Population) {
    let names = names_of(&population.hits);
    println!(
        "env_var_contract: {} non-test source files, {} test-only files, {} hits, {} distinct LATTICE_* names \
         ({} switch, {} value, {} presence, {} literal-only)",
        population.non_test_files,
        population.test_only_files,
        population.hits.len(),
        names.len(),
        names_with(population, Kind::Switch).len(),
        names_with(population, Kind::Value).len(),
        names_with(population, Kind::Presence).len(),
        names
            .iter()
            .filter(|name| {
                !population
                    .hits
                    .iter()
                    .any(|hit| &hit.name == *name && hit.kind != Kind::Literal)
            })
            .count(),
    );
    assert!(
        population.non_test_files >= 100,
        "found only {} non-test source files; discovery is broken",
        population.non_test_files
    );
    assert!(
        names.len() >= 30,
        "found only {} LATTICE_* names; discovery is broken",
        names.len()
    );
    for (name, krate, kind) in ANCHORS {
        assert!(
            population
                .hits
                .iter()
                .any(|hit| hit.name == *name && hit.krate == *krate && hit.kind == *kind),
            "anchor {name} ({kind:?}) not found in crate {krate}; discovery is broken"
        );
    }
}

fn names_with(population: &Population, kind: Kind) -> BTreeSet<String> {
    population
        .hits
        .iter()
        .filter(|hit| hit.kind == kind)
        .map(|hit| hit.name.clone())
        .collect()
}

#[test]
fn lattice_variables_are_not_read_by_presence() {
    let population = scan_population();
    assert_population(population);

    let allowed: BTreeSet<&str> = PRESENCE_ALLOWLIST.iter().map(|(name, _)| *name).collect();
    for (name, reason) in PRESENCE_ALLOWLIST {
        assert!(
            is_lattice_name(name) && !reason.is_empty(),
            "allowlist entry {name}"
        );
    }
    let offenders: Vec<String> = population
        .hits
        .iter()
        .filter(|hit| hit.kind == Kind::Presence && !allowed.contains(hit.name.as_str()))
        .map(|hit| {
            format!(
                "{} read by presence in crates/{}/{} ({})",
                hit.name, hit.krate, hit.file, hit.scope
            )
        })
        .collect();
    assert!(
        offenders.is_empty(),
        "LATTICE_* variables read by presence (NAME=0 would enable them); read them through \
         `env_switch_enabled`, or allowlist the name with a reason:\n  {}",
        offenders.join("\n  ")
    );
}

#[test]
fn config_table_lists_exactly_the_variables_the_source_reads() {
    let population = scan_population();
    assert_population(population);

    let rows = config_rows();
    let row_set: BTreeSet<String> = rows.iter().cloned().collect();
    let source = names_of(&population.hits);
    println!(
        "env_var_contract: CONFIG.md has {} variable rows ({} distinct); source names {}",
        rows.len(),
        row_set.len(),
        source.len()
    );
    assert!(
        rows.len() >= 30,
        "parsed only {} CONFIG.md rows; table parse is broken",
        rows.len()
    );
    assert_eq!(
        rows.len(),
        row_set.len(),
        "CONFIG.md has a variable listed twice"
    );

    config_table_agrees(&source, &row_set).unwrap_or_else(|reason| panic!("{reason}"));
}

#[test]
fn config_rows_union_accepts_optional_serve_table() {
    let fixture = tempfile::tempdir().expect("config table fixture");
    let inference = fixture.path().join("inference/CONFIG.md");
    let serve = fixture.path().join("serve/CONFIG.md");
    std::fs::create_dir_all(inference.parent().expect("inference parent"))
        .expect("fixture inference");
    std::fs::write(&inference, "| `LATTICE_INFERENCE_ONLY` | value |\n").expect("inference table");
    assert_eq!(
        config_rows_at(&inference, &serve).expect("optional serve"),
        vec!["LATTICE_INFERENCE_ONLY"]
    );
    std::fs::create_dir_all(serve.parent().expect("serve parent")).expect("fixture serve");
    std::fs::write(&serve, "| `LATTICE_SERVE_ONLY` | value |\n").expect("serve table");
    assert_eq!(
        config_rows_at(&inference, &serve).expect("union"),
        vec!["LATTICE_INFERENCE_ONLY", "LATTICE_SERVE_ONLY"]
    );
    std::fs::write(&serve, [0xff]).expect("invalid UTF-8 table");
    assert!(
        config_rows_at(&inference, &serve).is_err(),
        "an unreadable table is not absent"
    );
    std::fs::remove_file(&serve).expect("remove fixture table");
    std::fs::create_dir(&serve).expect("directory in place of table");
    assert!(
        config_rows_at(&inference, &serve).is_err(),
        "a table directory is not absent"
    );
}

#[test]
fn config_rows_union_rejects_duplicate_names_across_tables() {
    let fixture = tempfile::tempdir().expect("config table fixture");
    let inference = fixture.path().join("inference/CONFIG.md");
    let serve = fixture.path().join("serve/CONFIG.md");
    for path in [&inference, &serve] {
        std::fs::create_dir_all(path.parent().expect("table parent"))
            .expect("fixture table directory");
        std::fs::write(path, "| `LATTICE_DUPLICATE` | value |\n").expect("duplicate table");
    }
    let reason = config_rows_at(&inference, &serve).expect_err("cross-table duplicate must fail");
    assert!(
        reason.contains("LATTICE_DUPLICATE") && reason.contains("listed twice"),
        "{reason}"
    );
    assert!(
        reason.contains("inference/CONFIG.md") && reason.contains("serve/CONFIG.md"),
        "{reason}"
    );
}

#[test]
fn config_rows_union_rejects_duplicate_names_within_one_table() {
    let fixture = tempfile::tempdir().expect("config table fixture");
    let inference = fixture.path().join("CONFIG.md");
    std::fs::write(
        &inference,
        "| `LATTICE_DUPLICATE` | value |\n| `LATTICE_DUPLICATE` | value |\n",
    )
    .expect("duplicate table");
    assert!(
        config_rows_at(&inference, &fixture.path().join("absent/CONFIG.md"))
            .expect_err("same-table duplicate must fail")
            .contains("listed twice")
    );
}

#[test]
fn config_table_rejects_missing_variable_read_only_in_other_crate() {
    let fixture = tempfile::tempdir().expect("other-crate variable fixture");
    let source_path = fixture.path().join("embed/src/lib.rs");
    std::fs::create_dir_all(source_path.parent().expect("source parent"))
        .expect("fixture source directory");
    std::fs::write(
        source_path,
        r#"pub fn read() {
            let _ = std::env::var("LATTICE_OTHER_CRATE_ONLY");
            let _ = std::env::var(KEY).is_ok();
            let _ = std::env::var(OTHER).is_err();
            let _ = std::env::var(UNKNOWN).is_ok();
        }"#,
    )
    .expect("other-crate source");
    let definitions = fixture.path().join("models/shared/src");
    std::fs::create_dir_all(&definitions).expect("shared crate");
    std::fs::write(
        definitions.join("lib.rs"),
        r#"const KEY: &str = "LATTICE_OTHER_CRATE_ONLY"; const OTHER: &str = "HOME";"#,
    )
    .expect("constant source");
    let population = scan_population_under(fixture.path());
    let hits = &population.hits;
    assert_eq!(population.non_test_files, 2);
    assert_eq!(hits.last().map(|h| h.krate.as_str()), Some("models/shared"));
    assert_eq!(
        hits.iter()
            .filter(|h| h.kind == Kind::Presence)
            .map(|h| h.name.as_str())
            .collect::<Vec<_>>(),
        ["LATTICE_OTHER_CRATE_ONLY", UNRESOLVED_NAME]
    );
    assert!(hits.iter().any(|hit| hit.name == "LATTICE_OTHER_CRATE_ONLY"
        && hit.krate == "embed"
        && hit.kind == Kind::Value));
    let names = names_of(hits);
    let reason = config_table_agrees(&names, &BTreeSet::new())
        .expect_err("other-crate variable needs a row");
    assert!(
        reason.contains("read by source but no row: [\"LATTICE_OTHER_CRATE_ONLY\"]"),
        "{reason}"
    );
    assert!(
        config_table_agrees(&names, &names).is_ok(),
        "the documented negative twin must be accepted"
    );
    let reason = config_table_agrees(&BTreeSet::new(), &names)
        .expect_err("an unread table name must remain stale");
    assert!(
        reason.contains("row but read by no non-test source: [\"LATTICE_OTHER_CRATE_ONLY\"]"),
        "{reason}"
    );
}

#[test]
fn symbolic_module_closure_covers_non_metal_test_and_production_reads() {
    let fixture = tempfile::tempdir().expect("fixture");
    let src = fixture.path().join("src");
    std::fs::create_dir_all(&src).expect("source directory");
    let root = src.join("lib.rs");
    std::fs::write(
        &root,
        "#[cfg(all(test, not(all(target_os = \"macos\", feature = \"metal-gpu\"))))] mod stub_tests;\n\
         #[cfg(test)] #[path = \"cpu_only.rs\"] mod alias;\n\
         #[cfg(not(feature = \"metal-gpu\"))] mod cpu_only;\n",
    )
    .expect("root");
    let stub = src.join("stub_tests.rs");
    let cpu = src.join("cpu_only.rs");
    std::fs::write(&stub, "fn test_helper() {}\n").expect("test module");
    std::fs::write(
        &cpu,
        "pub fn read() { let _ = std::env::var(\"LATTICE_CPU_FIXTURE\"); }\n",
    )
    .expect("production module");
    let root = root.canonicalize().expect("canonical root");
    let stub = stub.canonicalize().expect("canonical stub");
    let cpu = cpu.canonicalize().expect("canonical cpu");
    let (non_test, with_tests) = closures(fixture.path(), std::slice::from_ref(&root));
    assert_eq!(non_test.len(), 2);
    assert!(non_test.contains_key(&root) && non_test.contains_key(&cpu));
    assert_eq!(with_tests, BTreeSet::from([root, cpu.clone(), stub]));
    assert!(rust_sources_under(&src).into_iter().all(|p| {
        let path = p.canonicalize().expect("canonical source");
        non_test.contains_key(&path) || with_tests.contains(&path)
    }));
    let hits = resolve(
        Scanner::scan("fixture", "src/cpu_only.rs", &non_test[&cpu]),
        &BTreeMap::new(),
    );
    assert!(
        hits.iter()
            .any(|hit| hit.name == "LATTICE_CPU_FIXTURE" && hit.kind == Kind::Value)
    );
}

#[test]
fn inline_non_metal_test_cfg_is_not_scanned_as_production() {
    let tree = syn::parse_file(
        r#"
        #[cfg(all(test, not(feature = "metal-gpu")))]
        mod tests { fn read() { let _ = std::env::var("LATTICE_TEST_FIXTURE"); } }
        #[cfg(not(feature = "metal-gpu"))]
        fn read() { let _ = std::env::var("LATTICE_CPU_FIXTURE"); }
        "#,
    )
    .expect("fixture syntax");
    let hits = resolve(
        Scanner::scan("fixture", "src/lib.rs", &tree),
        &BTreeMap::new(),
    );
    assert!(hits.iter().any(|hit| hit.name == "LATTICE_CPU_FIXTURE"));
    assert!(!hits.iter().any(|hit| hit.name == "LATTICE_TEST_FIXTURE"));
}
