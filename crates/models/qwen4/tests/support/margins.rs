//! Fixed sample, including every tie. The observer only runs on the thread being measured.

use std::cell::RefCell;

use super::metal_decoder::reference;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Kind {
    Groups,
    Experts,
}

struct Row {
    kind: Kind,
    scores: Vec<f32>,
    keep: usize,
}

thread_local! {
    static ROWS: RefCell<Option<Vec<Row>>> = const { RefCell::new(None) };
}

pub(super) fn observe(kind: Kind, scores: &[f32], keep: usize) {
    // There is no cutoff until at least one candidate is left out.
    if scores.len() > keep {
        ROWS.with_borrow_mut(|capture| {
            if let Some(rows) = capture {
                rows.push(Row {
                    kind,
                    scores: scores.to_vec(),
                    keep,
                });
            }
        });
    }
}

impl Row {
    fn gap(&self, kind: Kind, selected: &[usize], candidates: usize) -> f64 {
        assert_eq!(self.kind, kind);
        assert_eq!(self.scores.len(), candidates);
        assert_eq!(self.keep, selected.len());
        assert!(self.scores.iter().all(|s| s.is_finite()));
        let mut ids: Vec<_> = (0..candidates).collect();
        ids.sort_by(|&i, &j| self.scores[j].partial_cmp(&self.scores[i]).unwrap());
        let first_out = self.scores[ids[self.keep]];
        ids.truncate(self.keep);
        let last_in = self.scores[ids[self.keep - 1]];
        if kind == Kind::Groups {
            ids.sort_unstable();
        }
        assert_eq!(ids.as_slice(), selected);
        f64::from(last_in) - f64::from(first_out)
    }
}

fn report(label: &str, rows: &[(f64, usize, usize)], expected: usize) {
    assert_eq!(rows.len(), expected);
    let ties = rows.iter().filter(|row| row.0 == 0.0).count();
    let (gap, position, layer) = rows.iter().min_by(|a, b| a.0.total_cmp(&b.0)).unwrap();
    eprintln!(
        "{label} cutoffs={expected} ties={ties} min_gap={gap:e} position={position} layer={layer}"
    );
}

#[test]
fn all_group_and_router_cutoffs_match_the_decoder() {
    assert!(ROWS.replace(Some(Vec::new())).is_none());
    let run = reference();
    let mut rows = ROWS.take().unwrap().into_iter();
    assert_eq!(run.steps.len(), 40);
    assert_eq!(run.weights.q4.len(), 58);
    let text = &run.config.text;
    let mut groups = Vec::new();
    let mut routers = Vec::new();
    for (i, (_, step)) in run.steps.iter().enumerate() {
        let full = (i + 1) / text.sparse_attention.group_size;
        for (layer, choice) in step.choices.iter().enumerate() {
            if let Some(ids) = &choice.groups
                && full > ids.len()
            {
                let gap = rows.next().unwrap().gap(Kind::Groups, ids, full);
                groups.push((gap, i, layer));
            }
            let gap =
                rows.next()
                    .unwrap()
                    .gap(Kind::Experts, &choice.experts, text.moe.num_experts);
            routers.push((gap, i, layer));
        }
    }
    assert!(rows.next().is_none());
    report("group", &groups, 58);
    report("expert", &routers, 160);
}

#[test]
fn ties_and_one_ulp_both_count_at_the_boundary() {
    let x = f32::from_bits(1.0f32.to_bits() + 1);
    assert!(ROWS.replace(Some(Vec::new())).is_none());
    observe(Kind::Groups, &[1.0, 2.0], 2);
    observe(Kind::Groups, &[0.0, -0.0, 1.0], 2);
    observe(Kind::Experts, &[1.0, x, 2.0], 2);
    let rows = ROWS.take().unwrap();
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0].gap(Kind::Groups, &[0, 2], 3), 0.0);
    assert_eq!(
        rows[1].gap(Kind::Experts, &[2, 1], 3),
        f64::from(f32::EPSILON)
    );
}
