use super::*;

fn place(buffer: &Buffer, bytes: usize) -> At<'_> {
    At {
        buffer,
        offset: bytes as u64,
    }
}

#[test]
fn history_groups_match_separate_dispatches_in_both_formats() {
    let _gpu = gpu_test_lock();
    let Some(gpu) = Gpu::new(msl::CHOSEN_ATTENTION) else {
        return;
    };
    let mut random = Random(0x726f_7065);
    for format in FORMATS {
        let a = kernels(&gpu, format);
        let bytes = format.bytes();
        for (groups, rows, heads, width, pairs) in [
            (1, 1, 1, 4, 0),
            (1, 4, 1, 12, 3),
            (2, 1, 3, 12, 5),
            (3, 4, 2, 32, 16),
            (8, 1, 8, 128, 32),
            (9, 5, 2, 36, 11),
            (17, 4, 1, 128, 32),
            (256, 4, 1, 64, 32),
            (1024, 1, 2, 256, 128),
            (3, 1, 1, 512, 256),
        ] {
            let stride = width + 3;
            let row_stride = heads * stride + 7;
            let layout = HeadLayout {
                heads,
                stride,
                rows,
                row_stride,
            };
            let weight = gpu.buffer(&random.grid(width, 0.002));
            let norm = HeadNorm::new(&weight, width, 1e-6).unwrap();
            let x = gpu.buffer(&random.grid(3 + groups * rows * row_stride, 1.0 / 32.0));
            let turns = rotation(&mut random, 1 + (groups * rows * pairs).max(1));
            let table = gpu.buffer(&turns);
            let rotations = HistoryRotations {
                table: place(&table, 8),
                pairs,
                groups,
            };
            let blank = vec![2.0; 8 + groups * heads * width];
            let old = history(&gpu, format, &blank);
            let new = history(&gpu, format, &blank);
            let run = |enc: &ComputeCommandEncoderRef| -> Result<(), InferenceError> {
                for group in 0..groups {
                    let row = group * rows;
                    let start = 1 + row * pairs;
                    a.encode_heads_to_history(
                        enc,
                        &norm,
                        place(&x, (3 + row * row_stride) * 4),
                        layout,
                        &turns[start..start + pairs],
                        place(&old, (4 + group * heads * width) * bytes),
                    )?;
                }
                a.encode_history_rows(
                    enc,
                    &norm,
                    place(&x, 12),
                    layout,
                    rotations,
                    place(&new, 4 * bytes),
                )
            };
            let mut status = Ok(());
            gpu.run(|enc| status = run(enc));
            status.unwrap();
            let expected = bits(&floats(&old));
            let actual = bits(&floats(&new));
            assert_eq!(actual.len(), expected.len());
            if let Some(i) = expected.iter().zip(&actual).position(|(x, y)| x != y) {
                panic!("history bytes {format:?} groups={groups} rows={rows} word {i}");
            }
            let decoded = from_history(&new, format);
            let end = decoded.len() - 4;
            assert_eq!(decoded[..4], [2.0; 4]);
            assert_eq!(decoded[end..], [2.0; 4]);
            for head in decoded[4..end].chunks_exact(width) {
                assert!(head.iter().all(|v| v.is_finite()) && head.iter().any(|v| *v != 2.0));
            }
            println!(
                "@@history {format:?} groups={groups} rows={rows} heads={heads} width={width} pairs={pairs}"
            );
        }
    }
}

#[test]
fn history_groups_validate_the_entire_access_before_dispatch() {
    let _gpu = gpu_test_lock();
    let Some(gpu) = Gpu::new(msl::CHOSEN_ATTENTION) else {
        return;
    };
    let words = |count| gpu.buffer(&vec![0.0f32; count]);
    let (weight, x, table, out, large) = (words(32), words(48), words(48), words(24), words(128));
    let norm = HeadNorm::new(&weight, 8, 1e-6).unwrap();
    let layout = HeadLayout {
        heads: 1,
        stride: 8,
        rows: 2,
        row_stride: 8,
    };
    let r = HistoryRotations {
        table: (&table).into(),
        pairs: 4,
        groups: 3,
    };
    let (i, o) = ((&x).into(), (&out).into());
    for format in FORMATS {
        let a = kernels(&gpu, format);
        // Even a regression must not submit the deliberately malformed commands.
        let queue = crate::command_queue(&gpu.device).unwrap();
        let cmd = queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        let run = |x, l, r, y| a.encode_history_rows(enc, &norm, x, l, r, y).is_ok();
        let turns = |table, pairs, groups| HistoryRotations {
            table,
            pairs,
            groups,
        };
        let mean = |rows, row_stride| HeadLayout {
            rows,
            row_stride,
            ..layout
        };
        let shared = turns((&large).into(), 4, 3);
        let half = turns(place(&large, 4), 4, 3);
        let short = turns(place(&table, 8), 4, 3);
        let last = place(&out, 4 + 96 - 24 * format.bytes());
        let batch = |pairs, groups| run(i, layout, turns(shared.table, pairs, groups), o);
        let checks = [
            ("valid", run(i, layout, r, o)),
            ("disjoint", run(i, layout, shared, place(&large, 192))),
            ("last input", !run(place(&x, 4), layout, r, o)),
            ("last pair", !run(i, layout, short, o)),
            ("last output", !run(i, layout, r, last)),
            ("half pair", !run(i, layout, half, o)),
            ("table overlap", !run(i, layout, shared, place(&large, 188))),
            ("input overlap", !run(i, layout, r, i)),
            ("norm overlap", !run(i, layout, r, (&weight).into())),
            ("too many pairs", !batch(5, 3)),
            ("empty", !batch(4, 0)),
            ("empty mean", !run(i, mean(0, 8), r, o)),
            ("zero stride", !run(i, mean(2, 0), r, o)),
            ("row count overflow", !batch(4, usize::MAX)),
            ("stride overflow", !run(i, mean(2, usize::MAX), r, o)),
            ("pair count overflow", !batch(usize::MAX, 3)),
        ];
        enc.end_encoding();
        for (name, ok) in checks {
            assert!(ok, "history bound {name} {format:?}");
        }
        println!("@@limits {format:?} checked={}", checks.len());
    }
}
