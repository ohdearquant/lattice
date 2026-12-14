#!/usr/bin/env bash
# Tab-separated controls: source path, unique literal, replacement (empty deletes), Suite/testMethod.
set -euo pipefail

fail() { echo "$*" >&2; exit 1; }
[[ $# == 1 && -f "$1" && ! -L "$1" ]] || fail "usage: $0 controls.tsv"
work=$(mktemp -d)
active=
digest() { shasum -a 256 < "$1"; }
restore() {
    [[ -n "$active" ]] || return 0
    cat "$work/original" > "$active" || return 1
    [[ "$(digest "$active")" == "$sha" ]] || fail "restore failed for $active"
    active=
}
trap 'restore && rm -rf "$work"' EXIT
trap 'exit 1' HUP INT TERM

tab=$'\t'
fields="^([^$tab]+)$tab([^$tab]+)$tab([^$tab]*)$tab([A-Za-z_][A-Za-z_0-9]*/test[A-Za-z_0-9]+)$"
count=0
filter=
while IFS= read -r row || [[ -n "$row" ]]; do
    [[ -n "$row" && "$row" != '#'* ]] || continue
    ((++count))
    [[ "$row" =~ $fields ]] || fail "arm $count: invalid control"
    paths[count]="${BASH_REMATCH[1]}"
    old[count]="${BASH_REMATCH[2]}"
    new[count]="${BASH_REMATCH[3]}"
    tests[count]="${BASH_REMATCH[4]}"
    filter="${filter:+$filter|}${tests[count]}"
done < "$1"
((count > 0)) || fail "no controls in $1"

flags=(-c release --package-path apps/macos --disable-automatic-resolution)
build_tests=(swift build "${flags[@]}" --build-tests -Xswiftc -enable-testing)
run_tests=(swift test "${flags[@]}" --skip-build --filter)
"${build_tests[@]}"
"${run_tests[@]}" "$filter" > "$work/base" 2>&1 || { cat "$work/base"; fail "baseline failed"; }
for test in "${tests[@]}"; do
    grep -Eq "^Test Case '-\[([[:alnum:]_]+[.])?${test%/*} ${test#*/}]' passed " "$work/base" ||
        fail "baseline did not pass $test"
done

refused=0
status=0
for ((i = 1; i <= count; i++)); do
    file="${paths[i]}"
    test="${tests[i]}"
    label="arm $i $file $test"
    [[ "$file" != /* && "/$file/" != */../* && -f "./$file" && ! -L "./$file" ]] || fail "$label: invalid path"
    parent=$(cd -P "$(dirname "./$file")" && pwd -P)
    [[ "$parent/" == "$(pwd -P)/"* ]] || fail "$label: outside checkout"

    cp "./$file" "$work/original"
    sha=$(digest "$work/original")
    from="${old[i]}"
    # Byte offsets preserve all other text, including the final newline if present.
    hit=$(LC_ALL=C LITERAL="$from" awk '
        BEGIN { old = ENVIRON["LITERAL"] }
        {
            pos = index($0, old)
            if (pos) {
                if (line || index(substr($0, pos + 1), old)) { line = 0; exit }
                line = NR
                before = bytes + pos - 1
            }
            bytes += length($0) + 1
        }
        END { if (line) print line, before, before + length(old) + 1 }
    ' "$work/original")
    if [[ -z "$hit" ]]; then
        echo "$label: REFUSED (expected exactly one match)"
        ((++refused))
        status=1
        continue
    fi
    read -r line before after <<< "$hit"
    printf '%s:%s %s\n' "$file" "$line" "$from"
    active="./$file"
    {
        if ((before > 0)); then head -c "$before" "$work/original"; fi
        printf '%s' "${new[i]}"
        tail -c "+$after" "$work/original"
    } > "$active"
    "${build_tests[@]}" || fail "$label: build failed"
    if ! "${run_tests[@]}" "$test" > "$work/test" 2>&1 &&
        assertion=$(grep -Em1 ": error: -\[([[:alnum:]_]+[.])?${test%/*} ${test#*/}] : (XCT(Assert[[:alnum:]]*|Unwrap|Fail) failed([: ]|$)|failed - )" "$work/test"); then
        printf '%s\n' "$assertion"
        result=KILLED
    else
        cat "$work/test"
        status=1
        result=SURVIVED
    fi
    restore
    echo "$label: $result"
done
summary="Studio regression controls: $refused of $count arms refused."
echo "$summary"
if [[ -n "${GITHUB_STEP_SUMMARY:-}" ]]; then echo "$summary" >> "$GITHUB_STEP_SUMMARY"; fi
exit "$status"
