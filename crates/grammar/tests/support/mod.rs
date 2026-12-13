use lattice_grammar::pda::{CompiledGrammar, GrammarState, StepResult, advance_byte};

/// Accept the complete input, including a check that the final state is complete.
pub fn full_accept(grammar: &CompiledGrammar, input: &[u8]) -> bool {
    let mut state = GrammarState::initial();
    for &byte in input {
        if advance_byte(&mut state, grammar, byte) != StepResult::Accepted {
            return false;
        }
    }
    state.is_complete()
}
