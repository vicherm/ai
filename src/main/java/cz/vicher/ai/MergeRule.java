package cz.vicher.ai;

/**
 * A single BPE merge rule.
 * <p>
 * In tokenizer.json the rule is stored as a string "piece1 piece2" where the
 * ASCII space is the separator between the two sub-tokens. Merging them produces
 * the token {@code piece1 + piece2} (no space). The {@code rank} is the 0-based
 * position in the merges array — lower rank means the merge is applied first.
 */
public record MergeRule(
        int rank,
        String piece1,
        String piece2
) {
    public String result() {
        return piece1 + piece2;
    }
}

