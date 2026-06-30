package cz.vicher.ai;

import java.nio.file.Path;
import java.util.List;

public record TokenizerJsonInfo(
        Path path,
        long fileSize,
        String modelType,
        int vocabSize,
        int mergesCount,
        int addedTokensCount,
        int specialAddedTokensCount,
        String normalizerType,
        String preTokenizerType,
        String postProcessorType,
        String decoderType,
        List<VocabularyItem> vocabulary,
        List<MergeRule> merges
) {
}
