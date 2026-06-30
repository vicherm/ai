package cz.vicher.ai;

import java.nio.file.Path;

public record TokenizerConfigInfo(
        Path path,
        long fileSize,
        String tokenizerClass,
        Long modelMaxLength,
        String bosToken,
        String eosToken,
        String padToken,
        String unkToken,
        String paddingSide,
        String truncationSide
) {
}

