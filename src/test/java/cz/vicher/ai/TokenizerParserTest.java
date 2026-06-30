package cz.vicher.ai;

import org.junit.jupiter.api.Test;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;

class TokenizerParserTest {
    @Test
    void parsesTokenizerJsonAndConfig() throws IOException {
        Path dir = Files.createTempDirectory("tokenizer-test");
        Path tokenizerJsonPath = dir.resolve("tokenizer.json");
        Path tokenizerConfigPath = dir.resolve("tokenizer_config.json");

        String tokenizerJson = "{" +
                "\"model\":{\"type\":\"BPE\",\"vocab\":{\"b\":1,\"a\":0},\"merges\":[\"a b\"]}," +
                "\"added_tokens\":[{\"id\":2,\"content\":\"<pad>\",\"special\":true}]," +
                "\"normalizer\":{\"type\":\"NFC\"}," +
                "\"pre_tokenizer\":{\"type\":\"ByteLevel\"}," +
                "\"post_processor\":{\"type\":\"RobertaProcessing\"}," +
                "\"decoder\":{\"type\":\"ByteLevel\"}" +
                "}";

        String tokenizerConfigJson = "{" +
                "\"tokenizer_class\":\"GPT2TokenizerFast\"," +
                "\"model_max_length\":512," +
                "\"bos_token\":\"<bos>\"," +
                "\"eos_token\":\"<eos>\"," +
                "\"pad_token\":{\"content\":\"<pad>\"}," +
                "\"unk_token\":\"<unk>\"," +
                "\"padding_side\":\"right\"," +
                "\"truncation_side\":\"left\"" +
                "}";

        Files.writeString(tokenizerJsonPath, tokenizerJson, StandardCharsets.UTF_8);
        Files.writeString(tokenizerConfigPath, tokenizerConfigJson, StandardCharsets.UTF_8);

        TokenizerJsonInfo tokenizerInfo = TokenizerParser.parseTokenizerJson(tokenizerJsonPath);
        TokenizerConfigInfo configInfo = TokenizerParser.parseTokenizerConfig(tokenizerConfigPath);

        assertEquals("BPE", tokenizerInfo.modelType());
        assertEquals(2, tokenizerInfo.vocabSize());
        assertEquals(2, tokenizerInfo.vocabulary().size());
        assertEquals(0, tokenizerInfo.vocabulary().get(0).id());
        assertEquals("a", tokenizerInfo.vocabulary().get(0).token());
        assertEquals(1, tokenizerInfo.vocabulary().get(1).id());
        assertEquals("b", tokenizerInfo.vocabulary().get(1).token());
        assertEquals(1, tokenizerInfo.mergesCount());
        assertEquals(1, tokenizerInfo.merges().size());
        MergeRule merge = tokenizerInfo.merges().get(0);
        assertEquals(0, merge.rank());
        assertEquals("a", merge.piece1());
        assertEquals("b", merge.piece2());
        assertEquals("ab", merge.result());
        assertEquals(1, tokenizerInfo.addedTokensCount());
        assertEquals(1, tokenizerInfo.specialAddedTokensCount());
        assertEquals("GPT2TokenizerFast", configInfo.tokenizerClass());
        assertNotNull(configInfo.modelMaxLength());
        assertEquals(512L, configInfo.modelMaxLength());
        assertEquals("<pad>", configInfo.padToken());

        Files.deleteIfExists(tokenizerJsonPath);
        Files.deleteIfExists(tokenizerConfigPath);
        Files.deleteIfExists(dir);
    }
}
