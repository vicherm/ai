package cz.vicher.ai;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;

public final class TokenizerParser {
    private static final ObjectMapper OBJECT_MAPPER = new ObjectMapper();

    private TokenizerParser() {
    }

    public static TokenizerJsonInfo parseTokenizerJson(Path path) throws IOException {
        byte[] content = Files.readAllBytes(path);
        JsonNode root = OBJECT_MAPPER.readTree(content);

        JsonNode model = root.path("model");
        JsonNode vocabNode = model.get("vocab");

        String modelType = textOrDefault(model.get("type"), "unknown");
        int vocabSize = countEntries(vocabNode);
        int mergesCount = countEntries(model.get("merges"));
        JsonNode addedTokens = root.get("added_tokens");
        int addedTokensCount = countEntries(addedTokens);
        int specialAddedTokensCount = countSpecialTokens(addedTokens);
        List<VocabularyItem> vocabulary = parseVocabulary(vocabNode);
        List<MergeRule> merges = parseMerges(model.get("merges"));

        String normalizerType = extractComponentType(root.get("normalizer"));
        String preTokenizerType = extractComponentType(root.get("pre_tokenizer"));
        String postProcessorType = extractComponentType(root.get("post_processor"));
        String decoderType = extractComponentType(root.get("decoder"));

        return new TokenizerJsonInfo(
                path,
                content.length,
                modelType,
                vocabSize,
                mergesCount,
                addedTokensCount,
                specialAddedTokensCount,
                normalizerType,
                preTokenizerType,
                postProcessorType,
                decoderType,
                vocabulary,
                merges
        );
    }

    public static TokenizerConfigInfo parseTokenizerConfig(Path path) throws IOException {
        byte[] content = Files.readAllBytes(path);
        JsonNode root = OBJECT_MAPPER.readTree(content);

        String tokenizerClass = textOrDefault(root.get("tokenizer_class"), "unknown");
        Long modelMaxLength = longOrNull(root.get("model_max_length"));

        String bosToken = tokenValue(root.get("bos_token"));
        String eosToken = tokenValue(root.get("eos_token"));
        String padToken = tokenValue(root.get("pad_token"));
        String unkToken = tokenValue(root.get("unk_token"));

        String paddingSide = textOrDefault(root.get("padding_side"), "n/a");
        String truncationSide = textOrDefault(root.get("truncation_side"), "n/a");

        return new TokenizerConfigInfo(
                path,
                content.length,
                tokenizerClass,
                modelMaxLength,
                bosToken,
                eosToken,
                padToken,
                unkToken,
                paddingSide,
                truncationSide
        );
    }

    private static List<MergeRule> parseMerges(JsonNode mergesNode) {
        List<MergeRule> result = new ArrayList<>();
        if (mergesNode == null || !mergesNode.isArray()) {
            return result;
        }

        int rank = 0;
        for (JsonNode entry : mergesNode) {
            if (!entry.isTextual()) {
                rank++;
                continue;
            }
            String raw = entry.asText();
            // The separator is the first ASCII space in the merge rule string.
            int sepIdx = raw.indexOf(' ');
            if (sepIdx > 0 && sepIdx < raw.length() - 1) {
                String piece1 = raw.substring(0, sepIdx);
                String piece2 = raw.substring(sepIdx + 1);
                result.add(new MergeRule(rank, piece1, piece2));
            }
            rank++;
        }
        return result;
    }

    private static List<VocabularyItem> parseVocabulary(JsonNode vocabNode) {
        List<VocabularyItem> result = new ArrayList<>();
        if (vocabNode == null || !vocabNode.isObject()) {
            return result;
        }

        vocabNode.fields().forEachRemaining(entry -> {
            JsonNode idNode = entry.getValue();
            if (idNode != null && idNode.canConvertToInt()) {
                result.add(new VocabularyItem(entry.getKey(), idNode.intValue()));
            }
        });

        result.sort(Comparator.comparingInt(VocabularyItem::id).thenComparing(VocabularyItem::token));
        return result;
    }

    private static int countEntries(JsonNode node) {
        if (node == null || node.isNull()) {
            return 0;
        }
        if (node.isArray() || node.isObject()) {
            return node.size();
        }
        return 0;
    }

    private static int countSpecialTokens(JsonNode addedTokensNode) {
        if (addedTokensNode == null || !addedTokensNode.isArray()) {
            return 0;
        }

        int count = 0;
        for (JsonNode token : addedTokensNode) {
            if (token.path("special").asBoolean(false)) {
                count++;
            }
        }
        return count;
    }

    private static String extractComponentType(JsonNode componentNode) {
        if (componentNode == null || componentNode.isNull()) {
            return "none";
        }
        if (componentNode.isTextual()) {
            return componentNode.asText();
        }
        if (componentNode.isObject()) {
            JsonNode typeNode = componentNode.get("type");
            return textOrDefault(typeNode, "object");
        }
        return componentNode.getNodeType().name().toLowerCase();
    }

    private static String tokenValue(JsonNode tokenNode) {
        if (tokenNode == null || tokenNode.isNull()) {
            return "n/a";
        }
        if (tokenNode.isTextual()) {
            return tokenNode.asText();
        }
        if (tokenNode.isObject()) {
            JsonNode content = tokenNode.get("content");
            if (content != null && content.isTextual()) {
                return content.asText();
            }
        }
        return tokenNode.toString();
    }

    private static String textOrDefault(JsonNode node, String fallback) {
        return node != null && node.isTextual() ? node.asText() : fallback;
    }

    private static Long longOrNull(JsonNode node) {
        if (node != null && node.canConvertToLong()) {
            return node.longValue();
        }
        return null;
    }
}
