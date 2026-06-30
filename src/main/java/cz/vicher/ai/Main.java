package cz.vicher.ai;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Comparator;
import java.util.List;
import java.util.stream.Stream;

public class Main {
    public static void main(String[] args) {
        if (args.length != 1) {
//            System.out.println("Usage: mvn -q exec:java \"-Dexec.args=<model-dir-or-model.safetensors>\"");
//            System.out.println("Example: mvn -q exec:java \"-Dexec.args=C:/Users/vichermi/models/tiny-random-gpt2\"");
//            System.exit(1);
            args = new String[]{"C:/Users/vichermi/models/tiny-random-gpt2"}; // For testing in IDE
        }

        try {
            ModelPaths paths = resolveModelPaths(Path.of(args[0]));
            SafetensorsFile safetensorsFile = SafetensorsParser.parse(paths.safetensorsPath());
            TokenizerJsonInfo tokenizerJsonInfo = TokenizerParser.parseTokenizerJson(paths.tokenizerJsonPath());
            TokenizerConfigInfo tokenizerConfigInfo = TokenizerParser.parseTokenizerConfig(paths.tokenizerConfigPath());

            printSafetensorsReport(safetensorsFile);
            System.out.println();
            printTokenizerJsonReport(tokenizerJsonInfo);
            System.out.println();
            printTokenizerConfigReport(tokenizerConfigInfo);
        } catch (IOException | IllegalArgumentException ex) {
            System.err.println("Failed to parse model artifacts: " + ex.getMessage());
            System.exit(2);
        }
    }

    private static ModelPaths resolveModelPaths(Path inputPath) throws IOException {
        Path modelDir;
        Path safetensorsPath;

        if (Files.isDirectory(inputPath)) {
            modelDir = inputPath;
            safetensorsPath = resolveSafetensorsInDirectory(modelDir);
        } else {
            safetensorsPath = inputPath;
            modelDir = inputPath.getParent();
            if (modelDir == null) {
                throw new IOException("Could not resolve model directory from input path: " + inputPath);
            }
        }

        if (!Files.exists(safetensorsPath)) {
            throw new IOException("Safetensors file not found: " + safetensorsPath);
        }

        Path tokenizerJsonPath = modelDir.resolve("tokenizer.json");
        Path tokenizerConfigPath = modelDir.resolve("tokenizer_config.json");

        if (!Files.exists(tokenizerJsonPath)) {
            throw new IOException("tokenizer.json not found: " + tokenizerJsonPath);
        }
        if (!Files.exists(tokenizerConfigPath)) {
            throw new IOException("tokenizer_config.json not found: " + tokenizerConfigPath);
        }

        return new ModelPaths(safetensorsPath, tokenizerJsonPath, tokenizerConfigPath);
    }

    private static Path resolveSafetensorsInDirectory(Path modelDir) throws IOException {
        Path defaultPath = modelDir.resolve("model.safetensors");
        if (Files.exists(defaultPath)) {
            return defaultPath;
        }

        try (Stream<Path> files = Files.list(modelDir)) {
            return files
                    .filter(path -> path.getFileName().toString().endsWith(".safetensors"))
                    .findFirst()
                    .orElseThrow(() -> new IOException("No .safetensors file found in directory: " + modelDir));
        }
    }

    private static void printSafetensorsReport(SafetensorsFile file) {
        System.out.println("Safetensors report");
        System.out.println("------------------");
        System.out.println("File:           " + file.path());
        System.out.println("File size:      " + file.fileSize() + " bytes");
        System.out.println("Header length:  " + file.headerLength() + " bytes");
        System.out.println("Data starts at: " + file.dataSectionOffset() + " bytes");
        System.out.println("Tensor count:   " + file.tensors().size());
        System.out.println("Tensor bytes:   " + file.totalTensorBytes() + " bytes");

        if (!file.metadata().isEmpty()) {
            System.out.println();
            System.out.println("Metadata:");
            file.metadata().forEach((k, v) -> System.out.println("  - " + k + " = " + v));
        }

        if (!file.tensors().isEmpty()) {
            System.out.println();
            System.out.println("Tensors (name, dtype, shape, bytes, absoluteOffsets):");
            file.tensors().values().stream()
                    .sorted(Comparator.comparing(TensorInfo::name))
                    .forEach(t -> System.out.printf("  - %s | %s | %s | %d | [%d, %d)%n",
                            t.name(), t.dtype(), t.shapeAsText(), t.byteLength(), t.dataStart(), t.dataEnd()));
        }
    }

    private static void printTokenizerJsonReport(TokenizerJsonInfo info) {
        System.out.println("Tokenizer JSON report");
        System.out.println("---------------------");
        System.out.println("File:                 " + info.path());
        System.out.println("File size:            " + info.fileSize() + " bytes");
        System.out.println("Model type:           " + info.modelType());
        System.out.println("Vocab size:           " + info.vocabSize());
        System.out.println("Merges count:         " + info.mergesCount());
        System.out.println("Added tokens:         " + info.addedTokensCount());
        System.out.println("Special added tokens: " + info.specialAddedTokensCount());
        System.out.println("Normalizer:           " + info.normalizerType());
        System.out.println("Pre-tokenizer:        " + info.preTokenizerType());
        System.out.println("Post-processor:       " + info.postProcessorType());
        System.out.println("Decoder:              " + info.decoderType());

        if (!info.vocabulary().isEmpty()) {
            System.out.println();
            System.out.println("Vocabulary (all by id):");
            info.vocabulary().forEach(item ->
                    System.out.printf("  - %4d => %s%n", item.id(), escapeToken(item.token())));
        }

        if (!info.merges().isEmpty()) {
            System.out.println();
            System.out.println("Merges (rank | piece1 + piece2 => result):");
            info.merges().forEach(m ->
                    System.out.printf("  - %4d | %-15s + %-15s => %s%n",
                            m.rank(),
                            escapeToken(m.piece1()),
                            escapeToken(m.piece2()),
                            escapeToken(m.result())));
        }
    }

    private static String escapeToken(String token) {
        // Byte-level BPE maps raw bytes to visible Unicode chars.
        // Bytes that are normal printable ASCII map to themselves.
        // Space (0x20) -> Ġ (U+0120), and remaining non-printable/control bytes
        // map to U+0100..U+0143. Reverse them back to readable text here.
        StringBuilder sb = new StringBuilder(token.length());
        for (int i = 0; i < token.length(); i++) {
            char c = token.charAt(i);
            int cp = (int) c;

            if (cp == 0x0120) {
                // Ġ = space (byte 0x20)
                sb.append(' ');
            } else if (cp >= 0x0100 && cp <= 0x0143) {
                // Non-printable/control bytes mapped to U+0100..U+0143
                // Reconstruct original byte index: non-direct bytes are
                // [0..32, 127..160, 173] sorted → index in that list = cp - 0x0100
                int idx = cp - 0x0100;
                int originalByte = nthNonDirectByte(idx);
                if (originalByte >= 0) {
                    switch (originalByte) {
                        case 0x0A -> sb.append("\\n");
                        case 0x0D -> sb.append("\\r");
                        case 0x09 -> sb.append("\\t");
                        default   -> sb.append(String.format("<0x%02X>", originalByte));
                    }
                } else {
                    sb.append(c);
                }
            } else {
                sb.append(c);
            }
        }
        return sb.toString();
    }

    /**
     * Returns the original byte value for the n-th entry (0-based) in GPT-2's
     * sorted list of non-direct bytes: [0..32] + [127..160] + [173].
     */
    private static int nthNonDirectByte(int n) {
        if (n < 0) return -1;
        // 0..32 → indices 0..32  (33 values)
        if (n <= 32) return n;
        int shifted = n - 33;
        // 127..160 → indices 0..33  (34 values)
        if (shifted <= 33) return 127 + shifted;
        shifted -= 34;
        // 173 → index 0  (1 value)
        if (shifted == 0) return 173;
        return -1;
    }

    private static void printTokenizerConfigReport(TokenizerConfigInfo info) {
        System.out.println("Tokenizer Config report");
        System.out.println("-----------------------");
        System.out.println("File:            " + info.path());
        System.out.println("File size:       " + info.fileSize() + " bytes");
        System.out.println("Tokenizer class: " + info.tokenizerClass());
        System.out.println("Model max length:" + (info.modelMaxLength() == null ? " n/a" : " " + info.modelMaxLength()));
        System.out.println("BOS token:       " + info.bosToken());
        System.out.println("EOS token:       " + info.eosToken());
        System.out.println("PAD token:       " + info.padToken());
        System.out.println("UNK token:       " + info.unkToken());
        System.out.println("Padding side:    " + info.paddingSide());
        System.out.println("Truncation side: " + info.truncationSide());
    }

    private record ModelPaths(
            Path safetensorsPath,
            Path tokenizerJsonPath,
            Path tokenizerConfigPath
    ) {
    }
}
