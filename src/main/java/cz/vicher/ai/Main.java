package cz.vicher.ai;

import java.io.IOException;
import java.nio.file.Path;
import java.util.Comparator;

public class Main {
    public static void main(String[] args) {
        Path modelPath = null;
        if (args.length != 1) {
//            System.out.println("Usage: java -jar <jar-file> <path-to-model.safetensors>");
//            System.out.println("Example: mvn -q exec:java -Dexec.args=\"C:/Users/vichermi/models/tiny-random-gpt2/model.safetensors\"");
//            System.exit(1);
            modelPath = Path.of("C:/Users/vichermi/models/tiny-random-gpt2/model.safetensors");
        } else {
            modelPath = Path.of(args[0]);
        }



        try {
            SafetensorsFile file = SafetensorsParser.parse(modelPath);
            printReport(file);
        } catch (IOException | IllegalArgumentException ex) {
            System.err.println("Failed to parse file: " + ex.getMessage());
            System.exit(2);
        }
    }

    private static void printReport(SafetensorsFile file) {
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
}

