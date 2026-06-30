package cz.vicher.ai;

import java.nio.file.Path;
import java.util.Map;

public record SafetensorsFile(
        Path path,
        long fileSize,
        long headerLength,
        Map<String, String> metadata,
        Map<String, TensorInfo> tensors
) {
    public long dataSectionOffset() {
        return 8L + headerLength;
    }

    public long totalTensorBytes() {
        return tensors.values().stream().mapToLong(TensorInfo::byteLength).sum();
    }
}

