package cz.vicher.ai;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

public final class SafetensorsParser {
    private static final ObjectMapper OBJECT_MAPPER = new ObjectMapper();

    private SafetensorsParser() {
    }

    public static SafetensorsFile parse(Path filePath) throws IOException {
        try (FileChannel channel = FileChannel.open(filePath, StandardOpenOption.READ)) {
            long fileSize = channel.size();
            if (fileSize < 8) {
                throw new IOException("File is too short to be a safetensors file: " + filePath);
            }

            long headerLength = readHeaderLength(channel);
            long headerStart = 8L;
            long dataStartAbsolute = headerStart + headerLength;

            if (dataStartAbsolute > fileSize) {
                throw new IOException("Header length points past end of file: " + headerLength);
            }

            if (headerLength > Integer.MAX_VALUE) {
                throw new IOException("Header too large for this demo parser: " + headerLength);
            }

            byte[] headerBytes = new byte[(int) headerLength];
            readFully(channel, headerStart, headerBytes);
            JsonNode root = OBJECT_MAPPER.readTree(headerBytes);

            Map<String, String> metadata = new LinkedHashMap<>();
            Map<String, TensorInfo> tensors = new LinkedHashMap<>();

            root.fields().forEachRemaining(entry -> {
                String key = entry.getKey();
                JsonNode node = entry.getValue();

                if ("__metadata__".equals(key)) {
                    node.fields().forEachRemaining(meta -> metadata.put(meta.getKey(), meta.getValue().asText()));
                    return;
                }

                String dtype = requiredText(node, "dtype", key);
                List<Long> shape = requiredLongArray(node, "shape", key);
                List<Long> offsets = requiredLongArray(node, "data_offsets", key);
                if (offsets.size() != 2) {
                    throw new IllegalArgumentException("Tensor " + key + " has invalid data_offsets: " + offsets);
                }

                long start = offsets.get(0);
                long end = offsets.get(1);
                if (end < start) {
                    throw new IllegalArgumentException("Tensor " + key + " has negative length: " + offsets);
                }

                long absoluteStart = dataStartAbsolute + start;
                long absoluteEnd = dataStartAbsolute + end;
                if (absoluteEnd > fileSize) {
                    throw new IllegalArgumentException("Tensor " + key + " exceeds file size");
                }

                tensors.put(key, new TensorInfo(key, dtype, shape, absoluteStart, absoluteEnd));
            });

            return new SafetensorsFile(filePath, fileSize, headerLength, metadata, tensors);
        }
    }

    private static long readHeaderLength(FileChannel channel) throws IOException {
        byte[] lengthBytes = new byte[8];
        readFully(channel, 0, lengthBytes);
        ByteBuffer buffer = ByteBuffer.wrap(lengthBytes).order(ByteOrder.LITTLE_ENDIAN);
        long value = buffer.getLong();
        if (value < 0) {
            throw new IOException("Negative header length in file");
        }
        return value;
    }

    private static void readFully(FileChannel channel, long position, byte[] target) throws IOException {
        ByteBuffer buffer = ByteBuffer.wrap(target);
        while (buffer.hasRemaining()) {
            int read = channel.read(buffer, position + buffer.position());
            if (read < 0) {
                throw new IOException("Unexpected end of file while reading");
            }
        }
    }

    private static String requiredText(JsonNode node, String field, String tensorName) {
        JsonNode child = node.get(field);
        if (child == null || !child.isTextual()) {
            throw new IllegalArgumentException("Tensor " + tensorName + " missing text field: " + field);
        }
        return child.asText();
    }

    private static List<Long> requiredLongArray(JsonNode node, String field, String tensorName) {
        JsonNode child = node.get(field);
        if (child == null || !child.isArray()) {
            throw new IllegalArgumentException("Tensor " + tensorName + " missing array field: " + field);
        }

        List<Long> result = new ArrayList<>();
        child.forEach(v -> {
            if (!v.canConvertToLong()) {
                throw new IllegalArgumentException("Tensor " + tensorName + " field " + field + " has non-numeric value");
            }
            result.add(v.longValue());
        });
        return result;
    }
}

