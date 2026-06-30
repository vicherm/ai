package cz.vicher.ai;

import org.junit.jupiter.api.Test;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;

import static org.junit.jupiter.api.Assertions.assertEquals;

class SafetensorsParserTest {
    @Test
    void parsesMinimalFile() throws IOException {
        Path temp = Files.createTempFile("sample", ".safetensors");

        String header = "{" +
                "\"weight\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]}," +
                "\"__metadata__\":{\"source\":\"unit-test\"}" +
                "}";

        byte[] headerBytes = header.getBytes(StandardCharsets.UTF_8);
        byte[] tensorBytes = new byte[8];

        ByteBuffer prefix = ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN).putLong(headerBytes.length);
        Files.write(temp, prefix.array());
        Files.write(temp, headerBytes, java.nio.file.StandardOpenOption.APPEND);
        Files.write(temp, tensorBytes, java.nio.file.StandardOpenOption.APPEND);

        SafetensorsFile parsed = SafetensorsParser.parse(temp);

        assertEquals(1, parsed.tensors().size());
        assertEquals("unit-test", parsed.metadata().get("source"));
        TensorInfo tensor = parsed.tensors().get("weight");
        assertEquals("F32", tensor.dtype());
        assertEquals(8, tensor.byteLength());

        Files.deleteIfExists(temp);
    }
}

