package cz.vicher.ai;

import java.util.List;

public record TensorInfo(
        String name,
        String dtype,
        List<Long> shape,
        long dataStart,
        long dataEnd
) {
    public long byteLength() {
        return dataEnd - dataStart;
    }

    public String shapeAsText() {
        return shape.toString();
    }
}

