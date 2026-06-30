# Safetensors Parser (Java)

Learning-oriented Java project that reads a `.safetensors` file, parses the JSON header, and prints basic tensor metadata to the command line.

## What it does

- Reads safetensors header length (first 8 bytes, little-endian)
- Parses header JSON entries into Java records
- Separates tensor entries from `__metadata__`
- Prints file-level and tensor-level information

## Package

All code is under:

`cz.vicher.ai`

## Run

```powershell
mvn test
mvn -q exec:java "-Dexec.args=C:/Users/vichermi/models/tiny-random-gpt2/model.safetensors"
```

If your directory contains multiple `.safetensors` files, point to the specific one (for GPT-2 style checkpoints this is often `model.safetensors`).

## Main classes

- `src/main/java/cz/vicher/ai/Main.java` - CLI entry point
- `src/main/java/cz/vicher/ai/SafetensorsParser.java` - binary + JSON parser
- `src/main/java/cz/vicher/ai/SafetensorsFile.java` - parsed file model
- `src/main/java/cz/vicher/ai/TensorInfo.java` - tensor metadata model

## Notes

This parser is intentionally small for learning. It validates structure and offsets but does not decode tensor values into float arrays yet.
